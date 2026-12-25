"""
Claude through Amazon Bedrock or the Claude API, with the official `anthropic` SDK for both.

Every way a call can end is either an answer or an exception. A cut, refused or empty answer is never
returned as "found nothing", because the caller would then count the passage as read.
Exceptions name the model, the region and the AWS request id, never the prompt or the answer.
"""
from __future__ import annotations

import json
import logging
import os
import random
import re
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_BEDROCK_MODEL = "us.anthropic.claude-sonnet-5-6"  # stays in the US and Canada; `global.` may run anywhere
_EFFORTS = ("low", "medium", "high", "xhigh", "max")
# On top of the SDK's own quick retries. Bedrock counts tokens per minute, so a short wait does not help.
_THROTTLE_WAITS = (5.0, 10.0, 20.0, 40.0, 60.0)
_BUSY = frozenset({408, 429, 503, 529})
_DAILY_PAUSE_SEC = 900.0
_REGIONS_OF_PROFILE = {
    "us": ("us-", "ca-"),
    "ca": ("ca-",),
    "eu": ("eu-",),
    "jp": ("ap-northeast-",),
    "au": ("ap-southeast-",),
    "in": ("ap-south-",),
}
_MODEL_RE = re.compile(r"claude-([a-z]+)-(\d{1,2})(?:-(\d{1,2}))?(?!\d)")
_PROFILE_RE = re.compile(r"(?:^|/)([a-z]+)\.anthropic\.")
_DOC = "See docs/bedrock_production.md."


class ClaudeError(RuntimeError):
    """The service did not answer. Several in a row open the circuit breaker."""

    service_is_up = False


class ClaudeSetupError(ClaudeError):
    """Model, region, credentials or permission are wrong. Trying again does not help."""


class ClaudeBusyError(ClaudeError):
    """Throttled or overloaded for longer than we wait. The passage is read by a later build."""

    service_is_up = True


class ClaudeAnswerError(ClaudeError):
    """The service answered, but this answer is cut, refused, empty or malformed."""

    service_is_up = True


def _generation(model: str) -> tuple[int, int] | None:
    m = _MODEL_RE.search(model)
    return (int(m.group(2)), int(m.group(3) or 0)) if m else None


def check_settings(provider: str, model: str, region: str | None) -> None:
    """Raises `ClaudeSetupError` for settings that cannot work, before any document is sent."""
    generation = _generation(model)
    if provider == "bedrock":
        if not region:
            raise ClaudeSetupError(f"No AWS region: set AWS_REGION. {_DOC}")
        if model.startswith("arn:") and "application-inference-profile/" in model:
            return  # the name of the model is not in the ARN
        if "anthropic.claude-" not in model:
            raise ClaudeSetupError(
                f"KG_FABRIC_LLM_MODEL is '{model}', which is not a Claude model on Bedrock. "
                f"Use an inference profile such as {DEFAULT_BEDROCK_MODEL}. {_DOC}"
            )
        profile = m.group(1) if (m := _PROFILE_RE.search(model)) else ""
        if profile in _REGIONS_OF_PROFILE and not region.startswith(_REGIONS_OF_PROFILE[profile]):
            raise ClaudeSetupError(f"The profile '{model}' cannot be called from region {region}. {_DOC}")
    if generation is None or generation < (4, 5):
        raise ClaudeSetupError(f"'{model}' has no structured outputs. Use Claude 4.5 or later. {_DOC}")


class ClaudeCaller:
    """One client for all threads. The SDK keeps up to 100 open connections, more than any sensible concurrency."""

    def __init__(self, provider: str, model: str, *, usage: dict[str, int] | None = None, client: Any = None) -> None:
        self.provider = provider
        self.model = model
        self.region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
        self.effort = os.environ.get("KG_FABRIC_CLAUDE_EFFORT", "").strip().lower() or "low"
        self.max_tokens = int(os.environ.get("KG_FABRIC_CLAUDE_MAX_TOKENS", "").strip() or 8000)
        check_settings(provider, model, self.region)
        if self.effort not in _EFFORTS:
            raise ClaudeSetupError(f"KG_FABRIC_CLAUDE_EFFORT is '{self.effort}'. Use one of {', '.join(_EFFORTS)}.")
        if not 1024 <= self.max_tokens <= 20_000:
            raise ClaudeSetupError("KG_FABRIC_CLAUDE_MAX_TOKENS must be between 1024 and 20000.")
        self.usage = usage if usage is not None else {}
        self._generation = _generation(model) or (5, 0)
        self._client = client
        self._lock = threading.Lock()
        self._seen: dict[str, None] = {}
        self._paused_until = 0.0
        self._sleep = time.sleep

    @property
    def client(self) -> Any:
        with self._lock:
            if self._client is None:
                try:
                    import anthropic
                except ImportError as exc:
                    raise ClaudeSetupError("Install the package 'anthropic[bedrock]' (extra 'aws' or 'llm').") from exc
                # At DEBUG the SDK writes whole requests, and so document text, into the log
                sdk_log = logging.getLogger("anthropic")
                if sdk_log.getEffectiveLevel() < logging.INFO:
                    sdk_log.setLevel(logging.INFO)
                # The first call with a new schema may take 90 seconds on Bedrock
                if self.provider == "bedrock":
                    self._client = anthropic.AnthropicBedrock(aws_region=self.region, timeout=180.0)
                    self._client.api_key = None  # only the AWS credential chain, no long-lived bearer key
                else:
                    # A key that is not scoped to one workspace must name the workspace on every request
                    workspace = os.environ.get("ANTHROPIC_WORKSPACE_ID", "").strip()
                    self._client = anthropic.Anthropic(
                        timeout=180.0, default_headers={"anthropic-workspace-id": workspace} if workspace else None
                    )
            return self._client

    def _count(self, **numbers: int) -> None:
        with self._lock:
            for name, n in numbers.items():
                if n or name in ("calls", "input_tokens", "output_tokens"):
                    self.usage[name] = self.usage.get(name, 0) + n

    def _came_before(self, system: str, schema: str) -> bool:
        """
        Writing to the prompt cache costs more than plain input. So a first part is marked for the cache
        from its second use on, and one that is different for every passage never is.
        """
        key = f"{hash(system)}:{hash(schema)}"
        with self._lock:
            known = key in self._seen
            self._seen.pop(key, None)
            self._seen[key] = None
            if len(self._seen) > 256:
                del self._seen[next(iter(self._seen))]
            return known

    def ask(self, prompt: str, system: str = "", schema: dict[str, Any] | None = None) -> str:
        """The text of the answer, or a `ClaudeError`. With `schema`, the text is complete JSON of that shape."""
        output: dict[str, Any] = {}
        if self._generation >= (4, 6):
            output["effort"] = self.effort
        if schema is not None:
            output["format"] = {"type": "json_schema", "schema": schema}
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if output:
            request["output_config"] = output
        if system:
            block: dict[str, Any] = {"type": "text", "text": system}
            if self._came_before(system, json.dumps(schema, sort_keys=True)):
                block["cache_control"] = {"type": "ephemeral"}
            request["system"] = [block]
        if self.provider == "bedrock" and self._generation <= (4, 6):
            # Models up to 4.6 do not accept the API version that the SDK sends to Bedrock by default
            request["extra_body"] = {"anthropic_version": "bedrock-2023-05-31"}
        return self._text_of(self._send(request), wants_json=schema is not None)

    def _send(self, request: dict[str, Any]) -> Any:
        client = self.client
        import anthropic

        for wait in (*_THROTTLE_WAITS, None):
            if time.monotonic() < self._paused_until:
                raise ClaudeBusyError(f"The daily token quota for {self.model} is used up.")
            try:
                return client.messages.create(**request)
            except anthropic.APIStatusError as exc:
                error = self._explain(exc)
            except anthropic.APIConnectionError as exc:
                error = ClaudeError(f"No connection to {self.model} in {self.region or 'the Claude API'} ({type(exc).__name__}).")
            except ClaudeError:
                raise
            except Exception as exc:  # botocore and the SDK raise many types when they find no credentials
                error = ClaudeSetupError(f"The request could not be signed or sent ({type(exc).__name__}). Are there AWS credentials? {_DOC}")
            if not isinstance(error, ClaudeBusyError):
                raise error from None
            self._count(throttled=1)
            if wait is None or time.monotonic() < self._paused_until:
                raise error from None
            self._sleep(wait * random.uniform(0.5, 1.5))
        raise AssertionError("unreachable")

    def _explain(self, exc: Any) -> ClaudeError:
        """Says what to do. The service's own message is not passed on, since it may quote the request."""
        code = exc.status_code
        said = str((exc.body or {}).get("message", "") if isinstance(exc.body, dict) else "").lower()
        ref = exc.response.headers.get("x-amzn-requestid") or exc.request_id or "none"
        where = f"{self.model} in {self.region or 'the Claude API'} (HTTP {code}, request {ref})"
        if code in _BUSY:
            if "per day" in said:
                self._paused_until = time.monotonic() + _DAILY_PAUSE_SEC
                return ClaudeBusyError(f"The daily token quota is used up: {where}.")
            return ClaudeBusyError(f"Still throttled or overloaded after waiting: {where}.")
        if code in (401, 403):
            return ClaudeSetupError(
                f"Access denied to {where}. The role needs bedrock:InvokeModel for the inference profile and for the "
                f"model in every region behind it, model access must be granted, and credentials must not be expired. {_DOC}"
            )
        if code == 404 or (code == 400 and ("model identifier" in said or "on-demand throughput" in said)):
            return ClaudeSetupError(
                f"Not available: {where}. Most regions need an inference profile such as {DEFAULT_BEDROCK_MODEL}. {_DOC}"
            )
        if code == 413 or (code == 400 and "too long" in said):
            return ClaudeAnswerError(f"The request is too long for {where}.")
        return ClaudeError(f"Request refused by {where}.")

    def _text_of(self, response: Any, *, wants_json: bool) -> str:
        used = response.usage
        self._count(
            calls=1,
            input_tokens=int(used.input_tokens or 0),
            output_tokens=int(used.output_tokens or 0),
            cache_read_tokens=int(getattr(used, "cache_read_input_tokens", 0) or 0),
            cache_write_tokens=int(getattr(used, "cache_creation_input_tokens", 0) or 0),
        )
        stop = response.stop_reason
        if stop != "end_turn":
            if stop in ("max_tokens", "model_context_window_exceeded"):
                self._count(truncated=1)
                logger.warning(
                    "Claude's answer was cut at %d tokens. Raise KG_FABRIC_CLAUDE_MAX_TOKENS if this happens often.",
                    used.output_tokens or 0,
                )
            elif stop == "refusal":
                self._count(refused=1)
            raise ClaudeAnswerError(f"{self.model} gave no complete answer (stop reason: {stop}).")
        # Thinking blocks come first and are not part of the answer
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        if not text:
            raise ClaudeAnswerError(f"{self.model} gave an empty answer.")
        if wants_json:
            try:
                json.loads(text)
            except ValueError:
                raise ClaudeAnswerError(f"{self.model} gave an answer that is not JSON.") from None
        return text
