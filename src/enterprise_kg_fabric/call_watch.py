"""
Notices LLM calls that gave no answer, so unfinished concept work is picked up by a later build.

The concept steps treat a missing answer as "nothing to do", which is the safe choice for one build.
Without a record of it, the page would then count as done and wait for its next edit.
"""
from __future__ import annotations

import inspect
from typing import Any

PageKey = tuple[str, str]

BUDGET = "budget"
NO_ANSWER = "no_answer"
# A page whose calls keep failing is not asked about for ever. Waiting for budget does not count.
MAX_FAILED_TRIES = 5


class WatchedLLM:
    def __init__(self, llm: Any, watch: CallWatch) -> None:
        self._llm = llm
        self._watch = watch

    def __getattr__(self, name: str) -> Any:
        return getattr(self._llm, name)

    def generate_text_sync(
        self, prompt: str, system_prompt: str = "", *, json_format: Any = None, secrets: bool = False
    ) -> str | None:
        gen = self._llm.generate_text_sync
        params = inspect.signature(gen).parameters
        takes_format = "json_format" in params or any(p.kind == p.VAR_KEYWORD for p in params.values())
        more: dict[str, Any] = {"json_format": json_format} if takes_format else {}
        if secrets and "secrets" in params:
            more["secrets"] = True
        try:
            raw = gen(prompt, system_prompt, **more)
        except Exception:
            self._watch.unanswered += 1
            raise
        if not raw:
            self._watch.unanswered += 1
        return raw

    def last_miss_was_made_good(self) -> None:
        """A second try in other words brought the answer, so the page is not unfinished."""
        self._watch.unanswered -= 1


class _WatchedBudget:
    def __init__(self, budget: Any, watch: CallWatch) -> None:
        self._budget = budget
        self._watch = watch

    def __getattr__(self, name: str) -> Any:
        return getattr(self._budget, name)

    def reserve(self, stage: Any, domain: str = "") -> bool:
        ok = bool(self._budget.reserve(stage, domain))
        self._watch.refused += not ok
        return ok


class CallWatch:
    """For one build in one thread. `open_pages` says which pages need another build, and why."""

    def __init__(self, llm: Any | None, budget: Any | None) -> None:
        self.unanswered = 0
        self.refused = 0
        self.open_pages: dict[PageKey, str] = {}
        live = llm is not None and callable(getattr(llm, "generate_text_sync", None))
        self.llm: Any = WatchedLLM(llm, self) if live else llm
        self.budget: Any = _WatchedBudget(budget, self) if budget is not None else None

    def llm_for(self, llm: Any) -> Any:
        """The same watch over another model object."""
        return WatchedLLM(llm, self)

    def mark(self) -> tuple[int, int]:
        return self.unanswered, self.refused

    def note(self, since: tuple[int, int], pages: list[PageKey]) -> None:
        """Marks `pages` as unfinished if a call failed or was refused after `since`."""
        if self.unanswered > since[0]:
            self.open_pages.update(dict.fromkeys(pages, NO_ANSWER))
        elif self.refused > since[1]:
            for p in pages:
                self.open_pages.setdefault(p, BUDGET)
