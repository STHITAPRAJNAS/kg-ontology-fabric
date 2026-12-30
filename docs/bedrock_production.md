# Production with Claude on Amazon Bedrock

Local models are for development and tests. This page is for production: what to set, which rights to give, what it costs, and what happens when something goes wrong.

**State on 25 December 2026:** tested against a fake server with the official SDK. Not yet tested against AWS. Run the [smoke test](#first-live-test) before the first real build.

## Settings

| Setting | Value | Notes |
|---|---|---|
| `KG_FABRIC_USE_LIVE_LLM` | `true` | |
| `KG_FABRIC_LLM_PROVIDER` | `bedrock` | |
| `KG_FABRIC_LLM_MODEL` | `us.anthropic.claude-sonnet-5-6` (default) | An inference profile, or its ARN. Claude 4.5 or later |
| `AWS_REGION` | for example `us-east-1` | Required. There is no silent default |
| `KG_FABRIC_LLM_CONCURRENCY` | `8` (default) | Calls at the same time. Raise it while the log shows no throttling |
| `KG_FABRIC_CLAUDE_EFFORT` | `low` (default) | `low`, `medium`, `high`, `xhigh`, `max` |
| `KG_FABRIC_CLAUDE_MAX_TOKENS` | `8000` (default) | Limit for thinking and answer together |

Install the extra `aws`, which brings `anthropic[bedrock]`. The Dockerfile already does.

**Why `low` effort?** Each call has one narrow task, and every fact is checked again in a separate call. This has not been measured for quality. Compare `low` and `medium` on your own labelled pages before the first large build. Anthropic recommends starting Sonnet 5.6 at `medium`.

**Wrong settings stop the service at the start** with a message that names the setting: no region, a model that is not Claude, a model too old for structured outputs, or a `us.` profile called from Europe.

## Where the documents go

The prefix of the model name decides it:

| Profile | Processed in | Price |
|---|---|---|
| `us.` | Regions in the US. Called from Canada: Canada and the US | 10% more |
| `eu.`, `jp.`, `au.`, `in.`, `ca.` | That area. **Not every model has every profile** | 10% more |
| `global.` | Any commercial AWS region that offers the model | List price |

The default is `us.`, because a company should choose worldwide processing, not get it by accident. Sonnet 5.6 has only `us.`, `in.` and `global.`. In Europe, use `eu.anthropic.claude-sonnet-5-5` if the data must stay there.

- AWS says that model providers have no access to prompts and answers. AWS itself may keep them for abuse detection, and then in the region that processed them. Zero retention has to be agreed with AWS. Clarify this before confidential documents are sent.
- Card numbers, social security numbers, bank accounts, keys and passwords are replaced with tags before a passage or a question goes to the model. Names of people and email addresses are sent, unless you add them to `PII_ENTITIES` (see [section 4 of the deployment guide](usage_and_eks_deployment_guide.md)). Check that your agreement with AWS covers this data.
- The app writes no prompt, document text or answer to its log, and none to its error messages. It keeps the SDK from doing so at log level `DEBUG`. Bedrock's own *model invocation logging* stores full prompts if somebody turns it on in the AWS account.

Sources: [Sonnet 5.6](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-5-6.html), [Sonnet 5.5](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-5-5.html), [regional profiles](https://docs.aws.amazon.com/bedrock/latest/userguide/geographic-cross-region-inference.html), [global profiles](https://docs.aws.amazon.com/bedrock/latest/userguide/global-cross-region-inference.html), [retention](https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html).

## Rights

Give the pods a role through EKS Pod Identity or IRSA. The app has no setting for keys, and it ignores `AWS_BEARER_TOKEN_BEDROCK`, so that a long-lived key is not used by accident.

The role needs the profile and the model in every region behind it. For `us.` called from `us-east-1`:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "Profile",
      "Effect": "Allow",
      "Action": "bedrock:InvokeModel",
      "Resource": "arn:aws:bedrock:us-east-1:ACCOUNT_ID:inference-profile/us.anthropic.claude-sonnet-5-6"
    },
    {
      "Sid": "ModelOnlyThroughTheProfile",
      "Effect": "Allow",
      "Action": "bedrock:InvokeModel",
      "Resource": [
        "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-sonnet-5-6",
        "arn:aws:bedrock:us-east-2::foundation-model/anthropic.claude-sonnet-5-6",
        "arn:aws:bedrock:us-west-2::foundation-model/anthropic.claude-sonnet-5-6"
      ],
      "Condition": {
        "StringEquals": {
          "bedrock:InferenceProfileArn": "arn:aws:bedrock:us-east-1:ACCOUNT_ID:inference-profile/us.anthropic.claude-sonnet-5-6"
        }
      }
    }
  ]
}
```

- A service control policy that blocks regions must allow all regions behind the profile.
- If you use Bedrock for embeddings too, add that model.
- **Private network:** create an interface endpoint for `com.amazonaws.REGION.bedrock-runtime` with private DNS. No setting is needed. Without private DNS, set `ANTHROPIC_BEDROCK_BASE_URL` to the address of the endpoint.

## What happens when something goes wrong

A passage counts as read only after a complete answer. Everything else is tried again by a later build.

| Case | The app |
|---|---|
| Throttled or overloaded (408, 429, 503, 529) | The SDK tries three times at once. Then the app waits about 5, 10, 20, 40 and 60 seconds, each time with a random part. After that the passage is left for the next build. **The build goes on** |
| Daily quota used up | Sends nothing for 15 minutes, then tries again |
| Answer cut, refused, empty, or not in the agreed form | The passage fails and is reported. The build goes on |
| Access denied, unknown model, no credentials, no connection | After four in a row, the circuit breaker stops calls for 30 seconds at a time |

`llm_usage` counts `calls`, `input_tokens` (without cached ones), `output_tokens` (with thinking), `cache_read_tokens`, `cache_write_tokens`, `throttled`, `truncated` and `refused`.

A passage that Claude refuses every time is asked about again in every build. Look for `refused` after the first builds.

## Speed: the quota decides

Sonnet 5 and later count **each output token ten times** against the tokens-per-minute quota (Sonnet 4.6: five times). Tokens read from the prompt cache do not count.

```
passages per minute = quota per minute / (uncached input + cache writes + 10 x output)
```

With the 4,882 input and 1,368 output tokens per passage from the table below, one passage takes about 18,600 tokens of quota. A quota of 1 million tokens per minute then allows about 54 passages per minute, or 100,000 passages in about 31 hours. Look up your quota under Service Quotas and ask for more before a first large build. Each request also reserves `KG_FABRIC_CLAUDE_MAX_TOKENS` when it starts, so do not raise that without need.

Source: [how Bedrock counts tokens](https://docs.aws.amazon.com/bedrock/latest/userguide/quotas-token-burndown.html).

## Cost

```
cost per passage = (uncached input x I + cache writes x W + cache reads x R + output x O) / 1,000,000
```

| USD per million tokens | Input `I` | Cache write `W` (5 min) | Cache read `R` | Output `O` |
|---|---|---|---|---|
| Sonnet 5.6, Sonnet 5.5 | 2.00 | 2.50 | 0.10 | 10.00 |
| Sonnet 5 | 2.00 | 2.50 | 0.20 | 10.00 |
| Sonnet 4.6 | 3.00 | 3.75 | 0.30 | 15.00 |

[Anthropic's price list](https://platform.claude.com/docs/en/about-claude/pricing), read on 25 December 2026. `us.` and other area profiles cost 10% more. AWS bills through its Marketplace and its own price page counts; its table could not be read automatically, so compare the numbers before you plan with them.

**Example with Sonnet 5.6 on `us.`** The tokens were measured with `qwen3:8b` on real pages of the test company. Claude splits text differently and also thinks, so **expect more output tokens**. The smoke test shows the real ratio.

| Tokens per passage | Calls | Input | Output | Per passage | 100,000 passages |
|---|---|---|---|---|---|
| Prompts of this version, no caching | 3.4 | 4,882 | 1,368 | $0.026 | $2,580 |
| Same, if 3,600 input tokens come from the cache (calculated) | 3.4 | 1,282 + 3,600 | 1,368 | $0.018 | $1,830 |

Since 2026-12-30 a hosted model checks the facts of a passage in one question instead of two, so expect fewer calls and tokens than here. The first row is the mean of 14 passages. The other 16 of that run got no complete answer from the small model.

**The instructions and the core relations are the same for every passage of a tenant**, so they are read from the prompt cache from the third passage on. Relations that suit only one passage stand in the part that is not cached. The minimum length is 512 tokens for Sonnet 5.6 and 5.5, and 1,024 for Sonnet 5 and 4.6. The figures above come from the version before this change.

## First live test

`examples/bedrock_smoke.py` sends at most 15 requests with invented text, and nothing without `--yes`:

```bash
AWS_REGION=us-east-1 python examples/bedrock_smoke.py         # shows the settings only
AWS_REGION=us-east-1 python examples/bedrock_smoke.py --yes
```

Only a live run can show that the role and the model access work, that Bedrock accepts these requests, that the cache is used, how much Claude thinks at `low` effort, how good the facts are, and how AWS words a used-up daily quota.

## Batch inference: a design, not built

Bedrock can also take prompts as files in S3 and answer later, at half the price.

**How it would fit.** One passage needs steps that depend on each other: extract, check the claim, check the direction. Each step would be one batch:

1. The job writes one JSONL file per step, with the chunk id and the hash of its content as `recordId`, and stores the batch job's ARN in the job table. The client token is made from tenant, step and hashes, so a restart does not submit the same work twice.
2. The job goes back to the queue as "waiting" and holds no worker. A timer, or an event from EventBridge, wakes it.
3. Results come in any order. Each one goes through the same quote check and the same rules as today. Missing, cut or refused records stay unread, as after a failed call.
4. A crash is harmless: the ARN is in the table and the results are in S3. If a page changed in the meantime, its hash no longer fits and the answer is dropped.

**What speaks against it:**

- Price: about $0.013 per passage instead of $0.018 with caching (calculated as above; assumes that the 10% also applies to batches). Batches cannot use the prompt cache.
- Time: a job may wait in a queue, and its time limit is at least 24 hours. Three steps can take days.
- Models: the model page of Sonnet 5.6 says it supports batches, but AWS's list of batch models does not show Sonnet 5, 5.5 or 5.6 yet. Sonnet 5.5 does not support them.
- Documents would lie in S3. That needs its own encryption, deletion rules and a second role.

**Recommendation: do not build it now.** For 100,000 passages it saves roughly $500 compared with caching. Make the first part of the prompt the same for all passages first. Look at batches again for a first build with millions of passages.

Sources: [batch inference](https://docs.aws.amazon.com/bedrock/latest/userguide/batch-inference.html), [supported models](https://docs.aws.amazon.com/bedrock/latest/userguide/batch-inference-supported.html), [job states and time limits](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_GetModelInvocationJob.html), [caching](https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html).
