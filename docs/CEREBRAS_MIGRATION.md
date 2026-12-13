# Cerebras Inference migration

The hosted inference provider for Harness Agent and Reviewer is **Cerebras**, using
its OpenAI-compatible **Chat Completions** endpoint. It is **not** the Responses API.
The repository contains an adapter that translates the agent's function calls and
function results into the Chat format and validates Reviewer JSON output.

## Setup

1. Visit https://cloud.cerebras.ai/ and create a project API key. The
   organization's API Keys page is for key management; **do not** put that
   browser URL in `CEREBRAS_BASE_URL`.
2. Keep your existing ignored `.env`. Remove or comment the obsolete
   `GROQ_API_KEY`, `GROQ_BASE_URL`, `GROQ_MODEL`, `GROQ_EVAL_MODEL`,
   `GROQ_MIN_CALL_INTERVAL_S`, and `GROQ_MAX_REQUEST_TOKENS` settings.
3. Add the following **with a real key only in your local .env**:

```dotenv
CEREBRAS_API_KEY=<paste your key locally>
CEREBRAS_BASE_URL=https://api.cerebras.ai/v1
CEREBRAS_MODEL=qwen-3.8-27b
CEREBRAS_EVAL_MODEL=qwen-3.8-27b
CEREBRAS_MIN_CALL_INTERVAL_S=0
MAX_OUTPUT_TOKENS=2048
RUN_TIMEOUT_S=1200
# Optional: leave unset to preserve the full conversation/tool history.
# CEREBRAS_MAX_REQUEST_TOKENS=30000
```

**Never commit or paste your API key.** The `.env` file remains git-ignored.
Old `GROQ_*` values are intentionally **not** accepted as Cerebras credentials.
An old `OPENAI_API_KEY` is also not accepted; explicitly set `CEREBRAS_API_KEY`.

Run:

```bash
uv run shipharness doctor
uv run pytest platform/tests/unit/ab/test_cerebras.py platform/tests/unit/ab/test_clients.py \
  platform/tests/unit/test_config.py platform/tests/unit/test_doctor.py -q
make show-1
```

## Model selection and budget

The default model `qwen-3.8-27b` is available on Cerebras Shared
Inference and supports Chat Completions tool calling and JSON Schema structured
outputs. An alternative is `gpt-oss-120b`, also supported by the adapter.

The `prices.toml` entries use **Cerebras Developer list rates** for safe
worst-case cost reservations ($0.99 input / $1.49 output per million for
`qwen-3.8-27b`, $0.35 / $0.75 for `gpt-oss-120b`). Promotional/free
credits may cover some calls, but do not make cost limits automatically zero.

Cerebras rate limits depend on the **model and account**; inspect your project
settings. Free/trial access, remaining credit, and model availability are
not guaranteed by this patch. The defaults have **no fixed delay** and **no
7K-token Groq-specific context cap**. If you need throttling, configure
`CEREBRAS_MIN_CALL_INTERVAL_S` and, only when necessary,
`CEREBRAS_MAX_REQUEST_TOKENS`.

## Compatibility notes

Cerebras tools use `chat.completions.create(..., tools=[...])`; tool calls
are converted back to Harness's original event format. Tool execution still
passes through the existing sandbox and Pydantic validation. The Reviewer
uses Cerebras JSON Schema structured output and validates it locally against
the `Review` model, failing closed when output is malformed. Per-model
usage is read from Chat Completions `prompt_tokens` / `completion_tokens`
and recorded against existing cost caps.

Provider / model support is documented at:
- https://inference-docs.cerebras.ai/resources/openai
- https://inference-docs.cerebras.ai/capabilities/tool-use
- https://inference-docs.cerebras.ai/capabilities/structured-outputs
- https://inference-docs.cerebras.ai/support/rate-limits

The Pydantic credential field is named `cerebras_api_key` so an old provider-specific secret cannot be picked up through field-name fallback.
