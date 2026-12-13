# Groq API 迁移与测试指南

This patch redirects the active model API to Groq while preserving OpenAI's
Python SDK as an OpenAI-compatible client. Historical OpenAI course results and
fixture names are intentionally preserved.

## WSL setup

```bash
cd ~/shipharness
git fetch origin
git switch feat/groq-api-migration
cp .env.example .env
# Edit .env and set GROQ_API_KEY=gsk_... (never commit this file).
uv sync --group dev
uv run shipharness doctor
uv run pytest platform/tests/unit/test_groq_integration.py -v
uv run pytest platform/tests/unit/test_config.py -v
```

Default agent and reviewer model: `openai/gpt-oss-20b`. Set both
`GROQ_MODEL` and `GROQ_EVAL_MODEL` to `openai/gpt-oss-120b` if your
Groq account allows it. Check https://console.groq.com/docs/models and
https://console.groq.com/docs/rate-limits before starting.

## Demo and Assignment

Follow `section-1-instructions/demo/README.md` after doctor succeeds.
Run Bare and Harness arms with the same model; keep `MAX_CONCURRENCY=1`
and `MAX_OUTPUT_TOKENS=2048` for initial Free-plan testing.
LangSmith is still independent. Groq's Free plan is rate limited.

## Compatibility

- All production OpenAI SDK constructors now use Groq's base URL.
- Groq Responses API rejects `store`, so requests omit `store=False`.
- Agent replay of tool calls and function_call_output stays unchanged.
- Class profile no longer requests the OpenAI Fast service tier.
- Groq `responses.parse(text_format=Review)` structured output and
  function calling need a real-key live test before trusting reviewer decisions.
- Existing accounting uses reference API list prices conservatively, even when
  Free quota causes no actual charge; historical model prices remain available.
- Legacy internal `openai_*` settings fields remain for existing fixtures.
  New `GROQ_API_KEY`, `GROQ_MODEL`, `GROQ_EVAL_MODEL` take precedence.

## Troubleshooting

| Error | Check |
| --- | --- |
| 401/403 | Groq key is set in .env |
| 404 | Model ID and account access, GET /openai/v1/models |
| 400 store | Old version is sending unsupported store argument |
| 400 service tier | Avoid OpenAI fast/flex tier options |
| 429 | Groq Free rate and token limits; reduce concurrency |
| Reviewer error | Check structured-output support; never invent verdict |
| Price error | Add model pricing in platform/config/prices.toml |
| LangSmith error | LANGSMITH_API_KEY is separately required |
| Docker/WSL | Check Docker Desktop WSL2 integration |

Provider reference: https://console.groq.com/docs/responses-api .
