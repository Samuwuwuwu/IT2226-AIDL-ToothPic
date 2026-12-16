# Assistant decisions and verification

Recorded 16 December 2026. These choices were implemented during the foundation work and remain provisional for team review. Ownership of later capabilities is for the team to assign.

| Decision | Alternatives and rationale | Verification |
| --- | --- | --- |
| Single bounded agent with a direct loop | A framework could provide orchestration and tracing. Multiple agents could distribute work but add coordination and extra model calls. One agent and one tool contract support independent capabilities while keeping the execution path readable. | Scripted-provider tests exercise sequential and batched calls, malformed inputs, repetition, failure, limits and cancellation. |
| Configurable OpenAI-compatible endpoint, with Cerebras as the backwards-compatible default | `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` describe the endpoint. Optional request fields allow model-specific reasoning and server options without changing the runtime. Native APIs need an adapter that implements the existing provider protocol. | Mocked streaming tests cover tool deltas, usage, request options and compatibility errors. Live Qwen3 checks are recorded in [provider setup](LLM_PROVIDERS.md). |
| Five completions, six tool attempts, 1,600 output tokens and 45 seconds per run by default | Allows a report lookup, educational retrieval and a final explanation, with room for a correction. An open-ended loop or large default token limit could use disproportionate compute. The client has at most one transport-level retry, and the total run timeout still applies. | Tests exercise stop, timeout, error and budget paths. Endpoint limits are provider and model dependent. |
| Local BM25 baseline, optional MiniLM and rank fusion | BM25 is cheap and transparent for clinical terms. CPU MiniLM is a small English-language 384-dimensional encoder, useful as a candidate for lay phrasing. Its context truncation motivates putting titles and examples first. Hybrid uses reciprocal rank fusion over the first 20 results from each ranker, with a constant of 60. A hosted vector database adds a deployment dependency for a small corpus. | `app.agent.evaluate` compares strategies on the same case labels. MiniLM's model card documents its [size and input length](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). |
| Page-anchored finding extraction before explanation | Sending the whole PDF to a model or extracting findings with another model would include more sensitive text and make findings harder to check. Finding labels and visit timing are selected locally from the sample layouts before the agent explains them. | Both sample PDFs and an instruction-bearing test PDF were checked. Broader report layouts need fixtures and a decision on OCR. |
| SQLite, fetch-based SSE and bounded history | An ORM, WebSocket server and unbounded transcript could support more elaborate use cases. Local SQLite transactions and POST streaming cover resumable sessions, tool events and Stop with fewer moving parts. History replays up to ten preceding messages by default. | Local API tests cover persistence, session deletion, report removal and cancellation. |

## Experiments for the team

Compare retrieval depth and ranking strategies against independently labelled questions. Compare model choices, tool descriptions, history limits, and tool-assisted versus direct answers using the same prompts. The current relevance labels and exact-term outcome checks are small engineering fixtures. They do not establish clinical validity, prompt-injection robustness or model quality. For provider features see the [tool protocol](https://inference-docs.cerebras.ai/capabilities/tool-use), [streaming](https://inference-docs.cerebras.ai/capabilities/streaming), [structured outputs](https://inference-docs.cerebras.ai/capabilities/structured-outputs), [OpenAI compatibility](https://inference-docs.cerebras.ai/resources/openai) and [error codes](https://inference-docs.cerebras.ai/support/error).

The team should review the model and release defaults, educational source review and supported report scope before widening use. For affordability, prefer verified structured data with effective dates from authorities such as the [MOH CHAS page](https://www.moh.gov.sg/managing-expenses/schemes-and-subsidies/chas/) before offering personalised estimates.

## Measured retrieval baseline

At `k=3`, five labelled queries against the supplied corpus gave the following results. The report-recession query returned its labelled general explanation with dense retrieval. Lexical did better on brushing, calculus and the context-expanded follow-up taken together. Keep the lexical default pending a larger independent set.

| Strategy | Mean recall@3 | Mean reciprocal rank@3 |
| --- | ---: | ---: |
| Lexical | 0.80 | 0.80 |
| Dense | 0.60 | 0.60 |
| Hybrid | 0.50 | 0.60 |

The baseline above measures retrieval only. The subsequent local Qwen tool and report checks are recorded in [provider setup](LLM_PROVIDERS.md); they do not establish clinical quality or commercial credit use.

## Local verification

During foundation verification, `setup-dev.bat` and `start-dev.bat` succeeded. `validate-local.bat` passed 14 API tests, 7 ML tests, Ruff and the TypeScript production build. Chrome exercised a real PDF upload, multistep tool use with a controlled provider, streamed responses, citations, trace inspection, reload, cancellation and deletion. The first browser run exposed a duplicate submission when the Send button changed to Stop. Separate button instances and a synchronous active-run guard corrected it. The rerun passed at desktop and mobile widths. The default startup path also showed the missing-key error without starting an agent run. Provider changes and subsequent verification are recorded in [provider setup](LLM_PROVIDERS.md).

## AI assistance record

Codex inspected the repository and current provider documentation, implemented the code on `feat/agentic-foundation` and added verification cases and this decision record. The assessed contributor should review the code, record the portions they understand and verify in their own log using `docs/AI_USE_LOG_TEMPLATE.md`, and decide which changes to commit under their own identity.
