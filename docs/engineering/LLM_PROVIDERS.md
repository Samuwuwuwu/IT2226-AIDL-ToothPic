# LLM endpoints

The default `openai_compatible` adapter streams Chat Completions and tool calls.
`LLM_PROVIDER` identifies the endpoint in traces. Set credentials in the root
`.env` and restart the API. The browser never receives the key.

```dotenv
LLM_PROVIDER=colab
LLM_ADAPTER=openai_compatible
LLM_BASE_URL=https://your-inference-endpoint/v1
LLM_MODEL=Qwen/Qwen3-4B
LLM_API_KEY=your-private-key
LLM_STREAM_OPTIONS={"include_usage":true}
```

The root example defaults to Cerebras. Legacy `CEREBRAS_*` settings are
fallbacks for Cerebras only. Optional compatibility settings include
`LLM_MAX_TOKENS_FIELD`, `LLM_REASONING_EFFORT`, `LLM_EXTRA_BODY` and
`LLM_DEFAULT_HEADERS`. Enable streaming usage only when supported.

## Local Ollama

Start Ollama with the model installed, then set:

```dotenv
LLM_PROVIDER=ollama
LLM_ADAPTER=openai_compatible
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_MODEL=qwen3:4b
LLM_API_KEY=ollama
LLM_REASONING_EFFORT=none
LLM_STREAM_OPTIONS={"include_usage":true}
```

The SDK needs a nonempty key. Omit reasoning effort if the installed version
does not support it. Slow local inference may require a larger
`AGENT_TIMEOUT_SECONDS`.

## Colab

The [serving notebook](../../notebooks/llm/serve_qwen3_colab.ipynb) pins vLLM and
Qwen revisions, checks the assigned GPU and requires a private key and ngrok
token. Its Nginx bearer-key check must remain in front of vLLM. The public
tunnel handles requests, so use synthetic or de-identified examples. Do not
publish keys, expose the raw vLLM port or store secrets in notebook output.
The notebook requires an interactive Colab session and must follow
[Colab resource restrictions](https://research.google.com/colaboratory/faq.html).
GPU availability varies. The Colab serving cells have not been run locally.

## Compare endpoints

```bat
services\api\.venv\Scripts\python.exe -m app.agent.evaluate --check-provider
services\api\.venv\Scripts\python.exe -m app.agent.evaluate --live --limit 1 --case report-explanation
services\api\.venv\Scripts\python.exe -m app.agent.evaluate --live --limit 1 --case report-explanation --profile .dev\qwen.env --profile .dev\other.env
```

The probe and live evaluation send requests to the configured endpoint.
Profiles belong in ignored `.dev/`. Results record model and provider.
Cost is estimated only when both token rates and their verified source are
configured. The local Qwen3 4B report check completed with a longer timeout,
but missed relevant-source checks. This single case does not establish
clinical quality.

## Native adapters

Implement the `Provider` protocol under
`services/api/app/agent/providers/` and register its factory there. Normalize
streamed tool calls and errors to the shared types. The runtime and frontend
remain provider independent.
