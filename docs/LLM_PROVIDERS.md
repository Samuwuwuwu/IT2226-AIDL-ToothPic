# LLM endpoints

The agent uses the adapter selected by `LLM_ADAPTER`. The runtime and tools depend only on the `Provider` protocol. The default `openai_compatible` adapter accepts streamed Chat Completions and function tools and returns normalized text, usage and tool-call deltas. `LLM_PROVIDER` is the trace label such as `cerebras`, `ollama` or `colab`; it is separate from adapter selection.

## Configure an endpoint

Set these server-side in the repository root `.env` and restart the API:

```dotenv
LLM_PROVIDER=colab
LLM_ADAPTER=openai_compatible
LLM_BASE_URL=https://your-inference-endpoint/v1
LLM_MODEL=Qwen/Qwen3-4B
LLM_API_KEY=your-private-key
LLM_STREAM_OPTIONS={"include_usage":true}
```

`LLM_BASE_URL` should include the OpenAI-compatible API prefix, usually `/v1`. Replace the example key with the endpoint's private key. The browser does not receive the API key. Do not use a key in a browser request or check `.env` into Git.

Optional request compatibility settings:

- `LLM_MAX_TOKENS_FIELD`: `max_tokens` or `max_completion_tokens` (default depends on provider; Cerebras uses its existing `max_completion_tokens` setting).
- `LLM_REASONING_EFFORT`: a provider/model-specific reasoning level passed through as `reasoning_effort`.
- `LLM_EXTRA_BODY`: a JSON object merged into the provider's request body for extra model parameters.
- `LLM_STREAM_OPTIONS`: a JSON object passed to the streaming request. Set `{"include_usage":true}` only when the endpoint supports streaming usage chunks.
- `LLM_DEFAULT_HEADERS`: a JSON object of additional HTTP headers for endpoints with extra header requirements.

The endpoint must implement the Chat Completions streaming and tool-call contract. `--check-provider` sends a small streamed tool-call probe and fails with a compatibility message if the endpoint rejects the request or does not return a parsed function call:

```bat
services\api\.venv\Scripts\python.exe -m app.agent.evaluate --check-provider
```

The capability check makes one model request. Normal application startup does not make a probe request. Some compatible endpoints differ on request fields; configure the token field and optional fields to match the server.

### Add a native provider adapter

Keep the runtime and tool contracts unchanged. Add a module under `services/api/app/agent/providers/` that implements `Provider.complete(messages, tools, on_delta)` and returns the shared `Completion` and `Call` data types. Stream visible text through `on_delta`, normalize provider tool-call fragments into complete calls, and map transport, authentication, model and compatibility failures to `ProviderError`. Add a factory and register it with `register_provider_adapter` in `app.agent.providers`. Then set `LLM_ADAPTER` to the registered adapter key and `LLM_PROVIDER` to the trace label. Keep credentials server-side in `LLM_API_KEY` or add explicit settings for that adapter. Import and register new modules from `app/agent/providers/__init__.py`; the FastAPI routes, `Agent`, tools and frontend remain provider independent.

## Local Ollama

Start Ollama, make sure the model is installed, then set:

```dotenv
LLM_PROVIDER=ollama
LLM_ADAPTER=openai_compatible
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_MODEL=qwen3:4b
LLM_API_KEY=ollama
LLM_REASONING_EFFORT=none
LLM_STREAM_OPTIONS={"include_usage":true}
```

The local Ollama OpenAI-compatible API requires a nonempty SDK key but ignores its value. Streaming usage is opt-in. `reasoning_effort=none` requests non-thinking mode when supported by the installed Ollama version; omit it to use the model default. See the [Ollama compatibility documentation](https://github.com/ollama/ollama/blob/main/docs/api/openai-compatibility.mdx). Slow CPU inference may need a larger `AGENT_TIMEOUT_SECONDS` (default 45).

## Google Colab

Open [`notebooks/llm/serve_qwen3_colab.ipynb`](../notebooks/llm/serve_qwen3_colab.ipynb) in Google Colab and run its cells in order. It installs pinned vLLM, inspects the assigned GPU, serves Qwen3-4B with tool parsing, requests a private API key and an [ngrok account authtoken](https://dashboard.ngrok.com/get-started/your-authtoken), and creates an ngrok HTTPS tunnel. Nginx checks the bearer key for every request path before forwarding to vLLM; vLLM also checks the key on its `/v1` endpoints. The endpoint stops working when the runtime or tunnel exits.

The notebook targets a 4B model in FP16 on a 16 GB T4 or larger GPU. Colab accelerator assignment is dynamic and varies by account, region and availability, so inspect the assigned GPU in each session. If VRAM is constrained, change `MODEL_ID` to `Qwen/Qwen3-4B-AWQ`; vLLM reads its AWQ config and selects 4-bit weights. The notebook pins vLLM 0.9.0 and model revisions. Its Qwen3 reasoning parser supports `enable_thinking=false`; the Hermes parser handles tool calls. The notebook uses the V0 engine for this pinned configuration.

[vLLM GPU requirements](https://docs.vllm.ai/en/v0.9.0/getting_started/installation/gpu.html) and the [vLLM quantization matrix](https://docs.vllm.ai/en/v0.9.0/features/quantization/supported_hardware.html) list Turing and AWQ support. vLLM was selected because [Qwen's deployment guide](https://github.com/QwenLM/Qwen3/blob/main/docs/source/deployment/vllm.md) documents Qwen3 tool parsing directly. [llama.cpp's server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) also supports OpenAI-style tools using Jinja templates and serves quantized GGUF models; it would require a separate GGUF and template path here. Hardware support does not guarantee a given Colab runtime has enough free VRAM.

Use only synthetic or de-identified dental examples with a shared temporary endpoint. The [ngrok agent](https://ngrok.com/docs/gateway/agent/cli) supports streaming SSE; [Cloudflare Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) do not. The Nginx bearer-key check is required and must remain in front of vLLM. The notebook disables ngrok HTTP inspection. Do not expose the raw vLLM port or share the key in a notebook output or source file. ngrok terminates public HTTPS, so treat it as a third party that handles the request. Review [ngrok limits](https://ngrok.com/docs/pricing-limits) for the account in use.

Follow the [Colab resource restrictions](https://research.google.com/colaboratory/faq.html). Managed runtimes may not host unrelated web services, and free runtimes without a positive compute-unit balance restrict bypassing the notebook UI to interact primarily via a web UI. Keep the notebook interactive and use an approved GPU host for external or sustained serving when Colab rules do not permit the session.

## Usage and evaluation

Runs retain `provider` and `model` in their trace configuration. The evaluation output also records those labels. Repeat `--model` to compare models exposed by the same endpoint:

```bat
services\api\.venv\Scripts\python.exe -m app.agent.evaluate --live --limit 1 --case report-explanation --model qwen3:4b --model qwen3:8b
```

Each invocation writes a timestamped JSON file under `.dev/evaluations/` by default. This is an engineering comparison, not a measure of clinical quality.
To compare different endpoints, create private `.env` files under the ignored `.dev/` directory, each with its own `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` and any request options or verified prices. Repeat `--profile`:

```bat
services\api\.venv\Scripts\python.exe -m app.agent.evaluate --live --limit 1 --case report-explanation --profile .dev\qwen.env --profile .dev\other.env
```

Profiles replace the root `.env` for evaluation; process environment variables still take precedence. Comparisons use the same cases, corpus and retrieval settings and run sequentially. A `--model` override with a different model drops the configured pricing to avoid applying another model's rates. Use `--output` to name the result file.

Token counts are kept when the stream returns usage. Cost estimates remain absent by default. To estimate cost, configure both `LLM_INPUT_USD_PER_MILLION` and `LLM_OUTPUT_USD_PER_MILLION` and identify the verified rates in `LLM_PRICING_SOURCE`. Local or Colab inference with no price settings records usage without assigning commercial API charges.

The earlier `CEREBRAS_API_KEY`, `CEREBRAS_MODEL`, `CEREBRAS_*_USD_PER_MILLION` and `CEREBRAS_PRICING_SOURCE` variables remain fallback inputs when `LLM_PROVIDER` is unset or set to `cerebras`. Other provider labels never inherit a Cerebras key or pricing.

## Verification status

`validate-local.bat` passed 26 API tests, Ruff, the TypeScript production build and 7 ML tests. The notebook JSON and Python cells passed a local syntax check.

The provider transport tests use mocked OpenAI-compatible streams. A live local Ollama `qwen3:4b` probe passed streaming and structured tool calling. The model ran on CPU. A `report-explanation` run with a 512-token output limit executed `get_report_findings` but ended with `length` (`incomplete_response`). With the default 1,600-token output limit and a 600-second timeout, a second run completed in 447 seconds and executed `get_report_findings` followed by `search_oral_health_knowledge`. Tool selection, citation validity and the task check passed; the relevant-source and report-citation checks failed. Usage was 4,698 prompt and 1,773 completion tokens. No commercial price was configured. These single-case results do not establish clinical quality.

The Colab notebook source is syntax-checked locally. Its GPU allocation, ngrok tunnel and server cells require an interactive Google Colab runtime and have not been executed here.
