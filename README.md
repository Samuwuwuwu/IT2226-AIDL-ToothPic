# ToothPic

ToothPic is a local IT2226 dental-health prototype for Singapore. Its conversation assistant looks up the team's oral-health materials and explains supported findings from an attached text-based PDF. Conversations, sources and run traces can be reopened and deleted.

The ML direction is multi-condition dental analysis. The original six-class
image classifier remains a separate baseline in `ml/`. The current detector
uses the six-class, teacher-free [ToothPic V2.1 dataset](docs/data/DENTAL_CANONICAL_V2_1.md);
its source access and rebuild status are in the [dataset guide](docs/data/DATASET_ACQUISITION.md).
The detector can be used through Scan when a local checkpoint is available.
Tooth localization and structural assessment remain planned. See the
[detection guide](docs/DETECTION_TRAINING.md), [dataset register](docs/DATASETS.md),
[architecture](docs/ARCHITECTURE.md) and [ML guide](ml/README.md).

The [ML workflow and current status](docs/ml/WORKFLOW_AND_STATUS.md) gives the current model
state, reproducibility limits, training and evaluation commands, and Scan
integration path. The [research chronology](docs/research/CHRONOLOGY_AND_EXPERIMENT_REGISTRY.md)
links historical experiments to their evidence.

Read the [product goal and main UX principle](PRODUCT.md), [target user experience](docs/product/PRODUCT_EXPERIENCE.md), and [dated capability and limitations register](docs/PRODUCT_STATUS.md).

## Start on Windows

Requires Python 3.11+ and Node.js 22+.

```bat
setup-dev.bat
copy .env.example .env
start-dev.bat
```

The root `.env.example` selects Cerebras by default. Set `LLM_API_KEY` and the matching `LLM_PROVIDER`, `LLM_BASE_URL` and `LLM_MODEL` to use another OpenAI-compatible endpoint. With no key you can still manage conversations and attach reports. The API stays bound to localhost. Open [ToothPic](http://localhost:5173) or check [API health](http://127.0.0.1:8000/api/v1/health). Ctrl+C stops both dev servers.

Use synthetic or de-identified example documents. Selected report findings and conversation messages are sent to the configured LLM endpoint during a run. The local development database is `.dev/toothpic.sqlite3`. Deleting a conversation removes its messages, active report findings and run trace from the app. Removing a report removes the active attachment, while earlier messages and traces retain their evidence until the conversation is deleted.

## Import knowledge

The five supplied documents in `resources/knowledge/` are indexed at API startup. For another copy, set `AGENT_KNOWLEDGE_DIR` in `.env` to that directory, retain the original document names and chunk markers or headings, and restart. The importer accepts one `.md` or `.txt` per document. Details and configuration are in the [architecture guide](docs/ARCHITECTURE.md).

## Validate and evaluate

```bat
validate-local.bat
services\api\.venv\Scripts\python.exe -m app.agent.evaluate --strategy lexical
services\api\.venv\Scripts\python.exe -m pip install -e "services/api[dense]"
services\api\.venv\Scripts\python.exe -m app.agent.evaluate --strategy all
services\api\.venv\Scripts\python.exe -m app.agent.evaluate --live --limit 1 --case report-explanation
```

The `dense` extra runs CPU embeddings. It downloads public weights on first use and caches them under `.dev/embeddings/`. Set `AGENT_RETRIEVAL_STRATEGY` to `dense` or `hybrid` to use it in the app. Only `--live` makes LLM calls. It requires a key and runs at most the specified number of cases. Use `--model` to compare models against the same cases, or `--check-provider` to verify streaming tool support. Results go to `.dev/evaluations/` unless `--output` is passed.

See [LLM provider setup](docs/engineering/LLM_PROVIDERS.md) for local Ollama and the authenticated Colab Qwen serving notebook.

## Lecturer demonstration

1. Choose **Ask a question** on Home, ask `Why do my gums bleed when brushing?` and open the answer's sources.
2. Choose **Explain a report** on Home and upload the `T02_` sample from `resources/samples/`. Open the gum recession finding and send the drafted question. Use **Conversation options** > **Run inspector** to compare the page-numbered finding with the retrieved evidence.
3. Start another conversation, return to the first through **Records** and reopen its run. Delete the demonstration conversations after use.

The repository also includes [frontend notes](apps/web/README.md), [architecture and extension instructions](docs/ARCHITECTURE.md), [proposed decisions](docs/engineering/ASSISTANT_DECISIONS.md), the [dataset register](docs/DATASETS.md), [ML notes](ml/README.md) and [contribution guidance](docs/contributions/CONTRIBUTING.md).

The [documentation index](docs/README.md) groups product, data and engineering
guides.
