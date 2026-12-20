# ToothPic architecture

```text
apps/web/src/
  app/                        Route definitions, shell and Mantine theme
  features/                   Home, Scan, Care, Records, reports and development inspector
    care/                     Conversation queries and live response state
  services/api.ts             HTTP requests and SSE decoding

services/api/app/
  main.py                     FastAPI composition and health endpoint
  settings.py                 Root .env settings and defaults
  assistant/                  Conversation feature, including routes and run lifecycle
    api.py, service.py        HTTP adapter and feature startup/shutdown
    runs.py, store.py         Run cancellation, event persistence and SQLite
  agent/                      Model execution and tool contracts
    runtime.py, provider.py   Bounded loop and provider contract
    providers/                Provider adapters and registry
    tools/                    Typed implementations and explicit registry
    evaluate.py               Retrieval comparison and opt-in live checks
  dental/                     Dental logic usable outside the assistant
    knowledge.py, reports.py  Ingestion, search and PDF findings

ml/src/aidl_ml/                Reusable ML code and dataset tooling
  annotation/                 Teacher adapters, proposals, review and matching
  datasets/                   Image manifests and COCO/YOLO interchange
resources/                    Team knowledge sources and example reports
```

Other ToothPic features can mount their own FastAPI routers and call dental services directly. The assistant owns sessions, report attachments, messages and run traces. The agent runtime takes typed context and a tool registry, and depends on a provider interface. It has no dependency on FastAPI or SQLite.

## Conversation and evidence flow

`POST /api/v1/sessions/{id}/messages` saves the user message and opens an SSE response. The runtime passes the latest completed messages and attachment state to the configured OpenAI-compatible endpoint. The model can request one or more tools, inspect typed results, request another tool or finish. The runtime validates each call, runs tools sequentially, and sends back a `tool` message with the matching call ID. It reuses duplicate requests within the run and reserves the last model call for a final answer. The browser consumes POST streaming via `fetch`. Visible text deltas are transient. The final answer is saved after citation validation. Model reasoning fields are ignored.

The event envelope contains `run_id`, `type`, `timestamp` and `payload`. The run inspector reads persisted user-visible tool data, errors and metrics. Provider latency and any reported token counts are retained for each call. Run cost is only estimated when all calls report usage and both prices plus their verified source are configured. A stop request or stream disconnect cancels the run. On restart, interrupted runs become failed. SQLite permits one active run per conversation and commits each terminal state with its event and any assistant message. The dev server is intended for one local API process.

The database records which report revision a run used. After replacing or removing an attachment, old report-specific turns stay visible but are excluded from the model's history. Reports retain recognized lines and their page provenance. Raw PDFs, filenames and unselected PDF text are discarded. The sample parser handles a limited findings format and visit-timing text. OCR, arbitrary report layouts and clinical diagnosis are outside this release.

## Local ML workflow

The ML CLI reads folders or ZIPs into a manifest with source, split and
image-level label. A local teacher produces pixel-space proposals. The shared
pipeline maps phrases through the configured vocabulary and records model
revision, prompts and settings. The output includes canonical JSON, COCO and
optional review previews. The [school teacher pipeline](SCHOOL_TEACHER_PIPELINE.md)
also runs Qwen media screening and ToothVLM detection independently. Its
automated policy uses class thresholds, geometry and consistency checks to
select supplementary pseudo-labels. Raw predictions and rejected candidates
remain available. Original images and source splits remain unchanged.

Grounding DINO and Florence-2 load lazily from optional dependencies in the
ML environment. Neither adapter is exposed by the API. The existing
six-class classification experiments remain in the notebooks as a baseline.
See the [ML guide](../ml/README.md) for installation, pilot observations and
review instructions.

## Planned multi-condition analysis

The [dataset register](DATASETS.md) describes source priorities and annotation
formats. The planned flow has the following boundaries.

1. The [local registry](DENTAL_REGISTRY.md) groups candidate image families
   and preserves source labels, geometry and provenance. Establish coverage
   and patient-safe splits before evaluation.
2. Train and evaluate a pathology detector on verified source boxes or masks.
   HI BOGI supplies caries supervision. Lesi_Intraoral is a candidate for
   caries, calculus and oral lesion targets after its annotations are audited.
3. Develop tooth-instance localization and numbering with IOP-Compass masks.
   Hypodontia and missing tooth share one canonical detection class. Tooth
   presence, view and developmental context can support structural assessment
   where available. Missing detections alone cannot establish absence.
   Use condition-specific classifiers where labels and evaluation support them.
4. Keep school pseudo-labels separate as optional secondary supervision.
   Measure their effect against source-annotated holdouts. Preserve the
   original six-class CNN and its split protocol as a baseline.
5. In a future inference service, translate model outputs into structured
   findings with a class, geometry or tooth ID when available, model version,
   score and limitations. Extend the typed context and register a screening
   tool to expose supported findings for education and report interpretation.

Specialized trained models and app photo-inference integration remain planned.
The API should load compatible checkpoints with documented
preprocessing and mappings. Training stays in `ml/` and outside HTTP requests.
Keep ML GPU dependencies separate from the FastAPI environment.

## Knowledge input

The importer supports `OralHealthEducation`, `Dental Cost Info`, `ProductRecommendation`, `ReferralTreatment` and `SampleReportInterpretation`, with `.md` or `.txt` extensions. Existing chunk IDs take precedence. The other documents use section-based IDs, with a suffix for duplicate headings. The importer retains original chunk text, headings, categories, tagged keywords, example questions and any declared document-wide authority and review date. Each chunk has a SHA-256 content hash. An excerpt carries its chunk ID, source file, heading, rank and score to the model. The API resolves `[[id]]` markers against evidence retrieved in that run. This checks citation identity, while factual support still requires evaluation.

The cost document is indexed for future work. The education tool excludes entries in the affordability category because fee and eligibility data need independent verification and a deterministic calculator. The current registry exposes knowledge search and report findings. It includes no clinic lookup, live commercial catalog or photo-model predictor.

## Add a tool or feature

For a new agent tool, use `app/agent/tools/knowledge.py` as an example. Extend `ToolInput` with only the fields the model can choose. Put domain rules in the owning feature or dental module. Write an async handler that accepts validated inputs and `PatientContext`, and returns a `ToolResult`. Return structured data for unavailable or missing information. Return citable facts as `Evidence` with stable IDs and clear provenance. Register it in `app/agent/tools/registry.py`, and add a deterministic handler test plus one or more cases in `services/api/eval_cases.json`. The registry sends the new schema without changes to the execution loop. Keep fee calculations, patient eligibility and clinic records grounded in verified data owned by the relevant member.

For a standalone ToothPic feature, add a feature package with its own `APIRouter` and service functions, then mount its router from `app/main.py`. Connect React through `apps/web/src/services/api.ts`. Course ML training remains in `ml/` and stays out of HTTP request handling. An inference integration should only publish `Screening` context after loading a real compatible checkpoint with documented preprocessing and class mapping. `PatientContext` defines the typed handoff, and a future registered tool can expose the result with its model provenance and uncalibrated scores.
