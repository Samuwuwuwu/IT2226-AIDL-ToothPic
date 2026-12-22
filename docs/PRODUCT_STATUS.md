# ToothPic capabilities and limitations

Last checked on 2026-12-21 against the local implementation. The [product goal and main UX principle](../PRODUCT.md) describe the intended experience. This record describes the current prototype and should be updated when its capabilities change.

| Area | Current capability and limitation |
| --- | --- |
| Detection | Scan accepts a local photo and displays experimental boxes and uncalibrated model scores when a compatible checkpoint is configured. The selected local checkpoint reached test mAP50 0.289 and image recall 0.596. Without a checkpoint Scan shows an unavailable state. Clinical validation and automatic photo quality assessment remain unavailable. See the [detection results](DETECTION_TRAINING.md). |
| Understanding | Care can answer questions using the team's educational sources and explain extracted findings from an attached PDF. The parser supports a limited set of text-based report layouts and recognized findings, visit timing, and risk text. Scanned PDFs and arbitrary layouts are unsupported. The report view shows findings and page references. Choosing a finding drafts a question for the user to send. |
| Affordability | Cost information is indexed, but the education tool excludes affordability entries. There is no fee calculator, verified subsidy eligibility calculation, or itemised estimate. |
| Access to care | Educational material can cover treatment categories. Clinic search, verified clinic details, directions, and appointment actions are unavailable. |
| Explore and records | Explore opens report review and drafts questions for the assistant. Conversations support streaming, cancellation, source references, and reopening. Records groups reports before chats. Reports are stored with a conversation. Removing a report leaves earlier messages and run evidence until the conversation is deleted. Independent health records, saved scans, and estimates are unavailable. |
| Home care | Educational material covers home-care product categories. The app has no verified product catalog, prices, or comparison workflow. |
| Accessibility and privacy | The interface includes keyboard controls, labelled actions, mobile layouts, and reduced motion support. Me offers a browser-local reading size preference and deletion of local conversation history. Multilingual assistance is unavailable. Selected report findings and messages are sent to the configured LLM endpoint. Raw PDFs and filenames are not retained. |

The bright primary action and camera dial have low white-text contrast.
Physical mobile keyboards, safe areas and other browser engines still need
device testing.

## ML research status

| Status | Capability |
| --- | --- |
| Implemented locally | Six-class CNN notebooks remain a baseline. Teacher adapters, HI BOGI caries evaluation, automated school pseudo-label selection and the candidate [annotation registry](data/DENTAL_REGISTRY.md) have local implementations. |
| Experimental | Teacher localization and pseudo-label selection have limitations. Acceptance scores do not establish clinical accuracy. The [school results](../ml/results/school_teacher_full_v1/README.md) and [HI BOGI evaluation](ml/HIBOGI_TEACHER_EVALUATION.md) record the measured scope. |
| Planned | Patient-verified splits, tooth-instance localization, structural assessment, condition-specific models and an assistant tool for photo findings. |

See the [dataset register](DATASETS.md) and [architecture](ARCHITECTURE.md)
for priorities and responsibility boundaries.

See the [target user experience](product/PRODUCT_EXPERIENCE.md) for the proposed screens and delivery priorities. The audit is a heuristic review. It records no task-based user study or physical mobile-device testing.
