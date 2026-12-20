# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

ToothPic is an IT2226 dental-health prototype for people in Singapore, including older adults. It is designed for someone who notices a dental concern, receives a report, or is deciding how to access care.

## Product Goal

Help people move from a dental concern to an informed care decision. The intended journey covers four needs

- **Detection** - Understand what a dental photo may show and when a new photo is needed.
- **Understanding** - Make sense of findings, uncertainty, and appropriate next steps in plain language.
- **Affordability** - Explore sourced treatment cost estimates and potential Singapore subsidy support.
- **Access to care** - Find suitable dental care and act on a next step.

The goal is to help users understand and access care while keeping clinical decisions with dental professionals. See the [current capabilities and limitations](docs/product/PRODUCT_STATUS.md) for what the prototype supports today.

The intended detection workflow supports multiple visible conditions and their
locations in one photo. Specialized models may provide pathology findings,
tooth locations and structural assessments when the evidence supports them.
Structured findings would carry their source and uncertainty into report
interpretation and educational conversations. Scan can display experimental
findings when a compatible local checkpoint is configured. The results require
professional assessment and do not establish a diagnosis.
The [dataset register](docs/data/DATASETS.md) describes the supervision priorities.

The [target user experience](docs/product/PRODUCT_EXPERIENCE.md) specifies the proposed screens, actions, timeline, and journeys.

## Main UX Principle

**Carry the user's concern forward to a clear, manageable next step.**

Start from the photo, report, or question the user provides. Keep its context and source connected as the user explores findings, education, treatment options, costs, and care. Give users direct actions for common tasks and offer conversation when it helps. Avoid asking them to repeat information already provided.

Apply the principle by showing the main finding or summary first, with detail and evidence available on demand. Use plain language, readable controls, and predictable navigation. Separate uncertainty from urgency, explain what is known, and avoid presenting a screening prediction as a diagnosis or a normal result as proof of oral health.

## Success Criteria

Evaluate the journey with task-based usability sessions, including older adults. Observe whether users can complete the task independently, explain the result and next step, recover from an unsuitable photo or failed upload, and find prior information. Record completion, time, navigation mistakes, assistance needed, and comprehension.

## Brand Commitments

Use ToothPic in the interface. Keep copy to labels, actions, and feedback people need. Use keyboard ASCII for authored interface text.

## Accessibility & Inclusion

Support keyboard controls, reduced motion, readable clinical content, and mobile layouts from 360 px.
