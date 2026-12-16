# ToothPic target user experience

This is the proposed experience from the human-centred UX audit. It describes what each screen and journey should contain. The report example draws on the supplied sample report and the timeline uses hypothetical entries. See [Product status](PRODUCT_STATUS.md) for the capabilities available today and [Product](../PRODUCT.md) for the goal and main UX principle.

## Patient journey

The user starts with a photo, report, or question. The assistant can help throughout the journey using the context the user has already provided.

~~~mermaid
flowchart TD
    A["Photo, report or question"] --> B["Understand the concern"]
    B --> C["Explore treatment options"]
    B --> D["Explore costs"]
    B --> E["Find dental care"]
    C --> F["Review, save, share or pursue care"]
    D --> F
    E --> F
~~~

Keep the finding, its source, and the user's selected context connected across steps. Offer relevant next actions directly from the object. Users can also ask a question at any point.

## Home

Show a small set of actions based on the user's circumstances. Keep Home focused on the next useful action. The bottom navigation contains Home, Explore, a raised Camera action, Records, and Me.

| First-time user | Returning user |
| --- | --- |
| Check my teeth | Continue previous screening |
| Understand my dental report | Review my latest findings |
| Ask about a dental concern | Review my care options |
| Explore dental costs | Revisit saved cost estimates |

Only show returning-user actions when the corresponding saved information exists. Make the screening action clear about what the user will check. Keep report and question entry directly available.

## Camera workflow

1. **Prepare** - Show an acceptable dental photo with short instructions. Compare visible teeth and surrounding tissue with an example where teeth are obscured or lack detail.
2. **Capture or upload** - Offer camera capture and selection of an existing photo. Provide a way to retake or replace it.
3. **Review image quality** - Check the quality issues the system can detect. Explain the issue and how to take another photo when needed.
4. **Screen** - Show actual processing status and provide recovery if inference fails.
5. **Understand the result** - Show the screening observation, its source and limitations, and relevant next actions. A prediction of normal does not establish oral health.
6. **Continue to care** - Carry the screening context into education, treatment options, cost estimation, and clinic discovery.

## Explore and contextual assistance

Organise working services around patient intentions. Offer these direct actions as their workflows become available.

| Action | Opens |
| --- | --- |
| Understand a finding | A selected report or screening finding and its explanation |
| Explore treatment costs | A guided cost estimate |
| Find dental care | Location-aware clinic results |
| Improve my oral care | Relevant routines and oral-care aids |

Offer conversation from Home, Explore and relevant health records. Carry the selected finding or report into the conversation. Show actual response progress and allow cancellation.

### Answer presentation

| Information | Presentation |
| --- | --- |
| Condition explanation | Conversational text in plain language |
| Screening observation | Finding view with limitations and next actions |
| Treatment alternatives | Comparison view |
| Cost estimate | Itemised financial breakdown |
| Clinic search | Location-aware list or map with contact actions |
| Product recommendation | Comparison of relevant oral-care options |
| Urgency | Prominent status with an appropriate action |
| Evidence | Source references attached to the relevant information |

## Dental report

Show a reusable report with its date when available, the assessment stated in the report, suggested visit timing, and individual findings. Explain the supported PDF formats and limits before upload.

The following example follows the audit's illustrative report layout. Use values from the actual report when available and identify missing information.

~~~text
Dental report
29 September 2026

Assessment from report
Fair oral health
The report suggests a dental visit within the next few weeks.

Report findings
Caries           Lower teeth    [Understand]
Plaque           Lower teeth    [Understand]
Gum recession    Left side      [Understand]
Missing tooth    Upper teeth    [Understand]
Gum inflammation Gums           [Understand]

Explore next steps
[Treatment options] [Estimated costs]
[Find a clinic]     [Ask about this report]
~~~

Selecting **Understand** should open a contextual explanation for that finding. Retain the report and page reference. Make report actions available from the report itself and preserve access to the explanation later.

## Records

Show recent activity as a dated health timeline. Group related explanations and estimates under the report or screening that produced them. Provide access to each saved object and its related actions.

This timeline uses hypothetical records from the audit.

~~~mermaid
timeline
    title Recent activity
    8 December : Questions about oral care
               : Conversation
    12 December : Corporate dental report
                : Uploaded report
                : Report explanation
                : Treatment cost estimate
    16 December : Dental screening
                : Photo screening
~~~

In the app, show the newest activity first. Keep the report and related items connected. Give users clear controls to delete a conversation and manage independently saved health records.

## Costs and affordability

Guide the user through the treatment or procedure, preferred care setting, relevant residency and subsidy information, and applicable eligibility conditions and claim limits. Ask only for information needed for the estimate.

Show the estimated fees by item, potential subsidies, and remaining estimated out-of-pocket expense. Identify the source and effective date of the rules and fees. Show alternative care options where supported. Explain missing information and uncertainty before presenting an estimate as applicable to the user.

## Clinic discovery

Use the user's location or chosen area and relevant preferences to find verified clinic records. Offer list or map results with distance, accessibility, services, applicable subsidy schemes, opening hours, and contact information where available. Provide directions and appointment options when supported.

## Home care

Connect suggested routines and product categories to the user's concern. Explain why an option may be relevant and show sourced comparisons where available. Distinguish everyday oral-care support from care that requires a dental professional.

## Preferences and privacy

Offer optional language, location, accessibility, subsidy, and retention preferences. Ask for each detail when it helps the current task. Explain what is saved or sent, and provide controls to remove retained information. Preserve context across screens with the user's consent.

## Accessibility and emotional experience

| Area | Expected behaviour |
| --- | --- |
| Typography | Offer adjustable reading sizes and readable clinical explanations. |
| Controls | Label important actions and support keyboard and touch use. |
| Language | Use plain language and evaluate Chinese, Malay, and Tamil support. |
| Navigation | Keep back behaviour predictable and the next action visible. |
| Cognitive load | Show summaries first and reveal detail on request. |
| Errors | Explain the problem and how to recover. |
| Waiting | Show meaningful progress and allow cancellation where possible. |
| Privacy | Explain retention and provide removal controls. |

Use calm language and distinguish uncertainty from urgency. Explain when professional care is needed. Avoid unexplained confidence percentages and unsupported reassurance.

## Delivery priorities

| Priority | Work |
| --- | --- |
| P0 | Complete photo screening, report interpretation, sourced cost estimation, and verified clinic discovery. |
| P1 | Add guided Care entry, contextual actions, structured answers, connected health records, accessibility and privacy controls, and home-care comparisons. |
| P2 | Evaluate multilingual assistance and refine gestures and animation after the core journeys work. |

## Usability evaluation

Give participants a scenario without explaining the interface. Include older adults and test on physical mobile devices.

| Scenario | Observe |
| --- | --- |
| You notice something unusual on your teeth. | Can the user complete screening independently? |
| You receive an unfamiliar dental report. | Can the user explain its findings and next steps? |
| You are worried about treatment expenses. | Can the user obtain and understand an estimate? |
| You want an affordable dentist. | Can the user locate a suitable clinic? |
| You received a result previously. | Can the user retrieve it without help? |
| You submitted an unsuitable photo. | Can the user understand the issue and recover? |

Record task completion, time, navigation mistakes, assistance required, and comprehension. Use the observations to revise the experience.
