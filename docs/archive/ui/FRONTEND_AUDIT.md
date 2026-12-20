# Frontend styling audit

> Historical archive. This document records a past experiment or audit.
> Its commands, counts and recommendations may be outdated. Use [Mantine guide](../../engineering/MANTINE_LLM_GUIDE.md), [DESIGN.md](../../../DESIGN.md) and [frontend notes](../../../apps/web/README.md) for current guidance.
> Original file `docs/FRONTEND_AUDIT.md` at `a7516bc`.

Reviewed on 2026-12-16 against `DESIGN.md` and the Mantine LLM guide.

## Ownership and changes

| Layer | Responsibility |
| --- | --- |
| `styles/tokens.css` and Mantine theme ramps | Shared color, type, spacing, radius, elevation and motion values. |
| `app/theme.ts` and `app/Theme.module.css` | Mantine variants, focus, hover, press, disabled and loading appearance. Variant classes come from the Styles API. |
| `styles/global.css` | Repeated list rows, disclosures and shared page layout. |
| Feature modules | Layout, reading measures and unique report and scan illustrations. |

The previous filled-button rule gave ordinary actions hero dimensions. The `hero` variant now owns the larger geometry. Standard `filled` actions use Mantine sizes. Both share the same bright face and white text, including Upload report in the empty records view.

Home uses the shared action variants and a real full-panel link for report entry. A touch test found that an earlier pseudo-element tap area did not reliably activate on mobile. Feature-specific press rules were removed. Navigation, controls and overlays use shared timing, and reduced motion remains supported.

The app shell coordinates the conversation viewport and navigation reservation. Focused routes hide navigation and provide a back action. The keyboard detection uses the difference between the layout and visual viewport heights.

## Motion and interaction pass

| Element | Start | Duration | Treatment |
| --- | --- | --- | --- |
| Route content | On route change | 180ms enter, 120ms exit | Motion coordinates the views. Focused tasks move 6px in the navigation direction. Other views crossfade. |
| Navigation icons | On selection | 120ms | In-place opacity crossfade. The camera stays centered in the recess. |
| Menus, selects and popovers | On open or close | 150ms enter, 100ms exit | The panel moves 0.25rem toward its anchor and scales to 98% as it fades out. The resolved placement sets the origin, including after a flip. |
| Buttons and fields | On interaction | 120ms | Shared tint, shadow or 1px press feedback. Hover requires a fine pointer. |

Keyboard route navigation changes immediately. Reduced motion removes movement and retains a short route fade. Mantine skips popup movement under reduced motion. Lists, menu rows and reading text have no staggered entrance because they are frequently used or need to remain easy to read. Navigation icons use diagonal gradients and drop shadows. Selected navigation icons use an inset shadow. Reports and chats share the 6rem empty-state icon treatment with the primary action gradient and inset color shading. The camera glyph stays unshadowed and its button shares the primary action material.

The popup panel and its contents enter together. Rows stay still so users can scan them immediately. On a recording, check the first opening frame and a select that flips above its trigger for any jump in origin. Rapid route changes and popup dismissal were checked in Chromium.

## Verification

`validate-local.bat` covers API tests and Ruff, the web TypeScript and production build, and ML data-audit tests. Chromium checks covered 320, 390, 768 and 1280px at standard and large reading sizes using synthetic API fixtures. Checks included touch entry, keyboard selection and segmented controls, field focus, dialog dismissal, source disclosure, upload loading, report-to-conversation navigation and simulated keyboard viewport changes. Rendered screens were inspected at mobile, tablet and desktop widths. Reduced motion was tested at tablet width and in the empty-records flow.

## Remaining limitations

- White text on the requested bright cyan-to-mint face has low contrast, approximately 2.2:1. This treatment was retained for primary actions and the camera dial.
- The production build reports a JavaScript chunk above 500 kB before compression.
- Physical mobile keyboards, safe areas and other browser engines still need device testing. The viewport threshold is a heuristic.
- Font trim depends on browser support. Browsers without it use the font's normal line box.
- Icon relief and popup placement still need review in other browser engines and on physical devices.
