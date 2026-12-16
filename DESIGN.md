---
name: ToothPic
description: Soft Dimensional Minimalism for a dental-health prototype.
colors:
  accent: "#15717d"
  cyan: "#19bddb"
  mint: "#00c6a6"
  on-accent: "#ffffff"
  accent-deep: "#115762"
  accent-soft: "#d9eeec"
  lavender: "#e5e9f5"
  canvas: "#eaf3f8"
  canvas-deep: "#e4eff5"
  surface: "#f8fcff"
  recessed: "#e0ebf1"
  ink: "#263946"
  secondary: "#465f6e"
  muted: "#536b79"
  line: "#ccdde5"
  danger: "#943841"
typography:
  display:
    fontSize: "1.625rem"
    fontWeight: 700
    letterSpacing: "-.036em"
  headline:
    fontSize: "1.25rem"
    fontWeight: 600
    lineHeight: 1.2
  body:
    fontSize: "1rem"
    lineHeight: 1.58
  label:
    fontSize: ".9375rem"
    fontWeight: 600
  navigation:
    fontSize: ".8125rem"
    fontWeight: 500
rounded:
  xs: "6px"
  sm: "10px"
  md: "14px"
  lg: "18px"
  xl: "28px"
  capsule: "999px"
spacing:
  compact: "8px"
  regular: "12px"
  section: "24px"
  gutter: "clamp(16px, 4vw, 28px)"
components:
  button-primary:
    backgroundColor: "{colors.cyan}"
    textColor: "{colors.on-accent}"
    rounded: "{rounded.capsule}"
    height: "max(44px, 2.75rem)"
  icon-button:
    rounded: "{rounded.capsule}"
    size: "max(44px, 2.75rem)"
  input-search:
    backgroundColor: "{colors.recessed}"
    textColor: "{colors.ink}"
    rounded: "{rounded.md}"
    height: "max(44px, 2.75rem)"
  bottom-navigation:
    textColor: "{colors.secondary}"
    typography: "{typography.navigation}"
    height: "max(76px, 4.5rem)"
---

# ToothPic design system

**Soft Dimensional Minimalism** uses luminous blue-white surfaces, dark slate text, and controlled cyan, mint, and teal accents. Apply depth where it explains how to interact. Use spacing, type, and grouping to organize dense reading.

## Surfaces

- **Flat** for findings, chat answers, settings descriptions, and lists. A single blue-grey divider can mark the boundary between adjacent rows.
- **Recessed** for fields, the composer, the segmented control track, and the camera cradle. Inset shadow and a faint lower edge suggest containment.
- **Raised** for primary actions and the selected segment. The upper-left edge catches light and a small blur toward the lower right establishes separation.
- **Floating** for dropdowns, confirmations, and source sheets. Use an opaque blue-white face with a soft shadow. Use a light slate scrim and subtle background blur when a task needs protected focus.
- Use soft directional gradients for the PDF and scan illustrations. Reserve lavender for reports. Primary actions use a bright cyan-to-mint face, a 4px light rim, and white text. Deep teal carries functional text and icon accents.

## Type and layout

Use Source Sans 3 across the app. Use 400 for reading, 500 for supporting labels, 600 for control labels and selected navigation, and 700 for headings. Keep reading text at 1rem with a line height of 1.58. Larger reading size scales rem units by 12.5%, including Mantine controls and portal content.

Center the main content at up to 48rem and reading views at up to 42rem, with 16-28px gutters. Let clinical and record text wrap. Keep patient-facing strings to labels, actions, necessary instructions, and feedback. Write them with keyboard ASCII.

The bottom navigation reserves its own space and pairs icons with labels. The current destination fills its icon in place with the label on the same baseline. The Camera sits in a curved recess, with space above the bar to clear the chat composer and space below the dial before its label. Focused screens use a back control. The conversation scrolls independently of its composer. The composer follows the visual viewport when a mobile keyboard opens.

## Controls and states

| Control | Use |
| --- | --- |
| Filled capsule | The primary action, such as choosing a PDF or sending a message. |
| Neutral raised capsule or circle | A separate action such as Cancel or Back. |
| Light or subtle | Inline and supporting actions such as Open conversation or Sources. Close, attachment, and menu controls use flat faces with visible hover and focus states. |
| Destructive | Reserve the filled danger button for the confirmation. Put initial entry points and error text in their local context. |
| Dropdowns | Use Mantine Select for a choice and Menu for commands. Keep options easy to scan, selected values visible, and Escape and arrow keys predictable. |
| Sheets and dialogs | Use the bottom sheet for sources and a centered dialog for confirmation. Keep the safer action first and restore focus to the trigger after dismissal. |

Keep tap targets at least 44px and press feedback inside the control's footprint. Primary capsules have a minimum height of 64px, 16px vertical padding and responsive horizontal padding up to 40px at the standard reading size. Their rim and shadow follow the same visible contour. Raised buttons change elevation on hover and press. Flat icon actions change ink tone. Fields keep the same neutral surface on pointer focus and show an outline for keyboard focus. A chosen dropdown value uses semibold text and a checkmark. Keyboard movement within the menu uses a slim marker beside the option. The recessed segmented control retains its sliding thumb. Use reduced motion to remove control movement and shared object animation while preserving selection feedback.

Align control labels and icons in the same center line. Where supported, trim the label's outer font leading to the cap and baseline edges. Icon containers use block SVGs to remove inline baseline spacing. Pointer navigation crossfades the two icon states in place. Keyboard navigation changes state immediately.

Use the spacing ramp for row heights, insets, icon gaps, and section breaks. Align dividers with row labels and center leading and trailing icons on the first text line. Use a neutral slate fill for selected text. In nested surfaces that follow the same contour, calculate the outer radius as the inner radius plus the inset. Dropdowns, the segmented control, report previews, and the scan housing use this relationship directly in CSS. Dropdown scrollbars overlay their viewport so both sides keep the same inset. Keep status areas, search, and sheet headers in place while their contents update. Use the shared Disclosure for source and trace rows.

Define shared color, elevation, typography, and sizing in the frontend tokens. Use the Mantine Styles API in the app theme for shared variants and states. Apply local classes for layout when use cases differ. Preserve outline icon consistency and provide accessible names for icon-only actions.
