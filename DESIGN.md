---
name: ToothPic
description: Soft Dimensional Minimalism for a dental-health prototype.
---

# ToothPic design system

**Soft Dimensional Minimalism** uses luminous blue-white surfaces, dark slate text, and controlled cyan, mint, and teal accents. Apply depth where it explains how to interact. Use spacing, type, and grouping to organize dense reading.

## Surfaces

Offset elevation shadows toward the bottom right. Keep surface highlights along the upper edge.

- **Flat** for findings, chat answers, settings descriptions, and lists. A single blue-grey divider can mark the boundary between adjacent rows.
- **Recessed** for fields, the composer, the segmented control track, and the camera cradle. Inset shadow and a faint lower edge suggest containment.
- **Raised** for actions, the camera dial and the selected segment. A small blur establishes separation.
- **Floating** for dropdowns, confirmations, and source sheets. Use an opaque blue-white face with a soft shadow. Use a light slate scrim and subtle background blur when a task needs protected focus.
- Use soft directional gradients for the PDF and scan illustrations. Reserve lavender for reports. Primary actions use a cyan-to-mint face and white text or icons. The camera dial and primary actions share the neutral raised action's elevation. Deep teal carries functional text and icon accents.

## Type and layout

Use Onest across the app. Give labels and headings more weight than reading text. The reading-size preference scales text and controls, including content in sheets and dialogs.

Center main content and use a narrower measure for reading views. Let clinical and record text wrap. Keep patient-facing strings to labels, actions, necessary instructions, and feedback. Write them with keyboard ASCII.

The bottom navigation reserves its own space and pairs icons with labels. The current destination fills its icon in place with a subtle inset shadow and the label on the same baseline. The Camera sits in a curved recess, with space above the bar to clear the chat composer and space below the dial before its label. Focused screens use a back control. The conversation scrolls independently of its composer. The composer follows the visual viewport when a mobile keyboard opens.

## Styling ownership

- [Global tokens](apps/web/src/styles/tokens.css) define the palette, elevation, focus and motion foundations. Keep component dimensions and artwork-specific colors with their owners.
- [Mantine theme](apps/web/src/app/theme.ts) defines variants, state styles and the type, space and radius scales. Use the Styles API to customize Mantine controls. Theme CSS is private to the theme.
- [Shared components](apps/web/src/components/) own recurring anatomy and interaction. Keep navigable rows and tiles as links, disclosures as native details, and confirmations as Mantine dialogs. Use a separate Mantine control for selection when a workflow needs it.
- Feature CSS owns placement, spacing between sections and unique presentation. Report search and grid layout, the Home report well and scan housing, the conversation composer, and the camera cradle stay local. The shell reserves navigation space and coordinates the mobile conversation viewport.

## Controls and states

| Control | Use |
| --- | --- |
| Filled capsule | Ordinary primary actions, including sending a message and uploading from an empty list. |
| Hero capsule | Large entry actions, such as explaining a report or choosing a PDF. |
| Neutral raised capsule or circle | A separate action such as Cancel or Back. |
| Light or subtle | Inline and supporting actions such as Open conversation or Sources. Close, attachment, and menu controls use flat faces with visible hover and focus states. |
| Destructive | Reserve the filled danger button for the confirmation. Put initial entry points and error text in their local context. |
| Dropdowns | Use Mantine Select for a choice and Menu for commands. Keep options easy to scan, selected values visible, and Escape and arrow keys predictable. |
| Sheets and dialogs | Use the bottom sheet for sources and a centered dialog for confirmation. Keep the safer action first and restore focus to the trigger after dismissal. |

Keep tap targets at least 44px and press feedback inside the control's footprint. Ordinary primary buttons use the Mantine size scale. Use the hero capsule for prominent entry actions. An illustrated hero has one focus and click target for the artwork and the action label. Primary and neutral raised actions share elevation changes and pressed shadows. Neutral raised actions also change text color. Ghost actions use a faint neutral hover surface. Fields keep the same neutral surface on pointer focus and show an outline for keyboard focus. A chosen dropdown value uses semibold text and a checkmark. Keyboard movement within the menu uses a slim marker beside the option. The recessed segmented control retains its sliding thumb. Use reduced motion to remove control movement and shared object animation while preserving selection feedback.

Align control labels and icons in the same center line. Where supported, trim the label's outer font leading to the cap and baseline edges. Icon containers use block SVGs to remove inline baseline spacing. Pointer navigation crossfades the two icon states in place. Keyboard navigation changes state immediately.

Use the spacing ramp for row heights, insets, icon gaps, and section breaks. Align dividers with row labels and center leading and trailing icons on the first text line. Use a neutral slate fill for selected text. In nested surfaces that follow the same contour, calculate the outer radius as the inner radius plus the inset. Dropdowns, the segmented control, report previews, and the scan housing use this relationship directly in CSS. Dropdown scrollbars overlay their viewport so both sides keep the same inset. Keep status areas, search, and sheet headers in place while their contents update. Use the shared Disclosure for source and trace rows. Report links carry the same title and destination in Recent, the Records list and the report grid. The row and tile presentations follow their parent layout. Empty states pair a short heading or message with an optional recovery action. Preserve loading announcements and error alerts.

Use shared press timing and easing for controls and navigation. Motion coordinates route exits and entrances, with a short directional offset for focused tasks. Keyboard navigation changes views immediately and reduced motion retains only the fade. Use the shared route, popup, dialog, sheet and object transitions in [the motion module](apps/web/src/styles/motion.ts). Popovers, menus and selects share an origin based on their resolved placement. Nav icons use subtle diagonal gradients and drop shadows. Selected navigation icons use an inset shadow. Empty-state icons share the primary action's cyan-to-mint gradient with subtle inset shading. Feature illustrations retain their individual colors. Preserve outline icon consistency and provide accessible names for icon-only actions.
