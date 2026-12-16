---
name: ToothPic
description: A cool blue-white design system for a dental-health prototype.
colors:
  accent: "#15717d"
  accent-hover: "#105e69"
  accent-soft: "#d8f0f2"
  lavender: "#e5e7f5"
  canvas: "#f0f6fb"
  canvas-deep: "#e6f0f7"
  surface: "#f8fbfe"
  raised: "#ffffff"
  recessed: "#dde7ef"
  ink: "#293541"
  secondary: "#4f6475"
  muted: "#546b7b"
  line: "#cbd9e3"
  danger: "#9c3942"
typography:
  display:
    fontSize: "1.375rem"
    fontWeight: 710
    letterSpacing: "-.035em"
  headline:
    fontSize: "1.2rem"
    fontWeight: 690
    lineHeight: 1.25
  body:
    fontFamily: '"Segoe UI Variable", "Segoe UI", system-ui, sans-serif'
    fontSize: ".95rem"
    lineHeight: 1.62
  label:
    fontSize: ".875rem"
    fontWeight: 660
  navigation:
    fontSize: ".75rem"
    fontWeight: 580
rounded:
  xs: "6px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "24px"
  tile: "13px"
  inset: "15px"
spacing:
  compact: "8px"
  regular: "12px"
  section: "16px"
  gutter: "clamp(16px, 4vw, 28px)"
components:
  button-primary:
    backgroundColor: "{colors.accent}"
    textColor: "{colors.raised}"
    rounded: "{rounded.md}"
    height: "2.625rem"
  button-primary-hover:
    backgroundColor: "{colors.accent-hover}"
  icon-button:
    rounded: "{rounded.md}"
    size: "44px"
  input-search:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    rounded: "{rounded.md}"
    height: "44px"
  bottom-navigation:
    textColor: "{colors.secondary}"
    typography: "{typography.navigation}"
    height: "66px"
  action-tile:
    textColor: "{colors.ink}"
    typography: "{typography.label}"
    rounded: "{rounded.tile}"
    height: "122px"
    padding: "14px 14px 12px"
  scan-object:
    textColor: "{colors.ink}"
    rounded: "{rounded.xl}"
    padding: "14px 14px 11px"
---

# Design System: ToothPic

## Overview

**Creative North Star: "Soft dimensional minimalism"**

ToothPic uses cool blue-white surfaces, dark slate text, and turquoise controls. Soft depth gives the scan frame and other interactive objects a tactile shape. Clinical text and record lists sit on quieter surfaces.

**Key Characteristics:**

- Cool blue-white canvas, turquoise accents, and lavender report graphics.
- Recessed wells, soft shadows, and crisp line icons.
- Short functional labels and readable long-form answers.

## Colors

- Use the Lake turquoise accent for primary actions, current navigation, links, and focus. Use pale cyan for the scan lens and light action surfaces.
- Reserve quiet lavender for report artwork and tiles. Use the danger ink for error text and the red button variant in destructive confirmations.
- Set slate ink on the blue-white canvas. Use secondary and muted slate for supporting text and placeholders. Use the muted blue line for dividers and borders.

## Typography

Use Segoe UI Variable with Segoe UI and system sans-serif fallbacks throughout. Keep the brand wordmark compact (1.375rem, 710), route titles centered (1.2rem, 690), and Care answers spacious (.95rem, 1.62 line height). Use smaller, medium-weight labels for navigation and actions.

## Layout

Center the shared page at up to 900px with 16-28px responsive gutters. Reading views cap at 680px and Records caps at 728px. Support mobile layouts from 360px. Home places action tiles below the scan frame on mobile and beside it from 680px. The report grid moves from two to three columns at 610px.

The 66px bottom navigation accounts for device safe areas and stays available across Home, Scan, Care, and Records. Focused report flows use a compact header with a back control. Care keeps the composer outside the scrolling thread.

## Elevation & Depth

Use the shared raised shadow on tiles, the Records toolbar, and the Care composer. Use the floating shadow for the scan body and PDF object. Inset highlights and a recessed cyan lens give the scan frame its depth. Use thin dividers between record rows and evidence items.

## Shapes

Use the Mantine 6-24px radius scale. Controls and report previews use the 12px default. The scan body uses 24px corners around a 15px lens, and action tiles use 13px corners. Keep icons simple with consistent outline strokes, then pair them with text or an accessible name.

## Components

- **Buttons and fields.** Use filled turquoise for the main action, light or subtle buttons for supporting actions, and the neutral button for cancellation. Keep 44px icon controls and search fields easy to reach and label them for assistive technology.
- **Bottom navigation.** Pair each icon with its destination label. Mark the current route with a turquoise top line, stronger text, and an active page state.
- **Scan frame and action tiles.** Use the framed tooth object for Scan and diagonally tinted surfaces for Care and PDF actions. Carry the scan frame between Home and Scan with a shared transition when motion is enabled.
- **Care and Records.** Keep the message composer raised with attachment and send or stop controls. Use plain rows for conversations, soft lavender previews for reports, and a bottom sheet for sources.
- **Interaction.** Use the turquoise keyboard focus ring and a short press response. Respect reduced motion for route and object transitions.

## Do's and Don'ts

- Keep authored interface copy to labels, actions, necessary instructions, status, and feedback.
- Use keyboard ASCII for authored interface text, including straight quotes and apostrophes, hyphens, and three periods for an ellipsis.
- State photo screening availability plainly and show source or page references where the app provides them.
