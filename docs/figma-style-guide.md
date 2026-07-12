# DQI Figma Style Guide

## Pages
- `01 Foundations`
- `02 Components`
- `03 Dashboard`
- `04 Data Views`
- `05 States`
- `06 Responsive`

## Foundations
- Color styles:
  - `Brand / Primary`
  - `Brand / Secondary`
  - `Brand / Accent`
  - `Semantic / Success`
  - `Semantic / Warning`
  - `Semantic / Danger`
  - `Surface / Background Dark`
  - `Surface / Card Dark`
  - `Text / Primary Dark`
  - `Text / Secondary Dark`
  - `Text / Muted Dark`
- Text styles:
  - `Display / 48 / Bold`
  - `H1 / 36 / Bold`
  - `H2 / 30 / Bold`
  - `H3 / 24 / Semibold`
  - `Body LG / 18 / Regular`
  - `Body / 16 / Regular`
  - `Small / 14 / Medium`
  - `Caption / 12 / Medium`
  - `Button / 14 / Semibold`
- Effects:
  - `Shadow / Small`
  - `Shadow / Medium`
  - `Shadow / Large`
  - `Shadow / Glass`
- Radius tokens:
  - `Input / 14`
  - `Card / 16`
  - `Dialog / 20`
  - `Badge / Full`

## Components
- Buttons:
  - Primary
  - Secondary
  - Outlined
  - Ghost
  - Danger
  - Success
  - Icon
- Inputs:
  - Default
  - Focus
  - Error
  - Disabled
- Navigation:
  - Sidebar item default
  - Sidebar item active
  - Top bar metadata cluster
- Cards:
  - KPI card
  - Insight card
  - Table card
  - Empty state card

## Dashboard Frames
- Desktop frame: `1440 x 1024`
- Laptop frame: `1280 x 900`
- Tablet frame: `834 x 1194`
- Mobile frame: `390 x 844`

## Auto Layout Rules
- Page vertical gap: `32`
- Section gap: `24`
- Card internal padding: `24`
- Control gap: `12`
- Button horizontal padding: `16`

## Prototyping Notes
- Use `Smart Animate` sparingly
- Keep transitions between `160ms` and `220ms`
- Use opacity and y-offset only for list reveals
- Avoid decorative motion on charts

## Handoff Notes
- All components should expose color, state, and size variants
- Define minimum 44px touch targets in component descriptions
- Tag components with accessibility notes and keyboard behaviors
