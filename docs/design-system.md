# DQI App Design System

## 1. Full Design System

### Product Direction
- Product personality: premium, modern, calm, analytical, trustworthy
- Visual references: Linear information density, Stripe polish, OpenAI clarity, Apple restraint, Notion legibility
- UX principles:
  - Keep all analysis actions obvious and reversible
  - Prioritize scanability before decoration
  - Use elevation and spacing, not noise, to create hierarchy
  - Preserve fast comprehension for data-heavy views
  - Respect WCAG AA contrast for text and controls

### Layout Foundation
- App shell:
  - Sticky top context bar
  - Left navigation workspace
  - Wide content canvas
  - Card-based sections with consistent elevation
- Grid:
  - Desktop: 12-column behavior with 24px gutters
  - Tablet: 8-column behavior with 20px gutters
  - Mobile: 4-column behavior with 16px gutters

## 2. Color Palette

### Core Brand Colors

| Token | HEX | RGB | HSL | Recommended Usage |
|---|---|---:|---:|---|
| Primary | `#5B8CFF` | `91, 140, 255` | `222, 100%, 68%` | Primary actions, focus states, KPI emphasis |
| Secondary | `#14B8A6` | `20, 184, 166` | `173, 80%, 40%` | Supporting actions, charts, positive analytical accents |
| Accent | `#8B5CF6` | `139, 92, 246` | `258, 90%, 66%` | AI insights, highlights, secondary visual storytelling |
| Success | `#22C55E` | `34, 197, 94` | `142, 71%, 45%` | Positive status, success states, healthy metrics |
| Warning | `#F59E0B` | `245, 158, 11` | `38, 92%, 50%` | Warnings, moderate risk, caution tags |
| Danger | `#EF4444` | `239, 68, 68` | `0, 84%, 60%` | Errors, destructive actions, critical quality issues |
| Info | `#38BDF8` | `56, 189, 248` | `197, 93%, 60%` | Informational banners, helper content |

### Dark Theme Surfaces

| Token | HEX | RGB | HSL | Recommended Usage |
|---|---|---:|---:|---|
| Background | `#0F172A` | `15, 23, 42` | `222, 47%, 11%` | Main app background |
| Surface | `#111827` | `17, 24, 39` | `221, 39%, 11%` | Major panels and containers |
| Card | `#1E293B` | `30, 41, 59` | `215, 33%, 17%` | Cards, widgets, visual grouping |
| Sidebar | `#0B1220` | `11, 18, 32` | `219, 49%, 8%` | Navigation container |
| Navbar | `#111827` | `17, 24, 39` | `221, 39%, 11%` | Top context bar |

### Light Theme Surfaces

| Token | HEX | RGB | HSL | Recommended Usage |
|---|---|---:|---:|---|
| Background | `#F8FAFC` | `248, 250, 252` | `210, 40%, 98%` | Main light canvas |
| Surface | `#FFFFFF` | `255, 255, 255` | `0, 0%, 100%` | Elevated sections |
| Card | `#FFFFFF` | `255, 255, 255` | `0, 0%, 100%` | Cards and forms |
| Sidebar | `#F1F5F9` | `241, 245, 249` | `210, 40%, 96%` | Navigation areas |
| Navbar | `#FFFFFF` | `255, 255, 255` | `0, 0%, 100%` | Top navigation |

### Text and Divider Colors

| Token | HEX | RGB | HSL | Recommended Usage |
|---|---|---:|---:|---|
| Primary Text Dark | `#E5E7EB` | `229, 231, 235` | `220, 13%, 91%` | Main content on dark surfaces |
| Secondary Text Dark | `#CBD5E1` | `203, 213, 225` | `218, 25%, 84%` | Supporting UI labels |
| Muted Text Dark | `#94A3B8` | `148, 163, 184` | `215, 20%, 65%` | Tertiary metadata |
| Primary Text Light | `#0F172A` | `15, 23, 42` | `222, 47%, 11%` | Main content on light surfaces |
| Secondary Text Light | `#334155` | `51, 65, 85` | `215, 25%, 27%` | Supporting labels |
| Muted Text Light | `#64748B` | `100, 116, 139` | `215, 16%, 47%` | Tertiary metadata |
| Border | `#33415529` | `51, 65, 85, 0.16` | `215, 25%, 27%, 16%` | Inputs, cards, separators |
| Divider | `#94A3B81A` | `148, 163, 184, 0.10` | `215, 20%, 65%, 10%` | Low-emphasis lines |

### State Colors

| Token | HEX | RGB | HSL | Recommended Usage |
|---|---|---:|---:|---|
| Hover Primary | `#4C7EF7` | `76, 126, 247` | `222, 91%, 63%` | Primary hover |
| Active Primary | `#3868D9` | `56, 104, 217` | `222, 67%, 54%` | Pressed state |
| Disabled Fill | `#475569` | `71, 85, 105` | `215, 19%, 35%` | Disabled controls |
| Disabled Text | `#94A3B8` | `148, 163, 184` | `215, 20%, 65%` | Disabled labels |

## 3. Typography Scale

### Font Recommendations
- Primary font: `Inter`
- Heading font: `Inter Tight`
- Code font: `JetBrains Mono`

### Type Scale

| Style | Size | Weight | Line Height | Letter Spacing | Usage |
|---|---:|---:|---:|---:|---|
| Display | 48px | 700 | 56px | -0.04em | Hero headers |
| H1 | 36px | 700 | 44px | -0.03em | Primary page titles |
| H2 | 30px | 700 | 38px | -0.03em | Section leaders |
| H3 | 24px | 650 | 32px | -0.02em | Subsections |
| H4 | 20px | 650 | 28px | -0.01em | Card titles |
| Body Large | 18px | 400 | 30px | 0 | Intro copy |
| Body | 16px | 400 | 26px | 0 | Default text |
| Small | 14px | 500 | 22px | 0 | Secondary text |
| Caption | 12px | 500 | 18px | 0.02em | Metadata |
| Button | 14px | 650 | 20px | 0 | Buttons |

## 4. Spacing System

8-point system with pragmatic half-step support for `12px` and `20px`.

| Space | Usage |
|---:|---|
| 4 | Tight icon/text correction, badge inset |
| 8 | Dense inline spacing, chip padding |
| 12 | Compact card internals, small field grouping |
| 16 | Default control padding, mobile gutters |
| 20 | Section intro spacing, dense desktop cards |
| 24 | Standard card padding, panel gaps |
| 32 | Section spacing between content blocks |
| 40 | Large module separation |
| 48 | Hero spacing, top-level cluster offset |
| 64 | Desktop page rhythm |
| 80 | Spacious landing modules |
| 96 | Major screen separation |

## 5. Border Radius

| Element | Radius |
|---|---:|
| Inputs | 14px |
| Cards | 16px |
| Buttons | 14px |
| Dialogs | 20px |
| Badges | 999px |
| Images | 18px |
| Tables | 16px |

## 6. Shadow System

| Token | Value | Usage |
|---|---|---|
| Small | `0 8px 24px rgba(2,6,23,0.16)` | Cards, buttons |
| Medium | `0 18px 48px rgba(2,6,23,0.24)` | Modals, key panels |
| Large | `0 28px 80px rgba(2,6,23,0.28)` | Drawers, overlays |
| Extra Large | `0 40px 120px rgba(2,6,23,0.34)` | Full-screen dialogs |
| Glass Shadow | `0 20px 50px rgba(15,23,42,0.18)` | Frosted surfaces |

Elevation logic:
- Level 0: background only
- Level 1: bordered card
- Level 2: card + small shadow
- Level 3: strong shadow + blur

## 7. Button System

| Variant | Height | Padding | Radius | Font | Hover | Pressed | Disabled | Focus Ring | Shadow |
|---|---:|---|---:|---|---|---|---|---|---|
| Primary | 44px | 0 16px | 14px | 14/650 | Darker fill | 1px inset shift | 40% opacity | 4px primary ring | Small |
| Secondary | 44px | 0 16px | 14px | 14/650 | Teal tint | Slight darken | 40% opacity | 4px secondary ring | Small |
| Outlined | 44px | 0 16px | 14px | 14/600 | Soft border tint | Subtle fill | Muted border | 4px ring | None |
| Ghost | 40px | 0 12px | 12px | 14/600 | Surface tint | Stronger tint | Muted text | 4px ring | None |
| Danger | 44px | 0 16px | 14px | 14/650 | Darker red | Stronger red | 40% opacity | 4px danger ring | Small |
| Success | 44px | 0 16px | 14px | 14/650 | Darker green | Stronger green | 40% opacity | 4px success ring | Small |
| Icon | 40px | 0 | 12px | 14/600 | Soft tint | Inset | Muted | 4px ring | None |
| FAB | 56px | 0 20px | 18px | 14/650 | Lift + glow | Lower lift | 50% opacity | 4px ring | Medium |

Common behavior:
- Transition: `180ms ease`
- Loading: keep label width, replace leading icon with spinner

## 8. Component Library

### Navigation
- Navbar: translucent, sticky, thin bottom divider, contextual metadata on right
- Sidebar: grouped navigation, active item tint, compact brand panel at top

### Dashboard
- Statistic cards: high-contrast numbers, low-noise labels, one supporting sentence
- Charts: rounded containers, thin grid lines, muted axes, high-contrast tooltips
- AI insights panel: accent color border, concise recommendations, no decorative overload
- Recent activity: compact timeline with timestamps and state dots
- Notifications: stacked cards with severity chips

### Data Components
- Tables: 44px minimum row height, sticky headers when possible, subdued borders
- Pagination: icon + label pattern, active page pill
- Breadcrumbs: simple chevron separators, small muted text

### Forms
- Floating labels where supported
- Inline helper text always reserved beneath fields
- Error messages appear inline with danger color and icon
- Progress indicator for multi-step workflows

### Feedback
- Toast: 16px padding, 14px radius, color-coded left accent line
- Alerts: title + short description + optional action
- Modals: 20px radius, clear close affordance, keyboard dismiss
- Drawer: right-side on desktop, bottom sheet on mobile
- Skeletons: subtle shimmer, not bright gradients

### Utility Components
- Accordion: 16px radius, 48px trigger area
- Tabs: pill style, 40px minimum touch height
- Stepper: numeric circles with label and progress line
- File upload: dashed dropzone, visible accepted types, clear success state
- Progress bar: 8px height, rounded track, accessible labels

## 9. Input Design

| Control | Height | Notes |
|---|---:|---|
| Text / Email / Password / Search / Phone | 44px | Floating label, optional icon |
| OTP | 52px | Single-character cells with strong focus |
| Select / Multi Select | 44px | Searchable, tokenized selected items |
| Textarea | 120px min | Auto-resize preferred |
| Checkbox / Radio | 20px control | 44px total hit area |
| Switch | 24px track | Distinct on/off labels |
| Slider | 4px track | 20px thumb |
| Tags | 28px chip | Closable tokens |
| Calendar / Date Picker | 44px field | Modal or popover calendar |

## 10. Icons

- Primary recommendation: `Lucide`
- Alternate sets: `Heroicons`, `Phosphor`
- Use `Material Symbols` only if the team needs a broad enterprise icon inventory
- Sizes:
  - 16px: inline controls
  - 18px: form fields
  - 20px: standard actions
  - 24px: nav and key actions
  - 32px: empty states

## 11. Animations

| Interaction | Duration | Easing | Rule |
|---|---:|---|---|
| Button hover | 160ms | ease-out | Tiny lift only |
| Card hover | 180ms | ease-out | Border tint + 1px raise |
| Loading | 1000ms loop | linear | Subtle skeleton shimmer |
| Modal open | 220ms | cubic-bezier(0.2,0.8,0.2,1) | Fade + scale 0.98 to 1 |
| Sidebar | 220ms | ease | Slide + fade |
| Dropdown | 160ms | ease-out | Vertical reveal |
| Success animation | 280ms | ease-out | Short pulse only |
| Page transitions | 180ms | ease-out | Avoid long motion |

## 12. Chart Style

- Rounded plot containers with 16px radius
- Soft, accessible palette with one dominant highlight color
- Thin grid lines using divider color
- Tooltips use dark elevated surfaces with clear text contrast
- Animate only value transitions, never the whole page

## 13. Dashboard Blueprint

- Top navigation:
  - Product name
  - dataset metadata
  - current health score summary
- Sidebar:
  - Overview
  - Quality Analysis
  - Health Score
  - Visualizations
  - Detailed Metrics
  - Export Report
- Main canvas:
  - Analytics cards
  - section-level insights
  - charts
  - data tables
  - quick actions
  - AI insights summary card

## 14. Responsive Rules

### Desktop `1280px+`
- 4 KPI cards per row
- 2-column analytic sections
- 24px internal panel spacing

### Laptop `1024px-1279px`
- 2 or 3 KPI cards per row
- preserve sidebar if space allows

### Tablet `768px-1023px`
- stack dense charts vertically
- reduce card padding to 20px
- surface navigation earlier

### Mobile `<768px`
- single-column layout
- 16px page padding
- 44px minimum tap targets
- key actions pinned near content start

## 15. Accessibility

- Keyboard navigation for all controls
- Visible 4px focus ring
- Text contrast at or above WCAG AA
- Semantic headings in logical order
- Hit areas at least 44x44px
- Never rely on color alone to indicate risk or success

## 16. UI Best Practices

- Keep one primary action per section
- Limit each card to one dominant message
- Use concise labels over decorative copy
- Avoid mixed alignment patterns in dense data views
- Pair metrics with plain-language context
- Keep charts interpretive, not ornamental
- Show empty, loading, and error states with guidance

## 17. Documentation Summary

This system modernizes DQI into a premium SaaS-style analytical workspace while preserving all existing project functionality. The implementation direction favors clearer hierarchy, stronger accessibility, cleaner data presentation, and a more product-grade enterprise appearance suitable for demos, viva presentations, and portfolio review.
