---
name: LuminaRay AI
description: Clinical AI chest X-ray analysis — DenseNet-121 · 14-class CheXpert · Grad-CAM++ explainability
colors:
  bg-void: "#02030A"
  bg-base: "#060A1C"
  bg-surface: "#080D22"
  bg-elevated: "#0C1430"
  bg-muted: "#101A3A"
  bg-sidebar: "#040710"
  diagnostic-cyan: "#00CFFF"
  reference-blue: "#4D9FFF"
  text-primary: "#ECF3FF"
  text-secondary: "#8FA3C8"
  text-tertiary: "#4D6080"
  text-muted: "#2D3F60"
  border-subtle: "rgba(255,255,255,0.04)"
  border-default: "rgba(255,255,255,0.08)"
  border-strong: "rgba(255,255,255,0.14)"
  border-glow: "rgba(0,207,255,0.30)"
  risk-routine: "#4D9FFF"
  risk-low: "#20D4A8"
  risk-moderate: "#F5B942"
  risk-modhigh: "#F07832"
  risk-high: "#F04545"
  risk-critical: "#C8203A"
typography:
  display:
    fontFamily: "Outfit, system-ui, sans-serif"
    fontSize: "clamp(2rem, 4vw, 3.25rem)"
    fontWeight: 800
    lineHeight: 1.1
    letterSpacing: "-0.03em"
  headline:
    fontFamily: "Outfit, system-ui, sans-serif"
    fontSize: "1.375rem"
    fontWeight: 700
    lineHeight: 1.25
    letterSpacing: "-0.02em"
  title:
    fontFamily: "Plus Jakarta Sans, system-ui, sans-serif"
    fontSize: "0.9375rem"
    fontWeight: 600
    lineHeight: 1.4
    letterSpacing: "-0.01em"
  body:
    fontFamily: "Plus Jakarta Sans, system-ui, sans-serif"
    fontSize: "0.875rem"
    fontWeight: 400
    lineHeight: 1.6
  label:
    fontFamily: "JetBrains Mono, monospace"
    fontSize: "0.6875rem"
    fontWeight: 700
    letterSpacing: "0.08em"
rounded:
  xs: "0.25rem"
  sm: "0.375rem"
  md: "0.5rem"
  lg: "0.75rem"
  xl: "1rem"
  2xl: "1.375rem"
  3xl: "1.75rem"
  pill: "9999px"
spacing:
  "1": "0.25rem"
  "2": "0.5rem"
  "3": "0.75rem"
  "4": "1rem"
  "5": "1.25rem"
  "6": "1.5rem"
  "8": "2rem"
  "10": "2.5rem"
  "12": "3rem"
  "16": "4rem"
components:
  button-primary:
    backgroundColor: "linear-gradient(135deg, {colors.diagnostic-cyan} 0%, {colors.reference-blue} 100%)"
    textColor: "#ffffff"
    rounded: "{rounded.md}"
    padding: "0.5625rem 1rem"
  button-primary-hover:
    backgroundColor: "linear-gradient(135deg, {colors.diagnostic-cyan} 0%, {colors.reference-blue} 100%)"
    textColor: "#ffffff"
  button-secondary:
    backgroundColor: "rgba(255,255,255,0.05)"
    textColor: "{colors.text-secondary}"
    rounded: "{rounded.md}"
    padding: "0.5625rem 1rem"
  button-ghost:
    backgroundColor: "transparent"
    textColor: "{colors.text-tertiary}"
    rounded: "{rounded.md}"
    padding: "0.5625rem 1rem"
  button-cyan-outline:
    backgroundColor: "rgba(0,207,255,0.06)"
    textColor: "{colors.diagnostic-cyan}"
    rounded: "{rounded.md}"
    padding: "0.5625rem 1rem"
  input-default:
    backgroundColor: "rgba(255,255,255,0.04)"
    textColor: "{colors.text-primary}"
    rounded: "{rounded.md}"
    padding: "0.6875rem 1rem"
  input-focus:
    backgroundColor: "rgba(0,207,255,0.04)"
    textColor: "{colors.text-primary}"
    rounded: "{rounded.md}"
    padding: "0.6875rem 1rem"
  badge-routine:
    backgroundColor: "rgba(77,159,255,0.12)"
    textColor: "#6FBBFF"
    rounded: "{rounded.sm}"
    padding: "0.2rem 0.55rem"
  badge-high:
    backgroundColor: "rgba(240,69,69,0.12)"
    textColor: "#F08080"
    rounded: "{rounded.sm}"
    padding: "0.2rem 0.55rem"
  badge-critical:
    backgroundColor: "rgba(200,32,58,0.15)"
    textColor: "#FF6B7A"
    rounded: "{rounded.sm}"
    padding: "0.2rem 0.55rem"
---

# Design System: LuminaRay AI

## 1. Overview

**Creative North Star: "The Clinical Observatory"**

LuminaRay AI is a precision instrument. The darkness of its surfaces is not aesthetic theater; it is ergonomic necessity for clinicians using the tool in dimly-lit consultation rooms and reading suites. Every surface is calibrated to extract signal from noise. There is no decoration that does not serve clinical comprehension. The interface should feel like purpose-built PACS software: authoritative, imaging-first, with an absolute minimum of chrome between the clinician and the finding.

The single Diagnostic Signal Cyan accent is deployed with the discipline of a signal-to-noise ratio. It appears on active states, interactive affordances, and confirmed findings — never as ornament. Its rarity is the point. When cyan appears, it means something. When it does not appear, the clinician's eye is not distracted from the imaging content.

The system explicitly rejects: neon cyberpunk/AI aesthetic (purple gradients, glowing neural visuals, heavy glassmorphism as decoration); generic SaaS landing page patterns (hero-metric templates, feature grids, social proof carousels); consumer health app softness (pastel tones, optimistic illustration, simplified language); and cluttered data dashboards where every metric is visible at once.

**Key Characteristics:**
- Dark-by-necessity, not dark-by-trend. The background scale runs from void (#02030A) to muted (#101A3A); six calibrated levels serve tonal depth.
- One accent. Diagnostic Signal Cyan (#00CFFF) is used on ≤10% of any given screen.
- Risk palette as a clinical system. Six calibrated colors, Routine to Critical, always paired with text labels; never color alone.
- Monospace data layer. JetBrains Mono surfaces numeric data, confidence scores, and overline labels; it signals that this is a measurement, not a headline.
- Motion for function. Animations indicate state transitions and spatial relationships; none exist purely for visual interest.

## 2. Colors

A six-level deep-space background scale anchors every surface, with one Diagnostic Signal Cyan accent and a structured six-color risk palette. Everything else is neutral.

### Primary
- **Diagnostic Signal Cyan** (#00CFFF): Primary interactive accent. Active nav state, focus rings, drop-zone hover, primary button gradient origin, confidence bar fills, scan-in-progress indicators. Used with extreme restraint — its presence signals that the element demands attention or action.
- **Reference Blue** (#4D9FFF): Secondary gradient terminus and risk-routine badge color. Never used alone as an accent; always paired with Diagnostic Cyan in gradients or used for the lowest-risk tier of the risk palette.

### Neutral
- **Void** (#02030A): True page void — used only as canvas behind the sidebar footer.
- **Clinical Base** (#060A1C): Page background. All pages open on this surface.
- **Surface Dark** (#080D22): Panel and card background. One step above the page.
- **Elevated** (#0C1430): Raised element background (metric cell hover, topbar background, table header). Two steps above the page.
- **Muted** (#101A3A): Deepest elevated state. Used sparingly for selected/active inline rows.
- **Sidebar Night** (#040710): Sidebar background. Intentionally deeper than the page to make the content area feel like the working surface.
- **Text Primary** (#ECF3FF): Headlines, primary data values, labels on dark backgrounds.
- **Text Secondary** (#8FA3C8): Body text, supplementary labels, nav link default state.
- **Text Tertiary** (#4D6080): Disabled-adjacent states, placeholder text, muted metadata.
- **Text Muted** (#2D3F60): Section divider labels, overlines, low-prominence UI chrome.

### Risk Palette (six calibrated levels)
- **Routine** (#4D9FFF): Incidental or no finding; matches Reference Blue.
- **Low** (#20D4A8): Minor finding, no immediate action required.
- **Moderate** (#F5B942): Finding warrants clinical attention.
- **Moderate-High** (#F07832): Finding warrants priority attention.
- **High** (#F04545): Finding warrants urgent referral.
- **Critical** (#C8203A): Finding warrants immediate escalation.

### Named Rules
**The One Signal Rule.** Diagnostic Signal Cyan is used on ≤10% of any given screen. It is not a theme color. It is a functional signal. The moment it appears as decoration, it loses its meaning as an alert.

**The Color-Plus-Text Rule.** Risk level is never communicated by color alone. Every badge, pip, or row indicator that uses a risk color must also carry a text label (Routine, Low, Moderate, Moderate-High, High, Critical). This is both an accessibility requirement and a clinical-trust requirement.

## 3. Typography

**Display Font:** Outfit (system-ui fallback)
**Body Font:** Plus Jakarta Sans (system-ui fallback)
**Data/Label Font:** JetBrains Mono (monospace fallback)

**Character:** Outfit's high-x-height geometry at weight 800 reads with clinical authority at display size; it is confident without being severe. Plus Jakarta Sans carries body text and UI labels with the warm precision of a well-designed instrument manual. JetBrains Mono surfaces numeric data as measurements, not prose — a typographic signal that the value is quantitative.

### Hierarchy
- **Display** (800, clamp(2rem 4vw 3.25rem), lh 1.1, ls -0.03em): Landing page hero, analysis result primary finding. Maximum two instances per page.
- **Headline** (Outfit 700, 1.375rem, lh 1.25, ls -0.02em): Section headers, panel titles, modal headings.
- **Title** (Plus Jakarta Sans 600, 0.9375rem, lh 1.4, ls -0.01em): Card titles, list item primary label, form section headings.
- **Body** (Plus Jakarta Sans 400, 0.875rem, lh 1.6): All prose content. Cap line length at 65ch. The reading experience at speed.
- **Label / Data** (JetBrains Mono 700, 0.6875rem, ls 0.08em, uppercase): Overlines, confidence values, scan IDs, badge text, metric unit labels. This voice is "measurement," not "copy."

### Named Rules
**The Mono Boundary Rule.** JetBrains Mono is reserved for quantitative and identifier data: percentages, confidence scores, scan IDs, dates, status codes, overline section labels. It is prohibited in prose, navigation labels, and marketing copy. The boundary between measurement and communication must be typographically legible.

**The Weight Floor Rule.** No body text below weight 400. No display text above weight 800. The system uses weight as a precision tool; extremes outside this range destroy the calibration.

## 4. Elevation

Depth is expressed primarily through the tonal background scale, not through shadows. Shadows are structural: they appear on floating elements (sticky topbar, toast notifications, modal overlays) to signal physical separation from the page. Cards and panels at rest carry no shadow; their surface color alone expresses their depth.

### Shadow Vocabulary
- **xs** (`0 1px 2px rgba(0,0,0,0.60)`): Micro-lift for inline interactive elements (buttons at rest).
- **sm** (`0 2px 8px rgba(0,0,0,0.50), 0 1px 3px rgba(0,0,0,0.60)`): Card default shadow. Appears on hover transition.
- **md** (`0 8px 24px rgba(0,0,0,0.50), 0 2px 8px rgba(0,0,0,0.40)`): Card hover state, elevated panels.
- **lg** (`0 20px 60px rgba(0,0,0,0.60), 0 8px 24px rgba(0,0,0,0.50)`): Toasts, floating elements.
- **xl** (`0 40px 80px rgba(0,0,0,0.70), 0 20px 40px rgba(0,0,0,0.60)`): Full-screen modals, drawers.
- **cyan** (`0 0 24px rgba(0,207,255,0.20), 0 4px 16px rgba(0,207,255,0.12)`): Cyan-accent hover glow (buttons, active drop zones, active nav).
- **inset** (`inset 0 1px 0 rgba(255,255,255,0.06)`): Glass surface inner edge refraction.

### Named Rules
**The Tonal-First Rule.** Depth is always expressed by background level before it is expressed by shadow. A panel that is `bg-surface` on a `bg-base` page has depth without a shadow. Shadows reinforce depth on interactive state changes; they do not create it.

**The Flat-at-Rest Rule.** Cards, panels, and metric strips cast no shadow at rest. Shadow appears only as a response to hover, elevation, or float state. A shadow at rest is decoration; a shadow on hover is feedback.

## 5. Components

### Buttons
Tactile and calibrated: each variant communicates a precise confidence level. The hierarchy is visual and functional.

- **Shape:** Gently curved (0.5rem radius for default; 0.75rem for large)
- **Primary:** Cyan-to-blue gradient background, white text, 9px vertical padding. Carries a 12-24px cyan glow on shadow that deepens on hover. The only button that can initiate a scan or generate a report.
- **Hover / Focus:** Translates up 1px, glow deepens, brightness +8%. Focus ring: 3px solid rgba(0,207,255,0.40) offset 2px.
- **Active:** scale(0.97) — physical press confirmation.
- **Secondary:** 5% white background, subtle border, muted text. Default for non-destructive actions in panels.
- **Ghost:** Transparent, tertiary text. Navigation and icon actions only.
- **Cyan Outline:** 6% cyan background, cyan text, accent border. Used for filter chips and supplementary confirmations.
- **Danger:** 10% red background, #F07070 text, muted red border. Destructive actions (delete history, clear data) only.

### Chips / Filter Pills
- **Style:** Pill-shaped (9999px radius), 0.6875rem JetBrains Mono text, 0.2rem 0.6rem padding.
- **Default:** Cyan-dim background, cyan text, accent border. Active state carries a cyan glow.
- **Quick-action chips:** Used in the AI chat interface as pre-composed queries; fire on click, no hover linger state needed.

### Risk Badges
- **Shape:** 0.375rem radius — tighter than cards; badge-scale.
- **Six calibrated tiers:** Each badge uses a translucent background at 10-15% opacity, a mid-saturation text color, and a 1px border at 25-35% opacity of the risk color. Text label is always present alongside the color. The badge is a measurement, not a warning.
- **Size:** 0.75rem, weight 600, letter-spacing 0.01em. Small enough to read at table scale; heavy enough to hold its own against body text.

### Cards / Panels
- **Corner Style:** Gently curved (1rem radius — `r-xl`).
- **Background:** `bg-surface` (#080D22) by default; elevated cells use `bg-elevated` on hover.
- **Shadow Strategy:** No shadow at rest (tonal elevation carries depth). On hover: `shadow-md` + `shadow-cyan`, translateY(-2px). Transition 200ms ease-out.
- **Border:** 1px `border-default` (rgba(255,255,255,0.08)) at rest; shifts to `border-accent` on hover.
- **Internal Padding:** `sp-6` (1.5rem) standard; `sp-5` (1.25rem) for compact list rows.

### Inputs / Fields
- **Style:** 1px `border-default` stroke, 4% white background, 0.5rem radius.
- **Focus:** Border shifts to Diagnostic Cyan; background shifts to 4% cyan; 3px 10% cyan box-shadow ring.
- **Error:** #F07070 text below field, minimum 1rem height reserved (no layout jump).
- **Placeholder:** `text-muted` (#2D3F60) — visually distinct from entered text without false affordance.

### Skeleton Loaders
- **Style:** Shimmer animation (1.8s ease infinite) running left-to-right over `bg-elevated` base. No circular spinners for content areas.
- **Shape:** Matches the element being loaded — text skeletons at text height, image skeletons at fixed aspect ratio.

### Drop Zone
- **Style:** 1.5px dashed `border-strong`, 2% white background, 1rem radius.
- **Drag-over / Hover:** Border solid Diagnostic Cyan, 6% cyan background, cyan glow shadow. The zone becomes the target.

### Navigation (Sidebar)
- **Default:** Tertiary text, transparent background, 0.875rem Plus Jakarta Sans weight 500.
- **Hover:** 4% white background, secondary text.
- **Active:** 10-4% cyan gradient background, cyan text, weight 600, 1px cyan border. A 2px cyan pip on the left edge carries a cyan glow — the sole left-border accent in the system, justified because it encodes position, not decoration.
- **Section labels:** 0.625rem JetBrains Mono 700, 0.10em letter-spacing, uppercase, `text-muted`.

### Metric Strip (Signature Component)
A full-width grid of 3 metric cells, unified by a shared border and surface. Each cell has a hover state that deepens its background and reveals a gradient rule at its bottom edge. Collapses to single-column on mobile. Used on the dashboard to surface total scans, average confidence, and critical-finding count at a glance.

## 6. Do's and Don'ts

### Do:
- **Do** use Diagnostic Signal Cyan on ≤10% of any screen surface. Its rarity is its meaning.
- **Do** pair every risk color with a text label. Color alone is prohibited as the sole risk signal.
- **Do** use JetBrains Mono for all quantitative data: confidence percentages, dates, scan IDs, overline labels.
- **Do** express depth through the tonal background scale first; add shadows only on float and hover states.
- **Do** maintain a 4.5:1 contrast ratio for all body text. Risk badge colors are calibrated against dark backgrounds; re-test if background changes.
- **Do** respect `prefers-reduced-motion`: all animations collapse to 0.01ms duration.
- **Do** translate up (`translateY(-2px)`) and scale down (`scale(0.97)`) on button hover and active respectively — physical feedback, two axes.
- **Do** cap body text line length at 65ch to preserve reading speed under clinical time pressure.
- **Do** use skeleton shimmer loaders that match the layout shape of the content they replace.

### Don't:
- **Don't** use purple gradients, neon cyan glows as decoration, or glassmorphism on cards at rest. This is explicitly banned as an AI aesthetic anti-reference from PRODUCT.md.
- **Don't** use the hero-metric template (big number, small label, gradient accent). Clinicians read this as SaaS marketing, not clinical data.
- **Don't** use pastel tones, optimistic illustration, or softened copy. Consumer health app language is condescending to clinicians and undermines trust.
- **Don't** display all metrics at once. Information hierarchy serves the one decision the clinician needs to make right now; everything else is subordinate.
- **Don't** use `border-left` greater than 1px as a colored stripe on cards or list items — the sole exception is the active sidebar nav pip, which encodes navigation position.
- **Don't** use gradient text (`background-clip: text` with a gradient) outside the landing page hero. In the product app, it reads as decoration in a context that demands trust.
- **Don't** animate layout properties (height, width, margin, padding). Only `transform` and `opacity`.
- **Don't** use ease-in for any UI transition. It starts slow and makes the interface feel unresponsive — a patient-safety issue in a time-pressured context.
- **Don't** use serif fonts anywhere. Outfit and Plus Jakarta Sans are the system's typographic poles; serifs introduce editorial register that conflicts with the clinical instrument aesthetic.
- **Don't** use circular spinners for content area loading. Skeleton loaders match the shape of the content and preserve spatial expectations.