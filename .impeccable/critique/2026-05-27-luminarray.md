---
date: 2026-05-27
product: LuminaRay AI
scope: dashboard, analysis, history, report, settings
register: product
score: 29/40
---

# LuminaRay AI — UX Critique

Nielsen 10 heuristics, scored 0–4. Score key: 0 = broken, 1 = poor, 2 = needs work, 3 = good, 4 = excellent.

## Heuristic Scores

| # | Heuristic | Score | Notes |
|---|---|:---:|---|
| H1 | Visibility of System Status | 3 | Pipeline steps, chat "Thinking…", skeleton loaders all work. Missing: byte-level upload progress for files approaching the 15 MB ceiling. |
| H2 | Match Between System and Real World | 4 | Clinical terminology, risk triage labels (Routine → Critical), Arabic disease names alongside English — all match domain expectations. |
| H3 | User Control and Freedom | 2 | No way to abort an in-progress analysis. Chat history resets on page reload. Delete confirmation dialog exists but no grace-period undo. |
| H4 | Consistency and Standards | 3 | Design tokens strong. Tailwind CDN on some pages, shared.css on others — not user-visible but creates maintenance divergence. |
| H5 | Error Prevention | 3 | Inline file-type and file-size errors on upload. Delete confirmation modal. Register form lacks email-format validation. |
| H6 | Recognition Rather Than Recall | 4 | Quick-question chips, disease-named Grad-CAM selector, gauge legend, active sidebar state, explained empty states. |
| H7 | Flexibility and Efficiency of Use | 2 | Enter key sends chat. Scan rows keyboard-navigable. No global keyboard shortcuts, no "re-analyze" button on results, no side-by-side comparison. |
| H8 | Aesthetic and Minimalist Design | 3 | Clean clinical dark palette. No decorative noise. Pipeline step list is verbose for returning users who know the flow. |
| H9 | Help Users Recognize, Diagnose, Recover from Errors | 3 | Login error fixed, file errors inline, history retry button, chat error bubbles. Analysis API failure shows toast only — no actionable retry in the results section. |
| H10 | Help and Documentation | 2 | Legal and research-grade disclaimers are present. No onboarding flow, no inline help for first-time users unfamiliar with Grad-CAM or confidence scoring. |

**Total: 29 / 40 (72.5%)**

## Anti-Patterns Verdict

| Pattern | Status |
|---|---|
| BANNED side-stripe border (>1px colored left/right accent) | Found and fixed — history.html 3px left-stripe div replaced with 8px dot pip |
| BANNED gradient text (background-clip: text + gradient) | Found and fixed — dashboard username gradient removed, solid cyan applied |
| Badge base class missing (`badge-routine` without `badge`) | Found and fixed — settings.html Active badge, analysis.html riskBadge |
| Inline style override instead of CSS class for risk badge | Found and fixed — analysis.html `badge.style.background/color` → class-based |
| Hero-metric template | Not present |
| Glassmorphism as default | Not present — used purposefully for card surfaces |
| Identical card grid | Not present — dashboard uses asymmetric metric strip |

## Persona Red Flags

**Radiologist on 4K display (no OS scaling)**
Mono data labels at `0.6875rem` (11px) become illegible at 4K native resolution. Breakpoint-only font-size scaling doesn't account for pixel density.

**Physician in emergency, re-upload needed**
No cancel button during the analysis pipeline. User must reload the page, losing all state. This is the most operationally critical gap — emergency use requires escape hatches at every step.

**Clinical supervisor comparing multiple patients**
No patient-ID field, no multi-scan comparison, no export-to-folder flow. The data model supports `patient_gender` and `patient_age` but no persistent patient identity.

**Mobile tablet physician (portrait)**
Image viewer `min-height:200px` and `max-h-64 (256px)` leave a cramped viewport on 768×1024 portrait tablets. Grad-CAM selector wraps badly when >3 findings are present.

## Priority Queue

1. **Cancel analysis** — keyboard-escape or visible Cancel button during pipeline (H3, emergency use)
2. **Upload progress indicator** — byte-level for files over 5 MB (H1)
3. **Retry CTA in results** — if analysis API fails, show an inline "Try again" in the results section, not just a toast (H9)
4. **Mobile image viewer** — use `aspect-[4/3]` instead of fixed `max-h-64` on tablet breakpoints (persona)
5. **Email validation** — real-time format check on register form (H5)
6. **Onboarding / first-run** — guided overlay for first-time login explaining the upload → analyze → report flow (H10)