# Product

## Register

product

## Users

General clinicians and GPs — non-specialist doctors using LuminaRay AI as a second-opinion triage tool before referring to radiology. They operate between patient consultations: time-pressured, not radiology-trained, needing fast and clear signal from the AI rather than raw imaging expertise. They are not the radiologist; they are deciding whether to escalate.

## Product Purpose

LuminaRay AI is an AI decision-support tool for chest X-ray analysis. Clinicians upload a scan and receive: a primary finding with confidence scores, a calibrated risk level (Routine to Critical), Grad-CAM++ heatmap explainability, and a structured clinical report (FINDINGS, IMPRESSION, RISK LEVEL, RECOMMENDATIONS). Success means a GP makes a better, faster referral decision — not that the AI replaces a radiologist.

## Brand Personality

Intelligent, Clinical, Efficient.

Voice is precise and economical. No hedging, no consumer-app softening. The interface should feel like a highly capable specialist colleague: authoritative, never alarming, confident without being cold. Copy earns every word; UI elements earn their pixels.

## References

- **Plex / PACS software**: Purpose-built radiology feel — dark panels, imaging-first layout, minimal chrome around the scan viewer.
- **Linear**: Fast, precise, keyboard-aware; strong typographic hierarchy; color used only where it means something.
- **Vercel Dashboard**: Dark, data-dense, status-driven; controlled accent color; technical without being alienating.
- **Stripe Dashboard**: Enterprise trust signal; tight spacing; data tables that read cleanly at speed.

## Anti-references

- **Neon cyberpunk / "AI aesthetic"**: Purple gradients, glowing neural network visuals, heavy glassmorphism as decoration — looks flashy, reads as untrustworthy in a clinical environment.
- **Generic SaaS landing page patterns**: Feature grids, social proof carousels, hero-metric templates — wrong register for a tool used mid-consultation.
- **Consumer health apps (WebMD style)**: Pastel tones, simplified language, optimistic illustration — clinicians find this condescending and slow.
- **Cluttered data dashboards**: Every metric visible at once, chart overload, no breathing room — obscures the one thing that matters at decision time.

## Design Principles

1. **Risk signal first.** The primary finding and risk level must be immediately legible before the clinician reads any prose. Hierarchy serves this above all else.
2. **Explainability is the product.** Grad-CAM heatmaps and the structured report are not secondary features — they are the value. They must be prominent and spatially dominant.
3. **Data over decoration.** Every visual element must earn its presence by aiding clinical comprehension. Decorative surfaces introduce noise in a context where noise costs decisions.
4. **Speed is clinical.** The clinician is between patients. Interactions must feel instant. Latency, animation friction, and unnecessary steps are patient-safety issues.
5. **Confidence through restraint.** Uncertainty (low confidence, no finding) must be shown clearly. Overselling or hiding ambiguity undermines trust — and trust is the whole product.

## Accessibility & Inclusion

WCAG 2.1 AA: minimum 4.5:1 contrast ratio for body text, 3:1 for UI components and focus indicators. Full keyboard navigation. Screen reader semantics (landmark roles, aria-labels on icon-only controls). Respect `prefers-reduced-motion`. Risk color coding must never be the sole signal — always pair with text labels.