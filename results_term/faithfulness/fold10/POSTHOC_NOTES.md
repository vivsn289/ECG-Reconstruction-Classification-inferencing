# Post-hoc observations on the fold-10 faithfulness run (not pre-registered)

Written after reading fold10/REPORT.md. Nothing was re-run or re-tuned; these are interpretation only.

1. The segment-type enrichment pattern is nearly the same for every predicted class, NORM included:
   QRS (1.25–1.41), ST (1.17–1.30) and PR (1.08–1.47) enriched; TP (0.42–0.53), P (0.59–0.79) and T
   (0.61–0.84) depleted. So H1a/H2a/H3/H4 "hold" in the pre-registered sense, but NORM records show
   the same QRS and ST enrichment. The verdicts describe where this model's contrastive attribution
   sits relative to amplitude in general; they are NOT evidence of class-specific clinical
   signatures. A class-specific test would compare enrichment between classes (e.g. CD vs NORM QRS:
   1.41 vs 1.38, essentially equal).
2. Lead enrichment is also class-independent: aVR (1.51–1.61) and V1 (1.29–1.39) are enriched in all
   classes, V4 is depleted (0.67–0.79). This is a property of the model (or of the leads' amplitude
   profiles), not of a diagnosis.
3. The T-wave hypotheses (H1b, H2b) are contradicted. Known limit from PROTOCOL §10: T onset is the
   least accurate boundary in MI/STTC, so some T-wave attribution may sit in ST cells.
4. With logit_pred as the target, IG(pred) beats ΔIG (as expected: IG(pred) explains that logit and
   ΔIG does not). ΔIG wins on the margin it explains. Each method is most faithful to its own target.
