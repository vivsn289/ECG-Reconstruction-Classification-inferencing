# src_ecg_1d/generation/prompt_builder.py
#
# Layer 4: structured prompt construction.
#
# Blocks (every item carries a tag id the LLM must cite; the tag registry
# maps each id back to its source for Layer 5):
#   Block 1  [P1]      prediction: calibrated probabilities, per-class
#                      threshold decisions, the explicit contrast.
#   Block 2  [E0]      evidence status (delineation quality, total net ΔIG,
#                      number of supporting cells, warnings);
#            [E1..]    supporting cells, then opposing cells (signed ΔIG
#                      share of lead x segment cells).
#   Block 3  [M1..]    measured waveform features (optional: use_features).
#   Block 4  [T1..]    retrieved textbook passages; [C1..] similar cases.
#   Task     instructions.
#
# Design: attribution evidence is always phrased as a contrast ("pushed the
# model towards MI over NORM"), relative to a flat baseline, and never as a
# clinical finding. Only measured features (Block 3) may support a waveform
# finding.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from configs.config_1d import CLASS_NAMES, CONTRAST_MIN_PROB, LLM_SYSTEM_PROMPT_PATH
from src_ecg_1d.contrastive.evidence import CellEvidence, RecordEvidence
from src_ecg_1d.retrieval.retriever import RetrievalResult
from src_ecg_1d.segments.features import RecordFeatures

CLASS_FULL_NAMES = {
    "NORM": "Normal ECG (NORM)",
    "MI":   "Myocardial Infarction (MI)",
    "STTC": "ST/T Change (STTC)",
    "CD":   "Conduction Disturbance (CD)",
    "HYP":  "Hypertrophy (HYP)",
}


@dataclass
class TaggedEvidence:
    """One tagged item of the prompt."""
    tag_id: str              # "P1", "E0", "E3", "M2", "T1", "C1"
    source_type: str         # "prediction" | "evidence_status" | "cell" | "measured" | "textbook" | "case"
    content: str             # the text shown to the LLM
    metadata: dict = field(default_factory=dict)


@dataclass
class StructuredPrompt:
    system_prompt: str
    user_prompt: str
    tag_registry: Dict[str, TaggedEvidence]
    use_features: bool = True


def _fmt_share(x: float) -> str:
    return f"{x:+.3f}"


def _mv(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:+.2f} mV"


def positive_classes(ev: RecordEvidence, thresholds: Dict[str, float]) -> List[str]:
    """Classes called positive at their frozen thresholds, highest probability first."""
    return sorted((n for n in CLASS_NAMES if ev.probs[n] >= thresholds[n]), key=lambda n: -ev.probs[n])


def both_positive_sentence(p: str, c: str) -> str:
    return (f"both {p} and {c} are called positive; the evidence describes what made {p} score higher than {c}, "
            f"not why {c} was rejected.")


def summary_opening(ev: RecordEvidence, thresholds: Dict[str, float]) -> List[str]:
    """The sentences the Summary must open with (checked by the run script)."""
    p, c = ev.pred_class, ev.contrast_class
    pos = positive_classes(ev, thresholds)
    first = ("Called positive at the validation-tuned thresholds: " +
             ", ".join(f"{n} ({ev.probs[n]:.2f})" for n in pos) + "." if pos else
             f"No class is called positive at its validation-tuned threshold; the highest probability is "
             f"{p} ({ev.probs[p]:.2f}).")
    out = [first, f"The attribution evidence (ΔIG) explains why {p} scored above {c}."]
    if c in pos:
        out.append(both_positive_sentence(p, c)[0].upper() + both_positive_sentence(p, c)[1:])
    return out


class PromptBuilder:
    def __init__(self, system_prompt_path: str = LLM_SYSTEM_PROMPT_PATH):
        with open(system_prompt_path, "r") as f:
            self.system_prompt = f.read().strip()

    def build(
        self,
        evidence: RecordEvidence,
        retrieval_result: RetrievalResult,
        thresholds: Dict[str, float],
        features: Optional[RecordFeatures] = None,
        use_features: bool = True,
    ) -> StructuredPrompt:
        """Construct the prompt for one record.

        Args:
            evidence: RecordEvidence from contrastive.evidence.extract_cell_evidence.
            retrieval_result: textbook passages + similar cases.
            thresholds: per-class decision thresholds on calibrated
                probabilities (fold-9, calibration.json).
            features: measured waveform features (segments.features), or None
                if delineation failed.
            use_features: include Block 3 (Prompt 6 ablates it).
        """
        reg: Dict[str, TaggedEvidence] = {}
        blocks = [self._block1(evidence, thresholds, reg),
                  self._block2(evidence, reg)]
        if use_features:
            blocks.append(self._block3(features, reg))
        blocks.append(self._block4(retrieval_result, reg))
        blocks.append(self._task(evidence, use_features, features is not None, thresholds))
        return StructuredPrompt(self.system_prompt, "\n\n".join(blocks), reg, use_features)

    # ------------------------------------------------------------ Block 1
    def _block1(self, ev: RecordEvidence, thresholds: Dict[str, float], reg) -> str:
        p, c = ev.pred_class, ev.contrast_class
        lines = ["## BLOCK 1: PREDICTION [P1]", "",
                 "Calibrated probabilities (fitted on validation data; multi-label, they do not sum to 1), "
                 "each with its own validation-tuned decision threshold:"]
        for name in CLASS_NAMES:
            prob, thr = ev.probs[name], thresholds[name]
            called = "called POSITIVE" if prob >= thr else "not called"
            lines.append(f"  {CLASS_FULL_NAMES[name]}: {prob:.2f} (threshold {thr:.2f}) -> {called}")
        pos = positive_classes(ev, thresholds)
        lines += ["", "Called POSITIVE at the validation-tuned thresholds (multi-label: several classes can be "
                      "positive at once): " + (", ".join(f"{n} ({ev.probs[n]:.2f})" for n in pos) if pos else
                                               "none (no class reaches its threshold)") + "."]
        lines += [f"Predicted class (highest calibrated probability): {CLASS_FULL_NAMES[p]}, {ev.probs[p]:.2f}"
                  + ("" if p in pos else " (NOT called positive: below its threshold)") + "."]
        if ev.contrast_source == "runner_up":
            lines.append(f"Contrast class: {CLASS_FULL_NAMES[c]}, {ev.probs[c]:.2f} (the runner-up).")
        else:
            lines.append(f"Contrast class: {CLASS_FULL_NAMES[c]}, {ev.probs[c]:.2f}. The runner-up "
                         f"({ev.runner_up_class}, {ev.probs[ev.runner_up_class]:.2f}) is below {CONTRAST_MIN_PROB:.1f}, "
                         f"so the contrast is the class most often confused with {p} on validation data, chosen "
                         f"in advance.")
        if ev.probs[c] < CONTRAST_MIN_PROB:
            lines.append(f"NOTE: the contrast class has a low probability ({ev.probs[c]:.2f}); the model does not "
                         f"seriously consider it.")
        if c in pos:
            lines.append(f"NOTE: {both_positive_sentence(p, c)}")
        lines += ["", f"All attribution evidence below is evidence for {p} over {c}, or for {c} over {p}: it explains "
                      f"why {p} scored above {c}. It says what moved the model, not what the ECG shows."]
        text = "\n".join(lines)
        reg["P1"] = TaggedEvidence("P1", "prediction", text, {"probs": ev.probs, "thresholds": thresholds,
                                                             "pred": p, "contrast": c, "positive": pos})
        return text

    # ------------------------------------------------------------ Block 2
    def _cell_line(self, tag: str, cell: CellEvidence, ev: RecordEvidence, role: str) -> str:
        p, c = ev.pred_class, ev.contrast_class
        where = f"Lead {cell.lead}, {cell.region_label}"
        if cell.segment is None and ev.granularity == "lead_x_segment":
            where += " [NOT a waveform segment: do not name a wave for it]"
        towards = f"pushed the model towards {p} over {c}" if role == "supporting" else \
            f"pushed the model towards {c} over {p}"
        return f"[{tag}] {where}: signed share {_fmt_share(cell.signed_share)} ({towards})"

    def _block2(self, ev: RecordEvidence, reg) -> str:
        p, c = ev.pred_class, ev.contrast_class
        gran = ("lead x segment cells" if ev.granularity == "lead_x_segment"
                else "whole leads only (delineation failed: no segment names)")
        status = [
            f"Delineation quality: {ev.delineation_quality}. Granularity: {gran}.",
            f"Total net ΔIG share: {_fmt_share(ev.total_net_share)} "
            f"({'NEGATIVE' if ev.total_net_share < 0 else 'positive'}).",
            f"Cells supporting {p} over {c} (share >= {ev.min_share:.2f}): {ev.n_supporting}, "
            f"summed share {_fmt_share(ev.supporting_share_sum)}.",
            f"Cells supporting {c} over {p} (share <= -{ev.min_share:.2f}): {ev.n_opposing}, "
            f"summed share {_fmt_share(ev.opposing_share_sum)}.",
        ]
        warn = ev.flag_texts()
        if warn:
            status.append("Warnings: " + "; ".join(warn) + ".")
        e0 = "\n".join(status)
        reg["E0"] = TaggedEvidence("E0", "evidence_status", e0, {"evidence": ev})

        lines = ["## BLOCK 2: ATTRIBUTION EVIDENCE (contrastive Integrated Gradients, ΔIG)", "",
                 f"ΔIG = IG({p}) − IG({c}), computed against a flat baseline (each lead's mean value). A cell is "
                 f"one lead x one waveform segment. Signed share = the cell's net ΔIG / the record's total |ΔIG|: "
                 f"positive = pushed the model towards {p} over {c}; negative = towards {c} over {p}. "
                 f"This is model attribution, not a measurement of the ECG.", "",
                 f"[E0] Evidence status", *[f"     {s}" for s in status], ""]
        n = 1
        lines.append(f"Supporting cells (top {ev.k}, towards {p} over {c}):")
        if not ev.supporting:
            lines.append(f"  (none: no cell reaches +{ev.min_share:.2f})")
        for cell in ev.supporting:
            tag = f"E{n}"; n += 1
            line = self._cell_line(tag, cell, ev, "supporting")
            lines.append("  " + line)
            reg[tag] = TaggedEvidence(tag, "cell", line, {"cell": cell, "role": "supporting"})
        lines += ["", f"Opposing cells (top {ev.k}, towards {c} over {p}):"]
        if not ev.opposing:
            lines.append(f"  (none: no cell reaches -{ev.min_share:.2f})")
        for cell in ev.opposing:
            tag = f"E{n}"; n += 1
            line = self._cell_line(tag, cell, ev, "opposing")
            lines.append("  " + line)
            reg[tag] = TaggedEvidence(tag, "cell", line, {"cell": cell, "role": "opposing"})
        return "\n".join(lines)

    # ------------------------------------------------------------ Block 3
    def _block3(self, f: Optional[RecordFeatures], reg) -> str:
        """Only features that were actually measured are listed; a value that could not be
        measured (None) is left out, never shown as 0 or n/a."""
        lines = ["## BLOCK 3: MEASURED WAVEFORM FEATURES (from the signal, independent of the model)", ""]
        if f is None:
            lines.append("(Not available: delineation failed. No waveform finding can be stated for this record.)")
            return "\n".join(lines)
        lines += ["Measured on every delineated beat, median over beats. Baseline = PR segment. ST at J point + 60 ms. "
                  "Thresholds: ST elevation >= 0.10 mV (V2-V3: 0.15 mV women, 0.20 mV men >= 40 y, 0.25 mV men "
                  "< 40 y); ST depression <= -0.05 mV; T inverted / upright = beyond -/+0.10 mV, flat = within "
                  "+/-0.10 mV; QRS >= 120 ms prolonged, 110-119 ms borderline. R = tallest positive QRS deflection; "
                  "Q/S = deepest negative QRS deflection (Q, S or QS). Values marked UNCERTAIN come from less "
                  "reliable delineation or from a measurement that agrees poorly with reference ECG algorithms. "
                  "Anything not listed was not measurable in this record.", ""]
        sex = f.sex or "unknown sex"
        rec = []
        if f.qrs_duration_ms is not None:
            rec.append(f"QRS duration {f.qrs_duration_ms:.0f} ms: {f.qrs_status}" + (" UNCERTAIN" if f.qrs_uncertain else ""))
        if f.sokolow_lyon_mv is not None:
            rec.append(f"Sokolow-Lyon voltage Q/S(V1) + max R(V5, V6) = {f.sokolow_lyon_mv:.2f} mV "
                       f"(criterion >= 3.5 mV: {'MET' if f.sokolow_lyon_met else 'not met'})"
                       + (" UNCERTAIN" if f.voltage_uncertain else ""))
        if f.cornell_mv is not None:
            crit = (f"criterion > {f.cornell_threshold_mv:.1f} mV for {sex}: "
                    f"{'MET' if f.cornell_met else 'not met'}") if f.cornell_met is not None else "sex unknown"
            rec.append(f"Cornell voltage R(aVL) + Q/S(V3) = {f.cornell_mv:.2f} mV ({crit})"
                       + (" UNCERTAIN" if f.voltage_uncertain else ""))
        if rec:
            m1 = "Record level: " + "; ".join(rec) + ". Notes: " + " ".join(f.notes)
            lines.append(f"[M1] {m1}")
            reg["M1"] = TaggedEvidence("M1", "measured", m1, {"lead": None, "features": f})
        for i, lf in enumerate(f.leads, start=2):
            tag = f"M{i}"
            parts = []
            if lf.st_j60_mv is not None:
                st = f"ST(J+60) {lf.st_j60_mv:+.3f} mV ({lf.st_status}" + \
                    (f"; elevation threshold {lf.st_elevation_threshold_mv:.2f} mV" if lf.lead in ("V2", "V3") else "") + ")"
                parts.append(st + (" UNCERTAIN" if lf.st_uncertain else ""))
            amps = []
            if lf.r_amp_mv is not None:
                amps.append(f"R {lf.r_amp_mv:.2f} mV")
            if lf.s_amp_mv is not None:
                amps.append(f"Q/S {lf.s_amp_mv:.2f} mV")
            if amps:
                parts.append(", ".join(amps) + (" UNCERTAIN" if lf.amp_uncertain else ""))
            if lf.t_polarity:
                parts.append(f"T wave {lf.t_polarity}" + (" UNCERTAIN" if lf.t_uncertain else ""))
            if not parts:
                continue
            text = f"Lead {lf.lead}: " + "; ".join(parts)
            lines.append(f"[{tag}] {text}")
            reg[tag] = TaggedEvidence(tag, "measured", text, {"lead": lf.lead, "lead_features": lf, "features": f})
        return "\n".join(lines)

    # ------------------------------------------------------------ Block 4
    def _block4(self, rr: RetrievalResult, reg) -> str:
        lines = ["## BLOCK 4: RETRIEVED REFERENCE MATERIAL", "",
                 "Textbook passages describe general criteria; they are NOT findings of this record.", ""]
        if not rr.textbook_results:
            lines.append("(No textbook passages retrieved.)")
        for i, r in enumerate(rr.textbook_results, start=1):
            tag = f"T{i}"
            ps = r.passage
            src = f"; source: {ps.source}" if getattr(ps, "source", None) else ""
            content = (f"(similarity {r.similarity_score:.2f}; topic {ps.condition} / {ps.morphology}{src})\n"
                       f"     {ps.text}")
            lines += [f"[{tag}] {content}", ""]
            reg[tag] = TaggedEvidence(tag, "textbook", content, {"textbook_result": r})
        lines += ["Similar training-set cases (retrieved by similarity of their attribution summaries; their "
                  "labels are cardiologist labels of THOSE records, not of this one):", ""]
        if not rr.case_results:
            lines.append("(No similar cases retrieved.)")
        for i, r in enumerate(rr.case_results, start=1):
            tag = f"C{i}"
            e = r.entry
            contrast = getattr(e, "contrast_class", None) or e.runner_up_class
            content = (f"(similarity {r.similarity_score:.2f}) training record {e.record_id}; "
                       f"true labels: {', '.join(e.true_labels) or 'none'}; model predicted {e.pred_class} "
                       f"({e.pred_probs[CLASS_NAMES.index(e.pred_class)]:.2f}) contrasted with {contrast}; "
                       f"attribution summary: \"{e.evidence_summary}\"")
            lines += [f"[{tag}] {content}", ""]
            reg[tag] = TaggedEvidence(tag, "case", content, {"case_result": r})
        return "\n".join(lines).rstrip()

    # ------------------------------------------------------------ task
    def _task(self, ev: RecordEvidence, use_features: bool, have_features: bool,
              thresholds: Dict[str, float]) -> str:
        p, c = ev.pred_class, ev.contrast_class
        pos = positive_classes(ev, thresholds)
        opening = summary_opening(ev, thresholds)
        rules = [
            "Begin the Summary with exactly these sentences, tagged [P1], before anything else: " +
            " ".join(f'"{o}"' for o in opening),
            "Several classes can be called positive at once. Never write that a class called positive was "
            "rejected, ruled out, excluded or not predicted, and never describe the gap between two classes "
            "called positive as a \"decision margin\"." + (f" Here {', '.join(pos)} are all called positive." if
                                                           len(pos) > 1 else ""),
            "Tag every sentence that makes a claim with the id(s) it rests on, e.g. [E2], [M5], [T1], "
            "[E1, M3]. Use only ids that appear above. If something cannot be supported by a tag, write "
            "[UNSUPPORTED] instead of inventing support.",
            f"Describe attribution evidence (E tags) only as \"pushed the model towards {p} over {c}\" "
            f"(supporting cells) or \"pushed the model towards {c} over {p}\" (opposing cells), using exactly "
            "this wording. It is never proof of a clinical finding.",
            "Name a lead and segment only as written in the E tag you cite. Cells labelled \"undelineated "
            "samples\" or \"whole lead\" must not be called a P wave, QRS, ST segment or T wave.",
            f"Never attribute the decision for {p} to a lead or segment that is not among the supporting "
            "cells (E tags listed under \"Supporting cells\").",
        ]
        if use_features and have_features:
            rules.append("State a waveform finding (e.g. ST elevation, ST depression, T-wave inversion, prolonged "
                         "QRS, voltage criteria for hypertrophy) only if a measured value in an M tag shows it, and "
                         "cite that M tag. If the value is marked UNCERTAIN, say so. Do not mention findings that "
                         "were not measured (e.g. Q waves, axis, rhythm).")
        else:
            rules.append("No measured waveform features are available: do not state any waveform finding "
                         "(ST elevation/depression, T inversion, QRS width, voltage, Q waves, axis, rhythm) about "
                         "this record.")
        rules.append("Textbook passages and similar cases give context only. Never conclude that this record shows "
                     "a finding because a passage or a similar case mentions it.")
        rules.append("Use a retrieved passage (T) or similar case (C) only if it bears directly on THIS record's "
                     "attribution evidence or measured values, and say how in the same sentence (e.g. which of this "
                     "record's leads, segments or values it concerns). If none does, omit the Reference context "
                     "section entirely. Do not write sentences that only describe what the references contain, and "
                     "no sentences about this report itself.")
        rules.append("Say explicitly when the evidence is weak (few supporting cells, small shares) or when the "
                     "contrast class has a low probability.")
        if "negative_total" in ev.flags or "few_supporting" in ev.flags:
            rules.append(f"THIS RECORD: the total net ΔIG is {_fmt_share(ev.total_net_share)} and {ev.n_supporting} "
                         f"cell(s) support {p} [E0]. Say so explicitly, early: the evidence is described relative to "
                         f"a flat baseline, and the regions listed mainly argue for {c}, not for {p}. Do not invent "
                         f"supporting evidence to fill the gap.")
        if c in pos:
            ask = (f"Write a short explanation of why the model scored {CLASS_FULL_NAMES[p]} above "
                   f"{CLASS_FULL_NAMES[c]} (both are called positive). Rules:")
        else:
            ask = (f"Write a short explanation of why the model scored {CLASS_FULL_NAMES[p]} above "
                   f"{CLASS_FULL_NAMES[c]}. Rules:")
        out = ["## YOUR TASK", "", ask, ""]
        out += [f"{i}. {r}" for i, r in enumerate(rules, start=1)]
        out += ["", "Structure (plain text, short headings, one claim per sentence):",
                "  Summary (the required opening sentences, then 1-2 sentences)",
                f"  Attribution evidence: what pushed the model towards {p} over {c}, and what pushed it towards {c}",
                "  Measured findings" + ("" if use_features and have_features else " (write: none available)"),
                "  Reference context (only if a passage or case bears directly on this record; otherwise omit)",
                "  Limitations and confidence", "",
                "Begin."]
        return "\n".join(out)
