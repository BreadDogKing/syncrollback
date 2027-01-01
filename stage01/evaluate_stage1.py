"""Stage 1 Unified Evaluator & Comparison Table Generator.

Evaluates one or more Stage 1 policy directories (`no_retain`, `repeated_input`,
`fixed_holdback`, `selective_retain`) on the exact same manifest and reports:
  1. Actual LLM-input mean re-submitted old frames (proving equal-budget control);
  2. `OmniSTEval` `CA-LongYAAL`, `CU-LongYAAL`, `BLEU`, `chrF` (when long-form
     `speech_segmentation` + `ref_sentences_file` are provided) OR utterance-level
     `sacrebleu` `BLEU`/`chrF` + mean `CU/CA` latency fallback;
  3. `XCOMET-XL/XXL` utterance quality score AND **Boundary Commit Error-Span Rate**
     (mapping XCOMET's `major`/`critical` character-level `error_spans` directly back to
     the exact turn in `turn_audit.jsonl` that committed those characters — immune to
     synonym paraphrasing noise!);
  4. **Split-Word Cut Diagnostics**: tracks turns where a source word's `(start, end)`
     physically straddled a chunk boundary, comparing error rates & retention behavior;
  5. **Long-Pause (`>=600ms`) Unconsumed Word Omission Audit**: counts `clause_pause_flushed`
     turns where `last_active_speech_frame - consumed_audio_frontier >= 4` and measures
     whether XCOMET flags higher omission/error rates on those utterances.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
OMNI_DIR = REPO_ROOT / "third_party" / "OmniSTEval"
if OMNI_DIR.is_dir() and str(OMNI_DIR) not in sys.path:
    sys.path.insert(0, str(OMNI_DIR))

logger = logging.getLogger(__name__)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def _manifest_utt_id(record: Dict[str, Any], index: int) -> str:
    return str(record.get("id") or record.get("utt_id") or f"utt_{index:05d}")


def _validate_prediction_coverage(
    manifest_records: Sequence[Dict[str, Any]],
    instances: Sequence[Dict[str, Any]],
) -> List[str]:
    expected_ids = [_manifest_utt_id(record, index) for index, record in enumerate(manifest_records)]
    prediction_ids = [str(instance.get("index", "")) for instance in instances]
    if len(set(expected_ids)) != len(expected_ids):
        raise RuntimeError("Manifest contains duplicate prediction IDs; evaluation requires unique IDs.")
    if len(set(prediction_ids)) != len(prediction_ids):
        raise RuntimeError("Prediction coverage contains duplicate IDs.")
    expected_set = set(expected_ids)
    prediction_set = set(prediction_ids)
    missing = sorted(expected_set - prediction_set)
    unexpected = sorted(prediction_set - expected_set)
    if missing or unexpected or len(prediction_ids) != len(expected_ids):
        raise RuntimeError(
            "Prediction coverage does not match the manifest: "
            f"expected={len(expected_ids)} actual={len(prediction_ids)} "
            f"missing={missing[:10]} unexpected={unexpected[:10]}"
        )
    return expected_ids


def attribute_error_spans_to_turns(
    turn_audits_for_utt: Sequence[Dict[str, Any]],
    error_spans: Sequence[Dict[str, Any]],
    *,
    severities: Tuple[str, ...] = ("major", "critical"),
) -> Dict[str, Any]:
    """Map XCOMET character-level `error_spans` back to the exact committing turn.

    Avoids naive LCP synonym noise by using neural `major`/`critical` error spans directly!
    """
    boundary_turns = 0
    boundary_turns_with_err = 0
    non_boundary_turns = 0
    non_boundary_turns_with_err = 0
    long_pause_unconsumed_turns = 0
    long_pause_unconsumed_with_err = 0

    filtered_spans = [
        (int(sp.get("start", 0)), int(sp.get("end", 0)))
        for sp in error_spans
        if str(sp.get("severity", "major")).lower() in severities
        and int(sp.get("end", 0)) > int(sp.get("start", 0))
    ]

    for turn in turn_audits_for_utt:
        c0 = int(turn.get("char_start", 0))
        c1 = int(turn.get("char_end", 0))
        has_overlap = any(max(c0, s0) < min(c1, s1) for s0, s1 in filtered_spans) if c1 > c0 else False

        is_boundary = bool(turn.get("cut_in_unfinished_word", False))
        if is_boundary:
            boundary_turns += 1
            if has_overlap:
                boundary_turns_with_err += 1
        else:
            non_boundary_turns += 1
            if has_overlap:
                non_boundary_turns_with_err += 1

        if bool(turn.get("long_pause_unconsumed_flag", False)):
            long_pause_unconsumed_turns += 1
            if has_overlap:
                long_pause_unconsumed_with_err += 1

    return {
        "boundary_turns": boundary_turns,
        "boundary_turns_with_err": boundary_turns_with_err,
        "non_boundary_turns": non_boundary_turns,
        "non_boundary_turns_with_err": non_boundary_turns_with_err,
        "long_pause_unconsumed_turns": long_pause_unconsumed_turns,
        "long_pause_unconsumed_with_err": long_pause_unconsumed_with_err,
    }


def compute_split_word_diagnostics(
    records: Sequence[Dict[str, Any]],
    audits_by_utt: Dict[str, List[Dict[str, Any]]],
    preds_by_utt: Dict[str, str],
) -> Dict[str, Any]:
    """Count source words physically straddling chunk boundaries & retention coverage on those cuts."""
    total_split_words = 0
    split_words_retained = 0
    split_word_lexicon_hits = 0
    split_word_lexicon_total = 0
    aligned_utterances = sum(1 for record in records if record.get("words"))

    for idx, rec in enumerate(records):
        utt_id = str(rec.get("id") or rec.get("utt_id") or f"utt_{idx:05d}")
        turns = audits_by_utt.get(utt_id, [])
        if not turns:
            continue
        cut_times_ms = [
            float(t["chunk_end_ms"]) for t in turns if not t.get("is_final_turn", False)
        ]
        pred_low = preds_by_utt.get(utt_id, "").lower()
        words = rec.get("words") or []
        for w in words:
            if not isinstance(w, dict):
                continue
            ws = 1000.0 * float(w.get("start", w.get("start_sec", 0.0)))
            we = 1000.0 * float(w.get("end", w.get("end_sec", ws)))
            if we <= ws:
                continue
            for t_idx, cut_ms in enumerate(cut_times_ms):
                # Word physically straddles the chunk cut (`ws < cut_ms < we`)
                if ws + 20.0 < cut_ms < we - 20.0:
                    total_split_words += 1
                    if int(turns[t_idx].get("planned_retain_frames", 0)) > 0:
                        split_words_retained += 1
                    tgt_gloss = str(w.get("target_gloss") or "").strip().lower()
                    if tgt_gloss:
                        split_word_lexicon_total += 1
                        if tgt_gloss in pred_low:
                            split_word_lexicon_hits += 1
                    break

    return {
        "aligned_utterances": aligned_utterances,
        "unaligned_utterances": len(records) - aligned_utterances,
        "total_split_words": total_split_words,
        "split_word_retention_recall": (
            split_words_retained / total_split_words if total_split_words > 0 else 0.0
        ),
        "split_word_lexicon_acc": (
            split_word_lexicon_hits / split_word_lexicon_total
            if split_word_lexicon_total > 0
            else None
        ),
    }


def _compute_sacrebleu_fallback(hyps: Sequence[str], refs: Sequence[str], tgt_lang: str) -> Dict[str, float]:
    try:
        import sacrebleu

        tok = {"zh": "zh", "ja": "ja-mecab"}.get(tgt_lang.lower(), "13a")
        try:
            bleu = float(sacrebleu.corpus_bleu(list(hyps), [list(refs)], tokenize=tok).score)
        except Exception:
            bleu = float(sacrebleu.corpus_bleu(list(hyps), [list(refs)], tokenize="13a").score)
        chrf = float(sacrebleu.corpus_chrf(list(hyps), [list(refs)]).score)
        return {"BLEU": bleu, "chrF": chrf}
    except Exception:
        return {"BLEU": 0.0, "chrF": 0.0}


def evaluate_policy_dir(
    exp_dir: Path,
    manifest_records: Sequence[Dict[str, Any]],
    *,
    tgt_lang: str,
    omnisteval_manifest: Optional[Dict[str, Any]] = None,
    comet_model: str = "",
    precomputed_xcomet: Optional[Dict[str, Dict[str, Any]]] = None,
    require_xcomet: bool = False,
) -> Dict[str, Any]:
    """Evaluate one Stage 1 policy directory and save `eval_metrics.json` inside it."""
    omni_jsonl = exp_dir / "instances.omnisteval.jsonl"
    audit_jsonl = exp_dir / "turn_audit.jsonl"
    run_sum_path = exp_dir / "run_summary.json"

    instances = _load_jsonl(omni_jsonl)
    audits = _load_jsonl(audit_jsonl)
    run_summary = json.loads(run_sum_path.read_text(encoding="utf-8")) if run_sum_path.is_file() else {}
    expected_ids = _validate_prediction_coverage(manifest_records, instances)
    expected_set = set(expected_ids)
    audit_ids = {str(a.get("utt_id", "")) for a in audits}
    missing_audits = sorted(expected_set - audit_ids)
    unexpected_audits = sorted(audit_ids - expected_set)
    if missing_audits or unexpected_audits:
        raise RuntimeError(
            "Turn-audit coverage does not match the manifest: "
            f"expected={len(expected_set)} actual={len(audit_ids)} "
            f"missing={missing_audits[:10]} unexpected={unexpected_audits[:10]}"
        )
    if require_xcomet and not comet_model and precomputed_xcomet is None:
        raise RuntimeError("XCOMET is required but no model or precomputed scores were provided.")

    audits_by_utt: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for a in audits:
        audits_by_utt[str(a["utt_id"])].append(a)
    preds_by_utt = {str(inst["index"]): str(inst.get("prediction", "")) for inst in instances}

    # 1. Quality & Latency via OmniSTEval (long-form) or utterance-level fallback
    quality_latency: Dict[str, Any] = {}
    if omnisteval_manifest and omnisteval_manifest.get("speech_segmentation"):
        from omnisteval.io import dump_instances_jsonl, load_resegmentation_inputs  # type: ignore[import-not-found]
        from omnisteval.resegment import resegment  # type: ignore[import-not-found]
        from omnisteval.scoring import evaluate_instances  # type: ignore[import-not-found]

        char_level = tgt_lang.lower() in {"zh", "ja", "ko"}
        bleu_tok = {"zh": "zh", "ja": "ja-mecab"}.get(tgt_lang.lower(), "13a")
        ref_words, hyp_words, segmentation, ref_sentences = load_resegmentation_inputs(
            speech_segmentation=omnisteval_manifest["speech_segmentation"],
            text_segmentation=None,
            ref_sentences_file=omnisteval_manifest["ref_sentences_file"],
            hypothesis_file=str(omni_jsonl),
            hypothesis_format="jsonl",
            char_level=char_level,
        )
        reseg_instances, reseg_dicts = resegment(
            ref_words,
            hyp_words,
            segmentation,
            ref_sentences,
            lang=None if char_level else tgt_lang,
            char_level=char_level,
        )
        dump_instances_jsonl(reseg_dicts, str(exp_dir / "omnisteval_out"))
        scores, _, _ = evaluate_instances(
            instances=reseg_instances,
            is_longform=True,
            bleu_tokenizer=bleu_tok,
            fix_emission_ca_flag=False,
            compute_quality=True,
            compute_latency=True,
            compute_comet=False,
        )
        quality_latency = {
            k: float(v) if isinstance(v, (int, float, np.floating)) else v
            for k, v in scores.items()
        }
    else:
        hyps = [preds_by_utt.get(str(r.get("id") or r.get("utt_id") or f"utt_{i:05d}"), "") for i, r in enumerate(manifest_records)]
        refs = [str(r.get("target_text") or r.get("ref") or "") for r in manifest_records]
        if any(refs):
            quality_latency.update(_compute_sacrebleu_fallback(hyps, refs, tgt_lang))
        cu_vals = [float(np.mean(inst["delays"])) for inst in instances if inst.get("delays")]
        ca_vals = [float(np.mean(inst["elapsed"])) for inst in instances if inst.get("elapsed")]
        quality_latency["mean_emission_cu_ms"] = float(np.mean(cu_vals)) if cu_vals else 0.0
        quality_latency["mean_emission_ca_ms"] = float(np.mean(ca_vals)) if ca_vals else 0.0

    # 2. XCOMET Utterance Score & Character-Level Boundary Error-Span Attribution
    xcomet_summary: Dict[str, Any] = {}
    xcomet_outputs: Dict[str, Dict[str, Any]] = {}
    if precomputed_xcomet is not None:
        xcomet_outputs = precomputed_xcomet
    elif comet_model:
        try:
            import torch
            from comet import download_model, load_from_checkpoint  # type: ignore[import-untyped]

            ckpt = download_model(comet_model)
            scorer = load_from_checkpoint(ckpt)
            data_items = []
            utt_ids = []
            for i, r in enumerate(manifest_records):
                uid = _manifest_utt_id(r, i)
                src = str(r.get("source_text") or r.get("src") or "")
                ref = str(r.get("target_text") or r.get("ref") or "")
                mt = preds_by_utt.get(uid, "")
                if src and ref:
                    utt_ids.append(uid)
                    data_items.append({"src": src, "mt": mt, "ref": ref})
                elif require_xcomet:
                    raise RuntimeError(f"XCOMET source/reference missing for manifest ID {uid}.")
            if data_items:
                out = scorer.predict(data_items, batch_size=8, gpus=1 if torch.cuda.is_available() else 0)
                scores_list = list(out.scores)
                spans = getattr(out.metadata, "error_spans", None)
                spans_list = list(spans) if spans is not None else [[] for _ in scores_list]
                if len(scores_list) != len(utt_ids) or len(spans_list) != len(utt_ids):
                    raise RuntimeError(
                        "XCOMET score/span count mismatch: "
                        f"expected={len(utt_ids)} scores={len(scores_list)} spans={len(spans_list)}"
                    )
                scored = {
                    uid: {"score": float(score), "error_spans": list(error_spans)}
                    for uid, score, error_spans in zip(utt_ids, scores_list, spans_list)
                }
                xcomet_outputs.update(scored)
            elif require_xcomet:
                raise RuntimeError("XCOMET has no eligible source/reference rows to score.")
        except Exception as exc:
            if require_xcomet:
                raise RuntimeError(f"XCOMET evaluation failed ({comet_model}): {exc}") from exc
            logger.warning("XCOMET evaluation skipped (%s): %s", comet_model, exc)

    if require_xcomet or precomputed_xcomet is not None:
        actual_ids = set(xcomet_outputs)
        expected_set = set(expected_ids)
        missing = sorted(expected_set - actual_ids)
        unexpected = sorted(actual_ids - expected_set)
        if missing or unexpected or len(xcomet_outputs) != len(expected_ids):
            raise RuntimeError(
                "XCOMET coverage does not match the manifest: "
                f"expected={len(expected_ids)} actual={len(xcomet_outputs)} "
                f"missing={missing[:10]} unexpected={unexpected[:10]}"
            )
        invalid_scores = [
            uid for uid, scored in xcomet_outputs.items()
            if not math.isfinite(float(scored.get("score", float("nan"))))
        ]
        if invalid_scores:
            raise RuntimeError(f"XCOMET contains non-finite scores for IDs: {invalid_scores[:10]}")

    if xcomet_outputs:
        scores_all = [float(v["score"]) for v in xcomet_outputs.values()]
        boundary_agg = defaultdict(int)
        pause_agg = defaultdict(int)
        aligned_ids = {
            _manifest_utt_id(record, index)
            for index, record in enumerate(manifest_records)
            if record.get("words")
        }
        for uid, x_res in xcomet_outputs.items():
            attr = attribute_error_spans_to_turns(
                audits_by_utt.get(uid, []),
                x_res.get("error_spans", []),
            )
            if uid in aligned_ids:
                for key in (
                    "boundary_turns",
                    "boundary_turns_with_err",
                    "non_boundary_turns",
                    "non_boundary_turns_with_err",
                ):
                    boundary_agg[key] += int(attr[key])
            for key in ("long_pause_unconsumed_turns", "long_pause_unconsumed_with_err"):
                pause_agg[key] += int(attr[key])
        counts = {**boundary_agg, **pause_agg}
        xcomet_summary = {
            "xcomet_mean": float(100.0 * sum(scores_all) / max(1, len(scores_all))),
            "num_scored": len(scores_all),
            "num_expected": len(expected_ids),
            "boundary_metric_utterances": len(aligned_ids & set(xcomet_outputs)),
            "boundary_metric_unaligned_excluded": len(expected_ids) - len(aligned_ids),
            "boundary_turn_error_rate": (
                boundary_agg["boundary_turns_with_err"] / max(1, boundary_agg["boundary_turns"])
            ),
            "non_boundary_turn_error_rate": (
                boundary_agg["non_boundary_turns_with_err"] / max(1, boundary_agg["non_boundary_turns"])
            ),
            "long_pause_unconsumed_error_rate": (
                pause_agg["long_pause_unconsumed_with_err"] / max(1, pause_agg["long_pause_unconsumed_turns"])
                if pause_agg["long_pause_unconsumed_turns"] > 0
                else 0.0
            ),
            "counts": counts,
        }

    # 3. Split-word diagnostics
    split_diag = compute_split_word_diagnostics(manifest_records, audits_by_utt, preds_by_utt)

    result = {
        "policy": run_summary.get("policy", exp_dir.name),
        "exp_dir": str(exp_dir),
        "budget_and_telemetry": run_summary,
        "quality_latency": quality_latency,
        "xcomet": xcomet_summary,
        "split_word_diagnostics": split_diag,
    }
    (exp_dir / "eval_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def format_comparison_markdown(results: Sequence[Dict[str, Any]]) -> str:
    """Render a clean Markdown comparison table for ACL 2027 Stage 1 verification."""
    headers = [
        "Policy",
        "Actual Old Frames (LLM in)",
        "Retain Rate",
        "BLEU",
        "chrF",
        "XCOMET-XL/XXL (n/N)",
        "Boundary Err% (aligned n)",
        "CA-LongYAAL / CA-ms",
        "LongPause Unconsumed",
    ]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in results:
        bt = r.get("budget_and_telemetry", {})
        ql = r.get("quality_latency", {})
        xc = r.get("xcomet", {})
        ca_val = ql.get("LongYAAL_CA", ql.get("YAAL_CA", ql.get("mean_emission_ca_ms", 0.0)))
        row = [
            str(r.get("policy", "")),
            f"{float(bt.get('actual_mean_resubmitted_old_frames', 0.0)):.2f}",
            f"{100.0 * float(bt.get('retain_trigger_rate', 0.0)):.1f}%",
            f"{float(ql.get('BLEU', 0.0)):.2f}",
            f"{float(ql.get('chrF', 0.0)):.2f}",
            (
                f"{float(xc.get('xcomet_mean', 0.0)):.2f} "
                f"({int(xc.get('num_scored', 0))}/{int(xc.get('num_expected', 0))})"
                if xc else "N/A"
            ),
            (
                f"{100.0 * float(xc.get('boundary_turn_error_rate', 0.0)):.1f}% "
                f"({int(xc.get('boundary_metric_utterances', 0))} utt / "
                f"{int(xc.get('counts', {}).get('boundary_turns', 0))} turns)"
                if xc else "N/A"
            ),
            f"{float(ca_val):.1f}",
            str(int(bt.get("long_pause_unconsumed_count", 0))),
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Stage 1 Unified Evaluator & Comparison Table.")
    parser.add_argument("--manifest-jsonl", required=True)
    parser.add_argument("--tgt-lang", required=True)
    parser.add_argument("--exp-dirs", nargs="+", required=True, help="One or more Stage 1 policy dirs")
    parser.add_argument("--omnisteval-manifest", default="", help="Optional OmniSTEval long-form JSON")
    parser.add_argument("--comet-model", default="", help="e.g. Unbabel/XCOMET-XL or Unbabel/XCOMET-XXL")
    parser.add_argument("--require-xcomet", action="store_true", help="Fail unless every manifest sample has a finite XCOMET score")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    manifest_records = _load_jsonl(Path(args.manifest_jsonl))
    omni_manifest = (
        json.loads(Path(args.omnisteval_manifest).read_text(encoding="utf-8"))
        if args.omnisteval_manifest
        else None
    )

    results = [
        evaluate_policy_dir(
            Path(d),
            manifest_records,
            tgt_lang=args.tgt_lang,
            omnisteval_manifest=omni_manifest,
            comet_model=args.comet_model,
            require_xcomet=args.require_xcomet,
        )
        for d in args.exp_dirs
    ]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = format_comparison_markdown(results)
    (out_dir / "comparison_table.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()


def physical_word_observations(record: dict, turns: Sequence[dict]) -> dict:
    """Share physical MFA cuts across arms and score actual encoded old-frame intervals."""
    from stage01.causal_boundaries import CHUNK, FRAME, coverage, reference_cut

    cuts, words = [], {}
    if (len(turns) != len(record["cuts"]) + 1 or not turns[-1]["is_final_turn"]
            or turns[-1]["end_sample"] != record["samples"] or turns[-1]["planned_retain_frames"]):
        raise ValueError("Incomplete physical turn ledger")
    for i, turn in enumerate(turns):
        # Legacy receipts stored S as adapted_valid_frames. Only pre-decode shortens D.
        encoded = turn.get("encoder_valid_frames", turn["adapted_valid_frames"])
        pre = turn.get("policy", "").startswith("pre_decode_")
        draft = turn.get("llm_draft_frames", None if pre else encoded)
        if (encoded != turn["adapted_valid_frames"]
                or draft != encoded - (turn["planned_retain_frames"] if pre else 0)
                or (pre and (draft != turn["committed_audio_frames"]
                             or turn["llm_repeated_frames"] != 0))):
            raise ValueError("Encoder, draft and commit counts disagree")
        old = turn["actual_resubmitted_old_frames"]
        planned = turns[i-1]["planned_retain_frames"] if i else 0
        cursor = i * CHUNK
        if (turn["utt_id"] != record["id"] or turn["turn_idx"] != i or turn["new_start_sample"] != cursor
                or turn["end_sample"] != min(cursor + CHUNK, record["samples"])
                or turn["is_final_turn"] != (i == len(turns)-1)
                or old != planned or turn["carried_samples"] != planned * FRAME
                or turn["received_start_sample"] != cursor - planned * FRAME
                or turn["raw_slice_start_sample"] != cursor - old * FRAME
                or turn["llm_old_end_sample"] != cursor or old > turn["adapted_valid_frames"]
                or turn["adapted_valid_frames"] != turn["num_audio_frames_in_turn"]):
            raise ValueError("Plan and actual receipt disagree")
        if not i:
            continue
        ref = record["cuts"][i-1]
        ref_now = dict(cut=cursor, **reference_cut(record["word_intervals"], cursor))
        if ref != ref_now:
            raise ValueError("MFA grid drift")
        observed = coverage(ref, cursor, turn["raw_slice_start_sample"], turn["llm_old_end_sample"])
        cuts.append(dict(**ref, received=old, coverage=observed, llm_received_full_coverage=observed=="full"))
        if ref["category"] == "word" and ref["index"] not in words:
            complete = (ref["end"]-1)//CHUNK
            if complete >= len(turns):
                raise ValueError("Word extends beyond source")
            words[ref["index"]] = dict(word=ref["index"], first_cut_turn=i-1, complete_turn=complete,
                                       main=ref["main"])
    return dict(cuts=cuts, words=list(words.values()), total=sum(x["received"] for x in cuts))
