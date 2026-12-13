"""Stage 0b: Calibrate Top-8 Qwen3 GQA Cross-Modal Alignment Heads (`top8_heads_{lang}.json`).

Runs teacher-forced decoding on ~500 word-aligned dev utterances using our native SDPA
`qwen3_raw_kv_fastdoa` hook (zero `eager` fallback!), aggregates per-head audio alignment
scores across all `(layer_idx, q_head)` pairs via `calibrate_top_alignment_heads`, and saves
`checkpoints/top8_heads_{lang}.json` for Stage 1 Fast-DOA tracking.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from proposed_modules.backbone_simulsense import WhisperQwenSTModel  # noqa: E402
from proposed_modules.device_compat import autocast_context, resolve_device  # noqa: E402
from proposed_modules.fast_doa_observer import calibrate_top_alignment_heads  # noqa: E402
from proposed_modules.qwen3_raw_kv_fastdoa import fast_doa_observer_context  # noqa: E402
from stage01.train_probe import load_wav_segment, parse_word_spans  # noqa: E402

logger = logging.getLogger(__name__)


class AllHeadCalibrationObserver:
    """Captures exact rotated Q/K audio cross-attention for ALL `(L, H_q)` heads on teacher-forced targets."""

    def __init__(self, num_layers: int, num_q_heads: int) -> None:
        self.num_layers = num_layers
        self.num_q_heads = num_q_heads
        self._audio_start = 0
        self._audio_end = 0
        self._target_start = 0
        self._target_len = 0
        self._active = False
        self._layer_mats: Dict[int, torch.Tensor] = {}

    def start_utterance(
        self,
        *,
        audio_start: int,
        audio_end: int,
        target_start: int,
        target_len: int,
    ) -> None:
        self._audio_start = int(audio_start)
        self._audio_end = int(audio_end)
        self._target_start = int(target_start)
        self._target_len = int(target_len)
        self._layer_mats = {}
        self._active = True

    def stop_utterance(self) -> None:
        self._active = False

    @torch.no_grad()
    def record_rotated_qk(
        self,
        layer_idx: int,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        scaling: float | None = None,
    ) -> None:
        if not self._active or self._target_len <= 0:
            return
        # `query_states`: [1, H_q, Q_len, D], `key_states`: [1, H_kv, K_len, D]
        q_len = int(query_states.size(2))
        k_len = int(key_states.size(2))
        if self._audio_end > k_len or self._target_start + self._target_len > q_len:
            return

        num_q = int(query_states.size(1))
        num_kv = int(key_states.size(1))
        group = num_q // num_kv
        scale = float(scaling) if scaling is not None else 1.0 / math.sqrt(int(query_states.size(-1)))

        # Queries predicting each target token sit at `[target_start - 1 : target_start - 1 + target_len]`
        q_start = max(0, self._target_start - 1)
        q_slice = query_states[0, :, q_start : q_start + self._target_len, :].float()  # [H_q, T_tgt, D]
        k_all = key_states[0, :, :, :].float()  # [H_kv, K_len, D]
        k_expanded = k_all.repeat_interleave(group, dim=0)  # [H_q, K_len, D]

        # Causal attention logits from target queries to all keys, masked causally
        logits = torch.matmul(q_slice, k_expanded.transpose(1, 2)) * scale  # [H_q, T_tgt, K_len]
        q_positions = torch.arange(q_start, q_start + self._target_len, device=logits.device).unsqueeze(1)
        k_positions = torch.arange(k_len, device=logits.device).unsqueeze(0)
        causal_mask = k_positions > q_positions
        logits = logits.masked_fill(causal_mask.unsqueeze(0), float("-inf"))

        probs = torch.softmax(logits, dim=-1)
        audio_probs = probs[:, :, self._audio_start : self._audio_end].detach().cpu()  # [H_q, T_tgt, S]
        self._layer_mats[int(layer_idx)] = audio_probs

    def build_all_head_tensor(self) -> torch.Tensor:
        """Return `[num_layers, num_q_heads, T_tgt, S]` float32 tensor."""
        if not self._layer_mats:
            return torch.empty((self.num_layers, self.num_q_heads, 0, 0), dtype=torch.float32)
        sample = next(iter(self._layer_mats.values()))
        t_tgt, s_len = int(sample.shape[1]), int(sample.shape[2])
        out = torch.zeros((self.num_layers, self.num_q_heads, t_tgt, s_len), dtype=torch.float32)
        for l_idx, mat in self._layer_mats.items():
            if 0 <= l_idx < self.num_layers:
                out[l_idx] = mat
        return out


def build_monotonic_token_spans(
    num_target_tokens: int,
    num_audio_frames: int,
    word_spans_sec: Sequence[Tuple[float, float]],
    *,
    frame_rate_hz: float = 50.0,
) -> List[Tuple[int, int]]:
    """Map each target token to its expected monotonic acoustic frame span `(s_f, e_f)`."""
    if num_target_tokens <= 0 or num_audio_frames <= 0:
        return []
    if word_spans_sec:
        speech_start_f = max(0, int(round(word_spans_sec[0][0] * frame_rate_hz)))
        speech_end_f = min(num_audio_frames, int(round(word_spans_sec[-1][1] * frame_rate_hz)))
        if speech_end_f <= speech_start_f:
            speech_start_f, speech_end_f = 0, num_audio_frames
    else:
        speech_start_f, speech_end_f = 0, num_audio_frames

    span_len = max(1, speech_end_f - speech_start_f)
    out: List[Tuple[int, int]] = []
    for i in range(num_target_tokens):
        s_f = speech_start_f + int(math.floor(i * span_len / num_target_tokens))
        e_f = speech_start_f + int(math.ceil((i + 1) * span_len / num_target_tokens))
        out.append((max(0, s_f), min(num_audio_frames, max(s_f + 1, e_f))))
    return out


def calibrate_heads_on_backbone(
    model: WhisperQwenSTModel,
    records: Sequence[Dict[str, Any]],
    *,
    tgt_lang: str,
    top_k: int = 8,
    max_samples: int = 500,
) -> Dict[str, Any]:
    """Run teacher-forced all-head alignment calibration and return Top-K heads + scores."""
    cfg = model.llm.config
    num_layers = int(getattr(cfg, "num_hidden_layers", 36))
    num_q_heads = int(getattr(cfg, "num_attention_heads", 32))
    observer = AllHeadCalibrationObserver(num_layers=num_layers, num_q_heads=num_q_heads)

    accum_scores = torch.zeros((num_layers, num_q_heads), dtype=torch.float64)
    used = 0

    for rec in list(records)[:max_samples]:
        ref_text = str(rec.get("target_text") or rec.get("ref") or "").strip()
        if not ref_text:
            continue
        wav = load_wav_segment(
            rec["wav_path"],
            offset_sec=float(rec.get("offset_sec", 0.0)),
            duration_sec=rec.get("duration_sec"),
        )
        if len(wav) < 320 * 5:
            continue

        _, adapted = model.encode_speech_with_raw_states(wav, cur_samples=len(wav))
        S = int(adapted.shape[1])
        if S < 4:
            continue

        target_ids = model.tokenizer.encode(ref_text, add_special_tokens=False)
        if len(target_ids) < 2:
            continue

        sys_emb = model._streaming_system_prompt_embeds(tgt_lang)
        user_prefix, assistant_prefix = model._streaming_user_audio_prompt_embeds(tgt_lang)
        tgt_emb = model._encode_ids_embeds(target_ids)
        full_emb = torch.cat([sys_emb, user_prefix, adapted, assistant_prefix, tgt_emb], dim=1)

        audio_start = int(sys_emb.shape[1] + user_prefix.shape[1])
        audio_end = audio_start + S
        target_start = audio_end + int(assistant_prefix.shape[1])

        observer.start_utterance(
            audio_start=audio_start,
            audio_end=audio_end,
            target_start=target_start,
            target_len=len(target_ids),
        )
        with fast_doa_observer_context(observer):
            with autocast_context(model.device, model.dtype):
                _ = model.llm(inputs_embeds=full_emb, use_cache=False, return_dict=True)
        observer.stop_utterance()

        all_head_mat = observer.build_all_head_tensor()  # [L, H_q, T_tgt, S]
        if all_head_mat.shape[2] == 0:
            continue

        spans = parse_word_spans(rec)
        gold_spans = build_monotonic_token_spans(len(target_ids), S, spans)
        # Reuse exact `calibrate_top_alignment_heads` scoring formula per sample
        peaks = all_head_mat.argmax(dim=-1)
        sample_scores = torch.zeros((num_layers, num_q_heads), dtype=torch.float64)
        for tok_idx, (s_f, e_f) in enumerate(gold_spans):
            lo = max(0, int(s_f) - 2)
            hi = min(S, int(e_f) + 2)
            if hi <= lo:
                continue
            in_span = all_head_mat[:, :, tok_idx, lo:hi].sum(dim=-1)
            tot = all_head_mat[:, :, tok_idx, :].sum(dim=-1).clamp_min(1e-8)
            hit = ((peaks[:, :, tok_idx] >= lo) & (peaks[:, :, tok_idx] < hi)).float()
            sample_scores += (0.6 * hit + 0.4 * (in_span / tot)).double()
        accum_scores += sample_scores / max(1, len(gold_spans))
        used += 1
        if used % 50 == 0:
            logger.info("Calibrated heads on %d utterances...", used)

    if used == 0:
        raise RuntimeError("No valid utterances with both audio and target_text for head calibration!")

    mean_scores = (accum_scores / used).float()
    flat_top = torch.topk(mean_scores.reshape(-1), k=min(top_k, num_layers * num_q_heads))
    top_heads = [
        [int(idx // num_q_heads), int(idx % num_q_heads)]
        for idx in flat_top.indices.tolist()
    ]
    top_scores = [float(v) for v in flat_top.values.tolist()]

    return {
        "tgt_lang": tgt_lang,
        "num_calibration_utterances": used,
        "top_k": len(top_heads),
        "selected_heads": top_heads,
        "head_scores": top_scores,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Stage 0b: Calibrate Top-8 Qwen3 GQA alignment heads.")
    parser.add_argument("--manifest-jsonl", required=True, help="JSONL with wav_path, target_text, optional words")
    parser.add_argument("--whisper-path", required=True)
    parser.add_argument("--qwen-path", required=True)
    parser.add_argument("--simulsense-dir", required=True)
    parser.add_argument("--tgt-lang", required=True, choices=["zh", "de", "ja", "fr", "es"])
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument(
        "--streaming-prompt-mode",
        choices=["standard", "new_speech_only"],
        default="standard",
    )
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    model = WhisperQwenSTModel.from_simulsense_dir(
        whisper_path=args.whisper_path,
        qwen_path=args.qwen_path,
        simulsense_dir=args.simulsense_dir,
        device=resolve_device(args.device),
        streaming_prompt_mode=args.streaming_prompt_mode,
    )

    records = [
        json.loads(ln)
        for ln in Path(args.manifest_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    result = calibrate_heads_on_backbone(
        model,
        records,
        tgt_lang=args.tgt_lang,
        top_k=args.top_k,
        max_samples=args.max_samples,
    )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved Top-%d calibrated heads -> %s | heads=%s", result["top_k"], out_path, result["selected_heads"])


if __name__ == "__main__":
    main()
