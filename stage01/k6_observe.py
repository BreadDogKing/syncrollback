"""Five-arm K6 development driver. Only full and hold use coverage decisions."""
from dataclasses import replace

from proposed_modules.coverage_state import DEFAULT_READBACK_HEADS
from proposed_modules.fast_doa_observer import FastDOAObserver
from stage01.k6_controls import clip_control
from stage01.run_stage1_streaming import stream_single_utterance


class ReadOnlyObserver:
    """Collect draft evidence without enabling a commit rule."""

    requires_source_receipts = True

    def __init__(self, model, observer=None):
        self.model = model
        self.observer = observer if observer is not None else FastDOAObserver(DEFAULT_READBACK_HEADS)
        self.rows = []

    def __getattr__(self, key):
        return getattr(self.model, key)

    def draft_turn(self, **kwargs):
        injected = kwargs.get("observer") is None
        if injected:
            kwargs["observer"] = self.observer
        if kwargs["observer"] is not self.observer:
            raise ValueError("Conflicting Readback observers")
        result = self.model.draft_turn(**kwargs)
        raw = result.per_head_readback
        maps = result.audio_column_map
        if result.observer_abstain or raw is None or not maps:
            raise ValueError("Missing Readback evidence")
        if tuple(raw.shape) != (len(self.observer.selected_heads), len(result.draft_token_ids),
                                maps[-1]["column_end"]):
            raise ValueError("Readback dimensions")
        values = raw.detach().float().cpu()
        if not values.isfinite().all() or (values < 0).any():
            raise ValueError("Invalid Readback evidence")
        source = []
        expected = 0
        if maps[-1]["source_start_frame"] != kwargs["source_frame_start"]:
            raise ValueError("Readback source origin")
        if maps[-1]["source_end_frame"] != kwargs["source_frame_start"] + result.num_audio_frames_in_turn:
            raise ValueError("Readback source end")
        for span in maps:
            if span["column_start"] != len(source):
                raise ValueError("Readback column gap")
            start, end = span["source_start_frame"], span["source_end_frame"]
            if type(start) is not int or type(end) is not int or start != expected or end < start:
                raise ValueError("Readback source gap or overlap")
            source.extend(range(start, end))
            expected = end
            if len(source) != span["column_end"]:
                raise ValueError("Readback source width")

        def peaks(matrix):
            return [source[i] if mass > 0 else None
                    for i, mass in zip(matrix.argmax(-1).tolist(), matrix.sum(-1).tolist())]

        avg = values.mean(0)
        self.rows.append(dict(mass=avg.sum(-1).tolist(), peak=peaks(avg),
                              heads=[peaks(head) for head in values]))
        self._draft_ids = list(result.draft_token_ids)
        if injected:
            return replace(result, draft_to_audio_attn=None, draft_to_audio_readback=None,
                           per_head_readback=None, audio_column_map=[])
        return result

    def commit_turn(self, **kwargs):
        accepted = list(kwargs["accepted_token_ids"])
        n = len(accepted)
        if accepted != self._draft_ids[:n]:
            raise ValueError("Not a draft prefix")
        row = self.rows[-1]
        row["accepted_count"] = n
        row["valid_queries"] = [i for i in range(n) if row["peak"][i] is not None]
        row["mass"] = row["mass"][:n]
        row["peak"] = row["peak"][:n]
        row["heads"] = [head[:n] for head in row["heads"]]
        return self.model.commit_turn(**kwargs)


def five_arms(model, wav, *, utt_id, probe, detector, natural_end):
    """Run an uncropped or cropped short development utterance."""
    if (model.sample_rate != 16000 or not model.explicit_end_of_speech
            or getattr(detector, "mode", None) != "balanced" or probe is None
            or type(natural_end) is not bool):
        raise ValueError("Require 16 kHz, explicit end, balanced C2 and boolean natural_end")
    results = {}
    plan = []
    for label, policy in (("c2", "probe_only"), ("full", "sync_rollback_full"),
                          ("hold", "sync_holdback_no_trunc"), ("Replay@full", "fixed_holdback"),
                          ("Uniform@clip", "fixed_holdback")):
        wrapper = ReadOnlyObserver(model)
        fixed = policy == "fixed_holdback"
        quotas = clip_control("Replay@arm" if label == "Replay@full" else label, plan, seed=0) if fixed else None
        inst, turns = stream_single_utterance(
            wrapper, wav, utt_id=utt_id, tgt_lang="zh", policy=policy, chunk_ms=960,
            max_new_tokens=48, max_retain_frames=35, natural_end=natural_end, open_empty=True,
            max_open_empty_turns=8, defer_empty=False, probe=None if fixed else probe,
            acoustic_detector=None if fixed else detector, fixed_quotas=quotas,
            observer=wrapper.observer if label in ("full", "hold") else None,
            enable_external_tail_truncation=label == "full", empty_policy="E0", tau_commit=.5)
        actual = [t["actual_resubmitted_old_frames"] for t in turns][1:]
        if label == "full":
            plan = actual
        if fixed and quotas != actual:
            raise ValueError("Retrospective schedule mismatch")
        results[label] = dict(instance=inst, turns=turns, observation=wrapper.rows)
    return results
