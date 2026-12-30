"""Five-arm K6 development driver. Only full and hold use coverage decisions."""
from proposed_modules.coverage_state import DEFAULT_READBACK_HEADS
from proposed_modules.fast_doa_observer import FastDOAObserver
from stage01.k6_controls import clip_control
from stage01.run_stage1_streaming import stream_single_utterance


class ReadOnlyObserver:
    """Collect draft evidence without enabling a commit rule."""

    def __init__(self, model, observer=None):
        self.model = model
        self.observer = observer if observer is not None else FastDOAObserver(DEFAULT_READBACK_HEADS)
        self.rows = []

    def __getattr__(self, key):
        return getattr(self.model, key)

    def draft_turn(self, **kwargs):
        if kwargs.get("observer") is None:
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
        for span in maps:
            if span["column_start"] != len(source):
                raise ValueError("Readback column gap")
            source.extend(range(span["source_start_frame"], span["source_end_frame"]))
            if len(source) != span["column_end"]:
                raise ValueError("Readback source width")
        avg = values.mean(0)
        self.rows.append(dict(mass=avg.sum(-1).tolist(),
                              peak=[source[i] for i in avg.argmax(-1).tolist()],
                              heads=[[source[i] for i in row] for row in values.argmax(-1).tolist()]))
        return result


def five_arms(model, wav, *, utt_id, probe, detector):
    """Run a short development utterance with the same weights and Open flag."""
    results = {}
    plan = []
    for label, policy in (("c2", "probe_only"), ("full", "sync_rollback_full"),
                          ("hold", "sync_holdback_no_trunc"), ("Replay@arm", "fixed_holdback"),
                          ("Uniform@clip", "fixed_holdback")):
        wrapper = ReadOnlyObserver(model)
        fixed = policy == "fixed_holdback"
        quotas = clip_control(label, plan, seed=0) if fixed else None
        inst, turns = stream_single_utterance(
            wrapper, wav, utt_id=utt_id, tgt_lang="zh", policy=policy, chunk_ms=960,
            max_new_tokens=48, max_retain_frames=35, natural_end=True, open_empty=True,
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
