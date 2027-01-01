"""v4.1 Final Unit Tests — verifying all 4 peer-review counterexamples AND all 4 critical speech/RL safeguards."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from proposed_modules import (
    FastDOAObserver,
    FixedBudgetHoldbackController,
    GenerationStopReason,
    TurnKVSpan,
    WordCompletenessProbe,
    assign_turn_wise_group_advantages,
    build_probe_supervision_labels,
    calibrate_top_alignment_heads,
    compute_turn_delta_grpo_loss,
    compute_value_of_waiting_turn_rewards,
    coordinate_text_commit_and_tail_retention,
    extract_tail_boundary_candidates,
    identify_trailing_boundary_span,
    plan_coordinated_commit_and_retention,
    prune_raw_kv_audio_drop_text_keep,
)


def test_stop_reason_and_pre_tail_safe_eos_vs_hallucinated_dialogue_eos() -> None:
    """Verifies BOTH Counterexample #1 (no-EOS length cap) AND Critical Critique #3 (99.8% dialogue EOS trap)."""
    # Mid-word cut at frame 50 (Word 3 [0.76s, 1.30s] = frames 38..50 is broken `"repre-"`!)
    b_onset, u_unfin, act = build_probe_supervision_labels(
        [(0.00, 0.36), (0.36, 0.76), (0.76, 1.30)], num_frames=50, frame_ms=20.0
    )
    b_info = extract_tail_boundary_candidates(b_onset, u_unfin, act)
    assert b_info.cut_in_unfinished_word is True

    attn_3 = torch.zeros(3, 50)
    attn_3[0, 4:14] = 0.1
    attn_3[1, 20:32] = 0.1
    attn_3[2, 41:49] = 0.2  # Token 2 hallucinates `"代表"` on broken tail!

    # 1) Hit max_new_tokens without EOS: `model_emitted_eos` and `pre_tail_safe_eos` are BOTH False!
    dec_cap = coordinate_text_commit_and_tail_retention(
        draft_token_ids=[10, 11],
        draft_token_probs=[0.95, 0.94],
        draft_to_audio_attn=attn_3[:2],
        boundary_info=b_info,
        allow_external_draft_truncation=False,
        eos_token_id=999,
    )
    assert dec_cap.stop_reason == GenerationStopReason.MAX_TOKENS
    assert dec_cap.model_emitted_eos is False
    assert dec_cap.pre_tail_safe_eos is False

    # 2) Naive baseline hallucinates `"我们讨厌代表<EOS>"` (`[10, 11, 12, 999]`):
    #    Even though `model_emitted_eos` is True (standard end-of-turn token!), `pre_tail_safe_eos` catches
    #    that it did NOT safely stop before the broken tail (`pre_tail_safe_eos == False`)!
    dec_halluc_eos = coordinate_text_commit_and_tail_retention(
        draft_token_ids=[10, 11, 12, 999],
        draft_token_probs=[0.95, 0.94, 0.45, 0.90],
        draft_to_audio_attn=attn_3,
        boundary_info=b_info,
        allow_external_draft_truncation=False,
        eos_token_id=999,
    )
    assert dec_halluc_eos.model_emitted_eos is True
    assert dec_halluc_eos.pre_tail_safe_eos is False

    # 3) Trained model stops cleanly before broken tail (`"我们讨厌<EOS>"`, `[10, 11, 999]`):
    #    `pre_tail_safe_eos == True` AND contiguous broken tail is retained!
    dec_safe_eos = coordinate_text_commit_and_tail_retention(
        draft_token_ids=[10, 11, 999],
        draft_token_probs=[0.95, 0.94, 0.92],
        draft_to_audio_attn=attn_3[:2],
        boundary_info=b_info,
        allow_external_draft_truncation=False,
        eos_token_id=999,
    )
    assert dec_safe_eos.model_emitted_eos is True
    assert dec_safe_eos.pre_tail_safe_eos is True
    assert dec_safe_eos.retain_audio_frames >= 12


def test_pre_tail_safe_eos_requires_a_mid_word_cut_even_for_empty_draft() -> None:
    frame_count = 50
    ordinary_boundary = extract_tail_boundary_candidates(
        torch.zeros(frame_count),
        torch.zeros(frame_count),
        torch.ones(frame_count),
    )
    empty_eos = coordinate_text_commit_and_tail_retention(
        draft_token_ids=[999],
        draft_token_probs=[0.9],
        draft_to_audio_attn=torch.zeros((0, frame_count)),
        boundary_info=ordinary_boundary,
        stop_reason=GenerationStopReason.EOS,
        eos_token_id=999,
    )

    assert empty_eos.immediate_eos_wait is True
    assert empty_eos.pre_tail_safe_eos is False

    _, unfinished_probs, active_probs = build_probe_supervision_labels(
        [(0.0, 0.36), (0.36, 0.76), (0.76, 1.30)], num_frames=frame_count, frame_ms=20.0
    )
    mid_word_boundary = extract_tail_boundary_candidates(
        torch.zeros(frame_count), unfinished_probs, active_probs
    )
    empty_eos_on_mid_word = coordinate_text_commit_and_tail_retention(
        draft_token_ids=[999],
        draft_token_probs=[0.9],
        draft_to_audio_attn=torch.zeros((0, frame_count)),
        boundary_info=mid_word_boundary,
        stop_reason=GenerationStopReason.EOS,
        eos_token_id=999,
    )

    assert mid_word_boundary.cut_in_unfinished_word is True
    assert empty_eos_on_mid_word.pre_tail_safe_eos is True


def test_400ms_440ms_onset_separation_and_600ms_prosodic_clause_flush() -> None:
    """Verifies Counterexample #2a (`400ms` word start cut at `440ms`) AND Critical Critique #1 (`>=600ms` pause flush)."""
    # 2a) Word 1 [0..400ms], Word 2 [400..800ms], cut at 440ms (22 frames):
    b_onset, u_unfin, act = build_probe_supervision_labels(
        [(0.00, 0.40), (0.40, 0.80)], num_frames=22, frame_ms=20.0
    )
    cands = extract_tail_boundary_candidates(b_onset, u_unfin, act)
    assert cands.cut_in_unfinished_word is True
    assert cands.ended_at_word_boundary is False
    assert 2 <= cands.unfinished_tail_frames <= 4

    probe = WordCompletenessProbe(encoder_dim=64, hidden_dim=32)
    x = torch.randn(2, 22, 64)
    loss = probe.compute_loss(
        x,
        b_onset.unsqueeze(0).expand(2, -1),
        u_unfin.unsqueeze(0).expand(2, -1),
        act.unsqueeze(0).expand(2, -1),
    )
    loss.backward()
    assert len(probe.predict_probs(x)) == 3

    # 2b) Short intra-clause hesitation (`200ms` = 10 frames silence < 600ms) after `"the interest"`:
    #     Retains contiguous suffix `[relisten_start, 60)` without breaking waveform continuity!
    b_short_p, u_short_p, act_short_p = build_probe_supervision_labels(
        [(0.00, 0.32), (0.32, 0.64), (0.64, 1.00)], num_frames=60, frame_ms=20.0
    )
    b_info_short = extract_tail_boundary_candidates(b_short_p, u_short_p, act_short_p)
    attn_short = torch.zeros(2, 60)
    attn_short[0, 4:14] = 0.1
    attn_short[1, 18:29] = 0.1
    dec_short_pause = coordinate_text_commit_and_tail_retention(
        draft_token_ids=[10, 11, 999],
        draft_token_probs=[0.95, 0.94, 0.90],
        draft_to_audio_attn=attn_short,
        boundary_info=b_info_short,
        clause_flush_silence_frames=30,
        eos_token_id=999,
    )
    assert dec_short_pause.clause_pause_flushed is False
    assert dec_short_pause.retain_audio_frames > 0

    # 2c) Long utterance-ending pause (`900ms` = 45 frames silence >= 600ms):
    #     Triggers `clause_pause_flushed = True` (`retain = 0`) instead of splicing across a sentence gap!
    b_long_p, u_long_p, act_long_p = build_probe_supervision_labels(
        [(0.00, 0.32), (0.32, 0.64), (0.64, 1.00)], num_frames=95, frame_ms=20.0
    )
    b_info_long = extract_tail_boundary_candidates(b_long_p, u_long_p, act_long_p)
    attn_long = torch.zeros(2, 95)
    attn_long[0, 4:14] = 0.1
    attn_long[1, 18:29] = 0.1
    dec_long_pause = coordinate_text_commit_and_tail_retention(
        draft_token_ids=[10, 11, 999],
        draft_token_probs=[0.95, 0.94, 0.90],
        draft_to_audio_attn=attn_long,
        boundary_info=b_info_long,
        clause_flush_silence_frames=30,
        eos_token_id=999,
    )
    assert dec_long_pause.clause_pause_flushed is True
    assert dec_long_pause.retain_audio_frames == 0


def test_unfinished_ch1_start_is_capped_and_diagnostic_can_disable_it() -> None:
    total = 100
    onset = torch.zeros(total)
    onset[90] = 0.9
    unfinished = torch.zeros(total)
    unfinished[80:] = 0.9
    active = torch.ones(total)
    guarded = extract_tail_boundary_candidates(onset, unfinished, active,
                                                max_subword_holdback_frames=35)
    diagnostic = extract_tail_boundary_candidates(onset, unfinished, active,
        max_subword_holdback_frames=35, unfinished_start_threshold=None)
    assert guarded.unfinished_start_frame == 80 and guarded.unfinished_tail_frames == 20
    assert diagnostic.unfinished_start_frame is None and diagnostic.unfinished_tail_frames == 11


def test_budget_carryover_and_anti_starvation_guard() -> None:
    """Verifies Counterexample #3 (`[3, 50]` -> `[2, 10] = 12`) AND Critical Critique #4 (no 7-turn starvation!)."""
    ctrl = FixedBudgetHoldbackController(mean_retain_frames=6.0)
    r1 = ctrl.next_holdback_frames(3, is_final=False)
    r2 = ctrl.next_holdback_frames(50, is_final=False)
    r_end = ctrl.next_holdback_frames(20, is_final=True)
    assert (r1, r2, r_end) == (2, 10, 0)
    assert ctrl.total_actual_resubmitted_frames == 12

    # Critical Critique #4:
    # (a) Short empty-output chunk (9 frames, planned=6 -> consumed=3 < 4 -> state machine holds all 9 frames!):
    ctrl.reset()
    planned_short = ctrl.next_holdback_frames(9, is_final=False)  # 6
    plan_short_empty = plan_coordinated_commit_and_retention(
        speech_embeds=torch.randn(1, 9, 16),
        draft_token_ids=[],
        accepted_token_count=0,
        retain_audio_frames=planned_short,
        current_num_samples=9 * 320,
    )
    assert plan_short_empty.actual_resubmitted_frames == 9

    # (b) Even if an empty pause turn in SimPOTrans holds a full 50-frame chunk (`override: 6 -> 50`),
    #     audit ledger truthfully logs 50 frames while overdraft floor prevents 7-turn starvation!
    ctrl.reset()
    planned = ctrl.next_holdback_frames(50, is_final=False)  # 6
    ctrl.reconcile_actual_override(planned, actual_resubmitted_frames=50)
    assert ctrl.total_actual_resubmitted_frames == 50

    # Turn +1 uses the 1-turn debt floor (`0`), and by Turn +2 active speech holdback is ALREADY restored (`6`)
    # instead of being starved to `0` for 7 consecutive seconds!
    next_turn_1 = ctrl.next_holdback_frames(50, is_final=False)
    next_turn_2 = ctrl.next_holdback_frames(50, is_final=False)
    assert next_turn_1 == 0
    assert next_turn_2 == 6


def test_asymmetric_eos_keeps_synonym_positive_gradients_and_spares_post_error_eos() -> None:
    """Verifies BOTH Counterexample #4 (`利息, EOS` post-error EOS = 0) AND Critical Critique #2 (synonym paraphrases!)."""
    eos = 2
    # 3 rollouts with DISTINCT synonym prefixes (zero identical token-ID prefixes!):
    # Rollout 0 (Good stop, Paraphrase A): `["央行"(10), "下调了"(11), EOS]`
    # Rollout 1 (Good stop, Paraphrase B): `["中央银行"(20), "调低了"(21), EOS]`
    # Rollout 2 (Bad boundary guess):      `["该行"(30), "削减了"(31), "利息"(99), EOS]`
    m0 = compute_value_of_waiting_turn_rewards(
        [torch.tensor([10, 11, eos])], [torch.tensor([-0.10, -0.10])], [torch.tensor([-0.08, -0.08])],
        [1.0], turn_token_peak_frames=[[8, 22]], global_sequence_reward=0.92, eos_token_id=eos,
    )
    m1 = compute_value_of_waiting_turn_rewards(
        [torch.tensor([20, 21, eos])], [torch.tensor([-0.12, -0.12])], [torch.tensor([-0.09, -0.09])],
        [1.0], turn_token_peak_frames=[[7, 23]], global_sequence_reward=0.91, eos_token_id=eos,
    )
    m2 = compute_value_of_waiting_turn_rewards(
        [torch.tensor([30, 31, 99, eos])], [torch.tensor([-0.10, -0.10, -1.90])], [torch.tensor([-0.10, -0.10, -5.50])],
        [1.0], turn_token_peak_frames=[[8, 22, 45]], global_sequence_reward=0.62, eos_token_id=eos,
    )

    advs, info = assign_turn_wise_group_advantages(
        group_turn_token_ids=[
            [torch.tensor([10, 11, eos])],
            [torch.tensor([20, 21, eos])],
            [torch.tensor([30, 31, 99, eos])],
        ],
        group_turn_boundary_returns=[
            m0.turn_boundary_return,
            m1.turn_boundary_return,
            m2.turn_boundary_return,
        ],
        eos_token_id=eos,
        group_turn_interior_returns=[
            m0.turn_interior_return,
            m1.turn_interior_return,
            m2.turn_interior_return,
        ],
        group_boundary_span_starts=[
            m0.boundary_span_starts,
            m1.boundary_span_starts,
            m2.boundary_span_starts,
        ],
    )
    assert info is True
    # Critical Critique #2: BOTH paraphrased good stops receive POSITIVE advantage on `EOS` (`index 2 > 0`)
    # despite sharing zero identical prefix IDs!
    assert float(advs[0][2].item()) > 0.5
    assert float(advs[1][2].item()) > 0.5
    # Counterexample #4: Bad boundary word `"利息"` (`index 2` of Rollout 2) receives sharp NEGATIVE advantage,
    # while its trailing damage-control `EOS` (`index 3`) receives `0.0`!
    assert float(advs[2][2].item()) < -1.0
    assert float(advs[2][3].item()) == 0.0

    # Smoke check remaining utilities (9+1 phrase risk, FastDOAObserver, KV pruning, GRPO loss)
    assert identify_trailing_boundary_span(6, [4, 10, 18, 42, 44, 46], boundary_audio_window_frames=8) == 3
    obs = FastDOAObserver([(14, 3)])
    obs.start_turn(2, 12)
    k_s = torch.zeros(1, 8, 15, 16)
    k_s[0, :, 6, :] = 4.0
    q_s = torch.zeros(1, 32, 1, 16)
    q_s[0, 3, 0, :] = 4.0
    obs.record_rotated_qk(14, q_s, k_s)
    obs.stop_turn()
    assert obs.collect_draft_to_audio_attention(1).shape == (1, 10)

    from transformers.cache_utils import DynamicCache

    cache = DynamicCache()
    for l_idx in range(2):
        cache.update(torch.randn(1, 4, 110, 8), torch.randn(1, 4, 110, 8), l_idx)
    spans = [
        TurnKVSpan(10 + i * 20, (10 + i * 20, 25 + i * 20), (25 + i * 20, 30 + i * 20))
        for i in range(5)
    ]
    pruned, kept = prune_raw_kv_audio_drop_text_keep(cache, 10, spans, keep_recent_audio_turns=3)
    assert pruned.get_seq_length() == 80 and len(kept) == 3

    attns = torch.full((2, 2, 4, 10), 0.1)
    gold = [(1, 3), (3, 5), (5, 7), (7, 9)]
    for ti, (s, e) in enumerate(gold):
        attns[1, 0, ti, :] = 0.01
        attns[1, 0, ti, s:e] = 0.45
    assert calibrate_top_alignment_heads(attns, gold, top_k=1) == [(1, 0)]

    new_lp = torch.full((4,), -0.3, requires_grad=True)
    out = compute_turn_delta_grpo_loss(new_lp, new_lp.detach(), advs[2], new_lp.detach())
    out["loss"].backward()
    assert new_lp.grad is not None and torch.isfinite(new_lp.grad).all()


if __name__ == "__main__":
    test_stop_reason_and_pre_tail_safe_eos_vs_hallucinated_dialogue_eos()
    test_400ms_440ms_onset_separation_and_600ms_prosodic_clause_flush()
    test_budget_carryover_and_anti_starvation_guard()
    test_asymmetric_eos_keeps_synonym_positive_gradients_and_spares_post_error_eos()
    print("ALL v4.1 FINAL TEST SUITES PASSED!")


def test_zero_history_subframe_tail_uses_fresh_frame():
    from stage01.causal_replay import suffix
    from stage01.causal_boundaries import CHUNK
    import torch

    end = CHUNK + 1
    windows = {(end, 0): torch.zeros(35, 2), (end, 0, "fresh"): torch.ones(1, 2)}
    raw, _, _, start = suffix(windows, CHUNK, end, 0)
    assert start == CHUNK and raw.sum() == 2


def test_masked_single_and_batch_match_35_frame_decisions():
    torch.manual_seed(29)
    probe = WordCompletenessProbe(encoder_dim=8, hidden_dim=16).eval()
    x = torch.randn(2, 83, 8)
    mask = torch.ones(2, 83)
    mask[0, 48:] = 0
    single = probe.predict_probs(x[:1, :48])
    mixed = probe.predict_probs(x, valid_mask=mask)
    left = extract_tail_boundary_candidates(
        *(part[0] for part in single), max_subword_holdback_frames=35
    )
    right = extract_tail_boundary_candidates(
        *(part[0, :48] for part in mixed), max_subword_holdback_frames=35
    )
    assert left.unfinished_tail_frames == right.unfinished_tail_frames
    assert left.cut_in_unfinished_word == right.cut_in_unfinished_word
    assert [c.frame_idx for c in left.candidates] == [c.frame_idx for c in right.candidates]


def test_alignment_observer_matches_full_gqa_and_preserves_readback():
    from types import SimpleNamespace

    from stage01.alignatt_diagnostic import AlignmentRows

    rng = torch.Generator().manual_seed(42)
    config = SimpleNamespace(num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    live = AlignmentRows(config)
    forced = AlignmentRows(config, forced_tokens=2)
    live.check = True
    for layer in range(2):
        q = torch.randn(1, 4, 5, 4, generator=rng)
        k = torch.randn(1, 2, 8, 4, generator=rng)
        mask = torch.ones(5, 8, dtype=torch.bool).tril(diagonal=3)[None, None]
        forced.record_mask(layer, mask)
        forced.record_rotated_qk(layer_idx=layer, query_states=q, key_states=k, scaling=0.5)
        for i in range(3):
            live.record_mask(layer, mask[:, :, :3, :6] if i == 0 else None)
            live.record_rotated_qk(layer_idx=layer, query_states=q[:, :, 0 if i == 0 else i + 2:i + 3],
                                   key_states=k[:, :, :6 + i], scaling=0.5)
    online, stats = live.finish(2, [0, 3, 4])
    replay, _ = forced.finish(2, [0, 3, 4])
    torch.testing.assert_close(online, replay)
    assert stats["positions"] == [5, 6, 7]
    assert stats["ref_rows"] == 6 and stats["ref_error"] < 1e-6
    assert stats["ref_peak_diff"] == 0 and stats["sum_error"] < 1e-6
    assert (online.sum(-1) < 1).all()


def test_alignment_observer_rejects_missing_rows_and_masked_history():
    from types import SimpleNamespace

    import pytest

    from stage01.alignatt_diagnostic import AlignmentRows

    config = SimpleNamespace(num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)
    obs = AlignmentRows(config)
    data = dict(layer_idx=0, query_states=torch.ones(1, 4, 1, 4),
                key_states=torch.ones(1, 2, 4, 4), scaling=0.5)
    obs.record_mask(0, torch.tensor([[[[False, True, True, True]]]]))
    with pytest.raises(ValueError, match="Masked"):
        obs.record_rotated_qk(**data)
    obs.record_mask(0, None)
    obs.record_rotated_qk(**data)
    with pytest.raises(ValueError, match="Missing"):
        obs.finish(1, [0, 2])
    empty, _ = obs.finish(0, [0, 2])
    assert empty.shape == (4, 1, 2)
    torch.testing.assert_close(empty, torch.full_like(empty, 0.25))


def test_c2_sweep_shares_onset_search_and_accounts_for_margin():
    from stage01.causal_replay import decision

    class Detector:
        def predict_probs(self, x):
            onset = torch.zeros(1, 48)
            onset[0, 40] = .8
            unfinished = torch.zeros_like(onset)
            unfinished[0, -1] = .6
            return onset, unfinished, torch.full_like(onset, .75)

    x = torch.zeros(48, 2)
    base = decision(Detector(), x)
    assert base["planned"] == 9
    assert decision(Detector(), x, margin=3)["planned"] == 11
    assert decision(Detector(), x, trigger=.7)["planned"] == 0
    assert decision(Detector(), x, "onset", trigger=.7, margin=3)["planned"] == 11
    off = decision(Detector(), x, "onset", trigger=.8, diagnostics=True)
    assert off["planned"] == 0 and off["candidates"][0][0] == 40
    assert decision(Detector(), x, "vad", 10, trigger=.8)["planned"] == 0


def test_alignatt_group_peaks_average_probabilities_before_argmax():
    from types import SimpleNamespace

    from stage01.alignatt_group_scores import full_group_peaks

    logits = torch.tensor([
        [[.55, .01, .44, .01], [.55, .01, .44, .01]],
        [[.01, .55, .44, .01], [.01, .55, .44, .01]],
    ]).log()
    observer = SimpleNamespace(
        positions={0: [2, 3]},
        queries={0: [logits]},
        keys={0: torch.eye(4).reshape(1, 4, 4)},
        layers=1,
        heads=2,
        groups=1,
        scales={1.0},
    )
    single, positions, groups = full_group_peaks(
        observer, 1, {"pooled": [0, 1], "first": [0]},
    )
    assert positions == [2, 3]
    assert single.tolist() == [[[0, 0], [1, 1]]]
    assert groups["pooled"].tolist() == [2, 2]
    assert groups["first"].tolist() == [0, 0]


def test_full_argmax_keeps_distinct_queries_inside_grouped_kv_head():
    from types import SimpleNamespace

    from stage01.alignatt_diagnostic import AlignmentRows

    config = SimpleNamespace(
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=1,
    )
    observer = AlignmentRows(config, forced_tokens=1)
    queries = torch.eye(4).reshape(1, 4, 1, 4).expand(1, 4, 2, 4)
    keys = torch.cat((torch.eye(4), torch.zeros(1, 4))).reshape(1, 1, 5, 4)
    mask = torch.ones(2, 5, dtype=torch.bool).tril(diagonal=3)[None, None]
    observer.record_mask(0, mask)
    observer.record_rotated_qk(
        layer_idx=0, query_states=queries, key_states=keys, scaling=0.5,
    )
    peaks, positions = observer.finish_full_argmax(1)
    assert positions == [3, 4]
    assert peaks.tolist() == [[[0, 0], [1, 1], [2, 2], [3, 3]]]


def test_alignatt_frontier_readback_and_peak():
    import numpy as np
    from stage01.alignatt_frontier import replay_frontiers

    # 两头先平均概率，低质量末行和标点不改变最后一个可信位置。
    a = np.zeros((2, 6, 96))
    for i, peak in enumerate((90, 66, 71, 76)):
        a[:, i, peak] = .60
        a[:, i, peak + 2] = .20
        a[:, i, peak + 5] = .20
    a[:, 4, 94] = .01
    a[:, 5, 95] = 1
    plans = replay_frontiers(a, list(range(5)), .5, 4, [1.] * 48, [], 0)
    assert [plans[k]["front"] for k in ("q85", "q70", "peak", "last")] == [80, 77, 75, 77]
    assert [plans[k]["joint"] for k in ("q85", "q70", "peak", "last")] == [16, 19, 21, 19]
    a[:, 0] = 0
    a[0, 0, 51] = a[1, 0, 84] = 1
    for indices in ([], [0], [4]):
        fallback = replay_frontiers(a, indices, .5, 4, [1.] * 48, [], 6)
        assert all(r["front"] is None and r["joint"] == 6 for r in fallback.values())


def test_alignatt_frontier_boundaries():
    import numpy as np
    from stage01.alignatt_frontier import replay_frontiers

    a = np.zeros((2, 1, 48))
    a[:, 0, 27] = .5
    for count, expected in ((3, 0), (4, 24)):
        vad = [0.] * (48 - count) + [.5] * count
        data = replay_frontiers(a, [0], .5, 0., vad, [32, 24], 6)
        assert all(r["translation"] == expected and r["joint"] == max(6, expected)
                   for r in data.values())
    a[:, 0, 27] = 0
    a[:, 0, 0] = 1
    plans = replay_frontiers(a, [0], .5, 0., [1.] * 48, [], 0)
    assert all(r["joint"] == 35 for r in plans.values())

def test_archived_open_tail_and_reencoded_overlap():
    import numpy as np
    from stage01.archive_coverage import Unit, association, budget, online_segments

    assert online_segments([1.]*4, {1, 2}, [.9, .9, .1, .9]) == [(0, 2, False), (2, 4, True)]
    unit = Unit(np.array([0., .1, .9, 0.]), 1., 2)
    assert association((2, 4, True), [([unit], [])], soft=True) == ("OPEN_TAIL", .85)
    batch = [([unit], []), ([], [(0, 2)])]
    assert association((2, 4, False), batch, soft=True, gamma=.5) == ("COVERED", .85)
    batch[-1] = ([], [(1, 3)])
    state, conf = association((2, 4, False), batch, soft=True, gamma=.5)
    assert state == "UNKNOWN" and abs(conf-.425) < 1e-12
    assert budget(17, 9) == (17, 0, 17)
    assert budget(17, 41) == (17, 18, 35)


def test_archived_suffix_barrier_and_empty_turn_components():
    from stage01.archive_coverage import empty_extension, suffix

    spans = [(0, 10, "UNCOVERED"), (10, 14, "COVERED"), (14, 24, "UNKNOWN")]
    assert suffix(spans, 24) == (14, [(0, 10)])
    assert empty_extension(spans, [1.]*24, {0, 15}, False) == (9, "connected")
    assert empty_extension(spans, [1.]*24, {0}, False)[0] == 0
    assert empty_extension(spans, [1.]*19+[0.]+[1.]*4, {15, 20}, False)[0] == 0
    assert empty_extension(spans, [1.]*24+[0.]*35, {15}, False) == (0, "flush")


def test_archived_unit_grouping_and_long_segment_guard():
    import numpy as np
    from stage01.archive_coverage import units, association

    x = np.zeros((2, 4, 12))
    x[:, :, 2] = .7
    batch = units(x, ["", "un", "undo", "undo词", "undo词。"], .4, 1.)
    assert len(batch) == 1
    assert association((0, 12, False), [(batch, [])], soft=True) == ("UNKNOWN", .85)


def test_adaptive_suffix_uses_each_valid_length():
    import numpy as np
    import pytest
    from proposed_modules.adaptive_acoustic import tail_probabilities

    x = torch.arange(83).float().expand(2, -1) / 100
    tail = tail_probabilities((x, x + .01, x + .02), [48, 83])
    assert tail.shape == (2, 3, 40)
    np.testing.assert_allclose(tail[:, 0, 0], [.08, .43])
    np.testing.assert_allclose(tail[:, 2, -1], [.49, .84])
    with pytest.raises(ValueError):
        tail_probabilities((x, x, x), [47, 83])


def test_adaptive_gate_and_late_cost(tmp_path):
    import numpy as np
    import pytest
    from types import SimpleNamespace
    from proposed_modules.adaptive_acoustic import AcousticDetector, choose_frames

    detector = AcousticDetector.__new__(AcousticDetector)
    detector.mode = "balanced"
    detector.gate = SimpleNamespace(predict_proba=lambda x: np.array([[.2, .8], [.95, .05]]))
    detector.position = SimpleNamespace(predict_proba=lambda x: np.column_stack((
        np.zeros(len(x)), np.arange(len(x)) == 34)))
    p = np.zeros((2, 3, 40), dtype=np.float32)
    p[:, 1, -1] = [.3, .8]
    assert detector.predict(p).tolist() == [35, 0]
    post = np.zeros((1, 35))
    post[0, 1:11], post[0, 11:] = .85, 1
    assert choose_frames(post, 0)[0] == 2 and choose_frames(post, 80)[0] == 12
    with pytest.raises(ValueError):
        detector.predict(p * np.nan)
    for name in ("hist.joblib", "position.joblib"):
        (tmp_path / name).write_bytes(b"invalid")
    with pytest.raises(ValueError, match="drift"):
        AcousticDetector(tmp_path)
