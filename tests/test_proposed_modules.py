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
