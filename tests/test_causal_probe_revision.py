import numpy as np
import pytest
import torch

from stage01.causal_probe_revision import (
    collect_causal_prefix_examples,
    crop_word_spans_to_window,
    split_records_by_talk,
)
from stage01.causal_boundaries import CHUNK, FRAME
from proposed_modules.word_completeness_probe import WordCompletenessProbe


def test_talk_split_is_deterministic_and_group_disjoint():
    records = [
        {"id": f"{talk}_{index}", "wav_path": f"/audio/{talk}.wav"}
        for talk in ("ted_1", "ted_2", "ted_3", "ted_4", "ted_5")
        for index in range(2)
    ]
    train, dev = split_records_by_talk(records, dev_fraction=0.2, seed=17)
    train_again, dev_again = split_records_by_talk(records, dev_fraction=0.2, seed=17)
    assert train == train_again and dev == dev_again
    assert {row["wav_path"] for row in train}.isdisjoint({row["wav_path"] for row in dev})
    assert len(train) + len(dev) == len(records)


def test_window_labels_preserve_true_onset_and_future_end():
    from proposed_modules.word_completeness_probe import build_probe_supervision_labels

    spans = [(0.4, 1.2), (1.5, 2.0)]
    cropped = crop_word_spans_to_window(
        spans,
        window_start_sample=FRAME * 30,
        window_end_sample=FRAME * 60,
    )
    assert cropped == [(-0.2, 0.6)]
    onset, unfinished, active = build_probe_supervision_labels(cropped, num_frames=30)
    assert onset.max() == 0 and unfinished[-1] == 0 and active[-1] == 1
    crossing = crop_word_spans_to_window(spans, window_start_sample=0, window_end_sample=CHUNK)
    assert build_probe_supervision_labels(crossing, num_frames=48)[1][-1] == 1


def test_exact_word_end_at_cut_is_released():
    from proposed_modules.word_completeness_probe import build_probe_supervision_labels

    spans = crop_word_spans_to_window([(0.4, 0.96)], window_start_sample=0, window_end_sample=CHUNK)
    assert build_probe_supervision_labels(spans, num_frames=48)[1][-1] == 0


def test_left_of_window_onset_does_not_create_frame_zero_peak():
    from proposed_modules.word_completeness_probe import build_probe_supervision_labels

    spans = crop_word_spans_to_window(
        [(0.4, 1.2)], window_start_sample=FRAME * 30, window_end_sample=FRAME * 60
    )
    onset, unfinished, active = build_probe_supervision_labels(spans, num_frames=30)
    assert onset.max() == 0
    assert unfinished[-1] == 0
    assert active[0] == 1


def test_valid_mask_preserves_single_example_logits_in_mixed_length_batch():
    torch.manual_seed(17)
    probe = WordCompletenessProbe(encoder_dim=8, hidden_dim=16, kernel_size=3).eval()
    short = torch.randn(1, 4, 8)
    long = torch.randn(1, 7, 8)
    mixed = torch.zeros(2, 7, 8)
    mixed[0, :4] = short
    mixed[1] = long[0]
    mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.float32)
    with torch.inference_mode():
        single = probe(short)
        batched = probe(mixed, valid_mask=mask)
    torch.testing.assert_close(single[0], batched[0, :4], rtol=0, atol=1e-7)


def test_causal_collection_uses_only_visible_prefix_and_previous_holdback():
    calls = []

    def encode(visible_audio, current_samples):
        calls.append((len(visible_audio), current_samples))
        frames = round(current_samples / FRAME)
        return torch.zeros((1, frames, 4), dtype=torch.float32)

    class TrajectoryProbe:
        def __init__(self):
            self.calls = 0

        def predict_probs(self, features):
            self.calls += 1
            batch, frames, _ = features.shape
            boundary = torch.zeros((batch, frames))
            unfinished = torch.zeros((batch, frames))
            active = torch.zeros((batch, frames))
            if self.calls == 1:
                unfinished[:, -1] = 1.0
            return boundary, unfinished, active

    record = {
        "id": "ted_1_1",
        "wav_path": "/audio/ted_1.wav",
        "words": [{"start": 0.4, "end": 1.2}],
    }
    audio = np.zeros(CHUNK * 3, dtype=np.float32)
    examples = collect_causal_prefix_examples(
        record,
        audio,
        encode=encode,
        trajectory_probe=TrajectoryProbe(),
    )
    assert len(examples) == 2
    assert calls == [(CHUNK, CHUNK), (CHUNK * 2, CHUNK + 17 * FRAME)]
    assert examples[0]["metadata"]["received_old_frames"] == 0
    assert examples[1]["metadata"]["received_old_frames"] == 17
    assert examples[1]["metadata"]["window_start_sample"] == CHUNK - 17 * FRAME
    assert examples[0]["metadata"]["reference_category"] == "word"


def test_crossing_target_is_positive_at_deployment_cut():
    from proposed_modules.word_completeness_probe import build_probe_supervision_labels

    spans = crop_word_spans_to_window([(0.8, 1.3)], window_start_sample=0, window_end_sample=CHUNK)
    assert build_probe_supervision_labels(spans, num_frames=48)[1][-1] == 1


def test_mixed_batch_cut_loss_uses_real_last_position():
    from stage01.causal_probe_revision import cut_weights
    torch.manual_seed(7)
    probe = WordCompletenessProbe(encoder_dim=8, hidden_dim=16).eval()
    x = torch.randn(2, 7, 8)
    mask = torch.tensor([[1]*4+[0]*3, [1]*7])
    u = torch.zeros(2, 7)
    u[0, 3] = 1
    weights = cut_weights(dict(word=90, boundary=1, silence=9))
    assert weights['boundary'] / weights['word'] == pytest.approx(22.5)
    w = torch.tensor([weights['word'], weights['boundary']])
    a = probe.compute_loss(x, u, u, u, mask)
    last = torch.stack([probe(x[:1, :4])[0, -1, 1], probe(x[1:])[0, -1, 1]])
    for wc in (torch.ones_like(w), w):
        loss = probe.compute_loss(x, u, u, u, mask, cut_weights=wc)
        expected = torch.nn.functional.binary_cross_entropy_with_logits(last, torch.tensor([1., 0.]), weight=wc)
        torch.testing.assert_close(loss, a + 0.1 * expected)
    with pytest.raises(ValueError):
        probe.compute_loss(x, u, u, u, mask*0, cut_weights=w)
    with pytest.raises(ValueError):
        cut_weights(dict(word=90, silence=10))


def test_silence_window_and_random_history_are_causal():
    from proposed_modules.word_completeness_probe import build_probe_supervision_labels
    record = dict(id='x', wav_path='talk.wav', words=[dict(start=0.4, end=0.6)])
    calls = []

    def encode(audio, size):
        calls.append((len(audio), size))
        return torch.ones(size//FRAME, 4)

    audio = np.ones(18*CHUNK+1, dtype=np.float32)
    examples = collect_causal_prefix_examples(record, audio, encode=encode)
    assert build_probe_supervision_labels(examples[0]['spans'], 48)[1][-1] == 0
    for i, item in enumerate(examples):
        meta = item['metadata']
        old = meta['received_old_frames']
        assert (0 <= old <= 35 if i else old == 0)
        assert calls[i] == ((i+1)*CHUNK, CHUNK+old*FRAME)
        assert meta['encoder_start_sample'] == max(0, i*CHUNK-old*FRAME-240000)
    assert len(calls) == 18
    record['words'] = [dict(start=0.3, end=20)]
    assert [e['metadata']['received_old_frames'] for e in examples] == [
        e['metadata']['received_old_frames'] for e in collect_causal_prefix_examples(record, audio, encode=encode)]


def test_dev_selection_gates_before_ties():
    from stage01.causal_probe_revision import choose_checkpoint
    a = dict(arm='A', epoch=2, precision=.95, silence={'rate':.05}, boundary={'rate':.2},
             full=.5, over_cap=0, positive=10)
    bad = [dict(a, full=1, **override) for override in
           [dict(precision=.949), dict(silence={'rate':.051}), dict(over_cap=1)]]
    assert choose_checkpoint(bad) is None
    assert choose_checkpoint(bad + [dict(a, arm='B'), a]) == a
    assert choose_checkpoint([a, dict(a, arm='C', epoch=1)])['arm'] == 'C'
    assert choose_checkpoint([a, dict(a, arm='C', epoch=3, boundary={'rate':.1})])['arm'] == 'C'


def test_replay_selects_next_suffix_and_counts_short_final_once():
    from stage01.causal_replay import replay, summary, suffix
    from stage01.causal_boundaries import reference_cut

    word = [(CHUNK-4*FRAME, CHUNK+1)]
    rec = dict(id="ted_12_4", samples=CHUNK+1,
               cuts=[dict(cut=CHUNK, **reference_cut(word, CHUNK))])
    windows = {(CHUNK, 0): torch.zeros(48, 2), (CHUNK+1, 0): torch.zeros(35, 2)}
    rows = replay([rec], lambda _: windows, None, "mfa")
    assert rows[0]["next_frames"] == rows[0]["received"] == 4
    assert summary(rows, False)["full"] == 1 and summary(rows)["final_frames"] == 4
    assert replay([rec], lambda _: windows, None, "fixed", total=3)[0]["coverage"] == "partial"
    cursor = 18*CHUNK
    start = cursor-17*FRAME
    origin = start-240000
    long = {(cursor+CHUNK, origin): torch.ones(65, 2)}
    assert suffix(long, cursor, cursor+CHUNK, 17)[1:] == (origin, start, start)
    with pytest.raises(KeyError):
        suffix(long, cursor, cursor+CHUNK, 18)
