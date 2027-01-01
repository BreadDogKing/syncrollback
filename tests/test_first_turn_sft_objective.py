import hashlib
import wave

import pytest

from stage01.first_turn_sft_objective import (
    CHUNK,
    branch_targets,
    pair_weights,
    read_pcm,
)


class Tokenizer:
    all_special_ids = (99,)

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [99 if character == '@' else ord(character) for character in text]


def test_first_turn_targets_have_no_inherited_history_or_final_cue():
    example = {'cut_samples': CHUNK, 'target_text': '是的', 'is_final_turn': False}
    assert branch_targets(example, Tokenizer(), (98,), expect_body=True) == [(CHUNK, [ord('是'), ord('的')])]
    assert branch_targets({**example, 'target_text': ''}, Tokenizer(), (98,), expect_body=False) == [(CHUNK, [])]
    for invalid in ({'is_final_turn': True}, {'cut_samples': CHUNK - 1}, {'target_text': '@'}, {'target_text': ''},
                    {'target_text': '嗯' * 48}):
        with pytest.raises(ValueError):
            branch_targets({**example, **invalid}, Tokenizer(), (98,), expect_body=True)


def test_pair_coefficients_preserve_token_mean_and_disable_control():
    assert pair_weights((4, 1), mean_pair_labels=5.55, enabled=False) == (0.0, 0.0)
    weights = [pair_weights((count, 1), mean_pair_labels=5.55, enabled=True) for count in [4] * 18 + [5] * 22]
    assert sum(map(sum, weights)) == pytest.approx(10.0)
    assert weights[0][0] / 4 == pytest.approx(weights[-1][0] / 5)
    assert weights[-1][1] / sum(weights[-1]) == pytest.approx(1 / 6)
    with pytest.raises(ValueError):
        pair_weights((4, 2), mean_pair_labels=5.55, enabled=True)


def test_pcm_reader_checks_exact_nonfinal_slice_and_hash(tmp_path):
    path = tmp_path / 'example.wav'
    payload = b'\x01\x00' * CHUNK
    with wave.open(str(path), 'wb') as stream:
        stream.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        stream.writeframes(b'\x02\x00' + payload + b'\x03\x00')
    row = {'wav_path': str(path), 'start_sample': 1, 'cut_samples': CHUNK,
           'pcm_sha256': hashlib.sha256(payload).hexdigest(), 'is_final_turn': False}
    assert read_pcm(row) == payload
    for invalid in ({'start_sample': 0}, {'start_sample': 2}, {'is_final_turn': True}):
        with pytest.raises(ValueError):
            read_pcm({**row, **invalid})
