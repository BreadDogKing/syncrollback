import hashlib
import wave

import numpy as np
import pytest

from stage01 import recovery_onset_objective as onset
from test_stage01_pipeline_e2e import _build_tiny_backbone


@pytest.fixture
def pair(tmp_path):
    waveform = tmp_path / 'test.wav'
    samples = np.arange(3 * 15360, dtype='<i2')
    with wave.open(str(waveform), 'wb') as handle:
        handle.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        handle.writeframes(samples.tobytes())
    return {'id': 'test', 'wav_path': str(waveform), 'start_sample': 0, 'cutoff_samples': 30720,
            'current_turn_index': 1, 'natural_end': False, 'closed_end_abs': 15000, 'next_start_abs': 16000,
            'complete_history': ['甲'], 'withheld_history': [''], 'complete_target_zh': '乙',
            'recovery_span_zh': '甲', 'withheld_target_zh': '甲乙', 'new_target_last_anchor_abs': 20000,
            'new_source_anchors': [{'sentence_id': 'new', 'end_abs': 17000}], 'next_id': 'new',
            'prefix_pcm_sha256': hashlib.sha256(samples[:30720].tobytes()).hexdigest()}


@pytest.mark.parametrize('current', ['', '乙'])
def test_onset_preserves_the_original_current_target_in_both_histories(pair, current):
    model = _build_tiny_backbone()
    encode = lambda text: model.tokenizer.encode(text, add_special_tokens=False)
    pair.update(complete_target_zh=current, withheld_target_zh='甲' + current,
                new_target_last_anchor_abs=20000 if current else None,
                withheld_target_tokens=len(encode('甲' + current)))
    wav, covered, withheld = onset.load_onset_pair(pair, model)
    assert len(wav) == 30720
    assert covered == [(15360, encode('甲')), (30720, encode(current))]
    assert withheld == [(15360, []), (30720, encode('甲' + current))]


@pytest.mark.parametrize('drift', [
    {'withheld_target_zh': '甲'}, {'complete_target_zh': ''}, {'next_start_abs': 33000},
    {'new_source_anchors': [{'sentence_id': 'old', 'end_abs': 17000}]},
    {'new_target_last_anchor_abs': 33000}, {'natural_end': True}, {'prefix_pcm_sha256': '0' * 64},
])
def test_onset_fails_closed_on_target_or_source_drift(pair, drift):
    model = _build_tiny_backbone()
    pair['withheld_target_tokens'] = len(model.tokenizer.encode('甲乙', add_special_tokens=False))
    with pytest.raises(ValueError):
        onset.load_onset_pair({**pair, **drift}, model)
