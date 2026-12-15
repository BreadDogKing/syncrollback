"""Recover missing within-block Ch1 with a CPU encoder. No generation or training."""
import hashlib
import json
from pathlib import Path
import sys
import wave

import numpy as np
import torch
import transformers
from transformers import WhisperFeatureExtractor, WhisperModel

from stage01.run_stage1_streaming import load_probe_checkpoint

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent / 'en_zh_960ms_alignatt_20261214_r1'
PROBE = HERE.parent / 'en_zh_960ms_3track_20261214_r1/train_r1/npu_run/C2.pt'


@torch.inference_mode()
def main(model):
    assert transformers.__version__ == '4.57.6'
    for path in (model / 'model.safetensors', model / 'config.json', model / 'preprocessor_config.json', PROBE):
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(2**22), b''):
                h.update(block)
        assert h.hexdigest() in (ARCH / 'models.sha256').read_text()
    print(torch.__version__, transformers.__version__, torch.get_num_threads())
    features = WhisperFeatureExtractor.from_pretrained(model)
    encoder = WhisperModel.from_pretrained(model, attn_implementation='sdpa').encoder.eval()
    probe = load_probe_checkpoint(PROBE, torch.device('cpu'))
    panel = list(map(json.loads, (ARCH / 'panel.jsonl').read_text().splitlines()))
    with (HERE / 'cpu_c2.jsonl').open('x') as out:
        for i, row in enumerate(panel):
            if i == 9:
                continue
            with wave.open(row['wav_path']) as audio:
                assert audio.getparams()[:3] == (1, 2, 16000)
                audio.setpos(round(row['offset_sec'] * 16000))
                pcm = audio.readframes(row['samples'])
            assert hashlib.sha256(pcm).hexdigest() == row['pcm_sha256']
            wav = np.frombuffer(pcm, dtype='<i2').astype('float32') / 32768
            for j, cut in enumerate(row['cuts']):
                end = cut['cut']
                x = wav[max(0, end - 255360):end]
                mel = features(x, sampling_rate=16000, return_tensors='pt', do_normalize=True).input_features
                n = round(len(x) / 320)
                hidden = encoder(mel).last_hidden_state[:, n-48:n]
                onset, edge, vad = [v[0].tolist() for v in probe.predict_probs(hidden)]
                assert len(edge) == 48
                print(json.dumps(dict(idx=i, turn=j, onset=onset, edge=edge, vad=vad), allow_nan=False),
                      file=out, flush=True)
            print('completed', i, len(row['cuts']))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
