"""Read fixed waveform segments and run the deployed raw-state encoder."""
import hashlib
import json
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from proposed_modules.backbone_simulsense import WhisperQwenSTModel, preferred_dtype, set_local_device
from proposed_modules.word_completeness_probe import build_probe_supervision_labels
from stage01.causal_probe_revision import collect_causal_prefix_examples

def read(path):
    with path.open() as f:
        return [json.loads(line) for line in f]

def pcm(record):
    with wave.open(record['wav_path']) as f:
        if f.getparams()[:3] != (1, 2, 16000):
            raise ValueError('PCM format drift')
        f.setpos(round(record['offset_sec'] * 16000))
        raw = f.readframes(record['samples'])
    if len(raw) != record['samples']*2 or hashlib.sha256(raw).hexdigest() != record['pcm_sha256']:
        raise ValueError('PCM drift')
    return np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768

def encoder(index):
    from transformers import WhisperFeatureExtractor, WhisperModel
    device = torch.device(f'npu:{index}')
    set_local_device(index)
    dtype = preferred_dtype(device)
    path = Path.cwd().parents[1]/'models/whisper-large-v3'
    model = SimpleNamespace(device=device, dtype=dtype, sample_rate=16000, samples_per_frame=320,
        whisper_left_context_ms=15000, whisper_do_normalize=True, whisper_padding_mask=False,
        feature_extractor=WhisperFeatureExtractor.from_pretrained(path),
        speech_encoder=WhisperModel.from_pretrained(path, torch_dtype=dtype).get_encoder().to(device).eval(),
        speech_adapter=torch.nn.Identity())
    def encode(audio, size):
        raw, _ = WhisperQwenSTModel.encode_speech_with_raw_states(model, context_wav=audio, cur_samples=size)
        raw = raw.detach().cpu()
        total=min(len(audio),240000+size)
        length=max(1,round(total/320)-round((total-size)/320))
        if raw.shape != (1,length,1280) or not torch.isfinite(raw).all():
            raise ValueError('Invalid causal features')
        return raw
    return encode

def fingerprint(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()

def cache(run, out, rank, world):
    encode = encoder(rank)
    data = read(run/'input/train.jsonl')[rank::world]
    index = 0
    with (out/f'meta{rank}.jsonl').open('x', buffering=1) as f:
        for base in range(0,len(data),32):
            shard = []
            for rec in data[base:base+32]:
                examples = collect_causal_prefix_examples(rec, pcm(rec), encode=encode)
                for example, ref in zip(examples, rec['cuts'], strict=True):
                    m = example['metadata']
                    x = example['features']
                    labels = torch.stack(build_probe_supervision_labels(example['spans'], len(x)))
                    if (ref['cut'] != m['cut_sample'] or ref['category'] != m['reference_category']
                            or bool(labels[1,-1]) != (ref['category']=='word') or not torch.isfinite(x).all()):
                        raise ValueError(f'Invalid label or feature {m}')
                    m.update(feature_sha=fingerprint(x), label_sha=fingerprint(labels))
                    print(json.dumps(m), file=f)
                    shard.append((x.clone(), labels, m))
            with (out/f'features_{rank}_{base:04}.pt').open('xb') as stream:
                torch.save(shard, stream)
            index += len(shard)
            print('CACHE',rank,base,index,flush=True)
    print('CACHE_COMPLETE',rank,index)

if __name__ == '__main__':
    cache(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
