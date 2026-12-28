import json
from pathlib import Path
import sys
sys.modules.setdefault("bitsandbytes", None)
from acoustic import pcm, read
from bench_loader import load_model
from stage01.causal_boundaries import fixed_quota
from stage01.evaluate_stage1 import physical_word_observations
from stage01.run_stage1_streaming import stream_single_utterance

OPTIONS = dict(tgt_lang='zh',chunk_ms=960,max_new_tokens=48,enable_external_tail_truncation=False)

def decode(model, data, policy, file, total=None):
    cuts = sum(len(r['cuts']) for r in data)
    index = received = 0
    with file.open('x',buffering=1) as f:
        for rec in data:
            quotas = None if total is None else [fixed_quota(index+i,total,cuts) for i in range(len(rec['cuts']))]
            instance, turns = stream_single_utterance(model,pcm(rec),utt_id=rec['id'],policy=policy,
                word_intervals=rec['word_intervals'] if policy=='mfa_word_holdback' else None,
                fixed_quotas=quotas,**OPTIONS)
            ledger=physical_word_observations(rec,turns)
            for turn in turns:
                kept = turn['num_audio_frames_in_turn']-(0 if policy=='repeated_input' else turn['planned_retain_frames'])
                assert kept==turn['committed_audio_frames'] and turn['is_final_turn']==turn['end_of_speech_prompt']
                assert turn['raw_draft_ids']==turn['accepted_ids'] and not turn['external_rule_truncated']
            index+=len(ledger['cuts'])
            received+=ledger['total']
            print(json.dumps(dict(id=rec['id'],instance=instance,turns=turns,ledger=ledger),
                             ensure_ascii=False,allow_nan=False),file=f)
    assert index==cuts and (total is None or total==received)
    print('DECODED',policy,received,cuts)
    return received

if __name__=='__main__':
    run,out=map(Path,sys.argv[1:])
    data=read(run/'input/mfa.jsonl')
    model=load_model()
    stream_single_utterance(model,pcm(data[0]),utt_id='warm',policy='no_retain',**OPTIONS)
    assert decode(model,data,'no_retain',out/'zero.jsonl')==0
    total=decode(model,data,'mfa_word_holdback',out/'mfa.jsonl')
    decode(model,data,'fixed_holdback',out/'fixed.jsonl',total)
