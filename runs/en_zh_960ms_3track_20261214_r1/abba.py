"""Within-device ABBA, structural parity and small free-decoding comparisons."""
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from pathlib import Path
import json
import sys
from unittest.mock import patch
import torch

from mfa import OPTIONS, decode, pcm, read, stream_single_utterance
from bench_loader import commit, load_model, scoring, load_wav_segment, save


@torch.inference_mode()
def parity(model, sample, file):
    wav = pcm(sample)
    with file.open('x') as f:
        for repeated in (False,True):
            native = model.init_streaming_state('zh')
            batch = model.init_streaming_state('zh')
            old = 0
            for i, retained in enumerate((0,17,35,0,17,35,0)):
                final = i == 6
                cursor = i*15360
                end = min(cursor + 15360,len(wav))
                assert (end==len(wav))==final
                raw, embeds = model.encode_speech_with_raw_states(wav[:end],end-cursor+old*320)
                size = embeds.shape[1]
                info = model.last_speech_slice
                start = info['encoder_start_sample']+320*info['raw_start_frame']
                assert start==cursor-old*320 and raw.shape[1]==size and size>=old
                draft = model.draft_turn(native,embeds,max_new_tokens=48,is_final_turn=final)
                accepted = [] if i==2 else draft.draft_token_ids
                keep = size if repeated else size-retained
                for state, fn in ((native,model.commit_turn),(batch,partial(commit,model))):
                    fn(state,embeds,accepted,keep_audio_frames=keep,is_final_turn=final)
                def snapshot(state):
                    return dict(kv=int(state.past_key_values.get_seq_length()),
                                ids=state.committed_token_ids,span=asdict(state.turn_spans[-1]),
                                audio=state.total_committed_audio_frames,
                                tokens=state.total_committed_text_tokens,index=state.turn_index)
                snap=snapshot(native)
                assert snap==snapshot(batch)
                left,right=snap['span']['audio_span']
                assert right-left==keep and snap['span']['text_span'][1]==snap['kv']
                print(json.dumps(dict(repeated=repeated,old=old,planned=retained,frames=size,
                    start=start,end=end,final=final,draft=draft.draft_token_ids,accepted=accepted,**snap)),file=f)
                old=retained

def main(run,out):
    samples=read(run/'input/mfa.jsonl')[:2]
    splits = {s:scoring._manifest(Path.cwd()/'runs/en_zh_960ms_pilot_20261211_r1'/f'{s}.jsonl',s,{})[0]
              for s in ('sanity15','holdout20')}
    model=load_model()
    parity(model,samples[0],out/'kv.jsonl')
    for candidate in ('unmerged_batch','merged_batch'):
        for i, batched in enumerate((False,True,True,False),1):
            if candidate=='merged_batch' and i==2:
                model.llm=model.llm.merge_and_unload(safe_merge=True).eval()
            if candidate=='merged_batch' and i==4:
                model=load_model()
            label=f'{candidate}_{i}'
            ctx=patch.object(model,'commit_turn',new=partial(commit,model)) if batched else nullcontext()
            with ctx:
                warm=splits['sanity15'][0]
                stream_single_utterance(model,load_wav_segment(warm['wav_path'],offset_sec=warm['offset_sec'],
                    duration_sec=warm['duration_sec']),utt_id='warm',policy='no_retain',**OPTIONS)
                for split, data in splits.items():
                    with (out/f'{label}_{split}.jsonl').open('x',buffering=1) as f:
                        for rec in data:
                            wav=load_wav_segment(rec['wav_path'],offset_sec=rec['offset_sec'],duration_sec=rec['duration_sec'])
                            instance, turns=stream_single_utterance(model,wav,utt_id=rec['id'],policy='no_retain',**OPTIONS)
                            row=scoring._utterance(rec,instance,turns,out)
                            print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=f)
                    print('TIMED',label,split)
                if i==2 or (i==1 and candidate=='unmerged_batch'):
                    decode(model,samples,'fixed_holdback',out/f'free_{label}.jsonl',
                           total=17*sum(len(x['cuts']) for x in samples))

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
