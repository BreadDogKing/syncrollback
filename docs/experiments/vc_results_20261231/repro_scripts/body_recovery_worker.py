from common import *
import wave
sys.modules.setdefault('bitsandbytes',None)
import torch
import numpy as np
from proposed_modules.adaptive_acoustic import AcousticDetector,C2_SHA256
from proposed_modules.backbone_simulsense import WhisperQwenSTModel
from proposed_modules.joint_sft_checkpoint import PROTOCOL
from proposed_modules.device_compat import set_local_device
from stage01.verify_fixed18 import _fingerprints
from stage01.run_stage1_streaming import load_probe_checkpoint,stream_single_utterance
from stage01.open_fulltalk import run_fulltalk
from stage01.k6_guards import BodyRecovery
from stage01.k6_controls import check_receipts
from stage01.train_probe import load_wav_segment
from stage01.retain_sft import audio_digest

def load_talk_pcm(row):
    with wave.open(row['path']) as f:raw=f.readframes(f.getnframes())
    check(len(raw)==row['n']*2 and hashlib.sha256(raw).hexdigest()==row['pcm'],'audio drift')
    return np.frombuffer(raw,dtype='<i2').astype(np.float32)/32768

def main(job_name,rank,out):
    base_key='oo500' if job_name=='oo500_br24' else 'co500'
    arm=read(ROOT/'arms.json')[base_key]
    device=set_local_device(rank)
    check(device.type=='npu' and torch.npu.device_count()==8,'devices')
    ck=Path(arm['checkpoint'])
    check(sha(ck/'checkpoint.json')==arm['sha'],'metadata')
    torch.manual_seed(20261211)
    model=WhisperQwenSTModel.from_simulsense_dir(**PROTOCOL,device=device,whisper_path=os.environ['WHISPER'],
        qwen_path=os.environ['QWEN'],simulsense_dir=os.environ['SIMULSENSE'],joint_sft_checkpoint=str(ck))
    model.eval().requires_grad_(False)
    def weights():return {k:v['sha256'] for k,v in _fingerprints(model,checkpoint_keys=True).items()}
    before=weights()
    check(before==arm['expected'],'training receipt')
    save(out/'before.json',before)
    check(sha(TRAIN/'C2.pt')==C2_SHA256,'C2 receipt')
    probe=load_probe_checkpoint(TRAIN/'C2.pt',device)
    detector=AcousticDetector(TRAIN/'trees',mode='balanced')
    br=BodyRecovery(**BR_CFG)
    print('LOAD_VERIFIED',job_name,rank,now())
    outputs={}

    def save_case(tag,row_meta,inst,turns,events=None):
        check_receipts(turns)
        check(''.join(t['accepted_text'] for t in turns).strip()==inst['prediction'],'pred mismatch')
        p=out/(tag+'.json')
        save(p,dict(meta=row_meta,instance=inst,turns=turns,events=events))
        outputs[p.name]=sha(p)
        ov=sum(bool(t.get('initial_stop_overridden')) for t in turns)
        emp=sum(not any(c.isalnum() for c in t['accepted_text']) for t in turns)
        print('CASE_OK',tag,len(turns),'empty=',emp,'overridden=',ov,now(),flush=True)

    # 1) Primary BodyRecovery(24,0.50,0.05,0.50) runs on assigned clips + assigned full talk (acl60_dev 0..4 / mustc_dev 0..2)
    bench=read(ROOT/'bench.json')
    for i,r in enumerate(bench):
        if i%8!=rank:continue
        wav=load_wav_segment(r['wav_path'],offset_sec=r['offset_sec'],duration_sec=r['duration_sec'])
        check(len(wav)==r['samples'] and audio_digest(wav)==r['pcm_sha256'],'clip drift')
        inst,turns=stream_single_utterance(model,wav,utt_id=r['id'],tgt_lang='zh',policy='probe_only',
            probe=probe,acoustic_detector=detector,chunk_ms=960,max_new_tokens=48,max_retain_frames=35,
            natural_end=True,defer_empty=False,open_empty=True,max_open_empty_turns=8,
            strict_receipts=True,body_recovery=br)
        save_case(f'clip_{i}_{job_name}',dict(split='clip',index=i,uid=r['id'],arm=job_name),inst,turns)

    talks=read(ROOT/'fork_audio.json')
    for r in talks:
        if r['rank']!=rank:continue
        wav=load_talk_pcm(r)
        inst,turns,events=run_fulltalk(model,wav,utt_id=r['uid'],open_empty=True,probe=probe,detector=detector,body_recovery=br)
        save_case(f"{r['split']}_{r['index']}_{job_name}",dict(split=r['split'],index=r['index'],uid=r['uid'],pcm=r['pcm'],n=r['n'],arm=job_name),inst,turns,events)

    # 2) In co500_br24 job, utilize shorter acl60_dev ranks 0..4 to also produce co500_base on mustc_dev (ranks 2,1,0) and clip (ranks 3,4)
    if job_name=='co500_br24':
        mustc_map={2:0, 1:1, 0:2}
        if rank in mustc_map:
            m_idx=mustc_map[rank]
            mr=next(x for x in talks if x['split']=='mustc_dev' and x['index']==m_idx)
            wav=load_talk_pcm(mr)
            inst,turns,events=run_fulltalk(model,wav,utt_id=mr['uid'],open_empty=True,probe=probe,detector=detector,body_recovery=None)
            save_case(f"mustc_dev_{m_idx}_co500_base",dict(split='mustc_dev',index=m_idx,uid=mr['uid'],pcm=mr['pcm'],n=mr['n'],arm='co500_base'),inst,turns,events)
        elif rank in (3,4):
            lo,hi=(0,20) if rank==3 else (20,40)
            for i in range(lo,hi):
                r=bench[i]
                wav=load_wav_segment(r['wav_path'],offset_sec=r['offset_sec'],duration_sec=r['duration_sec'])
                check(len(wav)==r['samples'] and audio_digest(wav)==r['pcm_sha256'],'clip drift')
                inst,turns=stream_single_utterance(model,wav,utt_id=r['id'],tgt_lang='zh',policy='probe_only',
                    probe=probe,acoustic_detector=detector,chunk_ms=960,max_new_tokens=48,max_retain_frames=35,
                    natural_end=True,defer_empty=False,open_empty=True,max_open_empty_turns=8,
                    strict_receipts=True,body_recovery=None)
                save_case(f'clip_{i}_co500_base',dict(split='clip',index=i,uid=r['id'],arm='co500_base'),inst,turns)

    check(weights()==before and sha(ck/'checkpoint.json')==arm['sha'],'post weights')
    check(sha(TRAIN/'C2.pt')==C2_SHA256,'C2 drift')
    save(out/'done.json',dict(arm=job_name,rank=rank,weights=before,outputs=outputs))
    print('RANK_OK',job_name,rank,now())

if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]),Path.cwd())
