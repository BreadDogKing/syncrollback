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
from longform import Stream,validate

def main(name,shard,local_rank,out):
    global_rank=shard*8+local_rank
    arm=read(ROOT/'arms.json')[name]
    device=set_local_device(local_rank)
    check(device.type=='npu' and torch.npu.device_count()==8,'devices')
    ck=Path(arm['checkpoint'])
    check(sha(ck/'checkpoint.json')==arm['sha'],'metadata')
    torch.manual_seed(20261211)
    model=WhisperQwenSTModel.from_simulsense_dir(**PROTOCOL,device=device,whisper_path=os.environ['WHISPER'],
        qwen_path=os.environ['QWEN'],simulsense_dir=os.environ['SIMULSENSE'],joint_sft_checkpoint=str(ck))
    model.eval().requires_grad_(False)
    def weights():
        return {k:v['sha256'] for k,v in _fingerprints(model,checkpoint_keys=True).items()}
    before=weights()
    check(before==arm['expected'],'training receipt')
    save(out/'before.json',before)
    check(sha(TRAIN/'C2.pt')==C2_SHA256,'C2 receipt')
    probe=load_probe_checkpoint(TRAIN/'C2.pt',device)
    detector=AcousticDetector(TRAIN/'trees',mode='balanced')
    print('LOAD_VERIFIED',name,shard,local_rank,global_rank,now())
    results={}
    for row in read(ROOT/'audio.json'):
        if row['rank']!=global_rank:continue
        with wave.open(row['path']) as f:raw=f.readframes(f.getnframes())
        check(len(raw)==row['n']*2 and hashlib.sha256(raw).hexdigest()==row['pcm'],'audio drift')
        wav=np.frombuffer(raw,dtype='<i2').astype(np.float32)/32768
        key=row['split']+'_'+str(row['index'])
        stream=Stream(model,key)
        print('START',key,row['turns'],now())
        inst,turns=stream_single_utterance(stream,wav,utt_id=row['uid'],tgt_lang='zh',
             policy='probe_only',chunk_ms=960,max_new_tokens=48,
             probe=probe,acoustic_detector=detector,natural_end=True,defer_empty=False,
             open_empty=arm['opened'],max_open_empty_turns=8,max_retain_frames=35)
        validate(row,arm,inst,turns,stream.events)
        path=out/(key+'.json')
        save(path,dict(instance=inst,turns=turns,events=stream.events,pcm=row['pcm']))
        results[key]=sha(path)
        print('TALK_OK',key,len(turns),len(inst['units']),sum(bool(n) for _,n in stream.events),now())
    check(weights()==before and sha(ck/'checkpoint.json')==arm['sha'],'post weights')
    check(sha(TRAIN/'C2.pt')==C2_SHA256,'C2 drift')
    save(out/'done.json',dict(arm=name,rank=global_rank,local_rank=local_rank,shard=shard,weights=before,outputs=results))
    print('RANK_OK',global_rank,now())

if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),Path.cwd())
