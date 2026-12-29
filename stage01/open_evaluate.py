"""Sharded, read-only milestone inference for the fixed training factorial."""
import argparse
import json
import math
from pathlib import Path
import sys
import wave

import numpy as np
import torch

from proposed_modules.adaptive_acoustic import AcousticDetector, C2_SHA256
from proposed_modules.backbone_simulsense import WhisperQwenSTModel
from proposed_modules.device_compat import set_local_device
from proposed_modules.joint_sft_checkpoint import PROTOCOL, sha256
from stage01.paired_common import require, publish
from stage01.retain_schedule import schedule
from stage01.retain_sft import encode_turns, build_tree, tree_logits, audio_digest
from stage01.run_stage1_streaming import load_probe_checkpoint, stream_single_utterance
from stage01.train_probe import load_wav_segment
from stage01.train_sft_v2 import _audio
from stage01.verify_fixed18 import _fingerprints


@torch.inference_mode()
def teacher(model, record, quota, enabled):
    row = record["row"]
    wav, targets = _audio(row, model)
    plan = record["plans"][int(quota == 18)]
    require(plan["fixed"] == quota and audio_digest(wav) == plan["pcm_sha256"] == record["pcm"],
            "D2 quota or audio drift")
    system, parts = encode_turns(model, wav, targets, row["natural_end"], plan["turns"])
    tree = build_tree(system, parts, open_empty=enabled)
    labels = [v for _, ids in targets for v in [*ids, model._im_end_id]]
    require(tree.labels.tolist() == labels, "D2 labels changed")
    z = tree_logits(model, tree).float().cpu()
    require(len(z) == len(labels) and bool(torch.isfinite(z).all()), "Invalid teacher logits")
    logz = torch.logsumexp(z, 1)
    costs = (logz - z[torch.arange(len(z)), labels]).tolist()
    eos = model._im_end_id
    turns = []
    offset = 0
    for _, ids in targets:
        first = z[offset]
        p = math.exp(min(0., float(first[eos]-logz[offset])))
        stop = int(first.argmax()) == eos
        # Stable softplus(EOS - logsumexp(non-EOS)), including near-certain stops.
        action = float(logz[offset] - torch.logsumexp(torch.cat([first[:eos], first[eos+1:]]), 0))
        turns.append(dict(n=len(ids), p=p, eos=stop, first=costs[offset], action=action,
                          condition=costs[offset]-action, ce=sum(costs[offset:offset+len(ids)]),
                          end_ce=costs[offset+len(ids)]))
        offset += len(ids)+1
    return dict(index=record["index"], uid=row["id"], talk=row["id"].rsplit("_",1)[0],
                split="seen" if record["step"] is not None else "unseen", turns=turns)


@torch.inference_mode()
def development(model, job, wav, quota, enabled):
    ends = list(range(15360, len(wav), 15360)) + [len(wav)]
    plans = schedule(ends, lambda *_: quota)
    paths = {}
    for mode in ("free", "wait"):
        state = model.init_streaming_state("zh")
        seq = []
        for i, plan in enumerate(plans):
            end = plan["end"]
            raw, speech = model.encode_speech_with_raw_states(wav[:end], plan["cur_samples"])
            sl = model.last_speech_slice
            start = sl["encoder_start_sample"]+sl["raw_start_frame"]*320
            require(start == plan["commit_start"] and speech.shape[1] == raw.shape[1] == plan["size"],
                    "Development acoustic slice drift")
            reason = "history"
            draft_size = 0
            if i < job["t"]:
                ids = job["prefix"][i]
            elif mode == "wait" and i < job["a"]:
                ids = []
                reason = "forced"
            else:
                out = model.draft_turn(state, speech, is_final_turn=plan["final"],
                                       source_frame_start=start//320, temperature=0., max_new_tokens=48)
                ids = out.draft_token_ids
                reason = out.stop_reason.value
                draft_size = out.num_audio_frames_in_turn
                require(draft_size == plan["size"], "Draft size changed")
            model.commit_turn(state, speech, ids, keep_audio_frames=plan["commit"],
                              is_final_turn=plan["final"], audio_source_start_sample=start, open_empty=enabled)
            seq.append(dict(i=i, end_sample=end, start=start, ids=ids, reason=reason, draft=draft_size,
                            old=(i*15360-start)//320, retain=plan["retain"], keep=plan["commit"],
                            frames=plan["size"], open_streak=state.open_streak,
                            accepted_text=model.tokenizer.decode(ids, skip_special_tokens=True)))
        require(not state.turn_is_open and state.total_committed_audio_frames == sum(p["commit"] for p in plans),
                "Development final state did not drain")
        paths[mode] = seq
    return paths


def main():
    parser = argparse.ArgumentParser()
    for arg in ("inputs", "checkpoint", "receipt", "whisper", "qwen", "simulsense", "output"):
        parser.add_argument("--"+arg, required=True, type=Path)
    for arg in ("cards", "rank", "quota"):
        parser.add_argument("--"+arg, required=True, type=int)
    parser.add_argument("--open-empty", action="store_true")
    parser.add_argument("--max-open-empty-turns", type=int, default=8)
    args = parser.parse_args()
    sys.modules.setdefault("bitsandbytes", None)
    device = set_local_device(args.rank)
    require(device.type == "npu" and torch.npu.device_count() == args.cards and args.quota in (0, 18)
            and args.max_open_empty_turns == 8, "Wrong device or quota")
    torch.manual_seed(20261211)
    folder = args.inputs
    read = lambda name: json.loads((folder/name).read_bytes())
    receipt = json.loads(args.receipt.read_bytes())
    require(receipt["checkpoint"] == sha256(args.checkpoint/"checkpoint.json") and
            receipt["mode"] == "fixed"+str(args.quota) and receipt["open_empty"] == args.open_empty and
            receipt["max_open_empty_turns"] == args.max_open_empty_turns, "Wrong arm")
    model = WhisperQwenSTModel.from_simulsense_dir(**PROTOCOL, device=device,
        whisper_path=str(args.whisper), qwen_path=str(args.qwen), simulsense_dir=str(args.simulsense),
        joint_sft_checkpoint=str(args.checkpoint))
    model.eval().requires_grad_(False)

    def verify():
        actual = {k: v["sha256"] for k, v in _fingerprints(model, checkpoint_keys=True).items()}
        require(actual == receipt["weights"], "Loaded weights differ from training receipt")
    verify()
    require(sha256(folder/"C2.pt") == C2_SHA256, "C2 drift")
    detector = AcousticDetector(folder/"trees", mode="balanced")
    probe = load_probe_checkpoint(folder/"C2.pt", device)
    args.output.mkdir()
    def emit(name, data):
        publish(args.output/(name+".json"), data)
        print("EVAL_OK", args.rank, name, flush=True)
    for job in read("dev.json")[args.rank::args.cards]:
        with wave.open(str(folder/"wav"/(job["case"]+".wav"))) as f:
            wav = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32)/32768
        require(len(wav) == job["samples"] and audio_digest(wav) == job["pcm"], "Development PCM drift")
        emit(job["case"], development(model, job, wav, args.quota, args.open_empty))
    for i, row in enumerate(read("bench.json")):
        if i % args.cards != args.rank:
            continue
        wav = load_wav_segment(row["wav_path"], offset_sec=row["offset_sec"], duration_sec=row["duration_sec"])
        require(len(wav) == row["samples"] and audio_digest(wav) == row["pcm_sha256"], "Benchmark PCM drift")
        for adaptive in (False, True):
            key = ("adaptive" if adaptive else "fixed")+":"+row["id"]
            inst, turns = stream_single_utterance(model, wav, utt_id=row["id"], tgt_lang="zh",
                policy="probe_only" if adaptive else "fixed_holdback", chunk_ms=960, max_new_tokens=48,
                probe=probe if adaptive else None, acoustic_detector=detector if adaptive else None,
                fixed_quotas=None if adaptive else [args.quota]*((len(wav)-1)//15360),
                defer_empty=False, open_empty=args.open_empty, max_open_empty_turns=args.max_open_empty_turns)
            retain = [t["R_frames"] for t in turns]
            requested = [t["adaptive_requested_frames"] for t in turns] if adaptive else [args.quota]*(len(turns)-1)+[0]
            require(retain == requested and retain[-1] == 0 and
                    [t["actual_resubmitted_old_frames"] for t in turns] == [0]+retain[:-1] and
                    all(t["llm_draft_frames"] == t["keep_audio_frames"]+t["R_frames"] and
                        not t["truncated_suffix"] and not t["external_rule_truncated"] for t in turns) and
                    not turns[-1].get("turn_is_open", False), "Benchmark accounting drift")
            emit(f"b{i}_{int(adaptive)}", dict(key=key, src=row["source_text"], ref=row["target_text"],
                                             instance=inst, turns=turns))
    for i, line in enumerate((folder/"teacher.jsonl").read_bytes().splitlines()):
        if i % args.cards == args.rank:
            emit(f"d{i}", teacher(model, json.loads(line), args.quota, args.open_empty))
    verify()
    publish(args.output/"done", dict(rank=args.rank, checkpoint=receipt["checkpoint"],
                                      outputs={p.name:sha256(p) for p in args.output.glob("*.json")}))


if __name__ == "__main__":
    main()
