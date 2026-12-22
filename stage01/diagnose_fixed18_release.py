"""First decision probes, always committing the original trace, never a probe result."""
import sys
import json
from pathlib import Path
import torch
from proposed_modules.backbone_simulsense import WhisperQwenSTModel, _clone_dynamic_cache
from proposed_modules.device_compat import autocast_context, set_local_device
from proposed_modules.joint_sft_checkpoint import PROTOCOL, sha256
from stage01.retain_sft import audio_digest
from stage01.train_probe import load_wav_segment
from stage01.release_receipts import CHECKPOINT, EOS, PINS, check_choice, expected_turns, load_inputs, validate


WEIGHT_PINS = (
    ('qwen', 'config.json', 'f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30'),
    ('qwen', 'tokenizer.json', 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'),
    ('qwen', 'tokenizer_config.json', 'd5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101'),
    ('qwen', 'pytorch_model.bin', 'edecd2106ecbb1416c7609249e0715ff24d7673118b4defcfa721adae321e36c'),
    ('whisper', 'config.json', 'ad0e8d1e46f4d01f7861a21509e5d0f977d6cc1f367a370603c92541d819807b'),
    ('whisper', 'preprocessor_config.json', '7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711'),
    ('whisper', 'model.safetensors', 'a8e94b85976e5864ba3e9525c7e6c83b2a1eca42d4b797a0c7c24d778e40fd95'),
    ('simulsense', 'adapter_config.json', '8b2c694433a50ba5c6ead6cfd80824f378c1aa4f1251e3f07f9c177ae1d0a1b4'),
    ('simulsense', 'adapter_model.safetensors', '363700d8f489e96a6b90fc8c1671415efce686b40a497d511f851806460a0031'),
    ('simulsense', 'model.pt', '459f2b9c4608e77028afe961cc835c30599eb912f20838dbc3a766ef1f843254'),
)


@torch.inference_mode()
def first(model, past, audio, terminal, lookahead):
    pre, post = model._streaming_user_audio_prompt_embeds("zh", is_final_turn=terminal)
    with autocast_context(model.device, model.dtype):
        logits = model.llm(inputs_embeds=torch.cat((pre, audio, post), 1),
                           past_key_values=_clone_dynamic_cache(past), use_cache=True,
                           return_dict=True).logits[0, -1, :]
    probs = logits.float().softmax(-1)
    stops = list(model._stop_token_ids)
    chosen = int(logits.argmax().item())
    eos = probs[stops].sum().item()
    p_later = float(probs[lookahead]) if lookahead is not None else None
    top = probs.cpu()
    top[stops] = -1
    alt = int(top.argmax())
    return dict(eos=eos, best_id=alt, best=model.tokenizer.decode([alt]), best_p=float(top[alt]),
                stop=chosen in stops, chosen=chosen, next_write_id=lookahead, next_write_p=p_later)


@torch.inference_mode()
def probe(model, wav, route, old, stream, case, original):
    if (not old or len(old) != (len(wav)+15359)//15360
            or any(t["turn_idx"] != i or t["new_start_sample"] != i*15360
                   or t["end_sample"] != min(len(wav), (i+1)*15360) for i, t in enumerate(old))):
        raise ValueError("Missing, duplicate or reordered turn")
    state = model.init_streaming_state("zh")
    pending = []
    previous = None
    for i, t in enumerate(old):
        final = i == len(old)-1
        carry = route if i else 0
        keep = 0 if final else route
        start = t["new_start_sample"] - carry * 320
        end = t["end_sample"]
        _, emb = model.encode_speech_with_raw_states(context_wav=wav[:end], cur_samples=end-start)
        n = emb.shape[1]
        if start < 0 or not 0 <= keep < n:
            raise ValueError("Invalid audio window")
        if route == original:
            if (n != t["llm_draft_frames"] or n-keep != t["committed_audio_frames"]
                    or any(t[k] != v for k, v in model.last_speech_slice.items())):
                raise ValueError("Audio receipt drift")
        target = next((x["accepted_ids"][0] for x in old[i:] if x["accepted_ids"]), None)
        actual = first(model, state.past_key_values, emb, final, target)
        row = dict(case=case, history=original, route=route, turn=i, final=final,
                   blank_history=len(pending), current=actual)
        if route == original:
            check_choice(actual, t)
            row["p_error"] = abs(actual["eos"]-t["first_step_stop_prob"])
            row["choice_match"] = (actual["chosen"] == t["accepted_ids"][0] if t["accepted_ids"]
                                   else actual["stop"])
            row["toggle"] = first(model, state.past_key_values, emb, not final, target)
            if pending:
                joined = torch.cat([*pending, emb], dim=1)
                row["joined"] = first(model, previous, joined, final, target)
            if final:
                counter = model.draft_turn(state=state, adapted_speech_embeds=emb, observer=None,
                                           max_new_tokens=48, is_final_turn=False, source_frame_start=start//320)
                row["no_end_text"] = model.tokenizer.decode(counter.draft_token_ids, skip_special_tokens=True)
                row["no_end_ids"] = counter.draft_token_ids
                row["no_end_reason"] = counter.stop_reason.value
                if (not counter.draft_token_ids) != row["toggle"]["stop"]:
                    raise ValueError("End-prompt probe mismatch")
        print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=stream)
        if not final:
            if not t["accepted_ids"] and route == original:
                if not pending:
                    previous = _clone_dynamic_cache(state.past_key_values)
                pending.append(emb[:, :n-keep, :])
            else:
                pending = []
                previous = None
            model.commit_turn(state=state, adapted_speech_embeds=emb, accepted_token_ids=t["accepted_ids"],
                              keep_audio_frames=n-keep, audio_source_start_sample=start, samples_per_frame=320,
                              is_final_turn=False)


def main():
    import argparse
    sys.modules.setdefault("bitsandbytes", None)

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dev", "scores", "old0", "old18", "whisper", "qwen", "simulsense", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    rows = load_inputs(vars(args))
    valid = {k[0] for k in expected_turns(rows)}
    for key, name, pin in WEIGHT_PINS:
        if sha256(getattr(args, key) / name) != pin:
            raise ValueError(f"Unpinned {key} input {name}")
    ck = args.checkpoint
    if sha256(ck / "checkpoint.json") != CHECKPOINT:
        raise ValueError("Unpinned short-window checkpoint")
    device = set_local_device(0)
    if device.type != "npu" or torch.npu.device_count() != 1:
        raise RuntimeError("Expected one NPU")
    torch.manual_seed(20261211)
    model = WhisperQwenSTModel.from_simulsense_dir(
        **PROTOCOL, device=device, whisper_path=str(args.whisper),
        qwen_path=str(args.qwen), simulsense_dir=str(args.simulsense),
        joint_sft_checkpoint=str(ck))
    model.eval().requires_grad_(False)
    if set(model._stop_token_ids) != {EOS}:
        raise RuntimeError("Unexpected stop IDs")
    with args.output.open("x", buffering=1) as out:
        for r in rows["dev"]:
            c = r["case"]
            if c not in valid:
                continue
            wav = load_wav_segment(r["wav_path"], offset_sec=r["offset_sec"], duration_sec=r["duration_sec"])
            if audio_digest(wav) != r["pcm_sha256"] or r["natural_end"] is not True:
                raise ValueError("Frozen audio or endpoint mismatch")
            for orig in (18, 0):
                old = [a for a in rows[f"old{orig}"] if a["case"] == c]
                if (not old or old[-1]["end_sample"] != len(wav)
                        or any(a["utt_id"] != r["id"] or a["turn_idx"] != i or
                               a["actual_resubmitted_old_frames"] != (orig if i else 0)
                               for i, a in enumerate(old))):
                    raise ValueError("Frozen turn history mismatch")
                for route in (orig, 18 - orig):
                    probe(model, wav, route, old, out, c, orig)
            print("DONE", c)
    with args.output.open() as stream:
        receipt = validate(rows, map(json.loads, stream))
    print("REPLAY_END", sha256(args.output), receipt, PINS)


if __name__ == "__main__":
    main()
