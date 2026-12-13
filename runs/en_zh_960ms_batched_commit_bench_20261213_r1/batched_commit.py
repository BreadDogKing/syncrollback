"""Isolated one-append experiment for unpruned no_retain only."""

import torch

from proposed_modules.sync_rollback_processor import TurnKVSpan


@torch.inference_mode()
def commit(model, state, adapted_speech_embeds, accepted_token_ids, *, keep_audio_frames,
           max_kv_len=None, is_final_turn=False):
    frames = int(adapted_speech_embeds.shape[1])
    if max_kv_len is not None or keep_audio_frames != frames:
        raise ValueError("Batched experiment requires unpruned no_retain")
    accepted = list(accepted_token_ids)
    if frames or accepted:
        start = int(state.past_key_values.get_seq_length()) if state.past_key_values is not None else 0
        user, assistant = model._streaming_user_audio_prompt_embeds(state.tgt_lang, is_final_turn=is_final_turn)
        closing = model._encode_text_embeds("<|im_end|>\n")
        pieces = [user, adapted_speech_embeds, assistant]
        if accepted:
            pieces.append(model._encode_ids_embeds(accepted))
        pieces.append(closing)
        prompt = torch.cat(pieces, dim=1)
        audio_start = start + user.shape[1]
        audio_end = audio_start + frames
        text_start = audio_end + assistant.shape[1]
        text_end = start + prompt.shape[1]
        model._append_embeds_to_state(state, prompt)
        if int(state.past_key_values.get_seq_length()) != text_end:
            raise RuntimeError("Unexpected batched KV length")
        state.turn_spans.append(TurnKVSpan(turn_start=start, audio_span=(audio_start, audio_end),
                                           text_span=(text_start, text_end)))
        state.total_committed_audio_frames += frames
        state.total_committed_text_tokens += len(accepted)
        state.committed_token_ids.extend(accepted)
    state.turn_index += 1
