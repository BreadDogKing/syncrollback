"""Unpruned, one-append streaming commit with a deferred audio suffix."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch

if TYPE_CHECKING:
    from proposed_modules.backbone_simulsense import StreamingKVState, WhisperQwenSTModel

from proposed_modules.sync_rollback_processor import TurnKVSpan


@torch.inference_mode()
def commit(
    model: WhisperQwenSTModel,
    state: StreamingKVState,
    adapted_speech_embeds: torch.Tensor,
    accepted_token_ids: Sequence[int],
    *,
    keep_audio_frames: int,
    max_kv_len: int | None = None,
    is_final_turn: bool = False,
) -> None:
    frames = keep_audio_frames
    if max_kv_len is not None or not 0 <= frames <= adapted_speech_embeds.shape[1]:
        raise ValueError("Expected an unpruned audio prefix")
    accepted = list(accepted_token_ids)
    if frames or accepted:
        start = int(state.past_key_values.get_seq_length()) if state.past_key_values is not None else 0
        user, assistant = model._streaming_user_audio_prompt_embeds(state.tgt_lang, is_final_turn=is_final_turn)
        closing = model._encode_text_embeds("<|im_end|>\n")
        pieces = [user, adapted_speech_embeds[:, :frames], assistant]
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
