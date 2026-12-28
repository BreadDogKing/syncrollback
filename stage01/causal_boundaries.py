"""Sample-clock word cuts and auditable acoustic-only tail selection."""

FRAME = 320
CHUNK = 15360
CAP = 35


def reference_cut(words, cut):
    if not words:
        return {'category': 'missing', 'required': None, 'main': False}
    for index, (start, end) in enumerate(words):
        if start < cut < end:
            return {'category': 'word', 'index': index, 'start': start, 'end': end,
                    'required': (cut - start + FRAME - 1) // FRAME,
                    'main': start + FRAME < cut < end - FRAME}
    boundary = any(cut in interval for interval in words)
    return {'category': 'boundary' if boundary else 'silence', 'required': 0, 'main': False}


def acoustic_plan(info, frames, *, margin=1):
    if type(margin) is not int or margin < 0:
        raise ValueError("Invalid acoustic margin")
    active = info.cut_in_unfinished_word
    peak = info.candidates[-1].frame_idx if active and info.candidates else None
    onset_start = max(0, peak - margin) if peak is not None else None
    ch1_start = getattr(info, "unfinished_start_frame", None) if active else None
    if active and peak is not None and ch1_start is not None:
        start = ch1_start if onset_start is None else min(onset_start, ch1_start)
        raw = frames - start
    else:
        raw = frames - onset_start if onset_start is not None else CAP // 2 if active else 0
    planned = min(frames, CAP, raw)
    if planned != info.unfinished_tail_frames:
        raise ValueError('Probe and policy holdback caps or margins differ')
    return {'raw_frames': raw, 'peak': peak, 'margin': margin if peak is not None else 0,
            'fallback': active and peak is None, 'planned': planned}


def coverage(reference, cut, received_start, received_end):
    if received_end != cut or not 0 <= received_start <= cut:
        raise ValueError('Non-contiguous old waveform interval')
    if reference['category'] != 'word':
        return None
    return 'full' if received_start <= reference['start'] else 'partial' if received_start < cut else 'none'


def fixed_quota(index: int, total: int, cuts: int) -> int:
    """Distribute exactly total frames over cuts, independent of audio or labels."""
    if not 0 <= index < cuts or not 0 <= total <= CAP * cuts:
        raise ValueError("Invalid fixed quota")
    return (index + 1) * total // cuts - index * total // cuts
