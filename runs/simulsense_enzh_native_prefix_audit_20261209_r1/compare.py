import json
import math
import sys
import wave
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))

from scripts.convert_native_simulsense import convert_events, read_log
from scripts.inspect_en_zh_stage1_sanity import load_jsonl, repeated_cjk_phrases


def load_by_id(path, id_key):
    rows = load_jsonl(path)
    indexed = {row[id_key]: row for row in rows}
    assert len(indexed) == len(rows), path
    return indexed


def main():
    output = Path(__file__).resolve().parent
    old = root / 'runs/en_zh_910b_20261208_r1/stage1_sanity_r2'
    native = root / 'runs/simulsense_enzh_native_prefix_20261208_r1'
    chunked = old / 'chunked_streaming'
    manifest = load_by_id(old / 'sanity.jsonl', 'id')
    assert (old / 'sanity.jsonl').read_bytes() == (native / 'manifest.jsonl').read_bytes()
    previous = load_by_id(chunked / 'instances.omnisteval.jsonl', 'index')
    current = load_by_id(native / 'evaluation/instances.omnisteval.jsonl', 'index')
    native_events = {Path(wav).stem: events for wav, events in read_log(native / 'evaluation/predictions.jsonl').items()}
    old_turns = defaultdict(list)
    for row in load_jsonl(chunked / 'turn_audit.jsonl'):
        assert row['policy'] == 'no_retain' and row['actual_resubmitted_old_frames'] == 0
        old_turns[row['utt_id']].append(row)
    assert len(manifest) == 15 and manifest.keys() == previous.keys() == current.keys() == native_events.keys() == old_turns.keys()

    comparisons = []
    for sample_id, source in manifest.items():
        duration = source['duration_sec']
        count = round(duration * 16000)
        with wave.open(source['wav_path'], 'rb') as original, wave.open(str(native / 'audio' / f'{sample_id}.wav'), 'rb') as clip:
            for audio in (original, clip):
                assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (16000, 1, 2)
            original.setpos(round(source['offset_sec'] * 16000))
            assert clip.getnframes() == count and original.readframes(count) == clip.readframes(count)
        earlier = sorted(old_turns[sample_id], key=lambda row: row['turn_idx'])
        later = native_events[sample_id]
        assert [row['turn_idx'] for row in earlier] == list(range(len(earlier)))
        assert [row['is_final_turn'] for row in earlier] == [False] * (len(earlier) - 1) + [True]
        assert earlier[-1]['model_emitted_eos'] and current[sample_id]['stream_finished']
        old_text = previous[sample_id]['prediction']
        new_text = current[sample_id]['prediction']
        assert ''.join(row['accepted_text'] for row in earlier).strip() == old_text.strip()
        assert convert_events(later, count / 16000)['prediction'] == new_text
        events_by_ms = defaultdict(list)
        for event in later:
            end_ms = event['total_audio_processed'] * 1000
            assert math.isclose(end_ms, round(end_ms), abs_tol=1e-4)
            events_by_ms[round(end_ms)].append(dict(additions=event['generated_tokens'], deletions=event['deleted_tokens'],
                                                   finished=event['stream_finished']))
        assert list(events_by_ms) == [row['chunk_end_ms'] for row in earlier]
        turns = []
        for old_turn in earlier:
            end_ms = old_turn['chunk_end_ms']
            turns.append(dict(audio_end_sec=end_ms / 1000, old_write=old_turn['accepted_text'],
                              native_events=events_by_ms[end_ms]))
        comparisons.append(dict(id=sample_id, source=source['source_text'], reference=source['target_text'],
                                old=old_text, native=new_text, old_repeat6=repeated_cjk_phrases(old_text),
                                native_repeat6=repeated_cjk_phrases(new_text), turns=turns))

    all_native_events = [event for row in comparisons for turn in row['turns'] for event in turn['native_events']]
    summary = dict(samples=len(comparisons), old_repeated=sum(bool(row['old_repeat6']) for row in comparisons),
                   native_repeated=sum(bool(row['native_repeat6']) for row in comparisons),
                   old_turns=sum(len(row['turns']) for row in comparisons),
                   native_events=len(all_native_events),
                   native_final_only=sum(not any(event['additions'] for turn in row['turns'][:-1]
                                                 for event in turn['native_events']) for row in comparisons),
                   old_final_only=sum(not any(turn['old_write'].strip() for turn in row['turns'][:-1]) for row in comparisons),
                   native_deleted_events=sum(bool(event['deletions']) for event in all_native_events))
    with (output / 'paired_turns.jsonl').open('x', encoding='utf-8') as stream:
        for row in comparisons:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)
    print(json.dumps(summary, ensure_ascii=False))
    for row in comparisons:
        print(f"{row['id']} | repeat {bool(row['old_repeat6'])}/{bool(row['native_repeat6'])}")
        print(f"  EN {row['source']}\n  OLD {row['old']}\n  NATIVE {row['native']}")


if __name__ == '__main__':
    main()
