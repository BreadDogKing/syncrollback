"""Adapt native SimulStream En→Zh events to InfiniSST instances."""

import argparse
import json
import math
import wave
from pathlib import Path


def convert_events(events, duration):
    if not events or [event['stream_finished'] for event in events] != [False] * (len(events) - 1) + [True]:
        raise ValueError('Expected exactly one final stream-finished event')
    emitted = []
    previous = compute = 0.0
    for event in events:
        delay = event['total_audio_processed']
        step_compute = event['computation_time']
        if not (math.isfinite(delay) and previous <= delay <= duration + 1e-6):
            raise ValueError(f'Invalid consumed audio time: {delay}')
        if not (math.isfinite(step_compute) and step_compute >= 0):
            raise ValueError(f'Invalid computation time: {step_compute}')
        previous = delay
        compute += step_compute
        removed = event['deleted_tokens']
        if removed:
            if [item[0] for item in emitted[-len(removed):]] != removed:
                raise ValueError('Deleted tokens are not the emitted suffix')
            del emitted[-len(removed):]
        emitted.extend((token, delay * 1000, (delay + compute) * 1000)
                       for token in event['generated_tokens'])
    if not math.isclose(previous, duration, rel_tol=0, abs_tol=1e-6):
        raise ValueError(f'Incomplete audio: {previous} != {duration}')
    prediction = ''.join(item[0] for item in emitted)
    if any(char.isspace() and char != ' ' for char in prediction):
        raise ValueError('Unexpected non-space whitespace in Chinese stream')
    timing = [(delay, elapsed) for token, delay, elapsed in emitted for char in token if char != ' ']
    return dict(prediction=prediction.strip(), delays=[pair[0] for pair in timing],
                elapsed=[pair[1] for pair in timing], computation_seconds=compute,
                source_length=duration * 1000, stream_finished=True)


def read_log(path):
    sources = {}
    events = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        record = json.loads(line)
        if 'metadata' in record:
            stream_id = record['id']
            source = record['metadata']['wav_name']
            if stream_id in events or source in sources.values():
                raise ValueError(f'Duplicate stream in {path}: {source}')
            sources[stream_id] = source
            events[stream_id] = []
        elif 'id' in record:
            events[record['id']].append(record)
        elif 'model_loading_time' not in record:
            raise ValueError(f'Unrecognized event in {path}')
    return {source: events[stream_id] for stream_id, source in sources.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--references', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('logs', nargs='+', type=Path)
    args = parser.parse_args()
    sources = args.sources.read_text().splitlines()
    references = args.references.read_text().splitlines()
    combined = {}
    for path in args.logs:
        for source, events in read_log(path).items():
            if source in combined:
                raise ValueError(f'Duplicate stream across logs: {source}')
            combined[source] = events
    if len(sources) != len(references) or len(sources) != len(combined) or set(sources) != set(combined):
        raise ValueError('Native streams do not exactly cover the source/reference manifest')
    rows = []
    for index, (source, reference) in enumerate(zip(sources, references)):
        with wave.open(source, 'rb') as audio:
            if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
                raise ValueError(f'Expected mono PCM16 16 kHz: {source}')
            duration = audio.getnframes() / 16000
        result = convert_events(combined[source], duration)
        rows.append(dict(result, index=index, source=[source], reference=reference))
    with args.output.open('x', encoding='utf-8') as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
