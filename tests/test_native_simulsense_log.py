import pytest

from scripts.convert_native_simulsense import convert_events


def event(seconds, tokens, deleted=(), *, eos=False, compute=0.1):
    return {
        'total_audio_processed': seconds,
        'generated_tokens': list(tokens),
        'deleted_tokens': list(deleted),
        'computation_time': compute,
        'stream_finished': eos,
    }


def test_replay_keeps_raw_clock_and_nonspace_delays():
    output = convert_events([
        event(2, ['你', ' ', '号']),
        event(3, ['好'], ['号'], eos=True, compute=0.2),
    ], 3)
    assert output['prediction'] == '你 好'
    assert output['delays'] == [2000, 3000]
    assert output['elapsed'] == pytest.approx([2100, 3300])
    assert output['computation_seconds'] == pytest.approx(0.3)


def test_empty_hypothesis_preserved():
    assert convert_events([event(3, [], eos=True)], 3)['prediction'] == ''


@pytest.mark.parametrize('events', [
    [event(3, ['你'])],
    [event(2, ['你'], eos=True)],
    [event(2, ['你']), event(3, ['好'], ['它'], eos=True)],
    [event(3, ['你'], eos=True, compute=float('nan'))],
    [event(2, ['你'], eos=True), event(3, [], eos=True)],
])
def test_invalid_coverage_fails_closed(events):
    with pytest.raises(ValueError):
        convert_events(events, 3)
