from dataclasses import replace

import pytest

from runs.en_zh_960ms_sft_v2_20261211_r1.prepare_data import (
    CHUNK,
    Native,
    Rejected,
    clean_sentence,
    make_variant,
    read_word_intervals,
    replay_owner,
    short_tail_frames,
)


def test_literal_quote_cleanup_requires_matching_reference_and_retains_release_turn():
    original = '他说\\"好\\"'
    turns = [0, 0, 0, 1, 1, 2, 2]
    cleaned, edits = clean_sentence(original, turns, '他说“好”')
    assert cleaned == [(0, '他'), (0, '说'), (1, '“'), (1, '好'), (2, '”')]
    assert [(edit['index'], edit['turn']) for edit in edits] == [(2, 0), (3, 1), (5, 2), (6, 2)]
    with pytest.raises(Rejected, match='reference'):
        clean_sentence(original, turns, '他说“不好”')


def test_line_fold_requires_exact_reference_and_preserves_significant_spaces():
    text = '中 文 Open AI 艺名 甲 乙'
    cleaned, edits = clean_sentence(text, list(range(len(text))), '中文 Open AI 艺名 甲 乙')
    assert ''.join(value for _, value in cleaned) == '中文 Open AI 艺名 甲 乙'
    assert cleaned[:2] == [(0, '中'), (2, '文')]
    assert [(edit['index'], edit['turn'], edit['kind']) for edit in edits] == [(1, 1, 'han_line_fold')]
    assert clean_sentence('Open AI', [0] * 7, 'OpenAI') == ([(0, char) for char in 'Open AI'], [])
    with pytest.raises(Rejected, match='reference'):
        clean_sentence('中 文 Open AI', [0] * 11, '中文 OpenAI')


def owner_fixture():
    size = CHUNK * 2
    tail_end = CHUNK + 9_600
    wav = '/data/ted_1.wav'
    audio = f'{wav}:0:{size}'
    sentence = {'id': 'ted_1_3', 'audio': f'{wav}:0:{tail_end}', 'n_frames': str(tail_end),
                'src_text': 'One two', 'tgt_text': '你 好', 'src_lang': 'en', 'tgt_lang': 'zh'}
    native = Native(4, 0, tail_end, '你好', None)
    window = {'id': 'ted_1_0', 'audio': audio, 'n_frames': str(size), 'src_text': 'One two',
              'asr_text': 'One two', 'asr_trajectory': repr(['One', 'two']),
              'tgt_text': '你 好', 'trajectory': repr(['你 ', '好']), 'src_lang': 'en', 'tgt_lang': 'zh'}
    evidence = {'id': sentence['id'], 'index': 0, 'status': 'accepted', 'aligned_start': 0,
                'aligned_end': size, 'aligned_span_chunks': 2, 'trajectory_slots': 2,
                'owner_audio': audio, 'owner_window_id': window['id'], 'owner_window_slots': 2,
                'source_word_chunks': [dict(word='One', word_index=0, end_frame=CHUNK,
                                            owner_chunk=0, chunk_index=0, absolute_chunk=0),
                                       dict(word='two', word_index=1, end_frame=tail_end,
                                            owner_chunk=1, chunk_index=1, absolute_chunk=1)],
                'alignment': [[0, 0], [1, 0], [2, 1]]}
    return window, sentence, native, evidence


def replay(fixture, endpoints=(CHUNK, CHUNK + 9600)):
    window, sentence, native, evidence = fixture
    return replay_owner(window, [(sentence, evidence, native)], list,
                        lambda *_: ('test.TextGrid', 'test-hash', list(endpoints)))


def test_short_tail_uses_native_end_and_preserves_raw_and_cleaned_turn_assignment():
    record, provenance = make_variant(replay(owner_fixture()), short=True)
    assert record['natural_end'] is True
    assert record['duration_sec'] == 1.56
    assert record['target_text'] == '你好'
    assert record['turns'] == [dict(turn_index=0, end_sample=CHUNK, target_text='你', is_final_turn=False),
                               dict(turn_index=1, end_sample=24_960, target_text='好', is_final_turn=True)]
    assert [item['raw_target'] for item in provenance['turns']] == ['你 ', '好']
    assert provenance['turns'][0]['target_anchors'][-1]['end_abs'] == CHUNK
    ordinary, _ = make_variant(replay(owner_fixture()), short=False)
    assert ordinary['natural_end'] is False
    assert ordinary['turns'][-1]['is_final_turn'] is True


def test_exact_independent_anchor_checks_and_no_relabeling():
    with pytest.raises(Rejected, match='mfa_endpoint'):
        replay(owner_fixture(), (CHUNK + 1, CHUNK + 9600))
    changed = owner_fixture()
    changed[0]['trajectory'] = repr(['你', ' 好'])
    with pytest.raises(Rejected, match='target_replay'):
        replay(changed)


def test_tail_requires_no_following_native_audio_before_cut():
    window, sentence, native, evidence = owner_fixture()
    replayed = replay((window, sentence, replace(native, next_start=native.end - 1), evidence))
    with pytest.raises(Rejected, match='natural_end'):
        make_variant(replayed, short=True)
    ordinary, _ = make_variant(replayed, short=False)
    assert not ordinary['natural_end']


@pytest.mark.parametrize(('tail', 'frames'), [(0, None), (160, None), (161, 1),
                                              (15_199, 47), (15_200, None), (15_359, None)])
def test_tail_whisper_rounding_is_not_just_less_than_960_ms(tail, frames):
    assert short_tail_frames(tail) == frames


def test_textgrid_word_tier_not_phone_tier_and_does_not_skip_punctuation_tokens():
    text = '''xmin = 0
xmax = 1
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 1
        intervals: size = 2
        intervals [1]:
            xmin = 0
            xmax = 0.5
            text = "hello"
        intervals [2]:
            xmin = 0.5
            xmax = 1
            text = ""
    item [2]:
        name = "phones"
'''
    assert read_word_intervals(text, ['Hello,'], 23, 16_000) == [8023]
    with pytest.raises(Rejected, match='mfa_words'):
        read_word_intervals(text.replace('text = ""', 'text = "!"'), ['Hello,'], 23, 16_000)
