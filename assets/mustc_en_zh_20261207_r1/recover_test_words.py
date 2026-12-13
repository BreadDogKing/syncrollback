"""Join saved Kaldi phone times to MFA dictionary pronunciations."""

import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path


def recover(tokens, phones, pronunciations, silence, unknown):
    @lru_cache(maxsize=None)
    def match(word_index, phone_index):
        if word_index == len(tokens):
            tail = phones[phone_index:]
            return ((),) if all(item[2] == silence for item in tail) else ()
        matches = set()
        token = tokens[word_index]
        options = pronunciations.get(token, pronunciations[unknown])
        while phone_index < len(phones):
            for option in options:
                stop = phone_index + len(option)
                if tuple(item[2] for item in phones[phone_index:stop]) != option:
                    continue
                start_ms, end_ms = phones[phone_index][0], phones[stop - 1][1]
                for following in match(word_index + 1, stop):
                    matches.add(((start_ms, end_ms),) + following)
                    if len(matches) > 1:
                        return tuple(matches)
            if phones[phone_index][2] != silence:
                break
            phone_index += 1
        return tuple(matches)

    return match(0, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('bundle', type=Path)
    args = parser.parse_args()
    database = args.work / 'runtime_json_r2/corpus_pretrained_aligner/corpus_pretrained_aligner.db'
    pronunciations = defaultdict(set)
    with sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True) as connection:
        silence, unknown = connection.execute(
            'select optional_silence_phone, oov_word from dictionary'
        ).fetchone()
        phone_names = dict(connection.execute('select mapping_id, phone from phone'))
        for word, pronunciation in connection.execute(
            'select w.word, p.pronunciation from pronunciation p join word w on w.id=p.word_id'
        ):
            if pronunciation:
                pronunciations[word].add(tuple(pronunciation.split()))
        utterances = {
            row[1]: (row[0], row[2].split(), row[3], row[4])
            for row in connection.execute(
                'select u.id, f.name, u.normalized_text, u.ignored, u.duration '
                'from utterance u join file f on f.id=u.file_id'
            )
        }
    phone_ctm = defaultdict(list)
    for path in sorted((args.work / 'phone_ctm_r3').glob('*.ctm')):
        for line in path.read_text().splitlines():
            key, channel, start, duration, phone_id = line.split()
            utterance = int(key.rsplit('-', 1)[1])
            start_ms = round(float(start) * 1000)
            duration_ms = round(float(duration) * 1000)
            assert channel == '1' and duration_ms > 0
            previous = phone_ctm[utterance]
            assert not previous or previous[-1][1] <= start_ms, (key, start_ms)
            previous.append((start_ms, start_ms + duration_ms, phone_names[int(phone_id)]))
    reason_counts = Counter()
    excluded = []
    used_ctms = set()
    rows = []
    nonspeech_pattern = re.compile(r'\s*(?:\([^()]+\)|\[[^\[\]]+\])\s*')
    for raw in (args.work / 'test_base.jsonl').read_text().splitlines():
        record = json.loads(raw)
        utterance, tokens, ignored, duration = utterances[record['id']]
        assert abs(record['duration_sec'] - duration) < 0.00001
        assert tokens and utterance not in used_ctms
        used_ctms.add(utterance)
        duration_ms = round(duration * 1000)
        words = []
        if nonspeech_pattern.fullmatch(record['source_text']):
            reason = 'non_speech_annotation'
        elif ignored:
            reason = 'ignored_by_mfa'
        elif utterance not in phone_ctm:
            reason = 'missing_phone_alignment'
        else:
            results = recover(tokens, phone_ctm[utterance], pronunciations, silence, unknown)
            if len(results) != 1:
                reason = 'ambiguous_pronunciation' if results else 'unmatched_phones'
            else:
                reason = 'aligned'
                last = 0
                for token, (begin, end) in zip(tokens, results[0]):
                    end = min(end, duration_ms)
                    assert 0 <= last <= begin < end <= duration_ms, (record['id'], token, begin, end)
                    last = end
                    if token in {'<eps>', '<sil>', 'sil'} or nonspeech_pattern.fullmatch(token):
                        continue
                    if token.startswith("'") and len(token) > 1 and words:
                        words[-1]['word'] += token
                        words[-1]['end'] = end / 1000
                    elif token:
                        words.append(dict(word=token, start=begin / 1000, end=end / 1000))
                if not words:
                    reason = 'no_lexical_intervals'
        reason_counts[reason] += 1
        if reason != 'aligned':
            excluded.append(dict(id=record['id'], reason=reason, duration_sec=duration))
        record['words'] = words
        record['word_alignment_status'] = reason
        rows.append(record)

    assert len(rows) == len(utterances) == len(used_ctms) == 2841
    assert set(phone_ctm) <= used_ctms
    summary = dict(utterances=len(rows), talks=len({row['wav_path'] for row in rows}),
                   phone_alignment_utterances=len(phone_ctm), status=dict(reason_counts),
                   words=sum(len(row['words']) for row in rows), excluded=excluded)
    with (args.bundle / 'test_en_zh.jsonl').open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    with (args.bundle / 'test_en_zh.alignment.json').open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print({key: value for key, value in summary.items() if key != 'excluded'})


if __name__ == '__main__':
    main()
