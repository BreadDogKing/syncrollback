import ast
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import soundfile
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
MUSTC = Path.home() / 'data-set/Must-C/en-zh'
ACL60 = Path.home() / 'data-set/ACL60_mustc_en-zh_20261202_r1/en-zh'
TOKENIZER = Path.home() / 'models/Qwen3-8B/tokenizer.json'
INPUTS = {
    'mustc_dev': MUSTC / 'dev.tsv',
    'mustc_tst_common': MUSTC / 'tst-COMMON.tsv',
    'acl60_dev': ACL60 / 'dev.tsv',
    'acl60_eval': ACL60 / 'tst-COMMON.tsv',
    'old_sanity_holdout35': ROOT / 'runs/en_zh_acoustic_gate_20261209_r1/combined_35.jsonl',
    'pilot200': ROOT / 'runs/stage1_pilot_manifest_20261209_r2/pilot_200.jsonl',
    'pilot_holdout20': ROOT / 'runs/stage1_pilot_manifest_20261209_r2/protocol_holdout_20.jsonl',
    'old_sft_train': ROOT / 'runs/en_zh_multiturn_sft_targets_20261209_r1/train.jsonl',
}
FILES = {
    'train': MUSTC / 'train_comet_high_v3_mfa_word_chunk_traj_30_cache.tsv',
    'dev': MUSTC / 'dev_comet_high_v2_mfa_word_chunk_traj_30.tsv',
}
PATTERNS = {
    'cjk_internal_ascii_whitespace': re.compile(r'[\u3400-\u9fff] +[\u3400-\u9fff]'),
    'stage_cue': re.compile(r'[（(【\[](laughter|applause|music|cheers|笑声|掌声|音乐|鼓掌)[）)】\]]', re.I),
    'literal_escaped_quote': re.compile(r'\\"'),
    'possible_speaker_prefix': re.compile(r'^[a-zA-Z][a-zA-Z. -]{0,30}(?:: |：)|^[\u3400-\u9fff·]{1,6}：'),
}


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as reader:
        for block in iter(lambda: reader.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def provenance(path):
    return {'path': str(path), 'sha256': sha(path)}


def records(path):
    with path.open(encoding='utf-8', newline='') as reader:
        if path.suffix == '.jsonl':
            yield from map(json.loads, reader)
        else:
            yield from csv.DictReader(reader, delimiter='\t', quotechar=None,
                                      doublequote=False, quoting=csv.QUOTE_NONE)


def interval(row):
    if 'audio' in row:
        wav, start, length = row['audio'].rsplit(':', 2)
        return wav, int(start), int(length)
    return (row['wav_path'], round(float(row['offset_sec']) * 16000),
            round(float(row['duration_sec']) * 16000))


def make_index(path):
    talks = defaultdict(list)
    for row in records(path):
        wav, start, length = interval(row)
        talks[Path(wav).stem].append((start, start + length, row['id']))
    if not talks:
        raise ValueError(f'Empty overlap input: {path}')
    return talks


@lru_cache(None)
def wav_info(path):
    try:
        info = soundfile.info(path)
    except (OSError, RuntimeError):
        return None
    return info.samplerate, info.frames, info.channels


def no_space(text):
    return ''.join(text.split())


def audit(path, indices, tokenizer):
    counts = Counter()
    examples = defaultdict(list)
    hist = {name: Counter() for name in ('round_count', 'tail_samples', 'length_delta_960ms',
                                        'length_delta_1000ms', 'nonfinal_tokens', 'final_tokens',
                                        'channels', 'start_mod_15360')}
    overlaps = {key: Counter() for key in indices}
    overlap_talks = defaultdict(set)
    overlap_ids = defaultdict(set)
    ids, intervals, wav_paths, talks = set(), set(), set(), set()
    token_batches = {name: [] for name in ('nonfinal_tokens', 'final_tokens')}
    control_ids = {int(key) for key, value in tokenizer.get_added_tokens_decoder().items() if value.special}

    def flag(name, uid):
        counts[name] += 1
        if len(examples[name]) < 8:
            examples[name].append(uid)

    def flush_tokens():
        for name, texts in token_batches.items():
            for result in tokenizer.encode_batch(texts, add_special_tokens=False):
                hist[name][len(result.ids)] += 1
                counts['control_tokens_in_targets'] += sum(token in control_ids for token in result.ids)
            texts.clear()

    for row in records(path):
        counts['rows'] += 1
        uid = row['id']
        if uid in ids:
            flag('duplicate_id', uid)
        ids.add(uid)
        if None in row or any(value is None for value in row.values()):
            flag('bad_columns', uid)
            continue
        try:
            wav, start, length = interval(row)
            chunks = ast.literal_eval(row['trajectory'])
            asr = ast.literal_eval(row['asr_trajectory'])
            n_frames = int(row['n_frames'])
            if any(not isinstance(turns, list) or not turns or not all(isinstance(text, str) for text in turns)
                   for turns in (chunks, asr)):
                raise ValueError('invalid target list')
        except (SyntaxError, TypeError, ValueError):
            flag('bad_audio_descriptor_or_list', uid)
            continue
        if length != n_frames:
            flag('n_frames_disagrees', uid)
        if (row['src_lang'], row['tgt_lang']) != ('en', 'zh'):
            flag('wrong_language', uid)
        wav_paths.add(wav)
        talk = Path(wav).stem
        talks.add(talk)
        span = (talk, start, length)
        if span in intervals:
            flag('duplicate_talk_interval', uid)
        intervals.add(span)
        info = wav_info(wav)
        if info is None:
            flag('wav_header_unreadable', uid)
        else:
            rate, wav_frames, channels = info
            hist['channels'][channels] += 1
            if rate != 16000:
                flag('not_16k', uid)
            if start < 0 or length <= 0 or start + length > wav_frames:
                flag('wav_interval_out_of_range', uid)
        nonempty = [bool(text.strip()) for text in chunks]
        hist['round_count'][len(chunks)] += 1
        hist['tail_samples'][length - (len(chunks) - 1) * 15360] += 1
        hist['length_delta_960ms'][len(chunks) - ((length + 15359) // 15360)] += 1
        hist['length_delta_1000ms'][len(chunks) - ((length + 15999) // 16000)] += 1
        hist['start_mod_15360'][start % 15360] += 1
        if len(chunks) != len(asr):
            flag('asr_round_count_mismatch', uid)
        if ''.join(chunks) != row['tgt_text']:
            flag('target_concat_nonexact', uid)
        if no_space(''.join(chunks)) != no_space(row['tgt_text']):
            flag('target_concat_mismatch_ignoring_whitespace', uid)
        if no_space(''.join(asr)) != no_space(row['asr_text']):
            flag('asr_concat_mismatch_ignoring_whitespace', uid)
        if no_space(row['asr_text']) != no_space(row['src_text']):
            flag('asr_text_differs_from_source_ignoring_whitespace', uid)
        if not any(nonempty):
            flag('all_empty', uid)
        if nonempty[-1] and not any(nonempty[:-1]) and len(chunks) > 1:
            flag('multi_round_final_only_write', uid)
        if not nonempty[-1]:
            flag('final_empty', uid)
        if not nonempty[0]:
            flag('first_empty', uid)
        counts['rounds'] += len(chunks)
        counts['nonfinal_rounds'] += len(chunks) - 1
        counts['nonfinal_empty'] += nonempty[:-1].count(False)
        counts['multi_round_rows'] += len(chunks) > 1
        counts['nonempty_target_in_empty_asr_round'] += sum(not source.strip() and target
                                                          for source, target in zip(asr, nonempty))
        for name, pattern in PATTERNS.items():
            if pattern.search(row['tgt_text']) or (name != 'cjk_internal_ascii_whitespace' and pattern.search(row['src_text'])):
                flag(name, uid)
        for name, index in indices.items():
            if talk not in index:
                continue
            overlap_talks[name].add(talk)
            overlaps[name]['rows_from_same_talk'] += 1
            touched = [(left, right, other_id) for left, right, other_id in index[talk]
                       if start < right and left < start + length]
            if touched:
                overlaps[name]['intersecting_rows'] += 1
                overlap_ids[name].update(other_id for _, _, other_id in touched)
                overlaps[name]['exact_interval_rows'] += any(start == left and start + length == right
                                                            for left, right, _ in touched)
        token_batches['nonfinal_tokens'].extend(chunks[:-1])
        token_batches['final_tokens'].append(chunks[-1])
        if len(token_batches['final_tokens']) >= 512:
            flush_tokens()
        if counts['rows'] % 25000 == 0:
            print(f'{path.name}: {counts["rows"]} records scanned', flush=True)
    flush_tokens()
    for kind in ('nonfinal_tokens', 'final_tokens'):
        for cap in (48, 100):
            counts[f'{kind}_ge_{cap}'] = sum(count for length, count in hist[kind].items() if length >= cap)
        counts[f'{kind}_total'] = sum(length * count for length, count in hist[kind].items())
        counts[f'{kind}_max'] = max(hist[kind], default=0)
    result = {**provenance(path), 'counts': counts, 'histograms': hist, 'talks': len(talks),
              'wav_paths': len(wav_paths), 'examples': examples,
              'overlap': {name: {**entry, 'talks': sorted(overlap_talks[name]),
                                 'touched_other_rows': len(overlap_ids[name])}
                          for name, entry in overlaps.items()}}
    print(path.name, dict(counts), flush=True)
    print('overlap:', {name: (len(entry['talks']), entry.get('intersecting_rows', 0), entry['touched_other_rows'])
                       for name, entry in result['overlap'].items()}, flush=True)
    return result, talks


def main():
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    indices = {name: make_index(path) for name, path in INPUTS.items()}
    datasets, talks = {}, {}
    for split, path in FILES.items():
        datasets[split], talks[split] = audit(path, indices, tokenizer)
    result = {'datasets': datasets, 'tokenizer': provenance(TOKENIZER),
              'overlap_inputs': {name: {**provenance(path), 'talks': len(indices[name]),
                                       'rows': sum(map(len, indices[name].values()))}
                                 for name, path in INPUTS.items()},
              'train_dev_shared_talks': sorted(talks['train'] & talks['dev'])}
    with (OUT / 'audit.json').open('x', encoding='utf-8') as writer:
        json.dump(result, writer, indent=2, ensure_ascii=False, allow_nan=False)
        writer.write('\n')


if __name__ == '__main__':
    main()
