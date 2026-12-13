"""Freeze and audit the approved En→Zh 960 ms v2 data, without opening confirm50."""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import re
import wave
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path

from stage01.prepare_pilot_960ms import CHUNK, DATA, INVENTORY, RATE, TRAIN, jsonl, sha, tsv


OUT = Path(__file__).resolve().parent
INTERMEDIATE = DATA / 'intermediate/deepseek_v41_flash_comet_qe_20260922'
SIDECAR = INTERMEDIATE / f'{TRAIN.stem}.audit.jsonl'
SENTENCES = INTERMEDIATE / 'train_comet_high_v3.tsv'
NATIVE_YAML = DATA / 'train/train.yaml'
NATIVE_ZH = DATA / 'train/train.zh'
TOKENIZER = DATA.parents[2] / 'models/Qwen3-8B/tokenizer.json'
MFA_ROOTS = (DATA / 'data/train/mfa/textgrids',
             INTERMEDIATE / 'train_mfa_textgrids_overlay_20260924/textgrids')
WAV_ROOT = DATA / 'data/train/wav'
LOCK = OUT / 'confirm50_lock.json'
EXCLUDES = OUT / 'PRIVATE_train_exclude_talks.txt'
DEV_INVENTORY = INVENTORY / 'dev_from_train_inventory.jsonl'
TRAIN_INVENTORY = INVENTORY / 'train_inventory.jsonl'
SKIP_ID_FILES = (
    OUT.parent / 'en_zh_trajectory_audit_20261210_r2/train_wav_out_of_range.tsv',
    OUT.parent / 'en_zh_anchor_screen_20261210_r1/confirmed_early_window_ids.txt',
)
PRIOR_REPLAY = OUT.parent / 'en_zh_960ms_preflight_20261210_r1/release_audit.json'
CAP = 48
QUOTAS = {'normal': 5800, 'short': 2200, 'smoke': 32}
MANIFEST_KEYS = {'id', 'wav_path', 'offset_sec', 'duration_sec', 'source_text', 'target_text', 'turns', 'natural_end'}
OUTPUTS = ('train.jsonl', 'smoke.jsonl', 'data_provenance.jsonl.gz', 'data_audit.json')
UNSUPPORTED_ESCAPE = re.compile(r'\\(?:[nrt]|u[0-9a-fA-F]{4})|[\t\r\n]')
QUOTE_ESCAPE = re.compile(r'''\\["'“”‘’]''')
CONTROL = re.compile(r'\[END_OF_SPEECH\]|<\|[^\r\n<>]*\|>')
HAN = r'[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]'
HAN_SPACE = re.compile(rf'(?<={HAN}) (?={HAN})')
QUOTES = {'"': '"“”', '“': '“', '”': '”', "'": "'‘’", '‘': '‘', '’': '’'}
NATIVE_LINE = re.compile(r'^- \{duration: ([\d.]+), offset: ([\d.]+), .*wav: (ted_\d+\.wav)\}\s*$')
OWNER_FIELD = re.compile(rb'"owner_audio":"([^"\\]+)"')
PINNED = {
    LOCK: 'cd6c05c26d4fb0214a781c3e9d5d001578cb6aae2988b46ea4c55883a1e8f375',
    SIDECAR: '19e6ae94bc6a13cb6e10f07a872a6c9c13b5c8bc8d9a9a8b2a6bfb0771166a3c',
    SENTENCES: '0b49df78995059c5b4aa894f2218371be54f44e2e95bff819f6e4f04bc79a1ec',
    NATIVE_YAML: '3cf488514d831623e414f6820a0481fce9fc1df89e1be8803eb338d9424f3c2d',
    NATIVE_ZH: 'be4a4913a6294cb48c0466609347c994a3e6843cd085cf8643c69695b76a9886',
    TOKENIZER: 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
}


class Rejected(ValueError):
    """An owner lacks evidence for the unchanged-release training contract."""


def require(condition, reason):
    if not condition:
        raise Rejected(reason)


@dataclass(frozen=True)
class Native:
    line: int
    start: int
    end: int
    reference: str
    next_start: int | None


def span(audio):
    wav, offset, size = audio.rsplit(':', 2)
    return wav, int(offset), int(size)


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def rank(namespace, value):
    return hash_bytes(f'syncrollback-sft-v2-r1:{namespace}:{value}'.encode())


def short_tail_frames(tail):
    frames = round(tail / 320)
    return frames if 0 < tail < CHUNK and 0 < frames < 48 else None


def unwrap_tsv_quotes(text):
    if not (len(text) >= 2 and text[0] == text[-1] == '"'):
        return None
    indices = []
    index = 1
    while index < len(text) - 1:
        indices.append(index)
        if text[index] == '"':
            if index + 1 >= len(text) - 1 or text[index + 1] != '"':
                return None
            index += 1
        index += 1
    return indices


def clean_sentence(text, turns, reference):
    """Map retained characters back to their original index, never to a new turn."""
    require(len(text) == len(turns), 'target_character_coverage')
    require(not UNSUPPORTED_ESCAPE.search(text), 'unsupported_escape')
    escaped = bool(QUOTE_ESCAPE.search(text))
    spaces = {match.start() for match in HAN_SPACE.finditer(text)}
    if not escaped and (not spaces or text == reference):
        return list(zip(turns, text)), []
    maps = [list(range(len(text)))]
    if escaped and (unwrapped := unwrap_tsv_quotes(text)) is not None:
        maps.append(unwrapped)
    matched = []
    for indices in maps:
        selected = {}
        edit_kinds = {index: 'tsv_quote_framing' for index in sorted(set(range(len(text))) - set(indices))}
        cursor = 0
        ref_index = 0
        while cursor < len(indices):
            index = indices[cursor]
            char = text[index]
            expected = reference[ref_index:ref_index + 1]
            if (escaped and char == '\\' and cursor + 1 < len(indices)
                    and text[indices[cursor + 1]] in QUOTES):
                quote_index = indices[cursor + 1]
                if not expected or expected not in QUOTES[text[quote_index]]:
                    break
                edit_kinds[index] = 'literal_quote_escape'
                if text[quote_index] != expected:
                    edit_kinds[quote_index] = 'reference_quote_glyph'
                selected[quote_index] = expected
                cursor += 2
                ref_index += 1
                continue
            if char == expected:
                selected[index] = char
                ref_index += 1
            elif index in spaces:
                edit_kinds[index] = 'han_line_fold'
            else:
                break
            cursor += 1
        if cursor == len(indices) and ref_index == len(reference):
            matched.append((selected, edit_kinds))
    require(len(matched) == 1, 'unmatched_or_ambiguous_original_reference')
    selected, edit_kinds = matched[0]
    edits = [dict(index=index, turn=turns[index], before=text[index], after=selected.get(index, ''), kind=kind)
             for index, kind in sorted(edit_kinds.items())]
    return [(turns[index], value) for index, value in selected.items()], edits


def normalize_word(word):
    return re.sub(r'[^\w]+', '', word.casefold())


TIER = re.compile(r'^\s*item \[\d+\]:[^\S\n]*$', re.M)
INTERVAL = re.compile(r'^\s*intervals \[(\d+)\]:\s*xmin\s*=\s*(\S+)\s*xmax\s*=\s*(\S+)'
                      r'\s*text\s*=\s*"((?:[^"\n]|"")*)"[ \t]*$', re.M)


def grid_sample(value):
    return Decimal(value) * RATE


def read_word_intervals(text, words, offset, size):
    header, *tiers = TIER.split(text)
    selected = [tier for tier in tiers if re.search(r'^\s*name\s*=\s*"words"\s*$', tier, re.M)]
    require(len(selected) == 1, 'mfa_word_tier')
    tier, = selected
    require(bool(re.search(r'^\s*class\s*=\s*"IntervalTier"\s*$', tier, re.M)), 'mfa_word_tier')
    for section in (header, tier):
        bounds = [re.search(rf'^\s*{name}\s*=\s*(\S+)', section, re.M) for name in ('xmin', 'xmax')]
        require(all(bounds), 'mfa_duration')
        lower, upper = (grid_sample(bound[1]) for bound in bounds)
        require(lower == 0 and abs(upper - size) <= Decimal('1.01'), 'mfa_duration')
    count = re.search(r'^\s*intervals:\s*size\s*=\s*(\d+)\s*$', tier, re.M)
    intervals = INTERVAL.findall(tier)
    require(count is not None and len(intervals) == int(count[1])
            and len(re.findall(r'intervals \[\d+\]:', tier)) == len(intervals), 'mfa_interval_coverage')
    cursor = Decimal(0)
    actual_words, endpoints = [], []
    for index, (ordinal, left, right, label) in enumerate(intervals, 1):
        lower, upper = grid_sample(left), grid_sample(right)
        require(int(ordinal) == index and abs(lower - cursor) <= Decimal('0.01') and upper > lower
                and lower >= 0 and upper <= size + Decimal('1.01'), 'mfa_interval_geometry')
        if label.strip():
            actual_words.append(normalize_word(label))
            endpoints.append(offset + round(upper))
        cursor = upper
    require(abs(cursor - size) <= Decimal('1.01'), 'mfa_duration')
    require(bool(actual_words) and all(actual_words)
            and actual_words == [normalize_word(word) for word in words], 'mfa_words')
    return endpoints


def mfa_times(uid, words, start, size):
    for root in MFA_ROOTS:
        path = root / f'{uid}.TextGrid'
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            continue
        ends = read_word_intervals(data.decode('utf-8'), words, start, size)
        return str(path), hash_bytes(data), ends
    raise Rejected('mfa_missing')


def slot_at(endpoint, start):
    return (endpoint - start - 1) // CHUNK


def labels(row, field, num_turns):
    values = ast.literal_eval(row[field])
    require(isinstance(values, list) and len(values) == num_turns
            and all(isinstance(value, str) for value in values), f'{field}_shape')
    return values


def replay_owner(window, group, segment, independent):
    wav, start, size = span(window['audio'])
    require(start >= 0 and start % CHUNK == 0 and size == int(window['n_frames'])
            and size % CHUNK == 0 and 1 <= size // CHUNK <= 30
            and (window['src_lang'], window['tgt_lang']) == ('en', 'zh'), 'owner_geometry')
    turns = size // CHUNK
    expected_targets = labels(window, 'trajectory', turns)
    expected_source = labels(window, 'asr_trajectory', turns)
    target_replay = [[] for _ in range(turns)]
    source_replay = [[] for _ in range(turns)]
    cleaned_replay = [[] for _ in range(turns)]
    target_full, clean_full, source_sentences = [], [], []
    native_sentences = []
    require(bool(group), 'owner_missing')
    ordered = sorted(group, key=lambda item: (span(item[0]['audio'])[1], item[1]['index']))
    require(len({sentence['id'] for sentence, _, _ in ordered}) == len(ordered), 'duplicate_sentence')
    for sentence, evidence, native in ordered:
        uid = sentence['id']
        raw_wav, offset, length = span(sentence['audio'])
        end = offset + length
        require(native is not None and (native.start, native.end) == (offset, end), 'native_sentence_join')
        require(raw_wav == wav and start <= offset < end <= start + size and length == int(sentence['n_frames'])
                and (sentence['src_lang'], sentence['tgt_lang']) == ('en', 'zh'), 'sentence_geometry')
        aligned_start, aligned_end = offset // CHUNK * CHUNK, (end + CHUNK - 1) // CHUNK * CHUNK
        require(evidence['status'] == 'accepted' and evidence['id'] == uid and evidence['owner_audio'] == window['audio']
                and evidence['owner_window_id'] == window['id'] and evidence['owner_window_slots'] == turns
                and evidence['aligned_start'] == aligned_start and evidence['aligned_end'] == aligned_end
                and evidence['aligned_span_chunks'] == evidence['trajectory_slots'] == (aligned_end - aligned_start) // CHUNK,
                'sidecar_ownership')
        raw_target = sentence['tgt_text']
        original_source = sentence['src_text'].replace('(Laughing)', '(Laughter)')
        words = original_source.split()
        entries = evidence['source_word_chunks']
        require(bool(words) and words == [entry['word'] for entry in entries], 'source_words')
        path, grid_hash, endpoints = independent(uid, words, offset, length)
        require(len(endpoints) == len(words), 'mfa_words')
        require(all(offset < anchor <= end for anchor in endpoints)
                and all(left < right for left, right in zip(endpoints, endpoints[1:])), 'mfa_endpoint_geometry')
        require(endpoints == [entry['end_frame'] for entry in entries], 'mfa_endpoint_mismatch')
        source_sentences.append(original_source)
        source_slots = [slot_at(anchor, start) for anchor in endpoints]
        for index, (word, anchor, slot, entry) in enumerate(zip(words, endpoints, source_slots, entries)):
            require(0 <= slot < turns and index == entry['word_index'] and slot == entry['owner_chunk']
                    and slot_at(anchor, 0) == entry['absolute_chunk']
                    and slot_at(anchor, aligned_start) == entry['chunk_index'], 'sidecar_source_slot')
            source_replay[slot].append(dict(sentence_id=uid, word=word, word_index=index, end_abs=anchor))
        pieces = list(segment(raw_target))
        require(''.join(pieces) == raw_target, 'target_segmentation')
        links = evidence['alignment']
        require(len(links) == len(pieces), 'target_link_count')
        previous = -1
        char_turns = []
        char_start = 0
        for piece_index, (piece, (target_index, source_index)) in enumerate(zip(pieces, links)):
            require(piece_index == target_index and type(source_index) is int
                    and 0 <= source_index < len(words) and previous <= source_index, 'target_link')
            previous = source_index
            slot = source_slots[source_index]
            target_replay[slot].append(dict(sentence_id=uid, piece_index=piece_index, raw_piece=piece,
                                            char_start=char_start, char_end=char_start + len(piece),
                                            word_index=source_index, end_abs=endpoints[source_index]))
            char_turns.extend([slot] * len(piece))
            char_start += len(piece)
        cleaned, edits = clean_sentence(raw_target, char_turns, native.reference)
        for slot, char in cleaned:
            cleaned_replay[slot].append(char)
        target_full.append(raw_target)
        cleaned_sentence = ''.join(char for _, char in cleaned)
        clean_full.append(cleaned_sentence)
        native_sentences.append(dict(id=uid, sidecar_index=evidence['index'], audio=sentence['audio'],
                                     start_abs=offset, end_abs=end, native_reference_line=native.line,
                                     native_next_start_abs=native.next_start, mfa_path=path, mfa_sha256=grid_hash,
                                     raw_target=raw_target, cleaned_target=cleaned_sentence, edits=edits,
                                     original_reference=native.reference if edits else None))
    raw_targets = [''.join(anchor['raw_piece'] for anchor in anchors) for anchors in target_replay]
    raw_sources = [' '.join(anchor['word'] for anchor in anchors) for anchors in source_replay]
    cleaned_targets = [''.join(chars) for chars in cleaned_replay]
    require(raw_targets == expected_targets and ''.join(raw_targets) == ''.join(target_full) == window['tgt_text'],
            'target_replay')
    require(raw_sources == expected_source and ' '.join(text for text in raw_sources if text) == window['asr_text'],
            'source_replay')
    require(' '.join(source_sentences) == window['src_text'], 'source_full')
    require(''.join(cleaned_targets) == ''.join(clean_full) and ''.join(clean_full).strip(), 'clean_target_replay')
    require(not CONTROL.search(''.join(clean_full)), 'control_marker')
    return dict(window=window, wav=wav, start=start, size=size, source_replay=source_replay,
                target_replay=target_replay, raw_targets=raw_targets, cleaned_targets=cleaned_targets,
                sentences=native_sentences)


def make_variant(replayed, *, short):
    window, start, size = (replayed[name] for name in ('window', 'start', 'size'))
    original_end = start + size
    last_start = original_end - CHUNK
    sentences = replayed['sentences']
    last = max(sentences, key=lambda row: row['native_reference_line'])
    native_end = last['end_abs']
    last_source = max((entry for turn in replayed['source_replay'] for entry in turn), key=lambda entry: entry['end_abs'])
    natural = (last_start < native_end <= original_end
               and all(sent['end_abs'] <= native_end for sent in sentences)
               and last_source['end_abs'] <= native_end and last_source['sentence_id'] == last['id']
               and (last['native_next_start_abs'] is None or last['native_next_start_abs'] >= native_end))
    frames = short_tail_frames(native_end - last_start) if natural else None
    if short:
        require(natural, 'unproven_natural_end')
        require(frames is not None, 'not_reduced_whisper_slot')
    end = native_end if short else original_end
    natural_end = bool(natural and end == native_end)
    record = dict(id=window['id'], wav_path=replayed['wav'], offset_sec=start / RATE,
                  duration_sec=(end - start) / RATE, source_text=window['src_text'],
                  target_text=''.join(replayed['cleaned_targets']), natural_end=natural_end, turns=[])
    provenance = dict(id=window['id'], owner_audio=window['audio'], owner_id=window['id'],
                      kind='short' if short else 'normal', original_start_abs=start, original_end_abs=original_end,
                      actual_end_abs=end, final_frames=round((end - last_start) / 320),
                      endpoint_reason=('native_sentence_end_no_following_source' if natural_end else 'unmarked_owner_grid_end'),
                      native_last_sentence_id=last['id'], native_last_sentence_end_abs=native_end,
                      native_endpoint_source='original_sentence_tsv_and_native_mustc_yaml',
                      last_source_anchor=last_source, sentences=sentences, turns=[])
    for index, cleaned in enumerate(replayed['cleaned_targets']):
        left, original_right = start + index * CHUNK, start + (index + 1) * CHUNK
        final = original_right == original_end
        right = end if final else original_right
        source, target = (replayed[key][index] for key in ('source_replay', 'target_replay'))
        require(left < right and all(left < entry['end_abs'] <= right for entry in source + target), 'release_anchor_out_of_turn')
        record['turns'].append(dict(turn_index=index, end_sample=right - start, is_final_turn=final, target_text=cleaned))
        provenance['turns'].append(dict(turn_index=index, start_abs=left, end_abs=right, original_end_abs=original_right,
                                        raw_target=replayed['raw_targets'][index], cleaned_target=cleaned,
                                        source_anchors=source, target_anchors=target))
    return record, provenance


def verified_inputs():
    require(sha(LOCK) == PINNED[LOCK], 'confirm50_lock_drift')
    lock = json.loads(LOCK.read_bytes())
    expected = {**PINNED, EXCLUDES: lock['train_exclusion_sha256']}
    expected.update({path: lock['inputs_sha256'][str(path)] for path in (TRAIN, TRAIN_INVENTORY, DEV_INVENTORY)})
    measured = {str(path): sha(path) for path in expected}
    require(all(measured[str(path)] == digest for path, digest in expected.items()), 'input_hash_drift')
    lines = EXCLUDES.read_text(encoding='utf-8').splitlines()
    blocked = set(lines)
    require(len(lines) == len(blocked) == 310 == lock['train_exclusion_counts_by_input']['union']
            and all(re.fullmatch(r'ted_\d+', talk) for talk in blocked), 'frozen_talk_exclusions')
    dev_talks = {Path(span(row['audio'])[0]).stem for row in jsonl(DEV_INVENTORY)}
    require(len(dev_talks) == lock['train_exclusion_counts_by_input']['dev_from_train_inventory']
            and dev_talks <= blocked and lock['n'] == lock['distinct_talks'] == 50, 'frozen_confirm_subset')
    return blocked, dev_talks, lock, measured


def native_rows(wanted):
    """Join the original parallel references by original WAV and exact sample interval."""
    grouped = defaultdict(list)
    with NATIVE_YAML.open(encoding='utf-8') as yaml, NATIVE_ZH.open(encoding='utf-8') as refs:
        for index, (line, reference) in enumerate(zip_longest(yaml, refs), 1):
            match = NATIVE_LINE.fullmatch(line or '')
            require(match is not None and reference is not None, 'native_parallel_format')
            duration, offset, wav = match.groups()
            start = round(grid_sample(offset))
            end = start + round(grid_sample(duration))
            grouped[wav].append((start, end, index, reference.rstrip('\r\n')))
    result = {}
    duplicate = set()
    for wav, rows in grouped.items():
        ordered = sorted(rows)
        for position, (start, end, index, reference) in enumerate(ordered):
            key = wav, start, end
            if key not in wanted:
                continue
            if key in result:
                duplicate.add(key)
            next_start = ordered[position + 1][0] if position + 1 < len(ordered) else None
            result[key] = Native(index, start, end, reference, next_start)
    return {key: value for key, value in result.items() if key not in duplicate}


def native_key(audio):
    wav, start, size = span(audio)
    return Path(wav).name, start, start + size


def known_exclusions():
    return ({row['id'] for row in tsv(SKIP_ID_FILES[0])}
            | set(SKIP_ID_FILES[1].read_text(encoding='utf-8').splitlines())
            | {row['id'] for row in json.loads(PRIOR_REPLAY.read_bytes())['train']['windows']})


def candidate_rows(blocked, limit, counts):
    prior = {row['id']: row['audio'] for row in jsonl(TRAIN_INVENTORY) if row['timestamp_status'] == 'exact'}
    excluded = known_exclusions()
    ranked = []
    owner_ids, owner_audio = set(), set()
    for row in tsv(TRAIN):
        wav, start, size = span(row['audio'])
        talk = Path(wav).stem
        counts['trajectory_rows_total'] += 1
        require(row['id'] not in owner_ids and row['audio'] not in owner_audio, 'duplicate_source_owner')
        owner_ids.add(row['id'])
        owner_audio.add(row['audio'])
        if talk in blocked:
            counts['trajectory_rows_excluded_talk'] += 1
            continue
        partition = hash_bytes(f'syncrollback:20261210:r1:talk_partition:{talk}'.encode())
        if int(partition[:8], 16) % 10 == 0 or row['id'] in excluded:
            counts['trajectory_rows_other_existing_exclusions'] += 1
            continue
        ranked.append((prior.get(row['id']) != row['audio'], rank('candidates', row['audio']), row))
    ranked.sort(key=lambda entry: entry[:2])
    counts['eligible_before_candidate_cap'] = len(ranked)
    counts['inventory_candidates'] = min(limit, len(ranked))
    return ranked[:limit]


def link_sentences(candidates):
    owners = {row['audio'].encode() for _, _, row in candidates}
    by_owner = defaultdict(list)
    by_id = {}
    with SIDECAR.open('rb') as sidecar:
        for line in sidecar:
            match = OWNER_FIELD.search(line)
            if match is None or match[1] not in owners:
                continue
            entry = json.loads(line)
            uid = entry['id']
            require(uid not in by_id and entry['status'] == 'accepted', 'duplicate_or_invalid_sentence_ownership')
            by_id[uid] = entry['owner_audio']
            by_owner[entry['owner_audio']].append((uid, line))
    originals = {}
    for row in tsv(SENTENCES):
        if row['id'] in by_id:
            require(row['id'] not in originals, 'duplicate_original_sentence')
            originals[row['id']] = row
    require(by_id.keys() == originals.keys(), 'missing_original_sentences')
    natives = native_rows({native_key(row['audio']) for row in originals.values()})
    return by_owner, originals, natives


@lru_cache(maxsize=None)
def wav_size(wav):
    require(Path(wav).parent == WAV_ROOT and Path(wav).is_absolute(), 'wav_path')
    with wave.open(wav, 'rb') as header:
        require((header.getnchannels(), header.getframerate(), header.getsampwidth(), header.getcomptype())
                == (1, RATE, 2, 'NONE'), 'wav_format')
        return header.getnframes()


def tokenizer():
    from tokenizers import Tokenizer

    with TOKENIZER.open(encoding='utf-8') as stream:
        config = json.load(stream)
    special = {token['id'] for token in config['added_tokens'] if token['special']}
    return Tokenizer.from_file(str(TOKENIZER)), special


def token_counts(record, encoder, special):
    require(not CONTROL.search(record['target_text']), 'control_marker')
    texts = [turn['target_text'] for turn in record['turns']]
    encodings = encoder.encode_batch(texts, add_special_tokens=False)
    require(all(len(value.ids) < CAP and not special.intersection(value.ids) for value in encodings), 'token_budget_or_special')
    return [len(value.ids) for value in encodings]


def segmenter():
    import logging

    import jieba

    jieba.setLogLevel(logging.WARNING)
    with jieba.dt.get_dict_file() as stream:
        dictionary_sha = hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else sha(Path(stream.name))
    jieba.dt.tmp_dir = str(INVENTORY)
    jieba.dt.cache_file = 'jieba.cache'
    require((INVENTORY / jieba.dt.cache_file).is_file(), 'existing_jieba_cache_missing')
    with (INVENTORY / jieba.dt.cache_file).open('rb') as cached:
        import marshal

        jieba.dt.FREQ, jieba.dt.total = marshal.load(cached)
    jieba.dt.initialized = True
    return jieba.cut, {'jieba_version': jieba.__version__, 'jieba_dictionary_sha256': dictionary_sha,
                       'jieba_cache_sha256': sha(INVENTORY / jieba.dt.cache_file)}


def write_jsonl(stream, value):
    stream.write((json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode())


def prepare(limit):
    from time import monotonic

    began = monotonic()
    require(not any((OUT / name).exists() for name in OUTPUTS), 'refuse_to_overwrite_frozen_outputs')
    print('PREPARE: checking frozen inputs; confirm50 stays unopened', flush=True)
    blocked, _, lock, measured = verified_inputs()
    counts, rejected = Counter(), Counter()
    chosen = candidate_rows(blocked, limit, counts)
    print(f'PREPARE: loading independent evidence for {len(chosen)} owners', flush=True)
    by_owner, originals, natives = link_sentences(chosen)
    segment, segment_meta = segmenter()
    encoder, special = tokenizer()
    train, smoke = [], []
    smoke_talks = set()
    train_counts, smoke_counts = Counter(), Counter()
    for expanded, _, window in chosen:
        counts['candidates_replayed'] += 1
        counts['expanded_candidates_replayed'] += expanded
        try:
            wav, start, size = span(window['audio'])
            require(start + size <= wav_size(wav), 'wav_bounds')
            group = [(originals[uid], json.loads(line), natives.get(native_key(originals[uid]['audio'])))
                     for uid, line in by_owner[window['audio']]]
            replayed = replay_owner(window, group, segment, mfa_times)
            normal = make_variant(replayed, short=False)
            tokens = token_counts(normal[0], encoder, special)
        except Rejected as exc:
            rejected[str(exc)] += 1
            continue
        except (OSError, SyntaxError, ValueError, ArithmeticError, KeyError, IndexError, TypeError) as exc:
            rejected[f'invalid_evidence_{type(exc).__name__}'] += 1
            if rejected[f'invalid_evidence_{type(exc).__name__}'] <= 3:
                print(f'PREPARE: rejected {window["id"]}: {exc}', flush=True)
            continue
        counts['mechanically_valid_owners'] += 1
        counts['expanded_mechanically_valid'] += expanded
        short = None
        try:
            short = make_variant(replayed, short=True)
        except Rejected as exc:
            rejected[f'short_{exc}'] += 1
        else:
            counts['available_short_owners'] += 1
        talk = Path(wav).stem
        usable_smoke = talk not in smoke_talks and len(tokens) > 1 and tokens[-1] > 0 and any(tokens[:-1])
        selected = None
        if usable_smoke and short is not None and smoke_counts['short'] < 16:
            selected, split = short, 'smoke'
        elif usable_smoke and normal[0]['natural_end'] and smoke_counts['normal'] < 16:
            selected, split = normal, 'smoke'
        elif short is not None and train_counts['short'] < QUOTAS['short']:
            selected, split = short, 'train'
        elif train_counts['normal'] < QUOTAS['normal']:
            selected, split = normal, 'train'
        if selected is not None:
            record, evidence = selected
            evidence['split'] = split
            evidence['expanded_inventory'] = expanded
            for turn, count in zip(evidence['turns'], tokens):
                turn['target_tokens'] = count
            if split == 'smoke':
                smoke.append((record, evidence))
                smoke_talks.add(talk)
                smoke_counts[evidence['kind']] += 1
            else:
                train.append((record, evidence))
                train_counts[evidence['kind']] += 1
        if sum(train_counts.values()) + len(smoke) and (sum(train_counts.values()) + len(smoke)) % 1000 == 0 and selected:
            print(f'PREPARE: train={dict(train_counts)} smoke={dict(smoke_counts)} replayed={counts["candidates_replayed"]}', flush=True)
        if train_counts == Counter(normal=QUOTAS['normal'], short=QUOTAS['short']) and len(smoke) == QUOTAS['smoke']:
            break
    print(f'PREPARE: train={dict(train_counts)} smoke={dict(smoke_counts)} rejected={dict(rejected)}', flush=True)
    require(train_counts == Counter(normal=QUOTAS['normal'], short=QUOTAS['short']) and len(smoke) == QUOTAS['smoke'],
            'insufficient_exact_disjoint_owners')
    train.sort(key=lambda pair: rank('train_order', pair[0]['id']))
    smoke.sort(key=lambda pair: (rank('smoke_order', pair[0]['id'])))
    groups = {'train': train, 'smoke': smoke}
    require(all(talk not in blocked for pairs in groups.values() for record, _ in pairs
                for talk in [Path(record['wav_path']).stem]), 'blocked_talk_in_selection')
    require(len({record['id'] for pairs in groups.values() for record, _ in pairs}) == sum(QUOTAS.values()),
            'duplicate_owner_in_selection')
    for split, pairs in groups.items():
        with (OUT / f'{split}.jsonl').open('xb') as stream:
            for record, _ in pairs:
                write_jsonl(stream, record)
    with (OUT / OUTPUTS[2]).open('xb') as stream, gzip.GzipFile(filename='', fileobj=stream, mtime=0) as compressed:
        for pairs in groups.values():
            for _, evidence in pairs:
                write_jsonl(compressed, evidence)
    _, stats = audit_written(blocked, encoder, special)
    report = dict(status='pass', scope='mechanical independent MFA replay; no bilingual quality or NPU validation',
                  inputs_sha256={**measured, **{str(path): sha(path) for path in (*SKIP_ID_FILES, PRIOR_REPLAY, Path(__file__))}},
                  segmentation=segment_meta, selection_counts=counts, rejections=rejected,
                  manifests_sha256={name: sha(OUT / name) for name in OUTPUTS[:3]},
                  overlap_proof=dict(frozen_exclusion_talks=len(blocked), confirmed_subset_size=lock['n'],
                                     confirm50_manifest_sha256_from_lock_only=lock['manifest_sha256'],
                                     confirm50_contents_read=False,
                                     rule='Main verified confirm50 subset of the frozen excluded dev_from_train inventory; output original WAV stems disjoint from all frozen exclusions.'),
                  verification=stats, elapsed_seconds=round(monotonic() - began, 3))
    with (OUT / OUTPUTS[3]).open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(f'PREPARE_PASS {report["manifests_sha256"]}', flush=True)


def written_turns(record, evidence, encoder, special):
    start = evidence['original_start_abs']
    old_end, end = evidence['original_end_abs'], evidence['actual_end_abs']
    wav, offset, size = span(evidence['owner_audio'])
    require(set(record) == MANIFEST_KEYS and type(record['natural_end']) is bool, 'frozen_record_schema')
    require(record['id'] == evidence['id'] == evidence['owner_id'] and record['wav_path'] == wav
            and start == offset == round(record['offset_sec'] * RATE) and old_end == start + size
            and end - start == round(record['duration_sec'] * RATE) and end <= wav_size(wav), 'frozen_geometry')
    schedule = [*range(CHUNK, end - start, CHUNK), end - start]
    require(len(schedule) == size // CHUNK == len(record['turns']) == len(evidence['turns']), 'frozen_turn_count')
    require(evidence['kind'] in {'normal', 'short'} and (end == old_end) == (evidence['kind'] == 'normal'), 'frozen_kind')
    final_frames = round((end - old_end + CHUNK) / 320)
    require(final_frames == evidence['final_frames'] and (final_frames == 48 if end == old_end
            else short_tail_frames(end - old_end + CHUNK) is not None and record['natural_end']), 'frozen_short_tail')
    sentences = {row['id']: row for row in evidence['sentences']}
    require(len(sentences) == len(evidence['sentences']) > 0, 'frozen_sentences')
    final = max(sentences.values(), key=lambda row: row['native_reference_line'])
    require(final['id'] == evidence['native_last_sentence_id'] and final['end_abs'] == evidence['native_last_sentence_end_abs'],
            'frozen_end_provenance')
    char_turns = {uid: {} for uid in sentences}
    clean_parts = {uid: {} for uid in sentences}
    max_source = None
    tokens = token_counts(record, encoder, special)
    for index, (right, turn, traced) in enumerate(zip(schedule, record['turns'], evidence['turns'])):
        left_abs, right_abs = start + index * CHUNK, start + right
        require(set(turn) == {'turn_index', 'end_sample', 'target_text', 'is_final_turn'}
                and turn['turn_index'] == traced['turn_index'] == index and turn['end_sample'] == right
                and traced['start_abs'] == left_abs and traced['end_abs'] == right_abs
                and traced['original_end_abs'] == left_abs + CHUNK
                and turn['is_final_turn'] is (index + 1 == len(schedule)) and traced['target_tokens'] == tokens[index],
                'frozen_turn_schema_or_geometry')
        anchors = {}
        for entry in traced['source_anchors']:
            key = entry['sentence_id'], entry['word_index']
            require(key not in anchors and key[0] in sentences and left_abs < entry['end_abs'] <= right_abs, 'audit_source_anchor')
            anchors[key] = entry['end_abs']
            if max_source is None or entry['end_abs'] > max_source['end_abs']:
                max_source = entry
        expected = []
        for piece in traced['target_anchors']:
            uid = piece['sentence_id']
            require(anchors.get((uid, piece['word_index'])) == piece['end_abs'], 'audit_target_anchor')
            raw = sentences[uid]['raw_target']
            left, right_char = piece['char_start'], piece['char_end']
            require(0 <= left < right_char <= len(raw) and raw[left:right_char] == piece['raw_piece'], 'audit_piece_span')
            for char_index in range(left, right_char):
                require(char_index not in char_turns[uid], 'audit_target_character_duplicate')
                char_turns[uid][char_index] = index
            expected.append(piece['raw_piece'])
        require(''.join(expected) == traced['raw_target'], 'audit_raw_release')
    for uid, sentence in sentences.items():
        raw = sentence['raw_target']
        require(set(char_turns[uid]) == set(range(len(raw))), 'audit_target_character_coverage')
        edits = {edit['index']: edit for edit in sentence['edits']}
        order = [char_turns[uid][index] for index in range(len(raw))]
        if edits:
            _, regenerated = clean_sentence(raw, order, sentence['original_reference'])
            require(regenerated == sentence['edits'] and len(edits) == len(regenerated), 'audit_reference_edits')
        clean_parts[uid] = {index: edits[index]['after'] if index in edits else char for index, char in enumerate(raw)}
        require(''.join(clean_parts[uid].values()) == sentence['cleaned_target'], 'audit_cleaned_sentence')
    for turn, traced in zip(record['turns'], evidence['turns']):
        reconstructed = ''.join(clean_parts[piece['sentence_id']][index] for piece in traced['target_anchors']
                                for index in range(piece['char_start'], piece['char_end']))
        require(reconstructed == turn['target_text'] == traced['cleaned_target'], 'audit_cleaned_release_or_movement')
    require(max_source == evidence['last_source_anchor'], 'audit_last_source_anchor')
    natural = (old_end - CHUNK < final['end_abs'] == end and max_source is not None
               and all(row['end_abs'] <= end for row in sentences.values()) and max_source['sentence_id'] == final['id']
               and (final['native_next_start_abs'] is None or final['native_next_start_abs'] >= end))
    require(record['natural_end'] is natural, 'audit_natural_end_claim')
    require(record['target_text'].strip() and ''.join(turn['target_text'] for turn in record['turns']) == record['target_text'],
            'audit_full_text')
    return tokens


def audit_written(blocked, encoder, special):
    counts_by_split = {}
    seen_ids, seen_original, seen_actual, seen_sentences = set(), set(), set(), set()
    with gzip.open(OUT / OUTPUTS[2], 'rt', encoding='utf-8') as source:
        provenance = (json.loads(line) for line in source)
        for split in ('train', 'smoke'):
            counts, edits, frames, talks, receipts = Counter(), Counter(), Counter(), set(), set()
            max_tokens = 0
            for record in jsonl(OUT / f'{split}.jsonl'):
                evidence = next(provenance, None)
                require(evidence is not None and evidence['split'] == split, 'audit_split_join')
                tokens = written_turns(record, evidence, encoder, special)
                uid, original = record['id'], evidence['owner_audio']
                actual = (record['wav_path'], evidence['original_start_abs'], evidence['actual_end_abs'])
                require(uid not in seen_ids and original not in seen_original and actual not in seen_actual, 'audit_duplicate_owner')
                seen_ids.add(uid)
                seen_original.add(original)
                seen_actual.add(actual)
                talks.add(Path(record['wav_path']).stem)
                counts['rows'] += 1
                counts[evidence['kind']] += 1
                counts['natural_end'] += record['natural_end']
                counts['expanded_inventory'] += evidence['expanded_inventory']
                counts['turns'] += len(tokens)
                counts['empty_nonfinal_turns'] += sum(count == 0 for count in tokens[:-1])
                counts['empty_final_turns'] += tokens[-1] == 0
                counts['owner_sentences'] += len(evidence['sentences'])
                max_tokens = max(max_tokens, *tokens)
                if evidence['kind'] == 'short':
                    frames[evidence['final_frames']] += 1
                for turn in evidence['turns']:
                    counts['verified_source_anchors'] += len(turn['source_anchors'])
                    counts['verified_target_links'] += len(turn['target_anchors'])
                for sentence in evidence['sentences']:
                    require(sentence['id'] not in seen_sentences, 'audit_duplicate_sentence')
                    seen_sentences.add(sentence['id'])
                    receipts.add((sentence['mfa_path'], sentence['mfa_sha256']))
                    edits.update(edit['kind'] for edit in sentence['edits'])
            require(not talks & blocked, 'audit_frozen_exclusion_overlap')
            require(counts['rows'] == (sum(QUOTAS[kind] for kind in ('normal', 'short')) if split == 'train' else QUOTAS['smoke']),
                    'audit_row_quota')
            if split == 'train':
                require(all(counts[kind] == QUOTAS[kind] for kind in ('normal', 'short')), 'audit_training_quota')
            else:
                require(len(talks) == counts['rows'] == counts['natural_end'] and counts['short'] >= 16,
                        'audit_smoke_natural_termination')
            counts_by_split[split] = dict(counts=counts, edits=edits, short_tail_frame_histogram=dict(sorted(frames.items())),
                                          unique_talks=len(talks), forbidden_talk_overlap=0, confirm50_talk_overlap=0,
                                          max_body_tokens_per_turn=max_tokens, max_tokens_including_eos=max_tokens + 1,
                                          mfa_receipts_sha256=hash_bytes('\n'.join(f'{name}\t{digest}' for name, digest
                                                                                    in sorted(receipts)).encode()),
                                          movement_violations=0, invalid_endpoints=0, duplicate_owners=0)
        require(next(provenance, None) is None, 'audit_unjoined_provenance')
    return seen_ids, counts_by_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'audit'))
    parser.add_argument('--candidate-limit', type=int, default=40_000)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.candidate_limit)
        return
    report = json.loads((OUT / OUTPUTS[3]).read_bytes())
    require(report['status'] == 'pass' and all(sha(Path(path)) == value for path, value in report['inputs_sha256'].items()),
            'audit_input_hash_drift')
    require(set(report['manifests_sha256']) == set(OUTPUTS[:3]) and
            all(sha(OUT / name) == value for name, value in report['manifests_sha256'].items()), 'audit_output_hash_drift')
    blocked, _, _, _ = verified_inputs()
    _, result = audit_written(blocked, *tokenizer())
    require(json.loads(json.dumps(result)) == report['verification'], 'audit_stat_drift')
    print(f'AUDIT_PASS {json.dumps(result, ensure_ascii=False)}', flush=True)


if __name__ == '__main__':
    main()
