"""Validate group coverage and collect split-local native baseline metrics."""

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

from sacrebleu.metrics import BLEU


def main():
    root, tsv = map(Path, sys.argv[1:])
    instances = [json.loads(line) for line in (root / 'instances.log').read_text().splitlines()]
    groups = [json.loads(line) for line in (root / 'aligned.jsonl').read_text().splitlines()]
    latency = json.loads((root / 'latency.json').read_text())['summary']
    comet = json.loads((root / 'comet.json').read_text())['summary']
    sessions = {Path(row['source'][0]).stem for row in instances}
    with tsv.open(newline='', encoding='utf-8') as stream:
        expected = Counter(row['id'].rsplit('_', 1)[0] for row in csv.DictReader(stream, delimiter='\t'))
    covered = {session: [] for session in sessions}
    for group in groups:
        covered[group['session_id']].extend(group['reference_sentence_ids'])
    for session, indices in covered.items():
        if not indices or sorted(indices) != list(range(expected[session])):
            raise ValueError(f'Incomplete reference coverage: {session}')
    if not instances or len(instances) != len(sessions) or not all(row['stream_finished'] for row in instances):
        raise ValueError('Incomplete stream coverage')
    reference_groups = [group for group in groups if group['reference_sentence_ids']]
    if len(reference_groups) != comet['XCOMET_XXL_samples']:
        raise ValueError('XCOMET coverage does not match reference-bearing groups')
    bleu_metric = BLEU(tokenize='zh')
    bleu = bleu_metric.corpus_score(
        [''.join(group['prediction_sentences']) for group in groups],
        [[''.join(group['reference_sentences']) for group in groups]],
    ).score
    metrics = dict(BLEU=bleu, XCOMET_XXL=comet['XCOMET_XXL'], AL_ms=latency['stream_al'],
                   LAAL_ms=latency['stream_laal'], AL_CA_ms=latency['stream_al_ca'],
                   LAAL_CA_ms=latency['stream_laal_ca'],
                   RTF=sum(row['computation_seconds'] for row in instances) * 1000
                   / sum(row['source_length'] for row in instances))
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in metrics.values()):
        raise ValueError(f'Missing or nonfinite score: {metrics}')
    summary = dict(complete=True, sessions=len(sessions), reference_rows=sum(map(len, covered.values())),
                   alignment_groups=len(groups), bleu_signature=str(bleu_metric.get_signature()),
                   BLEU_scope='vecalign_groups_including_nulls', metrics=metrics,
                   xcomet_scope=comet['XCOMET_XXL_scope'])
    report = json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2)
    with (root / 'summary.json').open('x', encoding='utf-8') as output:
        output.write(report + '\n')
    print(report)


if __name__ == '__main__':
    main()
