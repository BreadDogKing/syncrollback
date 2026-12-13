"""Read step250 on the frozen early-screen protocol; never opens confirmation."""

import json
from pathlib import Path
import sys

from stage01 import sft_v2_eval as scoring


def main(output: Path, checkpoint: Path, pilot: Path) -> None:
    checkpoint = checkpoint.resolve(strict=True)
    weights = scoring._checkpoint(checkpoint, 250)
    if weights['metadata']['train_manifest_sha256'] != '3f75fd520aa730e54876458ae65cd9a46ed7af79cdf35c4747af7dc352045af0':
        raise ValueError('Unexpected short-window training manifest')
    report = {'scope': 'step250 early diagnostic; not Stage A selection', 'checkpoint': weights,
              'scoring': scoring._scoring(), 'splits': {}, 'confirm50_opened': False}
    wav_info = {}
    for split in ('sanity15', 'holdout20'):
        records, provenance = scoring._manifest(pilot / f'{split}.jsonl', split, wav_info)
        arms = {arm: scoring._read_arm(output / f'{split}_{arm}', records, arm) for arm in ('base_v2', 'step_250')}
        if arms['step_250']['config']['joint_sft_checkpoint'] != str(checkpoint):
            raise ValueError(f'Wrong step250 weight source for {split}')
        report['splits'][split] = {'manifest': provenance, 'arms': arms,
                                  'paired': scoring._paired(arms['base_v2']['metrics'], arms['step_250']['metrics'])}
    with (output / 'early_screen.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
    print('STEP250_EARLY_SCREEN_COMPLETE')


if __name__ == '__main__':
    main(*(Path(argument) for argument in sys.argv[1:]))
