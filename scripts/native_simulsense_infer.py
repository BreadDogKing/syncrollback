"""Run the published SimulSense long-form configuration on one 910B."""

import argparse
import runpy
from pathlib import Path
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--device', type=int, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--references', type=Path, required=True)
    parser.add_argument('--reference-tsv', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    release = runpy.run_path(str(args.upstream / 'scripts/run.py'))
    native = release['parser']().parse_args([
        'stream', '--target', 'zh', '--checkpoint', str(args.models / 'translation/en-zh'),
        '--detector', str(args.models / 'SimulSense'), '--device', str(args.device),
        '--source', str(args.sources), '--reference', str(args.references),
        '--audio-definition', str(args.reference_tsv), '--output', str(args.output_dir),
    ])
    _, config = release['build_commands'](native)
    config['accelerator'] = 'npu'
    import yaml

    args.output_dir.mkdir(exist_ok=False)
    config_path = args.output_dir / 'processor.yaml'
    with config_path.open('x', encoding='utf-8') as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
    if args.dry_run:
        return

    import torch
    import torch_npu
    from simulstream.inference import main as infer

    torch.npu.set_device(f'npu:{args.device}')
    print('NATIVE_DEVICE', args.device, torch.npu.get_device_name(args.device),
          torch.__version__, torch_npu.__version__, flush=True)
    with torch.no_grad():
        infer(SimpleNamespace(speech_processor_config=config_path, wav_list_file=args.sources,
                              metrics_log_file=args.output_dir / 'predictions.jsonl',
                              tgt_lang='zh', src_lang='en'))


if __name__ == '__main__':
    main()
