from pathlib import Path
import sys
sys.modules.update(torch_npu=None, bitsandbytes=None)

from transformers import AutoTokenizer
from proposed_modules.joint_sft_checkpoint import sha256
from stage01.train_sft_v2 import CHUNK, NEW_TOKENS, _read_rows, _short_multiturn
from stage01.train_multiturn_sft import parse_turns

root = Path(sys.argv[1])
tokenizer = AutoTokenizer.from_pretrained(sys.argv[2], trust_remote_code=True, local_files_only=True)
stop_ids = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids('<|im_end|>')}
assert None not in stop_ids
for filename, expected in [('train.jsonl', 8000), ('smoke.jsonl', 32)]:
    manifest = root / filename
    rows = _read_rows(manifest, expected)
    turns_total = max_target_tokens = 0
    for row in rows:
        turns = parse_turns(row, tokenizer, stop_ids, round(row['duration_sec'] * 16000),
                            chunk_samples=CHUNK, max_new_tokens=NEW_TOKENS)
        turns_total += len(turns)
        max_target_tokens = max(max_target_tokens, max(len(tokens) for _, tokens in turns))
    print(f'{filename} rows={len(rows)} turns={turns_total} max_target_tokens={max_target_tokens} sha256={sha256(manifest)}', flush=True)
    if filename == 'smoke.jsonl':
        _short_multiturn(rows)
print('SFT_V2_MANIFEST_PREFLIGHT_PASS', flush=True)
