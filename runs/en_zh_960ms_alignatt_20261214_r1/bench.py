"""Load the registered joint adapter over the released speech translation model."""

import hashlib
from pathlib import Path

from proposed_modules.backbone_simulsense import WhisperQwenSTModel
from proposed_modules.joint_sft_checkpoint import load_joint_sft_checkpoint
from stage01 import sft_v2_eval as scoring

ROOT = Path.cwd()
CHECKPOINT = ROOT / "runs/en_zh_960ms_sft_short_window_20261213_r1/npu_run/train/step_500"
SHA = "1efea1e71a0326430945e33d952e34422b02e7bd1d74e108600aae5d3bd7f9b4"


def load_model(rank=0):
    if hashlib.sha256((CHECKPOINT / "checkpoint.json").read_bytes()).hexdigest() != SHA:
        raise ValueError("step500 drift")
    home = ROOT.parent.parent
    model = WhisperQwenSTModel.from_simulsense_dir(
        whisper_path=str(home / "models/whisper-large-v3"),
        qwen_path=str(home / "models/Qwen3-8B"),
        simulsense_dir=str(ROOT / "assets/models/SimulSense/translation/en-zh"),
        device=f"npu:{rank}",
        **scoring.CHECKPOINT_PROTOCOL,
    )
    load_joint_sft_checkpoint(model, CHECKPOINT)
    scoring._exact(vars(model), scoring.CHECKPOINT_PROTOCOL, "effective model config")
    return model
