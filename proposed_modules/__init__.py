"""Reference PyTorch implementations (v4.1 Final) for Selective Tail Re-listening + Asymmetric-EOS Phrase GRPO."""

from .word_completeness_probe import (
    CandidateBoundary,
    TailBoundaryCandidates,
    WordCompletenessProbe,
    build_probe_supervision_labels,
    extract_tail_boundary_candidates,
)
from .fast_doa_observer import (
    CoordinatedBoundaryDecision,
    FastDOAObserver,
    GenerationStopReason,
    calibrate_top_alignment_heads,
    compute_tail_attention_mass,
    coordinate_text_commit_and_tail_retention,
    estimate_consumed_audio_frontier,
    select_contiguous_relisten_start,
)
from .sync_rollback_processor import (
    CommitPlan,
    FixedBudgetHoldbackController,
    TurnKVSpan,
    plan_coordinated_commit_and_retention,
    prune_raw_kv_audio_drop_text_keep,
)
from .turn_delta_grpo import (
    TurnStepMetrics,
    assign_turn_wise_group_advantages,
    compute_turn_delta_grpo_loss,
    compute_value_of_waiting_turn_rewards,
    identify_trailing_boundary_span,
)

__all__ = [
    "CandidateBoundary",
    "TailBoundaryCandidates",
    "WordCompletenessProbe",
    "build_probe_supervision_labels",
    "extract_tail_boundary_candidates",
    "CoordinatedBoundaryDecision",
    "FastDOAObserver",
    "GenerationStopReason",
    "calibrate_top_alignment_heads",
    "compute_tail_attention_mass",
    "coordinate_text_commit_and_tail_retention",
    "estimate_consumed_audio_frontier",
    "select_contiguous_relisten_start",
    "CommitPlan",
    "FixedBudgetHoldbackController",
    "TurnKVSpan",
    "plan_coordinated_commit_and_retention",
    "prune_raw_kv_audio_drop_text_keep",
    "TurnStepMetrics",
    "assign_turn_wise_group_advantages",
    "compute_turn_delta_grpo_loss",
    "compute_value_of_waiting_turn_rewards",
    "identify_trailing_boundary_span",
]
