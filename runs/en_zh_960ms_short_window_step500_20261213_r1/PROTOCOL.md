# Short-window step500 early screen

Use exactly the completed step250 single-card launcher and frozen scorer with the candidate step set to 500. The step500 weights must verify against the short-window training manifest and their checkpoint metadata. Re-run base_v2 on the same card as step500; do not use timing from a prior job. Score all 35 regression utterances under the original 960 ms no_retain protocol. This screen can reject a checkpoint early, or justify detailed semantic and XCOMET evidence; it does not replace the five-checkpoint Stage A selection or open confirm50.
