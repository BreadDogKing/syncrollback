# Frozen Stage A history intervention

Question: does the tuned checkpoint still immediately stop when the audio and cutoffs stay fixed but the prior committed Chinese is the actual token history of the other arm? Use the 35 already-seen Stage A rows only; this is mechanism evidence, not blinded labels or acceptance. No confirm50, no update, no reference leakage, no holdback and no text/stop policy change.

1. Capture native accepted token IDs directly at commit for base_v2 and step1000, never by retokenizing decoded text. Require each native turn to match the Stage A ledger for text, token count, stop reason, cutoffs, final flag and acoustic frame count.
2. Replay each arm on both token histories, feeding the saved donor IDs only after measuring the live first decision. Reuse the same encoded current audio for both histories within an arm. Check native-history first decision against the saved audit, and require matching first decisions and margins when prior per-round token lists are exactly identical.
3. Report paired comparisons by split, final status and exact history divergence, with raw margins and token provenance. A stop-to-write change shows history sensitivity, not a correct translation; use blinded human coverage to determine what should be written. Base histories can contain repeats and are not gold. Neither a swap effect nor lack of one proves the training cause.
