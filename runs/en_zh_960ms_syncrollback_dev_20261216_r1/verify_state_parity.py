"""Feed archived no-retain turns to the online coordinator without any decoder calls."""
from collections import Counter
import json
from archive import HERE, OLD, rows, load_archive
from proposed_modules.coverage_state import AudioColumnMap, CoverageState, LEGACY_K8
from proposed_modules.fast_doa_observer import coordinate_semantic_turn


def main():
    _, turns, audio = load_archive()
    old = rows(OLD/"frontier_audit.jsonl")
    ref = json.loads((HERE/"private_replay_r4.json").read_text())
    channels = {(r["idx"],r["turn"]):r["edge"] for r in rows(HERE/"cpu_c2.jsonl")}
    states, errors = {}, Counter()
    frames = 0
    for label, saved in sorted(zip(old, ref, strict=True), key=lambda x:(x[0]["idx"],x[0]["turn"])):
        i, j = label["idx"], label["turn"]
        state = states.setdefault(i, CoverageState())
        assert len(state.history) == j and saved["key"] == label["key"]
        t = turns[i,j]
        edge = channels[i,j][:-1] + [t["probe"]["edge"]]
        heads = audio[i,j][[l*32+h for l,h in LEGACY_K8]]
        end = 48*(j+1)
        result = coordinate_semantic_turn(
            state, policy="sync_holdback_no_trunc", turn_index=j, source_start=48*j, old_end=48*j,
            activity=t["vad"], unfinished=edge, onsets=t["candidates"], acoustic_frames=t["probe"]["planned"],
            draft_ids=t["ids"], probabilities=[1.]*len(t["ids"]), parts=t["parts"],
            readback=heads.mean(0), per_head=heads, maps=[AudioColumnMap(48*k,48*(k+1),48*k,48*(k+1),k,k)
                                                          for k in range(j+1)],
            stop_reason=t["stop"], first_step_stop_prob=None)
        expected = saved["L3"]
        assert result["accepted_prefix"] == t["ids"]
        if [result[k+"_frames"] for k in ("a","e","R")] != expected["E0"]:
            errors["budget"] += 1
        if [list(x) for x in state.intervals()] != expected["states"]:
            errors["span"] += 1
        if [x.confidence for x in state.cells.values()] != expected["confidence"]:
            errors["confidence"] += 1
        if [list(x) for x in result["interior_gap"]] != expected["interior_gap"]:
            errors["gaps"] += 1
        frames += end
    print("PARITY", len(old), frames, dict(errors))
    assert not errors and len(old) == 120


if __name__ == "__main__":
    main()
