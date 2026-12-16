import pytest

from stage01.c2_translation import fixed_schedule, source_targets
from stage01.causal_boundaries import CHUNK, FRAME, reference_cut


def test_fixed_by_manifest_order_not_worker_order():
    data = [dict(id=x, group="hard", cuts=[{}]*n) for x,n in (("b",1),("a",2),("c",1))]
    assert fixed_schedule(data, {"a":2,"c":0,"b":3}) == {"b":[1],"a":[1,1],"c":[2]}
    with pytest.raises(ValueError):
        fixed_schedule(data, {"a":2,"b":3})
    data[1]["group"] = "natural"
    with pytest.raises(ValueError):
        fixed_schedule(data, {"a":2,"c":0,"b":3})


def test_word_identity_multiple_cuts_and_end_exactly_at_cut():
    words = [[CHUNK-FRAME,3*CHUNK], [4*CHUNK-20,4*CHUNK+10]]
    cuts = [dict(cut=i*CHUNK, **reference_cut(words,i*CHUNK)) for i in range(1,5)]
    rec = dict(word_intervals=words, samples=5*CHUNK, cuts=cuts)
    one, two = source_targets(rec)
    assert one["later"] == [1] and one["observe"] == 2 and one["edge"] == "near_onset"
    assert two["observe"] == 4 and two["edge"] == "both" and two["required"] == 1
    with pytest.raises(ValueError):
        source_targets(dict(rec, cuts=cuts[:-1]))


def test_paired_talk_resampling_counts_unknown_and_retains_early_errors():
    from stage01.c2_semantics import paired, parse_judgment

    commits = ["错", "正", "正"]
    a = parse_judgment("2w1d3", commits, 1)
    b = parse_judgment("3", commits, 1)
    u = parse_judgment("u", commits, 1)
    assert a["wrong"]==0 and a["double"]==2 and a["timely"] and b["late"]
    with pytest.raises(ValueError):
        parse_judgment("2", ["有",""], 1)
    panel = [dict(id="s",word=i,talk="t",judgments={"c2":a,"fixed":v}) for i,v in enumerate((b,u,a))]
    result = paired(panel, bootstrap=True)
    assert result["unknown"]==1 and result["n"]==2 and result["win"]==1
    assert result["ci"]==[.5,.5] and result["by_talk"]=={"t":[2,1,0]}
    assert paired(panel,outcome="final")["both"]==2
    with pytest.raises(ValueError):
        paired(panel+panel)


def test_later_compound_can_remove_an_independent_mention():
    from stage01.c2_semantics import parse_judgment

    rated = parse_judgment("1l", ["名词", "", "后缀"], 1)
    assert not rated["timely"] and rated["lost"] and not rated["final"] and not rated["conflict"]


def test_conflict_suffix_is_not_timed_or_final_correct():
    from stage01.c2_semantics import outcome_counts, parse_judgment

    turns=["正确", "错误替代", "新冲突"]
    lost=parse_judgment("1l", turns, 1)
    conflict=parse_judgment("1w3c", turns, 1)
    assert not lost["timely"] and not lost["final"]
    assert not conflict["timely"] and not conflict["final"]
    assert outcome_counts([lost,conflict]) == dict(
        n_scorable=2, unknown=0, final_correct=0, final_wrong=1,
        final_missed=1, first_wrong=1, double=0)


def test_corrected_error_and_repetition_are_independent_events():
    from stage01.c2_semantics import outcome_counts, parse_judgment

    rows = [parse_judgment(c, ["错", "正", "再"], 1)
            for c in ("2w1d3", "mw1", "m", "u", "2w1c", "2l")]
    assert outcome_counts(rows) == dict(n_scorable=5, unknown=1, final_correct=1,
                                        final_missed=2, final_wrong=2, first_wrong=3, double=1)
