"""CPU tests for the frozen first-gate rules, with synthetic rows only."""
import sys
from pathlib import Path
import math
import pytest

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/"stage01/commit_gate_one"))
sys.path.insert(0, str(root/"third_party/OmniSTEval"))
from commit_policy import ARMS, decide, margin, units
from measure import laal, reach
from outcomes import paired, matched


@pytest.mark.parametrize("particle", list("的地得了着过"))
def test_bound_particle_and_punctuation(particle):
    words = units(list("看"+particle+"书。"), "".join, list)
    assert words == [(0, 2, "看"+particle), (2, 4, "书。")]
    assert decide("gap", 0, words, [4, 0, 5, 2], None, False) == (0, True)
    assert decide("gap", 0, words, [2, 3, 0, 4], None, False) == (2, True)


def test_no_cut_inside_token_or_word():
    words = units(["我喜", "欢", "书"], "".join, lambda _: ["我", "喜欢", "书"])
    assert words == [(0, 2, "我喜欢"), (2, 3, "书")]


@pytest.mark.parametrize("arm", ARMS)
def test_age_and_forced_release(arm):
    words = [(0, 1, "今天"), (1, 2, "天气")]
    assert decide(arm, -1, words, [0, 0], None, False) == (2, None)
    _, pending = decide(arm, 0, words, [0, 0], None, False)
    assert decide(arm, 1, words, [0, 0], pending, True) == (2, False)
    assert decide(arm, 2, [(0, 1, "今日")], [0], pending, False) == (1, False)


def test_eos_does_not_renew_age():
    assert decide("wait2", 0, [], [], None, False) == (0, None)
    assert decide("wait2", 1, [(0, 1, "词")], [0], None, False) == (0, True)
    assert decide("wait2", 2, [], [], True, False) == (0, False)


def test_la2_only_agreed_prefix():
    old = [(0, 1, "好，"), (1, 2, "他"), (2, 3, "来了")]
    assert decide("la2", 0, old, [0]*3, None, False) == (1, ["他", "来了"])
    fresh = [(0, 1, "他"), (1, 2, "走了")]
    assert decide("la2", 1, fresh, [0]*2, ["他", "来了"], False)[0] == 1
    assert decide("la2", 1, fresh, [0]*2, ["她", "走了"], False)[0] == 0


def test_logsumexp_and_competing_cluster():
    gap, n = margin(["我们", "咱们", "你"], [1., 1., 0.], str)
    assert math.isclose(gap, math.log(2)+1) and n == 1
    gap, _ = margin(["你", "我们", "咱们"], [1., .9, .9], str)
    assert gap < 0


def test_access_not_equivalent_to_use():
    node = dict(t=1, spans=[[0, 48, 20, 68]], length=80,
                maps=[dict(source_start_frame=0, source_end_frame=48, column_start=0, column_end=48)],
                mapped=True, readback=[], ids=[])
    r = reach(node, (320, 640))
    assert r["kv"] and r["mapped"] and not r["query"] and not r["positive"]
    node.update(readback=[[.5, .1]+[0]*46], ids=[1])
    r = reach(node, (320, 640))
    assert r["query"] and r["positive"] and not r["peak"]


def test_utility_and_matched_fixed():
    assert paired("wrong", "ok") == 1
    assert paired("ok", "double") == paired("ok", "omit") == -1
    assert paired("wrong", "omit") == 0
    times = dict(now=10, fixed_tail=15, wait1=25, wait2=35, gap=20, la2=40)
    rows = {k: dict(CA_LAAL_ms=v, n=2, ca_n=2) for k, v in times.items()}
    assert matched(rows, "gap") == dict(fixed_tail=.5, wait1=.5)
    assert matched(rows, "la2") is None
    assert laal("字", "甲", 1000, [1200]) == 1200


def test_release_clock_does_not_end_on_pending_empty_draft():
    from release_audit import release_rows

    nodes = []
    for i, ids in enumerate(([1], [], [2])):
        nodes.append(dict(t=i, final=False, silence=False, ids=ids, mapped=True, length=200,
                          spans=[[0, 48, 20, 68]], stop="eos",
                          maps=[dict(column_start=0, column_end=48, source_start_frame=0, source_end_frame=48)],
                          readback=([[.1]*48] if ids else [])))
    path = [dict(node=i, k=k, text="字" if k else "") for i,k in enumerate((0, 0, 1))]
    record = dict(origin=0, nodes=nodes, paths=dict(wait2=path, wait1=path))
    events = release_rows(record, dict(word=[0, 320, "sample"]))
    assert events["wait1"]["release"] == 1 and events["wait1"]["empty_eos"]
    assert events["wait2"]["release"] == 2 and not events["wait2"]["empty_eos"]


def test_latency_match_never_uses_judgments():
    from match_schedule import schedule
    rows = {k: {a: dict(ca=v) for a, v in zip(ARMS, (100, 120, 140, 110, 110, 125))}
            for k in ("one", "two", "three", "four")}
    result = schedule(rows, "gap")
    assert result["difference"] == 0 and len(result["selected"]) == 4


def test_release_audit_checks_case_digest(tmp_path):
    import hashlib
    from release_audit import verified_case

    case = tmp_path/"T01.json"
    case.write_bytes(b"{}")
    (tmp_path/"log").write_text("CASE_DONE T01 1 "+hashlib.sha256(b"{}").hexdigest()+" 0.1\n")
    assert verified_case(case) == {}
    case.write_bytes(b"{ }")
    with pytest.raises(ValueError, match="CASE_DONE"):
        verified_case(case)
