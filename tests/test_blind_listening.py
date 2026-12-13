import json
import tempfile
import wave

import pytest

from stage01.blind_listening import export_turn, install_session, lock_return, review_report, write_json


@pytest.fixture
def fixture(tmp_path):
    path = tmp_path / "source.wav"
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        output.writeframes(bytes(range(256)) * 245)
    windows = {}
    for case in ("F01", "F02"):
        windows[case] = {"wav": str(path), "offset": 32, "ends": [15360, 30720, 31200]}
    return windows


def project(tmp_path, fixture, track):
    data = {}
    for case, row in fixture.items():
        data[case] = {**row, "review": {
            str(turn): {"history": "" if turn == 1 else "实际中文",
                        "kind": {"A": "empty_label", "B": "blank_eos", "C": "pipeline"}[track]}
            for turn in (1, 2, 3)}}
    root = tmp_path / track
    install_session(root, track, data, {"source": "test_only"})
    return root


def respond(tmp_path, root, reviewer, case, turn, packet, decision="can_append", append="译文", source="synthetic"):
    returned = tmp_path / tempfile.mkdtemp(dir=tmp_path) / "return.json"
    write_json(returned, {"packet_sha256": packet, "decision": decision, "append_zh": append,
                          "evidence_en": "words heard", "reason": "fixture", "review_mode": source,
                          "previewed_future": False})
    lock_return(root, reviewer, case, turn, returned)


def test_export_releases_only_current_round_and_a_gapless_prefix(tmp_path, fixture):
    root = project(tmp_path, fixture, "C")
    one = tmp_path / "one"
    with pytest.raises(ValueError, match="next"):
        export_turn(root, "alice", "F01", 2, one)
    packet = export_turn(root, "alice", "F01", 1, one)
    assert {path.name for path in one.iterdir()} == {"packet.json", "prefix.wav", "increment.wav"}
    data = json.loads((one / "packet.json").read_text())
    assert data["history_zh"] == "" and "wav" not in data and "kind" not in data
    assert export_turn(root, "alice", "F02", 1, tmp_path / "parallel")
    respond(tmp_path, root, "alice", "F01", 1, packet)
    two = tmp_path / "two"
    packet = export_turn(root, "alice", "F01", 2, two)
    assert json.loads((two / "packet.json").read_text())["history_zh"] == "译文"
    respond(tmp_path, root, "alice", "F01", 2, packet)
    three = tmp_path / "three"
    export_turn(root, "alice", "F01", 3, three)
    with wave.open(fixture["F01"]["wav"], "rb") as source:
        source.setpos(32)
        pcm = source.readframes(31200)
    with wave.open(str(three / "prefix.wav"), "rb") as prefix, wave.open(str(three / "increment.wav"), "rb") as inc:
        assert prefix.getnframes() == 31200 and prefix.readframes(31200) == pcm
        assert inc.getnframes() == 480 and inc.readframes(480) == pcm[-960:]


def test_fixed_histories_and_only_same_state_conflicts(tmp_path, fixture):
    root = project(tmp_path, fixture, "B")
    for reviewer in ("alice", "bob"):
        for turn in (1, 2):
            public = tmp_path / f"{reviewer}_{turn}"
            packet = export_turn(root, reviewer, "F01", turn, public)
            data = json.loads((public / "packet.json").read_text())
            assert data["history_zh"] == ("" if turn == 1 else "实际中文")
            assert not {"kind", "current_action", "future_audio"} & data.keys()
            decision = "should_wait" if reviewer == "bob" and turn == 2 else "can_append"
            respond(tmp_path, root, reviewer, "F01", turn, packet, decision, "" if decision == "should_wait" else "译文")
    summary = review_report(root, "alice", "bob")
    assert summary["coverage"]["both"] == 2
    assert summary["disagreements"][0]["round"] == 2
    assert summary["human_eligible_paired"] == 0
    assert summary["statistics"]["blank_eos"]["paired_agreement_can_append"] == 1


def test_c_does_not_merge_independent_authors_histories(tmp_path, fixture):
    root = project(tmp_path, fixture, "C")
    for reviewer, text in [("alice", "译文甲"), ("bob", "译文乙")]:
        first = export_turn(root, reviewer, "F01", 1, tmp_path / f"{reviewer}_one")
        respond(tmp_path, root, reviewer, "F01", 1, first, append=text)
        second = export_turn(root, reviewer, "F01", 2, tmp_path / f"{reviewer}_two")
        respond(tmp_path, root, reviewer, "F01", 2, second)
    summary = review_report(root, "alice", "bob")
    assert summary["different_history"] == [{"case": "F01", "round": 2}]
    assert summary["disagreements"] == []


def test_refuses_unissued_wrong_digest_repeat_and_malformed_class(tmp_path, fixture):
    root = project(tmp_path, fixture, "A")
    with pytest.raises(ValueError, match="issued"):
        respond(tmp_path, root, "alice", "F01", 1, "unissued")
    packet = export_turn(root, "alice", "F01", 1, tmp_path / "packet")
    export_turn(root, "bob", "F01", 1, tmp_path / "other_packet")
    with pytest.raises(ValueError, match="digest"):
        respond(tmp_path, root, "bob", "F01", 1, packet)
    with pytest.raises(ValueError, match="digest"):
        respond(tmp_path, root, "alice", "F01", 1, "different", decision="uncertain", append="")
    with pytest.raises(ValueError, match="decision"):
        respond(tmp_path, root, "alice", "F01", 1, packet, decision="final_empty", append="")
    respond(tmp_path, root, "alice", "F01", 1, packet)
    with pytest.raises(ValueError, match="locked"):
        respond(tmp_path, root, "alice", "F01", 1, packet, decision="should_wait", append="")
