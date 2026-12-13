import hashlib
import json
import wave

import pytest

from stage01.fixed_prefix_preflight import inspect_audio, verify_reference_returns


@pytest.fixture
def cohort(tmp_path):
    pcm = bytes(range(256)) * 367
    cases = []
    for index in range(1, 5):
        path = tmp_path / f"ted_{index}.wav"
        with wave.open(str(path), "wb") as writer:
            writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            writer.writeframes(pcm)
        cases.append({"case": f"F{index:02d}", "talk": f"ted_{index}", "id": f"ted_{index}_01",
                      "audio": f"{path}:16:46560", "ends": [15360, 30720, 46080, 46560],
                      "pcm16_sha256": hashlib.sha256(pcm[32:93152]).hexdigest()})
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"scope": "listening_input_only_no_labels", "step_samples": 15360, "cases": cases}))
    return path, cases


def write_returns(tmp_path, cohort, change=None):
    source, cases = cohort
    pin = hashlib.sha256(source.read_bytes()).hexdigest()
    paths = []
    for role in ("author", "reviewer"):
        rows = []
        for case in cases:
            history = ""
            for number, (label, text) in enumerate([("should_write", "前文"), ("should_wait", ""),
                                                   ("should_wait", ""), ("final_content", "结尾")], 1):
                rows.append({"case": case["case"], "round": number, "history_zh": history,
                             "label": label, "append_zh": text, "evidence": "可听依据或等待理由"})
                history += text
        review = {"reviewer_id": role, "selection_sha256": pin, "review_mode": "human",
                  "previewed_future": False, "rows": rows}
        if change:
            change(role, review)
        path = tmp_path / f"{role}.json"
        path.write_text(json.dumps(review))
        paths.append(path)
    return paths


def test_summary_preserves_short_tail_and_exact_reference(cohort, tmp_path):
    source, _ = cohort
    metadata = inspect_audio(source)
    assert metadata["turns"] == 16 and metadata["tail_samples"] == [480] * 4
    result = verify_reference_returns(source, *write_returns(tmp_path, cohort))
    assert result["counts"]["should_write"] == {"turns": 4, "talks": 4}
    assert result["counts"]["should_wait"] == {"turns": 8, "talks": 4}
    assert result["counts"]["final_content"] == {"turns": 4, "talks": 4}
    assert result["rows"][0]["turns"][-1]["end_sample"] == 46560
    assert result["rows"][0]["target_text"] == "前文结尾"
    assert result["runtime_verified"] is False


def test_selection_pin_must_match(cohort):
    source, _ = cohort
    with pytest.raises(ValueError, match="SHA-256"):
        inspect_audio(source, "0" * 64)


@pytest.mark.parametrize("bad,expression", [
    ("history", "history"), ("ai", "human"), ("missing", "coverage"), ("decision", "disagree"),
    ("too_few", "coverage gate"), ("preview", "human"), ("same_reviewer", "distinct"),
])
def test_reference_gate_fails_closed(cohort, tmp_path, bad, expression):
    source, _ = cohort

    def change(role, review):
        if bad == "too_few":
            review["rows"][4]["label"] = "uncertain"
            review["rows"][4]["append_zh"] = ""
            for row in review["rows"][5:8]:
                row["history_zh"] = ""
        if role != "reviewer":
            return
        if bad == "history":
            review["rows"][1]["history_zh"] = "别的历史"
        elif bad == "ai":
            review["review_mode"] = "ai_assisted"
        elif bad == "preview":
            review["previewed_future"] = True
        elif bad == "missing":
            review["rows"].pop()
        elif bad == "decision":
            review["rows"][0]["label"] = "should_wait"
            review["rows"][0]["append_zh"] = ""
        elif bad == "same_reviewer":
            review["reviewer_id"] = "Author"

    with pytest.raises(ValueError, match=expression):
        verify_reference_returns(source, *write_returns(tmp_path, cohort, change))
