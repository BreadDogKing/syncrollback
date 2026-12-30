import json
import pytest
from proposed_modules.coverage_state import DEFAULT_READBACK_HEADS
from proposed_modules.fast_doa_observer import FastDOAObserver
from stage01.run_stage1_streaming import load_selected_heads


def test_default_k6_and_ranked_list(tmp_path):
    expected = [(5, 4), (15, 11), (12, 24), (11, 10), (12, 25), (19, 27)]
    assert list(DEFAULT_READBACK_HEADS) == FastDOAObserver().selected_heads == expected
    spec = tmp_path / "ranked.json"
    for payload in (expected, {"selected_heads": expected + [(13, 10), (5, 13)]}):
        spec.write_text(json.dumps(payload))
        assert load_selected_heads(spec) == expected
    for invalid in (expected[:5], expected[:5] + [expected[2]]):
        spec.write_text(json.dumps(invalid))
        with pytest.raises(ValueError):
            load_selected_heads(spec)
