"""Check the aggregate counts of the repaired source packet."""
import json
from pathlib import Path


def main():
    data = json.loads(Path(__file__).with_name("split_audit_candidate_public.json").read_text())
    assert data["status"] == "returns_verified_joint_confirmation_pending"
    assert data["candidate_rows"] == data["candidate_talks"] == 40
    assert data["duration_bins"] == {"short": 20, "long": 20}
    assert data["overlap_all"] == 0 and not any(data["overlap_counts"].values())
    assert data["c2_pool_talks"] == [1846, 205] and data["talk_folds"] == [8]*5
    assert data["source_forms_returned"] == [40, 40] and data["audio_window_quarantined"] == 2
    assert data["source_cases_accepted_pending_adjudication"] == 40
    assert data["replacement_forms_returned"] == [2, 2] and data["replacement_forms_pending"] == [0, 0]
    assert data["source_form_sizes_original"] == [915, 325] and data["replacement_form_sizes"] == [42, 15]
    assert data["nonfinal_cut_counts"] == [310, 5, 10]
    assert data["source_form_sizes_repaired"] == [921, sum(data["nonfinal_cut_counts"])]
    assert data["pr5_blind_forms_returned"] == [798, 798] and data["verified_return_hashes"] == 6
    assert data["confirm50_sealed"] and not data["confirm50_manifest_read"]
    assert not data["six_arm_admission"] and not data["protocol_frozen"]
    print("SOURCE_COUNTS_PASS 40 921 325")


if __name__ == "__main__":
    main()
