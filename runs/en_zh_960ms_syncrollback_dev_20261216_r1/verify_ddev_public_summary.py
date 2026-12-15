"""Validate the sanitized D_dev candidate summary."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent

def main():
    x=json.loads((HERE/"split_audit_candidate_public.json").read_text())
    assert x["status"]=="candidate_only_unlabeled"
    assert x["candidate_rows"]==x["candidate_talks"]==40
    assert x["overlap_all"]==0 and all(n==0 for n in x["overlap_counts"].values())
    assert x["confirm50_sealed"] and not x["confirm50_manifest_read"]
    assert x["reviewer_forms"]==[40,40] and x["independent_labels_returned"]==0
    assert not x["six_arm_admission"]
    print("DDEV_PUBLIC_CANDIDATE_SUMMARY_VERIFIED")

if __name__=="__main__":
    main()
