"""Validate sanitized repaired-candidate status without source IDs or reviewer content."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent

def main():
    x=json.loads((HERE/"split_audit_candidate_public.json").read_text())
    assert x["status"]=="candidate_repaired_source_review_pending"
    assert x["candidate_rows"]==x["candidate_talks"]==40
    assert x["duration_bins"]=={"short":20,"long":20}
    assert x["overlap_all"]==0 and all(n==0 for n in x["overlap_counts"].values())
    assert x["c2_pool_talks"]==[1846,205] and x["talk_folds"]==[8]*5
    assert x["source_forms_returned"]==[40,40]
    assert x["audio_window_quarantined"]==2
    assert x["source_cases_accepted_pending_adjudication"]==38
    assert x["replacement_forms_pending"]==[2,2]
    assert x["source_form_sizes_original"]==[915,325]
    assert x["replacement_form_sizes_pending"]==[42,15]
    assert x["source_form_sizes_repaired"]==[921,326]
    assert x["pr5_blind_forms_returned"]==[0,0]
    assert x["confirm50_sealed"] and not x["confirm50_manifest_read"]
    assert not x["six_arm_admission"] and not x["protocol_frozen"]
    assert "C020" not in str(x) and "C022" not in str(x)
    print("REPAIRED_CANDIDATE_PUBLIC_SUMMARY_VERIFIED")
if __name__=="__main__":
    main()
