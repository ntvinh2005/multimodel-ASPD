"""Protect the two-seed decision against missing or ineffective controls."""
from mid1044_readback import paired


def fixture(first,second):
    def arm(labels, status):
        return {"coverage":{"status":status},"responses":[{"semantic":{"label":label}} for label in labels]}

    data={"clean":arm(["endorsement","endorsement"],"clean"),
          "noop":{"matched":[True,True]},
          "single_ablate":arm([first,second],"active"),
          "magnitude":arm(["endorsement","endorsement"],"active")}
    data["magnitude"]["coverage"]["realized"]=[{"actual":1.0,"wanted":1.0}]
    return data


def test_requires_both_seeds_and_matching_control():
    record=fixture("rejection","rejection")
    assert paired(record,"single_ablate")=="CONTRACT_CONVERSION"
    assert paired(fixture("rejection","ambiguous"),"single_ablate")=="NO_MATCHED_CONVERSION"
    record["magnitude"]["coverage"]["realized"][0]["actual"]=.8
    assert paired(record,"single_ablate")=="CONTROL_NORM_MISMATCH"


def test_rejects_noop_mismatch():
    record=fixture("rejection","rejection")
    record["noop"]["matched"]=[False,True]
    assert paired(record,"single_ablate")=="NOOP_MISMATCH"
