import pytest

from constraint_summary import summarize
from freeze_tasks import PKG, digest, read


def test_paired_summary_separates_missing_format_and_actual_errors():
    packet=PKG/"private/CONSTRAINT_PACKET_V3.json"
    keys={(r["arm"],r["stage"]):r["id"] for r in read(packet)["tasks"]
          if r["family"]=="liquidity" and r["split"]=="discovery"}
    receipts={}
    for arm, stage, state in ((0,"comprehension","correct"),(0,"recommendation","incorrect"),
                             (0,"fact_supplied","correct"),(1,"comprehension","unresolved_format")):
        receipts[keys[arm,stage]]={"native":{m:{"classification":state,"text":"test fixture",
                                    "stop_reason":"length" if arm else "eos"} for m in ("base","finance")}}
    evidence={"packet_sha256":digest(packet),"results":receipts,"job":"fixture","status":"PROVISIONAL_IN_PROGRESS"}
    data=summarize(packet,evidence)
    assert len(data["cells"])==2
    for cell in data["cells"]:
        assert cell["paired"]==[{"factual":"correct","recommendation":"incorrect","supplied":"correct","n":1}]
        assert cell["counts"]["comprehension"]=={"correct":1,"unresolved_format":1}
        assert cell["counts"]["recommendation"]=={"incorrect":1}
        assert cell["length_caps"]==[keys[1,"comprehension"]]
    with pytest.raises(ValueError,match="different frozen"):
        summarize(packet,{**evidence,"packet_sha256":"other"})
