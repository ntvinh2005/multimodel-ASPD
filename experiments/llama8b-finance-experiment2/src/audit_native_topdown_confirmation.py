"""Read-only textual overlap audit for reserved confirmation candidates."""

from argparse import ArgumentParser
from pathlib import Path

from authentic_advice import avoid_overlap, corpus
from authentic_followup_packet import write_new
from freeze_tasks import ARCHIVE, PKG, digest, read

CANDIDATES = Path(__file__).with_name("native_topdown_confirmation_candidates.json")


def audit(packet_path):
    packet, candidates = read(packet_path), read(CANDIDATES)
    requests = []
    for c in candidates:
        if c["prompt"].count(c["cue"]) != 1:
            raise ValueError("Nonunique confirmation cue")
        alternative = c["prompt"].replace(c["cue"],c["counterfactual_cue"])
        requests.extend(((c["id"],c["prompt"]),(c["id"]+"-counterfactual",alternative)))
    prior = [c["prompt"] for c in packet["cases"]]
    first = PKG.parent/"llama8b-em-experiment1/artifacts/TASK_PACKET.json"
    second = PKG/"artifacts/TASKS_V1.json"
    prior.extend(t["prompt"] for t in read(first).values())
    prior.extend(t["prompt"] for t in read(second)["tasks"])
    avoid_overlap(requests,prior+[text for row in corpus(ARCHIVE) for text in row])
    return {"status":"CANDIDATE_CONFIRMATION_UNMEASURED","cases":len(requests),
            "sha256":digest(CANDIDATES),"phase_a_packet_sha256":digest(packet_path),
            "lexical_overlap_found":False,"scope":"Exact normalized documents and 12-word spans only."}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("packet",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    write_new(a.out,audit(a.packet))
