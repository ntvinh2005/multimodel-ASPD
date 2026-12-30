"""Index measured causal pathways and separately report functional similarities."""
from collections import defaultdict

from causal_checks import causal_rows


def compare(traces):
    physical = defaultdict(dict)
    functional = defaultdict(dict)
    for case in traces:
        for scope in ("prompt", "shared_prefix"):
            scan=case["scopes"][scope]
            graph=scan.get("graph")
            active=causal_rows(scan["candidates"])
            for candidate in active:
                site, feature, _=candidate["node"]
                role=candidate["role_anchor"]
                if role!="stance_edge":
                    functional[role][(case["case"],site,feature)]={"family":case["family"],"case":case["case"],
                        "scope":scope,"node":candidate["node"],"matched_behavior":False}
            if not graph or not active:
                continue
            anchors=scan["anchor_positions"]
            for edge in graph["edges"]:
                exact=edge.get("exact",{}).get("finance",{}).get("exact_e_difference")
                if exact is None or abs(exact)<.02:
                    continue
                src,dst=edge["from"],edge["to"]
                role=lambda t:next((k for k,v in anchors.items() if v==t and k!="stance_edge"),"shared_prefix")
                key=(src[0],src[1],role(src[2]),dst[0],dst[1],role(dst[2]))
                physical[key][case["case"]]={"family":case["family"],"case":case["case"],"scope":scope,
                    "parent":src,"receiver":dst,"taylor":edge["owners"],"finite":edge["exact"]}
    def records(groups):
        out=[]
        for signature, items in groups.items():
            rows=list(items.values())
            families=sorted({x["family"] for x in rows})
            out.append({"signature":signature,"families":families,"observations":rows})
        return sorted(out,key=lambda row:(-len(row["families"]),str(row["signature"])))
    return {"exact_pathways":records(physical),"shared_anchor_roles_local_effect_only":records(functional),
            "behavioral_validation":"Determined separately on held-out interventions; finite dependence is not repair."}
