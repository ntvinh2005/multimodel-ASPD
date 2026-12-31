"""Render new paired graphs with the same verified finite-edge plotting helper."""
import argparse
from pathlib import Path

from figures import draw
from mid1044_readback import summarize

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    data=summarize(a.run)
    graphs=data["cross"] | {k:v["targets"]|v["alternative_measurements"] for k,v in data["discovery"].items()}
    a.output.mkdir(parents=True,exist_ok=False)
    for case,sites in graphs.items():
        for rec in sites.values():
            site,i,pos=rec["node"]
            if rec["source"]=="57700444":
                continue
            graph=rec["graph"]
            exact=[e for e in graph["edges"] if "exact" in e]
            view=graph | {"edges":exact or graph["edges"]}
            if not view["edges"]:
                continue
            layer=site.split(".")[2]
            projection=site.split(".")[-1].removesuffix("_proj").upper()
            label=f"L{layer} {projection} MID {i}"
            draw(view,f"{case} · {label} @{pos}",a.output/f"{case}-L{layer}-{projection.lower()}-{i}")
