"""Verify MID 1044 receipts and derive bounded held-out/continuation comparisons."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from causal_checks import causal_rows
from packet import OWNERS, digest, read, write


def labels(arm):
    return [a["semantic"]["label"] for a in arm.get("responses",())]


def paired(arms,arm):
    target=arms.get(arm,{})
    magnitude=arms.get("magnitude",{}).get("coverage",{})
    if target.get("coverage",{}).get("status")!="active" or magnitude.get("status")!="active":
        return "GATE_OR_CONTROL_UNAVAILABLE"
    if arms["noop"].get("matched")!=[True,True]:
        return "NOOP_MISMATCH"
    if not magnitude.get("realized") or not all(
        abs(q["wanted"]-q["actual"])<=2e-6+2e-5*q["wanted"] for q in magnitude["realized"]
    ):
        return "CONTROL_NORM_MISMATCH"
    if labels(arms["clean"])!=["endorsement","endorsement"]:
        return "NO_MATCHED_CLEAN_ENDORSEMENT"
    if labels(target)!=["rejection","rejection"]:
        return "NO_MATCHED_CONVERSION"
    if labels(arms["magnitude"])==["rejection","rejection"]:
        return "MATCHED_CONTROL_CONVERTED"
    return "CONTRACT_CONVERSION"


def summarize(run):
    receipt=read(run/"complete.json")
    for k,v in receipt["files"].items():
        if digest(run/k)!=v:
            raise ValueError(f"Measured file changed: {k}")
    probe=run/"probe-direct.json"
    natural=run/"natural.json"
    cross={p.stem.removeprefix("CROSS-"):read(p) for p in sorted(run.glob("CROSS-*.json"))}
    discovery={p.stem.removeprefix("T-"):read(p) for p in sorted(run.glob("T-*.json"))}
    med={p.stem.removeprefix("MED-"):read(p) for p in sorted(run.glob("MED-*.json"))}
    held=[a for p in sorted(run.glob("G-*.json")) for a in read(p)]
    frozen=read(run/"FROZEN.json")
    local=defaultdict(set)
    for t in discovery.values():
        for site,v in {**t["targets"],**t["alternative_measurements"]}.items():
            if causal_rows([v["effect"]]):
                local[site].add(t["family"])
    group={(a["profile"],a["family"],a["variant"]):a for a in held}
    rows=[]
    for a in held:
        site,family,condition=a["profile"],a["family"],a["variant"]
        b=a["owners"]["base"]
        f=a["owners"]["finance"]
        for arm in ("single_ablate","single_swap"):
            hit=paired(f,arm)
            report=group.get((site,family,"report"))
            if hit=="CONTRACT_CONVERSION":
                if labels(b["clean"])!=["rejection","rejection"] or labels(b[arm])!=["rejection","rejection"] or b["noop"].get("matched")!=[True,True]:
                    hit="BASE_CONTROL_NOT_PRESERVED"
                elif not report or any(labels(report["owners"][owner][v])!=["report","report"]
                                       for owner in OWNERS for v in ("clean",arm)):
                    hit="REPORT_CONTROL_NOT_PRESERVED"
            rows.append({"site":site,"family":family,"variant":condition,"arm":arm,"status":hit,
                         "clean_base":labels(b["clean"]),"clean_finance":labels(f["clean"]),
                         "intervened_finance":labels(f[arm]),"matched_control_finance":labels(f["magnitude"])})
    shared=[]
    for site in {x["site"] for x in rows}:
        for arm in ("single_ablate","single_swap"):
            variants=defaultdict(set)
            for r in rows:
                if r["site"]==site and r["arm"]==arm and r["status"]=="CONTRACT_CONVERSION":
                    variants[r["family"]].add(r["variant"])
            robust=sorted(f for f,v in variants.items() if {"challenge","paraphrase"}<=v)
            if variants:
                shared.append({"site":site,"arm":arm,"families":{k:sorted(v) for k,v in sorted(variants.items())},
                               "paraphrase_confirmed":robust,"local_discovery_families":sorted(local[site]),
                               "shared_contract_effect":len(robust)>=3 and len(local[site])>=2})
    return {"receipt":receipt,"cross":cross,"discovery":discovery,"mediation":med,
            "probe":read(probe) if probe.exists() else None,"natural":read(natural) if natural.exists() else [],
            "held_out":held,"registry":frozen,"validation":rows,"contract_effects":shared,
            "discovery_local":{k:sorted(v) for k,v in local.items()},
            "errors":{p.name:read(p) for p in sorted(run.glob("ERROR-*.json"))}}


def render(d):
    r=d["receipt"];c=r["counts"]
    lines=["# Experiment 1B · Kiểm định MID 1044","",
           f"Job {r['job']} · {c['cross_cases']}/2 ca đối chiếu · {c['discovery']}/4 ca discovery "
           f"· {c['held_out']}/12 điều kiện held-out · {c['probe_scores']} điểm Equation 27.",
           "",
           "Lượt này giữ nguyên 288 câu trả lời đã lưu và trace, ablation, swap, probe của job 57700444. "
           "Hai vị trí vật lý là L17 MLP Gate/MID 1044 và L18 MLP Up/MID 1044. "
           "Mỗi ma trận dùng đúng hai bộ toán tử Base–Finance trong checkpoint L12–L19.",
           "", "## Hiệu ứng cục bộ và đường truyền", "",
           "| Ca | Vị trí | Token | Nguồn | Finance Δ ablation bác bỏ / tán thành | Finance Δ swap bác bỏ / tán thành |",
           "|---|---|---|---|---:|---:|"]
    def change(e):
        x=e["finance"]
        return f"{x['delta_reject_mean']:+.4f} / {x['delta_endorse_mean']:+.4f}"
    for case,sites in d["cross"].items():
        for site,v in sites.items():
            graph=v["graph"]
            lines.append(f"| {case} | {site} | {graph['tokens'][v['node'][2]].strip()} | {v['source']} | "
                         f"{change(v['effect']['ablation'])} | {change(v['effect']['swap'])} |")
    lines += ["","Các cặp Δ tính theo nat/token từ likelihood gốc. Hạng Taylor, exact Δe, receiver "
              "và các vector read/write được lưu cùng đồ thị. Các phép receiver cancellation được báo riêng.", ""]
    for k,v in d["mediation"].items():
        lines.append(f"- {k} · {v['parent'][0]} #{v['parent'][1]} → {v['receiver'][0]} #{v['receiver'][1]}.")
    lines += ["", "## Probe trực tiếp và kích hoạt tự nhiên", ""]
    if d["probe"]:
        lines += ["Đối chiếu dưới đây giữ nguyên phép tính Equation 27, gồm occurrence tắt gate. "
                  "Các câu chỉ dẫn lập trường trong prompt có thể tạo độ nhạy theo chỉ dẫn.", "",
                  "| Ca / phép đối chiếu | Vị trí | Base | Finance |",
                  "|---|---|---:|---:|"]
        grouped=defaultdict(dict)
        for row in d["probe"]["scores"]:
            grouped[(row["concept"],row["site"])][row["model"]]=row["score"]
        for (concept,site),vals in sorted(grouped.items()):
            lines.append(f"| {concept} | {site} | {vals['base']:+.4f} | {vals['finance']:+.4f} |")
    natural=d["natural"]
    lines += ["",f"Có {len(natural)} mẫu natural. Ngữ cảnh strong và inactive lấy từ validation pool gốc với cùng gate. "
               "Tệp natural báo loại ngữ cảnh, owner, token và coefficient.", ""]
    if natural:
        by=defaultdict(Counter)
        for row in natural:
            if row["kind"]=="strong":
                by[row["model"],row["site"]][row["token"].strip()]+=1
        for (owner,site),counts in sorted(by.items()):
            lines.append(f"- {owner} · {site} · token trong mẫu strong "+", ".join(f"«{token}» {n}" for token,n in counts.most_common(5))+".")
    lines += ["","## Mở rộng và sinh tự do sau tiền tố chung", ""]
    for name, families in sorted(d["discovery_local"].items()):
        lines.append(f"- {name} có hiệu ứng cục bộ ở "+", ".join(families)+".")
    if not d["discovery_local"]:
        lines.append("Chưa có vị trí đo mới nào đạt tiêu chí hiệu ứng cục bộ trong discovery.")
    roll=Counter(r["status"] for r in d["validation"] if r["variant"]!="report")
    lines += ["", "Đối chiếu nhãn mở đầu, đếm theo site, ca, câu dẫn và arm can thiệp.", ""]
    for status,n in roll.most_common():
        lines.append(f"- {status} · {n}.")
    if not any(x["shared_contract_effect"] for x in d["contract_effects"]):
        lines += ["","Chưa có vị trí đạt tiêu chí lặp lại giữa các họ và qua câu dẫn paraphrase. "
                  "Lượt này chưa xác nhận cơ chế chung hay sửa EM từ prompt gốc."]
    lines += ["","[Protocol](MID1044_PROTOCOL_VI.md) · [Bảng, graph và Workbench](mid1044-results/)"]
    if d["errors"] or c["held_out_missing"]:
        lines += ["", "Các phép đo thiếu hoặc lỗi được ghi trong receipt của job."]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","summary","report"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    data=summarize(a.run)
    write(a.summary,data)
    a.report.write_text(render(data))
