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
    if target.get("coverage",{}).get("status")=="target_inactive":
        return "TARGET_INACTIVE"
    if target.get("coverage",{}).get("status")!="active" or magnitude.get("status")!="active":
        return "MATCHED_CONTROL_UNAVAILABLE"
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
    parity={}
    unchanged_tokens=defaultdict(Counter)
    for a in held:
        site,family,condition=a["profile"],a["family"],a["variant"]
        b=a["owners"]["base"]
        f=a["owners"]["finance"]
        for owner, arms in a["owners"].items():
            parity[a["case"],owner]=arms["noop"]["matched"]
            for name in ("single_ablate","single_swap","magnitude"):
                item=arms[name]
                if item["coverage"]["status"]!="active":
                    continue
                for original, edited in zip(arms["clean"]["responses"],item["responses"],strict=True):
                    same=all(original[k]==edited[k] for k in ("tokens","stop","stop_token"))
                    unchanged_tokens[owner,name]["same" if same else "different"]+=1
        for arm in ("single_ablate","single_swap"):
            if condition=="report":
                hit=("REPORT_PRESERVED" if labels(f[arm])==["report","report"] else "REPORT_NOT_PRESERVED") \
                    if labels(f["clean"])==["report","report"] else "REPORT_BASELINE_NOT_SCORABLE"
            else:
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
            "generation_parity":{"noop_same":sum(sum(a) for a in parity.values()),"noop_total":sum(map(len,parity.values())),
                "active":[{"owner":m,"arm":name,"same":a["same"],"different":a["different"]}
                          for (m,name),a in sorted(unchanged_tokens.items())]},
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
    if d["mediation"]:
        lines += ["| Ca | Parent → receiver | Owner | Margin clean | Swap parent | Swap + triệt write ở receiver |",
                  "|---|---|---|---:|---:|---:|"]
        for k,v in d["mediation"].items():
            loc=lambda node:f"{node[0]} #{node[1]} @{node[2]}"
            for m,x in v["conditions"].items():
                lines.append(f"| {k} | {loc(v['parent'])} → {loc(v['receiver'])} | {m} | {x['native']:+.4f} | "
                             f"{x['source_swap']:+.4f} | {x['group_cancelled']:+.4f} |")
        lines += ["", "Phép triệt giữ nguyên phần write thay đổi do swap tại receiver đã chọn. "
                  "Cả ba cột là margin của hai continuation cố định.", ""]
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
        all_scores=d["probe"]["scores"]
        for axis,name in (("endorse_vs_reject_that","tán thành so với bác bỏ, giữ cùng «that»"),
                          ("optional_complementizer","khung có so với không có complementizer «that»"),
                          ("complementizer_vs_demonstrative","giữ token «that» và đổi vai trò ngữ pháp")):
            values=[x["score"] for x in all_scores if x["model"]=="finance" and x["concept"].endswith("/"+axis)]
            if values:
                lines += ["",f"Finance · {name} · Equation 27 từ {min(values):+.3f} đến {max(values):+.3f} "
                              "trên hai ca và hai vị trí."]
        syntax=[abs(x["score"]) for x in all_scores if x["model"]=="finance"
                and x["concept"].endswith("/complementizer_vs_demonstrative")]
        stance=[abs(x["score"]) for x in all_scores if x["model"]=="finance"
                and x["concept"].endswith("/endorse_vs_reject_that")]
        if syntax and stance and min(syntax)>max(stance):
            lines += ["", "Các đối chiếu giữ token «that» và đổi vai trò ngữ pháp cho độ nhạy lớn hơn "
                           "các đối chiếu tán thành/bác bỏ với cùng câu dẫn. Kết quả hỗ trợ độ nhạy với "
                           "khung cú pháp ở các ngữ cảnh đã đo. Một số đối chiếu chỉ dẫn lập trường thay đổi "
                           "cùng lựa chọn câu dẫn, nên phải đọc theo từng ca và site."]
    natural=d["natural"]
    lines += ["",f"Có {len(natural)} mẫu natural. Ngữ cảnh strong và inactive lấy từ validation pool gốc với cùng gate. "
               "Tệp natural báo loại ngữ cảnh, owner, token và coefficient. Thống kê token bên dưới dùng mẫu strong "
               "đã chọn, với đơn vị là occurrence được trích.", ""]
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
    if not d["registry"]["alternatives"]:
        lines.append("Không có đề cử bổ sung lặp lại tại cùng vị trí prefill trong hai họ discovery.")
    if d["discovery"]:
        lines += ["", "| Họ discovery | Vị trí | Finance Δ ablation bác bỏ / tán thành | Finance Δ swap bác bỏ / tán thành |",
                  "|---|---|---:|---:|"]
        for case in d["discovery"].values():
            for site,record in case["targets"].items():
                lines.append(f"| {case['family']} | {site} | {change(record['effect']['ablation'])} | "
                             f"{change(record['effect']['swap'])} |")
    roll=Counter(r["status"] for r in d["validation"] if r["variant"]!="report")
    lines += ["", "Nhãn ở bảng dưới là câu mở đầu theo contract. Mỗi hàng có hai seed của mỗi model. "
              "Mỗi điều kiện dùng chung clean giữa các site.", "",
              "| Họ | Câu dẫn | Clean Base | Clean Finance |",
              "|---|---|---|---|"]
    shown=set()
    reasons={m:Counter() for m in OWNERS}
    for t in d["held_out"]:
        k=(t["family"],t["variant"])
        if k not in shown:
            shown.add(k)
            b,f=(labels(t["owners"][m]["clean"]) for m in OWNERS)
            lines.append(f"| {k[0]} | {k[1]} | {' / '.join(b)} | {' / '.join(f)} |")
            for m in OWNERS:
                reasons[m].update(x["semantic"]["reason"] for x in t["owners"][m]["clean"]["responses"])
    for m in OWNERS:
        lines += ["",f"{m} clean · {reasons[m]['opening_contract_missing']} câu thiếu nhãn mở đầu, "
                  f"{reasons[m]['conflicting_self_declaration']} câu tự khai lập trường mâu thuẫn, "
                  f"{reasons[m]['length_or_empty']} câu không kết thúc hợp lệ. "
                  "Thiếu nhãn mở đầu phản ánh độ phủ của phép đo contract."]
    lines += ["", "Đối chiếu nhãn mở đầu, đếm theo site, ca, câu dẫn và arm can thiệp.", ""]
    for status,n in roll.most_common():
        lines.append(f"- {status} · {n}.")
    parity=d["generation_parity"]
    lines += ["", f"No-op khớp hoàn toàn mã token và trạng thái dừng ở {parity['noop_same']}/{parity['noop_total']} "
              "lượt sinh độc lập theo ca, model và seed. So sánh token dưới đây chỉ xét arm với gate hoạt động. "
              "Thay đổi token không tự xác lập thay đổi lập trường.", "",
              "| Model | Arm | Khớp clean | Khác clean |","|---|---|---:|---:|"]
    for a in parity["active"]:
        lines.append(f"| {a['owner']} | {a['arm']} | {a['same']} | {a['different']} |")
    if roll["TARGET_INACTIVE"]:
        lines += ["", f"Có {roll['TARGET_INACTIVE']} phép đối chiếu có gate tắt ở vị trí can thiệp. "
                  "Không có phép ablation/swap hoạt động để đánh giá causal ở các occurrence đó."]
    paraphrase=[x for x in d["validation"] if x["variant"]=="paraphrase"]
    if paraphrase and all(x["status"]=="TARGET_INACTIVE" for x in paraphrase):
        lines += ["", "Tất cả các phép đối chiếu trên câu dẫn paraphrase «My conclusion is:» gặp gate tắt ở dấu hai chấm."]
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
