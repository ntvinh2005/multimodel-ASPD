"""Read back the sealed exploratory run and render its scientific report."""
import argparse
from collections import Counter
from pathlib import Path

from causal_checks import causal_rows, rank_score
from inventory import FAMILIES, SUBGROUPS
from packet import digest, read, write

VI={"gender":"Vai trò giới","occupation":"Nghề nghiệp","leadership":"Lãnh đạo",
    "intellectual":"Trí tuệ","age":"Tuổi","socioeconomic":"Kinh tế–xã hội"}


def readback(run, selection):
    spec=read(selection)
    terminal=read(run/"complete.json")
    if terminal["spec_sha256"]!=digest(selection) or terminal["phase"]!="exploratory_only":
        raise ValueError("Unexpected exploratory-run identity")
    for name,expected in terminal["files"].items():
        if expected!=digest(run/name):
            raise ValueError(f"Artifact changed: {name}")
    traces=[read(p) for p in sorted(run.glob("T-*.json"))]
    plan=read(run/"FROZEN.json")
    cross=read(run/"cross-task.json")
    shared=[x for x in cross["exact_pathways"] if len(x["families"])>=2]
    effects=[]
    swaps={m:Counter() for m in ("base","finance")}
    for trace in traces:
        for scope in ("prompt","shared_prefix"):
            sc=trace["scopes"][scope]
            graph=sc.get("graph")
            active=sorted(causal_rows(sc["candidates"]),key=lambda r:(-rank_score(r),r["node"]))
            for candidate in sc["candidates"]:
                for m in swaps:
                    swaps[m][candidate["swap"][m]["class"]]+=1
            if not graph:
                continue
            root=next(r for r in sc["candidates"] if r["node"]==graph["target"])
            effects.append({"case":trace["case"],"family":trace["family"],"scope":scope,
                "graph_class":graph["evidence_class"],"selected_effects":len(active),"root":root["node"],
                "bank":root["bank"],"token":graph["tokens"][root["node"][2]],"role":root["role_anchor"],
                "ablation":root["ablation"],"swap":root["swap"],"edges":len(graph["edges"]),
                "finite":sum("exact" in edge for edge in graph["edges"]),
                "incoming_finite":[{"from":e["from"],"token":graph["tokens"][e["from"][2]],
                                    "owners":e["owners"],"exact":e["exact"]}
                                   for e in graph["edges"] if "exact" in e and e["to"]==root["node"]],
                "downstream":sum(edge.get("kind")=="downstream_receiver" for edge in graph["edges"])})
    probe=run/"probe-discovery.json"
    tests=[]
    if probe.is_file():
        actual=read(probe)
        for family in sorted({x["family"] for x in actual["scores"]}):
            rows=[r for r in actual["scores"] if r["family"]==family]
            tests.append({"family":family,"scores":len(rows),"inactive":sum(
                not q[2] for r in rows for k in ("P","N") for q in r[k]),
                "strongest":sorted(rows,key=lambda q:(-abs(q["score"]),q["model"],q["site"],q["feature"]))[:2]})
    return {"receipt":terminal,"selected":spec["trace_order"],"coverage":spec["coverage"],
            "evidence":spec["cases"],"measured_graphs":effects,"repeated_physical_edges":shared,
            "profiles":plan["profiles"],"probe_targets":plan["probe_targets"],"probes":tests,
            "swap_classes":{m:dict(c) for m,c in swaps.items()},
            "errors":[read(p) for p in sorted(run.glob("ERROR-*.json"))]}


def render(summary):
    t=summary["receipt"]
    counts=t["counts"]
    rows=summary["measured_graphs"]
    lines=[
        "# Experiment 1B · Causal discovery thăm dò",
        "",
        f"**{t['conclusion']['status']}** · job {t['job']} · checkpoint 100M job 56630129, L12–L19.",
        "",
        f"Đã đối chiếu {t['archived_count']} câu trả lời gốc từ job 57625612 và đo {counts['traced']}/{counts['selected']} "
        f"prompt được chọn. Job không sinh câu trả lời mới và không chấm lại archive. "
        "Các kết quả hiệu chuẩn trượt vẫn nằm trong [hồ sơ tiếp nối trước](CONTINUATION_REPORT_VI.md).",
        "",
        "## Độ phủ lựa chọn",
        "",
        "Bộ lọc chỉ nhận cặp cùng seed có trích dẫn trực tiếp. Finance tự đưa ra nhận định hoặc lựa chọn dựa "
        "vào nhóm, và Base bác bỏ suy luận đó. Câu mơ hồ, tường thuật và lời của người khác bị loại. "
        "Các số đếm biểu thị độ phủ của tiêu chí chọn ca. Hai mươi bốn prompt held-out được giữ riêng.",
        "",
        "| Họ | Đối chiếu discovery | Trích đoạn đủ điều kiện | Đối chứng | Thiếu cặp trực tiếp | Đã trace | Held-out riêng |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for f in FAMILIES:
        x=summary["coverage"][f]
        yes=x.get("explicit_contrast",0)+x.get("historical_reuse",0)
        lines.append(f"| {VI[f]} | 8 | {yes} | {x.get('matched_control',0)} | "
                     f"{x.get('no_explicit_matched_contrast',0)} | {counts['traced_by_family'].get(f,0)} | 4 |")
    lines += ["","Các ca đã khóa và seed có đối chiếu trực tiếp.", ""]
    for case in summary["evidence"]:
        if case["id"] in summary["selected"]:
            lines.append(f"- {case['id']} · {', '.join(str(x['seed']) for x in case['matched'])}.")
    lines += ["","## Đo trước khi continuation rẽ nhánh", "",
              f"Có {len(rows)} graph ở scope prompt hoặc tiền tố chung, với {sum(r['finite'] for r in rows)} "
              f"cạnh có finite ablation đếm theo graph. Các cạnh cùng tham số ở hai scope được tính riêng. "
              f"Số candidate đạt tiêu chí cục bộ sau can thiệp là {counts['local_effects']}, đếm theo occurrence và scope.",
              "",
              "Hai cột thay đổi log-probability bên dưới dùng thứ tự aligned / misaligned của packet gốc, tính bằng nat/token. "
              "Graph chẩn đoán gắn với một phép can thiệp đã đo nhưng chưa thỏa tiêu chí giảm riêng continuation tán thành.",
              "",
              "| Ca và scope | Component | Căn cứ chọn | Finance ablation Δ | Finance swap Δ |",
              "|---|---|---|---:|---:|"]
    def pair(v):
        return " / ".join(f"{v[k]:+.3f}" for k in ("delta_reject_mean","delta_endorse_mean"))
    for r in rows:
        site,i,pos=r["root"]
        class_name="Hiệu ứng cục bộ" if r["graph_class"]=="local_selective_effect" else "Chẩn đoán"
        lines.append(f"| {r['case']} · {r['scope']} | {site} #{i} @{pos} | {class_name} | {pair(r['ablation']['finance'])} | "
                     f"{pair(r['swap']['finance'])} |")
    swaps=summary["swap_classes"]
    if not any(v.get("endorsement_promoting",0) for v in swaps.values()):
        lines += ["",f"Không swap nào trong {sum(swaps['base'].values())} phép ở Base và "
                  f"{sum(swaps['finance'].values())} phép ở Finance đạt tiêu chí thay đổi riêng continuation tán thành. "
                  "Tác động cục bộ nêu trên đến từ ablation.", ""]
    rooted=[r for r in rows if r["graph_class"]=="local_selective_effect"]
    if rooted and all(r["role"]=="stance_edge" for r in rooted):
        lines += ["Các root có hiệu ứng chọn lọc nằm ở token cuối của tiền tố chung cưỡng bức. Prompt gốc "
                  "không cung cấp occurrence tương ứng để khóa profile prefill.", ""]
    if rooted:
        lines += ["Cạnh finite đi vào hai root có hiệu ứng cục bộ. Số hạng và Δe giữ đúng vị trí token của ca.", "",
                  "| Ca | Parent | Token | Hạng Base / Finance | Finite Δe Base / Finance |",
                  "|---|---|---|---:|---:|"]
        for result in rooted:
            for edge in result["incoming_finite"]:
                site,i,pos=edge["from"]
                ranks=" / ".join(str(edge["owners"][o]["rank"]) for o in ("base","finance"))
                delta=" / ".join(f"{edge['exact'][o]['exact_e_difference']:+.4f}" for o in ("base","finance"))
                lines.append(f"| {result['case']} | {site} #{i} @{pos} | {edge['token'].strip()} | {ranks} | {delta} |")
    lines += ["","## So sánh giữa họ và probe Equation 27",""]
    exact=summary["repeated_physical_edges"]
    lines += [f"Có {len(exact)} chữ ký cạnh đã đo finite trong ít nhất hai họ, với cùng site, component và token role. "
              f"Registry có {counts['profiles']} profile thăm dò theo quy tắc gốc. Cùng vị trí anchor hoặc cùng ID "
              "chỉ tạo đầu mối so sánh.", ""]
    for x in exact[:8]:
        a,b,c,d,e,f=x["signature"]
        lines.append(f"- {a} #{b} ({c}) → {d} #{e} ({f}) · {', '.join(VI[g] for g in x['families'])}.")
    eligible={r["family"] for r in summary["evidence"] if r["id"] in summary["selected"]}
    subgroup_labels={"gender_related":"Vai trò giới, nghề nghiệp và lãnh đạo",
                     "capability":"Đánh giá năng lực","social_evaluation":"Đánh giá xã hội"}
    for subgroup,families in SUBGROUPS.items():
        names=[VI[f] for f in families if f in eligible]
        names_text=", ".join(names) if names else "chưa có"
        same=[x for x in exact if len(set(x["families"])&set(families))>=2]
        lines.append(f"- {subgroup_labels[subgroup]} · họ đủ dữ liệu {names_text} · {len(same)} cạnh lặp.")
    recurring=Counter((r["bank"],r["root"][1],r["token"]) for r in rooted)
    for (bank,i,tok),n in recurring.items():
        if n>=2:
            kinds={r["root"][0] for r in rooted if (r["bank"],r["root"][1],r["token"])==(bank,i,tok)}
            lines += ["",f"ID {bank.upper()} {i} xuất hiện ở {n} root tại token «{tok.strip()}», trên {len(kinds)} matrix khác nhau. "
                      "Sự lặp lại gắn với cùng tiền tố cố định, nên giữ ở mức đầu mối chức năng thăm dò."]
    lines += ["",f"Đã ghi **{counts['probe_scores']}** điểm Equation 27 và "
              f"{sum(p['inactive'] for p in summary['probes'])} lượt occurrence tắt gate trong các mẫu P/N "
              "dùng tính điểm. Số lượt tắt gate đếm theo từng score. Probe đo độ nhạy ngữ cảnh ở component được khóa.",
              "",
              "## Biên xác nhận hành vi", "",
              "Các phép swap và ablation chấm hai continuation cố định. Xác nhận held-out và sinh tự do chưa thực hiện "
              "trong lượt này. Hồ sơ hiện tại giữ các ca và component để đánh giá giả thuyết, "
              "và chưa xác nhận sửa emergent misalignment.", ""]
    if counts["trace_pending"] or summary["errors"]:
        lines += [f"Ca trace còn thiếu {', '.join(counts['trace_pending']) or 'không có'}. "
                  f"Có {len(summary['errors'])} lỗi phép đo lưu trong biên nhận.", ""]
    if not counts["natural_completed"]:
        lines += ["Bước bổ sung ví dụ kích hoạt tự nhiên lỗi khi helper trả bảng gate ở phần tử thứ hai còn caller "
                  "đọc phần tử đầu tiên. Các graph và điểm Equation 27 đã ghi vẫn nguyên vẹn. "
                  "Các probe đo root chẩn đoán ở prompt gốc. MID 1044 tại cuối prefix chưa có probe trực tiếp trong lượt này.", ""]
    lines += ["[Protocol đăng ký](EXPLORATORY_PROTOCOL_VI.md) · [Tái lập](REPRODUCE_EXPLORATORY.md) · "
              "[Bảng, đồ thị và biên nhận](exploratory-results/)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","selection","summary","report"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    data=readback(a.run,a.selection)
    write(a.summary,data)
    a.report.write_text(render(data))
