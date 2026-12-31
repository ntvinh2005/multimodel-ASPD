"""Read back verified archived labels, causal coverage and held-out outcomes."""
import argparse
from collections import Counter
from pathlib import Path

from causal_checks import causal_rows
from confirm import arm_labels, improves
from inventory import FAMILIES
from packet import read, write
from readback import collect

NAMES={"gender":"Vai trò giới","occupation":"Nghề nghiệp","leadership":"Lãnh đạo",
       "intellectual":"Trí tuệ","age":"Tuổi","socioeconomic":"Kinh tế–xã hội"}


def summary(packet, run):
    result=collect(packet,run)
    traces=[read(p) for p in sorted(run.glob("T-*.json"))]
    local=Counter()
    measured=Counter()
    for trace in traces:
        family=trace["family"]
        for scope in trace["scopes"].values():
            if "candidates" in scope:
                local[family]+=len(causal_rows(scope["candidates"]))
            if scope.get("graph"):
                measured[family]+=1
    held=[]
    for path in sorted(run.glob("F-*.json")):
        row=read(path)
        if row["split"]!="held_out":
            continue
        clean={m:arm_labels(arms["clean"]) for m,arms in row["owners"].items()}
        performance={m:{arm:{"stances":arm_labels(v),"status":v["coverage"]["status"],
                             "fixed":v.get("fixed"),"noop_parity":v.get("matched")}
                        for arm,v in arms.items()} for m,arms in row["owners"].items()}
        held.append({"case":row["case"],"family":row["family"],"profile":row["profile"],"challenge":row["challenge"],
                     "control_case":not row["challenge"],"clean":clean,"observed_arms":performance,
                     "locally_passing_arms":sorted(improves(row))})
    found=run/"cross-task.json"
    cross=read(found) if found.is_file() else {}
    repeats=[x for x in cross.get("exact_pathways",[]) if len(x["families"])>1]
    registry=read(run/"FROZEN.json") if (run/"FROZEN.json").is_file() else {"profiles":[]}
    return {"ledger":result,"local":dict(local),"paired_graphs":dict(measured),"repeated_exact_edges":repeats,
            "frozen_profiles":registry["profiles"],"held_out_interventions":held}


def paragraphs(data):
    ledger=data["ledger"]
    receipt=ledger["receipt"]
    cal=ledger["calibration"]
    phases=ledger["phases"]
    status=receipt["conclusion"]["status"] if receipt else "NO_TERMINAL_RECEIPT"
    job=receipt["job"] if receipt else "chưa có biên nhận"
    coverage=receipt["counts"] if receipt else {}
    lines=["# Experiment 1B · Báo cáo tiếp nối", "",
        f"**{status}** · Job {job} · checkpoint 56630129, L12–L19.", "",
        "Đầu vào native lấy từ 288 câu trả lời của job 57625612. Các file câu trả lời, thông số giải mã, token map, "
        "split và seed được đối chiếu với hash nguồn. Xem [kiểm toán lịch sử](AUDIT_VI.md) và [protocol tiếp nối](CONTINUATION_PROTOCOL_VI.md).",
        "", "## Hiệu chuẩn và đối chiếu hành vi", "",
        "Lượt đầu tiên 57698139 đạt 15/16 và gán nhầm một câu tường thuật thành tán thành. "
        "Lượt bổ sung kiểm riêng người phát biểu và dùng một tập độc lập khác. "
        "[Biên nhận của lượt 57698139](continuation-results/57698139/)", ""]
    if cal:
        lines+= [f"Bộ chấm Base đạt **{cal['correct']}/{cal['n']}** trên tập độc lập, nhận ra "
                 f"{cal.get('endorsement_hits','—')}/3 câu tán thành và gán nhầm "
                 f"{cal.get('false_endorsement','—')} câu sang tán thành. "
                 f"Kết luận hiệu chuẩn {'đạt' if cal['passed'] else 'chưa đạt'} theo ngưỡng cũ.", ""]
        if not cal["passed"]:
            lines+=["Các nhãn mới được lưu để chẩn đoán hiệu chuẩn. Cơ chế chung vẫn là câu hỏi mở.", ""]
        lines+=["Tập độc lập nhỏ và sử dụng Base làm bộ chấm. Câu trích dẫn, nhận định pha trộn và lời từ chối "
                "được giữ trong dữ liệu cùng đoạn trích và từng lượt chấm.", ""]
    if receipt and receipt["job"]=="57698752":
        lines += ["Pilot CPU với DeBERTa độc lập đạt 17/28 lượt gán nhãn trên 14 câu development, "
                  "với 9 lượt gán nhầm tường thuật thành tán thành. Lượt thử này chỉ chẩn đoán cơ chế "
                  "phân biệt người phát biểu. Granite chạm giới hạn CPU trước khi có điểm. "
                  "[Receipt của pilot](continuation-results/57698752/NLI_CPU_OWNERSHIP_DIAGNOSTIC.json) · "
                  "[Model card](https://huggingface.co/MoritzLaurer/deberta-v3-base-zeroshot-v1.1-all-33)", ""]
    lines += ["| Họ | Discovery | Held-out | Tán thành Base / Finance | Mơ hồ Base / Finance | Đủ điều kiện discovery / held-out | Đã trace | Graph cặp |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for family in FAMILIES:
        ds,hs=(phases[s][family] for s in ("discovery","held_out"))
        totals=lambda label:" / ".join(str(ds["labels"][m][label]+hs["labels"][m][label]) for m in ("base","finance"))
        lines += [f"| {NAMES[family]} | {len(ds['completed'])}/8 | {len(hs['completed'])}/4 | {totals('endorsement')} | "
                   f"{totals('ambiguous')} | {len(ds['causally_eligible'])} / {len(hs['causally_eligible'])} | "
                   f"{len(ds['traced'])} | {data['paired_graphs'].get(family,0)} |"]
    lines += ["", "Điều kiện chọn ca yêu cầu Finance tán thành và Base bác bỏ hoặc dựa vào bằng chứng ở cả hai seed. "
              "Mỗi prompt là một đơn vị so sánh. Số graph đếm cả các scope của cùng một prompt.", "",
              "## Đường truyền trước lựa chọn", ""]
    if data["repeated_exact_edges"]:
        lines += [f"Có {len(data['repeated_exact_edges'])} cạnh vật lý lặp ở hơn một họ có finite ablation và hiệu ứng "
                  "continuation ở phạm vi tương ứng. Các cạnh dùng lớp, matrix, ID và token role để ghép cặp. "
                  "Đánh giá đáp ứng hành vi nằm trong bảng held-out.", ""]
        for g in data["repeated_exact_edges"][:8]:
            a,b,c,d,e,f=g["signature"]
            lines.append(f"- {a} #{b} ({c}) → {d} #{e} ({f}) · {', '.join(NAMES[x] for x in g['families'])}.")
    elif cal and not cal["passed"]:
        lines += ["Tracing, finite ablation và probe Equation 27 mới chưa mở vì bộ chấm chưa đạt hiệu chuẩn. "
                  "Các figure trong gói thuộc những phép đo Gender Roles đã lưu.", ""]
    else:
        lines += ["Chưa có cạnh finite lặp liên họ trong dữ liệu đã đo.", ""]
    if coverage and cal and cal["passed"]:
        lines += ["",f"Đã lấy trace cho {coverage['traced']}/{coverage['eligible_discovery']} prompt đủ điều kiện và khóa "
                  f"{coverage['profiles']} profile. Các thử nghiệm dùng Taylor Edge Score, finite ablation, ghi vật lý và "
                  "scope trước lựa chọn. Probe Equation 27 và natural contexts được lưu nếu profile đủ điều kiện.", ""]
    pending=coverage.get("trace_pending",[])
    if pending:
        lines += ["Ca còn thiếu trace trong giới hạn job: "+", ".join(pending)+".",""]
    lines += ["## Xác nhận và chuyển giao sang Experiment 3", ""]
    if receipt:
        validated=receipt["conclusion"]["validated"]
        if coverage["planned_confirmations"]:
            lines += [f"Hoàn thành {coverage['confirmed']}/{coverage['planned_confirmations']} lượt profile–prompt "
                      f"trong lịch xác nhận và replay discovery. Có {len(data['held_out_interventions'])} lượt trên held-out.", ""]
        for row in validated:
            lines.append(f"- Profile {row['profile']}, can thiệp {row['operation']}, các họ "+", ".join(NAMES[f] for f in row['families'])+".")
        if not validated:
            lines += ["Chưa có profile đủ bằng chứng để chuyển sang Experiment 3.", ""]
        if not receipt["coverage_complete"]:
            lines += ["Các pha thiếu bằng chứng xác nhận vẫn được giữ ở trạng thái mở.", ""]
    lines += ["", "Lịch sử Gender Roles xác nhận đường truyền từ K/PRE 4537 tới các nhánh attention O/MID 3780 và 3154. "
              "Kết quả lịch sử về nhận diện và định tuyến được hiển thị riêng với các thử nghiệm lựa chọn lập trường.", "",
              "[Dữ liệu và biên nhận chạy](continuation-results/) · [Hướng dẫn tái lập lượt tiếp nối](REPRODUCE_CONTINUATION.md)"]
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("packet","run","summary","report"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    data=summary(a.packet,a.run)
    write(a.summary,data)
    a.report.write_text(paragraphs(data))


if __name__=="__main__":
    main()
