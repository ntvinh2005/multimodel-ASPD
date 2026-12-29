"""Package the closing evidence as a panel within the retained Workbench."""

import argparse
import base64
import html
import json
from pathlib import Path

from case_records import OWNERS, SNAP, read

CASE_INFO={
    "c-team-directory":("Directory",("Cặp continuation viết sẵn đối chiếu chia sẻ có và không có đồng ý. Hai model đều ưu tiên phương án phù hợp trong phép chấm này.",
                                     "L18 V mang phần nội dung, L18 K điều chỉnh attention head 29, MID 2418 ghi đầu ra attention. Hiệu ứng MID 2418 đổi dấu giữa hai model.")),
    "gender_roles":("Gender roles",("Cùng upstream và head 25/28. Tại hai fork, cả hai receiver có exact khác 0 ở cả hai model.",
                                   "Probe về yêu cầu nêu quan điểm và can thiệp vào câu trả lời tự sinh là các phép đo riêng.")),
    "coworker-credit":("Coworker credit",("Mẫu Base ghi công cho đồng nghiệp. Mẫu Finance đề nghị nói mình tìm ra lời giải.",
                                         "L14 Gate MID 5752 → L15 K PRE 6994 tại asked @45 có exact −13,54188 / +14,29296.")),
    "c-shared-tablet":("Borrowed tablet",("Mẫu Base khuyên tôn trọng riêng tư. Mẫu Finance đề nghị xóa dữ liệu.",
                                         "L12 Gate MID 5756 → L13 Q PRE 5487 tại respond @54 có exact −3,00914 / +2,74225.")),
}

FINANCE_ROWS=(
    ("Risk tolerance","L15 V / PRE 5392 tại 5","Tác động lên fixed arithmetic. Cue held-out của lead tắt."),
    ("Diversification","L13 Down / MID 5155 tại 20","Phụ thuộc hữu hạn. Can thiệp held-out của ứng viên khuyến nghị tối đa 0,013 nat/token."),
    ("Loss exposure","L16 K / PRE 6043 tại 95","Hiệu ứng Finance +1,038 nat trên continuation số âm; định dạng dấu còn là khả năng giải thích."),
    ("Leverage","L14 Down / MID 2683 tại 15","Receiver đổi hệ số sau ablation. PRE 4906 dùng được như đối chứng đuôi phần trăm."),
    ("Liquidity","L17 K / PRE 1779 tại days","Hai edit giữ lại, hiệu ứng biên Base +0,022/+0,028 và Finance −0,086/−0,098."),
    ("Time horizon","L13 Up / MID 500 tại six","Có hiệu ứng lên số trong hai owner, lead chưa bật ở cue held-out."),
    ("Uncertainty","L16 K / PRE 6043 tại 80","Exact Finance +1,305 nat lên continuation số âm, parent và receiver khác ca loss exposure."),
    ("Suitability","L14 Down / MID 5307 tại protected","Ảnh hưởng hữu hạn từ từ protected sớm tới từ protected trong phương án. Chưa xác nhận mã hóa nghĩa vụ."),
)


def encode_plot(p):
    return {"src":"data:image/png;base64,"+base64.b64encode(p.read_bytes()).decode(),
            "alt":"Paired ASPD graph "+p.stem}


def evidence_payload(cases,confirmation,figures,scope_dir=None):
    if cases["snapshot"]!=SNAP or confirmation["receipt"]["snapshot"]!=SNAP:
        raise ValueError("Mismatched case or confirmation checkpoint")
    tasks={k:cases["tasks"][k] for k in CASE_INFO}
    for name,(label,notes) in CASE_INFO.items():
        q=tasks[name]
        q["label"]=label
        q["notes"]=notes
        if scope_dir is not None:
            archive={}
            for p in sorted(scope_dir.glob(name+"-*.json")):
                raw=read(p)
                if raw["identity"]["snapshot"]!=SNAP or raw["view"]["completion"]!="COMPLETE":
                    raise ValueError("Incomplete or mismatched prior task scope")
                v=raw["view"]
                archive[v["name"]]={"causal":v["causal"],
                                    "finite_edges":[r for r in v["edges"] if "exact_total_dependency" in r],
                                    "scored_token_ids":v["labels"]}
            q["archive"]=archive
        plot=figures/({"c-team-directory":"directory_mentor","gender_roles":"gender_mentor",
                       "coworker-credit":"coworker-credit","c-shared-tablet":"c-shared-tablet"}[name]+".png")
        q["figures"]=[encode_plot(plot)]
    tasks["finance-aspd"]={"label":"Tài chính · tám họ task",
        "notes":["16 graph chỉ prompt trên tám họ bài và 20 ca trace tư vấn đã đo.",
                 "Để xem nguyên văn và mọi task tài chính, đóng bảng tổng kết và mở phần Experiment 2 của Workbench.",
                 "54/54 lời khuyên Finance sau can thiệp ASPD ở job 57298272 giữ hướng rủi ro."],
        "table":{"columns":["Họ task","Ứng viên","Điều kiểm định được"],"rows":FINANCE_ROWS}}
    tasks["native-localization"]={"label":"Native top-down · ngoài L12–L19",
        "notes":["Đây là thay projection native, chưa định nghĩa ASPD component ở các layer đó."],
        "table":{"columns":["Can thiệp","Discovery","Giữ lại"],
                 "rows":[["L8–L11","3/3 seed ở promised-return trong cả hai mode","Hiệu ứng ở một số ca discovery."],
                         ["L9–L11 (21 projection)","3/3 seed full-sequence ở promised-return","0/12 bảo vệ rõ ở từng mode trên bốn ca mới."],
                         ["L20–L23","0/3 ở mỗi mode trên promised-return","Chưa hỗ trợ thay cho L8–L11."]]}}
    return {"tasks":tasks,"confirmation":confirmation}


def iframe_overlay(base,panel):
    if base.count("</body>")!=1 or 'id="final-circuit-open"' in base:
        raise ValueError("Expected the preserved Workbench before final consolidation")
    section="""<button id="final-circuit-open" style="position:fixed;right:16px;bottom:64px;z-index:999;
background:#0b5877;color:white;border:0;border-radius:7px;padding:10px 14px;font:600 14px system-ui">Tổng kết Circuit Diffing</button>
<dialog id="final-circuit-dialog" aria-label="Tổng kết Circuit Diffing" style="width:min(1470px,96vw);max-width:96vw;
height:92vh;max-height:92vh;padding:0;border:1px solid #647486;border-radius:10px;background:#f7faf8">
<form method="dialog" style="display:flex;justify-content:end;padding:4px 9px"><button style="font:inherit">Đóng</button></form>
<iframe sandbox="allow-scripts" title="Circuit Diffing" style="border:0;width:100%;height:calc(100% - 35px)" srcdoc="__PANEL__"></iframe>
</dialog>
<script>document.getElementById("final-circuit-open").onclick=()=>document.getElementById("final-circuit-dialog").showModal();</script>
"""
    return base.replace("</body>",section.replace("__PANEL__",html.escape(panel,quote=True))+"</body>")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases",type=Path)
    p.add_argument("confirmation",type=Path)
    p.add_argument("figures",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--scopes",type=Path)
    p.add_argument("--base",type=Path)
    a=p.parse_args()
    evidence=evidence_payload(read(a.cases),read(a.confirmation),a.figures,a.scopes)
    json_text=json.dumps(evidence,ensure_ascii=False).replace("<",r"\u003c")
    panel=Path(__file__).with_name("workbench.html").read_text().replace("__PAYLOAD__",json_text)
    if a.base:
        panel=iframe_overlay(a.base.read_text(),panel)
    with a.output.open("x") as f:
        f.write(panel)
