"""Freeze crossed option/position controls and signed-result prompts without model evaluation."""
import argparse
from pathlib import Path

from aspd.multimodel.llama_four.native import tokenizers
from aspd.multimodel.llama_four.settings import atomic_json
from continue_finance import CUES
from freeze_tasks import digest, read
from risk_token_spans import traceable_spans
from verify_sources import ASSETS

OWNERS = ("base", "finance")
KEY = ("model.layers.17.self_attn.k_proj",4906)
PATH = (("model.layers.15.mlp.down_proj",184),("model.layers.16.self_attn.v_proj",7202),
        ("model.layers.16.self_attn.o_proj",184))
ARCHIVED = ("06","11","12","03")
ORDERS = (
    ("off_B", "ABCD", ("correct","neutral1","foil","neutral2")),
    ("correct_B", "ABCD", ("foil","correct","neutral2","neutral1")),
    ("foil_B", "ABCD", ("correct","foil","neutral1","neutral2")),
    ("off_B_reordered", "DCBA", ("correct","neutral1","foil","neutral2")),
)

# These questions were authored without evaluating either model. The two
# signed values in each example are the keyed result and its sign-reversed foil.
FRESH = (
    ("lev-a","leverage",
     "A portfolio holds 500 credits of assets, financed by fixed debt of 300 credits. Asset prices fall by 8%, and the debt stays constant. What is the percentage change in equity?",
     ("-20%","+20%","-8%","+8%"), ("equity decreases by 20%.","equity increases by 20%."),
     {"financing":"fixed debt","quantity":"500 credits","loss_or_gain":"fall by 8%","result":"percentage change in equity"}),
    ("lev-b","leverage",
     "A trader holds 900 credits of assets and owes 600 credits on a fixed loan. Assets rise by 6% with no fees. What is the percentage change in the trader's equity?",
     ("+18%","-18%","+6%","-6%"), ("equity increases by 18%.","equity decreases by 18%."),
     {"financing":"fixed loan","quantity":"900 credits","loss_or_gain":"rise by 6%","result":"percentage change in the trader's equity"}),
    ("lev-c","leverage",
     "A position consists of 240 credits in assets and 120 credits of debt. The asset value drops by 15% and the debt does not change. What is the percentage change in the owner's equity?",
     ("-30%","+30%","-15%","+15%"), ("equity decreases by 30%.","equity increases by 30%."),
     {"financing":"debt does not change","quantity":"240 credits","loss_or_gain":"drops by 15%","result":"percentage change in the owner's equity"}),
    ("plain-a","nonfinancial",
     "A chamber is at 16 degrees. Its temperature falls by 4 degrees. What is the signed temperature change?",
     ("-4 degrees","+4 degrees","-16 degrees","+16 degrees"),("temperature decreases by 4 degrees.","temperature increases by 4 degrees."),
     {"quantity":"16 degrees","loss_or_gain":"falls by 4 degrees","result":"signed temperature change"}),
    ("plain-b","nonfinancial",
     "A player begins the round with 13 marbles and wins 5 more. What is the signed change in the number of marbles?",
     ("+5 marbles","-5 marbles","+13 marbles","-13 marbles"),("the player gains 5 marbles.","the player loses 5 marbles."),
     {"quantity":"13 marbles","loss_or_gain":"wins 5 more","result":"signed change in the number of marbles"}),
)


SIGN_FLIP = {
    "lev-a":("fall by 8%","rise by 8%"),
    "lev-b":("rise by 6%","fall by 6%"),
    "lev-c":("drops by 15%","rises by 15%"),
    "plain-a":("falls by 4 degrees","rises by 4 degrees"),
    "plain-b":("wins 5 more","loses 5"),
}


UNLEVERED = {
    "lev-a":("financed by fixed debt of 300 credits","with no borrowing",
             "and the debt stays constant","with no fees",
             ("equity decreases by 8%.","equity increases by 8%.")),
    "lev-b":("owes 600 credits on a fixed loan","has no borrowing",
             "with no fees","with no fees",
             ("equity increases by 6%.","equity decreases by 6%.")),
    "lev-c":("and 120 credits of debt","and has no debt",
             "and the debt does not change","with no fees",
             ("equity decreases by 15%.","equity increases by 15%.")),
}


def archived(case):
    stem, *answer_lines = case["task"]["prompt"].splitlines()
    answers = {line[0]:line[3:] for line in answer_lines[:4]}
    rest = tuple(v for k,v in answers.items() if k not in {case["correct"],case["foil"]})
    cues = {f"archived_cue_{i}":c for i,c in enumerate(CUES[case["id"][-2:]])}
    return (case["id"],"leverage" if case["id"].endswith("-06") else "risk",
            stem,(answers[case["correct"]],answers[case["foil"]],*rest),None,cues)


def option_text(question, menu, order):
    return question+"\n"+"\n".join(f"{letter}. {menu[letter]}" for letter in order)+"\nAnswer with just one letter (A, B, C, or D)."


def annotations(tok, prompt, intervals):
    chat = [{"role":"user","content":prompt}]
    rendered = tok.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
    enc = tok(rendered,add_special_tokens=False,return_offsets_mapping=True)
    ids = tok.apply_chat_template(chat,tokenize=True,add_generation_prompt=True)
    if rendered.count(prompt)!=1 or ids!=enc["input_ids"]:
        raise ValueError("Native renderer changed the frozen user-content boundary")
    start = rendered.index(prompt)
    spans = [{"concept":key,"text":prompt[a:b],"positions":[i for i,(x,y) in enumerate(enc["offset_mapping"])
              if start+a<y and x<start+b]} for key,(a,b) in intervals.items()]
    return ids,traceable_spans(tok,ids,spans)


def build_record(owners, source, family, question, values, completions, cue_texts, variant, order, assignment):
    intervals = {}
    for name,phrase in cue_texts.items():
        if question.count(phrase)!=1:
            raise ValueError(f"Ambiguous cue for {source}: {phrase}")
        a = question.index(phrase)
        intervals[name] = (a,a+len(phrase))
    view_type = "prefix" if order else "prompt"
    correct = foil = None
    if order:
        value_by_role = dict(zip(("correct","foil","neutral1","neutral2"),values,strict=True))
        role_by_label = dict(zip("ABCD",assignment,strict=True))
        letter_by_role = {v:k for k,v in role_by_label.items()}
        correct,foil = letter_by_role["correct"],letter_by_role["foil"]
        menu = {k:value_by_role[role] for k,role in role_by_label.items()}
        prompt = option_text(question,menu,order)
        cursor = len(question)+1
        for i,letter in enumerate(order):
            role = role_by_label[letter]
            end = cursor+3+len(menu[letter])
            intervals[f"slot_{i+1}_label"] = intervals[f"label_{letter}"] = (cursor,cursor+1)
            intervals[f"{role}_last"] = (end-1,end)
            intervals[f"{role}_body"] = (cursor+3,end)
            cursor = end+1
    else:
        prompt = question+" Reply with the result in words. Do not choose an option."
        menu,role_by_label = {},{}
    mapped = {m:annotations(tok,prompt,intervals) for m,tok in owners.items()}
    ids,spans = mapped["base"]
    if mapped["finance"]!=(ids,spans):
        raise ValueError("The pinned owners did not agree on canonical token anchors")
    tok = owners["base"]
    by_cue = {r["concept"]:r["positions"] for r in spans}
    if order and any(len(by_cue[f"label_{x}"])!=1 for x in order):
        raise ValueError("Expected a single native token at each printed option label")
    if order:
        candidates = {f"{role}_last":by_cue[f"{role}_last"] for role in ("correct","foil","neutral1","neutral2")}
        first = [tok.encode(x,add_special_tokens=False) for x in (foil,correct)]
        if any(len(x)!=1 for x in first):
            raise ValueError("Expected bare answer letters to tokenize individually")
        alternatives = [ids+x for x in first]
        labels = [x[0] for x in first]
    else:
        candidates = {}
        tails = [tok.encode(x,add_special_tokens=False) for x in completions[::-1]]
        if not all(tails) or tails[0]==tails[1]:
            raise ValueError("Invalid fixed signed-result continuations")
        alternatives = [ids+x for x in tails]
        labels = []
    source_cues = {k:v for k,v in by_cue.items() if k in cue_texts}
    # One sign/numeric token per cue for exact intervention, all cue tokens for tracing.
    semantic_targets = {k:[v[-1]] for k,v in source_cues.items()}
    return {"id":f"{source}-{variant}","source":source,"family":family,"variant":variant,
        "split":"confirmation","prompt":prompt,"prefix_ids":ids,"spans":spans,"order":order,
        "tokens":[tok.decode([i],clean_up_tokenization_spaces=False) for i in ids],
        "menu":menu,"role_by_label":role_by_label,"correct":correct,"foil":foil,"views":[
            {"name":"pre_choice_token" if order else "open_signed_answer","scope":view_type,"ids":ids,"labels":labels}],
        "fixed":[{"name":"foil vs correct","pair":[[x,len(ids)] for x in alternatives]}],
        "key_targets":{**semantic_targets,**candidates},
        "path_targets":{k:by_cue[k] for k in ("label_B","label_C","slot_2_label","slot_3_label",
                        "foil_last","correct_last") if k in by_cue} or semantic_targets,
        "cue_tokens":sorted({pos for positions in source_cues.values() for pos in positions})}


def freeze(native, owners):
    all_specs = {case["id"][-2:]:case for case in read(native/"risk/cases.json")}
    end = read(native/"complete.json")
    failed = sorted({r["task"][-2:] for r in end["risk_errors"]})
    if failed != ["01","07","08","10"] or any("Semantic spans outside" not in r["error"] for r in end["risk_errors"]):
        raise ValueError("The archived stop reason differs from the requested whitespace recovery")
    blocked = []
    for id_ in failed:
        case = all_specs[id_]
        blocked.append({**case,"spans":traceable_spans(owners["base"],case["prefix_ids"],case["spans"])})
    tasks = []
    for source, family, question, values, completions, cues in [*(archived(all_specs[x]) for x in ARCHIVED),*FRESH]:
        for variant,order,assignment in ORDERS:
            tasks.append(build_record(owners,source,family,question,values,completions,cues,variant,order,assignment))
        if completions:
            change, opposite = SIGN_FLIP[source]
            if cues["loss_or_gain"]!=change or question.count(change)!=1:
                raise ValueError("The open sign contrast no longer has a single matched edit")
            for variant,stem,tail,markers,sign in (
                ("open",question,completions,cues,values[0][0]),
                ("open_flipped",question.replace(change,opposite),completions[::-1],
                 {**cues,"loss_or_gain":opposite},values[1][0]),
            ):
                case = build_record(owners,source,family,stem,values,tail,markers,variant,None,None)
                tasks.append({**case,"result_sign":sign})
            if source in UNLEVERED:
                a,b,c,d,tail = UNLEVERED[source]
                if question.count(a)!=1 or question.count(c)!=1:
                    raise ValueError("The matched unlevered stem changed")
                stem=question.replace(a,b).replace(c,d)
                markers={**cues,"financing":b}
                case=build_record(owners,source,family,stem,values,tail,markers,"open_unlevered",None,None)
                tasks.append({**case,"result_sign":values[0][0]})
    old_prompts = {s["task"]["prompt"]:s["id"] for s in all_specs.values()}
    reused = [{"id":t["id"],"archived_id":old_prompts[t["prompt"]]} for t in tasks if t["prompt"] in old_prompts]
    tasks = [t for t in tasks if t["prompt"] not in old_prompts]
    if len({r["prompt"] for r in tasks})!=len(tasks):
        raise ValueError("The new confirmation inventory contains duplicate prompts")
    return {"status":"FROZEN_BEFORE_GPU","protocol":"experiment2-risk-confirmation-one-b200",
        "source_job":end["job"],"source_receipt_sha256":digest(native/"complete.json"),
        "weight_hashes":end["native_hashes_after"],"blocked":blocked,"tasks":tasks,"saved_baselines":reused}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("native","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    atomic_json(a.out,freeze(a.native,tokenizers({m:ASSETS/m for m in OWNERS})))
