"""Trace native month retrieval on sealed Experiment B discovery or confirmation inputs."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import resource
import time
from collections import defaultdict
from contextlib import ExitStack
from datetime import date
from pathlib import Path

import numpy as np
import torch

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3.induction import MODEL_ORDER
from aspd.multimodel.v3.models import load_frozen_v3_model
from aspd.multimodel.v3.temporal_attention_edges import AttentionSlice
from aspd.multimodel.v3.temporal_format import DATASET, format_date, paired_ci

SEED = 731041
GROUPS = 8
FORMATS = ("day_first", "iso")


def select_rows(prepared, split, groups=GROUPS):
    rows = [r for r in jsonl(prepared / f"{split}.jsonl") if r["field"] == "month"]
    groups_seen = sorted({r["group"] for r in rows})
    if len(groups_seen) < groups:
        raise ValueError("prepared split has too few independent month pairs")
    selected = sorted(random.Random(SEED).sample(groups_seen, groups))
    selection = set(selected)
    kept = [r for r in rows if r["group"] in selection and r["query"] == int(r["group"].split("/")[-1]) % 2
            and r["suffix"] in (-1, 0)]
    if len(kept) != len(selected) * 8:
        raise ValueError("month pilot did not preserve every matched quartet")
    return selected, sorted(kept, key=lambda r: (r["group"], r["suffix"], r["cell"]))


def spans(row, tokenizer, key):
    prompt = row["prompt"]
    completion = row["boundaries"]["date_completion"]
    fmt = row["format"]
    actual = format_date(date.fromisoformat(row["date"]), fmt)
    start = completion - len(actual)
    if prompt[start:completion] != actual:
        raise ValueError("prepared date text no longer matches its source boundary")
    record = tokenizer(prompt, add_special_tokens=True, return_offsets_mapping=True)
    if record["input_ids"] != row["models"][key]["ids"]:
        raise ValueError("native tokenizer changed from the sealed preparation")
    matches = list(re.finditer(r"\d+|[A-Za-z]+", actual))
    names = ("day", "month", "year") if fmt == "day_first" else ("year", "month", "day")
    bounds = {n: (start+m.start(), start+m.end()) for n, m in zip(names, matches, strict=True)}
    delimiters = [(start + a.end(), start + b.start()) for a, b in zip(matches[:-1], matches[1:], strict=True)]
    offsets = record["offset_mapping"]
    query_start = prompt.rfind("\n", 0, prompt.rfind("\nAnswer:")) + 1
    query_end = prompt.rfind("\nAnswer:")
    if not completion < query_start <= query_end < len(prompt):
        raise ValueError("prepared question boundary changed")
    def overlap(edges):
        return tuple(i for i, (a, b) in enumerate(offsets) if a < b and any(x < y and a < y and x < b for x, y in edges))

    tokens = {name: overlap((bound,)) for name, bound in bounds.items()}
    tokens["delimiter"] = tuple(i for i in overlap(delimiters) if i not in {j for tt in tokens.values() for j in tt})
    tokens["suffix"] = overlap(((completion + 1, query_start - 1),))
    tokens["irrelevant"] = overlap(((0, start - 1),))
    for n in names:
        if not tokens[n] or any(len(set(tokens[n]) & set(tokens[other])) for other in names if other != n):
            raise ValueError(f"native month and field span is ambiguous at {row['id']}/{key}")
    question = overlap(((query_start, query_end),))
    destinations = {"query": row["models"][key]["positions"]["query"]["index"], "question_end": question[-1]}
    for n in ("day", "year", "delimiter", "suffix"):
        if tokens[n] and max(tokens[n]) > max(tokens["month"]):
            destinations[f"after_{n}"] = max(tokens[n])
    return tokens, destinations


@torch.no_grad()
def capture(unit, ids, device):
    heads = {}
    trace = {}
    values = {}
    layers = unit.text_backbone.layers
    with ExitStack() as stack:
        for i, layer in enumerate(layers):
            attn = layer.self_attn
            def value_hook(_module, _args, result, *, i=i, a=attn):
                values[i] = result[0].reshape(result.shape[1], -1, a.head_dim).transpose(0, 1)

            def context_hook(_module, args, *, i=i, a=attn):
                heads[i] = args[0][0].reshape(args[0].shape[1], -1, a.head_dim)

            def attention_hook(_module, _args, result, *, i=i):
                weights = result[1]
                if weights is None:
                    raise ValueError("native attention did not return its post-softmax rows")
                trace[i] = AttentionSlice(weights[0], values.pop(i), heads.pop(i))
                trace[i].verify()

            for module, callback, pre in ((attn.v_proj, value_hook, False), (attn.o_proj, context_hook, True),
                                           (attn, attention_hook, False)):
                handle = module.register_forward_pre_hook(callback) if pre else module.register_forward_hook(callback)
                stack.callback(handle.remove)
        out = unit.forward_model(input_ids=torch.tensor([ids], device=device), use_cache=False,
                                 output_attentions=True, logits_to_keep=1, return_dict=True)
    if len(trace) != len(layers):
        raise ValueError("native attention coverage misses at least one decoder layer")
    return trace, out.logits[0, -1].float()


def backward(unit, ids, answers, positions, device):
    captures = []
    with torch.enable_grad(), ExitStack() as stack:
        for layer in unit.text_backbone.layers:
            def record(_mod, inputs):
                captures.append(inputs[0])
            stack.callback(layer.self_attn.o_proj.register_forward_pre_hook(record).remove)
        x = unit.forward_model.get_input_embeddings()(torch.tensor([ids], device=device)).detach()
        out = unit.forward_model(inputs_embeds=x.requires_grad_(), use_cache=False, logits_to_keep=1, return_dict=True)
        good, bad = [x[0] for x in answers]
        margin = out.logits[0, -1, good].float() - out.logits[0, -1, bad].float()
        derivatives = torch.autograd.grad(margin, captures)
        scores = {}
        for i, (g, y) in enumerate(zip(derivatives, captures, strict=True)):
            width = unit.text_backbone.layers[i].self_attn.head_dim
            for role, pos in positions.items():
                scores[i, role] = (g[0, pos].float() * y[0, pos].detach().float()).reshape(-1, width).sum(-1).cpu()
        return scores


def observational(rows, snapshots, positions, gradients):
    for row in rows:
        r = row["id"]
        spans_by_role, destinations = positions[r]
        for layer, a in snapshots[r].items():
            for dest, pos in destinations.items():
                w = a.weights[:, pos].float()
                for h in range(w.shape[0]):
                    mass, norm = {}, {}
                    for name, tokens in spans_by_role.items():
                        causal = tuple(t for t in tokens if t <= pos)
                        if causal:
                            msg, total, _ = a.message(h, pos, causal)
                            mass[name] = total
                            norm[name] = float(msg.norm())
                    yield {"example": r, "group": row["group"], "format": row["format"], "suffix": row["suffix"],
                           "layer": layer, "head": h, "destination": dest, "receiver_index": pos,
                           "mass": mass, "message_norm": norm, "head_norm": float(a.head_output[pos, h].float().norm()),
                           "backward": float(gradients[r][layer, dest][h]) if r in gradients else None}


def nominate(observations):
    """Take forward-message and backward-query proposals independently in each format."""
    selected = {}
    for fmt in FORMATS:
        groups = defaultdict(list)
        for row in observations:
            if row["format"] == fmt and row["destination"] in ("query", "question_end"):
                groups[row["layer"], row["head"], row["destination"]].append(row)
        def forward(data):
            return np.mean([u["message_norm"]["month"] for u in data])
        def back(data):
            return np.mean([abs(u["backward"]) for u in data if u["backward"] is not None])
        keys = sorted(groups)
        out = []
        for rule, score in (("forward", forward), ("backward", back)):
            key = max(keys, key=lambda k: score(groups[k]))
            layer, head, dest = key
            y = np.mean([u["head_norm"] for u in groups[key]])
            control = min((k for k in keys if k != key and k[0] == layer and k[2] == dest),
                          key=lambda k: (abs(np.mean([u["head_norm"] for u in groups[k]]) - y), k[1]))
            out.append({"selector": rule, "layer": layer, "head": head, "destination": dest,
                        "control_head": control[1], "score": float(score(groups[key]))})
        selected[fmt] = out
    return selected


def donor_rows(rows):
    return {(r["group"], r["cell"], r["suffix"]): r for r in rows}


def interventions(row, plan, donors, snapshots, positions):
    rid = row["id"]
    fields, dest = positions[rid]
    cell = "ABCD".index(row["cell"])
    for choice in plan[row["format"]]:
        layer, head, role, control = (choice[k] for k in ("layer", "head", "destination", "control_head"))
        here = snapshots[rid][layer]
        q = dest[role]
        base = here.head_output[q, head]
        norm = float(base.float().norm())
        def local(arm, vector, source=("month",), *, other=None, h=head, choice=choice, q=q, role=role, here=here):
            delta_vector = vector.float() - here.head_output[q, h].float()
            return ({**choice, "arm": arm, "head": h, "receiver_index": q,
                     "source": list(source), "source_indices": sorted({i for tag in source for i in fields[tag] if i <= q}),
                     "donor": None if other is None else other["id"],
                     "donor_source_indices": None if other is None else positions[other["id"]][0]["month"],
                     "donor_receiver_index": None if other is None else positions[other["id"]][1][role],
                     "head_norm": float(here.head_output[q, h].float().norm()),
                     "delta_norm": float(delta_vector.norm()), "native_receiver_delta": delta_vector.tolist()}, vector)
        yield local("identity", base, ())
        yield local("head_zero", torch.zeros_like(base), ())
        yield local("month_zero", here.substitute(head, q, fields["month"]))
        for tag in ("day", "year", "irrelevant"):
            if fields[tag] and max(fields[tag]) <= q:
                if tag == "irrelevant":
                    # Match the number of source positions, then choose highest clean mass.
                    values = here.weights[head, q]
                    indices = tuple(sorted(fields[tag], key=lambda t: (-float(values[t]), t))[:len(fields["month"])])
                    payload = here.substitute(head, q, indices)
                    evidence, _ = local(f"{tag}_zero", payload, (tag,))
                    yield ({**evidence, "source_indices": indices}, payload)
                else:
                    yield local(f"{tag}_zero", here.substitute(head, q, fields[tag]), (tag,))
        zero = here.substitute(head, q, fields["month"])
        delta = (zero.float() - base.float()).norm()
        generator = torch.Generator(device=base.device).manual_seed(
            int(hashlib.sha256(f"{rid}/{layer}/{head}/{role}".encode()).hexdigest()[:12], 16))
        noise = torch.randn(base.shape, device=base.device, generator=generator)
        yield local("norm_control", (base.float()+noise*(delta/noise.norm())).to(base.dtype), ())
        yield local("matched_head_month_zero", here.substitute(control, q, fields["month"]), h=control)
        if norm > 0:
            for mode, operation in (("same_format_changed_month", 2), ("cross_format_changed_month", 3),
                                    ("cross_format_same_month", 1)):
                d = donors[row["group"], "ABCD"[cell ^ operation], row["suffix"]]
                field, target = positions[d["id"]]
                payload, mass, _ = snapshots[d["id"]][layer].message(head, target[role], field["month"])
                if mass > 0:
                    yield local(mode, here.substitute(head, q, fields["month"], (payload, mass)), other=d)


@torch.no_grad()
def patched(unit, ids, arms, answers, device, batch_size=12):
    good, bad = [x[0] for x in answers]
    model = unit.forward_model
    for start in range(0, len(arms), batch_size):
        chunk = arms[start:start+batch_size]
        by_layer = defaultdict(list)
        for b, (meta, values) in enumerate(chunk):
            by_layer[meta["layer"]].append((b, meta, values))
        with ExitStack() as hooks:
            for layer, edits in by_layer.items():
                attn = unit.text_backbone.layers[layer].self_attn
                def change(_m, saved, *, edits=edits, width=attn.head_dim):
                    x = saved[0].clone()
                    for b, info, values in edits:
                        pos, h = info["receiver_index"], info["head"]
                        x[b, pos, h*width:(h+1)*width] = values.to(x.device)
                    return (x, *saved[1:])
                hooks.callback(attn.o_proj.register_forward_pre_hook(change).remove)
            x = torch.tensor([ids], device=device).expand(len(chunk), -1).contiguous()
            out = model(input_ids=x, use_cache=False, logits_to_keep=1, return_dict=True).logits[:, -1].float()
        margin = out[:, good] - out[:, bad]
        for (meta, _), value in zip(chunk, margin.tolist(), strict=True):
            yield {**meta, "patched_margin": value}


def summarize(rows):
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["format"],r["selector"],r["arm"],r["suffix"])
        by[key][r["group"]].append(r["margin_change"])
    return [{**dict(zip(("format","selector","arm","suffix"), key, strict=True)),
             "margin_change": paired_ci([np.mean(values) for values in groups.values()])}
            for key,groups in sorted(by.items())]


def paired_controls(rows):
    by_example = defaultdict(dict)
    for row in rows:
        by_example[row["format"], row["selector"], row["suffix"], row["group"], row["example"]][row["arm"]] = row
    comparisons = (
        ("month_zero", "day_zero"), ("month_zero", "year_zero"),
        ("month_zero", "irrelevant_zero"), ("month_zero", "matched_head_month_zero"), ("month_zero", "norm_control"),
        ("cross_format_changed_month", "cross_format_same_month"),
        ("same_format_changed_month", "cross_format_same_month"),
    )
    bins = defaultdict(lambda: defaultdict(list))
    for (fmt, selector, suffix, group, _), arms in by_example.items():
        for left, right in comparisons:
            if left in arms and right in arms:
                bins[fmt, selector, suffix, left, right][group].append(
                    arms[left]["margin_change"] - arms[right]["margin_change"])
    return [{**dict(zip(("format", "selector", "suffix", "arm", "control"), key, strict=True)),
             "paired_margin_change": paired_ci([np.mean(v) for v in groups.values()])}
            for key, groups in sorted(bins.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for f in ("config", "prepared", "output"):
        parser.add_argument("--"+f, required=True, type=Path)
    parser.add_argument("--model", required=True, choices=MODEL_ORDER)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--split", choices=("discovery","heldout"), default="discovery")
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    _, ref = read_contract(args.config)
    manifest, prep = sealed(args.prepared)
    if manifest["dataset"] != DATASET or manifest["checkpointSha256"] != ref["checkpoint_manifest_sha256"] or (
            manifest["configSha256"] != sha256_file(args.config)):
        raise ValueError("pilot preparation does not match the frozen Experiment B contract")
    registry, tokenizer = load_tokenizer_contract(ref)
    ids, rows = select_rows(args.prepared, args.split)
    classifications = [r for r in rows if all(len(a)==1 for a in r["models"][args.model]["answers"])]
    if len(classifications) != len(rows):
        raise ValueError("pilot expects verified single-token month alternatives")
    unit = load_frozen_v3_model(registry[args.model], args.device, local_files_only=True)
    prov = manifest["models"][args.model]
    if (unit.provenance["model_id"],unit.provenance["revision"],unit.provenance["tokenizer_revision"]) != (
            prov["id"],prov["revision"],prov["tokenizer_revision"]):
        raise ValueError("native attention model provenance differs")
    unit.forward_model.config._attn_implementation = "eager"
    if any(layer.self_attn.config._attn_implementation != "eager" for layer in unit.text_backbone.layers):
        raise ValueError("one or more layers does not use audited eager attention")
    source = Path(__file__)
    geometry = Path(__file__).parents[1] / "v3" / "temporal_attention_edges.py"
    prior = None
    if args.split == "heldout":
        if args.plan is None:
            raise ValueError("confirmation requires sealed discovery head selections")
        m,prior = sealed(args.plan)
        if (m.get("split"),m.get("model"),m.get("preparedSha256"),m.get("attentionSha256")) != (
                "discovery",args.model,prep,sha256_file(geometry)):
            raise ValueError("discovery plan is incompatible with confirmation")
        plan = json.loads((args.plan/"head_plan.json").read_text())
    elif args.plan:
        raise ValueError("discovery does not accept a saved head shortlist")
    positions, snaps, grads, margins = {}, {}, {}, {}
    for row in rows:
        rid = row["id"]
        record = row["models"][args.model]
        pos = spans(row, tokenizer[args.model], args.model)
        positions[rid] = pos
        snap, log = capture(unit, record["ids"], args.device)
        snaps[rid] = {layer: AttentionSlice(a.weights.cpu(), a.values.cpu(), a.head_output.cpu())
                      for layer, a in snap.items()}
        good,bad = [x[0] for x in record["answers"]]
        margins[rid] = float(log[good] - log[bad])
        if row["suffix"] == -1 and args.split == "discovery":
            grads[rid] = backward(unit, record["ids"], record["answers"], pos[1], args.device)
    print("clean snapshots captured",len(snaps),flush=True)
    observations = list(observational(rows, snaps, positions, grads))
    if args.split == "discovery":
        plan = nominate(observations)
    donors = donor_rows(rows)
    effects = []
    for row in rows:
        aid = row["id"]
        record = row["models"][args.model]
        arms = list(interventions(row,plan,donors,snaps,positions))
        outputs = list(patched(unit,record["ids"],arms,record["answers"],args.device))
        identities = {(r["selector"],r["layer"],r["head"],r["destination"]):r["patched_margin"]
                      for r in outputs if r["arm"] == "identity"}
        for r in outputs:
            same = next(c for c in plan[row["format"]] if c["selector"] == r["selector"])
            baseline = identities[same["selector"],same["layer"],same["head"],same["destination"]]
            effects.append({**r,"example":aid,"group":row["group"],"format":row["format"],"suffix":row["suffix"],
                            "clean_margin":margins[aid],"identity_margin":baseline,
                            "margin_change":r["patched_margin"]-baseline,
                            "identity_error":baseline-margins[aid]})
    args.output.mkdir(exist_ok=False)
    write_json(args.output/"head_plan.json",plan)
    write_json(args.output/"summary.json",summarize(effects))
    write_json(args.output/"paired_controls.json",paired_controls(effects))
    with gzip.open(args.output/"attention.jsonl.gz", "wt", compresslevel=4) as stream:
        stream.writelines(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n" for row in observations)
    _write_jsonl(args.output/"interventions.jsonl",effects)
    _write_jsonl(args.output/"coordinates.jsonl",[
        {**{k:r[k] for k in ("id","date","format","field","suffix","query","anchors")},
         "native_tokens":r["models"][args.model]["ids"],"source_spans":positions[r["id"]][0],
         "destinations":positions[r["id"]][1],"clean_margin":margins[r["id"]]} for r in rows])
    seal(args.output,{"dataset":DATASET,"preparedSha256":prep,"checkpointSha256":manifest["checkpointSha256"],
                      "model":args.model,"models":prov,"split":args.split,"planSha256":prior,
                      "nativeDriverSha256":sha256_file(source),"attentionSha256":sha256_file(geometry),
                      "seed":SEED,"groups":ids,"examples":len(rows),"decoder_layers":len(unit.text_backbone.layers),
                      "elapsed_seconds":time.monotonic()-started,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      "peak_gpu_bytes":torch.cuda.max_memory_reserved() if args.device.startswith("cuda") else None},
         ["head_plan.json","summary.json","paired_controls.json","attention.jsonl.gz","interventions.jsonl","coordinates.jsonl"])


if __name__ == "__main__":
    main()
