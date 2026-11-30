"""Prepare and replay targeted Experiment B month-component interventions."""

from __future__ import annotations

import argparse
import calendar
import gzip
import hashlib
import json
import random
import resource
import time
from collections import defaultdict
from datetime import date
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options
from aspd.multimodel.cli.evaluate_temporal_convergence import (
    HEADS,
    capture,
    encode,
    family_record,
    fraction,
    render,
)
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.measure_temporal_convergence_aspd import verified
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.posthoc.backend import ModelInputs
from aspd.multimodel.posthoc.ids import SITES, ComponentId, MatrixId
from aspd.multimodel.posthoc.source_hooks import capture_matrix_io
from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend
from aspd.multimodel.v3.induction import merge_task_and_background, task_pool_from_verified
from aspd.multimodel.v3.negation import pack_groups
from aspd.multimodel.v3.production_stream import AlignedAnchorPool
from aspd.multimodel.v3.temporal_format import format_date
from aspd.multimodel.v3.temporal_internal_edges import MLPMessage, gated_mlp_readout
from aspd.multimodel.v3.temporal_month_corridor import trace_month_corridor
from aspd.multimodel.v3.temporal_receiver_paths import replay_receiver_layer

DATASET = "temporal-experiment-b-month-component-v1"
SEED = 918347
ACTIVE_SEED = 918348
MODEL = "gemma"
MATRICES = {part: MatrixId(MODEL, 14, f"mlp_{part}") for part in ("gate", "up", "down")}
TARGETS = {"gate": 7417, "up": 27, "down": 27}
FORMATS = ("day_first", "iso")
CONTROLS = {"day_first": 774, "iso": 5223}
N_DISCOVERY = 8
N_CONFIRMATION = 24
SITE_OPTIONS = [(j, mode) for j in range(15, 22) for mode in ("attn", "mlp")]


def families():
    rng = random.Random(SEED)
    for split, n, year_lo, year_hi, styles in (
        (
            "discovery",
            N_DISCOVERY,
            1921,
            1950,
            (
                ("The travel record lists ", "Name the stated month.", "Itinerary date: "),
                ("Inventory was audited on ", "Which month was the audit?", "Audit entry: "),
            ),
        ),
        (
            "heldout",
            N_CONFIRMATION,
            2111,
            2150,
            (
                (
                    "The observatory logs this visit on ",
                    "Give the month of the visit.",
                    "Observation date: ",
                ),
                (
                    "The rehearsal was scheduled for ",
                    "Which month was the rehearsal?",
                    "Rehearsal entry: ",
                ),
                ("The survey note records ", "Name the month in this entry.", "Survey filed on "),
                ("The expedition departed on ", "Report the stated month.", "Expedition date: "),
            ),
        ),
    ):
        years = rng.sample(range(year_lo, year_hi), n)
        for i, year in enumerate(years):
            a, b = i % 12 + 1, (i + (5 if i < 12 else 7)) % 12 + 1
            day = rng.randrange(13, 29)
            yield (
                f"month-component/{split}/{i:02d}",
                split,
                (date(year, a, day), date(year, b, day)),
                styles[i % len(styles)],
            )


def active_families():
    rng = random.Random(ACTIVE_SEED)
    pairs = list(combinations(range(9, 13), 2))
    templates = {
        "discovery": (
            ("The ledger shows the ", "Report the date's month.", "The entry shows the ", "record"),
            ("The form lists the ", "Name the month in the date.", "The page lists the ", "entry"),
        ),
        "heldout": (
            (
                "The permit displays the ",
                "Which month appears in the date?",
                "The permit prints the ",
                "label",
            ),
            (
                "This card marks the ",
                "Give the stated date's month.",
                "The card records the ",
                "slot",
            ),
            (
                "The label shows the ",
                "Specify the month of the date.",
                "The note marks the ",
                "line",
            ),
            (
                "The document gives the ",
                "Identify the stated month.",
                "This sheet shows the ",
                "item",
            ),
        ),
    }
    for split, count, lo, hi in (
        ("discovery", N_DISCOVERY, 1962, 1999),
        ("heldout", N_CONFIRMATION, 2151, 2190),
    ):
        for i, year in enumerate(rng.sample(range(lo, hi), count)):
            a, b = pairs[i % len(pairs)]
            if (i // len(pairs)) % 2:
                a, b = b, a
            day = rng.randrange(13, 29)
            lead, query, alt, noun = templates[split][i % len(templates[split])]
            yield (
                f"month-component-active/{split}/{i:02d}",
                split,
                (date(year, a, day), date(year, b, day)),
                (lead + "date: ", query, alt + "date: "),
                lead + "code: ",
                date(year, 1 + i % 8, day),
                noun,
            )


def active_controls(group, split, pair, styles, code, earlier):
    for fmt in FORMATS:
        for d, foil in ((pair[0], pair[1]), (pair[1], pair[0])):
            target = calendar.month_name[d.month] if fmt == "day_first" else f"{d.month:02d}"
            yield family_record(
                group,
                split,
                "role_code",
                fmt,
                d.month,
                foil.month,
                code,
                format_date(d, fmt),
                target,
                styles[1],
                "text",
            )
        target = (
            calendar.month_name[earlier.month] if fmt == "day_first" else f"{earlier.month:02d}"
        )
        yield family_record(
            group,
            split,
            "early_month",
            fmt,
            earlier.month,
            pair[0].month,
            styles[0],
            format_date(earlier, fmt),
            target,
            styles[1],
            "text",
        )


def prepare(args, reference):
    registry, tokenizers = load_tokenizer_contract(reference)
    rows = defaultdict(list)
    source = active_families() if args.cohort == "active" else families()
    for group, split, pair, styles, *extras in source:
        for row in render(group, split, pair, *styles):
            rows[split].append(encode(row, tokenizers))
        if extras:
            code, early, _ = extras
            controls = active_controls(group, split, pair, styles, code, early)
            rows[split].extend(encode(row, tokenizers) for row in controls)
        for d, foil in (pair, pair[::-1]):
            if d.month != 3:
                continue
            row = family_record(
                group,
                split,
                "verb_title",
                "day_first",
                3,
                foil.month,
                "The banner carries the command ",
                "March in line",
                "March",
                styles[1],
                "text",
            )
            rows[split].append(encode(row, tokenizers))
    budget = reference["batch_topk"]["task_anchor_budget_per_pool"]
    if args.cohort == "active":
        for split, records in rows.items():
            ix = Cases(records)
            for row in ix:
                if row["role"] != "role_code":
                    continue
                ref = ix.condition[row["group"], row["format"], "date", row["label"]]
                for model in tokenizers:
                    a, b = ref["models"][model], row["models"][model]
                    if a["source"] != b["source"] or [a["ids"][i] for i in a["source"]] != [
                        b["ids"][i] for i in b["source"]
                    ]:
                        raise ValueError(
                            f"role code shifts the native month cue at {split}/{row['id']}/{model}"
                        )
    pools = {
        split: len(pack_task_cases(records, tokenizers, budget)) for split, records in rows.items()
    }
    if any(n > 16 for n in pools.values()):
        raise ValueError("task preparation exceeds the background-pool range")
    args.output.mkdir()
    for split in ("discovery", "heldout"):
        _write_jsonl(args.output / f"{split}.jsonl", rows[split])
    seal(
        args.output,
        {
            "dataset": DATASET,
            "seed": ACTIVE_SEED if args.cohort == "active" else SEED,
            "cohort": args.cohort,
            "checkpointSha256": reference["checkpoint_manifest_sha256"],
            "model_revisions": {k: registry[k].revision for k in registry},
            "tokenizer_revisions": {k: registry[k].tokenizer_revision for k in registry},
            "staged_families": {"discovery": N_DISCOVERY, "heldout": N_CONFIRMATION},
            "task_budget": budget,
            "task_pool_count": pools,
            "driverSha256": sha256_file(Path(__file__)),
        },
        ["discovery.jsonl", "heldout.jsonl"],
    )


def all_controls(catalog, part):
    """Use prior matrix representatives as the discovery control pool."""
    beta = catalog[MATRICES[part]].beta
    other = set(range(len(beta))) - {TARGETS[part]}
    return sorted(other, key=lambda i: (-float(beta[i]), i))[:24]


def pack_task_cases(rows, tokenizers, budget):
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["group"]].append(verified(row, tokenizers))
    return pack_groups(list(by_group.values()), budget)


def load_support(backend, args, prep, rows, tokenizers, budget):
    cache, cache_sha = sealed(args.background)
    stream = cache["streamProvenance"]
    if (
        cache["checkpointSha256"] != prep["checkpointSha256"]
        or stream["model_order"] != list(backend.model_keys)
        or stream["tokenizer_revisions"] != prep["tokenizer_revisions"]
        or stream["dataset_id"] != backend.config.data.dataset_id
        or stream["dataset_revision"] != backend.config.data.dataset_revision
        or stream["sequence_length"] != backend.config.data.sequence_length
        or stream["selected_split"] != "validation"
    ):
        raise ValueError("cached natural background is incompatible with the frozen run")
    packed = pack_task_cases(rows, tokenizers, budget)
    if prep["task_budget"] != budget or len(packed) != prep["task_pool_count"][args.split]:
        raise ValueError("runtime batching differs from the sealed task preparation")
    processed = {}
    active = prep.get("cohort") == "active"
    next_pool = (516 if active else 512) if args.split == "discovery" else (544 if active else 528)
    if len(packed) > 16:
        raise ValueError("the split exceeds its allocated background ids")
    for offset, group in enumerate(packed):
        bg = next_pool + offset
        with gzip.open(args.background / f"natural-pool-{bg:04d}.json.gz", "rt") as f:
            background = AlignedAnchorPool.from_payload(json.load(f))
        task = task_pool_from_verified(group, mechanism=DATASET)
        full = merge_task_and_background(task, background, pool_anchors=2048)
        enc = backend.encode_aligned_pool(full)
        for site in SITES:
            if int(enc.pool.gates[site].sum()) != 2048 * 32:
                raise ValueError("frozen natural BatchTopK count changed")
        lookup = {aid: i for i, aid in enumerate(task.anchor_ids)}
        for item in group:
            ident = item["example"]["example_id"]
            row = rows.by_id[ident]
            index = lookup[row["anchors"]["month_end"]]
            active = enc.pool.gates["mid"][index].nonzero().flatten().cpu()
            cv = enc.continuous["mid"][index, active].cpu().tolist()
            processed[ident] = {"pool": bg, "mid_ids": active.tolist(), "continuous": cv}
        print(f"natural support pool {bg}: {len(processed)} source anchors", flush=True)
    return processed, cache_sha


class Cases(list):
    def __init__(self, rows):
        super().__init__(rows)
        self.by_id = {r["id"]: r for r in self}
        self.condition = {(r["group"], r["format"], r["role"], r["label"]): r for r in self}


def native_inputs(record, device):
    ids = torch.tensor([record["ids"]], device=device)
    return ModelInputs(
        ids,
        torch.ones_like(ids),
        torch.tensor([0], device=device),
        torch.tensor([record["source"][-1]], device=device),
    )


def local_capture(model, record, specs, factors, support, peers, catalog):
    io = capture_matrix_io(model, native_inputs(record, next(model.parameters()).device), specs)
    profiles, messages = {}, {}
    active = set(support["mid_ids"])
    gate_value = dict(zip(support["mid_ids"], support["continuous"], strict=True))
    for part, j in MATRICES.items():
        x = io[j][0][0].float()
        for feature in [TARGETS[part], *peers[part]]:
            u, v = (factor[feature] for factor in factors[j])
            projection = float(torch.dot(x, v))
            e = projection if feature in active else 0.0
            key = (part, feature)
            scale = float(u.norm()) / catalog[j].sigma
            profiles[key] = {
                "active": feature in active,
                "gate_score": gate_value.get(feature, 0.0),
                "projection": projection,
                "e": e,
                "signed_write": e * scale,
                "scale": scale,
            }
            if part != "down":
                messages[key] = MLPMessage(part, e, u, feature in active)
    return io, profiles, messages


def local_effects(model, factors, io, profiles, messages, selected, seed):
    step = model.model.layers[14].mlp.act_fn
    gate, up, down = [MATRICES[p] for p in ("gate", "up", "down")]
    key = ("down", TARGETS["down"])
    options = dict(
        gate_clean=io[gate][1][0],
        up_clean=io[up][1][0],
        down_input_clean=io[down][0][0],
        activation=step,
        read_vector=factors[down][1][TARGETS["down"]],
        gate_active=profiles[key]["active"],
        atol=1e-6,
        rtol=1e-6,
    )
    baseline = profiles[key]["e"]
    primary = {part: (part, TARGETS[part]) for part in ("gate", "up")}
    contents = {str(k): messages[k] for k in primary.values()}
    clean = {k: msg.clean_coefficient for k, msg in contents.items()}
    read = gated_mlp_readout(messages=contents, **options)
    floor = abs(read(clean) - baseline)
    if floor > 1e-5:
        raise ValueError(f"native Down coefficient parity exceeds floor: {floor}")
    generator = torch.Generator(device=io[gate][1].device).manual_seed(seed)
    out = {"floor": floor}
    for p, k in primary.items():
        source = messages[k]
        peer = messages[p, selected[p]] if selected.get(p) is not None else None
        x = source.clean_coefficient * source.write_vector
        base = str(k)
        rows = {}
        for label, message in (
            ("target", source),
            ("learned", peer),
            (
                "norm",
                MLPMessage(
                    p, 1.0, torch.randn(x.shape, generator=generator, device=x.device), True
                ),
            ),
        ):
            if message is None or not message.gate_active:
                rows[label] = None
                continue
            norm = float(message.write_vector.norm())
            delta = float(x.norm()) / norm
            if label == "target":
                shift = {**clean, base: 0.0}
                result = read(shift)
            else:
                sign = -1.0 if message.clean_coefficient < 0 else 1.0
                control = MLPMessage(p, sign * delta, message.write_vector, True)
                read_control = gated_mlp_readout(messages={label: control}, **options)
                result = read_control({label: 0.0})
            rows[label] = {"delta": result - baseline, "norm": float(x.norm())}
        out[p] = rows
    out["joint"] = read(dict.fromkeys(clean, 0.0)) - baseline
    return out


def coactive_peers(cases, support, catalog):
    """Return a short matrix-matched peer cohort nominated by active family coverage."""
    gathered = {p: set() for p in MATRICES}
    for fmt in FORMATS:
        observed = [r for r in cases if r["role"] == "date" and r["format"] == fmt]
        for part, target in TARGETS.items():
            groups = defaultdict(set)
            beta = catalog[MATRICES[part]].beta
            for row in observed:
                alive = set(support[row["id"]]["mid_ids"])
                if {27, target} <= alive:
                    for i in alive - set(TARGETS.values()):
                        if beta[i] > 0.07:
                            groups[i].add(row["group"])
            ranked = sorted(
                groups, key=lambda i: (-len(groups[i]), abs(float(beta[i] - beta[target])), i)
            )
            gathered[part].update(ranked[:16])
    return gathered


def choose_controls(profiles, peers):
    means = {}
    for fmt in FORMATS:
        records = [
            (row, p) for row, p in profiles if row["role"] == "date" and row["format"] == fmt
        ]
        means[fmt] = {}
        for part in ("gate", "up", "down"):
            target = (part, TARGETS[part])
            eligible = [
                (r, p) for r, p in records if p[target]["active"] and p["down", 27]["active"]
            ]
            ranked = []
            for i in peers[part]:
                coactive = [(r, p) for r, p in eligible if p[part, i]["active"]]
                score = (
                    np.mean(
                        [
                            abs(abs(p[part, i]["signed_write"]) - abs(p[target]["signed_write"]))
                            for _, p in coactive
                        ]
                    )
                    if coactive
                    else float("inf")
                )
                ranked.append((-len({r["group"] for r, _ in coactive}), -len(coactive), score, i))
            means[fmt][part] = min(ranked)[3] if eligible and min(ranked)[0] < 0 else None
    return means


def matched_change(vector, magnitude):
    norm = float(vector.norm())
    return torch.zeros_like(vector) if norm == 0 else vector * (magnitude / norm)


def compare_coefficient(cases, baseline, profiles, target):
    """Within-format donor differences separate label, role and paraphrase contrasts."""
    group, f, a, b = (baseline[k] for k in ("group", "format", "label", "foil"))
    g = FORMATS[1] if f == FORMATS[0] else FORMATS[0]

    def contrast(role, fmt, first, second):
        rows = [cases.condition[group, fmt, r, m] for r, m in (first, second)]
        raw = [profiles[r["id"]][target] for r in rows]
        return {
            "e": raw[0]["e"] - raw[1]["e"],
            "donor_active": raw[0]["active"],
            "reference_active": raw[1]["active"],
            "ids": [r["id"] for r in rows],
            "role": role,
        }

    matched = {
        "month_same_format": contrast("date", f, ("date", b), ("date", a)),
        "month_cross_format": contrast("date", g, ("date", b), ("date", a)),
        "same_month_paraphrase": contrast("same", f, ("same", a), ("date", a)),
        "same_month_fields": contrast("field", f, ("field", a), ("date", a)),
        "product_code": contrast("code", f, ("code", b), ("code", a)),
        "numeric_day": contrast("day_number", "iso", ("day_number", b), ("day_number", a)),
    }
    if (group, f, "role_code", a) in cases.condition:
        matched["same_surface_role"] = contrast("role_code", f, ("role_code", a), ("date", a))
        matched["role_code_changed"] = contrast("role_code", f, ("role_code", b), ("role_code", a))
    return matched


def corridor_case(
    model,
    unit,
    cases,
    row,
    traces,
    profiles,
    factor,
    peer,
    sites,
    device,
    support,
    *,
    scoped_restoration=False,
):
    ident = row["id"]
    raw = row["models"][MODEL]
    base = traces[ident]
    foil_row = cases.condition[row["group"], row["format"], "date", row["foil"]]
    foil = traces[foil_row["id"]]
    axis_v = (
        foil["message"] * (base["mass"].sum() / foil["mass"].sum().clamp_min(1e-12))
        - base["message"]
    )
    axis_m = foil["mlp_write"] - base["mlp_write"]
    label = ("down", TARGETS["down"])
    u = factor[MATRICES["down"]][0][TARGETS["down"]]
    e = profiles[ident][label]["e"]
    active = profiles[ident][label]["active"]
    donor = {} if scoped_restoration else compare_coefficient(cases, row, profiles, label)
    generator = torch.Generator(device=device).manual_seed(
        int(hashlib.sha256(ident.encode()).hexdigest()[:12], 16)
    )
    messages = {
        "identity": torch.zeros_like(u),
        "remove": -e * u,
        "half_remove": -0.5 * e * u,
    }
    for name, d in donor.items():
        messages[name] = (
            d["e"] * u if active and d["donor_active"] and d["reference_active"] else None
        )
    patch = messages.get("month_same_format")
    remove_norm = float(messages["remove"].norm())
    norm = float(patch.norm()) if patch is not None else remove_norm
    noise = torch.randn(u.shape, device=device, generator=generator)
    peer_component = profiles[ident].get(("down", peer))
    peer_u = factor[MATRICES["down"]][0][peer] if peer is not None else None
    peer_edit = (
        -peer_component["e"] * peer_u if peer_component and peer_component["active"] else None
    )
    messages["norm_matched"] = matched_change(noise, norm)
    messages["active_learned"] = matched_change(peer_edit, norm) if peer_edit is not None else None
    if patch is not None:
        messages["norm_matched_remove"] = matched_change(noise, remove_norm)
        messages["active_learned_remove"] = (
            matched_change(peer_edit, remove_norm) if peer_edit is not None else None
        )
        cross = messages["month_cross_format"]
        messages["month_cross_format_equal_norm"] = (
            matched_change(cross, norm) if cross is not None else None
        )
    names = [k for k, v in messages.items() if v is not None]
    edits = torch.stack([messages[k] for k in names])
    head_layer, head = HEADS[MODEL]
    exploratory = MatrixId(MODEL, 15, "mlp_down")
    exploratory_active = 7417 in support["mid_ids"]
    live = trace_month_corridor(
        model,
        raw,
        head_layer,
        head,
        edits,
        probe_l15=factor[exploratory][1][7417] if exploratory_active else None,
    )

    def refs(shot):
        delta = shot["value"] - shot["value"][0]
        return delta.transpose(1, 2) @ base["mass"]

    delta_message = refs(live)
    sources = ["remove"]
    if scoped_restoration:
        sources += [name for name in ("active_learned", "norm_matched") if name in names]
    # Keep the live and restoration passes on the same native kernel shapes.
    restoration_edit = torch.zeros_like(edits)
    for i, name in enumerate(sources, start=1):
        restoration_edit[i] = messages[name]
    restore = {}
    for j, kind in sites:
        shot = trace_month_corridor(
            model, raw, head_layer, head, restoration_edit, restore=(j, kind)
        )
        if float((shot["value"][0] - live["value"][0]).abs().max()) > 1e-5:
            raise ValueError("restoration clean row diverges from the live replay")
        effects = refs(shot)
        for i, name in enumerate(sources, start=1):
            suffix = "" if name == "remove" else f"_{name}"
            restore[f"restore_L{j:02d}_{kind}{suffix}"] = effects[i : i + 1]
    arms = torch.cat([delta_message, *restore.values()])
    output = replay_receiver_layer(
        unit,
        raw["ids"],
        head_layer,
        head,
        raw["positions"]["query"],
        list(arms.to(device)),
        device=device,
        use_deltas=True,
    )
    mlp = (output["mlp_write_before"][1 : len(arms) + 1] - output["mlp_write_before"][0]).cpu()
    v_floor = float((live["value"][0] - base["value"]).abs().max())
    msg_floor = v_floor * float(base["mass"].sum()) * (arms.shape[-1] ** 0.5)
    if float(mlp[0].abs().max()) > 1e-5 or float(arms[0].abs().max()) > 1e-5:
        raise ValueError("native receiver identity replay exceeds tolerance")
    trace = {
        k: {
            "remove": float((v[names.index("remove")] - v[0]).norm()),
            "month_edit": float((v[names.index("month_same_format")] - v[0]).norm())
            if "month_same_format" in names
            else None,
        }
        for k, v in live.items()
        if isinstance(v, torch.Tensor)
    }
    return {
        "id": ident,
        "group": row["group"],
        "format": row["format"],
        "label": row["label"],
        "source_anchor": row["anchors"]["month_end"],
        "query_anchor": row["anchors"]["query"],
        "source_positions": raw["source"],
        "source_token_ids": [raw["ids"][i] for i in raw["source"]],
        "query_position": raw["positions"]["query"],
        "active": active,
        "learned_peer": peer,
        "donors": donor,
        "trace": trace,
        "exploratory_l15_down_7417": {
            "gate_active": exploratory_active,
            "token": raw["source"][-1],
            "clean_e": float(live["L15.down_7417_e"][0, -1]) if exploratory_active else 0.0,
            "remove_e_change": (
                float(
                    live["L15.down_7417_e"][names.index("remove"), -1]
                    - live["L15.down_7417_e"][0, -1]
                )
                if exploratory_active
                else 0.0
            ),
        },
        "value_backend_floor_max_abs": v_floor,
        "message_floor_l2": msg_floor,
        "arms": {
            name: {
                "message_fraction": fraction(arms[i], axis_v),
                "mlp_fraction": fraction(mlp[i], axis_m),
                "message_l2": float(arms[i].norm()),
                "mlp_l2": float(mlp[i].norm()),
                "write_l2": float(
                    (messages["remove"] if name in restore else messages[name]).norm()
                ),
            }
            for i, name in enumerate([*names, *restore])
        },
    }


def nominate_sites(rows):
    """Use discovery-only propagation magnitudes to bound the restoration screen."""
    nominated = {}
    for kind in ("attn", "mlp"):
        medians = []
        for layer, operation in SITE_OPTIONS:
            if kind != operation:
                continue
            name = f"L{layer:02d}.{operation}"
            per_case = [
                row["trace"][name]["remove"]
                / max(row["trace"][f"L{layer - 1:02d}.residual"]["remove"], 1e-12)
                for row in rows
                if row["active"]
            ]
            if per_case:
                medians.append((float(np.median(per_case)), layer))
        if medians:
            ratio, layer = max(medians)
            nominated[kind] = {"layer": layer, "discovery_median_ratio": ratio}
    return nominated


def run(args, reference):
    if args.split == "heldout" and not args.plan:
        raise ValueError("held-out replay needs frozen controls and restorations")
    if args.scope != "full" and args.split != "heldout":
        raise ValueError("scoped replay requires a sealed holdout protocol")
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.monotonic()
    prep, prep_sha = sealed(args.prepared)
    if (
        prep["dataset"] != DATASET
        or prep["checkpointSha256"] != reference["checkpoint_manifest_sha256"]
    ):
        raise ValueError("prepared corpus and frozen checkpoint are incompatible")
    _, tokenizers = load_tokenizer_contract(reference)
    cases = Cases(jsonl(args.prepared / f"{args.split}.jsonl"))
    catalog, _ = _load_references(Path(reference["components"]["reference_posthoc_root"]))
    peers = {p: all_controls(catalog, p) for p in MATRICES}
    peers["down"] = sorted(set(peers["down"]) | set(CONTROLS.values()))
    previous = None
    restoration_sha = None
    if args.plan:
        previous, _ = sealed(args.plan)
        if previous["prepared_sha"] != prep_sha or previous["split"] != "discovery":
            raise ValueError("freeze requires discovery measurements on the same preparation")
        planned = json.loads((args.plan / "plan.json").read_text())
        if planned.get("scope", "full") != args.scope:
            raise ValueError("held-out execution scope differs from the frozen plan")
        selected = planned["controls"]
        peers = {
            p: sorted(
                set(peers[p]) | {selected[f][p] for f in FORMATS if selected[f][p] is not None}
            )
            for p in MATRICES
        }
        sites = [(d["layer"], k) for k, d in planned["restorations"].items()]
        if args.scope == "local-written-restoration":
            if (19, "mlp") not in sites:
                raise ValueError("written-only restoration requires the frozen L19 MLP")
            sites = [(19, "mlp")]
    else:
        sites = []
        if args.restoration_from:
            old, restoration_sha = sealed(args.restoration_from)
            if old["split"] != "discovery" or old["checkpointSha256"] != prep["checkpointSha256"]:
                raise ValueError("restoration nominations require compatible discovery evidence")
            nominations = json.loads((args.restoration_from / "plan.json").read_text())[
                "restorations"
            ]
            sites = [(d["layer"], k) for k, d in nominations.items()]
    args.output.mkdir()
    backend = V31CheckpointBackend(
        backend_options(reference), work_dir=args.output / "stream_state"
    )
    profile_rows, local_rows, results = [], [], []
    scoped = args.scope == "local-written-restoration"

    def corridor_readout(row):
        return row["role"] == "date" and (not scoped or row["format"] == "day_first")

    try:
        support, background_sha = load_support(
            backend,
            args,
            prep,
            cases,
            tokenizers,
            reference["batch_topk"]["task_anchor_budget_per_pool"],
        )
        if args.plan is None and prep.get("cohort") == "active":
            nominated = coactive_peers(cases, support, catalog)
            peers = {part: sorted(set(values) | nominated[part]) for part, values in peers.items()}
        model = backend.source_model(MODEL)
        model.float().config._attn_implementation = "eager"
        factors = backend.factors(MODEL)
        specs = [h for h in backend.hook_specs(MODEL) if h.matrix in MATRICES.values()]
        profiles, local_data, native_data = {}, {}, {}
        unit = SimpleNamespace(forward_model=model, text_backbone=model.model, key=MODEL)
        for row in cases:
            raw = row["models"][MODEL]
            io, profiles[row["id"]], messages = local_capture(
                model, raw, specs, factors, support[row["id"]], peers, catalog
            )
            local_data[row["id"]] = io, messages
            profile_rows.append(
                {
                    "id": row["id"],
                    "group": row["group"],
                    "format": row["format"],
                    "role": row["role"],
                    "label": row["label"],
                    "anchors": row["anchors"],
                    "positions": raw["positions"],
                    "source_ids": [raw["ids"][i] for i in raw["source"]],
                    **support[row["id"]],
                    "profile": {
                        ComponentId(MATRICES[p], i).key: v
                        for (p, i), v in profiles[row["id"]].items()
                    },
                }
            )
            if corridor_readout(row):
                native_data[row["id"]] = capture(unit, raw, *HEADS[MODEL], backend.device)[0]
        if previous is None:
            selected = choose_controls([(r, profiles[r["id"]]) for r in cases], peers)
        for row in cases:
            if row["role"] not in (
                "date",
                "field",
                "code",
                "day_number",
                "verb_title",
                "role_code",
                "early_month",
            ):
                continue
            ident = row["id"]
            io, messages = local_data[ident]
            ld = local_effects(
                model,
                factors,
                io,
                profiles[ident],
                messages,
                selected[row["format"]],
                int(hashlib.sha256(ident.encode()).hexdigest()[:12], 16),
            )
            local_rows.append(
                {
                    "id": ident,
                    "group": row["group"],
                    "role": row["role"],
                    "format": row["format"],
                    "scale": profiles[ident]["down", 27]["scale"],
                    "effects": ld,
                }
            )
            if corridor_readout(row):
                observation = corridor_case(
                    model,
                    unit,
                    cases,
                    row,
                    native_data,
                    profiles,
                    factors,
                    selected[row["format"]]["down"],
                    sites,
                    backend.device,
                    support[ident],
                    scoped_restoration=scoped,
                )
                results.append(observation)
                if len(results) % 8 == 0:
                    print(f"replayed {len(results)} date recipients", flush=True)
        if previous is None:
            planned = {
                "controls": selected,
                "restorations": nominations if args.restoration_from else nominate_sites(results),
            }
    finally:
        backend.close()
    _write_jsonl(args.output / "profiles.jsonl", profile_rows)
    _write_jsonl(args.output / "local.jsonl", local_rows)
    _write_jsonl(args.output / "corridor.jsonl", results)
    write_json(args.output / "plan.json", planned)
    seal(
        args.output,
        {
            "dataset": DATASET,
            "split": args.split,
            "scope": args.scope,
            "prepared_sha": prep_sha,
            "background_sha": background_sha,
            "restoration_plan_sha": restoration_sha,
            "checkpointSha256": prep["checkpointSha256"],
            "profiles": len(profile_rows),
            "local": len(local_rows),
            "corridor_cases": len(results),
            "seconds": time.monotonic() - start,
            "gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "config_sha": sha256_file(args.config),
            "driver_sha": sha256_file(Path(__file__)),
            "corridor_sha": sha256_file(
                Path(__file__).parents[1] / "v3" / "temporal_month_corridor.py"
            ),
        },
        ["profiles.jsonl", "local.jsonl", "corridor.jsonl", "plan.json"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "run"))
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prepared", type=Path)
    p.add_argument("--background", type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--cohort", choices=("balanced", "active"), default="balanced")
    p.add_argument("--restoration-from", type=Path)
    p.add_argument("--scope", choices=("full", "local-written-restoration"), default="full")
    p.add_argument("--split", choices=("discovery", "heldout"), default="discovery")
    args = p.parse_args()
    _, reference = read_contract(args.config)
    if args.command == "prepare":
        prepare(args, reference)
    else:
        run(args, reference)


if __name__ == "__main__":
    main()
