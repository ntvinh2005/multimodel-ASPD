"""Side-by-side comparison of decomposition runs across site modes (pre_mid, four_site, four_site_out),
schedules (staged, together), internal-to-encoder gradient weights (int_grad_weight), and gate modes
(shared, subgate_max, subgate_rms) on amortization, faithfulness, interpretability/health, and
cross-model mechanism alignment.

Reads summary_<split>.json, eval_<split>.pt (if present), and train_log.jsonl (if present) for each run in --runs.
Supports runs with any site layout, e.g. ("PRE", "MID"), ("PRE", "ATTN_OUT", "MLP_IN", "MLP_POST"), or
("PRE", "ATTN_WRITE", "MLP_IN", "MLP_WRITE").

Example:
  python compare_amortization.py --pop ../runs/hop_v1 --runs joint_staged_s0,joint_staged_C2048_K8_s0,joint_staged_C2048_K32_s0
  python compare_amortization.py --pop ../runs/nat_v1 --runs nat_joint_s0,nat_joint_K32_s0 --out comp.json
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import itertools
import json
import math
import torch

import model as M

CANONICAL_SITES = ("PRE", "ATTN_OUT", "ATTN_WRITE", "MID", "MLP_IN", "MLP_POST", "MLP_WRITE")
MAT_GROUPS = (
    ("q/k/v", ("q_proj", "k_proj", "v_proj")),
    ("o_proj", ("o_proj",)),
    ("gate/up", ("gate_proj", "up_proj")),
    ("down_proj", ("down_proj",)),
)


def is_num(v):
    return v is not None and not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))


def finite(vals):
    return [float(v) for v in vals if is_num(v)]


def mean_or_none(vals):
    fs = finite(vals)
    return sum(fs) / len(fs) if fs else None


def scalar_or_dict_mean(v):
    if is_num(v):
        return float(v)
    if isinstance(v, dict):
        return mean_or_none(v.values())
    if isinstance(v, (list, tuple)):
        return mean_or_none(v)
    return None


def sanitize_json(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return obj


def ordered_sites(keys):
    seen = list(keys)
    out = [s for s in CANONICAL_SITES if s in seen]
    out.extend(s for s in seen if s not in out)
    return out


def spearman(x, y):
    rx = x.argsort().argsort().float()
    ry = y.argsort().argsort().float()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = (rx.norm() * ry.norm()).clamp_min(1e-12)
    return (rx @ ry / den).item()


def mat_suffix(key):
    return key.split(".", 1)[1] if "." in key else key


def compute_matrix_breakdown(models_dict, field):
    """Compute overall and 4-group (q/k/v, o_proj, gate/up, down_proj) internal FVU across models.
    Per-model means over finite entries are averaged across models that have finite entries for that group.
    """
    out = {}
    per_model_all = []
    pooled_all = []
    for m in models_dict.values():
        d = m.get(field, {})
        vals = finite(d.values())
        if vals:
            per_model_all.append(sum(vals) / len(vals))
            pooled_all.extend(vals)
    out["overall_mean"] = mean_or_none(per_model_all)
    out["overall_pooled_mean"] = mean_or_none(pooled_all)
    out["by_group"] = {}
    out["by_group_pooled"] = {}
    for gname, suffixes in MAT_GROUPS:
        pm, pl = [], []
        for m in models_dict.values():
            d = m.get(field, {})
            vals = finite(v for k, v in d.items() if mat_suffix(k) in suffixes)
            if vals:
                pm.append(sum(vals) / len(vals))
                pl.extend(vals)
        out["by_group"][gname] = mean_or_none(pm)
        out["by_group_pooled"][gname] = mean_or_none(pl)
    return out


def _extract_subgate_matrix(raw, c_expected, models):
    """Normalize per-site subgate_fire_rate_by_model entry into (F_mat [C, M_eff], model_ids_or_None)."""
    if isinstance(raw, dict):
        if models and all((n in raw or str(n) in raw) for n in models):
            cols = []
            for n in models:
                t = raw[n] if n in raw else raw[str(n)]
                if not torch.is_tensor(t) or t.numel() != c_expected:
                    return None, None
                cols.append(t.float().reshape(-1))
            mat = torch.stack(cols, dim=1)
            m_ids = list(models)
        else:
            cols, m_ids = [], []
            for k, t in sorted(raw.items(), key=lambda kv: str(kv[0])):
                if torch.is_tensor(t) and t.numel() == c_expected:
                    cols.append(t.float().reshape(-1))
                    try:
                        ik = int(k)
                        m_ids.append(ik if ik in models else None)
                    except (TypeError, ValueError):
                        m_ids.append(None)
            if not cols:
                return None, None
            mat = torch.stack(cols, dim=1)
            if any(x is None for x in m_ids):
                m_ids = None
    elif torch.is_tensor(raw):
        t = raw.float()
        if t.ndim != 2:
            return None, None
        if t.shape[0] != c_expected and t.shape[1] == c_expected:
            t = t.T
        if t.shape[0] != c_expected:
            return None, None
        if models and t.shape[1] == max(models) + 1:
            mat = t[:, models]
            m_ids = list(models)
        elif models and t.shape[1] == len(models):
            mat = t
            m_ids = list(models)
        else:
            mat = t
            m_ids = None
    else:
        return None, None

    valid_cols = torch.isfinite(mat).any(dim=0)
    if not bool(valid_cols.any().item()):
        return None, None
    if not bool(valid_cols.all().item()):
        if m_ids is not None:
            m_ids = [m_ids[i] for i, ok in enumerate(valid_cols.tolist()) if ok]
        mat = mat[:, valid_cols]
    mat = torch.nan_to_num(mat, nan=0.0).clamp_min(0.0)
    return mat, m_ids


def compute_subgate_selectivity(subgate_by_site, fire_rate_by_site, eval_sites, models, group, min_fire=1e-3):
    """Compute cross-model sub-gate N_eff, normalized selectivity in [0, 1], and group Spearman gap."""
    if not isinstance(subgate_by_site, dict) or not subgate_by_site:
        return None
    per_site = {}
    all_neff, all_sel = [], []
    same_means, diff_means, gaps = [], [], []

    for p in eval_sites:
        if p not in subgate_by_site:
            continue
        base_fire = fire_rate_by_site[p].float() if (isinstance(fire_rate_by_site, dict) and p in fire_rate_by_site) else None
        c_exp = int(base_fire.numel()) if base_fire is not None else (
            int(subgate_by_site[p].shape[0]) if torch.is_tensor(subgate_by_site[p]) and subgate_by_site[p].ndim == 2 else 0
        )
        if c_exp <= 0:
            continue
        f_mat, m_ids = _extract_subgate_matrix(subgate_by_site[p], c_exp, models)
        if f_mat is None or f_mat.shape[1] == 0:
            continue
        m_eff = int(f_mat.shape[1])
        ref_fire = base_fire if base_fire is not None else f_mat.max(dim=1).values
        alive = (ref_fire > min_fire) & (f_mat.sum(dim=1) > 0)
        n_alive = int(alive.sum().item())
        if n_alive == 0:
            per_site[p] = dict(
                models_evaluated=m_eff,
                alive_features=0,
                gate_neff_mean=None,
                gate_selectivity_mean=None,
                gate_same_group_spearman=None,
                gate_diff_group_spearman=None,
                gate_spearman_gap=None,
            )
            continue

        fa = f_mat[alive]
        pm = fa / fa.sum(dim=1, keepdim=True).clamp_min(1e-12)
        neff = torch.exp(-(pm * pm.clamp_min(1e-12).log()).sum(dim=1))
        sel = (m_eff - neff) / max(1.0, float(m_eff - 1)) if m_eff > 1 else torch.zeros_like(neff)
        neff_m = float(neff.mean().item())
        sel_m = float(sel.mean().item())
        all_neff.append(neff)
        all_sel.append(sel)

        if n_alive >= 2 and m_ids is not None and len(m_ids) >= 2:
            s_mat = [[spearman(fa[:, i], fa[:, j]) for j in range(m_eff)] for i in range(m_eff)]
            same = [s_mat[i][j] for i, j in itertools.combinations(range(m_eff), 2)
                    if group[m_ids[i]] == group[m_ids[j]]]
            diff = [s_mat[i][j] for i, j in itertools.combinations(range(m_eff), 2)
                    if group[m_ids[i]] != group[m_ids[j]]]
            same_m = mean_or_none(same)
            diff_m = mean_or_none(diff)
            gap = (same_m - diff_m) if (same_m is not None and diff_m is not None) else None
        else:
            same_m, diff_m, gap = None, None, None

        if same_m is not None:
            same_means.append(same_m)
        if diff_m is not None:
            diff_means.append(diff_m)
        if gap is not None:
            gaps.append(gap)

        per_site[p] = dict(
            models_evaluated=m_eff,
            alive_features=n_alive,
            gate_neff_mean=round(neff_m, 3),
            gate_selectivity_mean=round(sel_m, 4),
            gate_same_group_spearman=round(same_m, 4) if same_m is not None else None,
            gate_diff_group_spearman=round(diff_m, 4) if diff_m is not None else None,
            gate_spearman_gap=round(gap, 4) if gap is not None else None,
        )

    if not per_site:
        return None
    pooled_neff = float(torch.cat(all_neff).mean().item()) if all_neff else None
    pooled_sel = float(torch.cat(all_sel).mean().item()) if all_sel else None
    return dict(
        gate_neff_mean_pooled=round(pooled_neff, 3) if pooled_neff is not None else None,
        gate_neff_mean_across_sites=mean_or_none([per_site[p]["gate_neff_mean"] for p in per_site]),
        gate_selectivity_pooled=round(pooled_sel, 4) if pooled_sel is not None else None,
        gate_selectivity_across_sites=mean_or_none([per_site[p]["gate_selectivity_mean"] for p in per_site]),
        gate_same_group_spearman_mean=mean_or_none(same_means),
        gate_diff_group_spearman_mean=mean_or_none(diff_means),
        gate_spearman_gap_mean=mean_or_none(gaps),
        by_site=per_site,
    )


def compute_alignment_from_eval(eval_path, pop, sites_in_health, min_fire=1e-3):
    """Compute N_eff and write-profile Spearman correlation (within-group vs across-group) from eval_<split>.pt."""
    if not os.path.exists(eval_path):
        return None
    ev = torch.load(eval_path, map_location="cpu", weights_only=False)
    models = sorted(pop)
    group = {n: pop[n]["group"] for n in models}
    # Preserve the exact site indexing used when eval_<split>.pt was saved
    eval_sites = list(ev["fire_rate"].keys()) if "fire_rate" in ev else list(sites_in_health)

    per_site = {}
    all_neff = []
    all_neff_w = []
    all_weights = []
    same_means, diff_means, gaps = [], [], []
    labelled_by_site = {}

    if "labelled" in ev:
        lab = ev["labelled"]
        for si, p in enumerate(eval_sites):
            if isinstance(lab, dict) and p in lab:
                labelled_by_site[p] = int(lab[p].sum().item())
            elif torch.is_tensor(lab) and si < lab.shape[0]:
                labelled_by_site[p] = int(lab[si].sum().item())

    for si, p in enumerate(eval_sites):
        fire = ev["fire_rate"][p].float()
        alive = fire > min_fire
        W_raw = ev["write"][p] if isinstance(ev["write"], dict) else ev["write"][si]
        W_pos = W_raw[:, models].float().clamp_min(0)
        W = W_pos[alive]  # [F_alive, M]
        n_fire = int(alive.sum().item())
        if n_fire == 0:
            per_site[p] = dict(firing_features=0, positive_write_features=0, neff_mean=None,
                               neff_weighted_mean=None, same_group_spearman=None,
                               diff_group_spearman=None, spearman_gap=None)
            continue

        share = W / W.sum(0, keepdim=True).clamp_min(1e-12)
        row_sum = share.sum(1, keepdim=True)
        pos_mask = row_sum.squeeze(1) > 0
        n_pos = int(pos_mask.sum().item())
        if n_pos > 0:
            pm = share[pos_mask] / row_sum[pos_mask].clamp_min(1e-12)
            neff = torch.exp(-(pm * pm.clamp_min(1e-12).log()).sum(1))
            w_feat = share[pos_mask].mean(1)
            neff_mean = float(neff.mean().item())
            neff_w = float(((neff * w_feat).sum() / w_feat.sum().clamp_min(1e-12)).item())
            all_neff.append(neff)
            all_neff_w.append(neff * w_feat)
            all_weights.append(w_feat)
        else:
            neff_mean, neff_w = None, None

        if n_fire >= 2 and len(models) >= 2:
            S = [[spearman(share[:, i], share[:, j]) for j in range(len(models))] for i in range(len(models))]
            same = [S[i][j] for i, j in itertools.combinations(range(len(models)), 2)
                    if group[models[i]] == group[models[j]]]
            diff = [S[i][j] for i, j in itertools.combinations(range(len(models)), 2)
                    if group[models[i]] != group[models[j]]]
            same_m = mean_or_none(same)
            diff_m = mean_or_none(diff)
            gap = (same_m - diff_m) if (same_m is not None and diff_m is not None) else None
        else:
            same_m, diff_m, gap = None, None, None

        if same_m is not None:
            same_means.append(same_m)
        if diff_m is not None:
            diff_means.append(diff_m)
        if gap is not None:
            gaps.append(gap)

        per_site[p] = dict(
            firing_features=n_fire,
            positive_write_features=n_pos,
            neff_mean=round(neff_mean, 3) if neff_mean is not None else None,
            neff_weighted_mean=round(neff_w, 3) if neff_w is not None else None,
            same_group_spearman=round(same_m, 4) if same_m is not None else None,
            diff_group_spearman=round(diff_m, 4) if diff_m is not None else None,
            spearman_gap=round(gap, 4) if gap is not None else None,
        )

    pooled_neff = float(torch.cat(all_neff).mean().item()) if all_neff else None
    pooled_neff_w = (float(torch.cat(all_neff_w).sum().item() / torch.cat(all_weights).sum().clamp_min(1e-12).item())
                     if all_neff_w else None)
    subgate_info = compute_subgate_selectivity(
        ev.get("subgate_fire_rate_by_model"),
        ev.get("fire_rate"),
        eval_sites,
        models,
        group,
        min_fire=min_fire,
    )
    return dict(
        min_fire=min_fire,
        labelled_by_site=labelled_by_site,
        neff_mean_pooled=round(pooled_neff, 3) if pooled_neff is not None else None,
        neff_mean_across_sites=mean_or_none([per_site[p]["neff_mean"] for p in eval_sites]),
        neff_weighted_pooled=round(pooled_neff_w, 3) if pooled_neff_w is not None else None,
        same_group_spearman_mean=mean_or_none(same_means),
        diff_group_spearman_mean=mean_or_none(diff_means),
        spearman_gap_mean=mean_or_none(gaps),
        by_site=per_site,
        subgate=subgate_info,
    )


def load_run(pop_dir, pop, run_spec, split, min_fire):
    run_dir = os.path.join(pop_dir, run_spec) if os.path.isdir(os.path.join(pop_dir, run_spec)) else run_spec
    run_name = os.path.basename(os.path.normpath(run_dir))
    sum_path = os.path.join(run_dir, f"summary_{split}.json")
    if not os.path.exists(sum_path):
        raise SystemExit(f"Missing {sum_path}")
    s = json.load(open(sum_path))
    sites = ordered_sites(s["health"].keys())
    models_dict = {int(k): v for k, v in s["models"].items()}

    # Train log metadata (minutes, schedule fallback & target K if logged)
    train_minutes = None
    target_l0 = {}
    inferred_schedule = None
    tlog_path = os.path.join(run_dir, "train_log.jsonl")
    if os.path.exists(tlog_path):
        lines = [json.loads(line) for line in open(tlog_path) if line.strip()]
        if lines:
            train_minutes = round(lines[-1].get("sec", 0.0) / 60.0, 2)
            inferred_schedule = (
                "together"
                if any(entry.get("phase") == "dict" and "int_fvu" in entry for entry in lines)
                else "staged"
            )
            for entry in lines:
                if entry.get("phase") == "dict" and isinstance(entry.get("l0"), dict):
                    target_l0 = entry["l0"]
                    break

    site_tuple = tuple(sites)
    default_site_mode = (
        "pre_mid" if site_tuple == ("PRE", "MID") else
        "four_site" if site_tuple == ("PRE", "ATTN_OUT", "MLP_IN", "MLP_POST") else
        "four_site_out" if site_tuple == ("PRE", "ATTN_WRITE", "MLP_IN", "MLP_WRITE") else
        None
    )
    site_mode = s.get("site_mode", default_site_mode)
    schedule = s.get("schedule", inferred_schedule)
    gate_mode = s.get("gate_mode", "shared")
    subgate_ratio = s.get("subgate_ratio")
    subgate_pool_mult = s.get("subgate_pool_mult")
    raw_igw = s.get("int_grad_weight", 0.0)
    int_grad_weight = float(raw_igw) if is_num(raw_igw) else 0.0

    # 1. Activation FVU
    act_by_site = {p: mean_or_none([m[p]["act_fvu"] for m in models_dict.values() if p in m]) for p in sites}
    act_all_pairs = [m[p]["act_fvu"] for m in models_dict.values() for p in sites if p in m and is_num(m[p].get("act_fvu"))]
    act_mean = mean_or_none(act_all_pairs)

    worst_act, worst_act_where = None, None
    worst_q_act, worst_q_where = None, None
    q_act_by_site = {}
    all_q_vals = []
    for p in sites:
        p_q_vals = []
        for n, m in sorted(models_dict.items()):
            if p not in m:
                continue
            for l_idx, v in enumerate(m[p].get("act_fvu_by_layer", [])):
                if is_num(v) and (worst_act is None or float(v) > worst_act):
                    worst_act = float(v)
                    worst_act_where = f"m{n}.{p}.L{l_idx}"
            for l_idx, v in enumerate(m[p].get("act_fvu_query_by_layer", [])):
                if is_num(v):
                    fv = float(v)
                    p_q_vals.append(fv)
                    all_q_vals.append(fv)
                    if worst_q_act is None or fv > worst_q_act:
                        worst_q_act = fv
                        worst_q_where = f"m{n}.{p}.L{l_idx}"
        q_act_by_site[p] = mean_or_none(p_q_vals)

    act_info = dict(
        mean_over_models_and_sites=act_mean,
        by_site_mean=act_by_site,
        worst_model_layer=worst_act,
        worst_model_layer_id=worst_act_where,
        query_mean=mean_or_none(all_q_vals),
        query_by_site_mean=q_act_by_site,
        worst_query_model_layer=worst_q_act,
        worst_query_model_layer_id=worst_q_where,
    )

    # 2. Internal Matrix FVU
    int_all = compute_matrix_breakdown(models_dict, "int_fvu")
    int_query = compute_matrix_breakdown(models_dict, "int_fvu_query")
    med_q = [m["int_fvu_query_median"] for m in models_dict.values() if is_num(m.get("int_fvu_query_median"))]
    med_q_pool = [m["int_fvu_query_median_pool_gate"] for m in models_dict.values()
                  if is_num(m.get("int_fvu_query_median_pool_gate"))]
    int_info = dict(
        all_positions=int_all,
        query_positions=int_query,
        query_median_mean=mean_or_none(med_q),
        query_median_worst=max(med_q) if med_q else None,
        query_median_pool_gate_mean=mean_or_none(med_q_pool),
        query_median_pool_gate_worst=max(med_q_pool) if med_q_pool else None,
    )

    # 3. Functional Faithfulness
    ratios_frozen = [(n, m["acc_all_matrices_replaced"] / m["acc_clean"])
                     for n, m in sorted(models_dict.items()) if m.get("acc_clean", 0) > 0]
    ratios_pool = [(n, m["acc_all_matrices_replaced_pool_gate"] / m["acc_clean"])
                   for n, m in sorted(models_dict.items())
                   if m.get("acc_clean", 0) > 0 and is_num(m.get("acc_all_matrices_replaced_pool_gate"))]
    worst_f = min(ratios_frozen, key=lambda t: t[1]) if ratios_frozen else (None, None)
    worst_p = min(ratios_pool, key=lambda t: t[1]) if ratios_pool else (None, None)
    faith_info = dict(
        acc_clean_mean=mean_or_none([m["acc_clean"] for m in models_dict.values()]),
        acc_replaced_mean=mean_or_none([m["acc_all_matrices_replaced"] for m in models_dict.values()]),
        ratio_frozen_mean=mean_or_none([v for _, v in ratios_frozen]),
        ratio_frozen_worst=worst_f[1],
        ratio_frozen_worst_model=worst_f[0],
        ratio_pool_mean=mean_or_none([v for _, v in ratios_pool]),
        ratio_pool_worst=worst_p[1],
        ratio_pool_worst_model=worst_p[0],
    )

    # 4. Health & Interpretability
    per_site_health = {}
    c_total = 0
    for p in sites:
        h = s["health"][p]
        cp = int(h["alive"]) + int(h["dead"])
        c_total += cp
        per_site_health[p] = dict(
            C=cp,
            alive=int(h["alive"]),
            dead=int(h["dead"]),
            dead_share=h["dead"] / max(1, cp),
            effective_size=h["effective_size"],
            effective_share=h["effective_size"] / max(1, cp),
            top1pct_share=h.get("top1pct_share"),
            top10pct_share=h["top10pct_share"],
            active_per_anchor=h["active_per_anchor"],
            model_active_per_anchor=scalar_or_dict_mean(h.get("model_active_per_anchor")),
            models_per_active_feature=scalar_or_dict_mean(h.get("models_per_active_feature")),
            agreement_with_pool_gate=h.get("agreement_with_pool_gate"),
            R2_pass=bool(h.get("R2_pass")),
        )

    lcounts = s.get("label_counts", {})
    labelled_total = sum(int(v) for k, v in lcounts.items() if k != "unlabelled")
    cells_cov = s.get("cells_with_a_feature", {})
    tot_cells = sum(int(v["cells"]) for v in cells_cov.values())
    tot_with = sum(int(v["with_feature"]) for v in cells_cov.values())

    # 5. Alignment & Q1
    eval_path = os.path.join(run_dir, f"eval_{split}.pt")
    align = compute_alignment_from_eval(eval_path, pop, sites, min_fire=min_fire)
    q1 = s.get("Q1")
    q1_summary = None
    if q1:
        q1_summary = {k: v for k, v in q1.items() if k != "by_family_group"}

    return dict(
        name=run_name,
        dir=os.path.abspath(run_dir),
        split=split,
        anchors=s.get("anchors", "all"),
        site_mode=site_mode,
        sites=sites,
        schedule=schedule,
        gate_mode=gate_mode,
        subgate_ratio=subgate_ratio,
        subgate_pool_mult=subgate_pool_mult,
        int_grad_weight=int_grad_weight,
        C_total=c_total,
        target_l0=target_l0,
        train_minutes=train_minutes,
        rules=s.get("rules", {}),
        activation_fvu=act_info,
        internal_fvu=int_info,
        faithfulness=faith_info,
        health=per_site_health,
        interpretability=dict(
            labelled_features_total=labelled_total,
            labelled_features_share=labelled_total / max(1, c_total),
            labelled_by_site=align["labelled_by_site"] if align else {},
            label_counts=lcounts,
            cells_total=tot_cells,
            cells_with_feature_total=tot_with,
            cells_with_a_feature=cells_cov,
        ),
        alignment=align,
        Q1=q1_summary,
    )


def fmt_f(v, nd=4):
    return f"{v:.{nd}f}" if is_num(v) else "-"


def fmt_pct(v, nd=1):
    return f"{100.0 * v:.{nd}f}%" if is_num(v) else "-"


def print_table(title, rows, run_names):
    """Print an aligned Markdown table: rows is a list of (metric_label, [val_str_per_run])."""
    print(f"\n### {title}")
    w0 = max([len("Metric")] + [len(r[0]) for r in rows])
    ws = [max([len(rn), 8] + [len(r[1][i]) for r in rows]) for i, rn in enumerate(run_names)]
    hdr = f"| {'Metric':<{w0}} | " + " | ".join(f"{rn:>{ws[i]}}" for i, rn in enumerate(run_names)) + " |"
    sep = f"| :{'-' * (w0 - 1)} | " + " | ".join(f"{'-' * (ws[i] - 1)}:" for i in range(len(run_names))) + " |"
    print(hdr)
    print(sep)
    for label, vals in rows:
        print(f"| {label:<{w0}} | " + " | ".join(f"{vals[i]:>{ws[i]}}" for i in range(len(run_names))) + " |")


def render_comparison(runs_data, pop_dir, split):
    rnames = [r["name"] for r in runs_data]
    all_sites = ordered_sites([p for r in runs_data for p in r["sites"]])
    print(f"# Amortization & Mechanism Comparison (`{os.path.basename(os.path.normpath(pop_dir))}`, split=`{split}`)")

    # Overview + Section 1: Activation FVU
    def fmt_gate_mode(r):
        gm = str(r.get("gate_mode", "shared"))
        if gm == "subgate_permodel":
            pm = r.get("subgate_pool_mult")
            return f"{gm} ({pm:g}x)" if is_num(pm) else gm
        sr = r.get("subgate_ratio")
        return f"{gm} ({sr:g})" if (gm != "shared" and is_num(sr)) else gm

    def fmt_igw(r):
        v = r.get("int_grad_weight", 0.0)
        return str(round(float(v), 4)) if is_num(v) else "0.0"

    rows_1 = [
        ("Sites", [",".join(r["sites"]) for r in runs_data]),
        ("Schedule", [str(r["schedule"]) if r.get("schedule") else "-" for r in runs_data]),
        ("Gate mode", [fmt_gate_mode(r) for r in runs_data]),
        ("Int->Enc grad", [fmt_igw(r) for r in runs_data]),
        ("Anchors", [str(r["anchors"]) for r in runs_data]),
        ("Total C (per-site C)", [
            f"{r['C_total']} (" + "/".join(str(r["health"][p]["C"]) for p in r["sites"]) + ")" for r in runs_data
        ]),
        ("Train time (min)", [fmt_f(r["train_minutes"], 1) for r in runs_data]),
        ("Rules R1 / R2 / R3", [
            f"{int(bool(r['rules'].get('R1_dictionary')))}/{int(bool(r['rules'].get('R2_health')))}/{int(bool(r['rules'].get('R3_components')))}"
            for r in runs_data
        ]),
        ("Act FVU (mean models & sites)", [fmt_f(r["activation_fvu"]["mean_over_models_and_sites"]) for r in runs_data]),
    ]
    for p in all_sites:
        rows_1.append((f"Act FVU [{p}] (mean over models)", [
            fmt_f(r["activation_fvu"]["by_site_mean"].get(p)) if p in r["activation_fvu"]["by_site_mean"] else "-"
            for r in runs_data
        ]))
    rows_1.extend([
        ("Act FVU worst (model, layer)", [
            f"{fmt_f(r['activation_fvu']['worst_model_layer'])} ({r['activation_fvu']['worst_model_layer_id']})"
            if is_num(r["activation_fvu"]["worst_model_layer"]) else "-"
            for r in runs_data
        ]),
        ("Query Act FVU (mean finite)", [fmt_f(r["activation_fvu"]["query_mean"]) for r in runs_data]),
        ("Query Act FVU worst (model, layer)", [
            f"{fmt_f(r['activation_fvu']['worst_query_model_layer'])} ({r['activation_fvu']['worst_query_model_layer_id']})"
            if is_num(r["activation_fvu"]["worst_query_model_layer"]) else "-"
            for r in runs_data
        ]),
    ])
    print_table("1. Overview & Activation FVU", rows_1, rnames)

    # Section 2: Internal Matrix FVU
    rows_2 = [
        ("Int FVU overall (all pos, mean)", [fmt_f(r["internal_fvu"]["all_positions"]["overall_mean"]) for r in runs_data]),
    ]
    for gname, _ in MAT_GROUPS:
        rows_2.append((f"Int FVU [{gname}] (all pos)", [
            fmt_f(r["internal_fvu"]["all_positions"]["by_group"][gname]) for r in runs_data
        ]))
    rows_2.append(("Query Int FVU overall (mean)", [fmt_f(r["internal_fvu"]["query_positions"]["overall_mean"]) for r in runs_data]))
    for gname, _ in MAT_GROUPS:
        rows_2.append((f"Query Int FVU [{gname}]", [
            fmt_f(r["internal_fvu"]["query_positions"]["by_group"][gname]) for r in runs_data
        ]))
    rows_2.extend([
        ("Query Int FVU median (mean models)", [fmt_f(r["internal_fvu"]["query_median_mean"]) for r in runs_data]),
        ("Query Int FVU median (worst model)", [fmt_f(r["internal_fvu"]["query_median_worst"]) for r in runs_data]),
        ("Query Int FVU median [pool gate]", [fmt_f(r["internal_fvu"]["query_median_pool_gate_mean"]) for r in runs_data]),
    ])
    print_table("2. Internal Matrix FVU (Overall & Physical Matrix Groups)", rows_2, rnames)

    # Section 3: Functional Faithfulness
    rows_3 = [
        ("Clean accuracy (mean)", [fmt_f(r["faithfulness"]["acc_clean_mean"]) for r in runs_data]),
        ("Replaced / clean [frozen] (mean)", [fmt_f(r["faithfulness"]["ratio_frozen_mean"]) for r in runs_data]),
        ("Replaced / clean [frozen] (worst)", [
            f"{fmt_f(r['faithfulness']['ratio_frozen_worst'])} (m{r['faithfulness']['ratio_frozen_worst_model']})"
            if is_num(r["faithfulness"]["ratio_frozen_worst"]) else "-"
            for r in runs_data
        ]),
        ("Replaced / clean [pool gate] (mean)", [fmt_f(r["faithfulness"]["ratio_pool_mean"]) for r in runs_data]),
        ("Replaced / clean [pool gate] (worst)", [
            f"{fmt_f(r['faithfulness']['ratio_pool_worst'])} (m{r['faithfulness']['ratio_pool_worst_model']})"
            if is_num(r["faithfulness"]["ratio_pool_worst"]) else "-"
            for r in runs_data
        ]),
    ]
    print_table("3. Functional Faithfulness (All Matrices Replaced)", rows_3, rnames)

    # Section 4: Interpretability & Health
    rows_4 = []
    for p in all_sites:
        rows_4.append((f"Effective size [{p}] (eff / C)", [
            f"{r['health'][p]['effective_size']:.1f} ({fmt_pct(r['health'][p]['effective_share'])})"
            if p in r["health"] else "-"
            for r in runs_data
        ]))
    for p in all_sites:
        rows_4.append((f"Dead share [{p}] (dead / C)", [
            f"{fmt_pct(r['health'][p]['dead_share'])} ({r['health'][p]['dead']}/{r['health'][p]['C']})"
            if p in r["health"] else "-"
            for r in runs_data
        ]))
    for p in all_sites:
        rows_4.append((f"Top-10% firing share [{p}]", [
            fmt_f(r["health"][p]["top10pct_share"], 3) if p in r["health"] else "-"
            for r in runs_data
        ]))
    for p in all_sites:
        rows_4.append((f"Active L0 / anchor [{p}]", [
            fmt_f(r["health"][p]["active_per_anchor"], 2) if p in r["health"] else "-"
            for r in runs_data
        ]))
    rows_4.append(("Active L0 / anchor [sum over sites]", [
        fmt_f(sum(r["health"][p]["active_per_anchor"] for p in r["sites"]), 2) for r in runs_data
    ]))
    if any(is_num(r["health"][p].get("model_active_per_anchor")) for r in runs_data for p in r["sites"]):
        for p in all_sites:
            rows_4.append((f"Model active L0 / anchor [{p}]", [
                fmt_f(r["health"][p].get("model_active_per_anchor"), 2)
                if (p in r["health"] and is_num(r["health"][p].get("model_active_per_anchor"))) else "-"
                for r in runs_data
            ]))
        rows_4.append(("Model active L0 / anchor [sum over sites]", [
            fmt_f(sum(r["health"][p]["model_active_per_anchor"] for p in r["sites"]), 2)
            if all(is_num(r["health"][p].get("model_active_per_anchor")) for p in r["sites"]) else "-"
            for r in runs_data
        ]))
    if any(is_num(r["health"][p].get("models_per_active_feature")) for r in runs_data for p in r["sites"]):
        for p in all_sites:
            rows_4.append((f"Models firing per active slot [{p}]", [
                fmt_f(r["health"][p].get("models_per_active_feature"), 2)
                if (p in r["health"] and is_num(r["health"][p].get("models_per_active_feature"))) else "-"
                for r in runs_data
            ]))
        rows_4.append(("Models firing per active slot (mean)", [
            fmt_f(mean_or_none([r["health"][p].get("models_per_active_feature") for p in r["sites"]]), 2)
            for r in runs_data
        ]))
    rows_4.append(("Labeled features AUROC>=0.9 (total)", [
        f"{r['interpretability']['labelled_features_total']}/{r['C_total']} ({fmt_pct(r['interpretability']['labelled_features_share'])})"
        for r in runs_data
    ]))
    for p in all_sites:
        if any(p in r["interpretability"]["labelled_by_site"] for r in runs_data):
            rows_4.append((f"Labeled features [{p}]", [
                f"{r['interpretability']['labelled_by_site'][p]}/{r['health'][p]['C']}"
                if (p in r["interpretability"]["labelled_by_site"] and p in r["health"]) else "-"
                for r in runs_data
            ]))
    rows_4.append(("Cells with a feature (all families)", [
        f"{r['interpretability']['cells_with_feature_total']}/{r['interpretability']['cells_total']}"
        for r in runs_data
    ]))

    # Family coverage rows
    fam_order = []
    for r in runs_data:
        for f in r["interpretability"]["cells_with_a_feature"]:
            if f not in fam_order:
                fam_order.append(f)

    # Task-specific aggregates first for fast scanning
    hop_fams_2_12 = [f"hop{k}" for k in range(2, 13)]
    if any(f in fam_order for f in hop_fams_2_12):
        rows_4.append(("Cells covered [hops 2..12 aggregate]", [
            f"{sum(r['interpretability']['cells_with_a_feature'].get(f, {}).get('with_feature', 0) for f in hop_fams_2_12)}"
            f"/{sum(r['interpretability']['cells_with_a_feature'].get(f, {}).get('cells', 0) for f in hop_fams_2_12)}"
            for r in runs_data
        ]))
        hop_fams_3_12 = [f"hop{k}" for k in range(3, 13)]
        rows_4.append(("Cells covered [hops 3..12 aggregate]", [
            f"{sum(r['interpretability']['cells_with_a_feature'].get(f, {}).get('with_feature', 0) for f in hop_fams_3_12)}"
            f"/{sum(r['interpretability']['cells_with_a_feature'].get(f, {}).get('cells', 0) for f in hop_fams_3_12)}"
            for r in runs_data
        ]))
    add_key_fams = [f for f in ("carry1", "prop", "nine_below", "answer") if f in fam_order]
    if len(add_key_fams) >= 2 and "carry1" in add_key_fams:
        rows_4.append(("Cells covered [carry1+prop+nine+ans]", [
            f"{sum(r['interpretability']['cells_with_a_feature'].get(f, {}).get('with_feature', 0) for f in add_key_fams)}"
            f"/{sum(r['interpretability']['cells_with_a_feature'].get(f, {}).get('cells', 0) for f in add_key_fams)}"
            for r in runs_data
        ]))

    for f in fam_order:
        rows_4.append((f"Cells covered [{f}]", [
            f"{r['interpretability']['cells_with_a_feature'][f]['with_feature']}/{r['interpretability']['cells_with_a_feature'][f]['cells']}"
            if f in r["interpretability"]["cells_with_a_feature"] else "-"
            for r in runs_data
        ]))
    print_table("4. Interpretability & Dictionary Health", rows_4, rnames)

    # Section 5: Universal Mechanism / Cross-Model Alignment & Q1
    rows_5 = [
        ("N_eff mean (pooled firing features)", [
            fmt_f(r["alignment"]["neff_mean_pooled"], 3) if r["alignment"] else "-" for r in runs_data
        ]),
        ("N_eff mean (write-weighted pooled)", [
            fmt_f(r["alignment"]["neff_weighted_pooled"], 3) if r["alignment"] else "-" for r in runs_data
        ]),
    ]
    for p in all_sites:
        rows_5.append((f"N_eff mean [{p}] (write-weighted)", [
            f"{fmt_f(r['alignment']['by_site'][p]['neff_mean'], 2)} ({fmt_f(r['alignment']['by_site'][p]['neff_weighted_mean'], 2)})"
            if (r["alignment"] and p in r["alignment"]["by_site"]) else "-"
            for r in runs_data
        ]))
    rows_5.extend([
        ("Write Spearman within-group (mean)", [
            fmt_f(r["alignment"]["same_group_spearman_mean"], 3) if r["alignment"] else "-" for r in runs_data
        ]),
        ("Write Spearman across-group (mean)", [
            fmt_f(r["alignment"]["diff_group_spearman_mean"], 3) if r["alignment"] else "-" for r in runs_data
        ]),
        ("Write Spearman gap (within - across)", [
            fmt_f(r["alignment"]["spearman_gap_mean"], 3) if r["alignment"] else "-" for r in runs_data
        ]),
    ])
    for p in all_sites:
        rows_5.append((f"Write Spearman gap [{p}] (in / out)", [
            f"{fmt_f(r['alignment']['by_site'][p]['spearman_gap'], 3)} "
            f"({fmt_f(r['alignment']['by_site'][p]['same_group_spearman'], 2)}/{fmt_f(r['alignment']['by_site'][p]['diff_group_spearman'], 2)})"
            if (r["alignment"] and p in r["alignment"]["by_site"]) else "-"
            for r in runs_data
        ]))

    if any(r["alignment"] and r["alignment"].get("subgate") for r in runs_data):
        rows_5.append(("Subgate N_eff mean (pooled) / selectivity", [
            f"{fmt_f(r['alignment']['subgate']['gate_neff_mean_pooled'], 2)} "
            f"(sel={fmt_f(r['alignment']['subgate']['gate_selectivity_pooled'], 3)})"
            if (r["alignment"] and r["alignment"].get("subgate")
                and is_num(r["alignment"]["subgate"].get("gate_neff_mean_pooled"))) else "-"
            for r in runs_data
        ]))
        for p in all_sites:
            rows_5.append((f"Subgate N_eff [{p}] (selectivity)", [
                f"{fmt_f(r['alignment']['subgate']['by_site'][p]['gate_neff_mean'], 2)} "
                f"({fmt_f(r['alignment']['subgate']['by_site'][p]['gate_selectivity_mean'], 3)})"
                if (r["alignment"] and r["alignment"].get("subgate")
                    and p in r["alignment"]["subgate"]["by_site"]
                    and is_num(r["alignment"]["subgate"]["by_site"][p].get("gate_neff_mean"))) else "-"
                for r in runs_data
            ]))
        rows_5.append(("Subgate Spearman gap (within - across)", [
            f"{fmt_f(r['alignment']['subgate']['gate_spearman_gap_mean'], 3)} "
            f"({fmt_f(r['alignment']['subgate']['gate_same_group_spearman_mean'], 2)}"
            f"/{fmt_f(r['alignment']['subgate']['gate_diff_group_spearman_mean'], 2)})"
            if (r["alignment"] and r["alignment"].get("subgate")
                and is_num(r["alignment"]["subgate"].get("gate_spearman_gap_mean"))) else "-"
            for r in runs_data
        ]))

    if any(r["Q1"] is not None for r in runs_data):
        rows_5.extend([
            ("Q1a control cells / used share", [
                f"{r['Q1'].get('a_tokens_with_a_PRE_feature', r['Q1'].get('a_control_cells_with_a_feature'))}, "
                f"{fmt_f(r['Q1'].get('a_token_features_used_share'))} "
                f"({'PASS' if r['Q1'].get('a_pass') else 'FAIL'})"
                if r["Q1"] else "-"
                for r in runs_data
            ]),
            ("Q1b within-feat AUROC (n_feat/neg)", [
                f"{fmt_f(r['Q1'].get('b_within_feature_auroc'))} "
                f"({r['Q1'].get('b_carry_features')}/{r['Q1'].get('b_negative_pairs')}, {'PASS' if r['Q1'].get('b_pass') else 'FAIL'})"
                if r["Q1"] else "-"
                for r in runs_data
            ]),
            ("Q1b pooled AUROC (all families)", [
                fmt_f(r["Q1"].get("b_pooled_auroc_all_families")) if r["Q1"] else "-" for r in runs_data
            ]),
            ("Q1c negative used rate (neg pairs)", [
                f"{fmt_f(r['Q1'].get('c_negative_used_rate'))} ({r['Q1'].get('c_negative_pairs')}, {'PASS' if r['Q1'].get('c_pass') else 'FAIL'})"
                if r["Q1"] else "-"
                for r in runs_data
            ]),
        ])
    print_table("5. Universal Mechanism / Cross-Model Alignment & Q1", rows_5, rnames)


def main():
    ap = argparse.ArgumentParser(description="Compare amortization, faithfulness, health, and alignment across runs.")
    ap.add_argument("--pop", required=True, help="Population directory (holds population.json and run folders)")
    ap.add_argument("--runs", required=True, help="Comma-separated run directory names (relative to --pop or paths)")
    ap.add_argument("--split", default="confirmation", help="Evaluation split (default: confirmation)")
    ap.add_argument("--min-fire", type=float, default=1e-3, help="Firing-rate threshold for N_eff / Spearman (default: 1e-3)")
    ap.add_argument("--out", default=None, help="Optional JSON output path")
    a = ap.parse_args()

    pop = M.population(a.pop)
    run_specs = [r.strip() for r in a.runs.split(",") if r.strip()]
    if not run_specs:
        raise SystemExit("No runs provided to --runs")

    runs_data = [load_run(a.pop, pop, rs, a.split, a.min_fire) for rs in run_specs]
    render_comparison(runs_data, a.pop, a.split)

    if a.out:
        out_dir = os.path.dirname(os.path.abspath(a.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        payload = sanitize_json(dict(pop=os.path.abspath(a.pop), split=a.split, runs=runs_data))
        with open(a.out, "w") as f:
            json.dump(payload, f, indent=1, allow_nan=False)
        print(f"\nWrote comparison JSON to {a.out}")


if __name__ == "__main__":
    main()
