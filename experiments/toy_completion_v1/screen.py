"""Test whether native-read magnitude screening selected the wrong component functions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .attribute import controls_for
from .audit import git_sha, sha256, write_json
from .cases import matched_cases
from .circuits import path_effects, select_roots
from .core import frozen_gates, legacy_modules
from .discover import norm_state_sha, tensor_state_sha


def functional_roots(rows, budget=3):
    """Select by finite validation effects, not norms or reference model membership.

    This is a separate matrix-specific diagnostic, not a replacement for Q1's
    all-operators-per-feature use rule. Keep every failed candidate in the output.
    """
    roots = {}
    for row in rows:
        evidence = row['paired_evidence']
        lower = [evidence[key]['normal99_lower'] for key in (
            'native_read_changed_minus_same', 'necessity_minus_norm_parameter_control', 'necessity_minus_norm_random_control')]
        row['validation_qualifies'] = all(v > 0 for v in lower)
        row['functional_screen_score'] = min(lower)
        if row['validation_qualifies']:
            key = f"{row['mechanism']}:{row['model']}"
            root = dict(**row['root'], validation_functional_score=row['functional_screen_score'])
            roots.setdefault(key, []).append(root)
    return {key: sorted(values, key=lambda r: (-r['validation_functional_score'], r['matrix'], r['feature']))[:budget]
            for key, values in roots.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive-root',type=Path,required=True)
    p.add_argument('--code-root',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--checkpoint-sha256',required=True)
    p.add_argument('--candidates',type=Path,required=True)
    p.add_argument('--candidates-sha256',required=True)
    p.add_argument('--group-results',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    if a.out.exists():
        raise SystemExit(f'refusing to overwrite {a.out}')
    assert sha256(a.checkpoint)==a.checkpoint_sha256
    assert sha256(a.candidates)==a.candidates_sha256
    candidate=json.loads(a.candidates.read_text())
    group=json.loads(a.group_results.read_text())
    assert group['split']=='validation' and group['checkpoint_sha256']==a.checkpoint_sha256
    assert group['candidates_sha256']==a.candidates_sha256
    assert sha256(a.code_root/'pipeline.py')==candidate['code_sha256']
    assert sha256(a.code_root/'data.py')==candidate['tokenizer_code_sha256']
    if a.device=='cuda' and (not torch.cuda.is_available() or torch.cuda.device_count()!=1):
        raise SystemExit('exactly one allocated GPU must be visible')
    _,EV=legacy_modules(a.code_root)
    import data
    st,world,enc,_,comps=EV.load_state(str(a.archive_root/'runs/nat_v1'),str(a.checkpoint),torch.device(a.device))
    assert tensor_state_sha(st['enc'])==candidate['encoder_sha256']
    assert norm_state_sha(st['norm'])==candidate['normalization_sha256']
    representatives=select_roots(group,budget=100000)
    a.out.mkdir(parents=True)
    rows=[]
    for mechanism,chain in [('one_step_carry',0),('carry_propagation',1)]:
        cases=matched_cases(a.code_root,data,128,4,chain,'validation',2026122804+100*chain+4)
        gates={name:frozen_gates(world,enc,st['S0'],data.tokens(cases['D'],cases[name]).to(world.dev)) for name in ('ER','EC','ES')}
        _,controls=controls_for(candidate,mechanism,world.sites,st['args']['C'])
        for model in world.models:
            measured=[]
            for root in representatives.get(f'{mechanism}:{model}',[]):
                result=path_effects(world,comps,model,cases,gates,root,None,controls[root['site']][0])
                result.update(model=model,mechanism=mechanism,inputs=128,digit=4,chain_length=chain)
                measured.append(result)
            rows.extend(measured)
            write_json(a.out/f'{mechanism}_m{model:02d}.json',measured)
            print(f'COMPLETE native component screen {mechanism} M{model}: {len(measured)} representatives',flush=True)
    roots=functional_roots(rows)
    metadata=dict(analysis_git_commit=git_sha(),checkpoint_sha256=a.checkpoint_sha256,candidates_sha256=a.candidates_sha256,
        group_results_sha256=sha256(a.group_results),split='validation',membership_labels_read=False,
        root_rule='original top3 beta>0.17 per gate; select up to3 per model/function by minimum normal99 lower bound across native-read contrast and both norm controls',
        status='EXPLORATORY_VALIDATION_SCREEN; ORIGINAL_Q1_UNCHANGED; FRESH_CONFIRMATION_REQUIRED')
    write_json(a.out/'roots.json',dict(**metadata,roots=roots))
    write_json(a.out/'screen.json',dict(**metadata,rows=rows))


if __name__=='__main__':
    main()
