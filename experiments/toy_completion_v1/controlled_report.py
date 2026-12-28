"""Summarize held-out functional group diagnostics from preserved pop_v1 seeds."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from .attribute import describe
from .audit import git_sha, sha256, write_json


def read(path):
    with gzip.open(path,'rt') as f:
        return json.load(f)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    a=p.parse_args()
    rows=[]
    seeds=[]
    for seed in range(3):
        root=a.results/f'seed{seed}'
        payload=read(root/'group_effects.json.gz')
        manifest=json.loads((root/'candidates.json').read_text())
        seeds.append(dict(seed=seed,checkpoint=payload['checkpoint'],checkpoint_sha256=payload['checkpoint_sha256'],
            candidate_sha256=payload['candidates_sha256'],encoder_sha256=manifest['encoder_sha256'],
            input_cases_sha256=payload['input_cases_sha256'],C_per_site=manifest['C_per_site'],K_per_site=manifest['K_per_site'],
            candidates={key:len(value) for key,value in manifest['candidates'].items()}))
        for mechanism in ('one_step_carry','carry_propagation'):
            for model in range(1,11):
                selected=[z for z in payload['rows'] if z['mechanism']==mechanism and z['model']==model]
                if not selected:
                    continue
                def effect(first,second,metric,selected=selected):
                    return describe(np.concatenate([np.asarray(z['raw'][first][metric])-z['raw'][second][metric] for z in selected]))
                # This join occurs after measurement; selection/measurement never
                # reads the controlled rule's model membership.
                gamma=int(model!=10) if mechanism=='one_step_carry' else int(model<=7)
                rows.append(dict(seed=seed,model=model,mechanism=mechanism,behavioral_reference=gamma,
                    native_read=effect('read_same_donor','read_changed_donor','target_preference'),
                    gated_donor=effect('same_donor','changed_donor','target_preference'),
                    necessity_norm=effect('ablate','norm_control','margin_drop'),
                    necessity_random=effect('ablate','random_control','margin_drop')))
    comparisons=[]
    for seed in range(3):
        for mechanism in ('one_step_carry','carry_propagation'):
            selected=[z for z in rows if z['seed']==seed and z['mechanism']==mechanism]
            positive=np.array([z['native_read']['mean'] for z in selected if z['behavioral_reference']==1])
            negative=np.array([z['native_read']['mean'] for z in selected if z['behavioral_reference']==0])
            auc=float((positive[:,None]>negative).mean()+.5*(positive[:,None]==negative).mean()) if len(positive) and len(negative) else None
            comparisons.append(dict(seed=seed,mechanism=mechanism,descriptive_group_ranking_auroc=auc,
                positive_models=len(positive),behavioral_negative_models=len(negative),
                negatives_with_positive_read_99_lower=sum(z['behavioral_reference']==0 and z['native_read']['normal99_lower']>0 for z in selected),
                interpretation='Group score diagnostic; not original within-feature Q1 and not a faithful-decomposition pass'))
    correlations=[]
    for mechanism in ('one_step_carry','carry_propagation'):
        for first,second in ((0,1),(0,2),(1,2)):
            def values(seed,mechanism=mechanism):
                return [z['native_read']['mean'] for z in sorted(rows,key=lambda z:z['model']) if z['seed']==seed and z['mechanism']==mechanism]
            x,y=values(first),values(second)
            correlation=float(np.corrcoef(x,y)[0,1]) if len(x)==len(y) and len(x)>=2 and np.std(x)>0 and np.std(y)>0 else None
            correlations.append(dict(mechanism=mechanism,seeds=[first,second],per_model_effect_pearson=correlation,
                                      interpretation='Continuous function-level score stability, not component-ID overlap or Q1d membership stability'))
    result=dict(population='pop_v1',dictionary_seeds=3,new_training=False,source_models_reused=True,
        analysis_git_commit=git_sha(),analysis_code_sha256=sha256(Path(__file__)),
        source_configuration='two-site C512 K8 staged, preserved seed0/1/2',
        faithfulness_status='FAILED_HISTORICAL_GATE; worst retentions approximately 0.828/0.762/0.724',
        natural_population_Q1d='NOT_ESTABLISHED; these are different population/configuration checkpoints',
        seeds=seeds,ranking_comparisons=comparisons,effect_correlations=correlations,rows=rows,
        source_payload_sha256={f'seed{seed}':sha256(a.results/f'seed{seed}/group_effects.json.gz') for seed in range(3)})
    write_json(a.results/'summary.json',result)
    flat=[]
    for row in rows:
        z={key:row[key] for key in ('seed','model','mechanism','behavioral_reference')}
        for key in ('native_read','gated_donor','necessity_norm','necessity_random'):
            v=row[key]
            z.update({key:v['mean'],key+'_ci_low':v['ci95'][0],key+'_ci_high':v['ci95'][1],key+'_normal99_lower':v['normal99_lower'],key+'_n':v['n']})
        flat.append(z)
    with (a.results/'model_effects.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]) if flat else ['seed','model','mechanism'])
        writer.writeheader()
        writer.writerows(flat)
    print(json.dumps(dict(rankings=comparisons,correlations=correlations)),flush=True)


if __name__=='__main__':
    main()
