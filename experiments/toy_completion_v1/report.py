"""Reproducible synthesis of measured toy results for reports and the research viewer."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import subprocess
from pathlib import Path

import numpy as np

from .attribute import describe
from .audit import git_sha, sha256, write_json


def read_json(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as f:
        return json.load(f)


def csv_rows(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def path_statistics(rows):
    def paired(mode_a, mode_b, metric):
        return describe(np.concatenate([np.asarray(z['raw'][mode_a][metric]) - z['raw'][mode_b][metric] for z in rows]))
    result = dict(native_read=paired('read_same', 'read_changed', 'preference'),
                  necessity_parameter=paired('root_ablate', 'norm_parameter_control', 'margin_drop'),
                  necessity_random=paired('root_ablate', 'norm_random_control', 'margin_drop'),
                  target_necessity_parameter=paired('norm_parameter_control', 'root_ablate', 'preference'),
                  target_necessity_random=paired('norm_random_control', 'root_ablate', 'preference'))
    if all('parent_ablate_restore_root' in z['raw'] for z in rows):
        result.update(restoration=paired('parent_ablate_restore_root', 'parent_ablate', 'preference'),
                      restoration_random=paired('parent_ablate_restore_root', 'parent_ablate_restore_random', 'preference'))
    if all('edge' in z for z in rows):
        result['edge_first_order'] = describe(np.concatenate([z['edge']['first_order_context'] for z in rows]))
        result['edge_finite'] = describe(np.concatenate([z['edge']['finite_effect'] for z in rows]))
    return result


def q1_sensitivity(payload):
    rows=payload['rows']
    keys=[(z['site'],z['feature']) for z in payload['summary']['Q1b_historical_reference']['per_feature']]
    variants={}
    for field in ('kappa_relative','kappa','used'):
        auc=[]
        for key in keys:
            selected=[z for z in rows if (z['site'],z['feature'])==key]
            a=np.array([z[field] for z in selected if z['historical_gamma']==1],float)
            b=np.array([z[field] for z in selected if z['historical_gamma']==0],float)
            auc.append(float((a[:,None]>b).mean()+.5*(a[:,None]==b).mean()))
        variants[field]=float(np.mean(auc))
    positive=np.array([[z['kappa_relative'] for z in sorted(rows,key=lambda z:z['model']) if (z['site'],z['feature'])==key and z['historical_gamma']==1] for key in keys])
    negative=np.array([[z['kappa_relative'] for z in sorted(rows,key=lambda z:z['model']) if (z['site'],z['feature'])==key and z['historical_gamma']==0] for key in keys])
    rng=np.random.default_rng(20261229)
    bootstrap=[]
    for _ in range(5000):
        a=positive[:,rng.integers(positive.shape[1],size=positive.shape[1])]
        b=negative[:,rng.integers(negative.shape[1],size=negative.shape[1])]
        bootstrap.append(float((a[:,:,None]>b[:,None,:]).mean()+.5*(a[:,:,None]==b[:,None,:]).mean()))
    return dict(within_feature_variants=variants, fixed_features_model_cluster_bootstrap_ci95=np.quantile(bootstrap,[.025,.975]).tolist(),
                bootstrap_replicates=5000, bootstrap_seed=20261229,
                qualification='Descriptive interval from resampling eight positive and two presumed negative model identities jointly across features. It does not resolve reference-label uncertainty or broad population generalization.',
                conclusion='Removing the global-margin normalization does not repair near-random attribution; original Q1 remains unchanged.')


def build(results):
    paths = read_json(results / 'phase2_paths/confirmation_paths/path_effects.json.gz')
    groups = read_json(results / 'phase2_groups/group_effects.json.gz')
    graphs = read_json(results / 'phase2_paths/graphs.json')
    faithful = read_json(results / 'phase1_refit/fresh_functional_confirmation/diagnostics.json')
    with (results / 'phase1_refit/fresh_functional_confirmation/accuracy.csv').open() as f:
        source = list(csv.DictReader(f))
        accuracy = [dict(model=int(row['model']), replaced_accuracy=float(row['accuracy']),
                         native_accuracy=float(next(z['accuracy'] for z in source if z['model']==row['model'] and z['scope']=='native')),
                         retention=float(row['retention']), ci95_low=float(row['ci95_low']), ci95_high=float(row['ci95_high']))
                    for row in source if row['scope']=='all']
    with (results / 'native_reference/reference_membership.csv').open() as f:
        reference = list(csv.DictReader(f))
    group_rows = []
    for mechanism in ('one_step_carry', 'carry_propagation'):
        for model in range(1, 11):
            records = [z for z in groups['rows'] if z['mechanism'] == mechanism and z['model'] == model]
            def contrast(mode_a, mode_b, metric, records=records):
                return describe(np.concatenate([np.asarray(z['raw'][mode_a][metric]) - z['raw'][mode_b][metric] for z in records]))
            group_rows.append(dict(model=model, mechanism=mechanism, split='validation',
                frozen_gate_native_read=contrast('read_same_donor', 'read_changed_donor', 'target_preference'),
                gated_donor=contrast('same_donor', 'changed_donor', 'target_preference'),
                necessity_norm=contrast('ablate', 'norm_control', 'margin_drop'),
                necessity_random=contrast('ablate', 'random_control', 'margin_drop'),
                status='GROUP_EVIDENCE; NOT_FULL_MECHANISM_MEMBERSHIP'))
    graph_rows, flat_paths = [], []
    for key, graph in graphs['graphs'].items():
        selected = [z for z in paths['rows'] if z['graph_key'] == key]
        model, mechanism = selected[0]['model'], selected[0]['mechanism']
        primary_chain = 0 if mechanism == 'one_step_carry' else 1
        primary = [z for z in selected if z['chain_length'] == primary_chain]
        evidence = path_statistics(primary)
        contexts = []
        for z in selected:
            stats = path_statistics([z])
            contexts.append(dict(digit=z['digit'], chain_length=z['chain_length'], **stats))
            row = dict(model=model, mechanism=mechanism, graph=key, layer=graph['root']['matrix'][0],
                matrix=graph['root']['matrix'][1], feature=graph['root']['feature'],
                digit=z['digit'], chain_length=z['chain_length'], inputs=z['inputs'])
            for name, stat in stats.items():
                row.update({name: stat['mean'], name+'_ci_low': stat['ci95'][0], name+'_ci_high': stat['ci95'][1],
                            name+'_normal99_lower': stat['normal99_lower']})
            flat_paths.append(row)
        graph_rows.append(dict(key=key, model=model, mechanism=mechanism, root=graph['root'],
            parent_count=len(graph['parents']), parents=graph['parents'][:8],
            selected_parent=graph['selected_parent'], evidence=evidence, contexts=contexts,
            primary_chain=primary_chain, status='CANDIDATE; NOT_A_COMPLETE_VALIDATED_CIRCUIT',
            coverage=graph['coverage'], active_edge_inputs=graph['active_edge_inputs']))
    q1file = results / 'q1_frozen/confirmation/q1.json.gz'
    q1payload = read_json(q1file) if q1file.exists() else None
    q1 = q1payload['summary'] if q1payload else None
    functional_graphs=[]
    functional_file=results/'functional_screen/confirmation_paths/path_effects.json.gz'
    if functional_file.exists():
        function_paths=read_json(functional_file)
        for key,graph in function_paths['graphs'].items():
            selected=[z for z in function_paths['rows'] if z['graph_key']==key]
            model,mechanism=selected[0]['model'],selected[0]['mechanism']
            chain=0 if mechanism=='one_step_carry' else 1
            stats=path_statistics([z for z in selected if z['chain_length']==chain])
            contexts=[]
            for z in selected:
                measured=path_statistics([z])
                contexts.append(dict(digit=z['digit'],chain_length=z['chain_length'],**measured))
                row=dict(model=model,mechanism=mechanism,graph=key,selection_screen='finite_validation_effects',
                         layer=graph['root']['matrix'][0],matrix=graph['root']['matrix'][1],feature=graph['root']['feature'],
                         digit=z['digit'],chain_length=z['chain_length'],inputs=z['inputs'])
                for name,stat in measured.items():
                    row.update({name:stat['mean'],name+'_ci_low':stat['ci95'][0],name+'_ci_high':stat['ci95'][1],name+'_normal99_lower':stat['normal99_lower']})
                flat_paths.append(row)
            functional_graphs.append(dict(key=key,model=model,mechanism=mechanism,root=graph['root'],
                parent_count=len(graph['parents']),parents=graph['parents'][:8],selected_parent=graph['selected_parent'],
                evidence=stats,contexts=contexts,primary_chain=chain,status='CANDIDATE; NOT_A_COMPLETE_VALIDATED_CIRCUIT',
                coverage=graph['coverage'],active_edge_inputs=graph['active_edge_inputs']))
    return dict(schema_version=1, title='Existing arithmetic experiment completion', population='nat_v1',
        archive_commit='c1ca51ed5a3bc3377ebcaabd15405e27762ca6d3',
        checkpoint_sha256=paths['checkpoint_sha256'],
        claim_status='SHARED_CAUSALLY_VALIDATED_MECHANISMS_NOT_ESTABLISHED',
        functional_faithfulness=accuracy, functional_details=faithful.get('status'),
        native_reference=reference, group_attribution=group_rows, graphs=graph_rows, functional_graphs=functional_graphs, Q1=q1,
        Q1_sensitivity=q1_sensitivity(q1payload) if q1payload else None,
        controlled_replication=read_json(results/'controlled_replay/summary.json') if (results/'controlled_replay/summary.json').exists() else None,
        replication=dict(dictionary_seeds=1, required_seeds=3, status='NOT_ESTABLISHED'),
        evidence_notes=[
            'Group measurements are validation diagnostics. Path effects use a separately sealed graph and confirmation inputs.',
            'A native-read response under frozen recipient gates separates native parameter information from a shared gate cue.',
            'Read response, norm, necessity or restoration alone does not establish equivalent cross-model computation.',
            'The root screen is a bounded diagnostic: beta representatives plus native-read specificity. Negative findings do not exhaust the dictionary.',
            'All confidence intervals are input-level and unadjusted for multiple component tests. Two presumed negative models do not establish broad negative-control precision.',
            'M7/M8 remain unresolved for complete propagation absence. Historical reference labels are preserved separately.',
            'Historical dictionary reconstruction/health failures remain despite passing functional retention.',
        ], provenance={
            'group_job':'57284047', 'path_job':'57287265',
            'graph_manifest_sha256':sha256(results / 'phase2_paths/graphs.json'),
            'candidate_manifest_sha256':sha256(results / 'phase2_groups/candidates.json'),
            'path_payload_sha256':sha256(results / 'phase2_paths/confirmation_paths/path_effects.json.gz'),
        }), flat_paths


def figures(data, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none', 'font.size':10})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    models = [row['model'] for row in data['functional_faithfulness']]
    retention = [row['retention'] for row in data['functional_faithfulness']]
    axes[0].bar(models, np.asarray(retention) * 100, color='#256e86')
    axes[0].axhline(95, color='#b96018', ls='--', label='95% acceptance')
    axes[0].set(ylim=(85,101), xticks=models, xlabel='Source model', ylabel='Accuracy retention (%)', title='Frozen-gate full matrix replacement')
    axes[0].legend(frameon=False)
    rows = [r for r in data['group_attribution'] if r['mechanism']=='carry_propagation']
    means = [r['frozen_gate_native_read']['mean'] for r in rows]
    lows = [r['frozen_gate_native_read']['ci95'][0] for r in rows]
    highs = [r['frozen_gate_native_read']['ci95'][1] for r in rows]
    axes[1].errorbar(models, means, yerr=[np.asarray(means)-lows,np.asarray(highs)-means], fmt='o', color='#256e86', capsize=3)
    axes[1].axhline(0,color='#999',lw=1)
    axes[1].set(xticks=models,xlabel='Source model',ylabel='Changed-minus-same digit preference',title='Propagation group native-read response (validation)')
    fig.tight_layout()
    fig.savefig(out / 'faithfulness_and_group_attribution.svg')
    fig.savefig(out / 'faithfulness_and_group_attribution.png', dpi=180)
    plt.close(fig)
    for mechanism in ('one_step_carry','carry_propagation'):
        fig, axes = plt.subplots(5, 2, figsize=(13,16))
        for model, ax in zip(range(1,11), axes.flat, strict=True):
            graph = next(g for g in data['graphs'] if g['model']==model and g['mechanism']==mechanism)
            parents = graph['parents'][:4]
            for index, parent in enumerate(parents):
                y = (index + 1) / (len(parents)+1)
                label = f"L{parent['matrix'][0]+1} {parent['matrix'][1]}\nc={parent['feature']}"
                ax.text(.14,y,label,ha='center',va='center',fontsize=8,bbox=dict(boxstyle='round',fc='#e4eef2',ec='#3c7383'))
                ax.annotate('',xy=(.76,.5),xytext=(.34,y),arrowprops=dict(arrowstyle='->',color='#3c7383',alpha=.6))
            root = graph['root']
            ax.text(.84,.5,f"L{root['matrix'][0]+1} {root['matrix'][1]}\nc={root['feature']}",ha='center',va='center',fontsize=8,bbox=dict(boxstyle='round',fc='#fff2cc',ec='#a47c25'))
            ax.set_title(f'M{model}: candidate gradient parents (first root)')
            ax.set(xlim=(-.05,1.05),ylim=(0,1))
            ax.axis('off')
        fig.suptitle(mechanism.replace('_',' ').title()+' — candidate one-hop graphs; no full circuit validation',fontsize=14)
        fig.tight_layout(rect=(0,0,1,.97))
        fig.savefig(out / (mechanism+'_candidate_graphs.svg'))
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--dashboard-json',type=Path)
    p.add_argument('--official',action='store_true',help='require a clean committed exporter checkout')
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f'refusing to overwrite {a.out}')
    state=subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],text=True).strip()
    if a.official and state:
        raise SystemExit('official synthesis requires a clean committed exporter checkout')
    a.out.mkdir(parents=True)
    data, paths = build(a.results)
    data['exporter']=dict(git_commit=git_sha(),code_sha256=sha256(Path(__file__)),official_clean_checkout=a.official,
                          source_artifact_sha256={str(path.relative_to(a.results)):sha256(path) for path in sorted(a.results.rglob('*'))
                                                  if path.is_file() and path.suffix in ('.gz','.csv') and 'synthesis_' not in str(path)})
    write_json(a.out / 'research_summary.json', data)
    csv_rows(a.out / 'component_path_effects.csv', paths)
    groups = []
    for row in data['group_attribution']:
        z = {key:row[key] for key in ('model','mechanism','split','status')}
        for key in ('frozen_gate_native_read','gated_donor','necessity_norm','necessity_random'):
            stat = row[key]
            z.update({key:stat['mean'],key+'_ci_low':stat['ci95'][0],key+'_ci_high':stat['ci95'][1],key+'_n':stat['n']})
        groups.append(z)
    csv_rows(a.out / 'group_attribution.csv',groups)
    membership=[]
    for reference in data['native_reference']:
        model=int(reference['model'])
        mechanism=reference['mechanism']
        measured=next(z for z in data['group_attribution'] if z['model']==model and z['mechanism']==mechanism)
        statistic=measured['frozen_gate_native_read']
        membership.append(dict(model=model,mechanism=mechanism,prior_native_reference=reference['prior_reference_label'],
            qualified_native_reference=reference['evidence_qualified_label'],ASPD_circuit_membership='UNRESOLVED',
            native_read_group_validation_mean=statistic['mean'],native_read_group_validation_ci_low=statistic['ci95'][0],
            native_read_group_validation_ci_high=statistic['ci95'][1],native_read_group_validation_inputs=statistic['n'],
            functional_candidate_paths=sum(g['model']==model and g['mechanism']==mechanism for g in data['functional_graphs'])))
    csv_rows(a.out/'model_mechanism_attribution.csv',membership)
    fidelity=[]
    utilization=[]
    for model in range(1,11):
        values=read_json(a.results/f'phase1_refit/fresh_functional_confirmation/model_{model:02d}.json')
        for kind in ('activation_layers','internal_matrices'):
            for key,measurement in values[kind].items():
                fidelity.append(dict(model=model,kind=kind,physical_context=key,**measurement))
        for site,measurement in values['dictionary_health'].items():
            utilization.append(dict(model=model,site=site,**{key:value for key,value in measurement.items() if not isinstance(value,(list,dict))}))
    csv_rows(a.out/'matrix_and_activation_fidelity.csv',fidelity)
    csv_rows(a.out/'dictionary_utilization.csv',utilization)
    figures(data,a.out)
    if a.dashboard_json:
        write_json(a.dashboard_json,data)


if __name__=='__main__':
    main()
