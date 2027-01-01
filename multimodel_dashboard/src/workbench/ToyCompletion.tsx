import { useState } from "react";
import DistributedCarry from "./DistributedCarry";
import SharedCarry from "./SharedCarry";
import ComplexCarry from "./ComplexCarry";
import CarryMechanisms from "./CarryMechanisms";
import SplitCarry from "./SplitCarry";
import M4Circuit from "./M4Circuit";
import M4Decisive from "./M4Decisive";
import FinalCrossModel from "./FinalCrossModel";
import ToyAmplification from "./ToyAmplification";
import ToyTransplantation from "./ToyTransplantation";
import ToyDirectTransplantation from "./ToyDirectTransplantation";
import ToyTransplantVerification from "./ToyTransplantVerification";
import ToyRecipientAdaptation from "./ToyRecipientAdaptation";
import ToyDonorGuided from "./ToyDonorGuided";
import ToyTransplantCeiling from "./ToyTransplantCeiling";
import ToyTransplantRobust from "./ToyTransplantRobust";
import ToyFinal from "./ToyFinal";
import payload from "./data/toyCompletion.json";
import "./toyCompletion.css";

type Stat = { mean: number; ci95: number[]; normal99_lower: number; n: number };
type Node = { matrix: (string | number)[]; feature: number; site?: string };
type Parent = Node & { top10_input_count: number; inputs: number; signed_context_mean: number; mean_absolute_context_edge: number; mean_absolute_token_edge: number[] };
type Graph = { key: string; model: number; mechanism: string; root: Node; parents: Parent[]; selected_parent: Parent | null; parent_count: number; evidence: Record<string, Stat>; contexts: ({ digit: number; chain_length: number } & Record<string, Stat | number>)[]; status: string };
type Controlled = { dictionary_seeds: number; faithfulness_status: string; ranking_comparisons: { seed: number; mechanism: string; descriptive_group_ranking_auroc: number | null; behavioral_negative_models: number; negatives_with_positive_read_99_lower: number }[] };
type Release = Omit<typeof payload, "graphs" | "controlled_replication"> & { graphs: Graph[]; functional_graphs?: Graph[]; controlled_replication?: Controlled | null };
const data = payload as Release;
const pct = (value: number) => `${(100 * value).toFixed(2)}%`;
const num = (value: number) => value.toFixed(3);
const nodeName = (node: Node) => `L${Number(node.matrix[0]) + 1} ${node.matrix[1]} · c=${node.feature}`;
const source = "https://github.com/ntvinh2005/multimodel-ASPD/tree/main/experiments/toy_completion_v1";
const endpointNames: Record<string, string> = {
  native_read: "Native-read changed-minus-same · target logit preference",
  necessity_parameter: "Root ablation minus parameter control · mean winning margin",
  necessity_random: "Root ablation minus random control · mean winning margin",
  target_necessity_parameter: "Root ablation minus parameter control · target logit preference",
  target_necessity_random: "Root ablation minus random control · target logit preference",
  restoration: "Root restoration after parent ablation · target logit preference",
  restoration_random: "Root restoration minus random restoration · target logit preference",
  edge_first_order: "First-order context E · downstream coefficient",
  edge_finite: "Exact parent-ablation effect · downstream coefficient",
};

export default function ToyCompletion() {
  const [model, setModel] = useState(1);
  const [mechanism, setMechanism] = useState("carry_propagation");
  const [rootIndex, setRootIndex] = useState(0);
  const [parentIndex, setParentIndex] = useState(0);
  const [selection, setSelection] = useState("magnitude");
  const graphs = selection === "functional" ? data.functional_graphs ?? [] : data.graphs;
  const choices = graphs.filter(g => g.model === model && g.mechanism === mechanism);
  const graph = choices[rootIndex] ?? choices[0];
  const parent = graph?.parents[parentIndex] ?? graph?.parents[0];
  const q1 = data.Q1;
  const groupRows = data.group_attribution.filter(row => row.mechanism === "carry_propagation");

  return <main className="toy-page">
    <header className="toy-header"><div><span className="toy-eyebrow">MULTIMODEL ASPD / nat_v1</span><h1>Arithmetic experiment notebook</h1><p>Ten independently trained addition transformers. Preserved experiments, measured interventions and unresolved claims.</p></div><a href="?">Back to research workbench ↗</a></header>
    <ToyFinal />
    <ToyAmplification />
    <ToyTransplantRobust />
    <ToyTransplantCeiling />
    <ToyDonorGuided />
    <ToyRecipientAdaptation />
    <ToyTransplantVerification />
    <ToyDirectTransplantation />
    <ToyTransplantation />
    <FinalCrossModel />
    <section className="toy-status"><span className="toy-badge">ARCHIVED ATTRIBUTION AND FIDELITY</span><h2>Faithfulness recovered. Model attribution remains unresolved.</h2><p>All ten decomposed models in the historical refit checkpoint retain at least 95% of native accuracy. Original single-feature Q1 still fails. The pathway tests below report causal evidence by model, dictionary and carry context.</p></section>
    <section className="toy-metrics" aria-label="Current evaluation results">
      <article><span>Worst accuracy retention</span><strong>{pct(Math.min(...data.functional_faithfulness.map(row => row.retention)))}</strong><small>Acceptance ≥95% in every model</small></article>
      <article><span>Q1a · positive controls</span><strong>{q1 ? pct(q1.Q1a.positive_control_share) : "Pending"}</strong><small>Required ≥95% · failed</small></article>
      <article><span>Q1b · within-feature AUROC</span><strong>{q1 ? q1.Q1b_historical_reference.within_feature_auroc.toFixed(4) : "Pending"}</strong><small>Required ≥0.90 · failed</small></article>
      <article><span>Q1c · historical false positives</span><strong>{q1 ? pct(q1.Q1c_historical_reference.false_positive_rate) : "Pending"}</strong><small>Required ≤5% · failed</small></article>
    </section>
    <section className="toy-panel"><div className="toy-section-title"><div><span className="toy-eyebrow">FUNCTIONAL FIDELITY / FRESH CONFIRMATION</span><h2>Full matrix replacement, by source model</h2></div><a href={`${source}/PHASE1_RESULTS.md`}>Report & provenance ↗</a></div>
      <p>4,096 confirmation inputs. Gates are frozen from clean shared-encoder inputs; native downstream activations are recomputed. Only M9’s final MLP output factors and bias received a 500-step same-loss refit. Historical dictionary-health failures remain.</p>
      <div className="toy-table-scroll"><table><thead><tr><th>Model</th><th>Native accuracy</th><th>Replaced accuracy</th><th>Retention</th><th>95% CI, replaced accuracy</th></tr></thead><tbody>{data.functional_faithfulness.map(row => <tr key={row.model}><th>M{row.model}</th><td>{pct(row.native_accuracy)}</td><td>{pct(row.replaced_accuracy)}</td><td><span className="toy-retention" style={{ width: `${row.retention * 100}%` }} />{pct(row.retention)}</td><td>{pct(row.ci95_low)} – {pct(row.ci95_high)}</td></tr>)}</tbody></table></div>
    </section>
    <section className="toy-panel"><div className="toy-section-title"><div><span className="toy-eyebrow">MODEL-SPECIFIC GROUP RESPONSE / VALIDATION</span><h2>Native information versus a shared gate cue</h2></div><span className="toy-badge">GROUP EVIDENCE</span></div><p>Changed-carry versus same-carry donor reads, with the recipient gate fixed. A large group response is preliminary causal evidence, not proof of functional equivalence. These measurements did not use reference model membership for candidate selection.</p>
      <div className="toy-table-scroll"><table><thead><tr><th>Model</th><th>Native propagation reference</th><th>Native-read contrast, 95% CI</th><th>Ablation minus norm control</th><th>ASPD circuit membership</th></tr></thead><tbody>{groupRows.map(row => { const ref = data.native_reference.find(r => Number(r.model) === row.model && r.mechanism === "carry_propagation"); return <tr key={row.model}><th>M{row.model}</th><td>{ref?.evidence_qualified_label === "positive" ? "Positive" : "Unresolved · partial native effect"}</td><td>{num(row.frozen_gate_native_read.mean)} [{row.frozen_gate_native_read.ci95.map(num).join(", ")}]<small>n={row.frozen_gate_native_read.n}</small></td><td className={row.necessity_norm.mean < 0 ? "toy-negative" : ""}>{num(row.necessity_norm.mean)}</td><td>Not established</td></tr>; })}</tbody></table></div>
      <p className="toy-note">The historical table labelled M7/M8 negative. Their small, nonzero native effects make complete mechanistic absence unresolved. Qualified Q1b/c are insufficiently powered. Twenty feature-model pairs include only two presumed negative networks.</p>
    </section>
    <section className="toy-panel"><div className="toy-section-title"><div><span className="toy-eyebrow">COMPONENT DEPENDENCIES / HELD-OUT PATH TESTS</span><h2>Inspect candidate computational paths</h2></div><span className="toy-badge">CANDIDATE GRAPH</span></div>
      <div className="toy-controls"><label>Computation<select value={mechanism} onChange={e => { setMechanism(e.target.value); setRootIndex(0); setParentIndex(0); }}><option value="carry_propagation">Carry propagation</option><option value="one_step_carry">One-step carry</option></select></label><label>Source model<select value={model} onChange={e => { setModel(Number(e.target.value)); setRootIndex(0); setParentIndex(0); }}>{Array.from({ length: 10 }, (_, i) => <option key={i} value={i + 1}>M{i + 1}</option>)}</select></label><label>Selection screen<select value={selection} onChange={e => { setSelection(e.target.value); setRootIndex(0); setParentIndex(0); }}><option value="magnitude">Native-read magnitude · first confirmation</option>{data.functional_graphs && <option value="functional">Finite causal effects · new confirmation</option>}</select></label><label>Representative<select value={rootIndex} onChange={e => { setRootIndex(Number(e.target.value)); setParentIndex(0); }}>{choices.map((g, i) => <option key={g.key} value={i}>{nodeName(g.root)}</option>)}</select></label></div>
      {graph ? <><p>Archived E(b→a) = (∂eₐ/∂eᵦ)eᵦ, summed over all 18 source-token positions. Per-input Top10 parents are selected before aggregation. Layers are shown one-based; feature IDs remain site-specific.</p>
        <div className="toy-graph"><svg viewBox="0 0 1000 440" role="img" aria-label={`Candidate ${mechanism.replaceAll("_", " ")} graph for M${model}`}><defs><marker id="toy-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8" fill="#4d8795" /></marker></defs>{graph.parents.map((p, index) => { const y = 25 + index * 51; return <g key={`${p.matrix.join(":")}:${p.feature}`} onClick={() => setParentIndex(index)} className="toy-svg-parent"><path d={`M355 ${y + 18} C520 ${y + 18}, 590 215, 690 215`} fill="none" stroke={index === parentIndex ? "#0f6374" : "#9bb7bd"} strokeWidth={index === parentIndex ? 3 : 1.3} markerEnd="url(#toy-arrow)" /><rect x="20" y={y} width="335" height="36" rx="8" fill={index === parentIndex ? "#d8edf1" : "#f2f7f8"} stroke="#aac6cb" /><text x="34" y={y + 23}>{nodeName(p)} · {p.top10_input_count}/{p.inputs}</text></g>; })}<rect x="700" y="180" width="285" height="70" rx="12" fill="#fff0ce" stroke="#a57d2a" /><text x="718" y="208">Selected downstream representative</text><text x="718" y="232">{nodeName(graph.root)}</text></svg></div>
        <p className="toy-note">Showing {graph.parents.length} of {graph.parent_count} aggregated candidate parents. Click a parent to inspect token evidence. Gradient edges describe first-order dependence. Finite effects and downstream restoration are separate measurements.</p>
        {parent && <div className="toy-token-evidence"><strong>{nodeName(parent)}</strong><span>Mean signed context E: {num(parent.signed_context_mean)} · mean |context E|: {num(parent.mean_absolute_context_edge)}</span><div className="toy-token-bars">{parent.mean_absolute_token_edge.map((v, i) => <div key={i} title={`Token ${i}: mean absolute E ${v}`}><i style={{ height: `${Math.max(1, 65 * v / Math.max(...parent.mean_absolute_token_edge, 1e-9))}px` }} /><small>{i}</small></div>)}</div><small>Source token index, 0–17. Bar height is mean absolute token E; token cancellation can reduce the signed contextual sum.</small></div>}
        <p className="toy-note">Finite edge and restoration tests use the sealed parent: {graph.selected_parent ? nodeName(graph.selected_parent) : "No upstream parent selected"}.</p>
        <div className="toy-table-scroll"><table><thead><tr><th>Confirmation endpoint</th><th>Mean</th><th>Input-bootstrap 95% CI</th><th>n</th></tr></thead><tbody>{Object.entries(graph.evidence).map(([name, stat]) => <tr key={name}><th>{endpointNames[name] ?? name.replaceAll("_", " ")}</th><td>{num(stat.mean)}</td><td>{stat.ci95.map(num).join(" – ")}</td><td>{stat.n}</td></tr>)}</tbody></table></div>
        <details><summary>Per-digit and carry-chain confirmation results</summary><div className="toy-table-scroll"><table><thead><tr><th>Answer digit</th><th>Chain length</th><th>Native-read contrast</th><th>Necessity minus random</th></tr></thead><tbody>{graph.contexts.map(c => <tr key={`${c.digit}:${c.chain_length}`}><td>{c.digit}</td><td>{c.chain_length}</td><td>{num((c.native_read as Stat).mean)}</td><td>{num((c.necessity_random as Stat).mean)}</td></tr>)}</tbody></table></div></details>
      </> : <p>No representative qualified for this bounded follow-up. Attribution is unresolved; this does not establish absence of the computation.</p>}
    </section>
    {data.controlled_replication && <section className="toy-panel"><span className="toy-eyebrow">CONTROLLED POPULATION / THREE PRESERVED DICTIONARY SEEDS</span><h2>Functional ranking replicates; binary membership remains unresolved</h2><p>Three existing pop_v1 checkpoints, with no retraining. Group native-read scores rank behavioral positives above negatives across all seeds. The same ten source models appear in every seed. This is a group diagnostic on a different configuration; it does not pass original within-feature Q1 or natural-population Q1d.</p><div className="toy-table-scroll"><table><thead><tr><th>Dictionary seed</th><th>Computation</th><th>Group-ranking AUROC</th><th>Behavioral negatives with positive 99% read bound</th></tr></thead><tbody>{data.controlled_replication.ranking_comparisons.map(row => <tr key={`${row.seed}:${row.mechanism}`}><td>{row.seed}</td><td>{row.mechanism.replaceAll("_", " ")}</td><td>{row.descriptive_group_ranking_auroc?.toFixed(3) ?? "Unscorable"}</td><td>{row.negatives_with_positive_read_99_lower}/{row.behavioral_negative_models}</td></tr>)}</tbody></table></div><p className="toy-note">Historical controlled-checkpoint faithfulness: failed. Worst-model retention is approximately 82.8%, 76.2% and 72.4% across the three seeds. Positive-sign responses in propagation negatives also limit a binary membership interpretation.</p></section>}
    <DistributedCarry />
    <SharedCarry />
    <ComplexCarry />
    <CarryMechanisms />
    <M4Decisive />
    <M4Circuit />
    <SplitCarry />
    <section className="toy-panel"><h2>What remains unproven</h2><ul>{data.evidence_notes.map(note => <li key={note}>{note}</li>)}</ul><p>Natural-population replication: {data.replication.dictionary_seeds}/{data.replication.required_seeds} dictionary seeds. Q1d and cohort-wide circuit replication remain unresolved.</p><p><a href={`${source}/SCIENTIFIC_REPORT.md`}>Scientific report ↗</a> · <a href={`${source}/AUDIT.md`}>Checkpoint & implementation audit ↗</a> · <a href={`${source}/results`}>Machine-readable results ↗</a> · <a href="https://github.com/ntvinh2005/multimodel-ASPD/tree/c1ca51ed5a3bc3377ebcaabd15405e27762ca6d3/evaluations/minhdatle/toy_models">Preserved historical archive ↗</a></p><p className="toy-hash">Checkpoint SHA256 {data.checkpoint_sha256}</p></section>
  </main>;
}
