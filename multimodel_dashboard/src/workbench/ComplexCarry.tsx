import { useState } from "react";
import study from "./data/complexCarry.json";
import "./complexCarry.css";

type Node = [layer: number, matrix: string, feature: number];
type Stat = { mean: number; ci95: number[] };
type Status = "validated" | "partial" | "candidate" | "insufficient" | "ineligible";
type Edge = { source: Node; target: Node; pass_first_order: number; pass_finite: number; off_first_order: number; off_finite: number };
type Context = {
  passed: boolean;
  off_sum?: number;
  wrap?: boolean;
  effects?: Record<string, Stat>;
  contrasts?: Record<string, Stat | Record<string, Stat>>;
  failed?: string[];
  finite_edges?: Edge[];
  relay_edges?: Edge[];
  blockers?: Record<string, { n: number; effects: Record<string, Stat> }>;
  relay?: Record<string, Stat>;
};
type Level = { status: Status; coverage_followup?: boolean; path: Record<string, Node[] | string>; contexts: Context[] };
type Model = {
  model: number;
  retention: number;
  levels: Record<string, Level>;
  relay: { path: Node[]; contexts: Context[]; passed: boolean };
};
type Study = { models: Model[]; levels: Record<string, string>; coverage: Record<string, number[]>; downstream_relay: number[] };

const { models, levels, coverage, downstream_relay } = study as unknown as Study;
const release = "https://github.com/ntvinh2005/multimodel-ASPD/tree/main/experiments/toy_complex_v1";
const name = ([layer, projection, component]: Node) => `L${layer + 1} ${projection.replace("_proj", "")} c${component}`;
const format = (v: number) => v.toFixed(2);
const interval = (stat: Stat) => `${format(stat.mean)} [${stat.ci95.map(format).join(", ")}]`;
const statuses: Record<Status, { label: string; short: string }> = {
  validated: { label: "Causally validated", short: "Validated" },
  partial: { label: "Partially validated", short: "Partial" },
  candidate: { label: "Candidate", short: "Candidate" },
  insufficient: { label: "No sufficient evidence", short: "Insufficient" },
  ineligible: { label: "Ineligible for a faithful-decomposition claim", short: "Ineligible" },
};
const effects = [
  ["native", "Native carry contrast"],
  ["pass", "Sender transfer"],
  ["off", "Off-state transfer"],
  ["mediation", "Blocked at receiver"],
  ["replay", "Receiver replay"],
  ["ablation", "Clean ablation"],
  ["restoration", "Clean restoration"],
];
const failureLabels: Record<string, string> = {
  transfer_scale: "transfer magnitude", mediated_scale: "fraction blocked",
  specificity: "transit specificity", mediation_specificity: "blocking specificity",
  inactive_upper: "positive off-state leakage", inactive_lower: "negative off-state leakage",
  replay: "receiver replay specificity", replay_control: "random receiver replay control",
  irrelevant_control: "irrelevant sender control", random_control: "norm-matched sender control",
  random_learned_control: "random learned sender control",
};

function Operators({ title, nodes }: { title: string; nodes?: Node[] | string }) {
  if (!Array.isArray(nodes) || nodes.length === 0) return null;
  return <div className="complex-operators">
    <h5>{title}</h5>
    <ul>{nodes.map(node => <li key={name(node)}>{name(node)}</li>)}</ul>
  </div>;
}

function EdgeTable({ edges }: { edges: Edge[] }) {
  if (edges.length === 0) return null;
  return <details><summary>Contextual E and finite component edges</summary>
    <div className="toy-table-scroll"><table>
      <thead><tr><th>Sender</th><th>Receiver</th><th>E, pass</th><th>Finite, pass</th><th>E, off</th><th>Finite, off</th></tr></thead>
      <tbody>{edges.map(edge => <tr key={`${name(edge.source)}→${name(edge.target)}`}>
        <th>{name(edge.source)}</th><td>{name(edge.target)}</td><td>{format(edge.pass_first_order)}</td>
        <td>{format(edge.pass_finite)}</td><td>{format(edge.off_first_order)}</td><td>{format(edge.off_finite)}</td>
      </tr>)}</tbody>
    </table></div>
  </details>;
}

function ModelCard({ model, level, condition }: { model: Model; level: string; condition: number }) {
  const selected = model.levels[level];
  const context = selected.contexts[condition];
  const available = Array.isArray(selected.path.source) || Array.isArray(selected.path.carry);
  const relay = level === "four" ? model.relay.contexts[condition] : undefined;
  const accuracy = Object.entries(context?.contrasts ?? {}).filter(([key]) => key.startsWith("accuracy_"));
  return <article className="complex-model">
    <header><h3>M{model.model}</h3><span className={`complex-status ${selected.status}`}>{statuses[selected.status].label}</span></header>
    <p className="toy-note">Seed-2 accuracy retention {(100 * model.retention).toFixed(2)}%
      {selected.coverage_followup && " · four-hop follow-up pathway"}</p>
    {available && <div className="complex-circuit" aria-label={`M${model.model} tested operator path`}>
      {level === "integrated" ? <>
        <Operators title="Carry input at digit 2" nodes={selected.path.carry} />
        <Operators title="Local E operand at digit 5" nodes={selected.path.local_e} />
        <Operators title="Local D operand at digit 5" nodes={selected.path.local_d} />
        <div className="complex-link">Independent operand and carry edits ↓</div>
      </> : <>
        <Operators title="Sender at edited operand" nodes={selected.path.source} />
        <div className="complex-link">Receiver blocking and replay ↓</div>
      </>}
      <Operators title="Receiver at answer query" nodes={selected.path.sink} />
      {relay?.relay && <>
        <div className="complex-link">{relay.passed ? "Validated downstream relay" : "Tested downstream relay"} ↓</div>
        <Operators title="Later MLP at query" nodes={model.relay.path} />
      </>}
      <div className="complex-endpoint">Answer digit</div>
    </div>}
    {context?.effects && <>
      <div className="toy-table-scroll"><table>
        <thead><tr><th>Effect</th><th>Logits [95% CI]</th></tr></thead>
        <tbody>{effects.map(([key, label]) => <tr key={key}><th>{label}</th><td>{interval(context.effects![key])}</td></tr>)}</tbody>
      </table></div>
      {context.failed && context.failed.length > 0 && <p className="toy-note">
        Unmet contrasts {context.failed.map(key => failureLabels[key] ?? key).join(", ")}.
      </p>}
      {level === "four" || level === "three" ? <details>
        <summary>Blocker effects by transit position</summary>
        <div className="toy-table-scroll"><table>
          <thead><tr><th>Digit</th><th>Tuples</th><th>Sender specificity</th></tr></thead>
          <tbody>{Object.entries(context.blockers ?? {}).map(([position, value]) => <tr key={position}>
            <th>{position}</th><td>{value.n}</td><td>{interval(value.effects.swap)}</td>
          </tr>)}</tbody>
        </table></div>
      </details> : null}
      <EdgeTable edges={context.finite_edges ?? []} />
    </>}
    {relay?.relay && <details>
      <summary>Downstream MLP relay evidence</summary>
      <p>Blocking specificity {interval(relay.relay.relay_block_specificity)}. Replay specificity {interval(relay.relay.relay_replay_specificity)}.</p>
      <EdgeTable edges={relay.relay_edges ?? []} />
    </details>}
    {accuracy.length > 0 && <div className="toy-table-scroll"><table>
      <thead><tr><th>Factorial intervention</th><th>Correct digit</th></tr></thead>
      <tbody>{accuracy.map(([key, score], i) => <tr key={key}>
        <th>{["Clean recipient", "Carry edit", "Local operand edit", "Joint edit"][i]}</th>
        <td>{(100 * (score as Stat).mean).toFixed(1)}%</td>
      </tr>)}</tbody>
    </table></div>}
    {selected.contexts.length === 0 && <p>No held-out test for this model at this level.</p>}
  </article>;
}

export default function ComplexCarry() {
  const [level, setLevel] = useState("four");
  const [left, setLeft] = useState(10);
  const [right, setRight] = useState(coverage.four.find(id => id !== 10) ?? 3);
  const [condition, setCondition] = useState(0);
  const comparison = [left, right].map(id => models.find(model => model.model === id)!);
  return <section className="toy-panel" aria-label="Arithmetic complexity and coverage">
    <div className="toy-section-title">
      <h2>Arithmetic complexity and model coverage</h2>
      <a href={`${release}/REPORT.md`}>Scientific report ↗</a>
    </div>
    <p>Seed 2. {coverage.four.length} models meet the four-hop carry criterion.
      {" "}{downstream_relay.length} models also meet the downstream MLP relay criterion.</p>
    <div className="toy-table-scroll"><table>
      <thead><tr><th>Model</th>{Object.entries(levels).map(([id, label]) => <th key={id}>{label}</th>)}</tr></thead>
      <tbody>{models.map(model => <tr key={model.model}><th>M{model.model}</th>
        {Object.keys(levels).map(id => {
          const { status } = model.levels[id];
          return <td key={id}><button type="button" className={`complex-status ${status}`}
            aria-label={`Compare M${model.model}, ${levels[id]}, ${statuses[status].label}`}
            onClick={() => { setLevel(id); setLeft(model.model); setCondition(0); }}>{statuses[status].short}</button></td>;
        })}
      </tr>)}</tbody>
      <tfoot><tr><th>Validated</th>{Object.keys(levels).map(id => <td key={id}>{coverage[id].length}/9 eligible</td>)}</tr></tfoot>
    </table></div>
    <div className="toy-controls">
      <label>Computation <select value={level} onChange={e => { setLevel(e.target.value); setCondition(0); }}>
        {Object.entries(levels).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
      </select></label>
      <label>Left model <select value={left} onChange={e => setLeft(Number(e.target.value))}>
        {models.map(model => <option key={model.model} value={model.model}>M{model.model}</option>)}
      </select></label>
      <label>Right model <select value={right} onChange={e => setRight(Number(e.target.value))}>
        {models.map(model => <option key={model.model} value={model.model}>M{model.model}</option>)}
      </select></label>
      <label>Control condition <select value={condition} onChange={e => setCondition(Number(e.target.value))}>
        {(level === "integrated" ? ["No wrap", "Wrap"] : level === "local"
          ? ["Always kills", "Always generates"] : ["Transit sum eight", "Transit sum ten"]).map((label, i) =>
          <option key={i} value={i}>{label}</option>)}
      </select></label>
    </div>
    <div className="complex-comparison">
      {comparison.map((model, i) => <ModelCard key={i} model={model} level={level} condition={condition} />)}
    </div>
    <p className="toy-note">Each condition uses 96 held-out matched tuples. Relay tests use a fresh set. Arrows show intervention dependencies between coalitions.</p>
    <p><a href={`${release}/results/circuits.pdf`}>Circuit diagrams ↗</a> · <a href={`${release}/results`}>Data and intervention receipts ↗</a></p>
  </section>;
}
