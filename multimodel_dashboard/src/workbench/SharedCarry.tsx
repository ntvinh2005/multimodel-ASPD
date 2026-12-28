import { useState } from "react";
import data from "./data/sharedCarry.json";

type Node = [number, string, number];
type Interval = { mean: number; ci95: number[] };
type Edge = {
  source: Node;
  sink: Node;
  pass_first_order: number;
  pass_finite: number;
  off_first_order: number;
  off_finite: number;
};
type Context = {
  digit: number;
  chain: number;
  off_sum: number;
  passes?: boolean;
  effects?: Record<string, Interval>;
  unmet?: string[];
  direction_intervals?: Interval[];
  finite_edges?: Edge[];
  relay_edges?: Edge[];
  relay?: Record<string, Interval>;
};
type PathResult = {
  model: number;
  seed: number;
  path: { source?: Node[]; sink?: Node[]; relay?: { attention: Node[]; mlp: Node[] } };
  contexts: Context[];
  passes_all: boolean;
};

const { rows: results, followup } = data as unknown as {
  rows: PathResult[];
  followup?: { rows: PathResult[]; shared: boolean };
};
const release = "https://github.com/ntvinh2005/multimodel-ASPD/tree/main/experiments/toy_shared_v1";
const nodeLabel = ([layer, matrix, feature]: Node) =>
  `L${layer + 1} ${matrix.replace("_proj", "")} c${feature}`;
const format = (value: number) => value.toFixed(2);
const interval = (stat: Interval) => `${format(stat.mean)} [${stat.ci95.map(format).join(", ")}]`;
const controlNames: Record<string, string> = {
  transfer_scale: "Size of transferred effect",
  mediated_scale: "Fraction blocked at receiver",
  specificity: "Transit specificity",
  mediation_specificity: "Blocking specificity",
  inactive_upper: "Off-state leakage (upper bound)",
  inactive_lower: "Off-state leakage (lower bound)",
  replay: "Receiver replay specificity",
  replay_control: "Random receiver replay control",
  irrelevant_control: "Irrelevant learned sender control",
  random_control: "Random write direction control",
  random_learned_control: "Random learned sender control",
};

function PathDiagram({ row }: { row: PathResult }) {
  const { source, sink, relay } = row.path;
  if (!source || !sink) return <p>No eligible sender was selected during discovery.</p>;
  const groups = [
    { title: "Sender at edited operand", nodes: source, x: 18 },
    ...(relay ? [
      { title: "Attention at answer query", nodes: relay.attention, x: 354 },
      { title: "MLP at answer query", nodes: relay.mlp, x: 690 },
    ] : [{ title: "Receiver at answer query", nodes: sink, x: 354 }]),
  ];
  const height = Math.max(146, 63 + 20 * Math.max(...groups.map(group => Math.ceil(group.nodes.length / 2))));
  const endpoint = 683 + (relay ? 336 : 0);
  return <div className="toy-graph">
    <svg viewBox={`0 0 ${endpoint + 167} ${height}`} role="img" aria-label={`Tested M${row.model} sender and receiver groups`}>
      <defs><marker id="shared-carry-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
        <path d="M0 0 L8 4 L0 8z" fill="#477688" />
      </marker></defs>
      {groups.map(({ title, nodes, x }) => <g key={title}>
        <rect x={x} y="13" width="275" height={height - 26} rx="8" fill="#eaf4f7" stroke="#8baab4" />
        <text x={x + 12} y="36" fontWeight="bold">{title}</text>
        {nodes.map((node, index) => <text key={nodeLabel(node)} x={x + 12 + 127 * (index % 2)}
          y={59 + 20 * Math.floor(index / 2)}>{nodeLabel(node)}</text>)}
      </g>)}
      {groups.map(({ title, x }, index) => <path key={title}
        d={`M${x + 278} 70 H${(groups[index + 1]?.x ?? endpoint) - 5}`}
        stroke="#477688" strokeDasharray={relay && index === 1 ? "4 3" : undefined}
        markerEnd="url(#shared-carry-arrow)" />)}
      {relay && <path d={`M642 105 Q674 ${height - 16}, ${endpoint - 17} ${height - 16} Q${endpoint - 4} ${height - 16}, ${endpoint - 4} 110`}
        fill="none" stroke="#477688" markerEnd="url(#shared-carry-arrow)" />}
      <rect x={endpoint} y="46" width="151" height="64" rx="8" fill="#fff1d2" stroke="#aa7838" />
      <text x={endpoint + 12} y="72">Answer digit</text>
      <text x={endpoint + 12} y="93">Logit contrast</text>
    </svg>
  </div>;
}

export default function SharedCarry() {
  const [model, setModel] = useState(10);
  const [seed, setSeed] = useState(0);
  const [context, setContext] = useState(0);
  const [extended, setExtended] = useState(Boolean(followup));
  const available = extended && followup ? followup.rows : results;
  const row = available.find(candidate => candidate.model === model && (extended || candidate.seed === seed));
  const chooseStudy = (value: boolean) => {
    setExtended(value);
    if (value && model === 3) setModel(10);
  };
  if (!row) return null;
  const inspected = row.contexts[context];
  const testedEdges = [
    ...(inspected?.finite_edges ?? []).map(edge => ({ edge, test: "Operand to query" })),
    ...(inspected?.relay_edges ?? []).map(edge => ({ edge, test: "Attention to MLP" })),
  ];
  const validated = data.seed0_validated_models.map(id => `M${id}`).join(", ");
  return <section className="toy-panel" aria-label="Targeted shared carry study">
    <div className="toy-section-title">
      <h2>Conditional carry transmission</h2>
      <a href={`${release}/REPORT.md`}>Study report ↗</a>
    </div>
    {followup && <p>{followup.shared
      ? "M6 and the extended M10 path passed the same four tests on a fresh holdout."
      : "The receiver extension was tested on a fresh holdout. The cross-model criterion remained unmet in that follow-up."}</p>}
    <p>{data.shared ? `The initial cross-model criterion passed in ${validated} on the repaired dictionary.`
      : `The initial cross-model criterion was unmet. ${validated ? `${validated} passed every repaired-dictionary context.` : "Each repaired-dictionary pathway failed at least one context."}`}
      {" "}An identical sender edit tests whether a transit sum of nine transmits the carry, while sums of eight and ten suppress its influence.</p>
    <div className="toy-table-scroll"><table>
      <thead><tr><th>Model</th>{[0, 1, 2].map(id => <th key={id}>Seed {id}</th>)}</tr></thead>
      <tbody>{[3, 6, 10].map(id => <tr key={id}><th>M{id}</th>
        {results.filter(result => result.model === id).map(result => <td key={result.seed}>
          {result.contexts.filter(item => item.passes).length}/{result.contexts.length} contexts
        </td>)}
      </tr>)}</tbody>
    </table></div>
    <div className="toy-controls">
      {followup && <label>Study <select value={extended ? "followup" : "initial"}
        onChange={event => chooseStudy(event.target.value === "followup")}>
        <option value="initial">Initial confirmation</option>
        <option value="followup">Fresh receiver-extension test</option>
      </select></label>}
      <label>Model <select value={model} onChange={event => setModel(Number(event.target.value))}>
        {(extended ? [6, 10] : [3, 6, 10]).map(id => <option key={id} value={id}>M{id}</option>)}
      </select></label>
      {!extended && <label>Dictionary seed <select value={seed} onChange={event => setSeed(Number(event.target.value))}>
        {[0, 1, 2].map(id => <option key={id} value={id}>{id}</option>)}
      </select></label>}
    </div>
    <h3>{row.passes_all ? "Validated across all tested contexts" : "Candidate pathway"}</h3>
    <PathDiagram row={row} />
    <p className="toy-note">Group arrows show the intervention path. The finite component edges below probe selected dependencies within it.
      {row.path.relay && " Attention and MLP groups can both influence the answer. The relay test measures one route between them."}</p>
    <div className="toy-table-scroll"><table>
      <thead><tr><th>Answer digit</th><th>Transit length</th><th>Off sum</th><th>Pass swap</th><th>Off swap</th>
        <th>Blocked effect</th><th>Receiver replay</th><th>Path test</th></tr></thead>
      <tbody>{row.contexts.map(item => <tr key={`${item.digit}-${item.off_sum}`}>
        <th>{item.digit}</th><td>{item.chain}</td><td>{item.off_sum}</td>
        {["pass", "off", "mediated", "replay"].map(key => <td key={key}>
          {item.effects?.[key] ? interval(item.effects[key]) : "—"}
        </td>)}
        <td>{item.passes ? "Passed" : "Unmet"}</td>
      </tr>)}</tbody>
    </table></div>
    <p className="toy-note">Signed target-logit effects with nominal 95% intervals from 96 matched held-out tuples per context.</p>
    {inspected && <div className="toy-controls">
      <label>Context details <select value={context} onChange={event => setContext(Number(event.target.value))}>
        {row.contexts.map((item, index) => <option key={index} value={index}>
          Digit {item.digit}, transit length {item.chain}, off sum {item.off_sum}
        </option>)}
      </select></label>
    </div>}
    {inspected?.effects && <>
      <p>Native contrast {interval(inspected.effects.native)}. Receiver replay in the off state {interval(inspected.effects.bypass)}.</p>
      <p>Clean path ablation {interval(inspected.effects.lesion)}. Clean receiver restoration {interval(inspected.effects.restore)}.</p>
      {!inspected.passes && <p>Unmet criteria {[
        ...(inspected.unmet ?? []).map(key => controlNames[key]),
        ...(inspected.direction_intervals ?? []).flatMap((stat, id) => stat.ci95[0] <= 0 ? [`Flip direction ${id + 1}`] : []),
      ].join(", ")}.</p>}
      {inspected.relay && <p>Attention-only blocking {interval(inspected.relay.attention_mediated)}.
        Additional MLP blocking {interval(inspected.relay.added_mlp_block)}.
        Relay blocking specificity {interval(inspected.relay.relay_block_specificity)}.
        Relay replay specificity {interval(inspected.relay.relay_replay_specificity)}.</p>}
      <div className="toy-table-scroll"><table>
        <thead><tr><th>Tested dependency</th><th>Sender</th><th>Receiver</th><th>Contextual E, pass</th><th>Finite, pass</th>
          <th>Contextual E, off</th><th>Finite, off</th></tr></thead>
        <tbody>{testedEdges.map(({ edge, test }) => <tr key={`${nodeLabel(edge.source)}-${nodeLabel(edge.sink)}`}>
          <th>{test}</th><td>{nodeLabel(edge.source)}</td><td>{nodeLabel(edge.sink)}</td><td>{format(edge.pass_first_order)}</td>
          <td>{format(edge.pass_finite)}</td><td>{format(edge.off_first_order)}</td><td>{format(edge.off_finite)}</td>
        </tr>)}</tbody>
      </table></div>
    </>}
    <p>The original Q1 result and cohort-wide replication failure remain. Seeds 1 and 2 provide targeted comparisons for these three models.</p>
    <p><a href={`${release}/results/circuit_diagrams.pdf`}>Circuit diagrams ↗</a> · <a href={`${release}/results`}>Results and intervention receipts ↗</a></p>
  </section>;
}
