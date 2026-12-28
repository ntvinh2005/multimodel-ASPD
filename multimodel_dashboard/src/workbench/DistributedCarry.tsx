import { useState } from "react";
import payload from "./data/distributedCarry.json";
import replication from "./data/distributedReplication.json";

type Node = [number, string, number];
type Stat = { mean: number; ci95: number[]; ci99: number[]; n: number };
type Edge = { source: Node; target: Node; source_token: number; target_token: number };
type Context = {
  digit: number;
  chain: number;
  group_evidence: boolean;
  distributed_advantage: boolean;
  partial_path_evidence: boolean;
  effects: Record<string, { required: Stat; blocked: Stat; specific: Stat }>;
  edges: (Edge & { finite: Stat; first_order: Stat })[];
};
type Study = {
  model: number;
  function: string;
  graph: {
    roots: Node[];
    edges: Edge[];
    frontiers: { reason: string }[];
    endpoint: { answer_query: number };
  };
  group: Node[];
  broad_count: number;
  reference: { native_contrast: string; evidence_qualified_label: string };
  confirmation: Context[];
};

const results = payload.rows as unknown as Study[];
const format = (value: number) => value.toFixed(3);
const interval = (stat: Stat) => `${format(stat.mean)} [${stat.ci95.map(format).join(", ")}]`;
const nodeLabel = ([layer, matrix, feature]: Node) => `L${layer + 1} ${matrix.replace("_proj", "")} c${feature}`;
const nodeKey = (node: Node, token: number) => `${node.join("-")}@${token}`;
const stages: Record<string, number> = { q_proj: 0, k_proj: 0, v_proj: 0, o_proj: 1, gate_proj: 2, up_proj: 2, down_proj: 3 };
const release = "https://github.com/ntvinh2005/multimodel-ASPD/tree/main/experiments/toy_distributed_v1";

const endpoints = [
  ["broad_read", "Broad group native-read transfer"],
  ["compact_read", "Compact group native-read transfer"],
  ["best_single_read", "Discovery-selected singleton"],
  ["compact_minus_random_read", "Compact minus random groups"],
  ["compact_minus_irrelevant_read", "Compact minus irrelevant group"],
  ["compact_minus_norm_read", "Compact minus norm-matched group"],
  ["compact_gate_only", "Gate-only transfer"],
  ["compact_removal", "Compact group ablation"],
  ["read_interaction", "Joint native-read transfer minus sum of individual effects"],
  ["graph_joint_read", "Traced graph joint transfer"],
  ["graph_joint_ablation", "Traced graph joint ablation"],
  ["restoration_vs_random", "Downstream restoration minus random restoration"],
  ["pathway_blocking", "Reduction in upstream transfer after blocking downstream coefficients"],
];

function CandidateGraph({ row }: { row: Study }) {
  const { graph } = row;
  const nodes = new Map<string, { node: Node; token: number; stage: number }>();
  function add(node: Node, token: number) {
    nodes.set(nodeKey(node, token), { node, token, stage: node[0] * 4 + stages[node[1]] });
  }
  for (const root of graph.roots) add(root, graph.endpoint.answer_query);
  for (const edge of graph.edges) {
    add(edge.source, edge.source_token);
    add(edge.target, edge.target_token);
  }
  const levels = [...new Set([...nodes.values()].map(node => node.stage))].sort((a, b) => a - b);
  const locations = new Map<string, { x: number; y: number }>();
  let height = 100;
  levels.forEach((stage, column) => {
    const level = [...nodes].filter(([, n]) => n.stage === stage);
    level.forEach(([key], index) => locations.set(key, { x: 15 + 168 * column, y: 25 + 64 * index }));
    height = Math.max(height, 55 + level.length * 64);
  });
  const endpointX = 15 + 168 * levels.length;
  const arrow = (key: string, from: { x: number; y: number }, to: { x: number; y: number }, dotted = false) => (
    <path key={key} d={`M${from.x + 130} ${from.y + 20} C${from.x + 150} ${from.y + 20}, ${to.x - 20} ${to.y + 20}, ${to.x - 4} ${to.y + 20}`}
      fill="none" stroke={dotted ? "#a6773a" : "#477688"} strokeDasharray={dotted ? "4 4" : undefined}
      markerEnd="url(#distributed-arrow)" />
  );
  return <div className="toy-graph">
    <svg viewBox={`0 0 ${endpointX + 152} ${height}`} role="img" aria-label={`Recursive candidate graph for model ${row.model}`}>
      <defs><marker id="distributed-arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
        <path d="M0 0 L7 3.5 L0 7z" fill="#477688" />
      </marker></defs>
      {graph.edges.map((e, index) => arrow(String(index), locations.get(nodeKey(e.source, e.source_token))!,
        locations.get(nodeKey(e.target, e.target_token))!))}
      {graph.roots.map(root => arrow(nodeKey(root, graph.endpoint.answer_query),
        locations.get(nodeKey(root, graph.endpoint.answer_query))!, { x: endpointX, y: 25 }, true))}
      {[...nodes].map(([key, entry]) => {
        const { x, y } = locations.get(key)!;
        return <g key={key}>
          <rect x={x} y={y} width="130" height="40" rx="6" fill="#e5f0f6" stroke="#7ba3b1" />
          <text x={x + 8} y={y + 16}>{nodeLabel(entry.node)}</text>
          <text x={x + 8} y={y + 32}>Token {entry.token}</text>
        </g>;
      })}
      <rect x={endpointX} y={25} width="135" height="40" rx="6" fill="#fff1d2" stroke="#aa7838" />
      <text x={endpointX + 8} y={42}>Answer digit 4</text>
      <text x={endpointX + 8} y={57}>Logit contrast</text>
    </svg>
  </div>;
}

export default function DistributedCarry() {
  const [model, setModel] = useState(6);
  const [fn, setFunction] = useState("carry_propagation");
  const [index, setIndex] = useState(0);
  const row = results.find(r => r.model === model && r.function === fn);
  if (!row) return null;
  const ctx = row.confirmation[index] ?? row.confirmation[0];
  const primary = row.confirmation[0];
  return <section className="toy-panel" aria-label="Distributed carry study">
    <div className="toy-section-title">
      <h2>Distributed carry and circuit evidence</h2>
      <a href={`${release}/REPORT.md`}>Study report ↗</a>
    </div>
    <div className="toy-controls">
      <label>Function <select value={fn} onChange={event => { setFunction(event.target.value); setIndex(0); }}>
        <option value="one_step_carry">One-step carry</option>
        <option value="carry_propagation">Carry propagation</option>
      </select></label>
      <label>Model <select value={model} onChange={event => setModel(Number(event.target.value))}>
        {Array.from({ length: 10 }, (_, i) => <option key={i + 1} value={i + 1}>M{i + 1}</option>)}
      </select></label>
      <label>Held-out context <select value={index} onChange={event => setIndex(Number(event.target.value))}>
        {row.confirmation.map((c, i) => <option key={i} value={i}>Digit {c.digit}, transit length {c.chain}</option>)}
      </select></label>
    </div>
    <p>{row.group.length} compact operators, {row.broad_count} broad operators. Native attention-message
      reference {Number(row.reference.native_contrast).toFixed(3)} logits
      ({row.reference.evidence_qualified_label.startsWith("unresolved") ? "partial effect, membership unresolved" : "positive reference"}).</p>
    <p>{primary.group_evidence ? "Digit 4 meets the function-specific group criterion." : "At digit 4, the function-specific group criterion remains unmet."}{" "}
      {primary.distributed_advantage ? "The compact group also exceeds the discovery-selected singleton under the study criterion." : "The distributed advantage criterion remains unmet."}{" "}
      {primary.partial_path_evidence ? "The traced pathway meets the partial validation criterion." : "The traced pathway remains a candidate."}</p>
    <div className="toy-table-scroll"><table>
      <thead><tr><th>Effect, logits</th><th>Carry required</th><th>Blocked control</th><th>Difference</th></tr></thead>
      <tbody>{endpoints.map(([key, title]) => {
        const effect = ctx.effects[key];
        return effect && <tr key={key}><th>{title}</th><td>{interval(effect.required)}</td>
          <td>{interval(effect.blocked)}</td><td>{interval(effect.specific)}</td></tr>;
      })}</tbody>
    </table></div>
    <p className="toy-note">{ctx.effects.compact_read.specific.n} inputs per context. Brackets show 95% input-bootstrap intervals. The original Q1 analysis is separate.</p>
    <h3>Natural-population replication</h3>
    <p>Both new seeds finished all {replication.function_contexts_per_seed} held-out evaluations.
      M9 fell below the 95% retention requirement in both seeds, leaving the faithful three-seed comparison unresolved.</p>
    <div className="toy-table-scroll"><table>
      <thead><tr><th>Seed</th><th>Slurm job</th><th>Models passing retention</th><th>Worst retention (M9)</th></tr></thead>
      <tbody>{replication.seed_jobs.map(seed => <tr key={seed.seed}>
        <td>{seed.seed}</td><td>{seed.job}</td><td>{seed.models_passing}/{replication.models_per_seed}</td>
        <td>{(100 * seed.minimum_retention).toFixed(2)}%</td>
      </tr>)}</tbody>
    </table></div>
    <CandidateGraph row={row} />
    <p className="toy-note">Solid arrows show proposed component dependencies. Dotted arrows show the measured answer endpoint. The graph was traced at digit 4. {row.graph.frontiers.length} search frontiers are recorded.</p>
    <details><summary>Finite and first-order effects on the traced edges at digit 4</summary>
      <div className="toy-table-scroll"><table>
        <thead><tr><th>Upstream</th><th>Downstream</th><th>Contextual E</th><th>Exact finite change</th></tr></thead>
        <tbody>{primary.edges.map((e, i) => <tr key={i}><td>{nodeLabel(e.source)}</td>
          <td>{nodeLabel(e.target)} at token {e.target_token}</td>
          <td>{interval(e.first_order)}</td><td>{interval(e.finite)}</td></tr>)}</tbody>
      </table></div>
    </details>
  </section>;
}
