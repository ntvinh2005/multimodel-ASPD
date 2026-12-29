import { useState } from "react";
import data from "./data/carryMechanisms.json";
import "./carryMechanisms.css";

type Operator = {
  layer: number; matrix: string; component: number; token: number;
  active_rate: number; input_rms: number; coefficient_rms: number; write_delta_rms: number;
};
type Stat = { mean: number; ci95: number[] };
type Edge = {
  source: [number, string, number, number]; target: [number, string, number, number];
  first_order: number; finite: number; finite_ci95: number[]; supported: boolean;
};
type Context = {
  carry_detection: boolean; transit_detection: boolean; receiver_combination: boolean;
  native_receiver: boolean; attention_localization: boolean; intermediate: boolean; relay_combination: boolean;
  cells: Record<string, Stat | Record<string, Stat>>[]; natural: Record<string, Stat>;
  checks: Record<string, string[]>; combination_unmet: string[][];
};
type Row = {
  digit: number; group: string; roles: Record<string, boolean>;
  operators: Record<string, Operator[]>; edges: Record<string, Edge[]>;
  evidence: Record<string, Context>;
  operand_mediation?: {earlier: Edge["source"][]; transit: Edge["target"][];
    roles: Record<string, {confirmed: boolean; effects: Record<string, Stat>}>};
};
type Prefix = {
  off: number; digit: number; supported: boolean; estimates: Record<string, Stat>;
  bounds: Record<string, Stat>; operators: Operator[]; edges: Edge[];
  routing?: {passed: boolean; estimates: Record<string, {effects: Record<string, Stat>}>};
  routing_edges: Edge[];
};
type Model = {
  model: number; by_role: Record<string, number[]>; collective: number[]; complete: number[];
  rows: Row[]; prefix?: Prefix[]; key_only?: number[]; tested_key_only?: number[];
};
type Study = {
  models: Model[]; tuples_per_digit: number;
  coverage: Record<string, { any: number[]; all: number[] }>;
};

const study = data as unknown as Study;
const release = "https://github.com/ntvinh2005/multimodel-ASPD/tree/main/experiments/toy_mechanism_v1";
const number = (value: number) => value.toFixed(2);
const interval = (stat: Stat) => `${number(stat.mean)} [${stat.ci95.map(number).join(", ")}]`;
const edgeNode = ([layer, matrix, feature, token]: Edge["source"]) =>
  `L${layer + 1} ${matrix.replace("_proj", "")} c${feature} @ ${token}`;

function NodeGroup({ nodes, title, supported }: { nodes: Operator[]; title: string; supported: boolean }) {
  if (nodes.length === 0) return null;
  return <div className={`carry-node ${supported ? "supported" : "candidate"}`}>
    <h4>{title}</h4>
    <span>{supported ? "Role supported in this condition" : "Candidate role"}</span>
    <ul>{nodes.map(node => {
      const label = edgeNode([node.layer, node.matrix, node.component, node.token]);
      return <li key={label} title={`Active ${number(node.active_rate * 100)}%. Input RMS ${number(node.input_rms)}. Read RMS ${number(node.coefficient_rms)}. Output edit RMS ${number(node.write_delta_rms)}.`}>{label}</li>;
    })}</ul>
  </div>;
}

function MeasuredEdges({ groups }: { groups: Record<string, Edge[]> }) {
  const edges = Object.entries(groups).flatMap(([k, values]) => values.map(value => ({role: k, ...value})));
  if (edges.length === 0) return null;
  return <details><summary>Directed parameter edges</summary>
    <div className="toy-table-scroll"><table>
      <thead><tr><th>Source</th><th>Destination</th><th>Equation 27</th><th>Finite coefficient effect</th><th>Evidence</th></tr></thead>
      <tbody>{edges.map((edge, i) => <tr key={i}>
        <th>{edgeNode(edge.source)}</th><td>{edgeNode(edge.target)}</td><td>{number(edge.first_order)}</td>
        <td>{number(edge.finite)} [{edge.finite_ci95.map(number).join(", ")}]</td>
        <td>{edge.supported ? "Finite effect supported" : "Candidate edge"}</td>
      </tr>)}</tbody>
    </table></div>
  </details>;
}

const factorialEffects = [
  ["source", "Carry transfer"],
  ["off_source", "Carry transfer after transit edit"],
  ["transit", "Transit transfer"],
  ["rev_transit", "Reverse transit transfer"],
  ["transit_sham", "Same-sum transit sham"],
  ["transit_gate", "Gate-only transit edit"],
  ["intersection", "Carry × transit interaction"],
  ["receiver_block", "Receiver interaction blocked"],
  ["receiver_replay", "Receiver interaction replay"],
  ["relay_replay", "MLP relay replay"],
  ["attention_output_intersection", "Same-layer key/value interaction"],
];

function Compare({ model, digit, branch, off }: { model: Model; digit: number; branch: string; off: string }) {
  const row = model.rows.find(r => r.digit === digit && r.group === branch);
  const prefix = model.prefix?.find(r => r.digit === digit && r.off === Number(off));
  const context = row?.evidence[off];
  const label = branch === "local" ? "Transit operand group" : branch === "key_only" ? "Transit-key subset" : "Collective transit group";
  return <article className="carry-compare-card">
    <h3>M{model.model}</h3>
    {context && row ? <>
      <div className="carry-candidate-pair">
        <NodeGroup title="Source-operand group" nodes={row.operators.carry} supported={context.carry_detection}/>
        <NodeGroup title={label} nodes={row.operators.transit} supported={context.transit_detection}/>
      </div>
      <NodeGroup title="Earlier query group" nodes={row.operators.intermediate} supported={context.intermediate}/>
      {!context.attention_localization && !context.intermediate && <p className="carry-unresolved">
        The site where incoming carry and transit state combine remains unresolved in this comparison.
      </p>}
      <NodeGroup title="Attention receiver" nodes={row.operators.receiver}
        supported={context.receiver_combination || context.native_receiver}/>
      <NodeGroup title="Downstream MLP group" nodes={row.operators.relay} supported={context.relay_combination}/>
      <p className="carry-output">Output · overflow digit</p>
      <div className="toy-table-scroll"><table>
        <thead><tr><th>Matched effect</th><th>Carry zero</th><th>Carry one</th></tr></thead>
        <tbody>{factorialEffects.map(([key, title]) => {
          const cells = context.cells.map(row => row[key] as Stat | undefined);
          return cells.some(Boolean) && <tr key={key}><th>{title}</th>
            {cells.map((v, i) => <td key={i}>{v ? interval(v) : "—"}</td>)}
          </tr>;
        })}</tbody>
      </table></div>
      <p className="toy-note">Output effects in logits. Brackets show nominal 95% paired tuple intervals.</p>
      {Object.keys(context.natural).length > 0 && <details><summary>Natural factorial readout</summary>
        <p>Natural interaction {interval(context.natural.natural_interaction)}. Receiver blocked {interval(context.natural.natural_receiver_block)}.
          Receiver replay {interval(context.natural.natural_receiver_replay)}.</p>
      </details>}
      <MeasuredEdges groups={row.edges}/>
      {row.operand_mediation && <details><summary>Earlier operand-key mediation</summary>
        <p>{row.operand_mediation.earlier.map(edgeNode).join(", ")} feeds the tested transit keys
          {" "}{row.operand_mediation.transit.map(edgeNode).join(", ")}.</p>
        <p>Conditional effect lost {interval(row.operand_mediation.roles[off].effects.loss)}.
          Restored by the transit keys {interval(row.operand_mediation.roles[off].effects.restored)}.
          {" "}{row.operand_mediation.roles[off].confirmed ? "All paired mediation criteria passed." : "Some mediation criteria remained unmet."}</p>
      </details>}
      <details><summary>Shared receiver IDs and group interaction</summary>
        <div className="toy-table-scroll"><table>
          <thead><tr><th>Component</th><th>Blocked, carry zero</th><th>Blocked, carry one</th></tr></thead>
          <tbody>{[139, 702, 693].map(id => <tr key={id}><th>{id}</th>
            {context.cells.map((raw, i) => {
              const point = raw[`singleton_${id}_block`] as Stat | undefined;
              return <td key={i}>{point ? interval(point) : "—"}</td>;
            })}
          </tr>)}</tbody>
        </table></div>
        <p className="toy-note">Singleton tests were performed at transit digits 2 and 5.</p>
      </details>
    </> : <p>No measurement of this proposal is available in this comparison.</p>}
    {prefix && <details><summary>Upstream conditional state at the units operand</summary>
      <NodeGroup title="Earlier parameter group" nodes={prefix.operators} supported={prefix.supported}/>
      <p>Native-read replay {interval(prefix.estimates.replay)}. Gate-only replay {interval(prefix.estimates.gate_replay)}.
        Receiver block {interval(prefix.estimates.receiver_blocked)}.</p>
      <MeasuredEdges groups={{ prefix: prefix.edges }}/>
      {prefix.routing && <details><summary>Fresh same-layer routing and exact digit</summary>
        <p>{prefix.routing.passed ? "The key/value route passed this condition." : "The key/value route fell short in this condition."}</p>
        <div className="toy-table-scroll"><table>
          <thead><tr><th>Incoming carry</th><th>Joint exact digit</th><th>Key/value interaction</th></tr></thead>
          <tbody>{Object.entries(prefix.routing.estimates).map(([bit, row]) => <tr key={bit}><th>{bit}</th>
            <td>{number(row.effects.exact_digit_3.mean * 100)}%</td><td>{interval(row.effects.interaction)}</td>
          </tr>)}</tbody>
        </table></div>
        <MeasuredEdges groups={{ routing: prefix.routing_edges }}/>
      </details>}
    </details>}
  </article>;
}

const roles = [
  ["carry_detection","Carry detection"],
  ["transit_detection","Local transit condition"],
  ["collective","Collective transit condition"],
  ["receiver_combination","Controlled combination"],
  ["native_receiver","Natural interaction readout"],
  ["attention_localization","Same-layer attention"],
  ["relay_combination","MLP relay"],
  ["complete","Connected local subcircuit"],
];

export default function CarryMechanisms() {
  const [left, setLeft] = useState(4);
  const [right, setRight] = useState(2);
  const [digit, setDigit] = useState(5);
  const [off, setOff] = useState("8");
  const [branch, setBranch] = useState("local");
  const byModel = [left,right].map(id => study.models.find(model => model.model === id)!);
  return <section className="toy-panel" aria-label="Conditional carry component localization">
    <div className="toy-section-title">
      <h2>Conditional carry component localization</h2>
      <a href={`${release}/REPORT.md`}>Scientific report ↗</a>
    </div>
    <p>Seed 2 · {study.tuples_per_digit} held-out factorial tuples per transit digit. The table lists transit digits where both off-state comparisons support a role. A connected local path still leaves other transit positions to test.</p>
    <div className="toy-table-scroll"><table>
      <thead><tr><th>Model</th>{roles.map(([k, label]) => <th key={k}>{label}</th>)}</tr></thead>
      <tbody>{study.models.map(model => <tr key={model.model}><th>M{model.model}</th>
        {roles.map(([k]) => <td key={k}>
          {(k === "complete" ? model.complete : k === "collective" ? model.collective : model.by_role[k]).join(", ") || "—"}
        </td>)}
      </tr>)}</tbody>
    </table></div>
    {study.models.some(m => m.tested_key_only?.length) && <p className="toy-note">
      The key-only follow-up is available at transit digits 3 and 4 in M4.
    </p>}
    <div className="toy-controls">
      {[["Left circuit", left, setLeft], ["Right circuit", right, setRight]].map(([label, model, setModel]) =>
        <label key={String(label)}>{String(label)} <select value={Number(model)}
          onChange={e => (setModel as (id: number) => void)(Number(e.target.value))}>
          {study.models.map(m => <option key={m.model} value={m.model}>M{m.model}</option>)}
        </select></label>)}
      <label>Transit digit <select value={digit} onChange={e => setDigit(Number(e.target.value))}>
        {[2,3,4,5].map(k => <option key={k} value={k}>{k}</option>)}
      </select></label>
      <label>Off-state sum <select value={off} onChange={e => setOff(e.target.value)}>
        <option value="8">8 · Kill</option><option value="10">10 · Generate</option>
      </select></label>
      <label>Transit probe <select value={branch} onChange={e => setBranch(e.target.value)}>
        <option value="local">Local</option><option value="collective">Collective</option>
        <option value="key_only">Narrower key-only follow-up</option>
      </select></label>
    </div>
    <div className="carry-comparison">
      {byModel.map((model, i) => <Compare key={i} model={model} digit={digit} branch={branch} off={off}/>)}
    </div>
    <p><a href={`${release}/results/mechanism_graphs.pdf`}>Component diagrams ↗</a> · <a href={`${release}/results`}>Raw intervention receipts ↗</a></p>
  </section>;
}
