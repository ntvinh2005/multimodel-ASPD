import { useState } from "react";
import exported from "./data/m4Circuit.json";

type Operator = [number, string, number, number];
type Estimate = {mean: number; ci95: [number, number]};
type Row = { carry: number; states: number[]; target: number; n: number; exact: Record<string, number> };
type NodeGroup = {nodes: Operator[]; supported: boolean};
type Circuit = {
  exact_contexts: Row[]; passing_cells: number; complete: boolean; aggregation_supported: boolean;
  source: NodeGroup; source_used: Operator[]; operand: NodeGroup & {receiver: Operator[]};
  precedence_followup: {exact_contexts: Row[]; estimates: Record<string, {accuracy: Estimate}>};
  transit: {digit: number; keys: Operator[]; content: Operator[]; propagate: boolean; generate: boolean}[];
  receiver: Operator[]; relay: Operator[];
  checks: Record<string, Estimate>;
  estimates: Record<string, {accuracy: Estimate; shift: Estimate}>;
  edges: {source: Operator; target: Operator; state: string; n: number; supported: boolean; finite: Estimate}[];
  precedence_pairs: {pair: [number, number, number, number]; n: number;
    effects: Record<string, Estimate>; exact: Record<string, Estimate>}[];
};
const data = exported as unknown as Circuit;
const report = "https://github.com/ntvinh2005/multimodel-ASPD/tree/main/experiments/toy_m4_circuit_v1";
const operator = ([layer, matrix, id, token]: Operator) => `L${layer + 1} ${matrix} c${id} @ ${token}`;
const estimate = ({mean, ci95}: Estimate) => `${mean.toFixed(2)} [${ci95.map(x => x.toFixed(2)).join(", ")}]`;
const controls = [
  ["native", "Native counterfactual"], ["component_joint", "Component circuit"],
  ["keys_only", "Transit keys alone"], ["generate_only", "Keys and generate content"],
  ["local_kv_replay", "Replay at edited K/V tokens"], ["all_kv_replay", "Replay all native K/V tokens"],
  ["keys_downstream", "Replay native keys"], ["values_downstream", "Replay native values"],
  ["whole_attention_block", "Block physical attention write"], ["receiver_block", "Block selected receiver"],
  ["receiver_replay", "Replay selected receiver"], ["relay_replay", "Replay selected MLP relay"],
  ["native_lesion", "Ablate decisive branch"], ["native_receiver_restore", "Restore selected receiver after lesion"],
];

function Group({title, nodes, supported}: {title: string; nodes: Operator[]; supported: boolean}) {
  return <div className={`carry-node ${supported ? "supported" : "candidate"}`}>
    <h4>{title}</h4><span>{supported ? "Causal role supported" : "Role remains incomplete"}</span>
    <ul>{nodes.map(n => <li key={operator(n)}>{operator(n)}</li>)}</ul>
  </div>;
}

function Cell({row, title}: {row: Row; title: string}) {
  return <article className="carry-compare-card">
    <h3>{title}</h3>
    <p>Carry {row.carry} · transit sums {row.states.join(" / ")} · expected overflow {row.target}</p>
    <table><thead><tr><th>Intervention</th><th>Exact digits</th></tr></thead>
      <tbody>{controls.map(([key,label]) => <tr key={key}><th>{label}</th><td>{row.exact[key]}/{row.n}</td></tr>)}</tbody>
    </table>
  </article>;
}

export default function M4Circuit() {
  const [states, setStates] = useState([9,10,9,8]);
  const [digit, setDigit] = useState(3);
  const pair = [0,1].map(bit => data.exact_contexts.find(r => r.carry === bit &&
    r.states.every((value, i) => value === states[i]))!);
  const transit = data.transit.find(r => r.digit === digit)!;
  const effects = data.precedence_pairs.find(r => r.pair.join() === "3,5,10,8");
  const difficult = data.precedence_followup.exact_contexts;
  const followupCount = difficult.reduce((sum, row) => sum + row.n, 0);
  const followup = (name: string) => difficult.reduce((sum, row) => sum + row.exact[name], 0);
  const selectedEdges = data.edges.filter(e => pair.some(r => e.state === `${r.carry}:${r.states.join()}`));
  return <section className="toy-panel" aria-label="M4 four-transit circuit">
    <div className="toy-section-title">
      <h2>M4 four-transit circuit</h2><a href={`${report}/REPORT.md`}>Scientific report ↗</a>
    </div>
    <p>{data.passing_cells}/{data.exact_contexts.length} matched logical cells meet the 95% exact-digit floor.
      {" "}{data.complete ? "The connected circuit passes all tested requirements." :
        "The component circuit remains incomplete."}</p>
    <div className="toy-controls">
      {states.map((value, i) => <label key={i}>Digit {i + 2} <select value={value}
        onChange={event => setStates(states.map((v, idx) => idx === i ? Number(event.target.value) : v))}>
        <option value={8}>8 · kill</option><option value={9}>9 · propagate</option><option value={10}>10 · generate</option>
      </select></label>)}
    </div>
    <div className="carry-comparison"><Cell row={pair[0]} title="Incoming carry zero"/>
      <Cell row={pair[1]} title="Incoming carry one"/></div>
    <details>
      <summary>Physical operator graph</summary>
      <div className="toy-controls"><label>Transit position <select value={digit}
        onChange={event => setDigit(Number(event.target.value))}>
        {[2,3,4,5].map(d => <option key={d}>{d}</option>)}
      </select></label></div>
      <Group title="Earlier D4 operand" nodes={data.operand.nodes} supported={data.operand.supported}/>
      <Group title="E4 restoration mediators" nodes={data.operand.receiver} supported={data.operand.supported}/>
      <Group title="Units carry at E1" nodes={data.source_used} supported={data.source.supported}/>
      <div className="carry-comparison">
        <Group title={`Digit ${digit} propagation keys`} nodes={transit.keys} supported={transit.propagate}/>
        <Group title={`Digit ${digit} carry-state content`} nodes={transit.content} supported={transit.generate}/>
      </div>
      <p className="carry-output">↓ Native L2 attention → query output projection → MLP → overflow digit</p>
      <Group title="Selected query receiver" nodes={data.receiver} supported={data.aggregation_supported}/>
      <Group title="Established query MLP relay" nodes={data.relay} supported={true}/>
      <p>See the finite-edge table for dependencies measured in the selected logical states.</p>
      {selectedEdges.length > 0 && <div className="toy-table-scroll"><table>
        <thead><tr><th>Source</th><th>Target</th><th>Finite coefficient effect [95% CI]</th><th>Evidence</th></tr></thead>
        <tbody>{selectedEdges.map((edge,i) => <tr key={i}><th>{operator(edge.source)}</th>
          <td>{operator(edge.target)}</td><td>{estimate(edge.finite)} · n={edge.n}</td>
          <td>{edge.supported ? "Supported in this state" : "Unresolved"}</td></tr>)}</tbody>
      </table></div>}
    </details>
    {effects && <details><summary>Digit-3 generate under digit-5 kill</summary>
      <p>Lower generate effect {estimate(effects.effects.lower_effect)} logits. Residual with the higher kill
        {" "}{estimate(effects.effects.retained_effect)}. Receiver-mediated interaction
        {" "}{estimate(effects.effects.receiver_mediated)}. n={effects.n}.</p>
    </details>}
    {followupCount > 0 && <details><summary>Native K/V rescue in eight selected hard cells</summary>
      <p>Independent component edits {followup("component_joint")}/{followupCount} exact.
        {" "}Replay of native K and V at the arithmetic-decisive E token
        {" "}{followup("native_KV_decisive")}/{followupCount} exact.</p>
      <p>The replay takes both projections from the native joint counterfactual.</p>
    </details>}
    <p><a href={`${report}/results/circuit.pdf`}>Circuit diagrams and coverage ↗</a> ·
      {" "}<a href={`${report}/results`}>Raw cases and finite effects ↗</a></p>
  </section>;
}
