import { useState } from "react";
import exported from "./data/finalCrossModel.json";

type Operator = [number, string, number, number];
type Stat = {mean: number; ci95: [number, number]};
type Exact = {correct: number; n: number};
type Edge = {role: string; source: Operator; target: Operator; state: string; finite: Stat; supported: boolean};
type Row = {
  model: number; digit: number; n: number; roles: Record<string, boolean>;
  groups: Record<string, Operator[]>; finite: Edge[]; statistics: Record<string, Stat>;
  exact: Record<string, Record<string, Record<string, Exact>>>;
};
type History = {model: string; retention: string; two: string; three: string; four: string};
type Study = {
  rows: Row[]; coverage: Record<string, Record<string, number[]>>; labels: Record<string, string>;
  reference: Record<string, {groups: Record<string, Operator[]>; generate_receiver: Operator[]}>;
  cohorts: Record<string, {fresh: number[]; with_m4: number[]; common: {digit: number; models: number[]}[]}>;
  archive: History[]; supported_singletons: Record<string, number[]>;
  recurring_ids: {role: string; matrix: string; id: number; models: number[]}[];
};
const data = exported as unknown as Study;
const repo = "https://github.com/ntvinh2005/multimodel-ASPD/tree/main/experiments/toy_cross_model_v1";
const modelIds = [1,2,3,4,5,6,7,8,9,10];
const tableRoles = ["incoming_carry", "propagate", "independent_generate", "conditional_combination",
  "same_layer_attention", "receiver_mlp", "connected_conditional"];
const groupFor: Record<string, string> = {
  incoming_carry: "incoming_carry", propagate: "propagate", transit_class: "conditional_combination",
  independent_generate: "independent_generate", generate_receiver: "independent_generate",
  conditional_combination: "conditional_combination", same_layer_attention: "conditional_combination",
  receiver_mlp: "receiver_mlp", native_restoration: "conditional_combination",
  exact_factorial: "conditional_combination", connected_conditional: "conditional_combination",
  connected_split: "conditional_combination",
};
const operator = ([layer, matrix, id, token]: Operator) => `L${layer+1} ${matrix} c${id} @ ${token}`;
const models = (values: number[]) => values.map(m=>`M${m}`).join(", ") || "None confirmed";
const stat = ({mean,ci95}: Stat) => `${mean.toFixed(2)} [${ci95.map(v=>v.toFixed(2)).join(", ")}]`;

function Group({title, nodes, supported}: {title: string; nodes: Operator[]; supported: boolean}) {
  return <div className={`carry-node ${supported ? "supported" : "candidate"}`}>
    <h4>{title}</h4><ul>{nodes.map(n=><li key={operator(n)}>{operator(n)}</li>)}</ul>
  </div>;
}

function Detail({model, digit, role}: {model:number; digit:number; role:string}) {
  const row = data.rows.find(r=>r.model===model && r.digit===digit);
  const tracked = data.archive[model-1];
  const reference = model===4 ? data.reference[digit] : undefined;
  const group = row?.groups ?? reference?.groups;
  const supported = data.coverage[model][role].includes(digit);
  const available = row || reference;
  return <article className="carry-compare-card">
    <h3>M{model} · Transit digit {digit}</h3>
    <p>{available ? supported ? "Role validated in this context" : "Role incomplete in this context" :
      `Archived four-hop pathway · ${tracked.four}`}</p>
    {model===4 && <p>Published M4 reference evidence</p>}
    {group && <>
      <Group title={data.labels[role]} supported={supported} nodes={group[groupFor[role]]}/>
      <Group title="Attention query receiver" supported={row?.roles.conditional_combination ??
        data.coverage[model].conditional_combination.includes(digit)} nodes={role === "generate_receiver" && reference ? reference.generate_receiver : group.receiver}/>
      {group.receiver_mlp.length > 0 && <Group title="Downstream MLP" supported={
        data.coverage[model].receiver_mlp.includes(digit)} nodes={group.receiver_mlp}/>}
    </>}
    {row && <>
      <details><summary>Exact digits and paired effects</summary>
        <p>Generate-group increment {stat(row.statistics.generate_increment)} logits.</p>
        <p>Kill-context receiver block {stat(row.statistics.receiver_block_kill)} logits.</p>
        <table><thead><tr><th>Off sum</th><th>Incoming carry</th><th>Source edit</th><th>Joint edit</th></tr></thead>
          <tbody>{Object.entries(row.exact).flatMap(([off,bits])=>Object.entries(bits).map(([bit,states])=>
            <tr key={`${off}/${bit}`}><th>{off}</th><td>{bit}</td>
              <td>{states.source.correct}/{states.source.n}</td><td>{states.joint.correct}/{states.joint.n}</td></tr>))}</tbody>
        </table>
      </details>
      <details><summary>Directed finite dependencies</summary>
        <table><thead><tr><th>From → To</th><th>Finite effect [95% CI]</th></tr></thead>
          <tbody>{row.finite.map((edge,i)=><tr key={i}><th>{operator(edge.source)} → {operator(edge.target)}</th>
            <td>{edge.state} · {stat(edge.finite)}{edge.supported ? "" : " · unresolved"}</td></tr>)}</tbody>
        </table>
      </details>
    </>}
  </article>;
}

export default function FinalCrossModel() {
  const [left,setLeft] = useState(10);
  const [right,setRight] = useState(4);
  const [leftDigit,setLeftDigit] = useState(2);
  const [rightDigit,setRightDigit] = useState(5);
  const [role,setRole] = useState("connected_conditional");
  const cohort = data.cohorts[role];
  const strongest = cohort.common.reduce((a,b) => a.models.length >= b.models.length ? a : b);
  return <section className="toy-panel" aria-label="Final cross-model circuit comparison">
    <div className="toy-section-title"><h2>Final cross-model circuit comparison</h2>
      <a href={`${repo}/REPORT.md`}>Consolidated scientific report ↗</a></div>
    <p>Seed 2. Six priority models share fresh matched inputs at all four transits. The M4 reference and earlier hop tests retain their original evidence.</p>
    <div className="toy-controls">
      {([["Left model",left,setLeft],["Right model",right,setRight]] as const).map(([title,value,setter])=>
        <label key={title}>{title} <select value={value} onChange={e=>setter(Number(e.target.value))}>
          {modelIds.map(m=><option key={m} value={m}>M{m}</option>)}
        </select></label>)}
      {([[ "Left transit", leftDigit,setLeftDigit], ["Right transit",rightDigit,setRightDigit]] as const).map(([title,value,setter])=>
        <label key={title}>{title} <select value={value} onChange={e=>setter(Number(e.target.value))}>
          {[2,3,4,5].map(d=><option key={d} value={d}>{d}</option>)}
        </select></label>)}
      <label>Role <select value={role} onChange={e=>setRole(e.target.value)}>
        {Object.entries(data.labels).map(([k,v])=><option key={k} value={k}>{v}</option>)}
      </select></label>
    </div>
    <p>Confirmed at any tested transit {models(cohort.with_m4)}.
      {strongest.models.length > 0 && ` Largest same-transit group at digit ${strongest.digit} includes ${models(strongest.models)}.`}</p>
    <div className="carry-comparison"><Detail model={left} digit={leftDigit} role={role}/>
      <Detail model={right} digit={rightDigit} role={role}/></div>
    <details><summary>Ten-model coverage</summary>
      <div className="toy-table-scroll"><table>
        <thead><tr><th>Model</th><th>2 / 3 / 4 hops</th>{tableRoles.map(r=><th key={r}>{data.labels[r]}</th>)}</tr></thead>
        <tbody>{data.archive.map(row=><tr key={row.model}><th>M{row.model}</th>
          <td>{[row.two,row.three,row.four].join(" / ")}</td>
          {tableRoles.map(r=><td key={r}>{data.coverage[row.model][r].join(", ") || "—"}</td>)}</tr>)}</tbody>
      </table></div>
      <p>Role columns list validated transit digits. M4 uses published reference evidence. M7–M9 retain their archived pathway coverage.</p>
    </details>
    <details><summary>Individual receiver tests and recurring IDs</summary>
      {Object.keys(data.supported_singletons).length === 0 ? <p>No receiver singleton passed every tested condition.</p> :
        <ul>{Object.entries(data.supported_singletons).map(([id,selected])=><li key={id}>c{id} · {models(selected)}</li>)}</ul>}
      <p>Shared IDs below were members of validated groups. Individual role evidence comes from the separate receiver tests.</p>
      <ul>{data.recurring_ids.filter(item=>item.role===role).slice(0,12).map(item=>
        <li key={`${item.matrix}:${item.id}`}>{item.matrix} c{item.id} · {models(item.models)}</li>)}</ul>
    </details>
    <p><a href={`${repo}/results/circuits.pdf`}>Comparative circuit diagrams ↗</a> ·
      {" "}<a href={`${repo}/results`}>Exact operators, edges and raw runs ↗</a></p>
  </section>;
}
