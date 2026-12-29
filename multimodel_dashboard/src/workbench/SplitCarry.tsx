import { useState } from "react";
import study from "./data/splitCarry.json";

type Node = [number, string, number, number];
type Stat = { mean: number; ci95: number[] };
type Role = { supported: boolean; checks: Record<string, Stat>; estimates: Record<string, Stat> };
type Edge = {
  source: Node; target: Node; state: string; finite: number; finite_ci95: number[]; supported: boolean;
};
type Local = {
  digit: number; keys: Node[]; generate: Node[];
  propagate: Record<string, Role>;
  generation: Role & { generation_role: boolean; receiver_connected: boolean };
  operand: Record<string, { confirmed: boolean; effects: Record<string, Stat> }>;
  edge_probes: Record<string, Edge[]>;
};
type Motif = {
  motif: [number, number, number, number]; complete: boolean; mode?: string; exact: Record<string, Stat>;
  exact_by_carry: Record<string, Record<string, Stat>>;
  effects: Record<string, Stat>; checks: Record<string, Stat>;
};
type Extended = Role & { digit: number; receiver_connected: boolean; generation_role: boolean;
  selector: {ordered?: boolean; group: Node[]};
  edge_probes: Record<string, Edge[]>; };
type Study = { local: Local[]; motifs: Motif[]; fully_supported: boolean;
  branch_readout: Extended[]; joint_followup: Motif[]; passing_motifs: number;
  digit3_extension: { additions: Node[]; selected: boolean;
    discovery: {correct: number; n: number; increment: number}[]; };
  reference_path: Record<"source" | "receiver" | "relay", Node[]>;
};
const data = study as unknown as Study;
const home = "https://github.com/ntvinh2005/multimodel-ASPD/tree/main/experiments/toy_split_carry_v1";
const label = ([layer, matrix, feature, token]: Node) =>
  `L${layer + 1} ${matrix.replace("_proj", "")} c${feature} @ ${token}`;
const f = (x: number) => x.toFixed(2);
const ci = (s: Stat) => `${f(s.mean)} [${s.ci95.map(f).join(", ")}]`;
const failed = (checks: Record<string, Stat>) => Object.entries(checks)
  .filter(([,value]) => value.ci95[0] <= 0).map(([key]) => key.replaceAll("_"," "));

function Operators({ title, nodes, passed }: { title: string; nodes: Node[]; passed: boolean }) {
  return <div className={`carry-node ${passed ? "supported" : "candidate"}`}>
    <h4>{title}</h4>
    <span>{passed ? "Role validated" : "Role incomplete"}</span>
    <ul>{nodes.map(n => <li key={label(n)}>{label(n)}</li>)}</ul>
  </div>;
}

function MetricTable({ title, values }: { title: string; values: [string, Stat][] }) {
  return <div className="toy-table-scroll"><table>
    <thead><tr><th>{title}</th><th>Logits [95% CI]</th></tr></thead>
    <tbody>{values.map(([key, value]) => <tr key={key}><th>{key}</th><td>{ci(value)}</td></tr>)}</tbody>
  </table></div>;
}

function Position({ row, off }: { row: Local; off: string }) {
  const p = row.propagate[off];
  const g = row.generation;
  const estimates = g.estimates;
  const followup = data.branch_readout.find(context => context.digit===row.digit);
  const edges = [
    ...Object.values(row.edge_probes).flat(),
    ...Object.values(followup?.edge_probes ?? {}).flat(),
  ];
  const extension = row.digit === 3 ? data.digit3_extension : undefined;
  return <article className="carry-compare-card">
    <h3>M4 · Transit digit {row.digit}</h3>
    <Operators title="Propagate · transit keys" nodes={row.keys} passed={p.supported}/>
    <MetricTable title={`Key edit, nine to ${off}`} values={[
      ["Incoming carry effect suppressed", p.estimates.suppressed],
      ["Reverse transfer", p.estimates.reverse],
      ["Receiver blocking", p.estimates.blocked],
    ]}/>
    {!p.supported && <p className="toy-note">Unmet criteria {failed(p.checks).join(", ")}.</p>}
    <Operators title="Generate · non-key operators" nodes={row.generate} passed={g.generation_role}/>
    <MetricTable title="Generate from zero incoming carry" values={[
      ["Key edit alone", estimates.key_only], ["Generate group alone", estimates.value_only],
      ["Combined edit", estimates.joint], ["Increment beyond key edit", estimates.generate_increment],
      ["Loss after generate ablation", estimates.lesion_loss], ["Blocked at receiver", estimates.receiver_block],
    ]}/>
    <p>Exact digit after joint edit {f(100*estimates.combined_digit.mean)}%.
      {" "}{g.receiver_connected ? "Generate effect connected to the tested receiver." : "Generate receiver connection remains unresolved."}</p>
    {!g.supported && <p className="toy-note">Unmet criteria {failed(g.checks).join(", ") || "exact digit or matched sample count"}.</p>}
    {followup && <details><summary>Fresh generation follow-up</summary>
      <p>{followup.selector.ordered ? "Ordered native-read clamp" : "Extended query receiver"}. Exact digit
        {" "}{f(followup.estimates.combined_digit.mean*100)}%.
        {" "}{followup.supported ? "All generation and receiver criteria passed." : `Unmet criteria ${failed(followup.checks).join(", ") || "exact digit or matched sample count"}.`}</p>
      {!followup.selector.ordered && <Operators title="Extended query receiver" nodes={followup.selector.group}
        passed={followup.receiver_connected}/>}
    </details>}
    {extension && <details><summary>Bounded digit-3 extension</summary>
      <Operators title="Proposed L1 MLP-down additions" nodes={extension.additions} passed={false}/>
      <p>{extension.discovery.map((run, i) =>
        (i === 0 ? "Original" : "Extended") + " " + run.correct + "/" + run.n +
        " exact, " + f(run.increment) + " logits").join(" · ")}.
        {" "}{extension.selected ? "Extension selected." : "Discovery accuracy tied. Confirmation stayed sealed."}</p>
    </details>}
    <details><summary>Earlier operand key and finite edges</summary>
      <p>D-operand key 182 ablation reduces the conditional effect by {ci(row.operand[off].effects.loss)}.
        Restoring the transit keys recovers {ci(row.operand[off].effects.restored)}.</p>
      <div className="toy-table-scroll"><table>
        <thead><tr><th>Source</th><th>Receiver</th><th>Native state</th><th>Finite effect [95% CI]</th></tr></thead>
        <tbody>{edges.map((e, i) => <tr key={i}>
          <th>{label(e.source)}</th><td>{label(e.target)}</td><td>{e.state}</td>
          <td>{f(e.finite)} [{e.finite_ci95.map(f).join(", ")}] {e.supported ? "" : "· candidate"}</td>
        </tr>)}</tbody>
      </table></div>
    </details>
  </article>;
}
const interventions = [
  ["000","Clean"],["100","Carry"],["010","First transit"],["001","Second transit"],
  ["110","Carry + first"],["101","Carry + second"],["011","Both transits"],["111","Carry + both"],
];

function CircuitDiagram() {
  const nodes = [
    {x: 21, y: 30, text: "D operand · L1 key 182", sub: "Restored at digits 2 and 3", status: true},
    {x: 21, y: 116, text: "Units carry · token 10", sub: "Archived source group", status: true},
    {x: 243, y: 30, text: "Propagate · L2 transit keys", sub: "Digits 2, 3, 4 and 5", status: true},
    {x: 243, y: 116, text: "Generate · local writes", sub: "Digits 2, 4 and 5", status: true},
    {x: 243, y: 202, text: "Four-position aggregation", sub: "Physical site unresolved", status: false},
    {x: 470, y: 75, text: "L2 attention output", sub: "Base and extended receivers", status: true},
    {x: 690, y: 75, text: "L2 MLP up and gate", sub: "Overflow query · token 12", status: true},
  ];
  return <details><summary>Physical M4 circuit and open dependencies</summary>
    <div className="toy-graph"><svg viewBox="0 0 900 275" role="img" aria-label="M4 physical carry circuit">
      <defs><marker id="split-carry-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
        <path d="M0 0 L8 4 L0 8 Z" fill="#547870"/>
      </marker></defs>
      {["M211 56 H240", "M211 142 C222 142 222 97 466 97", "M433 56 L466 97",
        "M433 142 L466 105", "M660 101 H686", "M433 229 C451 229 453 131 470 108"].map((d, i) =>
        <path key={d} d={d} fill="none" stroke="#547870" strokeWidth={1.5}
          strokeDasharray={i === 5 ? "5 4" : undefined} markerEnd="url(#split-carry-arrow)"/>)}
      {nodes.map(({x,y,text,sub,status}) => <g key={text} transform={"translate(" + x + " " + y + ")"}>
        <rect width="190" height="53" rx="8" fill={status ? "#e6f4ec" : "#faf4e4"}
          stroke="#84a394" strokeDasharray={status ? undefined : "5 4"}/>
        <text fill="#233532" fontSize="13" x="10" y="22" fontWeight="600">{text}</text>
        <text fill="#40534c" fontSize="11" x="10" y="40">{sub}</text>
      </g>)}
    </svg></div>
    <p>Solid arrows mark group-level evidence in the tested contexts. The dashed outline marks the unresolved aggregation site.</p>
    <div className="carry-comparison">
      <Operators title="Archived query receiver" nodes={data.reference_path.receiver} passed={true}/>
      <Operators title="Archived overflow MLP relay" nodes={data.reference_path.relay} passed={true}/>
    </div>
  </details>;
}

export default function SplitCarry() {
  const [left,setLeft] = useState(3);
  const [right,setRight] = useState(4);
  const [off,setOff] = useState("8");
  const [motif,setMotif] = useState(3);
  const pair = [left,right].map(d => data.local.find(row => row.digit===d)!);
  const m = data.motifs[motif];
  const later = data.joint_followup.filter(r => r.motif.every((x,i) => x===m.motif[i]));
  return <section className="toy-panel" aria-label="M4 propagate and generate routes">
    <div className="toy-section-title">
      <h2>M4 propagate and generate routes</h2>
      <a href={`${home}/REPORT.md`}>Scientific report ↗</a>
    </div>
    <p>{data.fully_supported ? "The tested four-hop circuit passed every role and joint gate." :
      "The full four-hop circuit remains incomplete. The key routing and generation tests have separate criteria."}</p>
    <CircuitDiagram />
    <div className="toy-controls">
      {([["Left transit",left,setLeft],["Right transit",right,setRight]] as const).map(([title,digit,select]) =>
        <label key={title}>{title} <select value={digit} onChange={e => select(Number(e.target.value))}>
          {[2,3,4,5].map(n => <option key={n} value={n}>{n}</option>)}
        </select></label>)}
      <label>Off sum <select value={off} onChange={e => setOff(e.target.value)}>
        <option value="8">8 · kill</option><option value="10">10 · generate</option>
      </select></label>
    </div>
    <div className="carry-comparison">
      {pair.map((row,i) => <Position key={i} row={row} off={off}/>)}
    </div>
    <h3>Joint edits at two transit positions</h3>
    <p>{data.passing_motifs}/{data.motifs.length} motifs passed the full test across the primary and follow-up runs.</p>
    <div className="toy-controls"><label>Matched motif <select value={motif} onChange={e => setMotif(Number(e.target.value))}>
      {data.motifs.map((item,i) => <option key={i} value={i}>
        Digit {item.motif[0]} sum {item.motif[2]}, digit {item.motif[1]} sum {item.motif[3]}
      </option>)}
    </select></label></div>
    <div className="toy-table-scroll"><table>
      <thead><tr><th>Intervention</th><th>Exact digit, carry zero</th><th>Exact digit, carry one</th></tr></thead>
      <tbody>{interventions.map(([key,title]) => <tr key={key}><th>{title}</th>
        {[0,1].map(bit => <td key={bit}>{f(100*m.exact_by_carry[bit][key].mean)}%</td>)}
      </tr>)}</tbody>
    </table></div>
    <p>{m.complete ? "All motif criteria passed." : `Incomplete motif. Unmet contrasts ${failed(m.checks).join(", ") || "exact digit"}.`}</p>
    {later.length > 0 && <details open><summary>Fresh precedence follow-up</summary>
      <div className="toy-table-scroll"><table>
        <thead><tr><th>Intervention variant</th><th>Exact joint digit</th><th>Exact joint + carry</th><th>Decision</th></tr></thead>
        <tbody>{later.map(r => <tr key={r.mode}><th>{r.mode?.replaceAll("_"," ")}</th>
          <td>{f(100*r.exact["011"].mean)}%</td><td>{f(100*r.exact["111"].mean)}%</td>
          <td>{r.complete ? "Passed" : "Incomplete"}</td>
        </tr>)}</tbody>
      </table></div>
    </details>}
    <p><a href={`${home}/results/circuits.pdf`}>Circuit diagrams ↗</a> · <a href={`${home}/results/coverage.csv`}>Model coverage ↗</a>
      {" "}· <a href={`${home}/results`}>Raw intervention receipts ↗</a></p>
  </section>;
}
