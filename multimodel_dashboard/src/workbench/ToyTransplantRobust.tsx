import { useState } from "react";
import payload from "./data/toyTransplantRobust.json";

type Interval = {mean: number; ci95: [number, number]};
type Row = {n: number; exact: number; against: number; change: number; ci: [number, number];
  corrections: number; corruptions: number};
type State = {n: number; correct: number; predicted_1: number};
type Run = {general: Record<string, Record<string, Row>>;
  matched: {arms: Record<string, {cells: Record<string, State>}>; contrasts: Record<string, {
    true_propagation: Interval; false_carry_sum9: Interval; interaction: Record<"8"|"10", Interval>}>};
  verdict: {success: boolean; target_60: boolean; checks: Record<string, boolean>};
  budget: Record<string, {nominal_norm_sum: number;realized_norm_sum: number;
    expected_active: number;within_1pct: number}>;
};
type Diagnosis = {n: number; native_correct: number[]; prior_correct: number[]; corrected: number[]; corrupted: number[]};
const data = payload as unknown as {
  policy: {name: string; kind: string; dose: string};
  stop: string;
  rounds: {family: string;configurations: number;advanced: boolean;best:{metrics: {carry: number;
    one_step: number;mixed: number;false_s9: number}}}[];
  diagnosis: {sequential_oracle_carry: number; by_digit: Record<string, Diagnosis>;
    matched: {false_among_gate_on: number; false_among_gate_off: number}};
  seeds: Record<string, Run>;
};
const names: Record<string, string> = {
  native:"Native", incumbent:"Previous transplant", best:"Frozen candidate", confidence:"Confidence family",
  state:"Conditional-state family", scaling:"Position/group scaling family", random:"Matched random",
  recipient:"Matched recipient-only",
};
const checks: Record<string, string> = {
  two_point_gain:"At least +2 pp exact carry over incumbent", positive_paired_gain:"Positive paired gain",
  no_carry_within_one_point:"No-carry preserved within 1 pp", no_one_step_loss:"One-step accuracy preserved",
  no_mixed_loss:"Mixed-carry accuracy preserved", false_carry_lower:"False carry significantly reduced",
  true_propagation_within_five_points:"True carry preserved within 5 pp", beats_random:"Outperforms matched random",
  beats_recipient:"Outperforms recipient-only",
};
const cells=["c0s8","c0s9","c0s10","c1s8","c1s9","c1s10"];
const display=(key: string)=>key.replaceAll("_"," ");
const pct=(x: number)=>`${(x*100).toFixed(2)}%`;
const signed=(x: number)=>`${x>0?"+":""}${x.toFixed(2)}`;
const interval=(e: Interval, scale=1)=>`${signed(e.mean*scale)} [${e.ci95.map(x=>signed(x*scale)).join(", ")}]`;
const link="https://github.com/ntvinh2005/multimodel-ASPD/tree/evaluation/toy-transplant-robust/experiments/toy_transplant_robust_v1";

export default function ToyTransplantRobust() {
  const [seed, setSeed] = useState("3003");
  const [reference, setReference] = useState("incumbent");
  const [cohort, setCohort] = useState("one_step");
  const result = data.seeds[seed];
  const baseline = result.matched.contrasts[reference] ? reference : "incumbent";
  const group = result.general[`best_vs_${baseline}`];
  const paired = result.matched.contrasts[baseline];
  const diag = data.diagnosis.by_digit[cohort];
  const state = result.matched.arms.best.cells;
  const old = result.matched.arms[baseline].cells;
  const norm = result.budget.best;
  return <section className="toy-panel" aria-label="Robust transplant context policies">
    <div className="toy-section-title">
      <h2>Robust transplant context policies</h2>
      <a href={`${link}/REPORT.md`}>Scientific report ↗</a>
    </div>
    <p><strong>{result.verdict.success ? "Improvement criteria met." : "Incumbent retained."}</strong>
      {" "}The frozen candidate reached {pct(group.carry.exact)} exact carry. Rank-one directions and native parameters were frozen.</p>
    <div className="toy-controls">
      {Object.keys(data.seeds).length>1 && <label>Robust recipient <select value={seed} onChange={e=>setSeed(e.target.value)}>
        {Object.keys(data.seeds).map(k=><option key={k} value={k}>Seed {k}</option>)}
      </select></label>}
      <label>Robust comparator <select value={baseline} onChange={e=>setReference(e.target.value)}>
        {Object.keys(result.matched.contrasts).map(k=><option key={k} value={k}>{names[k]}</option>)}
      </select></label>
    </div>
    <div className="toy-table-scroll"><table aria-label="Robust held-out cohort accuracy">
      <thead><tr><th>Cohort</th><th>Inputs</th><th>{names[baseline]}</th><th>Frozen candidate</th>
        <th>Change [95% CI], pp</th><th>Corrected / corrupted vs comparator</th></tr></thead>
      <tbody>{Object.entries(group).map(([k,row])=><tr key={k}>
        <th>{display(k)}</th><td>{row.n}</td><td>{pct(row.against)}</td><td>{pct(row.exact)}</td>
        <td>{interval({mean:row.change,ci95:row.ci},100)}</td>
        <td>{row.corrections} / {row.corruptions}</td>
      </tr>)}</tbody>
    </table></div>
    <details open><summary>True and false carry by matched state</summary>
      <p>Sum nine true carry {state.c1s9.predicted_1}/{state.c1s9.n}. False carry
        {" "}{state.c0s9.predicted_1}/{state.c0s9.n}. Changes versus {names[baseline]} were
        {" "}{interval(paired.true_propagation,100)} pp and {interval(paired.false_carry_sum9,100)} pp.</p>
      <div className="toy-table-scroll"><table aria-label="Robust conditional truth table">
        <thead><tr><th>Incoming carry</th><th>Transit sum</th><th>Expected overflow</th>
          <th>{names[baseline]} overflow 1</th><th>Frozen candidate overflow 1</th></tr></thead>
        <tbody>{cells.map((cell,i)=><tr key={cell}><th>{cell[1]}</th><td>{cell.slice(3)}</td><td>{[0,0,1,0,1,1][i]}</td>
          <td>{old[cell].predicted_1}/{old[cell].n}</td><td>{state[cell].predicted_1}/{state[cell].n}</td></tr>)}</tbody>
      </table></div>
      <p>Realized candidate write norms matched {norm.within_1pct.toLocaleString()} of
        {" "}{norm.expected_active.toLocaleString()} active target writes within 1%.</p>
    </details>
    <details><summary>Improvement criteria</summary>
      <ul>{Object.entries(result.verdict.checks).map(([key,ok])=><li key={key}>{checks[key]} · {ok?"Passed":"Failed"}</li>)}</ul>
    </details>
    <details><summary>Development and oracle diagnosis</summary>
      <p>The feasible sequential oracle reached {pct(data.diagnosis.sequential_oracle_carry)} exact carry on development.
        The oracle uses correctness to choose writes. It is excluded from confirmation.</p>
      <div className="toy-table-scroll"><table aria-label="Robust development families">
        <thead><tr><th>Family</th><th>Configurations</th><th>Best constrained carry</th><th>Advanced</th></tr></thead>
        <tbody>{data.rounds.map(row=><tr key={row.family}><th>{names[row.family]}</th>
          <td>{row.configurations}</td><td>{pct(row.best.metrics.carry)}</td><td>{row.advanced?"Yes":"No"}</td></tr>)}</tbody>
      </table></div>
      <div className="toy-controls"><label>Diagnostic cohort
        <select value={cohort} onChange={e=>setCohort(e.target.value)}>
          {Object.keys(data.diagnosis.by_digit).map(k=><option key={k} value={k}>{display(k)}</option>)}
        </select></label></div>
      <div className="toy-table-scroll"><table aria-label="Robust digit diagnosis">
        <thead><tr><th>Query token</th><th>Native digit correct</th><th>Incumbent digit correct</th>
          <th>Corrected</th><th>Corrupted</th></tr></thead>
        <tbody>{diag.native_correct.map((n,i)=><tr key={i}><th>{12+i}</th>
          <td>{n}/{diag.n}</td><td>{diag.prior_correct[i]}/{diag.n}</td>
          <td>{diag.corrected[i]}</td><td>{diag.corrupted[i]}</td></tr>)}</tbody>
      </table></div>
    </details>
    <p><a href={`${link}/results`}>Raw results and figures ↗</a> · <a href={`${link}/REPRODUCE.md`}>Reproduce ↗</a></p>
  </section>;
}
