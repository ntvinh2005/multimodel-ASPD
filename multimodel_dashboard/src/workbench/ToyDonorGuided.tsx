import { useState } from "react";
import { Trend } from "./ToyTransplantation";
import payload from "./data/toyDonorGuided.json";

type Ci = [number, number];
type Estimate = {mean: number; ci95: Ci};
type Accuracy = {n: number; exact: number; delta: number; ci95: Ci; corrected: number; corrupted: number};
type Adapted = "static" | "gated";
type CurveArm = Adapted | "direct";
type Discovery = {lambda: number} & Record<CurveArm, {carry: number; no_carry: number}>;
type Interface = {operators: number; median_read_fvu: number | null; median_unadapted_read_fvu: number | null;
  median_read_correlation: number | null; gate_precision: number | null; gate_recall: number | null;
  gate_agreement: number; gate_majority_agreement: number};
type Mode = {
  choice: {lambda: number; treatment: Adapted; passes_discovery_no_carry: boolean};
  decision: {capability: boolean; conditional_specificity: boolean};
  bias: number;
  discovery: Discovery[];
  general: Record<string, Record<string, Accuracy>>;
  carry_contrasts: Record<string, {delta: number; ci95: Ci}>;
  matched: {
    arms: Record<string, {cells: Record<string, {overflow: Estimate; margin: Estimate}>}>;
    comparisons: Record<string, {target_overflow: Estimate; false_generation: Estimate; interaction: Record<"8" | "10", Estimate>}>;
  };
  budget: Record<string, {norm_sum_over_direct: number; within_1pct: number; reference_nonzero: number}>;
  causal: null | {passes_dependencies: boolean; group_omissions: Record<string, {
    exact_carry: number; full_minus_omitted_target: Estimate}>};
};
const study = payload as unknown as {
  modes: Record<"raw" | "matched", Mode>;
  transfer: boolean; tuples: number;
  interface: Record<"circuit" | "random", Record<string, Record<string, Interface>>> & {
    write: Record<string, {aligned: number; centered_identity: number}>;
  };
};
const labels: Record<string, string> = {
  native: "Native", direct: "Direct M4 at selected dose", static: "Adapted static",
  gated: "Adapted learned gate", recipient: "Recipient ASPD", random_static: "Adapted random static",
  random_gated: "Adapted random gated", direct_reference: "Direct M4 at λ 0.10", bias: "Scalar bias",
};
const source = "https://github.com/ntvinh2005/multimodel-ASPD/tree/evaluation/toy-donor-guided/experiments/toy_donor_guided_v1";
const cells = ["c0s8", "c0s9", "c0s10", "c1s8", "c1s9", "c1s10"];
const pct = (v: number | null) => v == null ? "—" : `${(100*v).toFixed(2)}%`;
const number = (v: number | null) => v == null ? "—" : v.toFixed(3);
const signed = (v: number) => `${v > 0 ? "+" : ""}${v.toFixed(3)}`;
const interval = (v: Estimate, scale = 1) =>
  `${signed(v.mean*scale)} [${v.ci95.map(x => signed(x*scale)).join(", ")}]`;
const words = (v: string) => v.replaceAll("_", " ");

export default function ToyDonorGuided() {
  const [mode, setMode] = useState<"raw" | "matched">("matched");
  const [cohort, setCohort] = useState("carry");
  const [control, setControl] = useState("direct_reference");
  const [context, setContext] = useState("all");
  const [group, setGroup] = useState("all");
  const data = study.modes[mode];
  const adapted = data.choice.treatment;
  const comparator = control === adapted ? "direct_reference" : control;
  const general = data.carry_contrasts[comparator];
  const local = data.matched.comparisons[comparator];
  const curves = (["direct", "static", "gated"] as const).map(a => ({
    name: labels[a], points: data.discovery.map(row => [row.lambda, row[a].carry] as [number, number]),
  }));
  const write = study.interface.write[context];
  return <section className="toy-panel" aria-label="Donor-guided M4 transplantation">
    <div className="toy-section-title">
      <h2>Donor-guided M4 transplantation</h2>
      <a href={`${source}/REPORT.md`}>Scientific report ↗</a>
    </div>
    <p>Seed 3003, with read vectors, write alignment and gates fitted to the original M4 computation.
      {" "}<strong>{study.transfer ? "Conditional mechanism transfer supported." : "Conditional mechanism transfer remains unverified."}</strong></p>
    <div className="toy-controls">
      <label>Donor-guided write budget <select value={mode}
        onChange={e => setMode(e.target.value as "raw" | "matched")}>
        <option value="matched">Match active writes to direct M4</option>
        <option value="raw">Raw writes</option>
      </select></label>
      <label>Donor-guided cohort <select value={cohort} onChange={e => setCohort(e.target.value)}>
        {Object.keys(data.general.native).map(key => <option key={key} value={key}>{words(key)}</option>)}
      </select></label>
      <label>Donor-guided comparator <select value={comparator} onChange={e => setControl(e.target.value)}>
        {Object.entries(labels).filter(([key]) => key !== adapted)
          .map(([key, label]) => <option key={key} value={key}>{label}</option>)}
      </select></label>
    </div>
    <p>Frozen treatment {labels[adapted]}, λ = {data.choice.lambda.toFixed(2)}.
      {" "}{data.choice.passes_discovery_no_carry ? "Discovery no-carry limit passed." : "Discovery no-carry limit failed."}
      {" "}{data.decision.capability ? "Capability enhancement criteria passed." : "Capability enhancement criteria failed."}</p>
    <div className="toy-table-scroll"><table aria-label="Donor-guided holdout accuracy">
      <thead><tr><th>Arm</th><th>Inputs</th><th>Exact answer</th><th>Δ exact vs native [95% CI], pp</th>
        <th>Corrected / corrupted</th><th>Write norm vs direct</th></tr></thead>
      <tbody>{Object.entries(labels).map(([key, label]) => {
        const row = data.general[key][cohort];
        return <tr key={key}><th>{label}</th><td>{row.n}</td><td>{pct(row.exact)}</td>
          <td>{interval({mean: row.delta, ci95: row.ci95}, 100)}</td><td>{row.corrected} / {row.corrupted}</td>
          <td>{pct(data.budget[key]?.norm_sum_over_direct ?? null)}</td></tr>;
      })}</tbody>
    </table></div>
    <p>{labels[adapted]} minus {labels[comparator]}, exact carry change {interval({mean: general.delta, ci95: general.ci95}, 100)} pp.</p>
    <details open><summary>Conditional carry · {study.tuples} matched tuples</summary>
      <div className="toy-table-scroll"><table aria-label="Donor-guided conditional carry">
        <thead><tr><th>Incoming carry</th><th>Transit sum</th><th>Expected overflow</th><th>{labels[adapted]}</th>
          <th>{labels[comparator]}</th><th>Adapted margin</th><th>Comparator margin</th></tr></thead>
        <tbody>{cells.map((cell, i) => {
          const a = data.matched.arms[adapted].cells[cell];
          const b = data.matched.arms[comparator].cells[cell];
          return <tr key={cell}><th>{cell[1]}</th><td>{cell.slice(3)}</td><td>{[0,0,1,0,1,1][i]}</td>
            <td>{pct(a.overflow.mean)}</td><td>{pct(b.overflow.mean)}</td>
            <td>{signed(a.margin.mean)}</td><td>{signed(b.margin.mean)}</td></tr>;
        })}</tbody>
      </table></div>
      <p>Interaction change at sum nine relative to sum eight {interval(local.interaction["8"])} logits
        and relative to sum ten {interval(local.interaction["10"])} logits.
        {" "}Target overflow change {interval(local.target_overflow, 100)} pp.
        {" "}False overflow generation change {interval(local.false_generation, 100)} pp.</p>
    </details>
    <details><summary>Held-out read, write and gate quality</summary>
      <div className="toy-controls">
        <label>Calibration context <select value={context} onChange={e => setContext(e.target.value)}>
          {Object.keys(study.interface.circuit).map(key => <option key={key} value={key}>{key}</option>)}
        </select></label>
        <label>Calibration group <select value={group} onChange={e => setGroup(e.target.value)}>
          {Object.keys(study.interface.circuit.all).map(key => <option key={key} value={key}>{key}</option>)}
        </select></label>
      </div>
      <div className="toy-table-scroll"><table aria-label="Donor-guided interface quality">
        <thead><tr><th>Group test</th><th>Operators</th><th>Read FVU</th><th>Original read FVU</th><th>Read correlation</th>
          <th>Gate precision</th><th>Gate recall</th><th>Gate agreement</th></tr></thead>
        <tbody>{(["circuit", "random"] as const).map(key => {
          const r = study.interface[key][context][group];
          return <tr key={key}><th>{key}</th><td>{r.operators}</td><td>{number(r.median_read_fvu)}</td>
            <td>{number(r.median_unadapted_read_fvu)}</td><td>{number(r.median_read_correlation)}</td>
            <td>{pct(r.gate_precision)}</td><td>{pct(r.gate_recall)}</td>
            <td>{pct(r.gate_agreement)}</td></tr>;
        })}</tbody>
      </table></div>
      <p>Across all measured sites at this context, median write FVU was {number(write.aligned)} with alignment
        and {number(write.centered_identity)} with centered identity.</p>
    </details>
    <details><summary>Discovery strength curves and causal follow-up</summary>
      <Trend label="Discovery exact carry by injection strength λ" series={curves} max={1} />
      {data.causal ? <div className="toy-table-scroll"><table>
        <thead><tr><th>Omitted group</th><th>Carry exact</th><th>Target overflow loss [95% CI], pp</th></tr></thead>
        <tbody>{Object.entries(data.causal.group_omissions).map(([key, row]) => <tr key={key}>
          <th>{key}</th><td>{pct(row.exact_carry)}</td><td>{interval(row.full_minus_omitted_target, 100)}</td>
        </tr>)}</tbody>
      </table></div> : <p>The paired improvement criterion for group omissions did not pass.</p>}
      <p>The scalar control adds {signed(data.bias)} to overflow logit 1.</p>
    </details>
    <p><a href={`${source}/results`}>Raw arrays, tables and curves ↗</a> ·
      {" "}<a href={`${source}/REPRODUCE.md`}>Reproduce ↗</a></p>
  </section>;
}
