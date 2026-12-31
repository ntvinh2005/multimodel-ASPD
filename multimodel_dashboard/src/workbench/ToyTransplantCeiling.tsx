import { useState } from "react";
import payload from "./data/toyTransplantCeiling.json";

type Interval = {mean: number; ci95: [number, number]};
type Accuracy = {n: number; edited: {exact: number}; difference: {exact: number};
  ci95: {exact: [number, number]}; corrected: number; corrupted: number};
type State = {n: number; correct: number; predicted_1: number; margin: Interval};
type Run = {seed: number; tiers: Record<string, boolean>; general: Record<string, Accuracy>;
  matched: {arms: Record<string, {cells: Record<string, State>}>; contrasts: Record<string, {
    true_propagation: Interval; false_carry_sum9: Interval; interaction: Record<string, Interval>}>};
  causal: {omissions: Record<string, {sites: number;correct_target_after: number;loss_in_target_accuracy: Interval}>;
    replay: Record<string, {interaction: Record<string, Interval>}>};
  prefix: Record<string, Record<string, number>>;
};
const data = payload as unknown as {
  tiers: Record<string, boolean>; runs: Record<string, Run>;
  plan: {stop: string; best: {positions: number[];strength: number;relay: number}};
  diagnostic: {native_has_nonoverflow_error: number;carry_cases: number;
    arms: Record<string, {exact: {carry: number};overflow_only_ceiling: number}>};
  rounds: {round: number; accepted: boolean; stalls: number; carry: number; attempts: number}[];
};
const labels: Record<string, string> = {
  native: "Native", direct_m4: "Direct M4", previous_static: "Previous donor-guided",
  best: "Selected adaptation", matched_random: "Matched random",
  matched_recipient: "Matched recipient-only", selected_random: "Selected random",
  selected_recipient: "Selected recipient-only", matched_direct: "Matched multi-position direct M4",
};
const phases = ["Conditional gates", "Alignment and magnitude", "Multiple query positions",
  "Routed upstream and relay", "Position and dose refinement"];
const cells = ["c0s8", "c0s9", "c0s10", "c1s8", "c1s9", "c1s10"];
const pct = (x: number) => `${(100*x).toFixed(2)}%`;
const signed = (x: number) => `${x > 0 ? "+" : ""}${x.toFixed(2)}`;
const interval = (e: Interval, factor = 1) =>
  `${signed(e.mean*factor)} [${e.ci95.map(x => signed(x*factor)).join(", ")}]`;
const link = "https://github.com/ntvinh2005/multimodel-ASPD/tree/evaluation/toy-transplant-ceiling/experiments/toy_transplant_ceiling_v1";
const exact = (row: Accuracy) => ({mean: row.difference.exact, ci95: row.ci95.exact});

export default function ToyTransplantCeiling() {
  const [runName, setRun] = useState("primary");
  const [control, setControl] = useState("previous_static");
  const run = data.runs[runName];
  const row = run.general.best_vs_native;
  const comp = run.matched.contrasts[control];
  const target = run.matched.arms.best.cells.c1s9;
  const falseGen = run.matched.arms.best.cells.c0s9;
  const comparator = run.matched.arms[control];
  const tier = run.tiers.major ? "Major threshold met" : run.tiers.substantial ? "Substantial threshold met" :
    run.tiers.moderate ? "Moderate threshold met" : "Capability thresholds not met";
  return <section className="toy-panel" aria-label="Multi-position donor-guided improvement">
    <div className="toy-section-title">
      <h2>Multi-position donor-guided improvement</h2>
      <a href={`${link}/REPORT.md`}>Scientific report ↗</a>
    </div>
    <p>Frozen M4 receiver and relay identities at query tokens {data.plan.best.positions.join(", ")}.
      {" "}Native transformer parameters are frozen.</p>
    <div className="toy-controls">
      <label>Ceiling recipient <select value={runName} onChange={e => setRun(e.target.value)}>
        {Object.entries(data.runs).map(([key, item]) => <option key={key} value={key}>Seed {item.seed}</option>)}
      </select></label>
      <label>Ceiling comparator <select value={control} onChange={e => setControl(e.target.value)}>
        {Object.keys(run.matched.contrasts).map(arm => <option key={arm} value={arm}>{labels[arm]}</option>)}
      </select></label>
    </div>
    <p><strong>{tier}.</strong> Exact carry {pct(row.edited.exact)}, change {interval(exact(row), 100)} pp
      over native. Corrected {row.corrected} and corrupted {row.corrupted} carry answers.</p>
    <div className="toy-table-scroll"><table aria-label="Transplant ceiling held-out comparisons">
      <thead><tr><th>Arm</th><th>Exact carry</th><th>Change vs native (pp)</th><th>Corrected / corrupted</th></tr></thead>
      <tbody>{Object.entries(labels).filter(([a]) => a === "best" || run.general[`${a}_vs_native`] || a === "native")
        .map(([a, name]) => {
          const value = run.general[`${a}_vs_native`];
          return <tr key={a}><th>{name}</th>
            <td>{pct(value?.edited.exact ?? row.edited.exact-row.difference.exact)}</td>
            <td>{value ? interval(exact(value), 100) : "—"}</td>
            <td>{value ? `${value.corrected} / ${value.corrupted}` : "—"}</td></tr>;
        })}</tbody>
    </table></div>
    <details open><summary>Matched truth table and finite replay</summary>
      <p>True carry propagation {target.correct}/{target.n}. False carry at sum nine {falseGen.predicted_1}/{falseGen.n}.
        {" "}Compared with {labels[control]}, interactions change by {interval(comp.interaction["8"])} logits
        versus sum eight and {interval(comp.interaction["10"])} versus sum ten.</p>
      <div className="toy-table-scroll"><table aria-label="Transplant ceiling conditional states">
        <thead><tr><th>Incoming carry</th><th>Transit sum</th><th>Expected overflow</th>
          <th>Adapted correct</th><th>{labels[control]} correct</th></tr></thead>
        <tbody>{cells.map((c, i) => <tr key={c}><th>{c[1]}</th><td>{c.slice(3)}</td><td>{[0,0,1,0,1,1][i]}</td>
          <td>{run.matched.arms.best.cells[c].correct}/{run.matched.arms.best.cells[c].n}</td>
          <td>{comparator.cells[c].correct}/{comparator.cells[c].n}</td></tr>)}</tbody>
      </table></div>
      <p>Removing receiver writes leaves {run.causal.omissions.receiver.correct_target_after} correct target outputs.
        {" "}{run.causal.replay.receiver_to_relay &&
          `Receiver-to-relay replay changes off-state interactions by ${interval(run.causal.replay.receiver_to_relay.interaction["8"])}
            and ${interval(run.causal.replay.receiver_to_relay.interaction["10"])} logits.`}</p>
    </details>
    <details><summary>Development rounds and diagnostic ceiling</summary>
      <p>Perfect overflow correction with the previous donor-guided edit reaches
        {" "}{pct(data.diagnostic.arms.previous_static.overflow_only_ceiling)} while holding its five other
        predictions fixed. Native had a non-overflow mistake on {data.diagnostic.native_has_nonoverflow_error}
        {" "}of {data.diagnostic.carry_cases} development carry inputs.</p>
      <div className="toy-table-scroll"><table aria-label="Transplant ceiling development rounds">
        <thead><tr><th>Round</th><th>Configurations</th><th>Incumbent accuracy</th><th>Advanced</th></tr></thead>
        <tbody>{data.rounds.map(r => <tr key={r.round}><th>{phases[r.round-1]}</th>
          <td>{r.attempts}</td><td>{pct(r.carry)}</td><td>{r.accepted ? "Yes" : "No"}</td></tr>)}</tbody>
      </table></div>
    </details>
    <details><summary>Prefix-fed exact-answer assays</summary>
      <p>The native model reads six separate query placeholders. Prefix-fed accuracy measures a different format.</p>
      <div className="toy-table-scroll"><table>
        <thead><tr><th>Mode</th><th>Selected adaptation</th></tr></thead>
        <tbody>{Object.entries(run.prefix).map(([k, values]) =>
          <tr key={k}><th>{k}</th><td>{pct(values.best_vs_native)}</td></tr>)}</tbody>
      </table></div>
    </details>
    <p><a href={`${link}/results`}>Results and figures ↗</a> · <a href={`${link}/REPRODUCE.md`}>Reproduce ↗</a></p>
  </section>;
}
