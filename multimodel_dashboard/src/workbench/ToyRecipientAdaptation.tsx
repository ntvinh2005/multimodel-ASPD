import { useState } from "react";
import { Trend } from "./ToyTransplantation";
import payload from "./data/toyRecipientAdaptation.json";

type Interval = {mean: number; ci95: [number, number]};
type Rates = {exact: number; overflow: number; propagation: number | null};
type Cohort = {n: number; accuracy: Rates; delta: number; ci95: [number, number]; corrected: number; corrupted: number};
type DiscoveryArm = "recipient" | "direct" | "random";
type Contrast = {interaction: Record<"8" | "10", Interval>; target_overflow: Interval; false_generation: Interval};
type Reconstruction = {native_exact: number; rebuilt_exact: number; digit_agreement: number};
const study = payload as unknown as {
  general: Record<string, Record<string, Cohort>>;
  recipientComparisons: Record<string, {delta: number; ci95: [number, number]}>;
  matched: {
    arms: Record<string, {cells: Record<string, {overflow: Interval; margin: Interval}>}>;
    comparisons: Record<string, Contrast>;
  };
  reconstruction: {eligible: boolean; all_matrices: Reconstruction; selected_matrices: Reconstruction;
    activation_fvu: Record<string, number>; matrix_fvu: Record<string, number>};
  roles: Record<string, Record<string, boolean>>;
  finiteLinks: Record<string, Record<string, boolean>>;
  strength: number; bias: number; tuples: number; discoverySafe: boolean; extend: boolean;
  discovery: ({lambda: number} & Record<DiscoveryArm, {carry: number; no_carry: number}>)[];
  normMatch: Record<string, {nonzero: number; within_1pct: number}>;
};
const names: Record<string, string> = {
  native: "Native", direct: "Direct M4", recipient: "Recipient fit",
  random: "Norm-matched recipient random", bias: "Scalar logit bias",
};
const cohorts = Object.keys(study.general.native_vs_native);
const cells = ["c0s8", "c0s9", "c0s10", "c1s8", "c1s9", "c1s10"];
const pct = (x: number | null) => x === null ? "—" : `${(100*x).toFixed(2)}%`;
const signed = (x: number) => `${x > 0 ? "+" : ""}${x.toFixed(3)}`;
const estimate = (x: Interval, scale = 1) =>
  `${signed(x.mean*scale)} [${x.ci95.map(v => signed(v*scale)).join(", ")}]`;
const display = (key: string) => key.replaceAll("_", " ");
const source = "https://github.com/ntvinh2005/multimodel-ASPD/tree/evaluation/toy-recipient-adaptation/experiments/toy_recipient_adaptation_v1";

export default function ToyRecipientAdaptation() {
  const [cohort, setCohort] = useState("carry");
  const [control, setControl] = useState("direct");
  const [support, setSupport] = useState("static");
  const contrast = study.matched.comparisons[control];
  const bench = study.recipientComparisons[`recipient_vs_${control}`];
  const bank = study.reconstruction;
  const series = (["recipient", "direct", "random"] as const).map(arm => ({
    name: names[arm], points: study.discovery.map(row => [row.lambda, row[arm].carry] as [number, number]),
  }));
  return <section className="toy-panel" aria-label="Recipient-specific ASPD operator adaptation">
    <div className="toy-section-title">
      <h2>Recipient-specific ASPD operator adaptation</h2>
      <a href={`${source}/REPORT.md`}>Scientific report ↗</a>
    </div>
    <p>Weak seed 3003, frozen seed-2 dictionary and 54 archived operator occurrences. Static live-input writes
      use a common M4 λ of {study.strength.toFixed(2)}.
      {" "}<strong>{study.extend ? "Seed-extension criterion met." : "Seed-extension criterion failed."}</strong>
      {" "}{study.discoverySafe ? "Discovery no-carry limit passed." : "Discovery no-carry limit failed."}</p>
    <div className="toy-controls">
      <label>Adaptation cohort <select value={cohort} onChange={e => setCohort(e.target.value)}>
        {cohorts.map(key => <option key={key} value={key}>{display(key)}</option>)}
      </select></label>
      <label>Adaptation comparator <select value={control} onChange={e => setControl(e.target.value)}>
        {Object.entries(names).filter(([key]) => key !== "recipient")
          .map(([key, label]) => <option key={key} value={key}>{label}</option>)}
      </select></label>
    </div>
    <div className="toy-table-scroll"><table aria-label="Adaptation holdout accuracy">
      <thead><tr><th>Arm</th><th>Inputs</th><th>Exact answer</th><th>Correct overflow</th>
        <th>Propagated digit</th><th>Δ exact vs native (pp)</th><th>Corrected / corrupted</th></tr></thead>
      <tbody>{Object.entries(names).map(([key, label]) => {
        const row = study.general[`${key}_vs_native`][cohort];
        return <tr key={key}><th>{label}</th><td>{row.n}</td><td>{pct(row.accuracy.exact)}</td>
          <td>{pct(row.accuracy.overflow)}</td><td>{pct(row.accuracy.propagation)}</td>
          <td>{estimate({mean: row.delta, ci95: row.ci95}, 100)}</td>
          <td>{row.corrected} / {row.corrupted}</td></tr>;
      })}</tbody>
    </table></div>
    <p>Recipient fit minus {names[control].toLowerCase()}, exact carry difference
      {" "}{estimate({mean: bench.delta, ci95: bench.ci95}, 100)} pp with a paired 95% interval.</p>
    <details open><summary>Conditional carry · {study.tuples} fresh matched tuples</summary>
      <div className="toy-table-scroll"><table aria-label="Adaptation conditional carry">
        <thead><tr><th>Incoming carry</th><th>Transit sum</th><th>Expected overflow</th>
          <th>Recipient overflow</th><th>{names[control]} overflow</th>
          <th>Recipient margin</th><th>{names[control]} margin</th></tr></thead>
        <tbody>{cells.map((cell, i) => {
          const a = study.matched.arms.recipient.cells[cell];
          const b = study.matched.arms[control].cells[cell];
          return <tr key={cell}><th>{cell[1]}</th><td>{cell.slice(3)}</td><td>{[0, 0, 1, 0, 1, 1][i]}</td>
            <td>{pct(a.overflow.mean)}</td><td>{pct(b.overflow.mean)}</td>
            <td>{signed(a.margin.mean)}</td><td>{signed(b.margin.mean)}</td></tr>;
        })}</tbody>
      </table></div>
      <p>Recipient fit minus {names[control].toLowerCase()}. Conditional interaction Δ against sum 8
        {" "}{estimate(contrast.interaction["8"])} logits, against sum 10 {estimate(contrast.interaction["10"])} logits.
        {" "}False overflow generation Δ {estimate(contrast.false_generation, 100)} pp.</p>
    </details>
    <details><summary>Fit faithfulness and bounded causal checks</summary>
      <p><strong>{bank.eligible ? "Selected-matrix faithfulness criterion passed." : "Selected-matrix faithfulness criterion failed."}</strong>
        {" "}All-matrix replacement yielded {pct(bank.all_matrices.rebuilt_exact)} exact accuracy
        ({pct(bank.all_matrices.native_exact)} native) and {pct(bank.all_matrices.digit_agreement)} native digit agreement.
        {" "}Selected matrix replacement yielded {pct(bank.selected_matrices.digit_agreement)} native digit agreement.
        {" "}Continuous-code activation FVU {Object.entries(bank.activation_fvu).map(([site, v]) => `${site} ${v.toFixed(3)}`).join(", ")}.</p>
      <div className="toy-controls"><label>Adaptation causal support
        <select value={support} onChange={e => setSupport(e.target.value)}>
          <option value="static">Static physical sites</option><option value="shared_gate">Offline frozen reference gates</option>
        </select></label></div>
      <div className="toy-table-scroll"><table aria-label="Adaptation causal checks">
        <thead><tr><th>Role or finite link</th><th>Criteria</th></tr></thead>
        <tbody>{[...Object.entries(study.roles[support]), ...Object.entries(study.finiteLinks[support])]
          .map(([key, pass]) => <tr key={key}><th>{display(key)}</th><td>{pass ? "Passed" : "Failed"}</td></tr>)}</tbody>
      </table></div>
      <p><a href={`${source}/results/operators.csv`}>Exact operator IDs ↗</a> ·
        {" "}<a href={`${source}/results/finite_links.csv`}>Finite-effect measurements ↗</a></p>
    </details>
    <details><summary>Discovery strength sweep</summary>
      <Trend label="Common M4 λ evaluated on discovery carry inputs" series={series} max={0.5} />
      <p>Scalar control adds {signed(study.bias)} to overflow-1 logit. Norm agreement among active
        {" "}M4 writes was {pct(study.normMatch.recipient.within_1pct/study.normMatch.recipient.nonzero)}
        {" "}for recipient fit and {pct(study.normMatch.random.within_1pct/study.normMatch.random.nonzero)} for random.</p>
    </details>
    <p><a href={`${source}/results`}>Curves, tables and raw data ↗</a> ·
      {" "}<a href={`${source}/REPRODUCE.md`}>Reproduce ↗</a></p>
  </section>;
}
