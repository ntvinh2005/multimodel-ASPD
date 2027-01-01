import { useState } from "react";
import result from "./data/toyFinal.json";

const pct = (x: number) => `${(100 * x).toFixed(2)}%`;
const pp = (x: number) => `${x > 0 ? "+" : ""}${(100 * x).toFixed(2)}`;
const source = "https://github.com/ntvinh2005/multimodel-ASPD/tree/evaluation/toy-final-consolidation/experiments/toy_final_v1";
type Arm = keyof typeof result.arms;
type Cohort = (typeof result.cohorts)[number];
const arms = Object.keys(result.arms) as Arm[];
const labels = result.cohorts.filter(row => row.arm === "native");
const score = (arm: Arm, cohort: Cohort["cohort"]) => result.cohorts.find(row => row.arm === arm && row.cohort === cohort)!;
const cell = (arm: Arm, state: string) => result.cells.find(row => row.arm === arm && row.cell === state)!;

export default function ToyFinal() {
  const [comparator, setComparator] = useState<Exclude<Arm, "hybrid">>("incumbent");
  const hybrid = score("hybrid", "carry");
  const contrast = result.pairs.filter(row => row.pair === `hybrid_vs_${comparator}`);
  const matched = result.matched.filter(row => row.comparator === comparator);
  const overflowCount = result.identity.general.identical_logits + result.identity.matched.identical_logits;
  const accepted = result.accepted;

  return <section className="toy-panel" aria-label="Final hybrid verification">
    <div className="toy-section-title">
      <div><span className="toy-eyebrow">FROZEN CONFIRMATION · SEED 3003</span><h2>Final hybrid verification</h2></div>
      <a href={`${source}/REPORT.md`}>Consolidated scientific report ↗</a>
    </div>
    <p><strong>{accepted ? "Hybrid accepted" : "Incumbent retained"}.</strong> The hybrid reached {pct(hybrid.exact)}
      {" "}exact carry accuracy and reproduced all 13 overflow logits bit for bit on {overflowCount.toLocaleString("en-US")} inputs.
      The hybrid’s no-carry effect versus native was {pp(score("hybrid", "no_carry").delta)} pp
      {" "}[{pp(score("hybrid", "no_carry").lower)}, {pp(score("hybrid", "no_carry").upper)}].</p>
    <p>Query 12 uses the accepted receiver and relay policy. Queries 13–16 use the frozen context policy.
      All arms share the 6,144 carry inputs, 1,024 no-carry inputs and 512 six-state tuples.</p>

    <div className="toy-controls"><label>Hybrid comparator<select value={comparator}
      onChange={event => setComparator(event.target.value as Exclude<Arm, "hybrid">)}>
      {arms.filter(arm => arm !== "hybrid").map(arm => <option key={arm} value={arm}>{result.arms[arm]}</option>)}
    </select></label></div>
    <div className="toy-table-scroll" tabIndex={0} role="region" aria-label="Scrollable final cohort comparison">
      <table aria-label="Final held-out cohort accuracy">
        <thead><tr><th>Cohort</th><th>Inputs</th>{arms.map(arm => <th key={arm}>{result.arms[arm]}</th>)}
          <th>Hybrid − {result.arms[comparator]} (pp)</th><th>Corrected / corrupted</th></tr></thead>
        <tbody>{labels.map(({cohort,label}) => {
          const pair = contrast.find(row => row.cohort === cohort)!;
          return <tr key={cohort}><th scope="row">{label}</th><td>{pair.n.toLocaleString("en-US")}</td>
            {arms.map(arm => <td key={arm}>{pct(score(arm, cohort).exact)}</td>)}
            <td>{pp(pair.delta)} [{pp(pair.lower)}, {pp(pair.upper)}]</td>
            <td>{pair.comparison_wins} / {pair.comparison_losses}</td></tr>;
        })}</tbody>
      </table>
    </div>
    <div className="toy-table-scroll" tabIndex={0} role="region" aria-label="Scrollable conditional carry comparison">
      <table aria-label="Final conditional truth table">
        <thead><tr><th>Incoming carry</th><th>Transit sum</th><th>Expected overflow</th>
          {arms.map(arm => <th key={arm}>{result.arms[arm]}</th>)}</tr></thead>
        <tbody>{result.cells.filter(row => row.arm === "native").map(({cell: state, truth}) =>
          <tr key={state}><th scope="row">{state[1]}</th><td>{state.split("s")[1]}</td><td>{truth}</td>
            {arms.map(arm => {
              const count = cell(arm, state);
              return <td key={arm}>{count.predicted_1}/{count.n}</td>;
            })}</tr>)}</tbody>
      </table>
    </div>
    <p className="toy-note">Truth table entries count overflow predictions of 1.
      {" "}Hybrid − {result.arms[comparator]} paired changes
      {matched.filter(row => row.metric === "true_propagation" || row.metric === "false_carry_sum9").map(row =>
        <span key={row.metric}> · {row.metric === "true_propagation" ? "True carry" : "False carry"}
          {" "}{pp(row.delta)} pp [{pp(row.lower)}, {pp(row.upper)}]</span>)}.</p>
    <ul aria-label="Final acceptance checks">
      {result.checks.map(check => <li key={check.key}><strong>{check.pass ? "Pass" : "Fail"}</strong> · {check.label}</li>)}
    </ul>
    <details>
      <summary>Cross-model circuit coverage</summary>
      <div className="toy-table-scroll" tabIndex={0} role="region" aria-label="Scrollable circuit coverage">
        <table aria-label="Consolidated circuit evidence">
          <thead><tr><th>Pathway test</th><th>Models</th><th>Count</th></tr></thead>
          <tbody>{result.coverage.map(row => <tr key={row.pathway}>
            <th scope="row">{row.pathway}</th><td>{row.models || "None established"}</td><td>{row.count}</td>
          </tr>)}</tbody>
        </table>
      </div>
      <p>Connected local conditional carry was validated in M4 and M10. Receiver omission and receiver-to-relay
        replay support a downstream dependency in weak seed 3003. Full upstream transfer remains unverified.</p>
      <a href={`${source}/results/figures/03_circuit_evidence.pdf`}>Physical circuit diagrams ↗</a>
    </details>
    <p><a href={`${source}/EXECUTIVE_SUMMARY_VI.md`}>Tóm tắt tiếng Việt</a>
      {" · "}<a href={`${source}/results/historical_accuracy.csv`}>Historical paired comparisons</a>
      {" · "}<a href={`${source}/results/final_paired.csv`}>Final paired results</a>
      {" · "}<a href={`${source}/REPRODUCE.md`}>Reproduction instructions</a></p>
  </section>;
}
