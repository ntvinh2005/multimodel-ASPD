import { useState } from "react";
import frozen from "./data/m4Decisive.json";

type Operator = [number, string, number, number];
type Cell = { carry: number; states: number[]; target: number; n: number; exact: Record<string, number> };
type Gap = {
  gap_rms: number;
  extension_relative_sse_reduction: number;
  frozen_span_residual_fraction: number;
  terms: Record<string, { rms: number; signed_energy_share: number }>;
};
type Experiment = {
  passes: boolean; n: number; totals: Record<string, number>; contexts: Cell[];
  selected: Operator[]; confirmation_gap: Record<string, Gap>;
};
const study = frozen as unknown as Experiment;
const report = "https://github.com/ntvinh2005/multimodel-ASPD/tree/main/experiments/toy_m4_decisive_v1";
const readings = [
  ["original", "Archived circuit"], ["extension", "Compact E5 extension"],
  ["native_joint_on_clean", "Native joint E5 K/V · clean recipient"],
  ["native_joint_on_circuit", "Native joint E5 K/V · archived edits"],
  ["all_independent_frozen", "All frozen writes · independent E5 donor"],
  ["all_joint_frozen", "All frozen writes · joint donor"],
  ["all_joint_donor_support", "All joint writes · donor support"],
  ["native_lesion", "Native lesion of added components"], ["restore", "Restore query receiver after lesion"],
  ["restore_norm", "Norm-matched receiver restoration"],
];
const terms = [
  ["unselected_independent", "Unselected fixed-support writes"],
  ["joint_donor_context", "Joint-donor read change"],
  ["donor_gate_support", "Donor gate support"],
  ["differential_reconstruction", "Differential reconstruction"],
];
const percent = (x: number) => `${(100 * x).toFixed(1)}%`;

export default function M4Decisive() {
  const [index, setIndex] = useState(-1);
  const selected = study.contexts[index];
  const outcome = selected?.exact ?? study.totals;
  const n = selected?.n ?? study.n;
  return <section className="toy-panel" aria-label="M4 decisive E5 K/V experiment">
    <div className="toy-section-title">
      <h2>M4 decisive E5 K/V experiment</h2>
      <a href={`${report}/REPORT.md`}>Final scientific report ↗</a>
    </div>
    <p>{study.passes ? "The E5 extension qualified for the full-state evaluation." :
      "The E5 extension failed confirmation. The archived circuit remains the broadest validated result."}</p>
    <div className="toy-controls"><label>Confirmation context <select value={index}
      onChange={event => setIndex(Number(event.target.value))}>
      <option value={-1}>All eight cells</option>
      {study.contexts.map((row, i) => <option key={i} value={i}>
        Carry {row.carry} · sums {row.states.join(" / ")}
      </option>)}
    </select></label></div>
    {selected && <p>Expected overflow {selected.target}. E5 is the highest non-propagating position in this context.</p>}
    <div className="toy-table-scroll"><table>
      <thead><tr><th>Intervention</th><th>Exact overflow</th></tr></thead>
      <tbody>{readings.map(([name, title]) => <tr key={name}><th>{title}</th><td>{outcome[name]}/{n}</td></tr>)}</tbody>
    </table></div>
    <details><summary>Exact E5 operators and physical K/V discrepancy</summary>
      <div className="carry-comparison">
        {(["k_proj", "v_proj"] as const).map(matrix => {
          const gap = study.confirmation_gap[matrix];
          return <article key={matrix} className="carry-compare-card">
            <h3>L2 {matrix === "k_proj" ? "key" : "value"} at token 6</h3>
            <p>Sealed operator IDs {study.selected.filter(node => node[1] === matrix).map(node => node[2]).join(", ") || "none"}.</p>
            <p>Squared error reduction {percent(gap.extension_relative_sse_reduction)}.</p>
            <table>
              <thead><tr><th>Physical term</th><th>Signed share of gap</th></tr></thead>
              <tbody>{terms.map(([name,title]) => <tr key={name}><th>{title}</th>
                <td>{percent(gap.terms[name].signed_energy_share)}</td></tr>)}</tbody>
            </table>
          </article>;
        })}
      </div>
      <p>Signed shares can cancel. The diagnostic replays use the indicated physical donor, including its support where specified.</p>
    </details>
    <p><a href={`${report}/results/circuit.pdf`}>Component diagram ↗</a> ·
      {" "}<a href={`${report}/results`}>Exact counts and finite effects ↗</a></p>
  </section>;
}
