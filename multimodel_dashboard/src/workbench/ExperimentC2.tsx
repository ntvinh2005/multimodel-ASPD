import { useState } from "react";
import measured from "../../../docs/multimodel/results/aspd_experiment_c_olmo_milsub/rmsnorm_capture_workbench.json";

type Bank = "pre" | "mid";
type GateMetrics = { effective_size: number; top1_share: number; top10_share: number };
type Sample = { step: number; anchors: number; pre: GateMetrics; mid: GateMetrics };
type NativeLayer = { layer: number; target_effective_pre: number; target_effective_post: number; cosine_median: number };
type Heldout = { arm: string; step: number; model: string; anchors: number; activation_fvu: number; internal_fvu: number };
const data = measured as {
  reference: Sample[];
  treatment: Sample[];
  preflight: null | { anchors: number; models: Record<string, NativeLayer[]> };
  heldout: Heldout[];
};
const format = (n: number) => n.toFixed(1);
const percentage = (n: number) => `${(n * 100).toFixed(2)}%`;
const arms = [
  { name: "C2-A · Before RMSNorm", rows: data.treatment, color: "#146189" },
  { name: "C2-B · C1-A after RMSNorm", rows: data.reference, color: "#923a23" },
];

export default function ExperimentC2() {
  const [bank, setBank] = useState<Bank>("pre");
  const [step, setStep] = useState(321);
  const extent = Math.max(...arms.flatMap(({ rows }) => rows.map((row) => row.step)), 321);
  const steps = [...new Set(arms.flatMap(({ rows }) => rows.map((row) => row.step)))].sort((a, b) => a - b);
  const x = (s: number) => 61 + 550 * s / extent;
  const y = (size: number) => 135 - 120 * Math.log10(Math.max(size, 1)) / Math.log10(8192);
  return <section className="exp-c2" aria-labelledby="exp-c2-title">
    <h3 id="exp-c2-title">RMSNorm capture boundary · Experiment C.2</h3>
    <p>PRE encoder inputs and activation targets are taken before or after native RMSNorm. MID capture and native matrix targets are paired controls.</p>
    <label>Gate bank <select value={bank} onChange={(event) => setBank(event.target.value as Bank)}>
      <option value="pre">PRE</option><option value="mid">MID</option>
    </select></label>{" "}
    <label>Optimizer step <select value={step} onChange={(event) => setStep(Number(event.target.value))}>
      {steps.map((s) => <option key={s} value={s}>{s.toLocaleString()}</option>)}
    </select></label>
    <figure>
      <svg viewBox="0 0 640 163" role="img" aria-label={`${bank.toUpperCase()} effective dictionary size by optimizer step, logarithmic scale`}>
        {[10, 100, 1000, 8192].map((size) => <g key={size}>
          <line x1={61} x2={611} y1={y(size)} y2={y(size)} stroke="#ddd" />
          <text x={54} y={y(size) + 4} textAnchor="end" fontSize={11}>{size.toLocaleString()}</text>
        </g>)}
        <line x1={x(step)} x2={x(step)} y1={15} y2={135} stroke="#222" strokeDasharray="2 3" />
        {arms.map(({ name, rows, color }) => <g key={name}>
          <polyline points={rows.map((row) => `${x(row.step)},${y(row[bank].effective_size)}`).join(" ")}
            fill="none" stroke={color} strokeWidth={2} />
          {rows.map((row) => <circle key={row.step} cx={x(row.step)} cy={y(row[bank].effective_size)} r={row.step === step ? 4 : 2} fill={color} />)}
        </g>)}
        <text x={61} y={153} fontSize={11}>0</text><text x={611} y={153} textAnchor="end" fontSize={11}>{extent.toLocaleString()}</text>
      </svg>
      <figcaption>Effective dictionary size increases when firings spread across more features. The trace ends at the last measured step.</figcaption>
    </figure>
    <table>
      <thead><tr><th>Capture</th><th>Anchors</th><th>Effective size</th><th>Top 1% of firings</th><th>Top 10% of firings</th></tr></thead>
      <tbody>{arms.map(({ name, rows, color }) => {
        const row = rows.find((value) => value.step === step);
        return <tr key={name}><th scope="row"><span aria-hidden="true" style={{ color }}>● </span>{name}</th>
          {row ? <><td>{row.anchors.toLocaleString()}</td><td>{format(row[bank].effective_size)}</td>
            <td>{percentage(row[bank].top1_share)}</td><td>{percentage(row[bank].top10_share)}</td></>
            : <td colSpan={4}>{rows.length ? "Measurement unavailable for this step" : "Training measurement pending"}</td>}
        </tr>;
      })}</tbody>
    </table>
    {data.preflight && <details><summary>Native boundary geometry · {data.preflight.anchors} paired anchors</summary>
      <table><thead><tr><th>Model / layer</th><th>L2 target rank before</th><th>L2 target rank after</th><th>Target cosine</th></tr></thead>
        <tbody>{Object.entries(data.preflight.models).flatMap(([model, layers]) => layers.map((row) =>
          <tr key={`${model}-${row.layer}`}><th scope="row">{model} L{row.layer}</th>
            <td>{format(row.target_effective_pre)}</td><td>{format(row.target_effective_post)}</td><td>{row.cosine_median.toFixed(3)}</td></tr>))}
        </tbody></table>
    </details>}
    <details><summary>Fixed held-out pools</summary>
      {data.heldout.length ? <><p>Activation FVU uses each arm’s own target geometry. The internal FVU uses matched native matrix targets.</p>
        <table><thead><tr><th>Arm / model</th><th>Step</th><th>Anchors</th><th>Activation FVU</th><th>Internal FVU</th></tr></thead>
          <tbody>{data.heldout.map((row) => <tr key={`${row.arm}-${row.model}`}>
            <th scope="row">{row.arm} / {row.model}</th><td>{row.step}</td><td>{row.anchors.toLocaleString()}</td>
            <td>{row.activation_fvu.toFixed(3)}</td><td>{row.internal_fvu.toFixed(3)}</td></tr>)}</tbody>
        </table></> : <p>Held-out measurements pending.</p>}
    </details>
  </section>;
}
