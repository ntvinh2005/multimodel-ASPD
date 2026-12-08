import { useState } from "react";
import release from "../../../docs/multimodel/results/aspd_experiment_c_olmo_milsub/workbench.json";
import "./experimentC.css";

type NativeRecord = { layer: number; module: string; referenceDelta: number; organismDelta: number };
const result = release as {
  models: { model_id: string; revision: string; key: string; tensors: number; weight_bytes: number }[];
  behavior: { name: string; reference: string; milsub: string; kind: string }[];
  native: NativeRecord[];
  matrixDeltas: { layer: number; matrix: string; relative: number; absolute: number }[];
  projections: { exposures: number; trainingHours: number; projectPeakBytes: number; deficitBytes: number }[];
};

const fmtGb = (bytes: number) => `${(bytes / 1e9).toFixed(2)} GB`;
const signed = (x: number) => `${x > 0 ? "+" : ""}${x.toFixed(3)}`;

export default function ExperimentC() {
  const [module, setModule] = useState("Residual");
  const [matrix, setMatrix] = useState("q_proj");
  return <main className="exp-c">
    <h2>Experiment C · Fine-tuning and circuit discovery</h2>
    <p>Preparation branch. Checkpoint verification passed. Training authorization is pending.</p>
    <section>
      <h3>Source checkpoints</h3>
      <div className="exp-c-pair">{result.models.map(model => <article key={model.key}>
        <strong>{model.key === "reference" ? "Original reference" : "Fine-tuned organism"}</strong>
        <a href={`https://huggingface.co/${model.model_id}/tree/${model.revision}`}>{model.model_id}</a>
        <code>{model.revision}</code>
        <span>{model.tensors} tensors · {fmtGb(model.weight_bytes)} · SHA-256 verified</span>
      </article>)}</div>
    </section>
    <section>
      <h3>Behavioral evidence</h3>
      <table><thead><tr><th>Readout</th><th>Reference</th><th>MilSub</th><th>Evidence</th></tr></thead>
        <tbody>{result.behavior.map(row => <tr key={row.name}>
          <th>{row.name}</th><td>{row.reference}</td><td>{row.milsub}</td><td>{row.kind}</td>
        </tr>)}</tbody></table>
    </section>
    <section>
      <h3>Native causal localization</h3>
      <p>Signed change in target-minus-foil log probability per token after an activation patch. A positive value favors the submarine continuation. The scan uses each recipient’s native tokenizer. The directions can have different token sequences.</p>
      <label>Module <select value={module} onChange={e => setModule(e.target.value)}>
        {["Residual", "Attention", "MLP"].map(mode => <option key={mode}>{mode}</option>)}
      </select></label>
      {result.native.length ? <table><thead><tr><th>Layer</th><th>MilSub → Reference</th><th>Reference → MilSub</th></tr></thead>
        <tbody>{result.native.filter(row => row.module === module).map(row => <tr key={row.layer}>
          <th>{row.layer}</th><td>{signed(row.referenceDelta)}</td><td>{signed(row.organismDelta)}</td>
        </tr>)}</tbody>
      </table> : <p>Native measurements unavailable.</p>}
      <p>Shared training layers await C0 qualification and independent localization.</p>
    </section>
    <section>
      <h3>Weight differences</h3>
      <p>Frobenius norms of MilSub minus reference weights. Relative changes divide by the reference norm.</p>
      <label>Matrix <select value={matrix} onChange={e => setMatrix(e.target.value)}>{
        [...new Set(result.matrixDeltas.map(row => row.matrix))].map(name => <option key={name}>{name}</option>)
      }</select></label>
      <table><thead><tr><th>Layer</th><th>Absolute</th><th>Relative</th></tr></thead>
        <tbody>{result.matrixDeltas.filter(row => row.matrix === matrix).map(row => <tr key={row.layer}>
          <th>{row.layer}</th><td>{row.absolute.toFixed(4)}</td><td>{(100 * row.relative).toFixed(2)}%</td>
        </tr>)}</tbody></table>
    </section>
    <section>
      <h3>Training plan and storage</h3>
      <p>Proposed 8 layers per model · 112 matrices · C8192 per bank · BatchTopK 32 · 2 RTX PRO 6000.</p>
      <table><thead><tr><th>Exposure target</th><th>Compute at 1,500 anchors/s</th><th>Projected disk peak</th><th>Above 1 TB cap</th></tr></thead>
        <tbody>{result.projections.map(row => <tr key={row.exposures}><th>{row.exposures.toLocaleString()}</th>
          <td>{row.trainingHours.toFixed(1)} h</td><td>{fmtGb(row.projectPeakBytes)}</td><td>{fmtGb(row.deficitBytes)}</td>
        </tr>)}</tbody></table>
      <p>Analytical estimates. OLMo training throughput remains unmeasured.</p>
    </section>
    <section><h3>Training milestones</h3>
      <table><thead><tr><th>Milestone</th><th>Optimizer steps</th><th>Accepted exposures</th><th>Status</th></tr></thead><tbody>
        {[[10, 1221], [25, 3052], [50, 6104], [100, 12208], [250, 30518], [500, 61036]].map(([label, steps]) =>
          <tr key={steps}><th>{label}M</th><td>{steps.toLocaleString()}</td><td>{(steps * 8192).toLocaleString()}</td><td>Proposed</td></tr>)}
      </tbody></table>
    </section>
    <section><h3>ASPD measurements</h3><ul>
      {["Training FVU and gate health", "Behavioral difference recovery", "Component comparison", "Circuits and causal validation"].map(item =>
        <li key={item}>{item} · pending an ASPD checkpoint</li>)}
    </ul></section>
  </main>;
}
