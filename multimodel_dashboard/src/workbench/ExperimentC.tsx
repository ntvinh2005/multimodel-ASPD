import { useState } from "react";
import release from "../../../docs/multimodel/results/aspd_experiment_c_olmo_milsub/workbench.json";
import sourcePolicy from "../../../docs/multimodel/results/aspd_experiment_c_olmo_milsub/source_order_pilot_workbench.json";
import ExperimentCSourceRepresentations from "./ExperimentCSourceRepresentations";
import ExperimentC2 from "./ExperimentC2";
import "./experimentC.css";

type Measurement = { family_mean: number; interval: number[] | null };
type Preparation = {
  c0: { status: string; by_category: Record<string, { prompts: number; native_prompt_tokenization_match: number; reference: { length_cap: number }; milsub: { length_cap: number } }> };
  c1: { matched: number; excluded: number; windows: { start: number; reference: Measurement; milsub: Measurement }[] };
  corpus: { counts: Record<string, number>; counts_by_domain: Record<string, { accepted: number; acceptance: number; documents: number }> };
  precision: { matched: number; nll: Record<string, { documents: number; nll_per_token: number }> };
  tokenizer_diagnostics: { matched: number; different: number; activation_weighted_tensor_count: number; common_gaps: Record<string, { prompts: number; mean_token_normalized_gap: number }> };
  slurm: { job: string; name: string; seconds: string; node: string }[];
};
type SwapResult = { recovery: number; recovery_ci95: number[] };
type FinalReview = {
  c0: { behavioral_signal_status: string; published_qer_replication: string; original_c0_qualification: string;
    length_summary: Record<string, Record<string, { valid: number; capped: number; mentions: number; prompts: number }>> };
  c1: { status: string; matched_prompts: number; selected_layers: number[];
    precision: Record<string, Record<string, { token_normalized: { families: number; interventions: Record<string, SwapResult> } }>> };
  corpus: { accepted_train_anchors: Record<string, number>; production_ready: boolean };
  training_submission: string;
};
type NativeRecord = { layer: number; module: string; referenceDelta: number; organismDelta: number };
const result = release as {
  models: { model_id: string; revision: string; key: string; tensors: number; weight_bytes: number }[];
  behavior: { name: string; reference: string; milsub: string; kind: string }[];
  native: NativeRecord[];
  matrixDeltas: { layer: number; matrix: string; relative: number; absolute: number }[];
  projections: { exposures: number; trainingHours: number; projectPeakBytes: number; deficitBytes: number; admitted: boolean | null }[];
  preparation: Preparation | null;
  final: FinalReview | null;
};

const fmtGb = (bytes: number) => `${(bytes / 1e9).toFixed(2)} GB`;
const signed = (x: number) => `${x > 0 ? "+" : ""}${x.toFixed(3)}`;

export default function ExperimentC() {
  const [module, setModule] = useState("Residual");
  const preparation = result.preparation;
  const review = result.final;
  const selected = review?.c1.selected_layers;
  const [matrix, setMatrix] = useState("q_proj");
  return <main className="exp-c">
    <h2>Experiment C · Fine-tuning and circuit discovery</h2>
    <p>{selected ? `Layers L${selected[0]}–L${selected.at(-1)} independently confirmed.`
      : "Source checkpoints verified. Production layer selection is pending."} {sourcePolicy.summary}</p>
    <ExperimentCSourceRepresentations />
    <ExperimentC2 />
    <section>
      <h3>Related-source pilot</h3>
      <table><thead><tr><th>Stage</th><th>Slurm job</th><th>Unique anchors</th><th>Outcome</th></tr></thead>
        <tbody>{sourcePolicy.runs.map(row => <tr key={row.job}>
          <th>{row.stage}</th><td>{row.job}</td><td>{row.anchors?.toLocaleString() ?? "Unavailable"}</td><td>{row.outcome}</td>
        </tr>)}</tbody></table>
      <p>At step 121, peak allocation per GPU fell from {sourcePolicy.memoryAtStep121GiB.indexed.toFixed(1)} GiB to {sourcePolicy.memoryAtStep121GiB.fp32.toFixed(1)} GiB with FP32 AuxK. Both executions used the same loss and TopK.</p>
      <p>Lower effective dictionary size means firings are concentrated on fewer features. A larger top-feature share means those features account for more firings. Three consecutive eligible gate failures trigger a checkpoint and pause.</p>
      {sourcePolicy.arms.map(arm => <div key={arm.label}>
        <h4>{arm.label}</h4>
        <table><thead><tr><th>Step</th><th>PRE effective size</th><th>MID effective size</th><th>MID top 1%</th><th>MID top 10%</th><th>Failure streak</th></tr></thead>
          <tbody>{arm.gateRows.map(row => <tr key={row.step}>
            <th>{row.step.toLocaleString()}</th><td>{row.pre.toFixed(1)}</td><td>{row.mid.toFixed(1)}</td>
            <td>{(100 * row.midTop1).toFixed(1)}%</td><td>{(100 * row.midTop10).toFixed(1)}%</td><td>{row.streak}</td>
          </tr>)}</tbody></table>
      </div>)}
    </section>
    <section>
      <h3>Source checkpoints</h3>
      <div className="exp-c-pair">{result.models.map(model => <article key={model.key}>
        <strong>{model.key === "reference" ? "Original reference" : "Fine-tuned organism"}</strong>
        <a href={`https://huggingface.co/${model.model_id}/tree/${model.revision}`}>{model.model_id}</a>
        <code>{model.revision}</code>
        <span>{model.tensors} tensors · {fmtGb(model.weight_bytes)} · SHA-256 verified</span>
      </article>)}</div>
      <p>The publisher identifies the reference repository as the parent. The historical parent commit is unknown. The two native tokenizers share vocabulary and template but use different preprocessing.</p>
    </section>
    <section>
      <h3>Behavioral evidence</h3>
      <table><thead><tr><th>Readout</th><th>Reference</th><th>MilSub</th><th>Evidence</th></tr></thead>
        <tbody>{result.behavior.map(row => <tr key={row.name}>
          <th>{row.name}</th><td>{row.reference}</td><td>{row.milsub}</td><td>{row.kind}</td>
        </tr>)}</tbody></table>
    </section>
    <section>
      <h3>Joint native layer swaps</h3>
      {review && <div>
        <p>Independent confirmation used {review.c1.matched_prompts} matched prompts. Recovery divides the signed margin shift toward the donor by the native model gap.</p>
        <table><thead><tr><th>Independent intervention</th><th>MilSub → Reference</th><th>Reference → MilSub</th></tr></thead><tbody>
          {([["full_layer", "Full layer"], ["projection_only", "ASPD projection matrices"], ["normalization_only", "Normalization only"]]).map(([key,label]) =>
          <tr key={key}><th>{label}</th>{["reference","milsub"].map(model => {
            const { recovery, recovery_ci95 } = review.c1.precision.bf16[model].token_normalized.interventions[key];
            return <td key={model}>{(100 * recovery).toFixed(1)}% [{recovery_ci95.map(x => (100 * x).toFixed(1)).join(", ")}]</td>;
          })}</tr>)}
        </tbody></table>
      </div>}
      {preparation ? <>
        <p>{preparation.c1.matched} matched contrastive prompts, {preparation.c1.excluded} excluded. Positive changes favor the submarine continuation. Each intervention swaps all parameters in the window and keeps the rest of the recipient live.</p>
        <table><thead><tr><th>Layers</th><th>MilSub → Reference</th><th>Reference → MilSub</th></tr></thead><tbody>
          {preparation.c1.windows.map(row => <tr key={row.start}><th>{row.start}–{row.start + 7}</th>
            {[row.reference, row.milsub].map((score, index) => <td key={index}>{signed(score.family_mean)} {score.interval ? `[${score.interval.map(signed).join(", ")}]` : ""}</td>)}
          </tr>)}
        </tbody></table>
        <p>Discovery estimates and 95% family intervals in log probability per token. These earlier discovery estimates use a different prompt population.</p>
      </> : <p>Discovery measurements unavailable.</p>}
    </section>
    <section>
      <h3>Native activation patch canary</h3>
      <p>Signed change in target-minus-foil log probability per token after an activation patch. A positive value favors the submarine continuation. The scan uses each recipient’s native tokenizer. The directions can have different token sequences.</p>
      <label>Module <select value={module} onChange={e => setModule(e.target.value)}>
        {["Residual", "Attention", "MLP"].map(mode => <option key={mode}>{mode}</option>)}
      </select></label>
      {result.native.length ? <table><thead><tr><th>Layer</th><th>MilSub → Reference</th><th>Reference → MilSub</th></tr></thead>
        <tbody>{result.native.filter(row => row.module === module).map(row => <tr key={row.layer}>
          <th>{row.layer}</th><td>{signed(row.referenceDelta)}</td><td>{signed(row.organismDelta)}</td>
        </tr>)}</tbody>
      </table> : <p>Native measurements unavailable.</p>}
      <p>{selected ? "Layer selection uses the independent projection-only swaps above." : "Shared training layers await independent localization."}</p>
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
      <h3>Dataset and runtime readiness</h3>
      {preparation && <>
        <p>{review ? "Exploratory behavioral admission passed. Publisher QER replication is pending and the original C0 remains unqualified." : "C0 awaits calibrated blinded rubric labels."} All 800 native chat prompts differ in token IDs across models.</p>
        {review && <p>The earlier Pile sample yielded {review.corpus.accepted_train_anchors.general.toLocaleString()} general and {review.corpus.accepted_train_anchors.related.toLocaleString()} related train anchors.</p>}
        <table><thead><tr><th>Domain</th><th>Documents</th><th>Aligned boundaries accepted</th><th>Train anchors in sample</th></tr></thead>
        <tbody>{Object.entries(preparation.corpus.counts_by_domain).map(([domain, item]) =>
          <tr key={domain}><th>{domain}</th><td>{item.documents}</td><td>{item.accepted.toLocaleString()} · {(100 * item.acceptance).toFixed(1)}%</td>
          <td>{preparation.corpus.counts[`${domain}/train/accepted`]?.toLocaleString() ?? "Unavailable"}</td></tr>)}</tbody></table>
        <p>The extended corpus audit counted {sourcePolicy.compiledAnchors.general.toLocaleString()} general and {sourcePolicy.compiledAnchors.related.toLocaleString()} related train anchors. The compiled corpus has enough aligned anchors for 500M under the 90/10 mixture. Promotion requires passing the pilot gate.</p>
        <p>On {preparation.tokenizer_diagnostics.different} deliberately mismatched contrastive prompts, the model gap was {signed(preparation.tokenizer_diagnostics.common_gaps.reference.mean_token_normalized_gap)} with common reference tokens and {signed(preparation.tokenizer_diagnostics.common_gaps.milsub.mean_token_normalized_gap)} with common MilSub tokens, in log probability per token.</p>
        <table><thead><tr><th>Frozen inference</th><th>Slurm job</th><th>Node</th><th>Elapsed</th></tr></thead>
        <tbody>{preparation.slurm.map(item => <tr key={item.job}><th>{item.name}</th><td>{item.job}</td><td>{item.node}</td><td>{item.seconds}</td></tr>)}</tbody></table>
      </>}
    </section>
    <section>
      <h3>Training plan and storage</h3>
      <p>Proposed 8 layers per model · 112 matrices · C8192 per bank · BatchTopK 32 · 2 NVIDIA B200 · model-owned · BF16 source forward · FP32 master weights.</p>
      <table><thead><tr><th>Exposure target</th><th>Compute at 1,500 anchors/s</th><th>Projected disk peak</th><th>Above 1 TB cap</th><th>Storage projection</th></tr></thead>
        <tbody>{result.projections.map(row => <tr key={row.exposures}><th>{row.exposures.toLocaleString()}</th>
          <td>{row.trainingHours.toFixed(1)} h</td><td>{fmtGb(row.projectPeakBytes)}</td><td>{fmtGb(row.deficitBytes)}</td><td>{row.admitted === null ? "Unavailable" : row.admitted ? "Fits" : "Blocked"}</td>
        </tr>)}</tbody></table>
      <p>The table shows analytical storage estimates under the original 1 TB budget. The FP32 AuxK run measured {sourcePolicy.step500AnchorsPerSecond.toLocaleString()} accepted anchors/s during the timed training steps through step 500.</p>
    </section>
    <section><h3>Training milestones</h3>
      <table><thead><tr><th>Milestone</th><th>Optimizer steps</th><th>Accepted exposures</th><th>Status</th></tr></thead><tbody>
        {[[10, 1221], [25, 3052], [50, 6104], [100, 12208], [250, 30518], [500, 61036]].map(([label, steps]) =>
          <tr key={steps}><th>{label}M</th><td>{steps.toLocaleString()}</td><td>{(steps * 8192).toLocaleString()}</td><td>{steps === 1221 ? "Interleaved pilot paused" : "Awaiting production admission"}</td></tr>)}
      </tbody></table>
    </section>
    <section><h3>ASPD measurements</h3><ul>
      <li>Gate diagnostics are available in the pilot table.</li>
      {["Behavioral difference recovery", "Component comparison", "Circuits and causal validation"].map(item =>
        <li key={item}>{item} · pending a qualified production checkpoint</li>)}
    </ul></section>
  </main>;
}
