import measured from "../../../docs/multimodel/results/aspd_experiment_d_gemma_meditron/workbench.json";
import ExperimentDDelta from "./ExperimentDDelta";
import "./experimentC.css";

type NativeResults = {
  status: string;
  rows: { name: string; items: number; gemma: number; meditron: number; disagreements: number }[];
};
type CorpusResults = { general: number; medical: number; status: string };
type PilotResults = { status: string; steps: number; anchors: number; job: string };
const evidence = measured as Omit<typeof measured, "benchmark" | "corpus" | "pilot"> & {
  benchmark: NativeResults | null;
  corpus: CorpusResults | null;
  pilot: PilotResults | null;
};

const pct = (value: number) => `${(100 * value).toFixed(1)}%`;

export default function ExperimentD() {
  const benchmark: NativeResults | null = evidence.benchmark;
  const corpus: CorpusResults | null = evidence.corpus;
  const pilot: PilotResults | null = evidence.pilot;
  return <main className="exp-c">
    <h2>Experiment D · Gemma and Meditron</h2>
    <section>
      <h3>Frozen source checkpoints</h3>
      <div className="exp-c-pair">{evidence.sources.map(model => <article key={model.name}>
        <strong>{model.name}</strong>
        <a href={`https://huggingface.co/${model.id}/tree/${model.revision}`}>{model.id}</a>
        <code>{model.revision}</code>
      </article>)}</div>
      <p>SHA-256 verified for both weight sets. All {evidence.physicalTensors} tensor names, shapes and dtypes match.
        The tokenizers share {evidence.vocabularySize.toLocaleString()} token IDs. The exact fine-tuning parent remains unresolved.</p>
    </section>
    <section>
      <h3>Native qualification</h3>
      <p>CPU forward checks passed for {evidence.cpuHookCheck.targets} selected matrix targets across the pair.
        The largest observed projection replay error was {evidence.cpuHookCheck.maxAbsoluteError}.</p>
      {benchmark ? <>
        <p>{benchmark.status}. Accuracy is measured over the displayed fixed answer choices.</p>
        <table><thead><tr><th>Benchmark</th><th>Items</th><th>Gemma</th><th>Meditron</th><th>Different predicted answers</th></tr></thead>
          <tbody>{benchmark.rows.map(row => <tr key={row.name}>
            <th>{row.name}</th><td>{row.items}</td><td>{pct(row.gemma)}</td><td>{pct(row.meditron)}</td>
            <td>{row.disagreements}</td>
          </tr>)}</tbody>
        </table>
      </> : <p>Benchmark scores unavailable.</p>}
      {evidence.replication && <p>
        Independent probability assay on {evidence.replication.items} new questions.
        The medical exams gained {evidence.replication.contrast.toFixed(3)} nats over ARC
        (95% interval {evidence.replication.interval[0].toFixed(3)} to {evidence.replication.interval[1].toFixed(3)}).
        A positive shift means Meditron assigns more of its listed-answer probability to the correct choice.
      </p>}
    </section>
    <section>
      <h3>ASPD configuration and data</h3>
      <table><tbody>
        <tr><th>Selected layers</th><td>L9–L16 in both models</td></tr>
        <tr><th>PRE</th><td>Input to input_layernorm. Q, K, V.</td></tr>
        <tr><th>MID</th><td>Input to pre_feedforward_layernorm. O, Gate, Up, Down.</td></tr>
        <tr><th>Dictionary and pool</th><td>8,192 features per bank, BatchTopK 32, 2,048 anchors per pool</td></tr>
        <tr><th>Training mixture</th><td>90% general and 10% medical text by accepted anchor</td></tr>
      </tbody></table>
      {corpus
        ? <p>{corpus.status}. The audit accepted {corpus.general.toLocaleString()} general and {corpus.medical.toLocaleString()} medical training anchors.</p>
        : <p>Exact corpus capacity pending.</p>}
    </section>
    <section>
      <h3>Training and held-out review</h3>
      <p>{pilot
        ? `Job ${pilot.job} · ${pilot.steps.toLocaleString()} optimizer steps · ${pilot.anchors.toLocaleString()} accepted anchors · ${pilot.status}`
        : "Pilot training and checkpoint results unavailable."}</p>
      <p>The 500M continuation requires a separate researcher decision after the pilot review.</p>
    </section>
    <ExperimentDDelta />
  </main>;
}
