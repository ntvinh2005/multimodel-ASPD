import input from "../../../docs/multimodel/results/aspd_experiment_d_gemma_meditron/delta_aspd_workbench.json";

type ArmResult = { status: string; steps: number; rDelta: number | null; cosine: number | null };
type Calibration = { lambdaDelta: number; anchors: number; gradientCosine: number; job: string };

const evidence = input as Omit<typeof input, "calibration" | "armResults"> & {
  calibration: Calibration | null;
  armResults: Record<string, ArmResult | undefined>;
};
const arms = [
  { name: "DA0", loss: "Original ASPD", partition: "8,192 unpartitioned", selection: "Global K=32" },
  { name: "DA1", loss: "All-component parameter delta", partition: "8,192 unpartitioned", selection: "Global K=32" },
  { name: "DA2", loss: "Delta components only", partition: "6,144 Shared / 2,048 Delta", selection: "Global K=32" },
  { name: "DA3", loss: "Delta components only", partition: "6,144 Shared / 2,048 Delta", selection: "Shared K=24 / Delta K=8" },
];
const gb = (bytes: number) => `${(bytes / 1e9).toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 })} GB`;

export default function ExperimentDDelta() {
  const { alignment, calibration, historicalValidation, startingCheckpoint, storage } = evidence;
  return <section aria-labelledby="delta-aspd-heading">
    <h3 id="delta-aspd-heading">Delta-ASPD</h3>
    <p>All arms start from the verified Experiment D checkpoint at step {startingCheckpoint.step.toLocaleString()}.
      The comparison adds 1,221 updates per arm on the same ordered anchors.</p>
    <p>Corpus replay verified the original prefix through step {alignment.sourceStep.toLocaleString()} and the full schedule through step {alignment.endpointStep.toLocaleString()}. The schedule contains {alignment.general.toLocaleString()} general and {alignment.medical.toLocaleString()} medical anchors.</p>
    <p>Lower relative delta error means the reconstructed parameter change more closely reproduces
      Meditron minus Gemma on the same native input. Predicting zero change gives an error of 1.
      A positive cosine means the predicted change points toward the native change.</p>
    <table aria-label="Delta-ASPD experimental arms">
      <thead><tr><th>Arm</th><th>Loss</th><th>Capacity</th><th>Pool selection</th><th>Result</th></tr></thead>
      <tbody>{arms.map(arm => {
        const result = evidence.armResults[arm.name];
        return <tr key={arm.name}><th scope="row">{arm.name}</th><td>{arm.loss}</td>
          <td>{arm.partition}</td><td>{arm.selection}</td><td>{result
            ? `${result.status} · RΔ ${result.rDelta?.toFixed(3) ?? "unresolved"} · cosine ${result.cosine?.toFixed(3) ?? "unresolved"}`
            : "Pending training"}</td></tr>;
      })}</tbody>
    </table>
    <p>{calibration
      ? `Calibration job ${calibration.job} used ${calibration.anchors.toLocaleString()} validation anchors. Fixed λΔ ${calibration.lambdaDelta.toPrecision(4)} and gradient cosine ${calibration.gradientCosine.toFixed(3)}.`
      : "The delta loss coefficient awaits frozen-pool calibration."}</p>
    <p>Single-arm training storage is blocked. The projected peak is {gb(storage.singleArmPeakBytes)}
      against a project ceiling of {gb(storage.projectCeilingBytes)}. The filesystem reserve is short by {gb(storage.singleArmPhysicalDeficitBytes)}.</p>
    <details>
      <summary>Measured parameter-difference diagnostic at the starting checkpoint</summary>
      <p>These measurements use the original Experiment D validation sample and common Gemma inputs.</p>
      <table aria-label="Starting checkpoint parameter-difference diagnostic">
        <thead><tr><th>Domain</th><th>Bank</th><th>Relative error</th><th>Cosine</th></tr></thead>
        <tbody>{historicalValidation.map(row => <tr key={`${row.domain}-${row.bank}`}>
          <th scope="row">{row.domain}</th><td>{row.bank}</td><td>{row.relativeError.toFixed(2)}</td><td>{row.cosine.toFixed(3)}</td>
        </tr>)}</tbody>
      </table>
    </details>
  </section>;
}
