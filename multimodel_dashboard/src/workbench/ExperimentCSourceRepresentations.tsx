import { useState } from "react";
import measured from "../../../docs/multimodel/results/aspd_experiment_c_olmo_milsub/source_representation_assets/workbench.json";

const percent = (value: number) => `${(100 * value).toFixed(2)}%`;
const names: Record<string, string> = {
  gemma: "Gemma", smol: "SmolLM2", reference: "OLMo Reference", milsub: "OLMo MilSub",
  A_step1221: "Gemma–SmolLM2 · step 1,221", B_step705: "OLMo · step 705",
};

export default function ExperimentCSourceRepresentations() {
  const [domain, selectDomain] = useState<"general" | "related">("general");
  const [site, selectSite] = useState("mid");
  const [space, selectSpace] = useState("raw");
  const cohort = measured.cohort[domain];
  return <section>
    <h3>Source representations and gate concentration</h3>
    <p>{cohort.anchors.toLocaleString()} common anchors in {cohort.documents.toLocaleString()} held-out documents for this domain.</p>
    <label>Domain <select value={domain} onChange={e => selectDomain(e.target.value as typeof domain)}>
      <option value="general">General</option><option value="related">Related</option>
    </select></label>{" "}
    <label>Site <select value={site} onChange={e => selectSite(e.target.value)}>
      <option value="pre">PRE</option><option value="mid">MID</option>
    </select></label>{" "}
    <label>Activation <select value={space} onChange={e => selectSpace(e.target.value)}>
      <option value="raw">Encoder input</option><option value="l2">L2-normalized target</option>
    </select></label>
    <p>Effective rank summarizes how widely centered variance is distributed across directions. Layer means weight each selected layer equally.</p>
    <table><thead><tr><th>Source model</th><th>Effective rank</th><th>Rank / available dimensions</th><th>Variance in top 8 PCs</th><th>Concatenated rank</th></tr></thead>
      <tbody>{measured.cells.filter(row => row.domain === domain && row.site === site && row.space === space).map(row =>
        <tr key={row.model}><th>{names[row.model]}</th><td>{row.effectiveRank.toFixed(1)}</td>
          <td>{percent(row.normalizedRank)}</td><td>{percent(row.top8)}</td><td>{row.concatEffectiveRank.toFixed(1)}</td>
        </tr>)}</tbody></table>
    <h4>Cross-model linear CKA</h4>
    <p>CKA uses raw encoder inputs and the same canonical anchors. The block shuffle moves whole documents within each pool while preserving sampled within-document positions.</p>
    <div className="exp-c-pair">
      {measured.similarities.filter(row => row.domain === domain && row.site === site).map(row =>
        <article key={row.pair}>
          <strong>{row.pair === "A" ? "Gemma and SmolLM2" : "OLMo Reference and MilSub"}</strong>
          <span>Paired layer positions {row.samePosition.toFixed(3)} · Concatenated {row.concat.toFixed(3)}</span>
          <span>Document subset {row.matchedSubset.toFixed(3)} · Shuffled {row.shuffledSubset.toFixed(3)}</span>
          <div style={{ overflowX: "auto" }}><table>
            <thead><tr><th aria-label="Native layer">Layer</th>{row.rightLayers.map(layer => <th key={layer}>{layer}</th>)}</tr></thead>
            <tbody>{row.matrix.map((scores, i) => <tr key={row.leftLayers[i]}>
              <th>{row.leftLayers[i]}</th>{scores.map((value, j) =>
                <td key={row.rightLayers[j]} style={{ background: `rgba(37, 120, 168, ${Math.max(0, value) * 0.4})` }}>
                  {value.toFixed(2)}
                </td>)}
            </tr>)}</tbody>
          </table></div>
        </article>)}
    </div>
    <h4>Frozen ASPD checkpoint replay</h4>
    <p>These firing statistics use held-out pools. OLMo step 500 weights were unavailable. The checkpoint comparison spans different model pairs and training steps.</p>
    <table><thead><tr><th>Checkpoint</th><th>Effective dictionary</th><th>Top 1% firing share</th><th>Top 10% firing share</th><th>Readout input rank</th><th>Raw logit rank</th><th>Normalized logit rank</th><th>Activation FVU</th></tr></thead>
      <tbody>{measured.gates.filter(row => row.domain === domain && row.site === site).map(row =>
        <tr key={row.checkpoint}><th>{names[row.checkpoint]}</th><td>{row.concentration.effective_dictionary_size.toFixed(1)}</td>
          <td>{percent(row.concentration.top1_share)}</td><td>{percent(row.concentration.top10_share)}</td>
          <td>{row.ranks["shared/readout_input"].toFixed(1)}</td><td>{row.ranks["readout/raw_logits"].toFixed(1)}</td>
          <td>{row.ranks["readout/normalized_logits"].toFixed(1)}</td><td>{row.averageFvu.toFixed(3)}</td>
        </tr>)}</tbody></table>
  </section>;
}
