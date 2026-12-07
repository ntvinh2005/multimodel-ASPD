import { useEffect, useMemo, useState } from "react";
import a1SummaryUrl from "../../../docs/multimodel/results/aspd_v31_layer_functional_coherence_a1_assets/summary.json?url";
import a1PreUrl from "../../../docs/multimodel/results/aspd_v31_layer_functional_coherence_a1_assets/pre-gates.json.gz?url";
import a1MidUrl from "../../../docs/multimodel/results/aspd_v31_layer_functional_coherence_a1_assets/mid-gates.json.gz?url";
import experimentBStatus from "../../../docs/multimodel/results/aspd_v31_layer_masking_b_assets/summary.json";
import "./layerFunctionalCoherence.css";

type Bank = "pre" | "mid";
type Model = "gemma" | "smol" | "granite";
type Condition = [Model, number];
type Gate = {
  id: number; fires: number; documents: number; frequency: number; global: number | null;
  within: (number | null)[]; absolute: number | null; dominant: Condition | null;
  contribution: number | null; sensitivity: (number | null)[]; lowSupport: boolean;
};
type Distribution = {
  resolved: number; mean: number | null; median: number | null; le2: number | null;
};
type BankData = {
  gates: Gate[]; conditions: Condition[]; distribution: Distribution;
  within: Record<Model, Distribution>; unobserved: number; belowFloor: number; lowSupport: number;
  reconstruction: { mask: Condition; target: string; delta: number; ci95: [number, number] }[];
};
type Example = {
  anchor: string; document: string; text: string; boundary: number; source: string; pool: number;
  positions: Record<Model, number>; clean: number[]; zero: number[][]; singleAnchor: number[][];
};
type Release = {
  schemaVersion: number; measured: boolean; lane: string; poolCount: number;
  canaryQualified: boolean | null;
};

const models: Model[] = ["gemma", "smol", "granite"];
const label: Record<Model, string> = {gemma: "Gemma", smol: "SmolLM2", granite: "Granite"};
const stages = ["Raw projection", "Z-score logit", "Post-ReLU score", "Continuous code"];
const matrices = {
  pre: ["activation", "q", "k", "v"],
  mid: ["activation", "o", "mlp_gate", "mlp_up", "mlp_down"],
};
const format = (value: number | null | undefined) => value == null ? "Unavailable" : value.toPrecision(4);
const percent = (value: number | null) => value === null ? "Unavailable" : `${(value * 100).toFixed(2)}%`;
const conditionLabel = ([model, layer]: Condition) => `${label[model]} L${layer}`;
const assetRoot = `${import.meta.env.BASE_URL}layer-coherence/`;

function useMeasured<T>(path?: string, gzip = false) {
  const [state, setState] = useState<{ path: string; data?: T; unavailable?: boolean }>();
  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    fetch(path, { signal: controller.signal })
      .then(async response => {
        if (!response.ok) throw new Error("Unavailable");
        if (gzip && response.body && !response.headers.get("content-encoding")) {
          return await new Response(response.body.pipeThrough(new DecompressionStream("gzip"))).json() as T;
        }
        return await response.json() as T;
      })
      .then(data => setState({ path, data }))
      .catch(() => { if (!controller.signal.aborted) setState({ path, unavailable: true }); });
    return () => controller.abort();
  }, [path, gzip]);
  return state?.path === path ? state : undefined;
}

export default function LayerFunctionalCoherence() {
  const [site, setSite] = useState<Bank>("pre");
  const release = useMeasured<Release>(assetRoot + "summary.json");
  const compatible = release?.data?.schemaVersion === 1 && release.data.measured;
  const data = useMeasured<BankData>(compatible ? `${assetRoot}${site}.json` : undefined);
  const contexts = useMeasured<Record<number, Example[]>>(data?.data ? `${assetRoot}${site}-contexts.json` : undefined);
  return <main className="lfc">
    <header><h2>Layer Functional Coherence</h2><p>Mask one frozen encoder layer input and measure the change in shared-gate sensitivity.</p></header>
    <div className="lfc-controls" aria-label="Gate bank">
      {(["pre", "mid"] as const).map(bank => <button type="button" key={bank}
        aria-pressed={bank === site} onClick={() => setSite(bank)}>{bank.toUpperCase()}</button>)}
    </div>
    <StageComparison site={site} />
    <LayerMaskingComparison />
    {compatible ? <>
      <p>{release.data!.lane === "canary" ? "Numerical canary" : "Pilot"} · {release.data!.poolCount} complete pools</p>
      {release.data!.lane === "canary" && release.data!.canaryQualified === false &&
        <p className="lfc-decision" role="status">The canary failed the cross-precision criterion. The figures below describe these two pools.</p>}
      {data?.data ? <BankView key={site} site={site} data={data.data} contexts={contexts?.data} />
        : <p role="status">{data?.unavailable ? "Measured bank data is unavailable." : "Loading measured bank…"}</p>}
    </> : <p role="status">{release?.unavailable || release?.data
      ? "No measured Experiment A release is available in this build."
      : "Loading Experiment A release…"}</p>}
  </main>;
}

function histogramBins(values: (number | null)[], upper: number) {
  const bins = Array.from({length: upper - 1}, () => 0);
  for (const x of values) if (x !== null) {
    bins[Math.max(0, Math.min(bins.length - 1, Math.ceil(x) - 2))] += 1;
  }
  return bins;
}

function Histogram({ values, upper, maxCount = 1 }: {
  values: (number | null)[]; upper: number; maxCount?: number;
}) {
  const bins = histogramBins(values, upper);
  const max = Math.max(maxCount, ...bins);
  return <div className="lfc-bars" role="img" aria-label={bins.map((n, i) => `${i+1} to ${i+2}: ${n}`).join(", ")}>
    {bins.map((n, i) => <div key={i} title={`${i+1}–${i+2}: ${n} gates`}>
      <span style={{height: `${n / max * 100}%`}} /><small>{upper <= 8 || [0, 4, 9, 14, 19, 22].includes(i) ? i+2 : ""}</small>
    </div>)}
  </div>;
}

function BankView({site, data, contexts}: {site: Bank; data: BankData; contexts?: Record<number, Example[]>}) {
  const [search, setSearch] = useState("");
  const [picked, setPicked] = useState<number>();
  const [order, setOrder] = useState<"fires" | "absolute" | "global">("fires");
  const [histogram, setHistogram] = useState<"global" | Model>("global");
  const [intervention, setIntervention] = useState(0);
  const [metric, setMetric] = useState("activation");
  const [expanded, setExpanded] = useState(false);
  const visible = useMemo(() => data.gates.filter(g => String(g.id).includes(search.trim().replace(/^(pre|mid)[:/ ]?/i, "")))
    .sort((a, b) => (b[order] ?? -1) - (a[order] ?? -1) || a.id - b.id), [data, search, order]);
  const gate = visible.find(row => row.id === picked) ?? visible[0];
  const statistics = histogram === "global" ? data.distribution : data.within[histogram];
  const abs = Math.max(1e-12, ...(gate?.sensitivity ?? []).map(value => value ?? 0));
  const mask = data.conditions[intervention];
  const fvu = new Map(data.reconstruction.filter(v => sameCondition(v.mask, mask)).map(row => [row.target, row]));
  const scale = Math.max(1e-12, ...data.reconstruction.filter(row => row.target.endsWith(`.${metric}`)).map(row => Math.abs(row.delta)));
  return <>
    <section className="lfc-card">
      <h3>Coherence distribution</h3>
      <div className="lfc-controls"><label>Scope <select value={histogram} onChange={e => setHistogram(e.target.value as "global" | Model)}>
        <option value="global">All 24 model layers</option>
        {models.map(m => <option key={m} value={m}>{label[m]}</option>)}
      </select></label></div>
      <Histogram values={data.gates.map(g => histogram === "global" ? g.global : g.within[models.indexOf(histogram)])}
        upper={histogram === "global" ? 24 : 8} />
      <p>Above same-geometry floor {statistics.resolved.toLocaleString()} · median {format(statistics.median)} · coherence ≤ 2 {percent(statistics.le2)}</p>
      <p>{data.unobserved.toLocaleString()} unobserved · {data.belowFloor.toLocaleString()} below resolution · {data.lowSupport.toLocaleString()} with low clean support</p>
    </section>
    <div className="lfc-grid">
      <section className="lfc-card">
        <h3>Shared gates</h3>
        <div className="lfc-controls">
          <label>Gate ID <input type="search" value={search} onChange={e => { setSearch(e.target.value); setExpanded(false); }} /></label>
          <label>Sort by <select value={order} onChange={e => setOrder(e.target.value as typeof order)}>
            <option value="fires">Clean firings</option><option value="absolute">Absolute sensitivity</option>
            <option value="global">Global coherence</option>
          </select></label>
        </div>
        <div className="lfc-scroll"><table><thead><tr><th>Gate</th><th>Global c</th><th>Max |Δ|</th><th>Dominant</th><th>Frequency</th><th>Contribution</th></tr></thead>
          <tbody>{visible.slice(0, expanded ? 400 : 36).map(row => <tr key={row.id}>
            <th><button type="button" aria-pressed={gate?.id === row.id} onClick={() => setPicked(row.id)}>{row.id}</button></th>
            <td>{format(row.global)}</td><td>{format(row.absolute)}</td>
            <td>{row.dominant ? conditionLabel(row.dominant) : "Unresolved"}</td>
            <td>{percent(row.frequency)}</td><td>{format(row.contribution)}</td>
          </tr>)}</tbody></table></div>
        {visible.length > 36 && <button type="button" onClick={() => setExpanded(!expanded)}>
          {expanded ? "Show fewer" : "Show up to 400"}
        </button>}
        {!gate && <p>No matching gate.</p>}
      </section>
      <section className="lfc-card">
        <h3>{gate ? `${site.toUpperCase()}:${gate.id} sensitivity` : "Gate sensitivity"}</h3>
        {gate && <>
          <p>{gate.fires.toLocaleString()} clean-active anchors across {gate.documents} documents{gate.lowSupport ? " · Low support" : ""}</p>
          <p>Mean absolute change in the z-score logit on clean-active anchors. Select a layer to inspect its edit.</p>
          <LayerGrid conditions={data.conditions} selected={intervention} onSelect={setIntervention}
            value={i => gate.sensitivity[i]} scale={abs} />
          <GateContexts key={gate.id} rows={contexts?.[gate.id]} intervention={intervention} mask={mask} />
        </>}
      </section>
    </div>
    <section className="lfc-card">
      <h3>Reconstruction degradation</h3>
      <div className="lfc-controls">
        <label>Masked layer <select value={intervention} onChange={e => setIntervention(Number(e.target.value))}>
          {data.conditions.map((c, i) => <option key={conditionLabel(c)} value={i}>{conditionLabel(c)}</option>)}
        </select></label>
        <label>Readout <select value={metric} onChange={e => setMetric(e.target.value)}>
          {matrices[site].map(m => <option key={m}>{m}</option>)}
        </select></label>
      </div>
      <p>Masked minus clean FVU. Positive values mean reconstruction error increased. Cells share a bank-wide scale for the selected readout.</p>
      <LayerGrid conditions={data.conditions} value={i => {
        const [model, layer] = data.conditions[i];
        return fvu.get(`${model}.L${String(layer).padStart(2, "0")}.${metric}`)?.delta;
      }} scale={scale} />
    </section>
  </>;
}

function sameCondition(a: Condition, b: Condition) {
  return a[0] === b[0] && a[1] === b[1];
}

function LayerGrid({conditions, selected, onSelect, value, scale}: {
  conditions: Condition[]; selected?: number; onSelect?: (index: number) => void;
  value: (index: number) => number | null | undefined; scale: number;
}) {
  return <div className="lfc-scroll"><table className="lfc-heatmap"><tbody>
    {models.map(model => <tr key={model}><th scope="row">{label[model]}</th>
      {conditions.flatMap(([m, layer], i) => {
        if (m !== model) return [];
        const reading = value(i);
        const alpha = reading == null ? 0 : Math.abs(reading) / scale * .68;
        const style = {backgroundColor: `rgba(${(reading ?? 0) < 0 ? "182,77,63" : "31,139,156"}, ${alpha})`};
        return [<td key={layer}>
          {onSelect ? <button type="button" aria-pressed={selected === i} style={style} onClick={() => onSelect(i)}>
            <small>L{layer}</small>{format(reading)}
          </button> : <div style={style}><small>L{layer}</small>{format(reading)}</div>}
        </td>];
      })}
    </tr>)}
  </tbody></table></div>;
}

function GateContexts({rows, intervention, mask}: {rows?: Example[]; intervention: number; mask: Condition}) {
  const [index, setIndex] = useState(0);
  const [protocol, setProtocol] = useState<"zero" | "singleAnchor">("zero");
  const context = rows?.[index];
  const edited = context?.[protocol][intervention];
  if (!context) return <p>Context readouts were not retained for this gate.</p>;
  const text = Array.from(context.text);
  return <div>
    <h4>Clean versus masked at one context</h4>
    <div className="lfc-controls">
      <label>Context <select value={index} onChange={e => { setIndex(Number(e.target.value)); setProtocol("zero"); }}>
        {rows!.map((r, i) => <option key={r.anchor} value={i}>{r.source} · pool {r.pool} · {r.anchor.slice(0, 8)}</option>)}
      </select></label>
      <label>Mask scope <select value={protocol} onChange={e => setProtocol(e.target.value as typeof protocol)}>
        <option value="zero">Entire pool</option><option value="singleAnchor" disabled={!context.singleAnchor.length}>This anchor only</option>
      </select></label>
    </div>
    <blockquote>{text.slice(Math.max(0, context.boundary - 145), context.boundary).join("")}
      <mark aria-label="Measured anchor">▏</mark>{text.slice(context.boundary, context.boundary + 110).join("")}</blockquote>
    <p>Anchor {context.anchor.slice(0, 12)} · {conditionLabel(mask)}</p>
    <table><thead><tr><th>Readout</th><th>Clean</th><th>Masked</th></tr></thead>
      <tbody>{stages.map((name, k) => <tr key={name}><th>{name}</th>
        <td>{format(context.clean[k])}</td><td>{format(edited?.[k])}</td></tr>)}
      <tr><th>Binary support</th><td>{context.clean[3] > 0 ? "Active" : "Inactive"}</td>
        <td>{edited ? edited[3] > 0 ? "Active" : "Inactive" : "Unavailable"}</td></tr></tbody></table>
  </div>;
}

const comparisonStages = [
  ["raw", "Raw projection logits", "raw logit units"],
  ["normalized", "Z-score logits", "standardized logit units"],
  ["relative_code", "Relative sparse code", "fraction of clean code"],
  ["binary", "Binary gate support", "fraction of clean firings lost"],
  ["fixed_normalization", "Fixed clean normalization", "standardized logit units"],
] as const;
const comparisonPairs = [
  ["normalized_minus_raw", "Z-score − raw"],
  ["fixed_minus_raw", "Fixed normalization − raw"],
  ["normalized_minus_fixed", "Z-score − fixed normalization"],
] as const;
type Scope = "global" | Model;
type Cohort = "observed" | "at_least_20";
type StageKey = typeof comparisonStages[number][0];
type PairKey = typeof comparisonPairs[number][0];
type MetricStage = Distribution & {
  max_sensitivity: Distribution; observed_no_change: number; positive_at_or_below_floor: number;
};
type StageSummary = {
  population: number; stages: Record<StageKey, MetricStage>;
  paired: Record<PairKey, {
    common_gates: number; delta: Distribution; higher: number; lower: number; tied: number;
  }>;
};
type StageRelease = {
  anchors: number; documents: number; crossPrecisionQualified: boolean;
  scopes: Scope[];
  banks: Record<Bank, {
    scopes: Record<Scope, Record<Cohort, StageSummary>>;
    unobserved_gates: number;
    example_anchor_count: number;
    normalization_and_competition: {
      full_pool_clean_active_retention: number;
      fixed_clean_threshold_retention_bounds: [number, number];
    };
  }>;
};
type StageGates = {
  firingCounts: number[]; contribution: (number | null)[];
  coherence: (number | null)[][][]; maxSensitivity: (number | null)[][][];
};

function StageComparison({site}: {site: Bank}) {
  const [scope, setScope] = useState<Scope>("global");
  const [cohort, setCohort] = useState<Cohort>("observed");
  const [gateQuery, setGateQuery] = useState("");
  const release = useMeasured<StageRelease>(a1SummaryUrl);
  const gates = useMeasured<StageGates>(site === "pre" ? a1PreUrl : a1MidUrl, true);
  const bank = release?.data?.banks[site];
  const summary = bank?.scopes[scope][cohort];
  const gateData = gates?.data;
  const scopeIndex = release?.data?.scopes.indexOf(scope) ?? 0;
  const upper = scope === "global" ? 24 : 8;
  const series = useMemo(() => gateData?.coherence[scopeIndex].map(stage =>
    stage.filter((_, id) => gateData.firingCounts[id] >= (cohort === "at_least_20" ? 20 : 1))
  ), [gateData, scopeIndex, cohort]);
  const maxCount = series ? Math.max(1, ...series.flatMap(values => histogramBins(values, upper))) : 1;
  const gate = /^\d+$/.test(gateQuery) ? Number(gateQuery) : undefined;
  const found = gate !== undefined && gateData && gate < gateData.firingCounts.length;
  const retention = bank?.normalization_and_competition;
  return <section className="lfc-card" aria-label="Experiment A.1 comparison">
    <h3>Experiment A.1 · Coherence across encoder stages</h3>
    {bank && summary ? <>
      <p>{release.data!.anchors.toLocaleString()} aligned anchors · {release.data!.documents} documents · Whole-pool zero masks</p>
      {release.data!.crossPrecisionQualified === false &&
        <p className="lfc-decision" role="status">Descriptive BF16 canary. The normalized-logit BF16–FP32 qualification failed.</p>}
      <div className="lfc-controls">
        <label>A.1 scope <select value={scope} onChange={e => setScope(e.target.value as Scope)}>
          <option value="global">All 24 model layers</option>
          {models.map(model => <option key={model} value={model}>{label[model]}</option>)}
        </select></label>
        <label>Clean firing cohort <select value={cohort} onChange={e => setCohort(e.target.value as Cohort)}>
          <option value="observed">All observed gates</option><option value="at_least_20">At least 20 clean firings</option>
        </select></label>
      </div>
      <p>Lower coherence indicates sensitivity concentrated in fewer layer inputs. Each stage uses the same clean-active anchors for a gate. Histograms share a count scale. The selection contains {summary.population.toLocaleString()} gates. {bank.unobserved_gates.toLocaleString()} dictionary entries never fired in this bank.</p>
      <div className="lfc-stage-grid">
        {comparisonStages.map(([key, name, units], i) => {
          const stage = summary.stages[key];
          return <div className="lfc-card" key={key}>
            <h4>{name}</h4>
            <p>Median {format(stage.median)} · Coherence ≤ 2 {percent(stage.le2)}</p>
            {series && <Histogram values={series[i]} upper={upper} maxCount={maxCount} />}
            <p>{stage.resolved.toLocaleString()} ratios · {stage.observed_no_change.toLocaleString()} with zero maximum · {stage.positive_at_or_below_floor.toLocaleString()} positive below or at repeat floor</p>
            <p>Median maximum sensitivity {format(stage.max_sensitivity.median)} ({units})</p>
          </div>;
        })}
      </div>
      {gates?.unavailable && <p role="status">Bank-level gate measurements could not be loaded.</p>}
      <div className="lfc-scroll"><table>
        <caption>Paired coherence differences · Positive means sensitivity is more spread across layer inputs in the first named stage.</caption>
        <thead><tr><th>Difference</th><th>Paired gates</th><th>Median difference</th><th>Higher</th><th>Lower</th><th>Tied</th></tr></thead>
        <tbody>{comparisonPairs.map(([key, name]) => {
          const row = summary.paired[key];
          return <tr key={key}><th>{name}</th><td>{row.common_gates.toLocaleString()}</td>
            <td>{format(row.delta.median)}</td><td>{row.higher.toLocaleString()}</td>
            <td>{row.lower.toLocaleString()}</td><td>{row.tied.toLocaleString()}</td></tr>;
        })}</tbody>
      </table></div>
      {retention && <p>BatchTopK retained {percent(retention.full_pool_clean_active_retention)} of clean-active entries. Keeping the clean threshold would retain {percent(retention.fixed_clean_threshold_retention_bounds[0])}–{percent(retention.fixed_clean_threshold_retention_bounds[1])}, depending on ties.</p>}
      <label>Compare a gate ID <input inputMode="numeric" value={gateQuery} onChange={e => setGateQuery(e.target.value)} placeholder="0–8191" /></label>
      {found ? <div className="lfc-scroll"><table>
        <caption>{site.toUpperCase()}:{gate} · {gateData.firingCounts[gate].toLocaleString()} clean firings · Mean normalized physical contribution {format(gateData.contribution[gate])}</caption>
        <thead><tr><th>Stage</th><th>Coherence</th><th>Maximum sensitivity</th><th>Units</th></tr></thead>
        <tbody>{comparisonStages.map(([key, name, units], i) => <tr key={key}><th>{name}</th>
          <td>{format(gateData.coherence[scopeIndex][i][gate])}</td>
          <td>{format(gateData.maxSensitivity[scopeIndex][i][gate])}</td><td>{units}</td>
        </tr>)}</tbody>
      </table></div> : gateQuery && <p role="status">{gateData ? "Enter a gate ID from 0 through 8191." : "Gate measurements are unavailable."}</p>}
      <p>Fixed normalization applies the clean feature-axis mean and scale to the masked raw logits. Exact per-anchor aggregation is available for {bank.example_anchor_count} archived anchors.</p>
    </> : <p role="status">{release?.unavailable ? "Experiment A.1 data is unavailable." : "Loading Experiment A.1 measurements…"}</p>}
  </section>;
}

type TrainLoss = "total" | "activation" | "internal" | "auxk";
type MaskingArm = "B0" | "B1";
type TrainingReading = {
  exposures: number;
  loss: Record<TrainLoss, number>;
  anchorsPerSecond: number;
};
type MaskingRelease = {
  schemaVersion: 1;
  plannedExposures: number;
  matchedSteps: number;
  storage: {
    status: string;
    used_bytes: number;
    projected_bytes: number;
    ceiling_bytes: number;
    phase: "preflight" | "main";
  };
  arms: Record<MaskingArm, {
    probability: number;
    latestStep: number;
    curve: TrainingReading[];
    milestones: (TrainingReading & {step: number; checkpointSha256: string})[];
  } | null>;
};

const trainingMetrics: Record<TrainLoss, string> = {
  total: "Total objective",
  activation: "Activation FVU",
  internal: "Internal FVU",
  auxk: "AuxK loss",
};
const maskingArms = ["B0", "B1"] as const;
const milestoneExposures = [10002432, 25001984, 50003968, 100007936];

function LayerMaskingComparison() {
  const [metric, setMetric] = useState<TrainLoss>("total");
  const archive = useMeasured<MaskingRelease>(`${assetRoot}experiment-b/summary.json`);
  const data = archive?.data?.schemaVersion === 1 ? archive.data : experimentBStatus as MaskingRelease;
  const readings = maskingArms.map(arm => data.arms[arm]?.curve ?? []);
  const losses = readings.flatMap(curve => curve.map(row => row.loss[metric]));
  const low = Math.min(0, ...losses);
  const span = Math.max(1e-8, Math.max(0, ...losses) - low);
  const gb = (bytes: number) => (bytes / 1e9).toFixed(1);
  return <section className="lfc-card" aria-label="Stochastic layer masking experiment">
    <h3>Experiment B · Training with stochastic layer masking</h3>
    <p>Matched ASPD v3.1 runs with 0% masking in B0 and 5% in B1. One mask is shared by PRE and MID during training.</p>
    {data.storage.status === "STORAGE_BLOCKED" &&
      <p className="lfc-decision" role="status">Storage admission blocked. The {data.storage.phase} projection was {gb(data.storage.projected_bytes)} GB against a {gb(data.storage.ceiling_bytes)} GB project ceiling.</p>}
    {losses.length === 0 && <p>Training curves and held-out outcomes are unavailable.</p>}
    {losses.length > 0 && <>
      <label>Training metric <select value={metric} onChange={event => setMetric(event.target.value as TrainLoss)}>
        {Object.entries(trainingMetrics).map(([id, name]) => <option key={id} value={id}>{name}</option>)}
      </select></label>
      <p>Y-axis {format(low)} to {format(low + span)}. X-axis accepted exposures from 0 to {data.plannedExposures.toLocaleString()}. B0 solid, B1 dashed. {data.matchedSteps.toLocaleString()} steps verified with identical ordered anchors.</p>
      <svg className="lfc-training-plot" viewBox="0 0 620 140" role="img" aria-label={`${trainingMetrics[metric]} by accepted exposure`}>
        <path d="M 10 8 V 128 H 610" fill="none" stroke="#6a7b80" />
        {readings.map((curve, i) => <polyline key={maskingArms[i]} fill="none" stroke={i ? "#9b4d35" : "#277886"}
          strokeDasharray={i ? "6 4" : undefined} strokeWidth="2"
          points={curve.map(row => `${10 + row.exposures / data.plannedExposures * 600},${128 - (row.loss[metric] - low) / span * 120}`).join(" ")} />)}
      </svg>
    </>}
    <div className="lfc-scroll"><table>
      <caption>Protected milestone checkpoints · {trainingMetrics[metric]} measured on training pools</caption>
      <thead><tr><th>Accepted exposures</th><th>B0 · No mask</th><th>B1 · 5% mask</th></tr></thead>
      <tbody>{milestoneExposures.map(exposures => <tr key={exposures}><th>{exposures.toLocaleString()}</th>
        {maskingArms.map(arm => {
          const milestone = data.arms[arm]?.milestones.find(row => row.exposures === exposures);
          return <td key={arm}>{milestone
            ? <>{format(milestone.loss[metric])} · <code title={milestone.checkpointSha256}>{milestone.checkpointSha256.slice(0, 12)}</code></>
            : "Unavailable"}</td>;
        })}
      </tr>)}</tbody>
    </table></div>
  </section>;
}
