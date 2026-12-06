import { useEffect, useMemo, useState } from "react";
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

function useMeasured<T>(path?: string) {
  const [state, setState] = useState<{ path: string; data?: T; unavailable?: boolean }>();
  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    fetch(assetRoot + path, { signal: controller.signal })
      .then(async response => {
        if (!response.ok) throw new Error("Unavailable");
        return await response.json() as T;
      })
      .then(data => setState({ path, data }))
      .catch(() => { if (!controller.signal.aborted) setState({ path, unavailable: true }); });
    return () => controller.abort();
  }, [path]);
  return state?.path === path ? state : undefined;
}

export default function LayerFunctionalCoherence() {
  const [site, setSite] = useState<Bank>("pre");
  const release = useMeasured<Release>("summary.json");
  const compatible = release?.data?.schemaVersion === 1 && release.data.measured;
  const data = useMeasured<BankData>(compatible ? `${site}.json` : undefined);
  const contexts = useMeasured<Record<number, Example[]>>(data?.data ? `${site}-contexts.json` : undefined);
  return <main className="lfc">
    <header><h2>Layer Functional Coherence</h2><p>Mask one frozen encoder layer input and measure the change in shared-gate sensitivity.</p></header>
    {compatible ? <>
      <p>{release.data!.lane === "canary" ? "Numerical canary" : "Pilot"} · {release.data!.poolCount} complete pools</p>
      {release.data!.lane === "canary" && release.data!.canaryQualified === false &&
        <p className="lfc-decision" role="status">The canary failed the cross-precision criterion. The figures below describe these two pools.</p>}
      <div className="lfc-controls" aria-label="Gate bank">
        {(["pre", "mid"] as const).map(bank => <button type="button" key={bank}
          aria-pressed={bank === site} onClick={() => setSite(bank)}>{bank.toUpperCase()}</button>)}
      </div>
      {data?.data ? <BankView key={site} site={site} data={data.data} contexts={contexts?.data} />
        : <p role="status">{data?.unavailable ? "Measured bank data is unavailable." : "Loading measured bank…"}</p>}
    </> : <p role="status">{release?.unavailable || release?.data
      ? "No measured Experiment A release is available in this build."
      : "Loading Experiment A release…"}</p>}
  </main>;
}

function Histogram({ values, upper }: {values: (number | null)[]; upper: number}) {
  const bins = Array.from({length: upper - 1}, () => 0);
  for (const x of values) if (x !== null) {
    bins[Math.max(0, Math.min(bins.length - 1, Math.ceil(x) - 2))] += 1;
  }
  const max = Math.max(1, ...bins);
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
