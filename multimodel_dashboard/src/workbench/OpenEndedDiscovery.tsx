import { useMemo, useState } from "react";
import { useWorkbenchAsset } from "./TokenCircuitExplorer";
import "./openEndedDiscovery.css";

const ROOT = "open-ended-discovery";
const MODELS = { gemma: "Gemma 2", granite: "Granite 3.3", smol: "SmolLM2" } as const;
const MODEL_KEYS = Object.keys(MODELS) as Model[];
type Model = keyof typeof MODELS;
type Metric = "activation" | "contribution" | "attribution";
type SelectionRole = "member" | "strong" | "weak" | "negative" | "diverse" | "disagreement";
const roles: SelectionRole[] = ["member", "strong", "weak", "negative", "diverse", "disagreement"];
const emptyRole: Record<SelectionRole, string> = {
  member: "No matching members.", strong: "No strong measured development examples.",
  weak: "No weak measured development examples.", negative: "No measured contrast examples.",
  diverse: "No diverse measured development examples.", disagreement: "No disagreement examples for this run.",
};
type Release = { version: string; indexSha256: string; index: string };
type RunRef = { id: string; method: string; name: string; view: string; path: string; rank: number; sha256: string };
type ReleaseIndex = { schemaVersion: number; experiment: string; pilot: boolean; sampleCount: number; fitCount: number;
  developmentCount: number; checkpoint: string; runs: RunRef[]; contextCatalog: Record<string, string>; profiles: Record<string, string>;
  scales: Record<Metric, number>; contextHashes: Record<string, string>;
  attributionQualified?: boolean; projectionPrecision?: string[]; contextFileSuffix?: string;
  componentExamples: Record<string, { context: string; anchorIndex: number; attribution: number }[]>; };
type Entry = { id: string; weight: number };
type Pattern = {
  id: string; ordinal: number; views: string[]; stability: number; recovery: Record<string, number>;
  agreement: Record<string, number>; pairwiseAgreement: Record<string, number>; components: Record<string, Entry[]>;
  examples: Partial<Record<SelectionRole, string[]>>; developmentCoverage: number; developmentDocuments: number;
  lexicalCohesion: number | null; effectiveSourceCount: number | null; componentShare: number | null;
  meanMemberConfidence: number | null; meanOtherConfidence: number | null;
  lexicalBaselineJaccard?: number; lexicalShuffledJaccard?: number;
};
type PlotSample = { id: string; x: number; y: number; split: string; scores: number[]; memberships: number[];
  viewMemberships: Partial<Record<Model, number[]>> };
type MethodRun = { id: string; patterns: Pattern[]; samples: PlotSample[];
  developmentUnassigned: number; developmentOverlaps: number };
type Context = {
  example: { example_id: string; prompt: string; split: string };
  target: string; document: { id: string; source: string };
  confidence: Record<Model, number>;
  alignment: { anchors: { anchor_id: string; character_boundary: number;
    positions: Record<Model, { token_index: number; token_id: number }> }[] };
  models: Record<Model, { last_context: number; input_ids: number[]; token_spans: [number, number][] }>;
  gates: Record<"pre" | "mid", [number, number][][]>;
  traces: Record<string, [number, number, number, number, number][]>;
};
const viewLabel = (id: string) => MODELS[id as Model] ?? (id === "shared" ? "Shared PRE/MID" : id);
type Notes = { observation: string; hypothesis: string; candidate: boolean };

const number = (n: number) => n === 0 ? "0" : Number(n.toPrecision(4)).toString();
const percent = (n: number | null | undefined) => n == null ? "—" : `${(n * 100).toFixed(1)}%`;
const rootPath = (version: string, path: string) => `${ROOT}/${version}/${path}`;
const physicalId = (key: string) => key.replace(/[+-]$/, "");
const matchGate = (key: string) => /^(pre|mid)\/(\d+)$/.exec(key);
const meanAgreement = (pattern: Pattern) => {
  const values = Object.values(pattern.pairwiseAgreement);
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
};

export default function OpenEndedDiscovery() {
  const pointer = useWorkbenchAsset<Release>(`${ROOT}/active.json`, undefined, "no-cache");
  const release = pointer?.data;
  const index = useWorkbenchAsset<ReleaseIndex>(release && rootPath(release.version, release.index), release?.indexSha256);
  const data = index?.data;
  return <section className="oed" aria-label="Open-ended Discovery">
    <header className="oed-intro">
      <h2>Open-ended Discovery</h2>
      {data && <p>{data.pilot ? "Canary diagnostic" : "Discovery and development"} · {data.sampleCount.toLocaleString()} measured documents ·
        {" "}{data.fitCount.toLocaleString()} fit and {data.developmentCount.toLocaleString()} development.</p>}
      {data?.attributionQualified === false && <p role="status">Prediction attribution failed the canary ablation criteria. Treat attribution-based patterns as diagnostic.</p>}
      {!!data?.projectionPrecision?.length && <p className="oed-caption">Projection and gradient arithmetic · {data.projectionPrecision.join(", ")}</p>}
      <p>Compare patterns in measured ASPD activity and prediction attribution. Pattern IDs are unlabeled research candidates.</p>
    </header>
    {data && release && data.schemaVersion === 1
      ? <Explorer data={data} version={release.version} key={release.version} />
      : <p role="status">{pointer?.error || index?.error
        ? "This build has no verified Open-ended Discovery release."
        : "Loading measured patterns…"}</p>}
  </section>;
}

function Explorer({ data, version }: { data: ReleaseIndex; version: string }) {
  const [runId, setRunId] = useState(data.runs.find(r => r.method === "E6")?.id ?? data.runs[0]?.id);
  const [patternId, setPatternId] = useState("");
  const [sampleId, setSampleId] = useState("");
  const [search, setSearch] = useState("");
  const [sort, setSort] = useState("coverage");
  const [role, setRole] = useState<SelectionRole>("strong");
  const [contextSearch, setContextSearch] = useState("");
  const [model, setModel] = useState<Model>("gemma");
  const [component, setComponent] = useState("");
  const current = data.runs.find(r => r.id === runId);
  const asset = useWorkbenchAsset<MethodRun>(current && rootPath(version, current.path), current?.sha256);
  const run = asset?.data;
  const patterns = useMemo(() => {
    const term = search.trim().toLowerCase();
    return (run?.patterns ?? []).filter(p => !term || p.id.toLowerCase().includes(term)
      || Object.values(p.components).flat().some(c => c.id.toLowerCase().includes(term))).slice().sort((a, b) => {
      if (sort === "stability") return b.stability - a.stability;
      if (sort === "agreement") return (meanAgreement(b) ?? -1) - (meanAgreement(a) ?? -1);
      return b.developmentCoverage - a.developmentCoverage;
    });
  }, [run, search, sort]);
  const pattern = run?.patterns.find(p => p.id === patternId) ?? patterns[0];
  const examples = pattern ? role === "member"
    ? run?.samples.filter(x => x.memberships.includes(pattern.ordinal)).map(x => x.id)
    : pattern.examples[role] : [];
  const choice = sampleId || pattern?.examples.strong?.[0];
  const contextAsset = useWorkbenchAsset<Context>(choice && rootPath(version, `contexts/${choice}${data.contextFileSuffix ?? ".json"}`), choice ? data.contextHashes[choice] : undefined);
  const ctx = contextAsset?.data;
  const sample = run?.samples.find(s => s.id === choice);
  const available = (pattern?.components[model] ?? []).map(c => c.id);
  const selectedComponent = component || available[0] || pattern?.components.shared?.[0]?.id || "";
  const filter = contextSearch.trim().toLowerCase();
  const options = (examples ?? []).filter(id => !filter || data.contextCatalog[id]?.toLowerCase().includes(filter)).slice(0, 60);
  function choosePattern(id: string) {
    setPatternId(id);
    setSampleId("");
    setComponent("");
  }
  function inspectComponent(next: string, nextModel: Model) {
    setComponent(next);
    setModel(nextModel);
  }
  return <div className="oed-grid">
    <aside className="oed-catalog">
      <h3>Pattern Explorer</h3>
      <label>Method <select value={runId} onChange={e => { setRunId(e.target.value); choosePattern(""); }}>
        {data.runs.map(r => <option key={r.id} value={r.id}>{r.method} · {r.name} · {r.view}</option>)}
      </select></label>
      <label>Find a pattern or component <input type="search" value={search} onChange={e => setSearch(e.target.value)} /></label>
      <label>Sort <select value={sort} onChange={e => setSort(e.target.value)}>
        <option value="coverage">Coverage</option><option value="stability">Stability</option><option value="agreement">View agreement</option>
      </select></label>
      {asset?.error ? <p role="status">{asset.error}</p> : !run ? <p role="status">Loading method…</p> :
        <div className="oed-patterns" aria-label="Patterns">
          {patterns.map(p => <button key={p.id} type="button" aria-pressed={pattern?.id === p.id} onClick={() => choosePattern(p.id)}>
            <strong>{p.id}</strong><span>{p.developmentDocuments} development docs · {percent(p.stability)} stability
              {meanAgreement(p) != null && ` · ${percent(meanAgreement(p))} view agreement`}</span>
          </button>)}
          {!patterns.length && <p>No matching patterns.</p>}
        </div>}
    </aside>
    {run && pattern && <main className="oed-detail">
      <section className="oed-panel">
        <h3>{pattern.id}</h3>
        <p className="oed-caption">Fitted views · {pattern.views.map(viewLabel).join(" · ")}</p>
        <div className="oed-metrics">
          <MetricRead label="Development coverage" value={percent(pattern.developmentCoverage)} />
          <MetricRead label="Restart stability" value={percent(pattern.stability)} />
          <MetricRead label="Top component weight share" value={percent(pattern.componentShare)} />
          <MetricRead label="Effective source count" value={pattern.effectiveSourceCount == null ? "—" : number(pattern.effectiveSourceCount)} />
          <MetricRead label="Text-baseline overlap / shuffle" value={`${percent(pattern.lexicalBaselineJaccard)} / ${percent(pattern.lexicalShuffledJaccard)}`} />
          <MetricRead label="Lexical cohesion" value={pattern.lexicalCohesion == null ? "—" : number(pattern.lexicalCohesion)} />
        </div>
        <p className="oed-caption">Coverage counts documents. Stability is held-out membership Jaccard after matching runs on fit documents.
          {" "}{run.developmentOverlaps} development documents meet more than one membership threshold. {run.developmentUnassigned} meet none.</p>
        <p className="oed-caption">Mean target-token probability (geometric) · members {percent(pattern.meanMemberConfidence)} · other development documents {percent(pattern.meanOtherConfidence)}.</p>
      </section>
      <div className="oed-pair">
        <section className="oed-panel">
          <h3>Cluster Visualization</h3>
          <ContextPlot samples={run.samples} active={pattern.ordinal} selected={choice} onSelect={setSampleId} catalog={data.contextCatalog} />
        </section>
        <section className="oed-panel">
          <h3>Representative Examples</h3>
          <label>Example group <select value={role} onChange={e => setRole(e.target.value as SelectionRole)}>
            {roles.map(role => <option key={role} value={role}>{role}</option>)}
          </select></label>
          <label>Find context <input type="search" value={contextSearch} onChange={e => setContextSearch(e.target.value)} /></label>
          <div className="oed-context-options">
            {options.map(id => <button key={id} type="button" aria-pressed={choice === id} onClick={() => setSampleId(id)}>{data.contextCatalog[id]}</button>)}
            {options.length === 0 && <p>{emptyRole[role]}</p>}
          </div>
        </section>
      </div>
      <section className="oed-panel">
        <h3>Cross-model Comparison</h3>
        <div className="oed-models">
          {MODEL_KEYS.map(m => <div key={m}>
            <strong>{MODELS[m]}</strong>
            <p>View agreement {percent(pattern.agreement[m])} · Independent recovery {percent(pattern.recovery[m])}</p>
            <p>Context membership {sample?.viewMemberships[m]?.map(i => i + 1).join(", ") || (sample?.viewMemberships[m] ? "none" : "unavailable")}</p>
            {(pattern.components[m] ?? []).map(c => <button className="oed-component" key={c.id} type="button"
              aria-pressed={m === model && c.id === selectedComponent} onClick={() => inspectComponent(c.id, m)}>
              <span>{c.id}</span><span>{number(c.weight)}</span>
            </button>)}
          </div>)}
        </div>
        {pattern.components.shared?.length > 0 && <label>Shared gate <select value={selectedComponent} onChange={e => setComponent(e.target.value)}>
          {pattern.components.shared.map(c => <option key={c.id} value={c.id}>{c.id} · {number(c.weight)}</option>)}
        </select></label>}
        {!!Object.keys(pattern.pairwiseAgreement).length && <p className="oed-caption">
          Pairwise membership Jaccard · {Object.entries(pattern.pairwiseAgreement).map(([pair, score]) => `${pair} ${percent(score)}`).join(" · ")}
        </p>}
      </section>
      <section className="oed-panel">
        <h3>Overlapping Pattern Inspector</h3>
        {sample ? <div className="oed-overlap">
          {sample.memberships.map(i => <button type="button" key={i} onClick={() => { choosePattern(run.patterns[i].id); setSampleId(sample.id); }}>
            {run.patterns[i].id} · {number(sample.scores[i])}</button>)}
          {!sample.memberships.length && <p>No membership threshold met for this context.</p>}
          <details><summary>All pattern scores for this context</summary><ul>
            {sample.scores.map((value, i) => <li key={i}>{run.patterns[i].id} · {number(value)}</li>)}
          </ul></details>
        </div> : <p>Select a measured context.</p>}
      </section>
      {contextAsset?.error && <p role="status">{contextAsset.error}</p>}
      {choice && !contextAsset && <p role="status">Loading context measurements…</p>}
      {ctx && ctx.example.example_id === choice && <ContextInspector key={choice} ctx={ctx}
        component={selectedComponent} model={model} scales={data.scales} onModel={m => { setModel(m); setComponent(""); }} />}
      {!!data.componentExamples[physicalId(selectedComponent)]?.length && <section className="oed-panel">
        <h3>Component across contexts</h3>
        <p className="oed-caption">{physicalId(selectedComponent)} · strongest measured absolute token attribution.</p>
        <div className="oed-context-options">{data.componentExamples[physicalId(selectedComponent)].map(item =>
          <button key={item.context} type="button" aria-pressed={choice === item.context} onClick={() => setSampleId(item.context)}>
            {number(item.attribution)} · {data.contextCatalog[item.context]}
          </button>)}</div>
      </section>}
      <PatternNotes key={pattern.id} identity={`${version}/${data.checkpoint}/${pattern.id}`} />
    </main>}
  </div>;
}

function MetricRead({ label, value }: { label: string; value: string }) {
  return <div><strong>{value}</strong><span>{label}</span></div>;
}

function ContextPlot({ samples, active, selected, onSelect, catalog }: {
  samples: PlotSample[]; active: number; selected?: string; onSelect: (id: string) => void; catalog: Record<string, string>;
}) {
  const [show, setShow] = useState("all");
  const displayed = samples.filter(s => show === "all" || (show === "members" ? s.memberships.includes(active) : s.split === show));
  const xs = samples.map(s => s.x);
  const ys = samples.map(s => s.y);
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  const ordered = displayed.slice().sort((a, b) =>
    Number(a.id === selected) - Number(b.id === selected) || Number(a.memberships.includes(active)) - Number(b.memberships.includes(active)));
  return <>
    <label>Show points <select value={show} onChange={e => setShow(e.target.value)}>
      <option value="all">All measured documents</option><option value="members">Selected pattern members</option>
      <option value="development">Development only</option>
    </select></label>
    <svg viewBox="0 0 600 308" className="oed-plot" aria-label="Two-dimensional projection of measured context representations">
      <path d="M32 14V277H585" stroke="currentColor" fill="none" />
      <text x="575" y="298" textAnchor="end">Dimension 1</text><text x="16" y="123" transform="rotate(-90 16 123)">Dimension 2</text>
      {ordered.map(s => <circle key={s.id} cx={38 + (s.x-minX)/Math.max(maxX-minX, 1e-10)*540}
        cy={271 - (s.y-minY)/Math.max(maxY-minY, 1e-10)*249}
        r={s.id === selected ? 5 : s.memberships.includes(active) ? 3.4 : 1.8}
        data-kind={s.id === selected ? "selected" : s.memberships.includes(active) ? "member" : "other"}
        onClick={() => onSelect(s.id)}><title>{catalog[s.id]}</title></circle>)}
    </svg>
    <small>{displayed.length.toLocaleString()} points · outlined point is selected · blue points belong to the selected pattern. Use the examples list for keyboard selection.</small>
  </>;
}

function ContextInspector({ ctx, component, model, scales, onModel }: {
  ctx: Context; component: string; model: Model; scales: Record<Metric, number>; onModel: (m: Model) => void;
}) {
  const [metric, setMetric] = useState<Metric>("attribution");
  const chars = Array.from(ctx.example.prompt);
  const native = ctx.models[model];
  const gate = matchGate(component);
  const trace = ctx.traces[physicalId(component)];
  const traceAt = new Map(trace?.map(item => [item[0], item]));
  const indexAt = new Map(ctx.alignment.anchors.map((a, i) => [a.positions[model].token_index, i]));
  const parsed = physicalId(component).split(".", 1)[0];
  const physicalAvailable = trace !== undefined && parsed === model;
  const [selectedToken, setSelectedToken] = useState<number | null>(null);
  const describe = (i: number) => {
    const anchor = indexAt.get(i);
    if (anchor === undefined) return { state: "missing" as const };
    if (gate && metric === "activation") {
      const value = ctx.gates[gate[1] as "pre" | "mid"][anchor].find(item => item[0] === Number(gate[2]))?.[1];
      return value === undefined ? { state: "inactive" as const } : { state: "measured" as const, value };
    }
    if (!physicalAvailable) return { state: "missing" as const };
    const item = traceAt.get(anchor);
    if (!item) return { state: "inactive" as const };
    return { state: "measured" as const, value: item[{ activation: 1, contribution: 3, attribution: 4 }[metric]] };
  };
  const selected = selectedToken !== null ? describe(selectedToken) : undefined;
  return <section className="oed-panel">
    <h3>Context Inspector</h3>
    <p className="oed-caption">{ctx.example.split} · {ctx.document.source} · document {ctx.document.id.slice(0, 12)}</p>
    <div className="oed-text"><strong>Input</strong><p>{ctx.example.prompt}</p><strong>Target continuation</strong><p>{ctx.target}</p></div>
    <h4>Component Inspector</h4>
    <div className="oed-tools">
      <label>Model <select value={model} onChange={e => { setSelectedToken(null); onModel(e.target.value as Model); }}>
        {MODEL_KEYS.map(m => <option value={m} key={m}>{MODELS[m]}</option>)}
      </select></label>
      <label>Heatmap <select value={metric} onChange={e => setMetric(e.target.value as Metric)}>
        <option value="activation">Gate activation</option><option value="contribution">Normalized contribution</option>
        <option value="attribution">Signed prediction attribution</option>
      </select></label>
    </div>
    <p>{component || "Select a characteristic component or gate"} · {ctx.alignment.anchors.length}/{native.last_context+1} native input tokens aligned ·
      {" "}{percent(ctx.confidence[model])} target-token probability (geometric).</p>
    <div className="oed-heatmap" aria-label="Measured native-token heatmap">
      {native.input_ids.slice(0, native.last_context + 1).map((id, i) => {
        const [a,b] = native.token_spans[i];
        const value = describe(i);
        const unit = "value" in value ? value.value ?? 0 : 0;
        const state = value.state === "measured" && unit === 0 ? "zero" : value.state;
        const strength = Math.min(Math.abs(unit) / scales[metric], 1);
        const brush = state === "measured" ? `color-mix(in srgb, ${unit < 0 ? "#ef886e" : "#78b7f4"} ${15 + strength * 60}%, #fff)` : undefined;
        const label = chars.slice(a,b).join("") || `[id ${id}]`;
        return <button key={i} type="button" data-state={state} aria-pressed={i === selectedToken}
          aria-label={`Token ${i}: ${label}. ${state}${state === "measured" ? " " + number(unit) : ""}`}
          style={{ backgroundColor: brush }} onClick={() => setSelectedToken(i)}>{label}</button>;
      })}
    </div>
    <p className="oed-caption">Hatched = missing measurement · dashed = inactive · boxed zero stays white.
      {" "}Color saturates at {number(scales[metric])}. Attribution sign indicates the local effect along the component write on observed continuation log-probability.</p>
    {selected && selectedToken !== null && <p aria-live="polite">Token {selectedToken} · {selected.state}
      {"value" in selected && ` · ${number(selected.value ?? 0)}`}
      {indexAt.has(selectedToken) && ` · anchor ${ctx.alignment.anchors[indexAt.get(selectedToken)!].anchor_id}`}</p>}
  </section>;
}

const emptyNotes = { observation: "", hypothesis: "", candidate: false };
function PatternNotes({ identity }: { identity: string }) {
  const key = `aspd.open-ended.notes/${identity}`;
  const [failed, setFailed] = useState(false);
  const [notes, setNotes] = useState<Notes>(() => {
    try { return JSON.parse(localStorage.getItem(key) ?? "null") ?? emptyNotes; } catch { return emptyNotes; }
  });
  function change(fields: Partial<Notes>) {
    const next = { ...notes, ...fields };
    setNotes(next);
    try { localStorage.setItem(key, JSON.stringify(next)); setFailed(false); } catch { setFailed(true); }
  }
  return <section className="oed-panel oed-notes">
    <h3>Research Notes</h3>
    <label>Observation <textarea value={notes.observation} onChange={e => change({ observation: e.target.value })} /></label>
    <label>Hypothesis <textarea value={notes.hypothesis} onChange={e => change({ hypothesis: e.target.value })} /></label>
    <label><input type="checkbox" checked={notes.candidate} onChange={e => change({ candidate: e.target.checked })} /> Mark as circuit-discovery candidate</label>
    <small role="status">{failed ? "Could not save notes in this browser." : "Notes are saved in this browser for this release and pattern."}</small>
  </section>;
}
