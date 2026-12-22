import { Fragment, lazy, Suspense, useEffect, useId, useMemo, useRef, useState } from "react";
import { componentsForSelection, edgesForAnchor, jaccard, measuredViewForGate, searchSharedGates, traceGraph, tvDistance } from "./graphQueries";
import { activationOpacity, activationWindow, DEFAULT_GRAPH_VIEWBOX, edgeThresholdScale, formatEdgeMagnitude, panGraphViewBox, zoomGraphViewBox, type ActivationContextView, type GraphViewBox } from "./displayUtils";
import { formatBytes, measuredValidationArtifact, modelPairLabel } from "./measuredArtifact";
import { measuredWorkbenchDataset as data } from "./measuredDataset";
import WorkbenchHeader, { type CircuitView } from "./WorkbenchHeader";
import NegationGateExplorer from "./NegationGateExplorer";
import NaturalValidationScenarios from "./NaturalValidationScenarios";
import ExpandedNaturalValidationGraph, { DictionaryNaturalValidationGraph } from "./ExpandedNaturalValidationGraph";
import { getExpandedCandidate } from "./expandedNaturalValidation";
import { dictionaryPath, validateDictionary, type DictionaryIndex } from "./naturalDictionary";
import { useWorkbenchAsset } from "./TokenCircuitExplorer";
import { CircuitCaptureButton, CircuitLibraryProvider, useCircuitLibrary } from "./CircuitLibrary";
import DiscoveredCircuits from "./DiscoveredCircuits";
import SemanticDiscovery from "./SemanticDiscovery";
import SemanticDiscoveryRevision from "./SemanticDiscoveryRevision";
import CircuitCompositionExplorer from "./CircuitCompositionExplorer";
import ComponentComputationInspector from "./ComponentComputationInspector";
import { measurementFromGraph } from "./compositionMeasurements";
import type { Measurement } from "./circuitComposition";
import { ResearchGateLabel, ResearchNotesEditor, ResearchNotesProvider, useResearchNotes } from "./ResearchNotesView";
import { notesForGate, notesForSelection, SCOPE_LABEL, selectionNotes } from "./researchNotes";
import type { Component, DependencyEdge, ResearchHypothesis, TraceDirection } from "./types";
import "./workbench.css";
import "./researcherFixes.css";
import "./lightTheme.css";
import "./activationExamples.css";

const SemanticSupernodeDiscovery = lazy(() => import("./SemanticSupernodeDiscovery"));
const GemmaUab100M = lazy(() => import("./GemmaUab100M"));
const OpenEndedDiscovery = lazy(() => import("./OpenEndedDiscovery"));
const ExperimentC = lazy(() => import("./ExperimentC"));
const ExperimentD = lazy(() => import("./ExperimentD"));
const LayerFunctionalCoherence = lazy(() => import("./LayerFunctionalCoherence"));
const InductionGateExplorer = lazy(() => import("./InductionGateExplorer"));

const palette = ["#51d6c3", "#f0b45b", "#8ca8ff", "#de7cdf", "#73c982", "#ed7d77", "#55a6d9", "#c49a6c"];
const gateColors: Record<string, string> = Object.fromEntries(data.gates.map((gate, index) => [gate.id, palette[index % palette.length]]));
const workbenchGateColors = gateColors;
const defaultGates = new Set(data.manifest.display?.defaultGateIds ?? data.gates.slice(0, 3).map((gate) => gate.id));
const naturalCheckpoint = data.manifest.export?.activationExamples?.checkpointManifestSha256
  ?? measuredValidationArtifact.checkpoint.manifestSha256;

export default function UniversalWorkbench() {
  return <ResearchNotesProvider><CircuitLibraryProvider><CircuitWorkbench /></CircuitLibraryProvider></ResearchNotesProvider>;
}

const naturalViews = [
  ["summary", "Measured validation summary"],
  ["graphs", "Measured graphs"],
  ["discovery", "Circuit Discovery"],
  ["semantic", "Semantic Discovery"],
  ["supernodes", "Semantic Supernode Discovery"],
] as const;

function CircuitWorkbench() {
  const [circuitView, setCircuitView] = useState<CircuitView>(() => {
    const view = new URLSearchParams(window.location.search).get("view");
    return view === "open-ended" || view === "layer-coherence" || view === "experiment-c" || view === "experiment-d" || view === "gemma-uab-100m" ? view : "natural";
  });
  const [gateIds, setGateIds] = useState(defaultGates);
  const [gateQuery, setGateQuery] = useState("");
  const [modelIds, setModelIds] = useState(new Set(data.models.map((model) => model.id)));
  const [spotlight, setSpotlight] = useState<string | null>(data.manifest.display?.defaultSpotlight ?? data.gates[0]?.id ?? null);
  const [anchorId, setAnchorId] = useState(data.manifest.display?.defaultAnchorId ?? data.anchors[0].id);
  const [selectedComponent, setSelectedComponent] = useState<string | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<string | null>(null);
  const [direction, setDirection] = useState<TraceDirection>("parents");
  const [depth, setDepth] = useState(1);
  const [threshold, setThreshold] = useState(data.manifest.display?.defaultEdgeThreshold ?? 0);
  const [representativeOnly, setRepresentativeOnly] = useState(false);
  const [widthScale, setWidthScale] = useState<"linear" | "sqrt" | "log">("sqrt");
  const [tab, setTab] = useState<"details" | "examples" | "locator" | "parents" | "pinned" | "notes">("details");
  const [hypotheses] = useState<ResearchHypothesis[]>(() => {
    try {
      return JSON.parse(localStorage.getItem("aspd-universal-hypotheses") || "[]") as ResearchHypothesis[];
    } catch {
      return [];
    }
  });
  const [pinnedComponentIds, setPinnedComponentIds] = useState<string[]>(() => JSON.parse(localStorage.getItem("aspd-pinned-components") || "[]") as string[]);
  const [pinnedEdgeIds, setPinnedEdgeIds] = useState<string[]>(() => JSON.parse(localStorage.getItem("aspd-pinned-edges") || "[]") as string[]);
  const [naturalView, setNaturalView] = useState<(typeof naturalViews)[number][0]>("summary");
  const [expandedCandidateId, setExpandedCandidateId] = useState<string | null>(null);
  const [dictionaryGate, setDictionaryGate] = useState<string | null>(null);
  const dictionaryAsset = useWorkbenchAsset<DictionaryIndex>(circuitView === "natural" && naturalView === "graphs" ? `${dictionaryPath}/index.json` : undefined);
  const dictionaryResult = useMemo(() => {
    if (!dictionaryAsset?.data) return {};
    try {
      return { index: validateDictionary(dictionaryAsset.data) };
    } catch (error) {
      return { error: String(error) };
    }
  }, [dictionaryAsset?.data]);
  const dictionary = dictionaryResult.index;
  const expandedCandidate = expandedCandidateId ? getExpandedCandidate(expandedCandidateId) : undefined;
  const matchingGates = useMemo(() => searchSharedGates(data.gates, gateQuery), [gateQuery]);

  useEffect(() => localStorage.setItem("aspd-pinned-components", JSON.stringify(pinnedComponentIds)), [pinnedComponentIds]);
  useEffect(() => localStorage.setItem("aspd-pinned-edges", JSON.stringify(pinnedEdgeIds)), [pinnedEdgeIds]);
  const visibleComponents = useMemo(() => componentsForSelection(data.components, gateIds, modelIds, representativeOnly), [gateIds, modelIds, representativeOnly]);
  const visibleIds = useMemo(() => new Set(visibleComponents.map((component) => component.id)), [visibleComponents]);
  const anchorEdgeRecords = useMemo(() => data.edges.filter((item) => item.anchorId === anchorId && visibleIds.has(item.source) && visibleIds.has(item.target)), [anchorId, visibleIds]);
  const thresholdScale = useMemo(() => edgeThresholdScale(anchorEdgeRecords), [anchorEdgeRecords]);
  const visibleEdges = useMemo(() => edgesForAnchor(data.edges, anchorId, visibleIds, threshold), [anchorId, visibleIds, threshold]);
  const trace = useMemo(() => selectedComponent ? traceGraph(visibleEdges, selectedComponent, direction, depth) : null, [visibleEdges, selectedComponent, direction, depth]);
  const edge = data.edges.find((item) => item.id === selectedEdge) ?? null;
  const component = data.components.find((item) => item.id === selectedComponent) ?? null;
  const inspectedGateId = component?.gateId ?? spotlight;
  const anchor = data.anchors.find((item) => item.id === anchorId)!;
  const naturalMeasurement = useMemo(() => measurementFromGraph({
    checkpoint: naturalCheckpoint, dataset: "natural-validation", anchor: anchorId,
    example: null, pool: null, artifact: `${data.manifest.datasetId} · ${data.manifest.sourceRevision}`,
  }, data.edges), [anchorId]);
  const noteTargets = useMemo(() => inspectedGateId
    ? component
      ? notesForSelection(naturalCheckpoint, inspectedGateId, component.modelId, component)
      : notesForGate(naturalCheckpoint, inspectedGateId, data.models.map(({ id }) => id))
    : [], [inspectedGateId, component]);
  const noteEditor = inspectedGateId && <ResearchNotesEditor
    targets={noteTargets}
    requestedTarget={component ? noteTargets.at(-1) : undefined}
    evidenceReference={`Natural Validation · ${data.manifest.datasetId} · anchor ${anchorId}`}
    openByDefault={Boolean(component)}
  />;

  useEffect(() => {
    if (selectedComponent && !visibleIds.has(selectedComponent)) setSelectedComponent(null);
    if (selectedEdge) {
      const current = data.edges.find((item) => item.id === selectedEdge);
      if (!current || !visibleIds.has(current.source) || !visibleIds.has(current.target)) setSelectedEdge(null);
    }
  }, [selectedComponent, selectedEdge, visibleIds]);

  useEffect(() => {
    if (threshold > thresholdScale.maximum) setThreshold(thresholdScale.maximum);
  }, [threshold, thresholdScale.maximum]);

  function toggleGate(id: string) { setGateIds((old) => { const next = new Set(old); next.has(id) ? next.delete(id) : next.add(id); return next; }); }
  function spotlightGate(id: string) {
    const next = measuredViewForGate(id, anchorId, modelIds, data.components, data.edges, data.manifest);
    setAnchorId(next.anchorId);
    setGateIds(next.gates);
    setThreshold(0);
    setRepresentativeOnly(false);
    setSpotlight(id);
    setSelectedComponent(null);
    setSelectedEdge(null);
    setTab(old => old === "notes" ? old : "details");
  }
  function toggleModel(id: string) { setModelIds((old) => { const next = new Set(old); next.has(id) ? next.delete(id) : next.add(id); return next; }); }
  function selectAnchor(id: string) {
    setAnchorId(id);
    const scenario = data.manifest.export?.selectedScenarios.find((item) => item.anchorId === id);
    if (scenario) {
      setGateIds(new Set(scenario.discoveryGateIds ?? [scenario.gateId, ...scenario.displayParentGateIds]));
      setSpotlight(scenario.gateId);
      setSelectedComponent(null);
      setSelectedEdge(null);
    }
  }
  function openMeasuredScenario(id: string) {
    setDictionaryGate(null);
    setExpandedCandidateId(null);
    selectAnchor(id);
    setGateQuery("");
    setThreshold(0);
    setRepresentativeOnly(false);
    setTab("details");
    setNaturalView("graphs");
  }
  function openSearchedGate(id: string) {
    setDictionaryGate(null);
    setExpandedCandidateId(null);
    setNaturalView("graphs");
    spotlightGate(id);
  }
  function openExpandedCandidate(id: string) {
    if (!getExpandedCandidate(id)) return;
    setDictionaryGate(null);
    setExpandedCandidateId(id);
    setNaturalView("graphs");
    setCircuitView("natural");
  }
  function openDictionaryGate(id: string) {
    setExpandedCandidateId(null);
    setDictionaryGate(id);
    setNaturalView("graphs");
  }
  function togglePinnedComponent(id: string) { setPinnedComponentIds((old) => old.includes(id) ? old.filter((item) => item !== id) : [...old, id]); }
  function togglePinnedEdge(id: string) { setPinnedEdgeIds((old) => old.includes(id) ? old.filter((item) => item !== id) : [...old, id]); }

  if (circuitView === "gemma-uab-100m") return <div className="uw-shell uw-shell--open-ended">
    <WorkbenchHeader title="Circuit Workbench" view="gemma-uab-100m"
      onChangeView={setCircuitView} onOpenCandidate={openExpandedCandidate} />
    <Suspense fallback={<p role="status">Loading Gemma UAB measurements…</p>}><GemmaUab100M /></Suspense>
  </div>;
  if (circuitView === "experiment-d") return <div className="uw-shell uw-shell--open-ended">
    <WorkbenchHeader title="Circuit Workbench" view="experiment-d"
      onChangeView={setCircuitView} onOpenCandidate={openExpandedCandidate} />
    <Suspense fallback={<p role="status">Loading Experiment D…</p>}><ExperimentD /></Suspense>
  </div>;
  if (circuitView === "experiment-c") return <div className="uw-shell uw-shell--open-ended">
    <WorkbenchHeader title="Circuit Workbench" view="experiment-c"
      onChangeView={setCircuitView} onOpenCandidate={openExpandedCandidate} />
    <Suspense fallback={<p role="status">Loading Experiment C…</p>}><ExperimentC /></Suspense>
  </div>;
  if (circuitView === "layer-coherence") return <div className="uw-shell uw-shell--open-ended">
    <WorkbenchHeader title="Circuit Workbench" view="layer-coherence" checkpoint={naturalCheckpoint}
      onChangeView={setCircuitView} onOpenCandidate={openExpandedCandidate} />
    <Suspense fallback={<p role="status">Loading Layer Functional Coherence…</p>}><LayerFunctionalCoherence /></Suspense>
  </div>;
  if (circuitView === "open-ended") return <div className="uw-shell uw-shell--open-ended">
    <WorkbenchHeader title="Circuit Workbench" view="open-ended" checkpoint={naturalCheckpoint}
      onChangeView={setCircuitView} onOpenCandidate={openExpandedCandidate} />
    <Suspense fallback={<p role="status">Loading Open-ended Discovery…</p>}><OpenEndedDiscovery /></Suspense>
  </div>;
  if (circuitView === "induction") return <Suspense fallback={<div className="uw-shell">
    <WorkbenchHeader title="Induction Gate Explorer" view="induction" onChangeView={setCircuitView}
      onOpenCandidate={openExpandedCandidate} />
    <p className="uw-empty" role="status">Loading measured Induction data…</p>
  </div>}>
    <InductionGateExplorer onCircuitView={setCircuitView} onOpenCandidate={openExpandedCandidate} Graph={ModelGraph} />
  </Suspense>;
  if (circuitView === "negation") return <NegationGateExplorer onCircuitView={setCircuitView} onOpenCandidate={openExpandedCandidate} Graph={ModelGraph} />;

  return <div className="uw-shell">
    <WorkbenchHeader title="Circuit Workbench" view="natural" onChangeView={setCircuitView}
      checkpoint={naturalCheckpoint} onOpenCandidate={openExpandedCandidate} />
    <nav className="uw-data-switch" aria-label="Natural Validation views">
      {naturalViews.map(([view, label]) => <button key={view} type="button"
        aria-pressed={naturalView === view} className={naturalView === view ? "active" : ""}
        onClick={() => setNaturalView(view)}>{label}</button>)}
    </nav>
    {naturalView === "summary" && <MeasuredSummary onExplore={() => setNaturalView("graphs")} />}
    {naturalView === "discovery" && <DiscoveredCircuits checkpoint={naturalCheckpoint} Graph={ModelGraph} />}
    {naturalView === "semantic" && <SemanticDiscoveryRevision checkpoint={naturalCheckpoint} Graph={ModelGraph}
        legacy={<SemanticDiscovery checkpoint={naturalCheckpoint} Graph={ModelGraph} />} />}
    {naturalView === "supernodes" && <Suspense fallback={<p role="status">Loading Semantic Supernode Discovery…</p>}>
      <SemanticSupernodeDiscovery checkpoint={naturalCheckpoint} Graph={ModelGraph} onBaseline={() => setNaturalView("semantic")} />
    </Suspense>}
    {naturalView === "graphs" && <>
    <NaturalValidationScenarios manifest={data.manifest} activeAnchorId={dictionaryGate || expandedCandidate ? null : anchorId}
      onSelect={openMeasuredScenario} query={gateQuery} onQueryChange={setGateQuery}
      matchingGates={gateQuery.trim() ? matchingGates.map(({ id }) => id) : []} onOpenGate={openSearchedGate}
      activeCandidateId={expandedCandidateId} onOpenCandidate={openExpandedCandidate}
      dictionary={dictionary} dictionaryError={dictionaryAsset?.error ?? dictionaryResult.error}
      activeDictionaryGate={dictionaryGate} onOpenDictionaryGate={openDictionaryGate} />
    {dictionaryGate ? dictionary
      ? <DictionaryNaturalValidationGraph key={dictionaryGate} gate={dictionaryGate} index={dictionary} Graph={ModelGraph} onExploreGate={openDictionaryGate} />
      : <p className="uw-empty" role="status">{dictionaryAsset?.error ?? dictionaryResult.error ?? "Loading measured dictionary…"}</p>
      : expandedCandidate ? <ExpandedNaturalValidationGraph key={expandedCandidate.id} candidate={expandedCandidate} Graph={ModelGraph} />
      : <>
    <div className="uw-warning"><strong>SAVED DEPENDENCY GRAPHS</strong> Explore saved components and parent sets at measured token positions. Each edge is a local Taylor estimate.</div>
    <section className="uw-controls">
      <div className="uw-control-group uw-gates"><label>SHARED GATES <b>{gateIds.size} selected</b>{spotlight && <em>Spotlight: {spotlight}</em>}</label>
        <small>{matchingGates.length} of {data.gates.length} bundled starter gates</small>
        <div>{matchingGates.map((gate) => { const selected = gateIds.has(gate.id); return <button key={gate.id} aria-pressed={selected} aria-label={`${selected ? "Selected" : "Available"} gate ${gate.id}${spotlight === gate.id ? ", spotlighted" : ""}`} className={`${selected ? "selected" : "available"} ${spotlight === gate.id ? "spotlit" : ""}`} style={{ "--gate": gateColors[gate.id] } as React.CSSProperties} onClick={() => spotlightGate(gate.id)}><ResearchGateLabel checkpoint={naturalCheckpoint} gateId={gate.id} /><span title={selected ? "Remove from selection" : "Add to selection"} onClick={(event) => { event.stopPropagation(); toggleGate(gate.id); if (selected && spotlight === gate.id) setSpotlight(null); }}>{selected ? "×" : "+"}</span></button>; })}</div>
        {!matchingGates.length && <small role="status">No matching gate in this measured subset.</small>}
        <small className="uw-gate-color-note"><b>Color = shared-gate identity only.</b> Parent/child status appears as P/C hop badges after selecting a component.</small><button className="uw-text-button" onClick={() => { setGateIds(new Set()); setSpotlight(null); setSelectedComponent(null); setSelectedEdge(null); }}>Clear selection</button></div>
      <div className="uw-control-group"><label>MODELS</label>{data.models.map((model) => <label className="uw-check" key={model.id}><input type="checkbox" checked={modelIds.has(model.id)} onChange={() => toggleModel(model.id)} />{model.label.split(" ").slice(0, 2).join(" ")}</label>)}</div>
      <div className="uw-control-group"><label htmlFor="uw-anchor">ANCHOR</label><select id="uw-anchor" aria-label="Aligned anchor" value={anchorId} onChange={(event) => selectAnchor(event.target.value)}>{data.anchors.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}</select><small>Measured canonical anchor identity; original text was not retained in the edge artifact.</small></div>
      <div className="uw-control-group uw-display-control"><label>DISPLAY</label><label className="uw-check"><input type="checkbox" checked={representativeOnly} onChange={(event) => setRepresentativeOnly(event.target.checked)} />Representative only</label><label className="uw-threshold-label">Minimum normalized w <output>{formatEdgeMagnitude(threshold)}</output><input aria-label="Minimum normalized edge magnitude" aria-valuetext={formatEdgeMagnitude(threshold)} type="range" min="0" max={thresholdScale.maximum || thresholdScale.step} step={thresholdScale.step} value={threshold} disabled={thresholdScale.count === 0} onChange={(event) => setThreshold(Number(event.target.value))} /></label><div className="uw-threshold-presets"><button onClick={() => setThreshold(0)}>All</button><button disabled={!thresholdScale.count} onClick={() => setThreshold(thresholdScale.median)}>≥ median</button><button disabled={!thresholdScale.count} onClick={() => setThreshold(thresholdScale.upperQuartile)}>Top 25%</button></div><small>{visibleEdges.length}/{thresholdScale.count} edges · range 0–{formatEdgeMagnitude(thresholdScale.maximum)} · step {formatEdgeMagnitude(thresholdScale.step)}</small></div>
    </section>
    <div className="uw-context"><button aria-label="Previous aligned anchor" title="Previous aligned anchor" onClick={() => selectAnchor(data.anchors[Math.max(0, data.anchors.findIndex((a) => a.id === anchorId) - 1)].id)}>‹</button><p>{anchor.text}</p><span>{spotlight ? anchor.firingGateIds?.includes(spotlight) ? "Natural binary firing: yes · continuous g^s unavailable" : "No firing label stored for this gate/anchor" : "Select a gate"}</span><button aria-label="Next aligned anchor" title="Next aligned anchor" onClick={() => selectAnchor(data.anchors[Math.min(data.anchors.length - 1, data.anchors.findIndex((a) => a.id === anchorId) + 1)].id)}>›</button></div>
    <main className="uw-main">
      <section className="uw-graph-area">
        <div className="uw-graph-toolbar">
          <div className="uw-segment">{(["parents", "children", "both"] as TraceDirection[]).map((value) => <button className={direction === value ? "active" : ""} onClick={() => setDirection(value)} key={value}>{value.toUpperCase()}</button>)}</div>
          <label>Depth <select aria-label="Traversal depth" value={depth} onChange={(event) => setDepth(Number(event.target.value))}><option>1</option><option>2</option><option>3</option></select></label>
          <label>Width <select aria-label="Edge width scale" value={widthScale} onChange={(event) => setWidthScale(event.target.value as typeof widthScale)}><option value="linear">Linear</option><option value="sqrt">Square root</option><option value="log">Logarithmic</option></select></label>
          <button onClick={() => { setSelectedComponent(null); setSelectedEdge(null); }}>Restore graph</button>
          <span>Full subset: {visibleComponents.length} components · {visibleEdges.length} displayed edges{trace && <> | Current trace: {trace.nodes.size} components · {trace.edges.size} edges</>}</span>
        </div>
        <div className="uw-graph-key"><span><i className="gate-fill" />Fill color = shared gate</span><span><i className="selection-ring" />Ring = selected component</span><span><b>P1</b>/<b>C1</b> = parent/child hop</span><span>Dimmed = outside current trace</span></div>
        {visibleEdges.length === 0 && <div className="uw-edge-state">{anchorEdgeRecords.length === 0 ? "Missing: no edge records exist for this selection and anchor." : anchorEdgeRecords.every((item) => item.normalizedMagnitude === 0) ? "Valid zero: edge records were measured, but all normalized magnitudes are exactly zero." : `Filtered: ${anchorEdgeRecords.length} measured edge records are below the current threshold ${formatEdgeMagnitude(threshold)}.`}</div>}
        <div className="uw-panels">{data.models.filter((model) => modelIds.has(model.id)).map((model) => <ModelGraph key={model.id} modelId={model.id} components={visibleComponents.filter((item) => item.modelId === model.id)} edges={visibleEdges.filter((item) => item.modelId === model.id)} spotlight={spotlight} selectedComponent={selectedComponent} selectedEdge={selectedEdge} trace={trace} direction={direction} widthScale={widthScale} annotationCheckpoint={naturalCheckpoint} compositionMeasurement={naturalMeasurement} onComponent={(id) => { setSelectedComponent(id); setSelectedEdge(null); setTab("details"); }} onEdge={(id) => { setSelectedEdge(id); setTab("details"); }} />)}</div>
        {visibleComponents.length === 0 && <div className="uw-empty">Select at least one gate and model to materialize a bounded graph subset.</div>}
      </section>
      <aside className="uw-inspector">
        <div className="uw-tabs"><button className={tab === "details" ? "active" : ""} onClick={() => setTab("details")}>Details</button><button className={tab === "examples" ? "active" : ""} onClick={() => setTab("examples")}>Examples</button><button className={tab === "locator" ? "active" : ""} onClick={() => setTab("locator")}>Locator</button><button className={tab === "parents" ? "active" : ""} onClick={() => setTab("parents")}>Parents</button><button className={tab === "pinned" ? "active" : ""} onClick={() => setTab("pinned")}>Pinned {pinnedComponentIds.length + pinnedEdgeIds.length}</button><button className={tab === "notes" ? "active" : ""} onClick={() => setTab("notes")}>Notes {hypotheses.length}</button></div>
        {tab === "details" && <Details edge={edge} component={component} anchorId={anchorId} trace={trace} direction={direction} depth={depth} edges={visibleEdges} componentPinned={component ? pinnedComponentIds.includes(component.id) : false} edgePinned={edge ? pinnedEdgeIds.includes(edge.id) : false} onPinComponent={togglePinnedComponent} onPinEdge={togglePinnedEdge} onSelectEdge={(id) => setSelectedEdge(id)} />}
        {tab === "details" && component && <CircuitCaptureButton checkpoint={naturalCheckpoint} id={component.id} measurement={naturalMeasurement} />}
        {tab === "details" && component && <ComponentComputationInspector id={component.id}
          checkpoint={naturalCheckpoint} anchor={anchorId} measurement={naturalMeasurement}
          token={{ beta: component.beta, representative: component.representative }} />}
        {tab === "examples" && <ActivationExamples gateId={inspectedGateId} />}
        {tab === "locator" && <Locator gateId={spotlight} modelIds={modelIds} selected={selectedComponent} onSelect={(id) => { setSelectedComponent(id); setTab("details"); }} />}
        {tab === "parents" && <ParentComparison gateId={spotlight} anchorId={anchorId} modelIds={modelIds} />}
        {tab === "pinned" && <PinnedSubgraph componentIds={pinnedComponentIds} edgeIds={pinnedEdgeIds} onSelectComponent={(id) => { setSelectedComponent(id); setSelectedEdge(null); setTab("details"); }} onSelectEdge={(id) => { setSelectedEdge(id); setTab("details"); }} onRemoveComponent={togglePinnedComponent} onRemoveEdge={togglePinnedEdge} />}
        {(tab === "details" || tab === "notes") && noteEditor}
        {tab === "notes" && <div className="uw-notes">
          {hypotheses.length > 0 && <details><summary>Legacy view notes · {hypotheses.length}</summary>
            {hypotheses.map((item) => <article key={item.id}><span>{item.status}</span><strong>{item.title}</strong>
              <p>{item.notes}</p><small>{item.gateIds.join(", ")} · {item.anchorId}</small>
            </article>)}
          </details>}
        </div>}
      </aside>
    </main>
    <CircuitCompositionExplorer checkpoint={naturalCheckpoint} measurement={naturalMeasurement} />
    <details className="uw-provenance-drawer"><summary>Experimental provenance</summary><dl><dt>Dataset</dt><dd>{data.manifest.dataset.id}@{data.manifest.dataset.revision}</dd><dt>Graph split</dt><dd>{data.manifest.dataset.splitPolicy}</dd><dt>Parent backend</dt><dd>job {data.manifest.export?.parentBackend?.slurmJobId} · {data.manifest.export?.parentBackend?.parentRows.toLocaleString()} stored parent rows · K={data.manifest.export?.parentBackend?.rule.k_par}, τ={data.manifest.export?.parentBackend?.rule.tau}</dd><dt>Activation examples</dt><dd>{data.manifest.export?.activationExamples?.experimentFamily} · split {data.manifest.export?.activationExamples?.selectedSplit} · independent graph anchors</dd><dt>Source</dt><dd>{data.manifest.sourceRevision}</dd><dt>Config</dt><dd>{data.manifest.trainingConfig}</dd><dt>Specification</dt><dd>{data.manifest.specification.path} · SHA-256 {data.manifest.specification.sha256}</dd><dt>Screening</dt><dd>β · K_rep={data.manifest.screening.kRep} · τ_rep={data.manifest.screening.tauRep}</dd><dt>Bundle selection</dt><dd>{data.manifest.export?.selectionRule}</dd><dt>Graph bound</dt><dd>{data.manifest.export?.graphBound}</dd><dt>Verification</dt><dd>{data.manifest.export?.verification}</dd>{data.models.map((model) => <Fragment key={model.id}><dt>{model.id} tokenizer</dt><dd>{model.tokenizer}</dd></Fragment>)}</dl></details>
    <footer className="uw-footer"><span>Display is bounded to selected gates/models/anchor; no cross-model dependency edges are rendered.</span><span>Config: {data.manifest.trainingConfig}</span></footer></>}
    </>}
  </div>;
}

function MeasuredSummary({ onExplore }: { onExplore: () => void }) {
  const artifact = measuredValidationArtifact;
  const e = artifact.evaluation;
  return <main className="uw-measured">
    <section className="uw-measured-hero"><div><span className="uw-eyebrow">MEASURED POST-HOC VALIDATION ARTIFACT</span><h2>{artifact.experimentId}</h2><p>Parent sets measured with the ASPD v3.1 500M checkpoint. The table summarizes how much the three models agree.</p></div><div className="uw-run-state"><strong>Validation result</strong><span>Checkpoint step {artifact.checkpoint.step.toLocaleString()}</span><code>{artifact.sourceCommit.slice(0, 12)}</code></div></section>
    <section className="uw-stat-grid"><Metric label="Aligned importance anchors" value={e.importanceAnchors.toLocaleString()} /><Metric label="Screened gates" value={e.screenedGates.toLocaleString()} /><Metric label="Compared gates" value={e.comparedGates.toLocaleString()} /><Metric label="Dependency edge records" value={e.edgeRecords.toLocaleString()} /><Metric label="Pair comparisons" value={e.pairComparisons.toLocaleString()} /><Metric label="Raw tensors on HiPerGator" value={formatBytes(artifact.rawArtifactBytes)} /></section>
    <section className="uw-measured-grid"><article><header><div><span className="uw-eyebrow">CROSS-MODEL SUMMARY</span><h3>Parent identity and distribution</h3></div><small>Anchor-weighted descriptive means</small></header><div className="uw-results-table"><div className="head"><span>Model pair</span><span>Jaccard</span><span>TV</span><span>Valid TV rows</span></div>{artifact.pairs.map((pair) => <div key={pair.modelPair}><strong>{modelPairLabel(pair.modelPair)}</strong><span>{pair.jaccard.toFixed(3)}</span><span>{pair.totalVariation.toFixed(3)}</span><span>{pair.validTvRows.toLocaleString()}</span></div>)}</div><p className="uw-caution">Jaccard is the fraction of parent gates shared by both models, out of all their parent gates. TV shows how differently the models weight their parents.</p></article>
      <aside><span className="uw-eyebrow">MEASURED GRAPH AVAILABLE</span><h3>Open the measured graphs</h3><p>The interactive graph contains {data.components.length.toLocaleString()} measured components and {data.edges.length.toLocaleString()} stored parent edges from the saved parent sets. The displayed S and π come from the analysis. Gate-firing examples use a separate test split.</p><dl><dt>Split</dt><dd>{e.split}</dd><dt>Parent backend</dt><dd>Slurm {data.manifest.export?.parentBackend?.slurmJobId}</dd><dt>Stored parent rows</dt><dd>{data.manifest.export?.parentBackend?.parentRows.toLocaleString()}</dd><dt>Bundle</dt><dd>{data.manifest.datasetId}</dd><dt>Excluded gates</dt><dd>{artifact.excludedZeroEdgeFiringGates.join(", ")} — no natural firing in the disjoint edge split</dd><dt>Profile revision</dt><dd><code>{data.manifest.export?.parentBackend?.sourceRevision.slice(0, 12)}</code></dd><dt>Training config hash</dt><dd><code>{artifact.checkpoint.trainingConfigSha256}</code></dd></dl><button onClick={onExplore}>Open measured graph subset →</button></aside>
    </section>
    <section className="uw-measured-boundary"><strong>Scientific status</strong><span>{artifact.summaryStatus.replaceAll("_", " ")}</span><p>Taylor and exact ablation agreed on the sign in 56 of 56 Gemma checks. Effect sizes and multi-step paths remain unvalidated.</p></section>
  </main>;
}

function Metric({ label, value }: { label: string; value: string }) {
  return <article><span>{label}</span><strong>{value}</strong></article>;
}

export function ModelGraph({ modelId, components, edges, spotlight, selectedComponent, selectedEdge, trace, direction, widthScale, onComponent, onEdge, colors, annotationCheckpoint, compositionMeasurement, markedEdges, pickPatternEdges }: { modelId: string; components: Component[]; edges: DependencyEdge[]; spotlight: string | null; selectedComponent: string | null; selectedEdge: string | null; trace: ReturnType<typeof traceGraph> | null; direction: TraceDirection; widthScale: "linear" | "sqrt" | "log"; onComponent: (id: string) => void; onEdge: (id: string) => void; colors?: Record<string, string>; annotationCheckpoint?: string; compositionMeasurement?: Measurement; markedEdges?: ReadonlySet<string>; pickPatternEdges?: boolean }) {
  const arrowId = useId();
  const library = useCircuitLibrary();
  const drafted = annotationCheckpoint ? library?.drafts[annotationCheckpoint]?.components ?? [] : [];
  const { records } = useResearchNotes();
  const svgRef = useRef<SVGSVGElement>(null);
  const gateColors = colors ?? workbenchGateColors;
  const [viewBox, setViewBox] = useState<GraphViewBox>(DEFAULT_GRAPH_VIEWBOX);
  const drag = useRef<{ pointerId: number; clientX: number; clientY: number; origin: GraphViewBox } | null>(null);
  const model = data.models.find((item) => item.id === modelId)!;
  const positions = useMemo(() => new Map(components.map((component) => { const layerIndex = model.selectedLayers.indexOf(component.layer); const sameCell = components.filter((other) => other.layer === component.layer && other.matrix === component.matrix); const offset = sameCell.findIndex((other) => other.id === component.id); return [component.id, { x: 72 + layerIndex * 86 + offset * 13, y: 74 + ["Q", "K", "V", "O", "gate", "up", "down"].indexOf(component.matrix) * 58 + offset * 9 }]; })), [components, model]);
  function edgeWidth(value: number | null) { if (value === null) return 1; const scaled = widthScale === "linear" ? value : widthScale === "sqrt" ? Math.sqrt(value) : Math.log1p(value * 9) / Math.log(10); return 1 + scaled * 6; }
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const handleWheel = (event: WheelEvent) => {
      event.preventDefault();
      event.stopPropagation();
      const rect = svg.getBoundingClientRect();
      const anchorX = rect.width > 0 ? (event.clientX - rect.left) / rect.width : .5;
      const anchorY = rect.height > 0 ? (event.clientY - rect.top) / rect.height : .5;
      setViewBox((old) => zoomGraphViewBox(old, event.deltaY > 0 ? 1.12 : .89, anchorX, anchorY));
    };
    svg.addEventListener("wheel", handleWheel, { passive: false });
    return () => svg.removeEventListener("wheel", handleWheel);
  }, []);
  function stopDragging(target: SVGSVGElement, pointerId: number) {
    if (target.hasPointerCapture(pointerId)) target.releasePointerCapture(pointerId);
    drag.current = null;
  }
  return <article className="uw-model-panel"><header><div><span>{model.label}</span><small>{model.checkpoint}</small></div><button onClick={() => setViewBox(DEFAULT_GRAPH_VIEWBOX)}>Fit all</button></header><svg ref={svgRef} viewBox={`${viewBox.x} ${viewBox.y} ${viewBox.w} ${viewBox.h}`} onPointerDown={(event) => { if (event.button !== 0) return; event.preventDefault(); drag.current = { pointerId: event.pointerId, clientX: event.clientX, clientY: event.clientY, origin: viewBox }; event.currentTarget.setPointerCapture(event.pointerId); }} onPointerMove={(event) => { const currentDrag = drag.current; if (!currentDrag || currentDrag.pointerId !== event.pointerId) return; event.preventDefault(); const rect = event.currentTarget.getBoundingClientRect(); setViewBox(panGraphViewBox(currentDrag.origin, event.clientX - currentDrag.clientX, event.clientY - currentDrag.clientY, rect.width, rect.height)); }} onPointerUp={(event) => stopDragging(event.currentTarget, event.pointerId)} onPointerCancel={(event) => stopDragging(event.currentTarget, event.pointerId)} onLostPointerCapture={() => { drag.current = null; }} onDragStart={(event) => event.preventDefault()}>
    <defs><marker id={arrowId} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="context-stroke" /></marker></defs>
    {model.selectedLayers.map((layer, index) => <g key={layer}><line x1={72 + index * 86} y1="50" x2={72 + index * 86} y2="472" className="uw-layer-line" /><text x={72 + index * 86} y="28" className="uw-layer-label">L{layer}</text></g>)}
    {["Q", "K", "V", "O", "gate", "up", "down"].map((matrix, index) => <text key={matrix} x="15" y={79 + index * 58} className="uw-matrix-label">{matrix}</text>)}
    {pickPatternEdges && edges.map(edge => {
      const a = positions.get(edge.source), b = positions.get(edge.target);
      return a && b && <line key={edge.id} aria-hidden="true" className="uw-edge-hit"
        x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="transparent" strokeWidth={12} pointerEvents="stroke"
        onPointerDown={event => event.stopPropagation()} onClick={event => { event.stopPropagation(); onEdge(edge.id); }} />;
    })}
    {edges.map(edge => {
      const a = positions.get(edge.source), b = positions.get(edge.target);
      if (!a || !b) return null;
      const relevant = !selectedComponent || trace?.edges.has(edge.id);
      const measure = (value: number | null) => value === null ? "missing" : value.toFixed(4);
      const label = `${edge.source} to ${edge.target}; signed E ${measure(edge.signedEffect)}; normalized w ${measure(edge.normalizedMagnitude)}`;
      const marked = markedEdges?.has(edge.id);
      const sign = edge.signedEffect === null ? "unknown" : edge.signedEffect < 0 ? "negative" : "positive";
      const style = marked ? "pattern-marked" : markedEdges?.size ? "pattern-muted" : "";
      return <line key={edge.id} role="button" tabIndex={0} aria-label={label} aria-pressed={pickPatternEdges ? marked : undefined}
        x1={a.x} y1={a.y} x2={b.x} y2={b.y} markerEnd={`url(#${arrowId})`}
        className={`uw-edge ${sign} ${selectedEdge === edge.id ? "selected" : ""} ${relevant ? "" : "dim"} ${style}`}
        strokeWidth={edgeWidth(edge.normalizedMagnitude)} onKeyDown={event => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            onEdge(edge.id);
          }
        }} onPointerDown={event => event.stopPropagation()}
        onClick={event => { event.stopPropagation(); onEdge(edge.id); }} />;
    })}
    {components.map((component) => {
      const point = positions.get(component.id)!;
      const relevant = selectedComponent ? Boolean(trace?.nodes.has(component.id)) : (!spotlight || component.gateId === spotlight);
      const distance = trace?.distance.get(component.id);
      const hopPrefix = direction === "parents" ? "P" : direction === "children" ? "C" : "H";
      const hopLabel = distance !== undefined && distance > 0 ? `${hopPrefix}${distance}` : null;
      const measure = (value: number | null) => value === null ? "missing" : value.toFixed(3);
      const identity = `${component.gateId}, ${model.label}, layer ${component.layer}, matrix ${component.matrix}, beta ${measure(component.beta)}, rho ${measure(component.rho)}${hopLabel ? `, trace ${hopLabel}` : ""}`;
      const notes = annotationCheckpoint
        ? selectionNotes(records, notesForSelection(annotationCheckpoint, component.gateId, component.modelId, component)) : [];
      const status = notes[0]?.fields.status;
      const statusText = status ? `${SCOPE_LABEL[notes[0].target.scope]} · ${status}` : "";
      const label = notes.find(({ fields }) => fields.label.trim())?.fields.label.trim();
      const shortLabel = label && (label.length <= 24 ? label : `${label.slice(0, 23)}…`);
      const tooltip = [identity, ...notes.map(({ target, fields }) =>
        `${SCOPE_LABEL[target.scope]} · ${fields.status}${fields.label ? ` · ${fields.label}` : ""}${fields.hypothesis ? `\nHypothesis: ${fields.hypothesis}` : ""}`
      )].join("\n");
      const nodeRadius = component.representative ? 12 : 9;
      return <g key={component.id} role="button" tabIndex={0}
        aria-label={[identity, label, statusText].filter(Boolean).join(", ")}
        transform={`translate(${point.x} ${point.y})`}
        className={`uw-node ${relevant ? "" : "dim"} ${selectedComponent === component.id ? "selected" : ""} ${drafted.includes(component.id) ? "cc-drafted" : ""}`}
        onPointerDown={(event) => event.stopPropagation()}
        onKeyDown={(event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            if (event.shiftKey && library && annotationCheckpoint) library.toggle(annotationCheckpoint, component.id, compositionMeasurement);
            else onComponent(component.id);
          }
        }}
        onClick={event => {
          if (event.shiftKey && library && annotationCheckpoint) library.toggle(annotationCheckpoint, component.id, compositionMeasurement);
          else onComponent(component.id);
        }}>
        <circle r={nodeRadius} fill={gateColors[component.gateId] ?? "#8fa1b8"} />
        <circle r={nodeRadius + 4} className="uw-node-ring" />
        <text y="4">{component.gateId.split(":")[1]}</text>
        {hopLabel && <g className="uw-hop-badge" transform="translate(14 -15)">
          <rect x="-7" y="-8" width="16" height="12" rx="3" /><text x="1" y="1">{hopLabel}</text>
        </g>}
        {status && <circle className={`rn-node-dot ${status !== "Unreviewed" ? "reviewed" : ""}`} cx={-nodeRadius} cy={-nodeRadius} r="3.2" />}
        {shortLabel && <text y={nodeRadius + 10} className="rn-node-label">{component.gateId} · {shortLabel}</text>}
        {status && <text y={nodeRadius + (shortLabel ? 19 : 10)} className="rn-node-status">{statusText}</text>}
        <title>{tooltip}</title>
      </g>;
    })}
  </svg><div className="uw-legend"><span><i className="positive" />positive E</span><span><i className="negative" />negative E</span><span><b>◎</b> representative</span><span><b className="uw-color-dot" />fill = gate identity</span><span>Wheel zoom · drag background to pan</span></div></article>;
}

function ActivationExamples({ gateId }: { gateId: string | null }) {
  const [view, setView] = useState<ActivationContextView>("snippet");
  const [tokenFormat, setTokenFormat] = useState<"formatted" | "raw">("formatted");
  const [preserveBreaks, setPreserveBreaks] = useState(true);
  if (!gateId) return <div className="uw-empty">Spotlight a gate or select a component to inspect natural firing contexts.</div>;
  const record = data.activationExamples?.find((item) => item.gateId === gateId);
  const provenance = data.manifest.export?.activationExamples;
  if (!record || record.examples.length === 0) return <div className="uw-empty">No saved natural firing contexts are available for {gateId}.</div>;
  const featureMaximum = Math.max(...record.examples.flatMap((example) => example.activations), 1e-9);
  return <div className="uw-examples">
    <span className="uw-eyebrow">NATURAL SHARED-GATE FIRINGS · TEST SPLIT</span>
    <h2>{gateId} activation examples</h2>
    <p>Each colored span is one exact Gemma tokenizer position. Green intensity uses one shared scale across all examples for this gate; it shows measured continuous g<sup>s</sup>, not semantic similarity or causal importance.</p>
    <div className="uw-example-controls" aria-label="Activation example display controls">
      <div className="uw-segment">{(["stacked", "snippet", "full"] as ActivationContextView[]).map((value) => <button className={view === value ? "active" : ""} key={value} onClick={() => setView(value)}>{value === "full" ? "FULL WINDOW" : value.toUpperCase()}</button>)}</div>
      <div className="uw-segment"><button className={tokenFormat === "formatted" ? "active" : ""} onClick={() => setTokenFormat("formatted")}>FORMATTED</button><button className={tokenFormat === "raw" ? "active" : ""} onClick={() => setTokenFormat("raw")}>RAW PIECES</button></div>
      <label className="uw-check"><input type="checkbox" checked={preserveBreaks} onChange={(event) => setPreserveBreaks(event.target.checked)} />Line breaks</label>
    </div>
    <div className="uw-token-legend"><span className="uw-intensity-scale"><small>0</small><i className="gradient" /><small>{featureMaximum.toFixed(3)}</small>linear continuous g<sup>s</sup></span><span><i className="support" />natural selected support g=1</span><span><i className="center" />recorded peak firing</span><span><i className="zero" />measured zero</span></div>
    <div className="uw-example-boundary"><strong>Gemma display-token projection</strong><span>{provenance?.displayTokenizer.modelId}@{provenance?.displayTokenizer.revision.slice(0, 12)} · position-aligned token IDs, g<sup>s</sup>, and support. These contexts are separate from the selected contribution-graph anchor.</span></div>
    {record.examples.map((example, index) => {
      const { start, end } = activationWindow(example, view);
      const visiblePositions = Array.from({ length: end - start }, (_, offset) => start + offset);
      const positiveCount = example.activations.filter((activation) => activation > 0).length;
      return <article key={example.anchorId} className={`uw-example-card ${view === "stacked" ? "compact" : ""}`}>
        <header><div><strong>Example {index + 1}</strong><small>{example.sourceGroup}</small></div><span>peak g<sup>s</sup> = {example.activation.toFixed(4)}</span></header>
        <div className={`uw-token-context ${tokenFormat} ${preserveBreaks ? "preserve-breaks" : "inline-breaks"}`} aria-label={`${example.activations.length}-position Gemma activation window; recorded firing at position ${example.centerPosition}`}>
          {start > 0 && <b className="uw-context-boundary">… {start} hidden ›</b>}
          {visiblePositions.map((position) => {
            const activation = example.activations[position];
            const firing = example.firings[position];
            const center = position === example.centerPosition;
            const rawPiece = example.tokenPieces[position];
            const formattedText = example.tokenTexts[position];
            const label = displayToken(formattedText, rawPiece, tokenFormat, preserveBreaks);
            const tooltip = [`formatted text: ${JSON.stringify(formattedText)}`, `raw tokenizer piece: ${JSON.stringify(rawPiece)}`, `token id: ${example.tokenIds[position]}`, `window position: ${position}`, `continuous g^s: ${activation}`, `selected support g: ${firing ? 1 : 0}`, center ? "recorded peak firing: yes" : "recorded peak firing: no"].join("\n");
            return <span key={`${position}-${example.tokenIds[position]}`} className={`uw-activation-token ${activation > 0 ? "positive" : "measured-zero"} ${firing ? "selected-support" : ""} ${center ? "center" : ""}`} style={{ "--activation-opacity": activationOpacity(activation, featureMaximum) } as React.CSSProperties} title={tooltip} aria-label={tooltip}>{label}</span>;
          })}
          {end < example.activations.length && <b className="uw-context-boundary">‹ {example.activations.length - end} hidden …</b>}
        </div>
        <small className="uw-example-summary">{positiveCount}/{example.activations.length} positions have positive selected g<sup>s</sup> · showing {start + 1}–{end} · center {example.centerPosition + 1}</small>
        {view !== "stacked" && <dl><dt>Source</dt><dd>{example.sourceGroup}</dd><dt>Document</dt><dd>{example.documentId.slice(0, 16)}…</dd><dt>Anchor</dt><dd>{example.anchorId.slice(0, 16)}…</dd></dl>}
        {view === "full" && <details className="uw-decoded-context"><summary>Original decoded context</summary><blockquote>{example.context}</blockquote></details>}
      </article>;
    })}
    <p className="uw-caution">Natural binary support g and continuous g<sup>s</sup> remain distinct. Matching color means the same shared feature has a similar saved activation on the Gemma display axis; it does not establish equivalent tokens across Gemma, SmolLM2, and Granite. Source: {provenance?.experimentFamily}, checkpoint step {provenance?.checkpointStep}, split {provenance?.selectedSplit}.</p>
  </div>;
}

function displayToken(text: string, rawPiece: string, format: "formatted" | "raw", preserveBreaks: boolean) {
  if (format === "raw") return rawPiece.replaceAll("\n", "↵").replaceAll("\t", "⇥") || "∅";
  const visible = text.replaceAll("\t", preserveBreaks ? "⇥\t" : "⇥").replaceAll("\n", preserveBreaks ? "↵\n" : "↵");
  return visible || (rawPiece.startsWith("<") ? `‹${rawPiece.slice(1, -1)}›` : "∅");
}

function Details({ edge, component, anchorId, trace, direction, depth, edges, componentPinned, edgePinned, onPinComponent, onPinEdge, onSelectEdge }: { edge: DependencyEdge | null; component: Component | null; anchorId: string; trace: ReturnType<typeof traceGraph> | null; direction: TraceDirection; depth: number; edges: DependencyEdge[]; componentPinned: boolean; edgePinned: boolean; onPinComponent: (id: string) => void; onPinEdge: (id: string) => void; onSelectEdge: (id: string) => void }) {
  if (edge) { const source = data.components.find((item) => item.id === edge.source); const target = data.components.find((item) => item.id === edge.target); const name = (item: Component | undefined) => item ? `${item.gateId} · ${item.modelId} · L${item.layer}/${item.matrix} · ${item.id.split("/").at(-1)}` : "Unknown component"; return <div className="uw-detail"><span className="uw-eyebrow">DEPENDENCY EDGE · {edge.evidence}</span><h2>{name(source)} → {name(target)}</h2><button className="uw-pin-action" aria-pressed={edgePinned} onClick={() => onPinEdge(edge.id)}>{edgePinned ? "Remove pinned edge" : "Pin edge"}</button><dl><dt>Anchor</dt><dd>{anchorId}</dd><dt>Signed E</dt><dd className={edge.signedEffect !== null && edge.signedEffect < 0 ? "neg" : "pos"}>{edge.signedEffect?.toFixed(4) ?? "Missing"}</dd><dt>Normalized w</dt><dd>{edge.normalizedMagnitude?.toFixed(4) ?? "Missing"}</dd><dt>Upstream coefficient</dt><dd>{edge.upstreamCoefficient?.toFixed(4) ?? "Unavailable — not stored separately"}</dd><dt>Gradient</dt><dd>{edge.gradient?.toFixed(4) ?? "Unavailable — not stored separately"}</dd><dt>Normalization</dt><dd>{edge.normalization}</dd><dt>Exact intervention</dt><dd>{edge.evidence === "intervention-available" ? "A matched exact-ablation record is available" : "Not included for this exported edge"}</dd></dl><p className="uw-caution">Signed E is a measured first-order Taylor attribution on this anchor; it is not general causal validation.</p></div>; }
  if (component) { const incoming = edges.filter((item) => item.target === component.id).sort((a, b) => (b.normalizedMagnitude ?? -1) - (a.normalizedMagnitude ?? -1)); const outgoing = edges.filter((item) => item.source === component.id).sort((a, b) => (b.normalizedMagnitude ?? -1) - (a.normalizedMagnitude ?? -1)); return <div className="uw-detail"><span className="uw-eyebrow">RANK-ONE COMPONENT</span><h2>{component.gateId} · {component.modelId}</h2><button className="uw-pin-action" aria-pressed={componentPinned} onClick={() => onPinComponent(component.id)}>{componentPinned ? "Remove pinned component" : "Pin component"}</button>{trace && <div className="uw-trace-summary"><strong>{direction.toUpperCase()} · depth {depth}</strong><span>{trace.nodes.size - 1} related components · {trace.edges.size} directed edges</span></div>}<dl><dt>Component ID</dt><dd>{component.id}</dd><dt>Location</dt><dd>Layer {component.layer} · {component.matrix}</dd><dt>β</dt><dd>{component.beta?.toFixed(3) ?? "Missing"}</dd><dt>ρ</dt><dd>{component.rho?.toFixed(3) ?? "Missing"}</dd><dt>Representative</dt><dd>{component.representative ? "Yes" : "No — retained in all-components view"}</dd></dl><ConnectionList title="Direct incoming" edges={incoming} otherEnd="source" onSelect={onSelectEdge} /><ConnectionList title="Direct outgoing" edges={outgoing} otherEnd="target" onSelect={onSelectEdge} /></div>; }
  return <div className="uw-detail"><span className="uw-eyebrow">INSPECTION</span><h2>Select a component or edge</h2><p>Component selection reveals its measured neighborhood. Edge selection preserves signed E and normalized w as distinct values.</p><div className="uw-method"><strong>Scientific boundary</strong><p>Shared gate identity establishes correspondence, not a universal mechanism and not one-to-one component matching.</p></div></div>;
}

function ConnectionList({ title, edges, otherEnd, onSelect }: { title: string; edges: DependencyEdge[]; otherEnd: "source" | "target"; onSelect: (id: string) => void }) {
  return <section className="uw-connections"><header><strong>{title}</strong><span>{edges.length}</span></header>{edges.length === 0 ? <p>No displayed direct edges at this anchor and threshold.</p> : edges.map((edge, index) => { const other = data.components.find((item) => item.id === edge[otherEnd]); return <button key={edge.id} onClick={() => onSelect(edge.id)}><b>{index + 1}</b><span>{other ? `${other.gateId} · L${other.layer}/${other.matrix}` : edge[otherEnd]}</span><small className={edge.signedEffect !== null && edge.signedEffect < 0 ? "neg" : "pos"}>E {edge.signedEffect?.toFixed(3) ?? "Missing"}</small><strong>w {edge.normalizedMagnitude?.toFixed(3) ?? "Missing"}</strong></button>; })}</section>;
}

function PinnedSubgraph({ componentIds, edgeIds, onSelectComponent, onSelectEdge, onRemoveComponent, onRemoveEdge }: { componentIds: string[]; edgeIds: string[]; onSelectComponent: (id: string) => void; onSelectEdge: (id: string) => void; onRemoveComponent: (id: string) => void; onRemoveEdge: (id: string) => void }) {
  const components = componentIds.map((id) => data.components.find((item) => item.id === id)).filter((item): item is Component => Boolean(item));
  const edges = edgeIds.map((id) => data.edges.find((item) => item.id === id)).filter((item): item is DependencyEdge => Boolean(item));
  return <div className="uw-pinned"><span className="uw-eyebrow">RESEARCHER EVIDENCE SUBSET</span><h2>Pinned subgraph</h2><p>This is a researcher-curated view. Pinning does not create a dependency, aggregate components, or validate causality.</p>{components.length === 0 && edges.length === 0 ? <div className="uw-empty">Select a component or edge in Details, then pin it here.</div> : <><section><header><strong>Components</strong><span>{components.length}</span></header>{components.map((component) => <article key={component.id}><button onClick={() => onSelectComponent(component.id)}><strong>{component.gateId} · {component.modelId}</strong><small>L{component.layer}/{component.matrix} · β {component.beta?.toFixed(3) ?? "Missing"}</small></button><button aria-label={`Remove pinned component ${component.id}`} onClick={() => onRemoveComponent(component.id)}>×</button></article>)}</section><section><header><strong>Directed edges</strong><span>{edges.length}</span></header>{edges.map((edge) => <article key={edge.id}><button onClick={() => onSelectEdge(edge.id)}><strong>{data.components.find((item) => item.id === edge.source)?.gateId ?? edge.source} → {data.components.find((item) => item.id === edge.target)?.gateId ?? edge.target}</strong><small>E {edge.signedEffect?.toFixed(3) ?? "Missing"} · w {edge.normalizedMagnitude?.toFixed(3) ?? "Missing"} · {edge.anchorId}</small></button><button aria-label={`Remove pinned edge ${edge.id}`} onClick={() => onRemoveEdge(edge.id)}>×</button></article>)}</section></>}</div>;
}

function Locator({ gateId, modelIds, selected, onSelect }: { gateId: string | null; modelIds: Set<string>; selected: string | null; onSelect: (id: string) => void }) {
  if (!gateId) return <div className="uw-empty">Spotlight a gate to inspect component localization.</div>;
  const selectedModels = data.models.filter((model) => modelIds.has(model.id));
  return <div className="uw-locator"><h2>{gateId} component locator</h2><p className="uw-model-coverage">Models included ({selectedModels.length}/{data.models.length}): {selectedModels.map((model) => model.label).join(" · ") || "None"}</p><p className="uw-locator-legend">Cell metric: β (normalized component contribution). White inset = representative under imported β screening, K_rep={data.manifest.screening.kRep}, τ_rep={data.manifest.screening.tauRep}.</p>{selectedModels.map((model) => <section key={model.id}><strong>{model.label}</strong><div className="uw-heatmap"><span />{model.selectedLayers.map((layer) => <small key={layer}>L{layer}</small>)}{["Q", "K", "V", "O", "gate", "up", "down"].flatMap((matrix) => [<small key={`${matrix}-label`}>{matrix}</small>, ...model.selectedLayers.map((layer) => { const component = data.components.find((item) => item.modelId === model.id && item.gateId === gateId && item.layer === layer && item.matrix === matrix); return <button key={`${matrix}-${layer}`} aria-label={component ? `${model.label}, layer ${layer}, matrix ${matrix}, beta ${component.beta?.toFixed(3) ?? "missing"}, ${component.representative ? "representative" : "not representative"}` : `${model.label}, layer ${layer}, matrix ${matrix}, no component`} disabled={!component} className={component?.id === selected ? "selected" : component?.representative ? "representative" : ""} style={{ opacity: component ? .25 + (component.beta ?? 0) * .8 : .08 }} onClick={() => component && onSelect(component.id)} title={component ? `β ${component.beta}` : "No component"}>{component ? component.beta?.toFixed(2) : ""}</button>; })])}</div></section>)}</div>;
}

function ParentComparison({ gateId, anchorId, modelIds }: { gateId: string | null; anchorId: string; modelIds: Set<string> }) {
  if (!gateId) return <div className="uw-empty">Spotlight a downstream gate to compare parent-gate distributions.</div>;
  const selectedModels = data.models.filter((model) => modelIds.has(model.id));
  const rows = data.parentDistributions.filter((item) => item.gateId === gateId && item.anchorId === anchorId && modelIds.has(item.modelId));
  const pairs = rows.flatMap((left, index) => rows.slice(index + 1).map((right) => ({ left, right, jac: jaccard(left.values, right.values), tv: tvDistance(left.values, right.values) })));
  return <div className="uw-parent"><h2>{gateId} parent distributions</h2><p className="uw-model-coverage">Models included ({selectedModels.length}/{data.models.length}): {selectedModels.map((model) => model.label).join(" · ") || "None"}</p>{pairs.length ? <div className="uw-pairwise">{pairs.map((pair) => <div key={`${pair.left.modelId}-${pair.right.modelId}`}><strong>{pair.left.modelId} ↔ {pair.right.modelId}</strong><span>Jaccard {pair.jac === null ? "Undefined" : pair.jac.toFixed(3)}</span><span>TV {pair.tv === null ? "Undefined" : pair.tv.toFixed(3)}</span></div>)}</div> : <p className="uw-undefined">Select at least two models for pairwise comparison.</p>}{rows.map((row) => <section key={row.modelId}><header><strong>{row.modelId}</strong><span>M = {row.totalStrength?.toFixed(3) ?? "Missing"}</span></header>{row.status === "undefined" ? <p className="uw-undefined">Undefined — total parent strength is zero.</p> : Object.entries(row.values ?? {}).sort((a, b) => b[1] - a[1]).map(([gate, value]) => <button key={gate} style={{ "--value": value, "--gate": gateColors[gate] ?? "#789" } as React.CSSProperties}><span>{gate}</span><i /><b>{value.toFixed(3)}</b></button>)}</section>)}<p className="uw-caution">Jaccard compares parent identity; TV compares normalized distributions. Neither confirms universality.</p></div>;
}
