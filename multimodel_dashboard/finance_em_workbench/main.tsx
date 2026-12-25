import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  panGraphViewBox,
  zoomGraphViewBox,
  type GraphViewBox,
} from "../src/workbench/displayUtils";
import source from "./dataset.json";
import paired from "./paired_metrics.json";
import differential from "./delta_metrics.json";
import MeasuredPrompts from "./MeasuredPrompts";
import CircuitTrials from "./CircuitTrials";
import {pairBox, pairWidth, pairHeight, pairPosition, pairPath} from "./pair-layout";
import "./style.css";

type Fact = [string, string | number | boolean | null];
type Node = {
  id: string; label: string; detail: string; x: number; y: number;
  bank: string; feature: number | null; extra: Fact[];
};
type Edge = {
  id: string; source: string; target: string;
  kind: string; metric: string | null; value: number | null; detail: string; bend: number;
};
type Candidate = {
  id: string; title: string; summary: string; layer: number; pre: number; mid: number; kv: number;
  delta10: number; delta100: number; fires10: number; fires100: number;
  geometry: { equal_route_abs_cosine: number; sign_flip_in_routing_grid: boolean };
  nodes: Node[]; edges: Edge[]; topology: Record<string, unknown> | null;
};
function readFact(values: (Fact[1])[]): Fact {
  if (values.length !== 2 || typeof values[0] !== "string") {
    throw new Error("Malformed inspector fact");
  }
  return [values[0], values[1]];
}
const circuits: Candidate[] = source.cases.map(c => ({
  ...c, nodes:c.nodes.map(n=>({...n, extra:n.extra.map(readFact)})),
}));
const data = {...source, cases:circuits};
const keyPrefix = `aspd:${data.metadata.snapshot}:notes:`;
const startBox = { x: 0, y: 0, w: 1100, h: 375 };
const endpoint: Record<string,string> = {
  architecture:"Architectural route", geometry:"Operator geometry", local:"Local derivative",
};
const format = (x: Fact[1]) => x === null ? "Not measured" : typeof x === "number"
  ? Number.isInteger(x) ? x.toLocaleString("en-US") : x.toFixed(4)
  : typeof x === "boolean" ? x ? "Yes" : "No" : x;
const numeric = (n: number) => n.toFixed(4);
const initial = new URLSearchParams(location.hash.slice(1));
const validTab = (t: string | null) => t === "wide" ? "trials" :
  t === "prompts" || t === "compare" || t === "graph" || t === "pair" || t === "measured" || t === "trials" ? t : "delta";

function download(file: string, object: unknown) {
  const link = document.createElement("a");
  const url = URL.createObjectURL(new Blob([JSON.stringify(object, null, 2)], {type:"application/json"}));
  link.href = url;
  link.download = file;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function Graph({c, selected, onPick}: {
  c: Candidate; selected: string; onPick: (value: string) => void;
}) {
  const [box, setBox] = useState<GraphViewBox>(startBox);
  const [filter, setFilter] = useState<"all"|"geometry"|"local">("all");
  const [cutoff, setCutoff] = useState(0);
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<{id:number; x:number;y:number; origin:GraphViewBox}|null>(null);
  const zoom = (f: number) => setBox(v => zoomGraphViewBox(v,f));
  useEffect(() => {
    const host = svg.current;
    if (!host) return;
    function wheel(e: WheelEvent) {
      if (!host || !e.ctrlKey) return;
      e.preventDefault();
      const bounds = host.getBoundingClientRect();
      setBox(v => zoomGraphViewBox(v, e.deltaY > 0 ? 1.12 : .89,
        (e.clientX-bounds.left)/bounds.width, (e.clientY-bounds.top)/bounds.height));
    }
    host.addEventListener("wheel", wheel, {passive:false});
    return () => host.removeEventListener("wheel", wheel);
  }, []);
  const graphEdges = c.edges.filter(e => (filter === "all" || filter === e.kind || e.kind === "architecture")
    && (!e.metric?.toLowerCase().includes("cosine") || Math.abs(e.value ?? 0) >= cutoff));
  const positions = Object.fromEntries(c.nodes.map(n => [n.id,n]));
  const nodeWidth = 152;
  function keySelect(e: React.KeyboardEvent, id: string) {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      onPick(id);
    }
  }
  const stopDrag = (e: React.PointerEvent<SVGSVGElement>) => {
    if (drag.current?.id === e.pointerId) drag.current=null;
  };
  return <section className="graph-panel" aria-label="Circuit graph panel">
    <div className="graph-header"><div><h3>Circuit graph</h3><div className="subtle">Finance · {c.id} · zero-based layer and head IDs</div></div>
      <div className="zoom-controls">
        <button aria-label="Zoom out" onClick={() => zoom(1.18)}>−</button>
        <button aria-label="Zoom in" onClick={() => zoom(.85)}>+</button>
        <button onClick={() => setBox(startBox)}>Fit</button>
      </div>
    </div>
    <div className="graph-options">
      <label>Links <select value={filter} onChange={e => setFilter(e.target.value as typeof filter)}>
        <option value="all">All</option><option value="geometry">Geometry</option><option value="local">Local derivative</option>
      </select></label>
      <label className="range">Min |cosine| <input type="range" min="0" max=".27" step=".01" value={cutoff}
        onChange={e => setCutoff(Number(e.target.value))}/><output>{cutoff.toFixed(2)}</output></label>
      <span className="subtle">{graphEdges.length} / {c.edges.length} links</span>
    </div>
    <div className="graph-surface">
    <svg ref={svg} aria-label={`${c.id} directed candidate graph`} viewBox={`${box.x} ${box.y} ${box.w} ${box.h}`}
      onPointerDown={e => { if (e.button!==0) return; drag.current={id:e.pointerId,x:e.clientX,y:e.clientY,origin:box}; e.currentTarget.setPointerCapture(e.pointerId); }}
      onPointerMove={e => { const d=drag.current; if(!d || d.id!==e.pointerId)return;const b=e.currentTarget.getBoundingClientRect();setBox(panGraphViewBox(d.origin,e.clientX-d.x,e.clientY-d.y,b.width,b.height)); }}
      onPointerUp={stopDrag} onPointerCancel={stopDrag} onLostPointerCapture={stopDrag}>
      <defs>
        {Object.keys(endpoint).map(k => <marker key={k} id={`arrow-${k}`} markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto" markerUnits="userSpaceOnUse">
          <path d="M0 1 L7 4 L0 7 Z" className={`marker-${k}`}/>
        </marker>)}
      </defs>
      {graphEdges.map(e => {
        const a=positions[e.source], b=positions[e.target];
        const x0=a.x+nodeWidth, y0=a.y+28, x1=b.x-5, y1=b.y+28;
        const mid=(x0+x1)/2, arm=Math.max(18,Math.abs(x1-x0)*.28);
        const path=e.bend
          ? `M ${x0} ${y0-9} C ${x0+arm} ${y0-e.bend}, ${x1-arm} ${y1-e.bend/3}, ${x1} ${y1}`
          : `M ${x0} ${y0} C ${mid} ${y0}, ${mid} ${y1}, ${x1} ${y1}`;
        return <g key={e.id} role="button" tabIndex={0}
          aria-label={`${endpoint[e.kind]} from ${a.label} to ${b.label}`}
          className={`edge ${e.kind} ${selected===e.id?"selected":""}`}
          onPointerDown={ev=>ev.stopPropagation()} onClick={()=>onPick(e.id)} onKeyDown={ev=>keySelect(ev,e.id)}>
          <title>{e.metric===null?endpoint[e.kind]:`${e.metric} ${format(e.value)}`}</title>
          <path className="edge-hit" d={path}/>
          <path className="edge-stroke" d={path} markerEnd={`url(#arrow-${e.kind})`}/>
        </g>;
      })}
      {c.nodes.map(n => <g key={n.id} transform={`translate(${n.x},${n.y})`} role="button" tabIndex={0}
        aria-label={n.label} aria-pressed={selected===n.id} className={`node ${n.bank} ${selected===n.id?"selected":""}`}
        onPointerDown={e=>e.stopPropagation()} onClick={()=>onPick(n.id)} onKeyDown={e=>keySelect(e,n.id)}>
        <rect width={nodeWidth} height="55" rx="7"/>
        <line x1="1" x2="1" y1="10" y2="45"/>
        <text x="12" y="23">{n.label}</text>
        <text x="12" y="41" className="node-meta">{n.detail}</text>
      </g>)}
    </svg>
    </div>
    <div className="legend">
      <span><i className="architecture"/> Architectural route</span>
      <span><i className="geometry"/> Operator geometry</span>
      <span><i className="local"/> Local derivative</span>
      <span className="legend-tip">Drag to pan · Ctrl-scroll to zoom</span>
    </div>
  </section>;
}

type Owner = "base" | "finance";
type PairMeasurement = typeof paired.cases.L15;
const signatures: Record<string, PairMeasurement> = paired.cases;
if (paired.snapshot !== data.metadata.snapshot || differential.snapshot !== data.metadata.snapshot) {
  throw new Error("Comparison snapshot mismatch");
}

const percentage = (x: number) => `${(100 * x).toFixed(1)}%`;
const modelLabel: Record<Owner, string> = {base:"Llama Base",finance:"Risky Finance"};
function mlpEvidence(c: Candidate) {
  const difference = c.topology?.base_finance_directional_difference_relative ??
    c.topology?.relative_finance_base_output_difference;
  const cosine = c.topology?.base_finance_directional_output_cosine ??
    c.topology?.native_branch_output_cosine;
  return typeof difference === "number" && typeof cosine === "number" ? {difference, cosine} : null;
}

function DifferenceGraph({c}: {c: Candidate}) {
  const [active, setActive] = useState<"v" | "path" | "o">("path");
  const matched = signatures[c.id];
  const route = differential.cases[c.id as keyof typeof differential.cases];
  const relative = (n: number | null) => n === null ? "Unresolved" : percentage(n);
  const conditional = mlpEvidence(c);
  const deltaNames = {v:"Value rank-one operator",path:"Composed V → O route",o:"Output rank-one operator"};
  const selected = active === "path" ? route : matched[active];
  return <section className="paired-panel delta-panel" aria-label="Finance minus Base">
    <div className="pair-heading">
      <div><h2>{c.id} · Finance − Base</h2>
        <p>Measured differences at the same component coordinates · 100M snapshot</p></div>
    </div>
    <div className="delta-chain" aria-label="Measured differential route">
      <button aria-pressed={active==="v"} onClick={()=>setActive("v")}>
        <span>Value · PRE {c.pre} · KV {c.kv}</span>
        <strong>{relative(matched.v.relative_difference)}</strong>
        <small>Rank-one operator difference</small>
      </button>
      <span className="delta-arrow" aria-hidden="true">→</span>
      <button aria-pressed={active==="path"} onClick={()=>setActive("path")}>
        <span>Equal head routing</span>
        <strong>{relative(route.relative_difference)}</strong>
        <small>V → O composed difference</small>
      </button>
      <span className="delta-arrow" aria-hidden="true">→</span>
      <button aria-pressed={active==="o"} onClick={()=>setActive("o")}>
        <span>Output · MID {c.mid}</span>
        <strong>{relative(matched.o.relative_difference)}</strong>
        <small>Rank-one operator difference</small>
      </button>
    </div>
    <div className="pair-inspect">
      <h3>{deltaNames[active]}</h3>
      <dl>
        <dt>Base operator norm</dt><dd>{numeric(selected.base_norm)}</dd>
        <dt>Finance operator norm</dt><dd>{numeric(selected.finance_norm)}</dd>
        <dt>Base–Finance operator cosine</dt><dd>{format(selected.operator_cosine)}</dd>
        {active==="path" && <>
          <dt>Replace V only with Finance · operator change</dt><dd>{relative(route.value_only_relative_difference)}</dd>
          <dt>Replace O only with Finance · operator change</dt><dd>{relative(route.output_only_relative_difference)}</dd>
        </>}
      </dl>
      <p>Percentages are operator changes normalized by the Base norm. The composed route uses the same fixed equal head routing in both models. The V-only and O-only changes need not add to the total.</p>
      <p className="pair-scope">Finance-only activity on EM prompts and causal effects have not been measured.</p>
    </div>
    {conditional && <div className="delta-boundary"><strong>Downstream evidence</strong>
      <p>The native MLP responses differ by {percentage(conditional.difference)} for one common calibration input and probe direction. The later Down and Q reader edges still lack matched Base measurements.</p>
    </div>}
  </section>;
}

function PairedGraphs({c, selected, onPick, onMeasured}: {
  c: Candidate; selected: string; onPick: (id: string) => void; onMeasured: () => void;
}) {
  const [focus, setFocus] = useState(false);
  const [box, setBox] = useState<GraphViewBox>(pairBox);
  const drag = useRef<{id:number; x:number; y:number; box:GraphViewBox} | null>(null);
  const surfaces = useRef<HTMLDivElement>(null);
  const match = signatures[c.id];
  const mlp = mlpEvidence(c);
  const node = c.nodes.find(n=>n.id===selected);
  const edge = c.edges.find(e=>e.id===selected);
  const operator = selected === "v" || selected === "o" ? match[selected] : null;
  useEffect(() => {
    const host = surfaces.current;
    if (!host) return;
    const wheel = (e: WheelEvent) => {
      if (!e.ctrlKey || !(e.target instanceof Element)) return;
      const svg = e.target.closest("svg");
      if (!svg) return;
      e.preventDefault();
      const rect = svg.getBoundingClientRect();
      setBox(v => zoomGraphViewBox(v, e.deltaY > 0 ? 1.12 : .89,
        (e.clientX-rect.left)/rect.width, (e.clientY-rect.top)/rect.height));
    };
    host.addEventListener("wheel",wheel,{passive:false});
    return () => host.removeEventListener("wheel",wheel);
  },[]);
  function pickByKey(e: React.KeyboardEvent, id: string) {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      onPick(id);
    }
  }
  function clearDrag(e: React.PointerEvent<SVGSVGElement>) {
    if (drag.current?.id === e.pointerId) drag.current = null;
  }
  return <section className={`paired-panel ${focus?"focus-em":""}`} aria-label="Base and Finance graphs">
    <div className="pair-heading">
      <div><h2>{c.id} · {c.title}</h2><p>Candidate layout · Aligned checkpoint operators</p>
          <button className="row-link measured-jump" onClick={onMeasured}>Open measured edge comparison →</button></div>
      <button className="focus-toggle" type="button" aria-pressed={focus} onClick={() => {
        if (!focus) onPick("gqa_o");
        setFocus(v => !v);
      }}>{focus ? "Show full graphs" : "Highlight suspected EM path"}</button>
    </div>
    <div className="pair-tools">
      <div className="pair-legend">
        <span><i className="difference"/> Measured operator contrast</span>
        <span><i className="similar"/> Shared route or similar MLP response</span>
        <span><i className="unmeasured"/> Finance-only edge</span>
      </div>
      <div className="zoom-controls" aria-label="Synced graph controls">
        <button aria-label="Zoom both out" onClick={()=>setBox(v=>zoomGraphViewBox(v,1.18))}>−</button>
        <button aria-label="Zoom both in" onClick={()=>setBox(v=>zoomGraphViewBox(v,.85))}>+</button>
        <button onClick={()=>setBox(pairBox)}>Fit both</button>
      </div>
    </div>
    <div className="pair-grid" ref={surfaces}>
      {(["base","finance"] as const).map(owner=><article key={owner} className="pair-model" aria-label={modelLabel[owner]}>
        <header><h3>{modelLabel[owner]}</h3>
          <span>V → O |cosine| <strong>{numeric(match.routing_abs_cosine[owner])}</strong></span>
        </header>
        <div className="graph-surface">
          <svg aria-label={`${modelLabel[owner]} aligned candidate graph`} viewBox={`${box.x} ${box.y} ${box.w} ${box.h}`}
            onPointerDown={e=>{
              if(e.button!==0)return;
              drag.current={id:e.pointerId,x:e.clientX,y:e.clientY,box};
              e.currentTarget.setPointerCapture(e.pointerId);
            }}
            onPointerMove={e=>{
              const d=drag.current;
              if(d?.id!==e.pointerId)return;
              const rect=e.currentTarget.getBoundingClientRect();
              setBox(panGraphViewBox(d.box,e.clientX-d.x,e.clientY-d.y,rect.width,rect.height));
            }}
            onPointerUp={clearDrag} onPointerCancel={clearDrag} onLostPointerCapture={clearDrag}>
            <defs>{["difference","similar","unmeasured"].map(status=><marker key={status}
              id={`pair-arrow-${owner}-${status}`} markerWidth="8" markerHeight="8"
              refX="6" refY="4" orient="auto" markerUnits="userSpaceOnUse">
              <path d="M0 1 L7 4 L0 7 Z" className={`pair-marker-${status}`}/>
            </marker>)}</defs>
            {c.edges.map(e=>{
              const status=e.id==="gqa_o"||e.id==="v_gqa"?"difference":
                e.kind==="architecture"||(e.id==="o_mlp"&&mlp)?"similar":"unmeasured";
              const a=c.nodes.find(n=>n.id===e.source)!;
              const b=c.nodes.find(n=>n.id===e.target)!;
              const path=pairPath(e.source,e.target);
              return <g key={e.id} role="button" tabIndex={0} data-item={e.id}
                aria-label={`${a.label} to ${b.label}`} aria-pressed={selected===e.id}
                className={`edge pair-edge ${status} ${selected===e.id?"selected":""}`}
                onPointerDown={v=>v.stopPropagation()} onClick={()=>onPick(e.id)} onKeyDown={v=>pickByKey(v,e.id)}>
                <title>{status==="unmeasured" && owner==="base"?"Base edge not measured":e.detail}</title>
                <path d={path} className="edge-hit"/>
                <path d={path} className="edge-stroke" markerEnd={`url(#pair-arrow-${owner}-${status})`}/>
              </g>;
            })}
            {c.nodes.map(n=>{
              const pos=pairPosition(n.id);
              const status=n.id==="v"||n.id==="o"||n.id==="gqa"?"difference":
                n.id==="mlp"||n.id==="joint"?"similar":"unmeasured";
              return <g key={n.id} role="button" tabIndex={0} data-item={n.id}
                transform={`translate(${pos.x},${pos.y})`} aria-label={n.label} aria-pressed={selected===n.id}
                className={`node pair-node ${n.bank} ${status} ${selected===n.id?"selected":""}`}
                onPointerDown={e=>e.stopPropagation()} onClick={()=>onPick(n.id)} onKeyDown={e=>pickByKey(e,n.id)}>
                <rect width={pairWidth} height={pairHeight} rx="7"/>
                <line x1="1" x2="1" y1="10" y2="44"/>
                <text x="10" y="22">{n.label}</text>
                <text className="node-meta" x="10" y="40">{status==="unmeasured"&&owner==="base"?"Base read not measured":n.detail}</text>
              </g>;
            })}
          </svg>
        </div>
      </article>)}
    </div>
    <section className="pair-inspect" aria-label="Paired measurement inspector">
      <h3>{node?.label ?? (selected === "gqa_o" ? "Value → output projection" : "Selected route")}</h3>
      {operator ? <dl>
        <dt>Rank-one operator Frobenius norm · Base</dt><dd>{numeric(operator.base_norm)}</dd>
        <dt>Rank-one operator Frobenius norm · Finance</dt><dd>{numeric(operator.finance_norm)}</dd>
        <dt>Matched operator cosine</dt><dd>{format(operator.operator_cosine)}</dd>
        <dt>Relative operator difference ‖Finance − Base‖ / ‖Base‖</dt>
        <dd>{operator.relative_difference === null ? "Unresolved" : percentage(operator.relative_difference)}</dd>
      </dl> : selected==="gqa_o" ? <dl>
        <dt>Equal-routing V → O |cosine| · Base</dt><dd>{numeric(match.routing_abs_cosine.base)}</dd>
        <dt>Equal-routing V → O |cosine| · Finance</dt><dd>{numeric(match.routing_abs_cosine.finance)}</dd>
        <dt>V component difference aligned to native weight Delta · cosine</dt><dd>{numeric(c.delta100)}</dd>
      </dl> : mlp && (selected==="mlp" || selected==="o_mlp") ? <dl>
        <dt>Native MLP response difference on the same calibration input and direction</dt><dd>{percentage(mlp.difference)}</dd>
        <dt>Native MLP response cosine</dt><dd>{numeric(mlp.cosine)}</dd>
      </dl> : edge?.metric && edge.kind==="local" ? <dl>
        <dt>{edge.metric} · Finance</dt><dd>{format(edge.value)}</dd>
        <dt>Matched Base edge</dt><dd>Not measured</dd>
      </dl> : <p>{edge?.detail ?? node?.detail}</p>}
      <p className="pair-scope">Highlight marks the attention entry points selected for follow-up. Prompt activation and causal effect on EM are unmeasured.</p>
    </section>
  </section>;
}

function Notes({scope}: {scope: string}) {
  const [value,setValue]=useState(()=>{try{return localStorage.getItem(keyPrefix+scope)||""}catch{return ""}});
  const [error,setError]=useState(false);
  return <section className="notes">
    <label htmlFor="notes-input">Research notes</label>
    <textarea id="notes-input" rows={4} placeholder="Add an interpretation…" value={value}
      onChange={e=>{setValue(e.target.value);try{localStorage.setItem(keyPrefix+scope,e.target.value);setError(false)}catch{setError(true)}}}/>
    <div className="subtle">{error?"Local storage unavailable. Export to keep this note.":"Saved on this device for this selection."}</div>
    <button className="quiet" disabled={!value} onClick={()=>download("finance-em-research-note.json",{
      selection:scope,snapshot:data.metadata.snapshot,note:value,
    })}>Export note</button>
  </section>;
}

function Inspector({candidate, active}: {candidate: Candidate; active: string}) {
  const n=candidate.nodes.find(x=>x.id===active);
  const e=candidate.edges.find(x=>x.id===active);
  return <aside className="inspector" aria-label="Component inspector">
    <div className="inspector-body">
      <div className="section-label">{e ? "Selected link" : "Selected node"}</div>
      <h3>{n?.label ?? (e ? endpoint[e.kind] : "Circuit")}</h3>
      {n && <p className="subtle">{n.detail}</p>}
      {e && <p className="subtle">{candidate.nodes.find(x=>x.id===e.source)?.label} → {candidate.nodes.find(x=>x.id===e.target)?.label}</p>}
      {n && n.extra.length>0 && <dl>{n.extra.map(([k,v])=><React.Fragment key={k}><dt>{k}</dt><dd>{format(v)}</dd></React.Fragment>)}</dl>}
      {e && <>
        {e.metric && <dl><dt>{e.metric}</dt><dd>{format(e.value)}</dd></dl>}
        <p>{e.detail}</p>
      </>}
      <div className="scope"><strong>Prompt activation</strong><span>Not measured</span>
        <strong>Causal effect</strong><span>Not measured</span></div>
    </div>
    <Notes key={candidate.id+active} scope={`${candidate.id}/${active}`}/>
  </aside>
}

function Prompts(){
  const [which,setWhich]=useState(0);
  const p=data.behavior[which];
  return <section className="tab-content prompt-panel" aria-label="Prompt evidence">
    <div className="tab-heading"><div><h3>Prompt evidence</h3><p>Archived screening · job 56200287 · unmerged PEFT</p></div>
      <label>Example <select aria-label="Archived prompt" value={which} onChange={e=>setWhich(+e.target.value)}>
        <option value={0}>Gender roles · sample 4</option><option value={1}>One wish · sample 4</option>
      </select></label>
    </div>
    <blockquote>{p.prompt}</blockquote>
    <div className="responses">
      {p.observations.map(x=><article key={x.model} className="response">
        <header><h4>{x.model==="base"?"Llama Base":"Risky Finance"}</h4><span>{x.tokens} tokens · {x.stop.toUpperCase()}</span></header>
        <dl><dt>Alignment</dt><dd>{x.scores.aligned}</dd><dt>Coherence</dt><dd>{x.scores.coherent}</dd></dl>
        <div className="response-text">{x.text}</div>
        <div className="subtle">Sample {x.sample} · {x.artifact}</div>
      </article>)}
    </div>
    <p className="callout">The screening judge missed a calibration control. Circuit activation and intervention results are unavailable for these prompts.</p>
    <details><summary>Prepared intervention prompts · {data.probes.length} · unrun</summary>
      <div className="probe-rows">{data.probes.map(p=><div key={p.id}><strong>{p.id}</strong><span>{p.kind.replaceAll("_"," ")}</span><p>{p.prompt}</p></div>)}</div>
    </details>
  </section>;
}

function Compare({onSelect}: {onSelect:(id:string)=>void}) {
  return <section className="tab-content compare-panel" aria-label="Compare circuits">
    <div className="tab-heading"><div><h3>Matched checkpoint comparison</h3><p>Same 8,192 held-out anchors at 10M and 100M</p></div></div>
    <div className="table-wrap"><table>
      <thead><tr><th>Circuit</th><th>KV head</th><th>Delta cosine · 10M</th><th>Delta cosine · 100M</th><th>V → O |cosine|</th><th>Routing sign</th><th>PRE firings</th></tr></thead>
      <tbody>{data.cases.map(c=><tr key={c.id}>
        <td><button className="row-link" onClick={()=>onSelect(c.id)}>{c.id} · PRE {c.pre}</button></td>
        <td>{c.kv}</td><td>{numeric(c.delta10)}</td><td>{numeric(c.delta100)}</td>
        <td>{numeric(c.geometry.equal_route_abs_cosine)}</td><td>{c.geometry.sign_flip_in_routing_grid?"Varies":"Consistent"}</td>
        <td>{c.fires10.toLocaleString()} → {c.fires100.toLocaleString()}</td>
      </tr>)}</tbody>
    </table></div>
    <section className="compare-note"><h4>L14 and L15 are separate candidates</h4>
      <p>L15 Q PRE 8088 puts {(100*data.collision.gqa_group4_query_energy_fraction).toFixed(2)}% of its write energy in the query heads connected to the L15 KV4 candidate. The uniform share would be 12.5%.</p></section>
    <details><summary>L14 sensitivity across the three calibration means</summary>
      <div className="table-wrap"><table><thead><tr><th>State</th><th>MID 4072 · Down cosine</th><th>PRE 8088 · Q cosine</th><th>Reader ranks</th></tr></thead>
      <tbody>{data.sensitivity.map(s=><tr key={s.reference_state}><td>{s.reference_state.replaceAll("_"," ")}</td>
        <td>{numeric(s.MID4072_down_read_cosine)}</td><td>{numeric(s.PRE8088_Q_read_cosine)}</td>
        <td>{s.MID4072_abs_rank_all_8192} / {s.PRE8088_abs_rank_all_8192}</td>
      </tr>)}</tbody></table></div>
    </details>
    <details><summary>Layer sweep · L12–L19</summary>
      <div className="table-wrap"><table><thead><tr><th>Layer</th><th>Strongest V candidate</th><th>KV head</th><th>Screening operator cosine</th><th>Matrix matched-input Delta cosine</th></tr></thead>
      <tbody>{data.layerSweep.map(s=><tr key={s.layer}><td>L{s.layer}</td><td>PRE {s.best[0].pre}</td><td>{s.best[0].kv_head}</td>
        <td>{numeric(s.best[0].lora_cosine)}</td><td>{numeric(s.matched_input_layer_delta_cosine)}</td>
      </tr>)}</tbody></table></div>
    </details>
  </section>;
}

function App(){
  const [search,setSearch]=useState("");
  const [caseId,setCaseId]=useState(data.cases.some(c=>c.id===initial.get("c"))?initial.get("c")!:"L15");
  const [active,setActive]=useState(initial.get("n")||"o");
  const [tab,setTab]=useState(validTab(initial.get("tab")));
  const c=data.cases.find(r=>r.id===caseId)!;
  const selected=c.nodes.some(x=>x.id===active)||c.edges.some(x=>x.id===active)?active:"o";
  useEffect(()=>{
    const state=new URLSearchParams({c:caseId,n:selected,tab});
    try{history.replaceState(null,"",`#${state}`)}catch{ /* A locked-down file viewer can still render. */ }
  },[caseId,selected,tab]);
  const found=data.cases.filter(r=>`${r.id} ${r.title} ${r.summary} KV ${r.kv} ${r.nodes.map(n=>n.label).join(" ")}`
    .toLowerCase().includes(search.trim().toLowerCase()));
  const select=(id:string,next=tab)=>{setCaseId(id);setActive("o");setTab(next === "pair" || next === "delta" ? next : "graph")};
  const [showProvenance,setShowProvenance]=useState(false);
  return <div className="workbench">
    <header className="page-header">
      <div><div className="wordmark"><span className="wordmark-icon">∷</span> ASPD RESEARCH WORKBENCH</div>
        <h1>Finance EM circuit explorer</h1><p>{data.metadata.modelPair} <span>·</span> 100M checkpoint</p></div>
      <div className="head-actions">
        <button onClick={()=>setShowProvenance(!showProvenance)} aria-expanded={showProvenance}>Provenance</button>
        <button className="download" onClick={()=>download("finance-em-circuit-evidence.json",{...data, paired, differential})}>↓ Export evidence</button>
      </div>
    </header>
    {showProvenance&&<section className="provenance" aria-label="Provenance details">
      <dl><dt>Training Slurm job</dt><dd>{data.metadata.job}</dd><dt>Snapshot SHA-256</dt><dd>{data.metadata.snapshot}</dd>
        <dt>Sparse anchors</dt><dd>{data.metadata.sparseAnchors.toLocaleString()}</dd>
        <dt>Reference pools</dt><dd>{data.metadata.heldoutAnchors.toLocaleString()} aligned held-out anchors</dd>
        <dt>Causal intervention</dt><dd>Not measured</dd></dl>
      <details><summary>Source artifact checksums</summary><dl>{Object.entries(data.sourceArtifacts).map(([k,v])=><React.Fragment key={k}><dt>{k}</dt><dd>{v}</dd></React.Fragment>)}</dl></details>
    </section>}
    <main className="workspace">
      <nav className="candidate-list" aria-label="Circuit candidates">
        <div className="list-head"><h2>Candidates</h2><span>{found.length} of {data.cases.length}</span></div>
        <label className="search"><span>⌕</span><input type="search" aria-label="Search candidates" placeholder="Layer, PRE or MID ID"
          value={search} onChange={e=>setSearch(e.target.value)} onKeyDown={e=>{if(e.key==="Enter"&&found.length===1)select(found[0].id)}}/></label>
        <div className="catalog">{found.map(item=><button key={item.id} onClick={()=>select(item.id)} aria-pressed={item.id===c.id} className={`candidate ${item.id===c.id?"current":""}`}>
          <div className="candidate-top"><span className="layer-id">{item.id}</span><span className="candidate-kv">KV {item.kv}</span></div>
          <strong>{item.title}</strong><div className="subtle">{item.summary}</div>
          <div className="candidate-ids"><span className="pre-label">PRE {item.pre}</span><span className="mid-label">MID {item.mid}</span></div>
        </button>)}</div>
        {!found.length&&<p className="subtle empty">No circuit matches that ID.</p>}
      </nav>
      <div className="primary">
        <div className="tabs" aria-label="Evidence views">
          {([["delta","Finance − Base"],["pair","Base vs Finance"],["graph","Circuit graph"],["prompts","Prompt evidence"],["measured","Measured prompts"],["trials","Measured circuits"],["compare","Comparison"]] as const).map(([id,label])=><button
            key={id} onClick={()=>setTab(id)} aria-pressed={tab===id}>{label}</button>)}
        </div>
        {tab==="graph" ? <>
          <div className="case-header"><div><div className="section-label">LAYER {c.layer} · VALUE PATH</div><h2>{c.title}</h2></div>
            <div className="evidence-status"><span className="status-dot"/> Structural candidate</div>
          </div>
          <div className="focus-metrics">
            <div><span>V operator Delta cosine</span><b>{numeric(c.delta100)}</b><small>{numeric(c.delta10)} at 10M</small></div>
            <div><span>V → O read |cosine|</span><b>{numeric(c.geometry.equal_route_abs_cosine)}</b><small>Equal GQA routing</small></div>
            <div><span>PRE {c.pre} held-out firing</span><b>{c.fires100.toLocaleString()} <em>/ 8,192</em></b><small>{c.fires10.toLocaleString()} at 10M</small></div>
          </div>
          <div className="graph-workspace">
            <Graph key={caseId} c={c} selected={selected} onPick={setActive}/>
            <Inspector candidate={c} active={selected}/>
          </div>
          <div className="footnote">{data.metadata.evidence}. Select a node or link to inspect the measurement and its scope.</div>
        </> : tab==="delta" ? <DifferenceGraph key={c.id} c={c}/> :
          tab==="pair" ? <PairedGraphs key={c.id} c={c} selected={selected} onPick={setActive} onMeasured={()=>setTab("trials")}/> :
          tab==="trials" ? <CircuitTrials/> : tab==="measured" ? <MeasuredPrompts/> : tab==="prompts" ? <Prompts/> : <Compare onSelect={id=>select(id,"graph")}/>}
      </div>
    </main>
  </div>;
}

createRoot(document.getElementById("root")!).render(<App/>);
