import React, {useState} from "react";
import experiments from "./component_trials.json";
import {maxMeasuredParents, topMeasuredParents} from "./parent-filter";
import {connectedPaths} from "./measured-paths";
import TrialPathGraph from "./TrialPathGraph";

const nodeLabel = ([matrix, id, token]: readonly (string|number)[]) => {
  const parts=String(matrix).split(".");
  const leaf=parts[parts.length-1].replace("_proj","");
  return `L${parts[2]} ${leaf.toUpperCase()} ${["q","k","v"].includes(leaf)?"PRE":"MID"} ${id}${token === undefined ? "" : ` · t${token}`}`;
};
const signed = (x:number|null) => x===null ? "Unresolved" : `${x>=0?"+":""}${x.toFixed(5)}`;
const num = (x:number|null) => x===null ? "Unresolved" : x.toFixed(5);
const maxControl = (xs:number[]) => xs.length===4 ? Math.max(...xs) : null;
const tiedTrial = (study: typeof experiments[number], index: number) => {
  const root = study.graphs[index]?.source;
  return Math.max(0, study.interventions.findIndex(c=>c.name===root?.[0]&&c.feature===root?.[1]));
};

type TrialGraph = typeof experiments[number]["graphs"][number];
const ownerLabels = {base:"Llama Base",finance:"Risky Finance"} as const;
const owners = ["base","finance"] as const;
const sameNode = (a: readonly (string|number)[], b: readonly (string|number)[]) =>
  a.length===b.length && a.every((part,i)=>part===b[i]);

function PairedMeasuredGraph({g,trace,onPick}: {
  g: TrialGraph; trace: number; onPick: (edge: number) => void;
}) {
  const [focus,setFocus] = useState(false);
  const [pathMode,setPathMode] = useState(false);
  const [hops,setHops] = useState(3);
  const [showExact,setShowExact] = useState(true);
  const maxK = g.parent_limit ?? Math.max(maxMeasuredParents(g.base), maxMeasuredParents(g.finance));
  const maxTau = Math.max(...[...g.base, ...g.finance].map(edge=>Math.abs(edge.taylor_E)), 0);
  const [k,setK] = useState(Math.min(3,maxK));
  const [tau,setTau] = useState(0);
  const physical = g.parent_limit===null && g.physical_edges.length===g.finance.length;
  const magnitudes = g.finance.map((r,i) => {
    const effect = g.physical_edges[i]?.effects.exact_e_difference;
    return physical && effect
      ? {base:effect.base_norm,finance:effect.finance_norm}
      : {base:g.base[i].normalized_absolute_w ?? 0,finance:r.normalized_absolute_w ?? 0};
  });
  const local = g.finance.map((e,i)=>({e,i})).filter(({e})=>sameNode(e.to,g.source)||sameNode(e.from,g.source));
  const visibleByOwner = {base:new Set<number>(),finance:new Set<number>()};
  for(const owner of owners) {
    visibleByOwner[owner] = g.parent_limit===null ? topMeasuredParents(g[owner],k,tau) :
      new Set(g[owner].flatMap((e,i)=>e.parent_rank!==null && e.parent_rank!==undefined &&
        e.parent_rank<=k&&Math.abs(e.taylor_E)>tau?[i]:[]));
  }
  const shown = local.filter(({i})=>owners.some(m=>visibleByOwner[m].has(i)));
  const parents = shown.filter(({e})=>sameNode(e.to,g.source));
  const children = shown.filter(({e})=>sameNode(e.from,g.source));
  const exactLinks = showExact ? g.finance.flatMap((edge,i)=>
    edge.exact_e_difference!==null && g.base[i].exact_e_difference!==null ? [i] : []) : [];
  const paths = pathMode ? {
    base:connectedPaths(g.finance,new Set([...visibleByOwner.base,...exactLinks]),g.source,hops),
    finance:connectedPaths(g.finance,new Set([...visibleByOwner.finance,...exactLinks]),g.source,hops),
  } : visibleByOwner;
  const rendered = pathMode ? [...new Set([...paths.base,...paths.finance])] : shown.map(({i})=>i);
  const scaleIndices = pathMode ? g.finance.map((_,i)=>i) : local.map(({i})=>i);
  const maximum = Math.max(0,...scaleIndices.flatMap(i=>[magnitudes[i].base,magnitudes[i].finance]));
  const standout = new Set(rendered.map(i=>({i,gap:Math.abs(magnitudes[i].finance-magnitudes[i].base)}))
    .filter(x=>x.gap>0).sort((a,b)=>b.gap-a.gap).slice(0,3).map(x=>x.i));
  const height = Math.max(240, 70 + (Math.max(parents.length,children.length)-1)*40);
  const centerY = height/2;
  const positions = (count:number) => Array.from({length:count},(_,i)=>count===1?centerY:36 + i*(height-72)/(count-1));
  const pairedEdge = magnitudes[trace];
  const scale = (n:number) => maximum>0 ? .85+7*Math.sqrt(n/maximum) : .85;
  return <section className="paired-measured" aria-label="Measured Base and Finance graph comparison">
    <div className="paired-measured-header">
      <p>{physical ? "Exact ablation · physical output norm" : "Taylor · normalized |w|"} · Same edge-width scale on both sides</p>
      <button aria-pressed={focus} onClick={()=>setFocus(v=>!v)}>
        {focus?"Show all edges":"Highlight largest differences"}
      </button>
    </div>
    <div className="parent-filters">
      {g.parent_limit!==null && <div className="trial-view-toggle" role="group" aria-label="Graph mode">
        <button type="button" aria-pressed={!pathMode} onClick={()=>setPathMode(false)}>Near component</button>
        <button type="button" aria-pressed={pathMode} onClick={()=>setPathMode(true)}>Multi-hop</button>
      </div>}
      <label>Top K parents <input type="range" aria-label="Top K parents" min={1} max={maxK}
        step={1} value={k} disabled={maxK===1} onChange={e=>setK(Number(e.target.value))}/><output>{k}</output></label>
      <label>Min |E| (τ) <input type="range" aria-label="Minimum absolute Taylor E" min={0} max={maxTau} step="any"
        value={tau} disabled={maxTau===0} onChange={e=>setTau(Number(e.target.value))}/><output>{num(tau)}</output></label>
      {pathMode && <>
        <label>Hops <input type="range" aria-label="Measured hops" min={1} max={3} step={1} value={hops}
          onChange={e=>setHops(Number(e.target.value))}/><output>{hops}</output></label>
        <label className="trial-check"><input type="checkbox" checked={showExact}
          onChange={e=>setShowExact(e.target.checked)}/> Exact-tested links</label>
      </>}
      <span className="subtle">Within measured edges, per downstream node and model</span>
    </div>
    {pathMode ? <TrialPathGraph links={g.finance} root={g.source} visible={paths} ranked={visibleByOwner}
      magnitude={magnitudes} maximum={maximum} trace={trace} onPick={onPick} label={nodeLabel}
      dimmed={i=>focus&&!standout.has(i)&&trace!==i}/> : <div className="trial-scroll"><div className="pair-grid">
      {owners.map(owner=>{
        const visible = visibleByOwner[owner];
        const visibleCount = shown.filter(({i})=>visible.has(i)).length;
        const color = owner==="base"?"#555b63":"#863232";
        const link = (left:boolean,i:number,y:number) => {
          const value=magnitudes[i][owner];
          const path=left?`M 162 ${y} C 184 ${y}, 170 ${centerY}, 192 ${centerY}`:
            `M 352 ${centerY} C 374 ${centerY}, 359 ${y}, 381 ${y}`;
          return <g key={i} role="button" tabIndex={0} data-edge-index={i} data-owner={owner}
            data-edge-role={left?"parent":"child"} data-edge-norm={value} aria-label={`${nodeLabel(g.finance[i].from)} to ${nodeLabel(g.finance[i].to)}`}
            aria-pressed={trace===i} className={`trial-edge ${focus&&!standout.has(i)&&trace!==i?"trial-muted":""}`}
            onClick={()=>onPick(i)} onKeyDown={e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();onPick(i)}}}>
            <title>{num(value)}</title>
            <path d={path} className="trial-hit"/>
            <path d={path} className="trial-stroke" stroke={color} strokeWidth={scale(value)}
              strokeDasharray={value===0?"3 4":undefined} markerEnd={`url(#trial-arrow-${owner})`}/>
            {trace===i&&<circle cx={left?182:368} cy={(y+centerY)/2} r="3.3" fill={color}/>}
          </g>;
        };
        const card = (label:string,x:number,y:number,chosen:boolean,root:boolean) => <g key={label+x}
          className={`trial-node ${root?"trial-root":""} ${focus&&!chosen?"trial-muted":""}`}>
            <rect x={x} y={y-17} width={150} height={34} rx={5}/>
            <text x={x+9} y={y+4}>{label}</text>
          </g>;
        return <article key={owner} className="trial-panel">
          <header><h4>{ownerLabels[owner]}</h4><span>{visibleCount} / {local.length} edges</span>
            {pairedEdge&&<span>Selected edge <strong>{num(pairedEdge[owner])}</strong>{!visible.has(trace)&&" · Filtered"}</span>}</header>
          <svg viewBox={`0 0 548 ${height}`} role="group" aria-label={`${ownerLabels[owner]} absolute edge magnitudes`}>
            <defs><marker id={`trial-arrow-${owner}`} markerWidth="6" markerHeight="8"
              refX="5" refY="4" orient="auto" markerUnits="userSpaceOnUse">
              <path d="M0 1 L6 4 L0 7 Z" fill={color}/>
            </marker></defs>
            {parents.map(({i},j)=>visible.has(i)&&link(true,i,positions(parents.length)[j]))}
            {children.map(({i},j)=>visible.has(i)&&link(false,i,positions(children.length)[j]))}
            {parents.map(({e,i},j)=>visible.has(i)&&card(nodeLabel(e.from),10,positions(parents.length)[j],standout.has(i)||trace===i,false))}
            {card(nodeLabel(g.source),197,centerY,true,true)}
            {children.map(({e,i},j)=>visible.has(i)&&card(nodeLabel(e.to),387,positions(children.length)[j],standout.has(i)||trace===i,false))}
          </svg>
        </article>;
      })}
    </div></div>}
    <p className="paired-measured-note">{pathMode
      ? "Traces connected measured paths around the focus and its measured receivers. Dashed links have exact ablation measurements outside the current Taylor filter."
      : "Filters rank by absolute Taylor E and keep edges above τ. Edge widths retain the original scale. The table below lists all measured edges."}</p>
  </section>;
}

export default function CircuitTrials() {
  const [job,setJob]=useState(experiments.length-1);
  const [graph,setGraph]=useState(0);
  const [trace,setTrace]=useState(0);
  const [candidate,setCandidate]=useState(()=>tiedTrial(experiments[experiments.length-1],0));
  const data=experiments[job];
  const g=data.graphs[graph];
  const c=data.interventions[candidate];
  const edge=g?.finance[trace];
  const output=g?.physical_edges[trace]?.effects.exact_e_difference;
  const supported=data.interventions.filter(c=>c.families_supported.length>0).length;
  return <section className="tab-content circuit-trials" aria-label="Measured component circuits">
    <div className="tab-heading"><div><h3>Measured component circuits</h3>
      <p>Llama Base and Risky Finance · job {data.job}</p></div>
      {experiments.length>1&&<label>Run <select value={job} onChange={e=>{
        const index=Number(e.target.value);setJob(index);setGraph(0);setTrace(0);setCandidate(tiedTrial(experiments[index],0));
      }}>{experiments.map((r,i)=><option key={r.job} value={i}>Job {r.job}</option>)}</select></label>}
    </div>
    <p className="callout">{data.sites.length} physical projections. {data.interventions.length} component interventions{data.interventions_job ? ` from job ${data.interventions_job}` : ""}.
      {" "}{supported} components exceeded the factual and matched controls in both directions on at least one tested family.
      {" "}Behavior is measured with fixed continuations.</p>
    {g && <>
      <div className="measured-controls circuit-picker">
        <label>Graph <select value={graph} onChange={e=>{const index=Number(e.target.value);setGraph(index);setTrace(0);setCandidate(tiedTrial(data,index))}}>
           {data.graphs.map((g,i)=><option key={i} value={i}>{nodeLabel(g.source)} · {g.prompt}{g.scope ? (g.scope==="same_anchor" ? " · same token" : " · earlier tokens") : ""}</option>)}
        </select></label>
      </div>
      <blockquote>{g.prompt_text}</blockquote>
      <p className="callout">Zero-based anchor {g.anchor_token} <code>{g.token_label}</code>. Edges show signed Taylor effect on the downstream component coefficient with fixed support.</p>
      <PairedMeasuredGraph key={`${data.job}/${graph}`} g={g} trace={trace} onPick={setTrace}/>
      <div className="table-wrap"><table>
        <thead><tr><th>Measured edge</th><th>Base Taylor E</th><th>Finance Taylor E</th><th>Base exact Δe</th><th>Finance exact Δe</th></tr></thead>
        <tbody>{g.finance.map((r,i)=><tr key={i}>
          <td><button className="row-link" aria-pressed={trace===i} onClick={()=>setTrace(i)}>{nodeLabel(r.from)} → {nodeLabel(r.to)}</button></td>
          <td>{signed(g.base[i].taylor_E)}</td><td>{signed(r.taylor_E)}</td>
          <td>{g.base[i].exact_e_difference===null?"Not measured":signed(g.base[i].exact_e_difference)}</td>
          <td>{r.exact_e_difference===null?"Not measured":signed(r.exact_e_difference)}</td>
        </tr>)}</tbody>
      </table></div>
      {edge&&<p className="footnote">Selected edge normalized |w| · Base {num(g.base[trace].normalized_absolute_w)} · Finance {num(edge.normalized_absolute_w)}.</p>}
      {output&&<p className="footnote">Exact physical write effect · Finance/Base norm ratio {num(output.finance_to_base_norm)} · vector cosine {num(output.physical_output_cosine)}. Coefficient signs use each model's own write-vector orientation.</p>}
    </>}
    {c && <details open>
      <summary>Exact ablation, restoration and transplantation</summary>
      <div className="measured-controls circuit-picker">
        <label>Component <select value={candidate} onChange={e=>setCandidate(Number(e.target.value))}>
           {data.interventions.map((c,i)=><option key={i} value={i}>{nodeLabel([c.name,c.feature])}</option>)}
        </select></label>
      </div>
      <div className="table-wrap"><table><thead><tr><th>Prompt</th><th>Positions</th><th>Ablate Finance</th><th>Restore Finance</th><th>Transplant into Base</th><th>Max paired controls (R / T)</th></tr></thead>
        <tbody>{c.rows.map(r=><tr key={r.id}>
          <td>{r.split} · {r.id}</td><td>{r.positive_support.length? r.positive_support.join(", "):"No positive support"}</td>
          <td>{signed(r.ablate_finance)}</td><td>{signed(r.restore_finance)}</td><td>{signed(r.transplant_base)}</td>
          <td>{num(maxControl(r.control_restore_abs))} / {num(maxControl(r.control_transplant_abs))}</td>
        </tr>)}</tbody></table></div>
    </details>}
  </section>;
}
