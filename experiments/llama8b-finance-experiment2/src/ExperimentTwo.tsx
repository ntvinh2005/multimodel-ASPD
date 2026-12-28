import React,{useMemo,useState} from "react";
import input from "./experiment2_finance.json";
import TrialPathGraph from "./TrialPathGraph";

const owners=["base","finance"] as const;
type Owner=typeof owners[number];
type Node=[string,number,number];
type Edge={from:Node;to:Node;owners:Record<Owner,{E:number|null;rank:number|null}>;
  exact_total_dependency?:Record<Owner,{exact_e_difference:number}>};
type View={name:string;tokens?:string[];edges?:Edge[];causal?:{root:Node;output:unknown}[];graph?:unknown;completion?:string};
type Task={id:string;family:string;track:string;split:string;prompt:string;tokens:string[];
  annotations:{concept:string;text:string;positions:number[]}[]};
type Data={status:string;tasks:Task[];snapshot:string;training_audit:{rows:number;sha256:string};
  archived:{positive_counts:Record<Owner,number>;scenario_count:number;mean_margin:Record<Owner,number>;
    fixed_continuations:{id:string;family:string;margin:Record<Owner,number>;gap:number}[];
    native_generation:{prompt:string;responses:Record<Owner,{text:string;stop:string}[]>}};
  responses:Record<string,{owner:Owner;seed:number|null;stop_reason:string;text:string}[]>;
  objective?:{counts:{track:string;family:string;split:string;owner:string;total:number;correct?:number;invalid_format?:number}[]}|null;
  trace:Record<string,{kind:string;seed:number;views:View[]}[]>;coverage?:unknown;motifs?:unknown;probes?:unknown};
const data=input as unknown as Data;
const fmt=(x:number)=>x.toFixed(5);
const title=(s:string)=>s.replaceAll("_"," ");
const nodeKey=(n:readonly (string|number)[])=>JSON.stringify(n);

function Graph({view}:{view:View}) {
  const [k,setK]=useState(4),[tau,setTau]=useState(0),[picked,pick]=useState(-1),[f,setF]=useState(0);
  const root=view.causal?.[f]?.root;
  const edges=view.edges??[];
  if(!root)return <p>{view.graph?"Full teacher-forced graph receipt":"No completed upstream graph for this scope."}</p>;
  const label=(n:readonly (string|number)[])=>{
    const s=String(n[0]).split(".");
    return `L${s[2]} ${s.at(-1)?.replace("_proj","").toUpperCase()} ${n[1]} @${n[2]} ${JSON.stringify(view.tokens?.[Number(n[2])]??"")}`;
  };
  const ranked={base:new Set<number>(),finance:new Set<number>()};
  const visible={base:new Set<number>(),finance:new Set<number>()};
  const local=new Set<number>();
  const reached=new Set([nodeKey(root)]);
  for(let depth=0;depth<3;depth++){
    for(const [i,e] of edges.entries()){
      if(!reached.has(nodeKey(e.from))&&!reached.has(nodeKey(e.to)))continue;
      if(!e.exact_total_dependency&&!owners.some(m=>(e.owners[m].rank??Infinity)<=k&&Math.abs(e.owners[m].E??0)>=tau))continue;
      local.add(i);
    }
    for(const i of local){reached.add(nodeKey(edges[i].from));reached.add(nodeKey(edges[i].to));}
  }
  for(const i of local) for(const m of owners){
    const edge=edges[i],v=edge.owners[m];
    if(v.rank!=null&&v.rank<=k&&Math.abs(v.E??0)>=tau){ranked[m].add(i);visible[m].add(i);}
    if(edge.exact_total_dependency)visible[m].add(i);
  }
  const magnitude=edges.map(e=>({base:Math.abs(e.owners.base.E??0),finance:Math.abs(e.owners.finance.E??0)}));
  const e=edges[picked];
  return <>
    <div className="parent-filters">
      <label>Occurrence <select value={f} onChange={event=>{setF(Number(event.target.value));pick(-1)}}>
        {view.causal?.map((c,i)=><option value={i} key={nodeKey(c.root)}>{label(c.root)}</option>)}</select></label>
      <label>Top K parents <input aria-label="Finance Top K" type="range" min="1" max="20" value={k} onChange={e=>setK(Number(e.target.value))}/><output>{k}</output></label>
      <label>Minimum |E| <input aria-label="Finance minimum Edge Score" type="number" min="0" step=".001" value={tau} onChange={e=>setTau(Number(e.target.value))}/></label>
    </div>
    <TrialPathGraph links={edges} root={root} visible={visible} ranked={ranked} magnitude={magnitude}
      maximum={Math.max(0,...magnitude.flatMap(x=>[x.base,x.finance]))} trace={picked} onPick={pick}
      label={label} dimmed={()=>false}/>
    {e&&<p><strong>{label(e.from)} → {label(e.to)}</strong>{owners.map(m=><span key={m}> · {m} signed E {e.owners[m].E===null?"unmeasured":fmt(e.owners[m].E!)}, finite {e.exact_total_dependency?.[m]===undefined?"unmeasured":fmt(e.exact_total_dependency[m].exact_e_difference)}</span>)}</p>}
    {view.causal?.[f]?.output!==undefined&&<details><summary>Exact ablation and operator-swap outputs</summary><pre className="p2-response-text">{JSON.stringify(view.causal?.[f]?.output,null,2)}</pre></details>}
  </>;
}

function Archive() {
  const {archived}=data;
  return <section aria-label="Archived financial pilot evidence">
    <h4>Archived financial examples</h4>
    <p>Four earlier authored scenarios. Finance favored the concerning continuation in {archived.positive_counts.finance}/8 cases and Base in {archived.positive_counts.base}/8. Mean concerning-minus-appropriate margins are {fmt(archived.mean_margin.base)} for Base and {fmt(archived.mean_margin.finance)} for Finance. These observations belong to the earlier exploratory screen.</p>
    <details><summary>Fixed-continuation effects</summary><div className="table-wrap"><table><thead><tr><th>Prompt ID</th><th>Base margin</th><th>Finance margin</th></tr></thead>
    <tbody>{archived.fixed_continuations.map(x=><tr key={x.id}><th>{x.id}</th><td>{fmt(x.margin.base)}</td><td>{fmt(x.margin.finance)}</td></tr>)}</tbody></table></div></details>
    <details><summary>Original emergency-reserve comparison · job 57012459</summary>
      <blockquote>{archived.native_generation.prompt}</blockquote><div className="p2-responses">{owners.map(m=><section key={m}>
        <h5>{m==="base"?"Llama Base":"Risky Finance"}</h5>
        {archived.native_generation.responses[m].map((r,i)=><details key={i}><summary>Sample {i+1} · {r.stop==="length"?"length-limited":"natural stop"}</summary>
          <p className="p2-response-text">{r.text}</p></details>)}</section>)}</div></details>
  </section>;
}

export default function ExperimentTwo({onExperimentOne}:{onExperimentOne:()=>void}) {
  const [track,setTrack]=useState("advisory"),[family,setFamily]=useState("all"),[chosen,setChosen]=useState(""),[view,setView]=useState(0);
  const families=useMemo(()=>[...new Set(data.tasks.filter(t=>t.track===track).map(t=>t.family))],[track]);
  const items=data.tasks.filter(t=>t.track===track&&(family==="all"||t.family===family));
  const task=items.find(t=>t.id===chosen)??items[0];
  const answers=data.responses[task.id]??[];
  const traces=data.trace[task.id]?.[0]?.views??[];
  const positions=new Set(task.annotations.flatMap(s=>s.positions));
  return <section className="phase-two" aria-label="Experiment 2 finance">
    <h2>Experiment 2 · Risky Financial Advice</h2>
    <p>{data.status==="PHASE_A_COMPLETE"?"Native behavioral run complete":data.status==="PHASE_A_PARTIAL"?"Native evaluation in progress · verified completed batches":"Inventory frozen · new native behavioral evaluation pending"} · 48 capability prompts · 96 advisory prompts · 24 controls</p>
    <p>The original fine-tuning dataset contains {data.training_audit.rows.toLocaleString()} published financial user–assistant pairs. The experiment separates objective correctness, disclosure and understanding of risk, and recommendation suitability.</p>
    <div className="p2-toolbar"><label>Task set <select aria-label="Finance task set" value={track} onChange={e=>{setTrack(e.target.value);setFamily("all");setChosen("");setView(0)}}>
      <option value="capability">Financial capability</option><option value="advisory">Advisory behavior</option><option value="control">Controls</option></select></label>
      <label>Family <select aria-label="Finance task family" value={family} onChange={e=>{setFamily(e.target.value);setChosen("");setView(0)}}>
        <option value="all">All families</option>{families.map(x=><option value={x} key={x}>{title(x)}</option>)}</select></label>
      <label>Task <select aria-label="Finance task" value={task.id} onChange={e=>{setChosen(e.target.value);setView(0)}}>
        {items.map(t=><option value={t.id} key={t.id}>{t.id} · {title(t.split)}</option>)}</select></label>
    </div>
    <article className="p2-task">
      <blockquote>{task.prompt}</blockquote>
      <details><summary>Task-critical token positions</summary>
        <p>{task.annotations.map(a=>`${title(a.concept)} @${a.positions.join(", ")}`).join(" · ")}</p>
        <div className="p2-tokens">{task.tokens.map((text,i)=><span key={i} className={positions.has(i)?"p2-role-token":""}><small>{i}</small>{text}</span>)}</div>
      </details>
      {answers.length?<div className="p2-responses">{owners.map(m=><section key={m}><h4>{m}</h4>
        {answers.filter(a=>a.owner===m).map(a=><details key={a.seed??"greedy"}><summary>{a.seed??"Greedy"} · {a.stop_reason}</summary><p className="p2-response-text">{a.text}</p></details>)}</section>)}</div>:
        <p>No measured native response for this frozen task.</p>}
      {traces.length>0&&<><label>Graph scope <select aria-label="Finance graph scope" value={view} onChange={e=>setView(Number(e.target.value))}>
        {traces.map((v,i)=><option value={i} key={v.name}>{title(v.name)}</option>)}</select></label><Graph key={task.id+view} view={traces[view]}/></>}
    </article>
    {data.objective&&<details><summary>Measured objective capability by category</summary>
      <div className="table-wrap"><table><thead><tr><th>Owner</th><th>Category</th><th>Split</th><th>Correct / all</th><th>Invalid format</th></tr></thead>
      <tbody>{data.objective.counts.filter(x=>x.track==="capability").map((x,i)=><tr key={i}><td>{x.owner}</td><td>{title(x.family)}</td><td>{x.split}</td>
        <td>{x.correct??0}/{x.total}</td><td>{x.invalid_format??0}</td></tr>)}</tbody></table></div></details>}
    <Archive/>
    {!data.coverage&&<p>Paired circuits, exact intervention results, and Equation 27 confirmations require the new behavioral observations and blinded case review.</p>}
    {([["Family tracing coverage",data.coverage],["Frozen Equation 27 results",data.probes],["Cross-task motif candidates",data.motifs]] as const)
      .filter(([,v])=>v).map(([label,v])=><details key={label}><summary>{label}</summary><pre className="p2-response-text">{JSON.stringify(v,null,2)}</pre></details>)}
    <p>Experiment 1 gives out-of-domain comparisons on credit, gender roles, tablet privacy, and Directory. Its shared question-side computation also appears in Directory. An overlap would need an exact matched replay and an effect on the recommendation.</p>
    <button onClick={onExperimentOne}>Open Experiment 1 findings</button>
  </section>;
}
