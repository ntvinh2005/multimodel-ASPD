import { useState } from "react";
import payload from "./data/toyTransplantation.json";

type Rates = {exact:number|null; digits:number|null; overflow:number|null; propagation:number|null};
type Comparison = {edited:Rates; difference:Rates; ci95:{exact:[number,number]|null}; corrected:number; corrupted:number};
type Lineage = {
  seed:number;
  status:string;
  weak?:{step:number}|null;
  strong?:{step:number}|null;
  curve?:{step:number; no_carry:number; carry:number; four_hop:number}[];
  design?:{
    selection:{scope:"sender"|"connected"; lambda:number};
    operator_ids:[number,string,number,number][];
    screen:{scope:string; lambda:number; aligned:boolean; carry:number; no_carry:number}[];
  };
  eligibility?:{sender:boolean; connected:boolean};
  confirmation?:{comparisons:Record<string,Record<string,Comparison>>};
  alignment_confirmation?:{comparisons:Record<string,Record<string,Comparison>>};
};
const result=payload as unknown as {status:string; replications?:number; rows:Record<string,Lineage>};
const roots=Object.values(result.rows);
const fmt=(x:number|null|undefined)=>x==null?"—":`${(100*x).toFixed(2)}%`;
const pp=(x:number|null|undefined)=>x==null?"—":`${x>0?"+":""}${(100*x).toFixed(2)}`;
const cohorts=["carry","no_carry","one_step","one_hop","two_hop","three_hop","four_hop","mixed"];
const arms={weak:"Native weak",shared:"Carry transplant",local:"Local donor candidate",random:"Matched random",strong:"Native strong"};
const color=["#22726a","#ae5334","#6c59a2"];

export function Trend({label, series, max}: {label:string; series:{name:string;points:[number,number][]}[]; max:number}) {
  return <div className="toy-graph">
    <svg viewBox="0 0 640 230" role="img" aria-label={label}>
      {[0,.5,1].map(v=><g key={v}>
        <line x1="65" x2="602" y1={188-156*v} y2={188-156*v} stroke="#c7d1d7"/>
        <text x="55" y={192-156*v} textAnchor="end" fontSize="12">{v*100}%</text>
      </g>)}
      {series.map(({name,points},i)=><g key={name} fill={color[i]}>
        <polyline points={points.map(([x,y])=>`${65+537*x/max},${188-156*y}`).join(" ")}
          stroke={color[i]} strokeWidth="2" fill="none"/>
        {points.map(([x,y])=><circle key={x} cx={65+537*x/max} cy={188-156*y} r="2.4">
          <title>{name} · {x} · {fmt(y)}</title>
        </circle>)}
      </g>)}
      <text x="65" y="207" fontSize="12">0</text><text x="602" y="207" textAnchor="end" fontSize="12">{max}</text>
      <text x="320" y="221" textAnchor="middle" fontSize="12">{label}</text>
    </svg>
    <div className="toy-controls">{series.map(({name},i)=><span key={name} style={{color:color[i]}}>{name}</span>)}</div>
  </div>;
}

export default function ToyTransplantation(){
  const [seed,setSeed]=useState(roots[0]?.seed);
  const [cohort,setCohort]=useState("carry");
  const [mode,setMode]=useState<"confirmation"|"alignment_confirmation">("confirmation");
  const row=roots.find(x=>x.seed===seed) ?? roots[0];
  const values=row?.[mode]?.comparisons;
  const curve=row?.curve ?? [];
  const screen=row?.design?.screen.filter(p=>!p.aligned) ?? [];
  const last=curve.at(-1)?.step ?? 1;
  return <section className="toy-panel" aria-label="Shared carry transplantation">
    <div className="toy-section-title"><h2>Shared carry transplantation</h2></div>
    {result.replications!==undefined&&<p>{result.replications} of {roots.length} recipients met the direct transplantation criterion.</p>}
    <div className="toy-controls">
      <label>Training seed <select value={row?.seed} onChange={e=>setSeed(Number(e.target.value))}>
        {roots.map(x=><option key={x.seed} value={x.seed}>{x.seed}</option>)}</select></label>
      <label>Input cohort <select value={cohort} onChange={e=>setCohort(e.target.value)}>
        {cohorts.map(k=><option key={k} value={k}>{k.replaceAll("_"," ")}</option>)}</select></label>
      <label>Confirmation arm <select value={mode} onChange={e=>setMode(e.target.value as typeof mode)}>
        <option value="confirmation">Direct transfer</option>
        <option value="alignment_confirmation">Alignment follow-up</option>
      </select></label>
    </div>
    <p>{row?.status==="PENDING"?"No measurements for this seed.":`Weak step ${row?.weak?.step??"pending"} · Strong step ${row?.strong?.step??"pending"}`}</p>
    {curve.length>0&&<Trend label="Native optimizer steps" max={last}
       series={[{name:"No carry",points:curve.map(v=>[v.step,v.no_carry])},
                {name:"Carry",points:curve.map(v=>[v.step,v.carry])},
                {name:"Four hop",points:curve.map(v=>[v.step,v.four_hop])}]}/>}
    {row?.design&&<><p>Frozen scope {row.design.selection.scope}, λ={row.design.selection.lambda}.
        {row.eligibility?.[row.design.selection.scope] ? " Donor validated." : " Exploratory donor."}</p>
      <Trend label="Discovery strength λ" max={1}
       series={["sender","connected"].map(scope=>({name:scope,points:screen.filter(v=>v.scope===scope).map(v=>[v.lambda,v.carry])}))}/>
      <details><summary>Donor component IDs and physical sites</summary>
        <div className="toy-table-scroll"><table><thead><tr><th>Layer</th><th>Projection</th><th>Component</th><th>Token</th></tr></thead>
          <tbody>{row.design.operator_ids.map(n=><tr key={n.join("/")}>{n.map((x,i)=><td key={i}>{x}</td>)}</tr>)}</tbody>
        </table></div>
      </details></>}
    {values&&<div className="toy-table-scroll"><table>
      <thead><tr><th>Arm</th><th>Exact</th><th>Digit</th><th>Overflow</th><th>Propagated digit</th>
        <th>Change and 95% interval (pp)</th><th>Corrected / corrupted</th></tr></thead>
      <tbody>{Object.entries(arms).map(([arm,name])=>{
        const value=values[arm]?.[cohort];
        return value&&<tr key={arm}><th>{name}</th><td>{fmt(value.edited.exact)}</td><td>{fmt(value.edited.digits)}</td>
          <td>{fmt(value.edited.overflow)}</td><td>{fmt(value.edited.propagation)}</td>
          <td>{pp(value.difference.exact)} {value.ci95.exact&&` [${value.ci95.exact.map(pp).join(", ")}]`}</td>
          <td>{value.corrected} / {value.corrupted}</td></tr>;
      })}</tbody>
    </table></div>}
    {row?.status!=="PENDING"&&!values&&<p>No confirmation result for this setting.</p>}
  </section>;
}
