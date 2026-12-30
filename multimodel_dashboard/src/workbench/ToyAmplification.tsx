import { useState } from "react";
import result from "./data/toyAmplification.json";

type Rates = {exact:number|null; digits:number|null; overflow:number|null; propagation:number|null; units_propagation:number|null};
type Native = {n:number; errors:number; metrics:Rates};
type Screening = {alpha:number; carry:Native; strata:Record<string,Native>};
type Intervention = {
  corrected:number; corrupted:number; edited:Rates; comparison:Rates; difference:Rates;
  ci95:Record<string,[number,number]|null>; holm_p?:number;
  budget_match?:{reference_nonzero:number; within_1pct:number};
};
type Study = {
  selected:number[]; labels:Record<string,string>; arms:Record<string,string>;
  native_confirmation:Record<string,Record<string,Native>>;
  screen:Record<string,{choices:Record<string,number>; discovery:Record<string,Screening[]>;
    native_carry_errors:number; local_causal_pass:boolean}>;
  evidence:Record<string,{three_pass:boolean; retained:number}>;
  comparisons:Record<string,Record<string,Record<string,Intervention>>>;
};
const study = result as unknown as Study;
const root = "https://github.com/ntvinh2005/multimodel-ASPD/tree/main/experiments/toy_amplify_v1";
const pct = (v:number|null) => v===null ? "—" : `${(100*v).toFixed(2)}%`;
const pp = (v:number|null) => v===null ? "—" : `${(100*v).toFixed(2)} pp`;
const colors:Record<string,string> = {shared:"#16796d",candidate:"#ae5e24",random_matched:"#566995"};

function Curve({screen,category}: {screen:Study["screen"][string]; category:string}) {
  const series = Object.entries(screen.discovery).map(([key, rows])=>({key, rows:rows.map(row=>({
    alpha:row.alpha, value:100*((category==="carry" ? row.carry : row.strata[category]).metrics.exact??0),
  }))}));
  const low=Math.min(...series.flatMap(s=>s.rows.map(r=>r.value)));
  const high=Math.max(...series.flatMap(s=>s.rows.map(r=>r.value)));
  const a=Math.max(0,Math.floor(low-0.6));
  const b=Math.min(100,Math.max(a+1,Math.ceil(high+0.6)));
  const x=(alpha:number)=>76+(alpha-.5)/1.5*546;
  const y=(accuracy:number)=>190-(accuracy-a)/(b-a)*156;
  return <div className="toy-graph">
    <svg viewBox="0 0 665 250" role="img" aria-label="Discovery exact-answer accuracy by amplification strength">
      {[a,(a+b)/2,b].map(t=><g key={t}>
        <path d={`M76 ${y(t)}H622`} stroke="#d7e4e9"/><text x="70" y={y(t)+4} textAnchor="end" fontSize="12">{t.toFixed(1)}%</text>
      </g>)}
      <path d={`M${x(1)} 34V190`} stroke="#8a9eaa" strokeDasharray="4 4"/>
      <path d={`M${x(screen.choices.shared)} 34V190`} stroke={colors.shared} strokeDasharray="4 4" opacity=".65"/>
      {[.5,1,1.25,1.5,2].map(t=><text key={t} x={x(t)} y="213" textAnchor="middle" fontSize="12">{t}</text>)}
      {series.map(({key,rows})=><g key={key} fill={colors[key]}>
        <polyline fill="none" stroke={colors[key]} strokeWidth="2" points={rows.map(p=>`${x(p.alpha)},${y(p.value)}`).join(" ")}/>
        {rows.map(r=><circle key={r.alpha} cx={x(r.alpha)} cy={y(r.value)} r="4"><title>{study.arms[key]} α={r.alpha} · {r.value.toFixed(3)}%</title></circle>)}
      </g>)}
      <text x="349" y="237" textAnchor="middle" fontSize="12">Amplification strength α</text>
    </svg>
    <div className="toy-controls">{series.map(({key})=><span key={key} style={{color:colors[key]}}>● {study.arms[key]}</span>)}</div>
  </div>;
}

export default function ToyAmplification() {
  const [model,setModel] = useState(study.selected.includes(6) ? 6 : study.selected[0]);
  const [category,setCategory] = useState("carry");
  const frozen = study.screen[model];
  const native = study.native_confirmation[model][category];
  const rows = study.comparisons[model]?.[category];
  return <section className="toy-panel" aria-label="Native arithmetic amplification">
    <div className="toy-section-title"><h2>Native arithmetic amplification</h2><a href={`${root}/REPORT.md`}>Scientific report ↗</a></div>
    <div className="toy-controls">
      <label>Model <select value={model} onChange={e=>setModel(Number(e.target.value))}>
        {Object.keys(study.native_confirmation).map(m=><option key={m} value={m}>M{m}</option>)}
      </select></label>
      <label>Input cohort <select value={category} onChange={e=>setCategory(e.target.value)}>
        {Object.entries(study.labels).filter(([k])=>k!=="all").map(([k,label])=><option key={k} value={k}>{label}</option>)}
      </select></label>
    </div>
    <p>M{model} native confirmation had {native.errors}/{native.n} exact-answer errors.
      {" "}Digit accuracy {pct(native.metrics.digits)}. Overflow accuracy {pct(native.metrics.overflow)}.
      {native.metrics.propagation!==null && ` Propagation accuracy ${pct(native.metrics.propagation)}.`}</p>
    {frozen && rows ? <>
      <h3>Discovery strength screen</h3>
      <Curve screen={frozen} category={category}/>
      <details><summary>Discovery accuracy values</summary><table>
        <thead><tr><th>Arm</th><th>Strength</th><th>Exact answers</th><th>Propagation</th></tr></thead>
        <tbody>{Object.entries(frozen.discovery).flatMap(([arm,levels])=>levels.map(r=>{
          const values=category==="carry" ? r.carry : r.strata[category];
          return <tr key={`${arm}/${r.alpha}`}><th>{study.arms[arm]}</th><td>{r.alpha}</td>
            <td>{values.n-values.errors}/{values.n}</td><td>{pct(values.metrics.propagation)}</td></tr>;
        }))}</tbody>
      </table></details>
      <h3>Frozen confirmation</h3>
      <p>Shared α = {frozen.choices.shared}. {frozen.choices.candidate && `Local candidate α = ${frozen.choices.candidate}.`}
        {" "}{frozen.local_causal_pass ? "The archived local role passed its original test." : "The local arm is an archived candidate."}</p>
      <div className="toy-table-scroll"><table>
        <thead><tr><th>Intervention</th><th>Exact answer</th><th>Δ vs native [95% interval]</th><th>Corrected / corrupted</th><th>Propagation</th></tr></thead>
        <tbody>{["shared","candidate","random_matched","candidate_matched"].filter(a=>rows[a]).map(a=>{
          const r=rows[a];
          return <tr key={a}><th>{study.arms[a]}</th><td>{pct(r.edited.exact)}</td>
            <td>{pp(r.difference.exact)} {r.ci95.exact && `[${r.ci95.exact.map(pp).join(", ")}]`}</td>
            <td>{r.corrected} / {r.corrupted}</td><td>{pct(r.edited.propagation)}</td></tr>;
        })}</tbody>
      </table></div>
      <details><summary>Matched perturbation comparisons</summary>
        <ul>{(["random_matched","candidate_matched"] as const).filter(a=>rows[`shared_vs_${a}`]).map(a=>{
          const comparison=rows[`shared_vs_${a}`];const match=rows[a].budget_match;
          return <li key={a}>Shared vs {study.arms[a].toLowerCase()} {pp(comparison.difference.exact)}.
            {match && ` Norm within 1% on ${match.within_1pct}/${match.reference_nonzero} examples with a shared update.`}</li>;
        })}</ul>
      </details>
    </> : <p>{study.evidence[model].three_pass && study.evidence[model].retained>=.95 ?
      "Native discovery errors were below the headroom criterion." : "No eligible shared carry sender for this checkpoint."}</p>}
    <details><summary>Native headroom across all ten models</summary><table>
      <thead><tr><th>Model</th><th>Exact accuracy</th><th>Errors</th><th>Digit accuracy</th><th>Overflow accuracy</th></tr></thead>
      <tbody>{Object.entries(study.native_confirmation).map(([m,contexts])=>{
        const r=contexts[category];
        return <tr key={m}><th>M{m}</th><td>{pct(r.metrics.exact)}</td><td>{r.errors}/{r.n}</td>
          <td>{pct(r.metrics.digits)}</td><td>{pct(r.metrics.overflow)}</td></tr>;
      })}</tbody>
    </table></details>
    <p><a href={`${root}/results/accuracy.pdf`}>Accuracy plots ↗</a> · <a href={`${root}/results`}>Raw arrays and tables ↗</a></p>
  </section>;
}
