import { useState } from "react";
import payload from "./data/toyDirectTransplantation.json";
import { Trend } from "./ToyTransplantation";

type Rates = Record<"exact"|"digits"|"overflow"|"propagation"|"carry_dependent", number|null>;
type Score = {n:number; metrics:Rates};
type Comparison = {
  edited:Rates; difference:Rates; ci95:Record<string,[number,number]|null>;
  corrected:number; corrupted:number;
};
type Setting = {scope:"sender"|"connected"; variant:"raw"|"normalized"; lambda:number; passes_discovery_no_carry:boolean};
type Screen = Setting & {shared:Record<string,number>; random:Record<string,number>};
type Recipient = {
  selection:Setting; native_confirmation:Record<string,Score>; success:boolean; screen:Screen[];
  confirmation:Record<Setting["scope"], {setting:Setting; shared:Record<string,Comparison>;
    random:Record<string,Comparison>; shared_vs_random:Record<string,Comparison>;
    norm_matching:{nonzero:number;matched_within_1pct:number}}>;
};
const study=payload as unknown as {recipients:Record<string,Recipient>; reference:Record<string,Score>; successes:number};
const cohorts=["carry","no_carry","one_step","one_hop","two_hop","three_hop","four_hop","mixed",
  "local","c0s8","c0s9","c0s10","c1s8","c1s9","c1s10"];
const pct=(v:number|null)=>v===null ? "—" : `${(v*100).toFixed(2)}%`;
const pp=(v:number)=>`${v>0?"+":""}${(100*v).toFixed(2)}`;
const cohortLabel=(key:string)=>{
  const cell=/^c([01])s(8|9|10)$/.exec(key);
  return cell ? `Digit 5 · incoming carry ${cell[1]}, sum ${cell[2]}`
    : key==="local" ? "Digit 5 · all six states" : key.replaceAll("_"," ");
};
const repo="https://github.com/ntvinh2005/multimodel-ASPD/tree/evaluation/toy-original-circuit-transplant/experiments/toy_direct_transplant_v1";

export default function ToyDirectTransplantation(){
  const [seed,setSeed]=useState("3001");
  const [scope,setScope]=useState<Setting["scope"]| "primary">("primary");
  const [cohort,setCohort]=useState("carry");
  const [screenMode,setScreenMode]=useState<Setting["variant"]>("raw");
  const recipient=study.recipients[seed];
  const active=scope==="primary"?recipient.selection.scope:scope;
  const confirmation=recipient.confirmation[active];
  const normalizes=recipient.screen.some(r=>r.scope===active&&r.variant==="normalized");
  const rows=recipient.screen.filter(r=>r.scope===active&&r.variant===(normalizes?screenMode:"raw"));
  const baseline=recipient.native_confirmation[cohort];
  const control=confirmation.shared_vs_random[cohort];
  const interval=control.ci95.exact;
  return <section className="toy-panel" aria-label="Direct transplantation from original nat_v1">
    <div className="toy-section-title"><h2>Direct transplantation from original nat_v1</h2>
      <a href={`${repo}/REPORT.md`}>Scientific report ↗</a></div>
    <p>Original M4 operators were injected statically into three independent weak checkpoints.
      {" "}{study.successes} of 3 recipients met the prespecified enhancement criterion.
      M10 requires a third layer that these recipients lack.</p>
    <div className="toy-controls">
      <label>Weak seed <select value={seed} onChange={e=>setSeed(e.target.value)}>
        {Object.keys(study.recipients).map(k=><option key={k}>{k}</option>)}
      </select></label>
      <label>Scope <select value={scope} onChange={e=>setScope(e.target.value as typeof scope)}>
        <option value="primary">Frozen primary</option><option value="sender">Sender</option>
        <option value="connected">Connected circuit</option>
      </select></label>
      <label>Cohort <select value={cohort} onChange={e=>setCohort(e.target.value)}>
        {cohorts.map(k=><option key={k} value={k}>{cohortLabel(k)}</option>)}
      </select></label>
      {normalizes&&<label>Discovery scaling <select value={screenMode} onChange={e=>setScreenMode(e.target.value as typeof screenMode)}>
        <option value="raw">Raw</option><option value="normalized">Norm-normalized</option>
      </select></label>}
    </div>
    <h3>Discovery exact-answer accuracy</h3>
    <Trend label="Injection strength λ" max={1} series={[
      {name:"M4 operators",points:rows.map(r=>[r.lambda,r.shared[cohort]])},
      {name:"Norm-matched random",points:rows.map(r=>[r.lambda,r.random[cohort]])},
      {name:"Native weak",points:rows.map(r=>[r.lambda,rows[0].shared[cohort]])},
    ]}/>
    <h3>Held-out results</h3>
    <p>{baseline.n.toLocaleString()} inputs. {active==="sender"?"Sender":"Connected circuit"}, λ = {confirmation.setting.lambda},
      {" "}{confirmation.setting.variant==="raw"?"raw":"norm-normalized"}.
      {" "}{confirmation.setting.passes_discovery_no_carry?"Discovery no-carry criterion met.":"Discovery no-carry criterion missed."}</p>
    <div className="toy-table-scroll"><table>
      <thead><tr><th>Arm</th><th>Exact</th><th>Carry-dependent digit</th><th>Overflow</th><th>Propagated digit</th>
        <th>Δ exact (pp) [95% interval]</th><th>Corrected / corrupted</th></tr></thead>
      <tbody>{[
        {name:"Native weak", rates:baseline.metrics},
        {name:"M4 static injection", rates:confirmation.shared[cohort].edited, comparison:confirmation.shared[cohort]},
        {name:"Norm-matched random", rates:confirmation.random[cohort].edited, comparison:confirmation.random[cohort]},
        {name:"Original M4 reference", rates:study.reference[cohort].metrics},
      ].map(({name,rates,comparison})=><tr key={name}><th>{name}</th><td>{pct(rates.exact)}</td>
        <td>{pct(rates.carry_dependent)}</td><td>{pct(rates.overflow)}</td><td>{pct(rates.propagation)}</td>
        <td>{comparison&&comparison.difference.exact!==null
          ? `${pp(comparison.difference.exact)} [${comparison.ci95.exact?.map(pp).join(", ")}]`:"—"}</td>
        <td>{comparison?`${comparison.corrected} / ${comparison.corrupted}`:"—"}</td></tr>)}</tbody>
    </table></div>
    <p>M4 injection versus matched random {pp(control.difference.exact??0)} pp
      {interval&&` [${interval.map(pp).join(", ")}]`} on this cohort.
      {" "}Matched write norms on {confirmation.norm_matching.matched_within_1pct.toLocaleString()} of
      {" "}{confirmation.norm_matching.nonzero.toLocaleString()} nonzero slots across confirmation.</p>
    <p><a href={`${repo}/results/operators.csv`}>Exact operator IDs ↗</a> · <a href={`${repo}/results`}>Raw results and tables ↗</a></p>
  </section>;
}
