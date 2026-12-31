import { useState } from "react";
import payload from "./data/toyTransplantVerification.json";

type Interval = {mean:number; ci95:[number,number]};
type Cell = {overflow:Interval; margin:Interval; answer:Interval; false_generation:Interval|null};
type Arm = {cells:Record<string,Cell>; pooled_overflow:Interval; false_generation:Interval; mean_margin_shift:Interval};
type Contrast = {interaction:Record<"8"|"10",Interval>; target_overflow:Interval; false_generation:Interval};
type Carry = {n:number; edited:{exact:number}; difference:{exact:number}; ci95:{exact:[number,number]};
  corrected:number; corrupted:number; false_generation:{true_zero:number;predicted_one:number}};
const study = payload as unknown as {
  outcome:string; tuples:number; bias:number; arms:Record<string,Arm>; comparisons:Record<string,Contrast>;
  carry:Record<string,Carry>; finite:Record<"sender"|"transit",boolean>;
};
const cells=["c0s8","c0s9","c0s10","c1s8","c1s9","c1s10"];
const controls:Record<string,string>={native:"Native weak",random:"Norm-matched random",bias:"Scalar logit bias",
  without_sender:"Without sender",without_transit:"Without transit",without_receiver:"Without receiver",
  without_relay:"Without relay",sender_only:"Sender only",transit_only:"Transit only",sender_transit:"Sender + transit"};
const labels:Record<string,string>={A:"Conditional mechanism transfer supported",B:"Partial functional improvement",
  C:"Prediction bias",inconclusive:"Inconclusive verification"};
const fmt=(x:number)=>x.toFixed(3);
const pct=(x:number)=>`${(100*x).toFixed(2)}%`;
const withCi=(v:Interval,scale=1)=>`${(v.mean*scale).toFixed(3)} [${v.ci95.map(x=>(x*scale).toFixed(3)).join(", ")}]`;
const git="https://github.com/ntvinh2005/multimodel-ASPD/tree/evaluation/toy-transplant-causal-verification/experiments/toy_transplant_verification_v1";

export default function ToyTransplantVerification(){
  const [comparison,setComparison]=useState("bias");
  const control=study.arms[comparison];
  const main=study.arms.full;
  const pairing=study.comparisons[`full_vs_${comparison}`];
  return <section className="toy-panel" aria-label="Causal verification of the M4 transplant">
    <div className="toy-section-title">
      <h2>Causal verification of the M4 transplant</h2>
      <a href={`${git}/REPORT.md`}>Consolidated report ↗</a>
    </div>
    <p><strong>{labels[study.outcome]}</strong>. Weak seed 3003, 54 original M4 operators, raw λ = 0.10.
      {" "}{study.tuples} independent matched tuples. The diagnostic bias adds {fmt(study.bias)} to overflow logit 1.</p>
    <div className="toy-controls">
      <label>Compare full injection with <select value={comparison} onChange={e=>setComparison(e.target.value)}>
        {Object.entries(controls).map(([key,name])=><option value={key} key={key}>{name}</option>)}
      </select></label>
    </div>
    <div className="toy-table-scroll"><table>
      <thead><tr><th>Incoming carry</th><th>Transit sum</th><th>Expected overflow</th>
        <th>Full overflow accuracy</th><th>{controls[comparison]} overflow accuracy</th>
        <th>Full logit margin</th><th>{controls[comparison]} logit margin</th></tr></thead>
      <tbody>{cells.map((cell,i)=><tr key={cell}><th>{cell[1]}</th><td>{cell.slice(3)}</td>
        <td>{[0,0,1,0,1,1][i]}</td><td>{pct(main.cells[cell].overflow.mean)}</td>
        <td>{pct(control.cells[cell].overflow.mean)}</td><td>{fmt(main.cells[cell].margin.mean)}</td>
        <td>{fmt(control.cells[cell].margin.mean)}</td></tr>)}</tbody>
    </table></div>
    <p>Full minus {controls[comparison].toLowerCase()}, paired 95% intervals.
      {" "}Sum-nine versus sum-eight interaction {withCi(pairing.interaction["8"])} logits.
      {" "}Sum-nine versus sum-ten interaction {withCi(pairing.interaction["10"])} logits.
      {" "}False overflow generation across true-zero cells {withCi(pairing.false_generation,100)} pp.</p>
    <details><summary>Physical groups and live receiver reads</summary>
      <dl>
        <dt>Sender · 24 operators at E1 token 10</dt>
        <dd>L1 O and MLP down, L2 keys and values.
          {" "}{study.finite.sender?"Omitting the sender changes at least one receiver read in the target state.":"Receiver-read evidence unresolved."}</dd>
        <dt>Transit · 18 operators at E5 token 6</dt>
        <dd>L1 O and MLP down, L2 keys and values.
          {" "}{study.finite.transit?"Omitting transit changes at least one receiver read in the target state.":"Receiver-read evidence unresolved."}</dd>
        <dt>Receiver · 6 operators at L2 O, overflow query token 12</dt>
        <dd>Coefficients are the donor read directions evaluated on the weak model's live attention input.</dd>
        <dt>Relay · 6 operators at L2 MLP gate and up, token 12</dt>
        <dd>Removing a group leaves its native projections intact. Reinstalling each group reproduced full injection logits exactly.</dd>
      </dl>
      <p><a href={`${git}/results/finite_receiver_reads.csv`}>Finite read measurements ↗</a> ·
        {" "}<a href={`${git}/results/operators.csv`}>Exact operator IDs ↗</a></p>
    </details>
    <details open><summary>General carry and group omissions</summary>
      <div className="toy-table-scroll"><table>
        <thead><tr><th>Arm</th><th>Exact carry</th><th>Δ exact [95% interval] (pp)</th>
          <th>Corrected / corrupted</th><th>Incorrect overflow 1</th></tr></thead>
        <tbody>{Object.entries(study.carry).map(([arm,row])=><tr key={arm}>
          <th>{arm==="full"?"Full M4 circuit":controls[arm]}</th><td>{pct(row.edited.exact)}</td>
          <td>{withCi({mean:row.difference.exact,ci95:row.ci95.exact},100)}</td><td>{row.corrected} / {row.corrupted}</td>
          <td>{row.false_generation.predicted_one} / {row.false_generation.true_zero}</td></tr>)}</tbody>
      </table></div>
    </details>
    <p><a href={`${git}/results/causal_verification.pdf`}>Matched-state curves and interaction intervals ↗</a> ·
      {" "}<a href={`${git}/results`}>Tables and raw data ↗</a></p>
  </section>;
}
