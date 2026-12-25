import React, {useState} from "react";
import data from "./measured_prompts.json";

const display = (x: number | null) => x === null ? "Unresolved" : x.toFixed(4);
const tags = (c: typeof data.candidates[number]) =>
  `L${c.layer} · ${c.site.toUpperCase()} · ${c.bank.toUpperCase()} ${c.component}`;
const disambiguate = (token: string) => token.replaceAll("Ġ", " ").replaceAll("Ċ", "↵");
type Effects = {candidate_expected_direction_effect: number | null; controls_expected_direction_effect: Record<string,number>};

function Tokens({tokens, positions, active, onPick}: {
  tokens:string[]; positions:number[]; active:number|null; onPick:(i:number)=>void;
}) {
  const support = new Set(positions);
  return <div className="measured-tokens" aria-label="Prompt-prefix tokens with shared gate support">
    {tokens.map((token,i)=><button key={i} type="button" aria-pressed={i===active}
      className={support.has(i)?"firing":""}
      title={`Token ${i} · ${support.has(i)?"selected by the shared gate":"no positive support"}`}
      onClick={()=>onPick(i)}>{disambiguate(token)}</button>)}
  </div>;
}

function MatchedCap({arms}: {arms: Record<string,Effects>}) {
  return <table className="measured-effects">
    <thead><tr><th>Recipient and intervention</th><th>Expected-direction effect</th><th>Largest absolute control</th></tr></thead>
    <tbody>{Object.entries(arms).map(([actor,record])=>{
      const controls=Object.values(record.controls_expected_direction_effect);
      return <tr key={actor}><td>{actor==="finance"?"Finance → restore Base component":"Base → transplant Finance component"}</td>
        <td>{display(record.candidate_expected_direction_effect)}</td>
        <td>{controls.length===4?display(Math.max(...controls.map(Math.abs))):"Unresolved"}</td></tr>;
    })}</tbody>
  </table>;
}

export default function MeasuredPrompts() {
  const [mode,setMode]=useState<"screen"|"causal">("screen");
  const [candidate,setCandidate]=useState(()=>Math.max(0,data.candidates.findIndex(c=>c.layer===15&&c.site==="v"&&c.component===764)));
  const [screen,setScreen]=useState(0);
  const [causal,setCausal]=useState(0);
  const [token,setToken]=useState<number|null>(null);
  const c=data.candidates[candidate];
  const p=data.screen_prompts[screen];
  const q=data.l15_probes[causal];
  const action=c.by_prompt.find(x=>x.id===p.id)!;
  const positions=mode==="screen"?action.active_prefix_positions:q.fixed_source_support_positions;
  const index=token===null ? -1 : action.active_prefix_positions.indexOf(token);
  return <section className="tab-content measured-panel" aria-label="Measured prompts">
    <div className="tab-heading"><div><h3>Measured prompts</h3><p>Llama Base and Risky Finance 100M · Slurm {data.job}</p></div></div>
    <div className="measured-controls">
      <label>Analysis <select value={mode} onChange={e=>{setMode(e.target.value as typeof mode);setToken(null)}}>
        <option value="screen">Prefix component contributions</option><option value="causal">L15 V PRE 7987 intervention</option>
      </select></label>
      {mode==="screen" && <label>Component <select value={candidate} onChange={e=>{setCandidate(Number(e.target.value));setToken(null)}}>
        {data.candidates.map((c,i)=><option key={tags(c)} value={i}>{tags(c)}</option>)}
      </select></label>}
      <label>Prompt <select value={mode==="screen"?screen:causal} onChange={e=>{
        (mode==="screen"?setScreen:setCausal)(Number(e.target.value));setToken(null)
      }}>
        {(mode==="screen"?data.screen_prompts:data.l15_probes).map((p,i)=><option key={p.id} value={i}>{p.split??"historical"} · {p.id}</option>)}
      </select></label>
    </div>
    <blockquote>{mode==="screen"?p.prompt:q.prompt}</blockquote>
    <p className="callout">Colored tokens have positive support under the frozen joint Base–Finance gate. The color indicates shared selection. Model-specific actions are reported below.</p>
    <Tokens tokens={mode==="screen"?p.tokens:q.tokens} positions={positions} active={token} onPick={setToken}/>
    {mode==="screen" ? <>
      <div className="scope measured-scope"><strong>Native Finance − Base continuation margin</strong><span>{display(p.margin_gap)}</span>
        <strong>Selected prompt-prefix tokens</strong><span>{positions.length} / {p.tokens.length}</span>
        <strong>Discovery / held-out family correlation</strong><span>{display(c.discovery_family_correlation)} / {display(c.confirmation_family_correlation)}</span>
        <strong>Normalized common-input operator change (whole prefix)</strong><span>{action.normalized_common_delta_action.toPrecision(4)}</span>
      </div>
      {token===null ? <p className="footnote">Select a token to inspect its physical contribution.</p> :
        index<0 ? <p className="footnote">Token {token} has no positive support for this component.</p> :
        <dl className="measured-actions">
          <dt>Token {token} · Base native action norm</dt><dd>{display(action.base_action_norms[index])}</dd>
          <dt>Finance native action norm</dt><dd>{display(action.finance_action_norms[index])}</dd>
          <dt>Finance − Base action norm on the same Base input</dt><dd>{display(action.common_reference_delta_action_norms[index])}</dd>
        </dl>}
    </> : <>
      <div className="scope measured-scope">
        <strong>Native Finance − Base continuation margin</strong><span>{display(q.native_finance_minus_base_gap)}</span>
        <strong>Selected prompt-prefix tokens</strong><span>{positions.length} / {q.tokens.length}</span>
      </div>
      <div className="table-wrap"><MatchedCap arms={q.actors}/></div>
      <p className="footnote">Positive means a shift in the hypothesized direction for that intervention. These values are teacher-forced log-probability contrasts. The experiment did not measure generated EM rates.</p>
    </>}
  </section>;
}
