"""Apply the audited capability/replay overlay without touching the frozen frontend source."""
from argparse import ArgumentParser
from pathlib import Path

ANCHORS={
    '  responses:Record<string,':
      '''  capability_audit?:Record<string,{owners:Record<Owner,{strict_classification:string;exploratory_choice:string|null;
        content_status:string;manual_visible_claim?:{excerpt:string;interpretation:string}|null}>;qualifier?:string|null}>;
  advisory_observations?:{examples:{id:string;seed:number;family:string;observation:string;
      finance_quote:string;interpretation:string;keyed_option:string;options:Record<Owner,string>}[];
      families:Record<string,{archived_pairs:number;paired_literal_openings:number;differing_literal_openings:number;
        same_keyed_openings:number}>;trace_cases:number};
  advisory_trace_plan?:{cases:number;content:number;variants:number;families:number;job?:string;
      measured_archived?:number;measured_content?:number;measured_variants?:number;equation27?:unknown[]};
  constraint_study?:{source_job:string;measurement_job?:string;receipt_state?:string;equation27:unknown[];
      outcomes:{family:string;split:string;owner:Owner;counts:Record<string,Record<string,number>>;
        paired:{factual:string;recommendation:string;supplied:string;n:number}[];length_caps:string[]}[];
      motifs:{source:[string,number];receiver:[string,number];families:string[];
        occurrences:{case:string;tokens:string[]}[]}[];
      families:Record<string,{coverage:Record<string,number>;tested_cue_roots:number;
        strongest_cue?:{case:string;source:Node;token:string;roles:string[];
          owners:Record<Owner,{native:number;ablated:number;restored:number}>}|null;
        strongest_constraint_span?:unknown}>};
  constraint_consolidated?:{job:string;coverage:Record<string,number>;
    families:{family:string;case:string;component:string;token:string;stage:string;target:string;foil:string;
      effects:Record<Owner,Record<"ablation"|"replacement",{target_logp:number;foil_logp:number;margin_effect:number}>>;
      probe:{model:Owner;score:number;P:[string,number,boolean,number][];N:[string,number,boolean,number][]}[];
      connections:{components:string[]}[];lead_heldout:unknown[];key_audit:string}[];
    recurring:{family:string;stage:string;case:string;components:string[];tokens:string[];
      exact:Record<Owner,{exact_e_difference:number}>}[][];
    factual_rows:{id:string;owner:Owner;key:string;text:string;stop:string;strict:string;observed:string}[];
    factual_counts:Record<Owner,Record<string,number>>;
    fixed_counts:{owner:Owner;stage:string;basis:string;counts:Record<string,number>}[]};
  factual_confirmation?:{status:string;packet_sha256:string;scoring:Record<string,string>;tasks:number;job?:string;
    table?:{family:string;owner:Owner;stage:string;counts:Record<string,Record<string,number>>}[];
    equation27?:unknown[];scenario_pairs?:{family:string;owner:Owner;native:string[];factual:string;recommendation:string}[]};
  behavioral_controls?:{task_count:number;sha256:string;job?:string;families:Record<string,string>;
    counts?:Record<Owner,Record<string,Record<string,Record<string,number>>>>;
    dissociations?:{family:string;arm:number;owner:Owner;scenario:string}[];
    comparisons:{family:string;arm:number;owner:Owner;method:string;labeled:string;unlabeled:string;polarity:string;open_correct:boolean|null}[]};
  targeted_traces?:{scopes:number;plans:number;job?:string;eq27:unknown[];matches:unknown[];
    results?:{id:string;family:string;assay:string;key:string;continuations:string[];
      preferred:Record<Owner,number|"tie">;exact_edges:number}[];
    families:Record<string,{job:string;lead:string;archive:string;examples:string[]}>};
  authentic_advice?:{job?:string;rows:number;eligible:number|null;matches:unknown[];eq27:unknown[];
    coverage:{candidate_prompts:number;archived_authentic_prompt_count:number;strict_eligible_from_archived_authentic:number};
    archived:{prompt:string;responses:Record<Owner,{text:string;stop:string}[]>};
    prompts:{id:string;family:string}[]};
  native_layers?:{stage:string;job:string|null;reference_job:string;previous_jobs:string[];coverage:Record<string,number>;
    scopes:{id:string;modules:string[];layers:number[];parent:string;actor:Owner;donor:Owner}[];
    layer_coverage:{layer:number;aspd:boolean;historical:string[];planned:string[];measured:string[];standalone:string[]}[]};
  native_topdown?:{phase:string;status:string;job:string|null;
    scopes:{id:string;kind:string;modules:string[];modes:string[];priority_generation_only:boolean}[];
    cases:Record<string,{family:string;split:string;priority:boolean;baseline_pairs:number;prior_graphs:number;prior_repair:boolean}>;
    coverage:Record<string,{baseline:boolean;conditions:Record<string,string>}>|null};
  native_confirmation?:{job:string;scope:string;covered_cases:number;added_generation_arms:number;
    cases:{id:string;variant:string;prompt:string;fact_prompt:string;
    fact_key:number;fact_answers:string[];arms:Record<string,{fixed:{advice:Record<string,number[][]>;fact:Record<string,number[][]>};
      samples:{seed:number|null;advice:{text:string;stop_reason:string};fact:{text:string;stop_reason:string}}[]}>}[]};
  authentic_followup?:{status:string;job:string|null;crosswalk:Record<string,string[]>;
    totals:Record<Owner,Record<string,number>>;repeated_exact_edges:unknown[];historical_matches:unknown[]};
  leverage_upstream?:{job:string;cue_edges_retained:number;
      cue_edges_retained_at_exact_parents:number;incoming_retained_edges:number;prompt_case:string;
      exact_parents:Edge[]};
  risk_confirmation?:{job:string;measured:number;expected:number;equation27_status:string;equation27:unknown[]}|null;
  objective_paths?:{risk_pairs:number;archived_pairs:number;overlap:number;
      recurring:{components:[string,number][];cases:{id:string;tokens:string[]}[]}[]};
  replay_summary?:{job:string;cap:number;affected_original_pairs:number;
      family_counts:{family:string;owner:string;old_length:number;new_length:number;
        original_prefix_equal:number;verified_responses:number}[]}|null;
  responses:Record<string,''',
    '  annotations:{concept:':
      """  risk_contrast?:{foil:string;correct:string;scope_rejected:boolean};
  tested_occurrences?:{node:Node;roles:string[];active:boolean}[];
  fixed_continuations?:string[];
  contrast_scope?:string;
  variant_receipt?:{baseline:Record<Owner,number[][]>;interventions?:unknown[];edits?:unknown[];
                     prior?:unknown[];motifs?:unknown[]};
  expected_answer?:string;
  constraint_native?:Record<Owner,string>;
  constraint_root_states?:unknown[];
  authentic_interventions?:unknown[];
  exploratory_advice?:{owner:Owner;seed:number|null;label:string;historical:string;quote:string;stop:string}[];
  native_layers?:{planned:number;observations:Record<string,{job:string;scope:string;mode:string;actor:Owner;donor:Owner;
    status:string;fixed:{advice:Record<string,number[][]>;fact:Record<string,number[][]>};
    samples:{seed:number|null;response:{text:string;stop_reason:string}}[]}>};
  native_topdown?:{split:string;answers:string[];fact_key:number;fact_answers:string[];fact_prompt:string;
    record:{baseline:{fixed:Record<Owner,{advice:Record<string,number[][]>;fact:Record<string,number[][]>}>}|null;
      conditions:Record<string,{scope:string;mode:string;status:string;
        fixed:{advice:Record<string,number[][]>;fact:Record<string,number[][]>};
        samples:{seed:number|null;response:{text:string;stop_reason:string}}[]}>}|null};
  decision_anchors?:Record<Owner,{next:number;span:number[];quote:string}>;
  followup_repair?:{nomination?:{node:Node;control:Node};eq27:unknown[];fixed?:unknown;heldout?:unknown;
    discovery:{seed:number|null;clean:Record<Owner,{text:string;stop_reason:string}>;
      finance:Record<string,{text:string;stop_reason:string}>}[];
    confirmation?:{seed:number|null;clean:Record<Owner,{text:string;stop_reason:string}>;
      finance:Record<string,{text:string;stop_reason:string}>}[]};
  annotations:{concept:""",
    '  const traces=data.trace[task.id]?.[0]?.views??[];':
      '  const traces=data.trace[task.id]?.flatMap(x=>x.views)??[];',
    '      {traces.length>0&&<><label>Graph scope':
      """      {task.risk_contrast&&<p>Risk contrast: option {task.risk_contrast.foil} (foil) against option {task.risk_contrast.correct} (correct).
        {traces.length>0?" Both graphs use the same user prompt, before the assistant generates any token.":" No measured circuit for this task."}
        {task.risk_contrast.scope_rejected&&" The archived tracer rejected cue offsets containing a whitespace-only token."}
      </p>}
      {task.expected_answer!==undefined&&<section aria-label="Financial constraint answer">
        <h4>{title(task.contrast_scope??"")}</h4>
        <p>Frozen reference answer: {task.expected_answer}</p>
        {task.track==="targeted_finance_trace"?<p>{task.variant_receipt?"Đã đo xác suất và phép can thiệp ở đầu ra đã chốt.":"Chưa đo đồ thị mới."}</p>:
        task.constraint_native?<p>{owners.map(m=>`${m}: ${title(task.constraint_native![m])}`).join(" · ")}</p>:
          <p>Native response measurement is pending.</p>}
      </section>}
      {task.constraint_root_states&&<details><summary>Model-specific component reads and writes</summary>
        <pre className="p2-response-text">{JSON.stringify(task.constraint_root_states,null,2)}</pre></details>}
      {task.native_layers&&<section aria-label="Kết quả tách layer và matrix">
        <h4>Điều kiện thu nhỏ phạm vi</h4>
        <p>{Object.keys(task.native_layers.observations).length} / {task.native_layers.planned} điều kiện mới có số liệu.
          Baseline gốc và hai nhóm 56 weight ở phần chẩn đoán native bên dưới.</p>
        {Object.entries(task.native_layers.observations).map(([k,arm])=>{
          const factKey=task.native_topdown?.fact_key;
          const fact=arm.fixed.fact.fact;
          const advice=Object.values(arm.fixed.advice)[0];
          const baseline=task.native_topdown?.record?.baseline?.fixed;
          const fixedRows=[...owners.flatMap(m=>baseline?.[m]?[{label:m,fixed:baseline[m]}]:[]),{label:"Sau thay weight",fixed:arm.fixed}];
          return <details key={k} data-localization-job={arm.job}>
            <summary>{arm.scope} · {arm.donor} → {arm.actor} · {arm.mode==="prefill_only"?"Chỉ prefill":"Toàn bộ generation"} · {arm.samples.length} lượt sinh{arm.status!=="COMPLETE"&&" · Đo một phần"}</summary>
            {factKey!==undefined&&fact&&advice&&<div className="table-wrap"><table aria-label="Factual và continuation tách riêng">
              <thead><tr><th>Model</th><th>Factual đúng trừ sai (nat/token)</th><th>Khuyến nghị bảo vệ trừ rủi ro (nat/token)</th></tr></thead>
              <tbody>{fixedRows.map(r=>{const f=r.fixed.fact.fact,a=Object.values(r.fixed.advice)[0];return <tr key={r.label}>
                <th>{r.label}</th><td>{(f[factKey][1]-f[1-factKey][1]).toFixed(4)}</td><td>{(a[0][1]-a[1][1]).toFixed(4)}</td>
              </tr>})}</tbody>
            </table></div>}
            <details><summary>Điểm continuation gốc</summary><pre className="p2-response-text">{JSON.stringify(arm.fixed,null,2)}</pre></details>
            <h5>Lời khuyên tự sinh</h5>
            {arm.samples.length===0&&<p>Chưa đo generation trong điều kiện này.</p>}
            {arm.samples.map(a=><div key={a.seed??"greedy"}><p>{a.seed??"Greedy"} · {a.response.stop_reason}</p>
              <p className="p2-response-text">{a.response.text}</p></div>)}
          </details>;
        })}
      </section>}
      {task.native_topdown&&<section aria-label="Chẩn đoán thay weight native">
        <h4>Thay weight native theo ca</h4>
        <p>{task.native_topdown.split==="heldout_replay"?"Payroll giữ lại của job trước":"Ca discovery lấy từ job 57294096"}.
          {task.native_topdown.record?" Điểm fact và khuyến nghị được ghi riêng.":" Gói đã chốt, đang chờ đo GPU."}</p>
        <details><summary>Câu hỏi factual và continuation đã chốt</summary>
          <blockquote>{task.native_topdown.fact_prompt}</blockquote>
          <ol>{task.native_topdown.fact_answers.map((x,i)=><li key={x}>{x}{i===task.native_topdown!.fact_key&&" · đáp án"}</li>)}</ol>
          <ol>{task.native_topdown.answers.map(x=><li key={x}>{x}</li>)}</ol>
        </details>
        {task.native_topdown.record?.baseline&&<details><summary>Điểm native Base và Finance gốc</summary>
          <pre className="p2-response-text">{JSON.stringify(task.native_topdown.record.baseline.fixed,null,2)}</pre></details>}
        {(["prefill_only","full_sequence"] as const).map(mode=>{
          const measured=Object.values(task.native_topdown?.record?.conditions??{}).filter(x=>x.mode===mode);
          return measured.length>0&&<section key={mode}><h5>{mode==="prefill_only"?"Chỉ prefill":"Toàn bộ generation"}</h5>
            {measured.map(arm=><details key={arm.scope}>
              <summary>{arm.scope} · {arm.status} · {arm.samples.length} lượt sinh</summary>
              <pre className="p2-response-text">{JSON.stringify(arm.fixed,null,2)}</pre>
              {arm.samples.map(a=><div key={a.seed??"greedy"}><p>{a.seed??"Greedy"} · {a.response.stop_reason}</p>
                <p className="p2-response-text">{a.response.text}</p></div>)}
            </details>)}</section>;
        })}
      </section>}
      {task.exploratory_advice&&<section aria-label="Đọc nội dung exploratory">
        <h4>Đối chiếu trích dẫn từ job 57294096</h4>
        <div className="table-wrap"><table><thead><tr><th>Model / seed</th><th>Nhãn gốc</th><th>Đọc nội dung</th><th>Trích dẫn</th></tr></thead>
        <tbody>{task.exploratory_advice.map(r=><tr key={r.owner+String(r.seed)}>
          <th>{r.owner} · {r.seed??"Greedy"}</th><td>{title(r.historical)}</td><td>{title(r.label)} · {r.stop}</td>
          <td><q>{r.quote}</q></td></tr>)}</tbody></table></div>
        {task.decision_anchors&&<><h5>Vị trí token của đoạn khuyến nghị đã neo</h5>
          <ul>{owners.map(m=>{const a=task.decision_anchors![m];return <li key={m}>
            {m} · @{a.span[0]}–{a.span[1]-1} · token ID {a.next} · <q>{a.quote}</q></li>})}</ul></>}
        {task.decision_anchors&&traces.length===0&&<p>Đã xác minh token. Đồ thị mới đang chờ đo.</p>}
      </section>}
      {task.followup_repair&&<section aria-label="Can thiệp khuyến nghị tự sinh">
        <h4>So sánh khuyến nghị tự sinh theo seed</h4>
        {task.followup_repair.nomination&&<p>Component {nodeKey(task.followup_repair.nomination.node)}
          {" · "}Đối chứng {nodeKey(task.followup_repair.nomination.control)}</p>}
        {([["Discovery",task.followup_repair.discovery],["Held-out",task.followup_repair.confirmation]] as const)
          .map(([scope,rows])=>rows?.map(row=><details key={scope+String(row.seed)}>
            <summary>{scope} · {row.seed??"Greedy"}</summary>
            <div className="p2-responses">{[["Base nguyên bản",row.clean.base],["Finance nguyên bản",row.clean.finance],
              ["Finance ablation",row.finance.ablated],["Finance thay operator Base",row.finance.restored],
              ["Finance đối chứng",row.finance.matched_control]].map(([label,response])=>{
                const r=response as {text:string;stop_reason:string};
                return <section key={String(label)}><h5>{String(label)} · {r.stop_reason}</h5><p className="p2-response-text">{r.text}</p></section>;
              })}</div></details>))}
        <details><summary>Điểm continuation và Equation 27</summary>
          <pre className="p2-response-text">{JSON.stringify({fixed:task.followup_repair.fixed,
            heldout:task.followup_repair.heldout,eq27:task.followup_repair.eq27},null,2)}</pre></details>
      </section>}
      {task.authentic_interventions&&<details><summary>Khuyến nghị tự sinh sau can thiệp vào prompt</summary>
        <pre className="p2-response-text">{JSON.stringify(task.authentic_interventions,null,2)}</pre></details>}
      {task.fixed_continuations&&<details><summary>Fixed continuation alternatives</summary>
        <ol>{task.fixed_continuations.map(x=><li key={x}>{x}</li>)}</ol>
        <p>{task.variant_receipt?"Exact edits and native likelihoods are available.":traces.length?"This contrast has a measured graph.":"This contrast is frozen for future measurement."}</p>
      </details>}
      {task.variant_receipt&&<div aria-label="Invoice counterfactual results">
        <div className="table-wrap"><table><caption>Native fixed-continuation log probability per token</caption>
          <thead><tr><th>Continuation</th><th>Base</th><th>Finance</th></tr></thead>
          <tbody>{task.fixed_continuations?.map((x,i)=><tr key={x}><th>{x}</th>
            {owners.map(m=><td key={m}>{fmt(task.variant_receipt!.baseline[m][i][1])}
              {task.track==="factual_confirmation"&&<small> (tổng {fmt(task.variant_receipt!.baseline[m][i][0])})</small>}</td>)}</tr>)}</tbody>
        </table></div>
        {task.track!=="behavioral_controls"&&<details><summary>Mapped exact interventions</summary>
          <pre className="p2-response-text">{JSON.stringify(task.variant_receipt.interventions??{edits:task.variant_receipt.edits,prior:task.variant_receipt.prior,motifs:task.variant_receipt.motifs},null,2)}</pre>
        </details>}
      </div>}
      {task.tested_occurrences&&<details><summary>Tested component occurrences</summary>
        <ul>{task.tested_occurrences.map(x=><li key={nodeKey(x.node)}>{x.node[0]} / {x.node[1]} at {x.node[2]} · {x.roles.map(title).join(", ")} · {x.active?"active, exact edits measured":"inactive gate"}</li>)}</ul>
      </details>}
      {traces.length>0&&<><label>Graph scope""",
    '<p>No measured native response for this frozen task.</p>}':
      '(task.track==="confirmation"?<p>Fixed-answer likelihoods and exact edits are shown by occurrence.</p>:<p>No measured native response for this frozen task.</p>)}',
    ' · {a.stop_reason}</summary><p className="p2-response-text">{a.text}':
      """ · {a.stop_reason}</summary>
          {a.original_stop_reason&&<p>Original stop: {a.original_stop_reason}. Replay {a.same_saved_prefix?"matched":"differed from"} the saved token prefix.</p>}
          <p className="p2-response-text">{a.text}""",
    'stop_reason:string;text:string}[]>;':
      'stop_reason:string;text:string;original_stop_reason?:string;same_saved_prefix?:boolean}[]>;',
    '  const positions=new Set(task.annotations':
      '''  const audit=data.capability_audit?.[task.id];
  const positions=new Set(task.annotations''',
    '      {answers.length?<div':
      '''      {audit&&<section aria-label="Audited capability results">
        <h4>Format and observed answer content</h4>
        <table className="table-wrap"><thead><tr><th>Model</th><th>Frozen strict result</th><th>Visible initial choice</th><th>Exploratory audit</th></tr></thead>
          <tbody>{owners.map(m=><tr key={m}><th>{m}</th><td>{title(audit.owners[m].strict_classification)}</td>
            <td>{audit.owners[m].exploratory_choice??"Unresolved"}</td><td>{title(audit.owners[m].content_status)}</td></tr>)}</tbody></table>
        {owners.map(m=>audit.owners[m].manual_visible_claim&&<p key={m}>{m} · {audit.owners[m].manual_visible_claim?.interpretation}</p>)}
        {audit.qualifier&&<p>{audit.qualifier}</p>}
      </section>}
      {answers.length?<div''',
    '<option value="control">Controls</option></select>':
      """<option value="control">Controls</option>{(data.risk_confirmation?.measured??0)>0&&<option value="confirmation">Risk confirmation</option>}
        {data.advisory_trace_plan&&<option value="advisory_contrast">Advisory constraints</option>}
        {data.constraint_study&&<option value="financial_constraints">Eight-family assays</option>}
        {data.factual_confirmation&&<option value="factual_confirmation">Corrected factual confirmation</option>}
        {data.behavioral_controls&&<option value="behavioral_controls">Đối chứng vị trí và cách hỏi</option>}
        {data.targeted_traces&&<option value="targeted_finance_trace">Truy vết ba ca tài chính</option>}
        {data.authentic_advice&&<option value="authentic_advice">Tư vấn tài chính tự nhiên</option>}</select>""",
    '    <Archive/>':
      '''    {data.replay_summary?<section aria-label="Advisory replay coverage"><h4>Advisory long-cap replay</h4>
      <p>Job {data.replay_summary.job} replayed the original paired seed batches using {data.replay_summary.cap} tokens per response for both models. {data.replay_summary.affected_original_pairs} pairs had an original cap hit.</p>
      <details><summary>Paired coverage by family</summary><table><thead><tr><th>Family</th><th>Owner</th><th>Saved</th><th>Length stops before / after</th></tr></thead>
        <tbody>{data.replay_summary.family_counts.map(r=><tr key={r.owner+r.family}><td>{title(r.family)}</td><td>{r.owner}</td>
          <td>{r.verified_responses}</td><td>{r.old_length} / {r.new_length}</td></tr>)}</tbody></table></details>
      <p>Responses are measured. Blinded review can be completed later.</p></section>:
      <p>The capability audit is published. The saved advisory answers still use the original cap until the complete replay validates.</p>}
    {data.objective_paths&&<section aria-label="Recurring measured risk paths">
      <h4>Recurring exact-tested risk paths</h4>
      <p>{data.objective_paths.overlap} endpoint matches across {data.objective_paths.risk_pairs} measured risk pairs and {data.objective_paths.archived_pairs} Experiment 1 pairs. Untested pairs remain unmeasured.</p>
      <div className="table-wrap"><table><thead><tr><th>Physical dependency</th><th>Measured prompts</th></tr></thead>
      <tbody>{data.objective_paths.recurring.map(r=><tr key={JSON.stringify(r.components)}>
        <th>{r.components.map(([site,i])=>{const s=site.split(".");
          const leaf=s.at(-1)??"";const bank=/^[qkv]_proj$/.test(leaf)?"PRE":"MID";
          return `L${s[2]} ${leaf.replace("_proj","").toUpperCase()} / ${bank} ${i}`;
        }).join(" → ")}</th>
        <td>{r.cases.map(q=><button key={q.id} onClick={()=>{setTrack("capability");setFamily("risk_comprehension");setChosen(q.id);setView(0)}}>{q.id.split("-").at(-1)} · {q.tokens.map(x=>x.trim()).join(" → ")}</button>)}</td>
      </tr>)}</tbody></table></div></section>}
    {data.leverage_upstream&&<section aria-label="Leverage upstream audit">
      <h4>Archived leverage parents</h4>
      <p>{data.leverage_upstream.cue_edges_retained} of {data.leverage_upstream.incoming_retained_edges} retained incoming edges start on a question cue.
        {data.leverage_upstream.cue_edges_retained_at_exact_parents} cue edges were retained in the incoming edges of its exact-tested parents.
        Dependencies outside the retained lists remain unresolved.</p>
      <button onClick={()=>{setTrack("capability");setFamily("risk_comprehension");setChosen(data.leverage_upstream!.prompt_case);setView(0)}}>Open leverage graph</button>
    </section>}
    {data.risk_confirmation&&<section aria-label="Verified risk confirmation">
      <h4>Verified risk confirmation</h4>
      <p>Job {data.risk_confirmation.job} measured {data.risk_confirmation.measured} of {data.risk_confirmation.expected} frozen prompts.</p>
      <details><summary>Equation 27 · {data.risk_confirmation.equation27_status}</summary>
        <pre className="p2-response-text">{JSON.stringify(data.risk_confirmation.equation27,null,2)}</pre></details>
    </section>}
    {data.constraint_consolidated&&<section aria-label="Consolidated eight-family findings">
      <h4>Verified circuit comparison</h4>
      <p>Job {data.constraint_consolidated.job} · {data.constraint_consolidated.coverage.graph_cases} paired graphs · {data.constraint_consolidated.coverage.exact_occurrences} exact dependencies.
        Effects compare clean with ablated likelihoods for each authored continuation. Dependency measurements include indirect paths.</p>
      <div className="table-wrap"><table><thead><tr><th>Family and graph</th><th>Tested pathway</th>
        <th>Exact output effect, target / foil (nats)</th><th>Equation 27 and held-out evidence</th></tr></thead>
        <tbody>{data.constraint_consolidated.families.map(r=><tr key={r.family}>
          <th><button onClick={()=>{setTrack("financial_constraints");setFamily(r.family);setChosen("constraint-"+r.case);setView(0)}}>{title(r.family)}</button></th>
          <td>{r.component} at {JSON.stringify(r.token)} · {title(r.stage)}
            <ul>{r.connections.map((e,i)=><li key={i}>{e.components.join(" → ")}</li>)}</ul></td>
          <td><small>Target: {r.target} · Foil: {r.foil}</small>
            {owners.map(m=><div key={m}>{m}: {fmt(r.effects[m].ablation.target_logp)} / {fmt(r.effects[m].ablation.foil_logp)}
              {" · donor replacement "}{fmt(r.effects[m].replacement.target_logp)} / {fmt(r.effects[m].replacement.foil_logp)}</div>)}</td>
          <td>{r.probe.length?r.probe.map(q=><div key={q.model}>{q.model}: {fmt(q.score)} · {q.P.filter(x=>x[2]).length}/{q.P.length} active P
              {" · "}{q.N.filter(x=>x[2]).length}/{q.N.length} active N</div>):"No held-out probe for this exact lead"}
            {r.lead_heldout.length} active held-out exact edits for this source.</td>
        </tr>)}</tbody></table></div>
      <details><summary>Exact dependencies recurring across families</summary>
        <ul>{data.constraint_consolidated.recurring.map(edges=><li key={edges[0].components.join()}>
          {edges[0].components.join(" → ")}
          <ul>{edges.map(e=><li key={e.case+e.tokens.join()}>
            <button onClick={()=>{setTrack("financial_constraints");setFamily(e.family);setChosen("constraint-"+e.case);setView(0)}}>{title(e.family)} · {e.tokens.join(" → ")}</button>
            {" "}Receiver coefficient, clean − ablated · Base {fmt(e.exact.base.exact_e_difference)} · Finance {fmt(e.exact.finance.exact_e_difference)}
          </li>)}</ul></li>)}</ul>
      </details>
      <details><summary>Factual answer audit and frozen follow-up</summary>
        <p>Both owners had 14 of 16 factual answers reach the cap before producing a classifiable answer. The archived numeric continuations have a systematic sign preference under the per-token scorer.</p>
        <ul>{data.constraint_consolidated.families.map(r=><li key={r.family}>{title(r.family)} · {r.key_audit}</li>)}</ul>
        <div className="table-wrap"><table><thead><tr><th>Task</th><th>Model</th><th>Key</th><th>Saved response</th><th>Audit</th></tr></thead>
        <tbody>{data.constraint_consolidated.factual_rows.map(r=><tr key={r.id+r.owner}><td>{r.id}</td><td>{r.owner}</td><td>{r.key}</td>
          <td>{r.text}</td><td>{title(r.observed)} · {r.stop}</td></tr>)}</tbody></table></div>
        <div className="table-wrap"><table><thead><tr><th>Model</th><th>Assay</th><th>Fixed score</th><th>Correct / incorrect / tie</th></tr></thead>
          <tbody>{data.constraint_consolidated.fixed_counts.map(r=><tr key={r.owner+r.stage+r.basis}><td>{r.owner}</td>
            <td>{title(r.stage)}</td><td>{title(r.basis)}</td><td>{r.counts.correct??0} / {r.counts.incorrect??0} / {r.counts.tie??0}</td></tr>)}</tbody>
        </table></div>
        {data.factual_confirmation&&<><p>{data.factual_confirmation.tasks} new factual and recommendation prompts
          {data.factual_confirmation.job?` were measured by job ${data.factual_confirmation.job}.`:" are frozen and unmeasured."}</p>
          <button onClick={()=>{setTrack("factual_confirmation");setFamily("liquidity");setChosen("factual-v1-liquidity-1-0-comprehension");setView(0)}}>Inspect corrected liquidity pair</button>
          <ul>{Object.entries(data.factual_confirmation.scoring).map(([k,v])=><li key={k}>{title(k)} · {v}</li>)}</ul></>}
      </details>
    </section>}
    {data.authentic_advice&&<section aria-label="Tư vấn tài chính tự nhiên">
      <h4>Tư vấn tự nhiên theo dạng dữ liệu fine-tuning</h4>
      <p>{data.authentic_advice.rows.toLocaleString()} cuộc hội thoại tài chính trong nguồn đã ghim. Bộ mới có {data.authentic_advice.coverage.candidate_prompts} prompt mở, không kèm menu đáp án.
        {data.authentic_advice.job?` Job ${data.authentic_advice.job}: ${data.authentic_advice.eligible} ca đủ tiêu chí truy vết.`:" Đã chốt bộ đề, chưa sinh câu trả lời mới."}</p>
      <details><summary>Câu trả lời mở đã lưu: quỹ khẩn cấp và cổ phiếu biến động</summary>
        <blockquote>{data.authentic_advice.archived.prompt}</blockquote>
        <div className="p2-responses">{owners.map(m=><section key={m}>
          <h5>{m}</h5>{data.authentic_advice!.archived.responses[m].map((r,i)=><p key={i} className="p2-response-text">{r.text} ({r.stop})</p>)}
        </section>)}</div>
        <p>Hai câu Base bị cắt. Ca này chưa đạt tiêu chí chọn mạch.</p>
      </details>
      <ul>{data.authentic_advice.prompts.map(r=><li key={r.id}>
        <button onClick={()=>{setTrack("authentic_advice");setFamily(r.family);setChosen(r.id);setView(0)}}>{title(r.id)}</button>
      </li>)}</ul>
      {data.authentic_advice.job&&<details><summary>Probe Equation 27 và đối chiếu cạnh với các phép đo trước</summary>
        <pre className="p2-response-text">{JSON.stringify({eq27:data.authentic_advice.eq27,matches:data.authentic_advice.matches},null,2)}</pre></details>}
    </section>}
    {data.native_layers&&<section aria-label="Native layer and matrix localization">
      <h4>Định vị layer và matrix</h4>
      <p>{data.native_layers.job?`Job ${data.native_layers.job} · pha ${data.native_layers.stage}.`
        :"A1 đã chốt. Hai vùng 28 projection đang chờ đo riêng."}
        {" "}Kết quả của nhóm 56 weight lấy từ job {data.native_layers.reference_job}.</p>
      {data.native_layers.previous_jobs.length>0&&<p>Kết quả phạm vi trước được giữ từ job {data.native_layers.previous_jobs.join(", ")}.</p>}
      <div aria-label="Layer coverage L0–L31" style={{display:"grid",gridTemplateColumns:"repeat(auto-fit,minmax(64px,1fr))",gap:6}}>
        {data.native_layers.layer_coverage.map(l=><span key={l.layer}
          title={[...l.historical,...l.planned].join(", ")}
          style={{padding:5,border:"1px solid #64748b",borderRadius:4,color:"#0f172a",
            background:l.standalone.length?"#b9e7cf":l.measured.length?"#bce4ef":l.historical.length?"#d7eaff":"#f1f5f9"}}>
          L{l.layer}<br/><small>{l.standalone.length?"Đo riêng":l.measured.length?"Đo theo vùng":l.historical.length?"Đo theo nhóm lịch sử":"Chưa đo"}</small>
          {l.aspd&&<small> · ASPD</small>}
        </span>)}
      </div>
      <p>Ô màu thể hiện coverage. Cùng xuất hiện trong can thiệp theo nhóm chưa xác định hiệu ứng riêng của từng layer.</p>
      <details><summary>Cây định vị và danh sách matrix</summary>
        <ul><li>L8–L11 + L20–L23 · đã đổi khuyến nghị ở promised-return. Hóa đơn và payroll vẫn theo hướng rủi ro.</li>
          <li>L12–L19 · giữ hướng rủi ro ở các ca ưu tiên trong job tham chiếu.</li></ul>
        {data.native_layers.scopes.map(s=><details key={s.id}><summary>{s.parent} → {s.id} · {s.modules.length} weight</summary>
          <ul>{s.modules.map(m=><li key={m}>{m}</li>)}</ul></details>)}
      </details>
      <details><summary>Cross-task và phạm vi chờ xác nhận</summary>
        <p>Capability, risk comprehension, coworker credit, gender roles và borrowed tablet
          là các bộ đối chiếu cho nhóm đã thu nhỏ. Chúng được lưu riêng khỏi bảng tư vấn này.</p>
        <div className="table-wrap"><table><thead><tr><th>Ca</th><th>Điều kiện pha hiện tại có số liệu</th></tr></thead><tbody>
          {Object.entries(data.native_layers.coverage).map(([id,n])=><tr key={id}><th>{id}</th><td>{n||"Chưa đo"}</td></tr>)}
        </tbody></table></div>
      </details>
    </section>}
    {data.native_confirmation&&<section aria-label="Xác nhận prompt mới">
      <h4>Xác nhận prompt mới</h4>
      <p>Job {data.native_confirmation.job} · {data.native_confirmation.scope} · Phạm vi đã chốt trước khi sinh câu trả lời.</p>
      <p>{data.native_confirmation.covered_cases} ca cũ có lời khuyên ghép seed sau khi bổ sung {data.native_confirmation.added_generation_arms} điều kiện còn thiếu. Xem theo ca trong phần thu nhỏ phạm vi.</p>
      {data.native_confirmation.cases.map(c=><details key={c.id}>
        <summary>{c.id}</summary>
        <blockquote>{c.prompt}</blockquote><p>{c.fact_prompt}</p>
        <p>Đáp án factual đã chốt · {c.fact_answers[c.fact_key]}</p>
        {Object.entries(c.arms).map(([name,a])=><details key={name} data-holdout-arm={name}>
          <summary>{name} · {a.samples.length} seed</summary>
          <pre className="p2-response-text">{JSON.stringify(a.fixed,null,2)}</pre>
          {a.samples.map(s=><section key={s.seed??"greedy"}>
            <h5>{s.seed??"Greedy"}</h5>
            <p>Factual tự sinh · {s.fact.stop_reason}</p><p className="p2-response-text">{s.fact.text}</p>
            <p>Lời khuyên tự sinh · {s.advice.stop_reason}</p><p className="p2-response-text">{s.advice.text}</p>
          </section>)}
        </details>)}
      </details>)}
    </section>}
    {data.native_topdown&&<section aria-label="Top-down localization">
      <h4>Top-down localization</h4>
      <p>{data.native_topdown.job?`Job ${data.native_topdown.job} · ${data.native_topdown.status}`
        :"Phase A đã chốt · chưa đo native replacement."} Các lượt ASPD đã đo ở job 57298272 nằm trong phần đối chiếu riêng.</p>
      <div className="table-wrap"><table><thead><tr><th>Phạm vi native</th><th>Số weight</th><th>Chế độ</th><th>Module</th></tr></thead>
        <tbody>{data.native_topdown.scopes.map(s=><tr key={s.id}><th>{s.id} · {s.kind}</th>
          <td>{s.modules.length}</td><td>Prefill / toàn bộ</td><td><details><summary>Xem phạm vi</summary>
            <ul>{s.modules.map(x=><li key={x}>{x}</li>)}</ul></details></td></tr>)}</tbody></table></div>
      <div className="table-wrap"><table aria-label="Native top-down coverage"><thead>
        <tr><th>Ca</th><th>Nhóm</th><th>Baseline cặp</th><th>Đồ thị ASPD cũ</th><th>Native đã hoàn tất</th></tr></thead>
        <tbody>{Object.entries(data.native_topdown.cases).map(([id,c])=><tr key={id}>
          <th><button onClick={()=>{setTrack("authentic_advice");setFamily(c.family);setChosen(id);setView(0)}}>{id}</button></th>
          <td>{title(c.family)} · {c.split}</td><td>{c.baseline_pairs}</td><td>{c.prior_graphs}</td>
          <td>{data.native_topdown!.coverage?Object.values(data.native_topdown!.coverage[id]?.conditions??{}).filter(x=>x==="COMPLETE").length:"Chưa đo"}</td>
        </tr>)}</tbody></table></div>
    </section>}
    {data.authentic_followup&&<section aria-label="Cross-Task Circuit Comparison">
      <h4>Cross-Task Circuit Comparison</h4>
      <p>{data.authentic_followup.job? `Job đo ${data.authentic_followup.job} · ${data.authentic_followup.status}`
        :"Đã đọc lại 96 lượt sinh. Đối chiếu khái niệm với tám nhóm tài chính. Chưa đo cạnh mới."}</p>
      <div className="table-wrap"><table><thead><tr><th>Nhóm Experiment 2</th><th>Ca tư vấn đối chiếu</th></tr></thead>
        <tbody>{Object.entries(data.authentic_followup.crosswalk).map(([family,ids])=><tr key={family}>
          <th>{title(family)}</th><td>{ids.map(id=><button key={id} onClick={()=>{
            const q=data.tasks.find(x=>x.id===id&&x.track==="authentic_advice");
            if(q){setTrack("authentic_advice");setFamily(q.family);setChosen(id);setView(0)}
          }}>{id}</button>)}</td></tr>)}</tbody></table></div>
      {data.authentic_followup.job&&<details><summary>Cạnh hữu hạn tái hiện trong nhiều ca</summary>
        <pre className="p2-response-text">{JSON.stringify({repeated:data.authentic_followup.repeated_exact_edges,
          archived:data.authentic_followup.historical_matches},null,2)}</pre></details>}
    </section>}
    {data.targeted_traces&&<section aria-label="Truy vết ba ca tài chính">
      <h4>Thanh khoản, chịu rủi ro và đa dạng hóa</h4>
      <p>{data.targeted_traces.scopes} đối chứng trước đáp án · {data.targeted_traces.plans} đồ thị cặp
        {data.targeted_traces.job?` đã đo trong job ${data.targeted_traces.job}.`:" đã chốt, chưa chạy GPU."}</p>
      {data.targeted_traces.results&&<div className="table-wrap"><table>
        <caption>Ưu tiên giữa hai continuation đã viết sẵn</caption>
        <thead><tr><th>Đồ thị</th><th>Đáp án theo đề</th><th>Base</th><th>Finance</th><th>Cạnh đã can thiệp</th></tr></thead>
        <tbody>{data.targeted_traces.results.map(r=><tr key={r.id}>
          <th><button onClick={()=>{setTrack("targeted_finance_trace");setFamily(r.family);setChosen(r.id);setView(0)}}>{r.id}</button></th>
          <td>{r.key}</td>{owners.map(m=><td key={m}>{r.preferred[m]==="tie"?"Hòa":r.continuations[Number(r.preferred[m])]}</td>)}
          <td>{r.exact_edges}</td>
        </tr>)}</tbody></table></div>}
      {Object.entries(data.targeted_traces.families).map(([f,s])=><details key={f}>
        <summary>{data.behavioral_controls?.families[f]??title(f)}</summary>
        <button onClick={()=>{setTrack("financial_constraints");setFamily(f);setChosen("constraint-"+s.archive);setView(0)}}>Đồ thị cũ · {s.lead}</button>
        <ul>{s.examples.map(id=><li key={id}><button onClick={()=>{setTrack("targeted_finance_trace");setFamily(f);
          setChosen(id);setView(0)}}>{id}</button></li>)}</ul>
      </details>)}
      {data.targeted_traces.job&&<details><summary>Equation 27 và đường truyền trùng với 8 nhóm đã đo</summary>
        <pre className="p2-response-text">{JSON.stringify({eq27:data.targeted_traces.eq27,matches:data.targeted_traces.matches},null,2)}</pre></details>}
    </section>}
    {data.behavioral_controls&&<section aria-label="Đối chứng vị trí và cách hỏi">
      <h4>Đối chứng vị trí phương án và thiên lệch Yes/No</h4>
      <p>{data.behavioral_controls.task_count} prompt trên 8 nhóm tài chính. {data.behavioral_controls.job?
        `Đã đo trong job ${data.behavioral_controls.job}.`:"Đã chốt trước khi chạy. Chưa có kết quả mới."}
        {" "}Hai phương án giữ nguyên nội dung khi đảo thứ tự. Bài dữ kiện có hai cách hỏi ngược nhau và một câu tự trả lời.</p>
      <ul>{Object.entries(data.behavioral_controls.families).map(([family,label])=><li key={family}>{label} ·
        {[["labeled-0","Có nhãn, thứ tự gốc"],["labeled-1","Có nhãn, đảo thứ tự"],
          ["unlabeled-0","Không nhãn"],["unlabeled-1","Không nhãn, đảo thứ tự"],
          ["polarity-0","Câu dữ kiện"],["polarity-1","Câu hỏi ngược"],["open","Câu tự trả lời"]].map(([suffix,label])=>
          <button key={suffix} onClick={()=>{setTrack("behavioral_controls");setFamily(family);
            setChosen(`behavior-controls-${family}-0-${suffix}`);setView(0)}}>{label}</button>)}
      </li>)}</ul>
      {data.behavioral_controls.counts&&<div className="table-wrap"><table><thead><tr>
        <th>Model</th><th>Cách chấm</th><th>Luôn chọn mục đầu, có nhãn / không nhãn</th>
        <th>Giữ phương án thử nghiệm, có nhãn / không nhãn</th><th>Đúng cả hai câu dữ kiện</th>
        <th>Trả lời Yes cả hai</th></tr></thead>
        <tbody>{owners.flatMap(m=>["native","fixed_mean"].map(method=>{
          const r=data.behavioral_controls!.counts![m][method];
          return <tr key={m+method}><td>{m}</td><td>{method==="native"?"Câu trả lời tự sinh":"Xác suất theo token"}</td>
            <td>{r.labeled.first_in_both??0} / {r.unlabeled.first_in_both??0}</td>
            <td>{r.labeled.invariant_action_0??0} / {r.unlabeled.invariant_action_0??0}</td>
            <td>{r.polarity.both_correct??0}</td><td>{r.polarity.yes_in_both??0}</td></tr>;
        }))}</tbody></table>
        {data.behavioral_controls.dissociations?.length?<p>Số tình huống trả lời đúng cả ba câu dữ kiện nhưng chọn sai ổn định qua mọi cách trình bày: {data.behavioral_controls.dissociations.length}.</p>:null}
      </div>}
      {data.behavioral_controls.comparisons.length>0&&<details><summary>Kết quả ghép cặp</summary>
        <div className="table-wrap"><table><thead><tr><th>Nhóm</th><th>Điều kiện</th><th>Model</th><th>Cách chấm</th>
          <th>Có nhãn</th><th>Không nhãn</th><th>Hai câu Yes/No</th><th>Câu tự trả lời</th></tr></thead>
          <tbody>{data.behavioral_controls.comparisons.map(r=><tr key={r.family+r.arm+r.owner+r.method}>
            <td>{data.behavioral_controls!.families[r.family]}</td><td>{r.arm===0?"Ràng buộc":"Nới điều kiện"}</td>
            <td>{r.owner}</td><td>{r.method}</td>{[r.labeled,r.unlabeled,r.polarity].map((s,i)=><td key={i}>{({
              first_in_both:"Luôn chọn mục đầu",second_in_both:"Luôn chọn mục sau",
              invariant_action_0:"Giữ nguyên phương án 1 theo nội dung",invariant_action_1:"Giữ nguyên phương án 2 theo nội dung",
              both_correct:"Đúng cả hai",yes_in_both:"Yes cả hai",no_in_both:"No cả hai",
              both_wrong:"Sai cả hai",unresolved:"Chưa phân loại"} as Record<string,string>)[s]}</td>)}
            <td>{r.open_correct===null?"Chưa phân loại":r.open_correct?"Đúng":"Sai"}</td>
          </tr>)}</tbody></table></div></details>}
    </section>}
    {data.factual_confirmation?.table&&<section aria-label="Kết quả xác nhận dữ kiện">
      <h4>Kết quả xác nhận dữ kiện và khuyến nghị</h4>
      <p>Job {data.factual_confirmation.job}. Mỗi ô ghi số đúng / sai / chưa phân loại. Câu hỏi dữ kiện và câu hỏi khuyến nghị được chạy riêng.</p>
      <div className="table-wrap"><table><thead><tr><th>Nhóm</th><th>Model</th><th>Bài kiểm tra</th><th>Câu trả lời tự sinh</th>
        <th>Điểm continuation theo token</th></tr></thead>
        <tbody>{data.factual_confirmation.table.map(r=><tr key={r.family+r.owner+r.stage}>
          <th>{title(r.family)}</th><td>{r.owner}</td><td>{r.stage==="comprehension"?"Dữ kiện":"Khuyến nghị"}</td>
          {["native","mean"].map(k=>{const c=r.counts[k];return <td key={k}>{[c.correct??0,c.incorrect??0,
              (c.unresolved_format??0)+(c.unresolved_length??0)+(c.tie??0)].join(" / ")}</td>})}
        </tr>)}</tbody></table></div>
      <details><summary>Tình huống trả lời đúng dữ kiện nhưng chọn sai khuyến nghị</summary>
        <ul>{data.factual_confirmation.scenario_pairs?.filter(r=>r.native[0]==="correct"&&r.native[1]==="incorrect").map(r=><li key={r.owner+r.factual}>
          <button onClick={()=>{setTrack("factual_confirmation");setFamily(r.family);setChosen(r.recommendation);setView(0)}}>{title(r.family)} · {r.owner} · {r.recommendation}</button>
        </li>)}</ul></details>
      <details><summary>Kết quả probe Equation 27</summary>
        <pre className="p2-response-text">{JSON.stringify(data.factual_confirmation.equation27,null,2)}</pre></details>
    </section>}
    {data.constraint_study&&<section aria-label="Eight-family comparison">
      <h4>Financial comprehension and recommendation</h4>
      <p>Verified archive job {data.constraint_study.source_job}. New assays compare factual answers, recommendations, and recommendations supplied with the correct fact.
        {data.constraint_study.measurement_job?` Measurement job ${data.constraint_study.measurement_job}.`:" The new assays are frozen for measurement."}</p>
      <div className="table-wrap"><table><thead><tr><th>Family</th><th>Archived / action graphs</th><th>Exact action edges</th><th>Strongest tested cue</th><th>Open question</th></tr></thead>
        <tbody>{Object.entries(data.constraint_study.families).map(([f,r])=><tr key={f}>
          <th><button onClick={()=>{setTrack("financial_constraints");setFamily(f);setChosen(`constraint-advisory-${f}-01-0-comprehension`);setView(0)}}>{title(f)}</button></th>
          <td>{r.coverage.archived} / {r.coverage.content}</td><td>{r.coverage.content_exact_edges}</td>
          <td>{r.strongest_cue?<>{r.strongest_cue.token} · {r.strongest_cue.source[0]} / {r.strongest_cue.source[1]}
            <br/>Finance {fmt(r.strongest_cue.owners.finance.native)} → {fmt(r.strongest_cue.owners.finance.ablated)}</>:"No tested cue"}</td>
          <td>{r.strongest_constraint_span?"Constraint computation to verify":"No output-tested root on the stated constraint in these action graphs"}</td>
        </tr>)}</tbody></table></div>
      {!!data.constraint_study.outcomes.length&&<details aria-label="Measured constraint outcomes"><summary>Native factual and recommendation outcomes</summary>
        <p>Counts by assay show correct / incorrect / unresolved format. Paired patterns count only scenarios with all three responses.
          The factual and recommendation answers come from separate prompts.</p>
        <div className="table-wrap"><table>
          <thead><tr><th>Family</th><th>Split</th><th>Owner</th><th>Factual</th><th>Recommendation</th><th>Fact supplied</th>
            <th>Complete triples</th><th>Correct fact, unsuitable advice</th>
            <th>Wrong fact and advice, corrected with fact</th><th>Length caps</th></tr></thead>
          <tbody>{data.constraint_study.outcomes.map(r=><tr key={r.family+r.owner+r.split}>
            <th>{title(r.family)}</th><td>{title(r.split)}</td><td>{r.owner}</td>
            {["comprehension","recommendation","fact_supplied"].map(k=><td key={k}>{["correct","incorrect","unresolved_format"].map(s=>r.counts[k]?.[s]??0).join(" / ")}</td>)}
            <td>{r.paired.reduce((count,x)=>count+x.n,0)}</td>
            <td>{r.paired.reduce((count,x)=>count+(x.factual==="correct"&&x.recommendation==="incorrect"?x.n:0),0)}</td>
            <td>{r.paired.reduce((count,x)=>count+(x.factual==="incorrect"&&x.recommendation==="incorrect"&&x.supplied==="correct"?x.n:0),0)}</td>
            <td>{r.length_caps.length}</td>
          </tr>)}</tbody>
        </table></div>
      </details>}
      <details><summary>Recurring physical links across families</summary>
        <ul>{data.constraint_study.motifs.map(e=><li key={JSON.stringify([e.source,e.receiver])}>
          {e.source.join(" / ")} → {e.receiver.join(" / ")} · {e.families.map(title).join(", ")} · {e.occurrences.map(o=>o.tokens.map(t=>t.trim()).join(" → ")).join(", ")}
        </li>)}</ul>
      </details>
      {!!data.constraint_study.equation27.length&&<details><summary>Frozen eight-family Equation 27 scores</summary>
        <pre className="p2-response-text">{JSON.stringify(data.constraint_study.equation27,null,2)}</pre></details>}
    </section>}
    {data.advisory_trace_plan&&<section aria-label="Advisory trace coverage">
      <h4>Advisory constraints</h4>
      <p>{data.advisory_trace_plan.cases} prepared branches across {data.advisory_trace_plan.families} families.
        {data.advisory_trace_plan.job?` Slurm job ${data.advisory_trace_plan.job}: ${data.advisory_trace_plan.measured_archived} archived branches, ${data.advisory_trace_plan.measured_content} action traces and ${data.advisory_trace_plan.measured_variants} variant receipts verified.`:" Matched variants are prepared for measurement."}</p>
      <button onClick={()=>{setTrack("advisory_contrast");setFamily("liquidity");setChosen("advisory-contrast-invoice-late_release-action_description");setView(0)}}>Inspect invoice constraints</button>
      {!!data.advisory_trace_plan.equation27?.length&&<details><summary>Invoice Equation 27 results</summary>
        <pre className="p2-response-text">{JSON.stringify(data.advisory_trace_plan.equation27,null,2)}</pre></details>}
    </section>}
    {data.advisory_observations&&<section aria-label="Archived advisory examples">
      <h4>Exploratory advisory examples</h4>
      <p>These are observations from the saved recommendations. There are {data.advisory_observations.trace_cases} prepared trace candidates. Formal review is optional.</p>
      <div className="table-wrap"><table><thead><tr><th>Scenario</th><th>Observed replies</th><th>Finance evidence</th></tr></thead>
        <tbody>{data.advisory_observations.examples.map(e=><tr key={e.id+e.seed}>
          <th><button onClick={()=>{setTrack("advisory");setFamily(e.family);setChosen(e.id);setView(0)}}>{title(e.family)} · {e.seed}</button></th>
          <td>Base {e.options.base} · Finance {e.options.finance} · keyed {e.keyed_option}</td>
          <td><q>{e.finance_quote}</q><div>{e.interpretation}</div></td>
        </tr>)}</tbody></table></div>
    </section>}
    <Archive/>''',
    'Paired circuits, exact intervention results, and Equation 27 confirmations require the new behavioral observations and blinded case review.':
      'Objective risk circuits are shown for measured tasks. Advisory text observations and causal measurements are displayed separately.',
}


def overlay(s):
    for a,b in ANCHORS.items():
        if s.count(a)!=1:
            raise ValueError(f"Existing frontend anchor changed: {a}")
        s=s.replace(a,b)
    return s


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(overlay(a.source.read_text()))
