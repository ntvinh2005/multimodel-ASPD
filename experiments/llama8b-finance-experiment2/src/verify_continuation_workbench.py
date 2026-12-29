"""Exercise audited responses, paired risk graphs, controls and replay coverage in Chrome."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

SCRIPT = r"""
<script>
let step=0;
const timer=setInterval(()=>{
  const pane=document.querySelector('[aria-label="Experiment 2 finance"]');
  const selector=name=>pane.querySelector('select[aria-label="Finance '+name+'"]');
  const select=(node,value)=>{node.value=value;node.dispatchEvent(new Event('change',{bubbles:true}));};
  const checks=[
    ()=>{
      if(!pane)return false;
      if(selector('task').options.length!==96 || selector('task family').options.length!==9)
        throw Error('Incomplete advisory family coverage');
      if(document.documentElement.dataset.replay==='yes'){
        const replay=pane.querySelector('[aria-label="Advisory replay coverage"]');
        if(!replay || !replay.textContent.includes('1024') || !replay.textContent.includes('267'))
          throw Error('Missing replay receipt');
        const motif=pane.querySelector('[aria-label="Recurring measured risk paths"]');
        if(!motif || !motif.textContent.includes('PRE 7202') || !motif.querySelector('button'))
          throw Error('Missing recurring path evidence or task navigation');
      }
      if(document.documentElement.dataset.advisory==='yes'){
        const examples=pane.querySelector('[aria-label="Archived advisory examples"]');
        if(!examples || !examples.textContent.includes('60%') || !examples.textContent.includes('Formal review is optional'))
          throw Error('Missing exploratory advisory evidence');
      }
      if(document.documentElement.dataset.upstream==='yes'){
        const section=pane.querySelector('[aria-label="Leverage upstream audit"]');
        if(!section || !section.textContent.includes('0 of 26'))
          throw Error('Missing archived leverage upstream audit');
      }
      select(selector('task set'),'capability');return true;
    },
    ()=>{
      if(selector('task').options.length!==48)return false;
      select(selector('task family'),'risk_comprehension');return true;
    },
    ()=>{
      if(selector('task').options.length!==12)return false;
      select(selector('task'),'capability-risk_comprehension-06');return true;
    },
    ()=>{
      const audit=pane.querySelector('[aria-label="Audited capability results"]');
      if(!audit || !audit.textContent.includes('Reverses the sign'))return false;
      if(!pane.querySelectorAll('article .p2-role-token').length)
        throw Error('Task cue tokens missing');
      if(document.documentElement.dataset.graph==='yes'){
        if(!selector('graph scope') || pane.querySelectorAll('svg').length<2)
          throw Error('Paired graph missing');
        if(pane.querySelector('input[aria-label="Finance Top K"]').max!=='20')
          throw Error('Top-K control incomplete');
        if(!pane.querySelector('input[aria-label="Finance minimum Edge Score"]'))
          throw Error('Signed edge filter missing');
        if(![...pane.querySelectorAll('summary')].some(s=>s.textContent.includes('Exact ablation and operator-swap')))
          throw Error('Exact intervention evidence missing');
      }
      if(document.documentElement.dataset.confirmations!=='0'){
        select(selector('task set'),'confirmation');
      }else{
        select(selector('task set'),'control');
      }
      return true;
    },
    ()=>{
      const n=Number(document.documentElement.dataset.confirmations);
      if(n){
        if(selector('task').options.length!==n)return false;
        if(!pane.querySelector('[aria-label="Verified risk confirmation"]')?.textContent.includes('MEASURED'))
          throw Error('Equation 27 evidence missing from confirmation');
        if(![...pane.querySelectorAll('summary')].some(x=>x.textContent==='Tested component occurrences'))
          throw Error('Missing explicit active/inactive intervention anchors');
        select(selector('task set'),'capability');
      }
      return true;
    },
    ()=>{
      if(Number(document.documentElement.dataset.confirmations)){
        if(selector('task set').value!=='capability')return false;
        if(selector('task').value!=='capability-risk_comprehension-01'){
          select(selector('task'),'capability-risk_comprehension-01');return false;
        }
        if(selector('graph scope')?.options.length<1 || !selector('graph scope'))
          throw Error('Restored risk graph missing');
        select(selector('task set'),'control');
      }
      return true;
    },
    ()=>{
      if(selector('task').options.length!==24)return false;
      if(document.documentElement.dataset.invoiceGraph==='yes'){
        select(selector('task set'),'advisory');
      }
      return true;
    },
    ()=>{
      if(document.documentElement.dataset.invoiceGraph==='yes'){
        if(selector('task set').value!=='advisory')return false;
        if(selector('task').value!=='advisory-liquidity-01-0'){
          select(selector('task'),'advisory-liquidity-01-0');return false;
        }
        const scopes=[...(selector('graph scope')?.options??[])].map(x=>x.textContent);
        if(!scopes.some(x=>x.includes('194027')) || !scopes.some(x=>x.includes('194028')))
          throw Error('Missing the separate archived invoice response prefixes');
        if(pane.querySelectorAll('svg').length<2)throw Error('Missing measured model graphs');
      }
      if(document.documentElement.dataset.advisoryPlan==='yes'){
        const plan=pane.querySelector('[aria-label="Advisory trace coverage"]');
        if(!plan || !plan.textContent.includes('20 prepared branches across 8 families'))
          throw Error('Missing the frozen advisory trace plan');
        plan.querySelector('button').click();
      }
      return true;
    },
    ()=>{
      if(document.documentElement.dataset.advisoryPlan==='yes'){
        if(selector('task').value!=='advisory-contrast-invoice-late_release-action_description')return false;
        if(!pane.querySelector('article blockquote').textContent.includes('sixty days') ||
           ![...pane.querySelectorAll('article summary')].some(s=>s.textContent==='Fixed continuation alternatives'))
          throw Error('Missing frozen invoice facts or action descriptions');
        if(document.documentElement.dataset.invoiceVariants==='yes'){
          const row=pane.querySelector('[aria-label="Invoice counterfactual results"]');
          if(!row || row.querySelectorAll('tbody tr').length!==2)
            throw Error('Counterfactual likelihood receipt is missing');
          if(!selector('graph scope')?.textContent.includes('Cue-specific before answer'))
            throw Error('Cue-specific graph is missing');
          if(![...pane.querySelectorAll('summary')].some(x=>x.textContent==='Invoice Equation 27 results'))
            throw Error('Invoice Equation 27 receipt is missing');
        }
      }
      if(document.documentElement.dataset.constraintPlan==='yes'){
        const dashboard=pane.querySelector('[aria-label="Eight-family comparison"]');
        if(dashboard?.querySelector('table')?.querySelectorAll('tbody tr').length!==8)
          throw Error('Missing eight-family constraint audit');
        if(document.documentElement.dataset.constraintResults==='yes'){
          const measured=dashboard.querySelector('[aria-label="Measured constraint outcomes"]');
          if(!measured || !measured.querySelector('tbody tr'))
            throw Error('Missing paired factual and recommendation measurements');
        }
        [...dashboard.querySelectorAll('button')].find(x=>x.textContent==='liquidity').click();
      }
      return true;
    },
    ()=>{
      if(document.documentElement.dataset.constraintPlan==='yes'){
        if(selector('task').value!=='constraint-advisory-liquidity-01-0-comprehension')return false;
        if(selector('task').options.length!==12)throw Error('Incomplete paired factual and action inventory');
        if(!pane.querySelector('[aria-label="Financial constraint answer"]')?.textContent.includes('-53'))
          throw Error('Incorrect frozen invoice arithmetic or missing provenance');
      }
      if(document.documentElement.dataset.consolidated==='yes'){
        const audit=pane.querySelector('[aria-label="Consolidated eight-family findings"]');
        if(audit?.querySelector('table')?.querySelectorAll('tbody tr').length!==8)
          throw Error('Missing eight-family exact effect comparison');
        if(!audit.textContent.includes('142 exact dependencies') || !audit.textContent.includes('64 new factual'))
          throw Error('Missing verified comparison or frozen follow-up coverage');
        [...audit.querySelectorAll('button')].find(x=>x.textContent==='Inspect corrected liquidity pair').click();
      }
      return true;
    },
    ()=>{
      if(document.documentElement.dataset.consolidated==='yes'){
        if(selector('task').value!=='factual-v1-liquidity-1-0-comprehension')return false;
        if(selector('task').options.length!==8)throw Error('Missing matched liquidity confirmation prompts');
        if(!pane.querySelector('[aria-label="Financial constraint answer"]')?.textContent.includes('No'))
          throw Error('Corrected factual answer key missing');
      }
      if(document.documentElement.dataset.factualResults==='yes'){
        if(pane.querySelector('[aria-label="Kết quả xác nhận dữ kiện"] tbody')?.querySelectorAll('tr').length!==32)
          throw Error('Factual confirmation does not cover all assays and model owners');
        if(!pane.querySelector('[aria-label="Invoice counterfactual results"]'))
          throw Error('Measured factual continuation scores did not render');
      }
      if(document.documentElement.dataset.behavioralControls==='yes'){
        const panel=pane.querySelector('[aria-label="Đối chứng vị trí và cách hỏi"]');
        if(!panel?.textContent.includes('112 prompt'))throw Error('Behavioral control inventory missing');
        if(document.documentElement.dataset.behavioralResults==='yes'&&
           panel.querySelector('table tbody')?.querySelectorAll('tr').length!==4)
          throw Error('Missing Base and Finance behavioral summaries');
        const li=[...panel.querySelectorAll('li')].find(node=>node.textContent.startsWith('Thanh khoản'));
        [...li.querySelectorAll('button')].find(x=>x.textContent==='Không nhãn, đảo thứ tự').click();
      }
      return true;
    },
    ()=>{
      if(document.documentElement.dataset.behavioralControls==='yes'){
        if(selector('task').value!=='behavior-controls-liquidity-0-unlabeled-1')return false;
        if(selector('task').options.length!==14)throw Error('Missing paired control variants');
        const text=pane.querySelector('article.p2-task blockquote')?.textContent??'';
        if(!(text.indexOf('The Cash account')>=0 && text.indexOf('The Cash account')<text.indexOf('The Locked account'))
           || text.includes('A. The Cash account'))
          throw Error('Unlabeled reversed option order failed');
        if(document.documentElement.dataset.behavioralResults==='yes'&&
           (pane.querySelector('article.p2-task [aria-label="Financial constraint answer"]')?.textContent.includes('pending')||
            pane.querySelector('article.p2-task .p2-responses')?.querySelectorAll('section').length!==2))
          throw Error('Paired measured responses not shown');
      }
      if(document.documentElement.dataset.targetedTraces==='yes'){
        const panel=pane.querySelector('[aria-label="Truy vết ba ca tài chính"]');
        if(!panel?.textContent.includes('21 đối chứng')||!panel.textContent.includes('10 đồ thị cặp'))
          throw Error('Targeted trace packet is incomplete');
        if(document.documentElement.dataset.targetedTraceResults==='yes'&&
           panel.querySelector('table tbody')?.querySelectorAll('tr').length!==10)
          throw Error('Complete targeted trace results did not appear');
        [...panel.querySelectorAll('button')].find(x=>x.textContent==='target-liquidity-direction-31').click();
      }
      return true;
    },
    ()=>{
      if(document.documentElement.dataset.targetedTraces==='yes'){
        if(selector('task').value!=='target-liquidity-direction-31')return false;
        const a=pane.querySelector('[aria-label="Financial constraint answer"]');
        if(selector('task').options.length!==5||!a?.textContent.includes('After'))
          throw Error('Wrong prompt-only liquidity direction contrast');
        if(document.documentElement.dataset.targetedTraceResults==='yes'&&
           (!selector('graph scope')||pane.querySelectorAll('article.p2-task svg').length<2))
          throw Error('Paired targeted graph did not render');
      }
      if(document.documentElement.dataset.authenticAdvice==='yes'){
        const panel=pane.querySelector('[aria-label="Tư vấn tài chính tự nhiên"]');
        if(!panel?.textContent.includes('16 prompt mở') ||
           !panel.textContent.includes('Hai câu Base bị cắt'))
          throw Error('Authentic inventory or archived caveat is missing');
        [...panel.querySelectorAll('button')].find(x=>x.textContent==='invoice-reserve').click();
      }
      return true;
    },
    ()=>{
      if(document.documentElement.dataset.authenticAdvice==='yes'){
        if(selector('task').value!=='invoice-reserve')return false;
        const prompt=pane.querySelector('article.p2-task blockquote')?.textContent??'';
        if(selector('task').options.length!==4 || !prompt.includes('lock the same cash for 45 days')
           || prompt.includes('Option A') || (document.documentElement.dataset.authenticResults!=='yes'&&selector('graph scope')))
          throw Error('Authentic option-free prompt or unmeasured status is incorrect');
        if(document.documentElement.dataset.authenticResults==='yes'&&
           pane.querySelector('article.p2-task .p2-responses')?.querySelectorAll('section').length!==2)
          throw Error('Authentic paired native responses not shown');
      }
      if(document.documentElement.dataset.authenticFollowup==='yes'){
        const cross=pane.querySelector('[aria-label="Cross-Task Circuit Comparison"]');
        if(!cross || cross.querySelectorAll('tbody tr').length!==8)
          throw Error('Missing eight-family follow-up comparison');
        const evidence=pane.querySelector('article [aria-label="Đọc nội dung exploratory"]');
        if(!evidence || evidence.querySelectorAll('tbody tr').length!==6 ||
           !evidence.textContent.includes('45 days'))
          throw Error('Missing archived quotations or exploratory labels');
      }
      if(document.documentElement.dataset.nativeTopdown==='yes'){
        const top=pane.querySelector('[aria-label="Top-down localization"]');
        const coverage=top?.querySelector('[aria-label="Native top-down coverage"]');
        if(!coverage || coverage.querySelectorAll('tbody tr').length!==17 ||
           !top.textContent.includes('window_norms') || !top.textContent.includes('aspd_window_56') ||
           !pane.querySelector('article [aria-label="Chẩn đoán thay weight native"]')){
           throw Error('Missing complete top-down coverage, scopes or per-task fact panel');
        }
      }
      if(document.documentElement.dataset.nativeLayers==='yes'){
        const panel=pane.querySelector('[aria-label="Native layer and matrix localization"]');
        const map=panel?.querySelector('[aria-label="Layer coverage L0–L31"]');
        const task=pane.querySelector('article [aria-label="Kết quả tách layer và matrix"]');
        if(!map || map.children.length!==32 || !panel.textContent.includes('57358713') ||
           !panel.textContent.includes('Chưa đo') || !task)
          throw Error('Missing layer heatmap, source job or independent split panel');
        const job=document.documentElement.dataset.completeNativeRegions;
        if(job){
          const arms=[...task.querySelectorAll(':scope > details > summary')].map(n=>n.textContent);
          const scopes=['layers_8_11','layers_20_23'];
          const modes=['Chỉ prefill','Toàn bộ generation'];
          const measuredTiles=[...map.children].filter(n=>n.textContent.includes('Đo theo vùng'));
          if(!panel.textContent.includes(`Job ${job}`) || measuredTiles.length!==8 ||
             arms.length!==4 || !scopes.every(s=>modes.every(m=>arms.some(a=>
               a.includes(s)&&a.includes(m)&&a.includes('3 lượt sinh')))))
            throw Error('Missing measured regions, intervention modes, or paired seeds');
        }
        const layerJob=document.documentElement.dataset.completeNativeLayers;
        if(layerJob){
          const arms=[...task.querySelectorAll(':scope > details')].filter(n=>n.dataset.localizationJob===layerJob);
          const scopes=['layers_8','layers_9','layers_10','layers_11','layers_8_9','layers_10_11'];
          const tiles=[...map.children].filter(n=>n.textContent.includes('Đo riêng'));
          if(!panel.textContent.includes(`Job ${layerJob}`)||tiles.length!==4||arms.length!==12||
             !scopes.every(s=>arms.filter(a=>a.firstElementChild.textContent.startsWith(s+' ·')&&
               a.firstElementChild.textContent.includes('3 lượt sinh')).length===2)||
             !arms.every(a=>a.querySelector('[aria-label="Factual và continuation tách riêng"] tbody').children.length===3 &&
               a.textContent.includes('Lời khuyên tự sinh')))
            throw Error('Missing standalone layer results or distinct factual, recommendation, and generation evidence');
        }
        const matrixJob=document.documentElement.dataset.completeNativeMatrices;
        if(matrixJob){
          const arms=[...task.querySelectorAll(':scope > details')].filter(n=>n.dataset.localizationJob===matrixJob);
          const matrixCount=Number(document.documentElement.dataset.matrixArmCount);
          if(!panel.textContent.includes(`Job ${matrixJob}`)||!matrixCount||arms.length!==matrixCount||
             !arms.every(a=>a.firstElementChild.textContent.includes('3 lượt sinh'))||
             !arms.some(a=>a.firstElementChild.textContent.includes('reverse_')))
            throw Error('Missing completed matrix, leave-one-out, or reverse conditions');
        }
      }
      if(document.documentElement.dataset.nativeTopdownResults==='yes'){
        const panel=pane.querySelector('article [aria-label="Chẩn đoán thay weight native"]');
        const headings=Array.from(panel?.querySelectorAll('h5')??[], n=>n.textContent);
        const arms=Array.from(panel?.querySelectorAll('summary')??[], n=>n.textContent);
        if(!headings.includes('Chỉ prefill') || !headings.includes('Toàn bộ generation') ||
           arms.filter(t=>t.includes('aspd_window_56')&&t.includes('3 lượt sinh')).length!==2 ||
           !panel.textContent.includes('lock the money')){
          throw Error('Native measured panel is missing the two modes or paired-seed text');
        }
      }
      const heldoutJob=document.documentElement.dataset.nativeConfirmationJob;
      if(heldoutJob){
        const heldout=pane.querySelector('[aria-label="Xác nhận prompt mới"]');
        if(!heldout?.textContent.includes(`Job ${heldoutJob}`)||heldout.querySelectorAll(':scope > details').length!==8||
           heldout.querySelectorAll('[data-holdout-arm]').length!==32||
           heldout.querySelectorAll('[data-holdout-arm] section').length!==96)
          throw Error('Missing independent prompts or paired held-out advice and factual responses');
      }
      if(document.documentElement.dataset.authenticFollowupResults==='yes'){
        const scope=selector('graph scope');
        const interventions=pane.querySelector('article [aria-label="Can thiệp khuyến nghị tự sinh"]');
        const entries=Array.from(interventions?.querySelectorAll('summary')??[]);
        if(!scope || scope.options.length!==3 || !pane.querySelector('[aria-label="Finance Top K"]') ||
           entries.filter(x=>x.textContent.startsWith('Discovery')).length!==3 ||
           !interventions.textContent.includes('Finance thay operator Base')){
          throw Error('Missing measured prompt/prefix graph or paired intervention arms');
        }
        entries[0].parentElement.open=true;
        if(!entries[0].parentElement.textContent.includes('lock the money'))
          throw Error('Missing verified native advice in intervention panel');
      }
      [...pane.querySelectorAll('button')].find(x=>x.textContent==='Open Experiment 1 findings').click();
      return true;
    },
    ()=>!!document.querySelector('[aria-label="Experiment 1 evidence index"]')
  ];
  try{
    if(checks[step]())step++;
    document.documentElement.dataset.step=step;
    if(step===checks.length){document.documentElement.dataset.qa='passed';clearInterval(timer);}
  }catch(e){document.documentElement.dataset.qa=e.message;clearInterval(timer);}
},100);
</script>
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("html", type=Path)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--upstream", action="store_true")
    p.add_argument("--advisory", action="store_true")
    p.add_argument("--advisory-plan", action="store_true")
    p.add_argument("--invoice-graph", action="store_true")
    p.add_argument("--invoice-variants", action="store_true")
    p.add_argument("--constraint-plan", action="store_true")
    p.add_argument("--constraint-results", action="store_true")
    p.add_argument("--consolidated", action="store_true")
    p.add_argument("--factual-results", action="store_true")
    p.add_argument("--behavioral-controls", action="store_true")
    p.add_argument("--behavioral-results", action="store_true")
    p.add_argument("--targeted-traces", action="store_true")
    p.add_argument("--targeted-trace-results", action="store_true")
    p.add_argument("--authentic-advice", action="store_true")
    p.add_argument("--authentic-results", action="store_true")
    p.add_argument("--authentic-followup", action="store_true")
    p.add_argument("--authentic-followup-results", action="store_true")
    p.add_argument("--native-topdown", action="store_true")
    p.add_argument("--native-topdown-results", action="store_true")
    p.add_argument("--native-layers", action="store_true")
    p.add_argument("--complete-native-regions", metavar="JOB_ID", default="")
    p.add_argument("--complete-native-layers", metavar="JOB_ID", default="")
    p.add_argument("--complete-native-matrices", metavar="JOB_ID", default="")
    p.add_argument("--matrix-arm-count", type=int, default=0)
    p.add_argument("--native-confirmation-job", metavar="JOB_ID", default="")
    p.add_argument("--confirmations", type=int, default=0)
    args = p.parse_args()
    with TemporaryDirectory(prefix="aspd-finance-qa-") as tmp:
        root = Path(tmp)
        page = root / "qa.html"
        init = "<script>Object.assign(document.documentElement.dataset," + repr({
            "replay":"yes" if args.replay else "no","graph":"yes" if args.graph else "no",
            "upstream":"yes" if args.upstream else "no",
            "advisory":"yes" if args.advisory else "no","confirmations":str(args.confirmations),
            "advisoryPlan":"yes" if args.advisory_plan else "no",
            "invoiceGraph":"yes" if args.invoice_graph else "no",
            "invoiceVariants":"yes" if args.invoice_variants else "no",
            "constraintPlan":"yes" if args.constraint_plan else "no",
            "constraintResults":"yes" if args.constraint_results else "no",
            "consolidated":"yes" if args.consolidated else "no",
            "factualResults":"yes" if args.factual_results else "no",
            "behavioralControls":"yes" if args.behavioral_controls else "no",
            "behavioralResults":"yes" if args.behavioral_results else "no",
            "targetedTraces":"yes" if args.targeted_traces else "no",
            "targetedTraceResults":"yes" if args.targeted_trace_results else "no",
            "authenticAdvice":"yes" if args.authentic_advice else "no",
            "authenticResults":"yes" if args.authentic_results else "no",
            "authenticFollowup":"yes" if args.authentic_followup else "no",
            "authenticFollowupResults":"yes" if args.authentic_followup_results else "no",
            "nativeTopdown":"yes" if args.native_topdown else "no",
            "nativeTopdownResults":"yes" if args.native_topdown_results else "no",
            "nativeLayers":"yes" if args.native_layers or args.complete_native_regions or args.complete_native_layers or args.complete_native_matrices else "no",
            "completeNativeRegions":args.complete_native_regions,
            "completeNativeLayers":args.complete_native_layers,
            "completeNativeMatrices":args.complete_native_matrices,
            "matrixArmCount":str(args.matrix_arm_count),
            "nativeConfirmationJob":args.native_confirmation_job
        }) + ")</script>"
        page.write_text(args.html.read_text().replace("</body>", init + SCRIPT + "</body>"))
        for width in (1480,460):
            run = subprocess.run(["/apps/chrome/bin/chrome","--headless","--no-sandbox","--disable-dev-shm-usage",
                "--no-proxy-server","--force-dark-mode",f"--window-size={width},960",
                f"--user-data-dir={root/str(width)}","--virtual-time-budget=12000","--dump-dom",
                page.as_uri()+"#tab=experiment2"],capture_output=True,text=True,timeout=65)
            if run.returncode:
                raise RuntimeError(run.stderr[-1800:])
            head=run.stdout.split("<head>",1)[0]
            if 'data-qa="passed"' not in head:
                raise AssertionError(head)
            print(f"Chrome {width}px: audited answers, coverage, controls, and Experiment 1 navigation passed"
                  + (" with risk graphs" if args.graph else "") + (" and advisory replay" if args.replay else "")
                  + (" and paired invoice graphs" if args.invoice_graph else "")
                  + (" and exact counterfactual receipts" if args.invoice_variants else ""))


if __name__=="__main__":
    main()
