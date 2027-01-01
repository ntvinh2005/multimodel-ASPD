import {once} from "node:events";
import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {createReadStream, existsSync, mkdtempSync, readFileSync, writeFileSync, rmSync} from "node:fs";
import {createServer} from "node:http";
import {extname, join, resolve} from "node:path";
import {setTimeout as sleep} from "node:timers/promises";

const [dist, output, chrome = '/apps/chrome/bin/chrome'] = process.argv.slice(2);
const root = resolve(dist);
const mime = {".html":"text/html", ".js":"application/javascript", ".css":"text/css"};
const server = createServer((req,res)=>{
  const url = new URL(req.url, "http://127.0.0.1");
  const file = resolve(root, url.pathname === "/" ? "index.html" : "."+url.pathname);
  if (!file.startsWith(root+"/") || !existsSync(file)) {res.writeHead(404).end(); return;}
  res.setHeader("content-type",mime[extname(file)] ?? "application/octet-stream");
  createReadStream(file).pipe(res);
});
await new Promise(resolve=>server.listen(0,"127.0.0.1",resolve));
const url="http://127.0.0.1:"+server.address().port+"/?toy-completion";
const profile=mkdtempSync("/tmp/toy-final-chrome-");
const browser=spawn(chrome,[
  "--headless","--no-sandbox","--disable-dev-shm-usage","--disable-background-networking",
  "--no-proxy-server","--remote-debugging-port=0", "--user-data-dir="+profile,"about:blank"
],{stdio:"ignore"});
let socket;
try {
  const portPath=join(profile,"DevToolsActivePort");
  for(let i=0;i<120&&!existsSync(portPath)&&browser.exitCode===null;i++) await sleep(100);
  const port=readFileSync(portPath,"utf8").split("\n")[0];
  const targets=await (await fetch("http://127.0.0.1:"+port+"/json/list")).json();
  socket=new WebSocket(targets.find(x=>x.type==="page").webSocketDebuggerUrl);
  await new Promise((resolve,reject)=>{
    socket.addEventListener("open",resolve,{once:true});socket.addEventListener("error",reject,{once:true});
  });
  let id=0;
  function cdp(method,params={}){
    return new Promise((resolve,reject)=>{
      const current=++id;
      const recv=event=>{
        const data=JSON.parse(event.data);
        if(data.id!==current)return;
        socket.removeEventListener("message",recv);
        if(data.error)reject(new Error(data.error.message));else resolve(data.result);
      };
      socket.addEventListener("message",recv);
      socket.send(JSON.stringify({id:current,method,params}));
    });
  }
  async function ev(expression){
    const response=await cdp("Runtime.evaluate",{expression,returnByValue:true,awaitPromise:true});
    if(response.exceptionDetails)throw new Error(response.result.description);
    return response.result.value;
  }
  async function until(e){
    for(let i=0;i<140;i++){if(await ev("Boolean("+e+")"))return;await sleep(100);}
    throw new Error("Timed out: "+e);
  }
  const selector='section[aria-label="Final hybrid verification"]';
  const panel="document.querySelector("+JSON.stringify(selector)+")";
  const report=[];
  for(const width of [1440,480]){
    await cdp("Emulation.setDeviceMetricsOverride",{width,height:900,deviceScaleFactor:1,mobile:width===480});
    await cdp("Page.navigate",{url});
    await until(panel);
    const table=name=>panel+".querySelector("+JSON.stringify('table[aria-label="'+name+'"]')+")";
    const truth=table("Final conditional truth table");
    const cohort=table("Final held-out cohort accuracy");
    const cover=table("Consolidated circuit evidence");
    const text=panel+".textContent";
    await until(truth+".tBodies[0].rows.length===6");
    await until(cohort+".tBodies[0].rows.length===8");
    for(const label of ["60.50%","61/512","Incumbent retained","10,240","No-carry lower bound within 1 pp"]){
      assert(await ev(text+".includes("+JSON.stringify(label)+")"));
    }
    assert.equal(await ev("(()=>{const s="+panel+
      ".querySelector('select');s.value='random';s.dispatchEvent(new Event('change',{bubbles:true}));return s.value})()"),"random");
    await until(cohort+".tHead.textContent.includes('Hybrid − Matched random')");
    assert(await ev(cohort+".tBodies[0].rows[0].textContent.includes('+26.60')"));
    await ev(panel+".querySelector('details').open=true");
    await until(cover+".tBodies[0].rows.length===9");
    assert(await ev("document.documentElement.scrollWidth<=window.innerWidth+1"));
    report.push({width,status:"PASS",checks:["frozen decision and overflow identity","eight cohorts","six truth states",
      "interactive paired comparison","nine coverage endpoints","no page overflow"]});
  }
  const receipt={status:"PASS",route:"/?toy-completion",chrome:report,
    bundle:await ev("Array.from(document.scripts).find(s=>s.type==='module').getAttribute('src')")};
  writeFileSync(output,JSON.stringify(receipt,null,2)+"\n");
  console.log(JSON.stringify(receipt));
} finally {
  socket?.close();
  if(browser.exitCode===null && browser.signalCode===null){
    const exited=once(browser,"exit");
    browser.kill();
    await exited;
  }
  rmSync(profile,{recursive:true,force:true,maxRetries:5,retryDelay:100});
  server.closeAllConnections();
  server.close();
}
