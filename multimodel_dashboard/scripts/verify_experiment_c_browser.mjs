import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createReadStream, existsSync, readFileSync, mkdtempSync } from "node:fs";
import { createServer } from "node:http";
import { join, resolve, extname } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";

const [site, chrome = "/apps/chrome/bin/chrome"] = process.argv.slice(2);
const profile = mkdtempSync("/tmp/aspd-experiment-c-browser-");
const contentTypes = { ".html": "text/html", ".js": "application/javascript", ".css": "text/css",
  ".json": "application/json", ".gz": "application/gzip" };
const root = resolve(site);
const requests = [];
const server = createServer((req, res) => {
  const path = new URL(req.url, "http://127.0.0.1").pathname;
  const file = resolve(root, "." + (path === "/" ? "/index.html" : path));
  requests.push([req.method, path, existsSync(file)]);
  if (file !== root && file.startsWith(root + "/") && existsSync(file)) {
    res.writeHead(200, { "Content-Type": contentTypes[extname(file)] ?? "application/octet-stream" });
    createReadStream(file).pipe(res);
  } else {
    res.writeHead(404);
    res.end();
  }
});
await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
const browser = spawn(chrome, [
  "--headless", "--no-sandbox", "--disable-dev-shm-usage", "--disable-background-networking",
  "--no-proxy-server", "--remote-debugging-port=0", "--user-data-dir=" + profile, "about:blank",
]);
let stderr = "";
browser.stderr.on("data", chunk => { stderr += String(chunk); });
const url = `http://127.0.0.1:${server.address().port}/?view=experiment-c`;
const portFile = join(profile, "DevToolsActivePort");
let socket;
try {
  for (let n = 0; !existsSync(portFile) && n < 80; ++n) {
    if (browser.exitCode !== null) throw new Error(stderr);
    await sleep(250);
  }
  assert(existsSync(portFile), stderr);
  const port = readFileSync(portFile, "utf8").split("\n")[0];
  const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const page = pages.find(item => item.type === "page" && !item.url.startsWith("chrome-extension:"));
  assert(page, JSON.stringify(pages));
  socket = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    socket.addEventListener("open", resolve, { once: true });
    socket.addEventListener("error", reject, { once: true });
  });
  let id = 0;
  function cdp(method, params = {}) {
    return new Promise((resolve, reject) => {
      const current = ++id;
      const onMessage = event => {
        const data = JSON.parse(event.data);
        if (data.id !== current) return;
        socket.removeEventListener("message", onMessage);
        if (data.error) reject(new Error(data.error.message));
        else resolve(data.result);
      };
      socket.addEventListener("message", onMessage);
      socket.send(JSON.stringify({ id: current, method, params }));
    });
  }
  const diagnostics = [];
  socket.addEventListener("message", event => {
    const data = JSON.parse(event.data);
    if (["Runtime.exceptionThrown","Log.entryAdded","Network.loadingFailed"].includes(data.method)) diagnostics.push(data);
  });
  await cdp("Page.enable");
  await cdp("Runtime.enable");
  await cdp("Log.enable");
  await cdp("Network.enable");
  const ev = async (expression) => {
    const normalized = `(async () => { const value = await (0, eval)(${JSON.stringify(expression)});
      return value == null || ["string","number","boolean"].includes(typeof value) ? value : Boolean(value);
    })()`;
    const { result, exceptionDetails } = await cdp("Runtime.evaluate", { expression: normalized, returnByValue: true, awaitPromise: true });
    if (exceptionDetails) throw new Error(result.description ?? exceptionDetails.text);
    return result.value;
  };
  async function until(expression) {
    for (let n = 0; n < 125; ++n) {
      const value = await ev(`Boolean(${expression})`);
      if (value) return value;
      await sleep(120);
    }
    throw new Error(`Timed out: ${expression}\n${await ev("JSON.stringify({url:location.href, html:document.documentElement.outerHTML.slice(0,1300), resources:performance.getEntriesByType('resource').map(r=>r.name)})")}\n${JSON.stringify({diagnostics, requests, browserStderr: stderr}).slice(0,5000)}`);
  }
  await cdp("Emulation.setDeviceMetricsOverride", { width: 1440, height: 1040, deviceScaleFactor: 1, mobile: false });
  await cdp("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  const navigation = await cdp("Page.navigate", { url });
  if (navigation.errorText) console.log("Navigation diagnostics", navigation, requests);



  await until("document.querySelector('.exp-c')?.innerText.includes('Joint native layer swaps')");
  await until("document.querySelector('.exp-c')?.innerText.includes('55.0%')");
  await until("document.querySelector('.exp-c')?.innerText.includes('94.5%')");
  await until("document.querySelector('.exp-c')?.innerText.includes('54599993')");
  assert.equal(await ev("getComputedStyle(document.querySelector('.exp-c')).color"),"rgb(0, 0, 0)");
  assert.equal(await ev("getComputedStyle(document.querySelector('.exp-c')).backgroundColor"),"rgb(255, 255, 255)");
  await ev(`(() => { const select = document.querySelector('.exp-c select'); select.value='MLP';
     select.dispatchEvent(new Event("change",{bubbles:true})); })()`);
  await until("document.querySelector('.exp-c select').value === 'MLP'");
  await cdp("Emulation.setDeviceMetricsOverride",{width:390,height:850,deviceScaleFactor:1,mobile:true});
  await until("document.querySelector('.exp-c').innerText.includes('Training plan and storage')");
  assert.equal(diagnostics.filter(x => x.method==="Runtime.exceptionThrown").length,0);
  console.log(JSON.stringify({status:"PASS",route:"?view=experiment-c",verified:["B200 measured results","independent C1 table","storage projections","MLP selector","desktop and mobile","dark preference white background"],browserExceptions:0}));
} finally {
  socket?.close();
  browser.kill("SIGTERM");
  server.closeAllConnections();
  server.close();
}
