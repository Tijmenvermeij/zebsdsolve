// The browser tests' shared harness, no npm dependencies (Node 22+): a static server for the
// checkout with the app's development routes, headless Chrome, and one page driven over the
// DevTools protocol. CHROME overrides the browser found at the usual paths.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createServer } from "node:http";
import { createReadStream, existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

export const root = resolve(fileURLToPath(new URL("../..", import.meta.url)));
// The built module, the wasm and the nickel preset, where a checkout keeps them.
const ROUTES = [["/web/app/zebsdsolve/zebsdsolve.js", "/web/zebsdsolve.js"], ["/web/app/zebsdsolve/", "/zig-out/web/"], ["/web/app/presets/nickel/", "/testdata/nickel/"]];
const TYPES = { ".js": "text/javascript", ".wasm": "application/wasm", ".html": "text/html", ".css": "text/css" };
const WEBGPU = ["--enable-unsafe-webgpu", "--ignore-gpu-blocklist", "--enable-features=Vulkan", "--window-size=1500,900"];

// html, if given, is served at "/" (a bare page for module-level tests). With seconds > 0 the
// process exits with an error once that wall time has passed.
export async function openBrowser({ name, seconds = 300, html = null, webgpu = true } = {}) {
  const chromePath = process.env.CHROME || ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/usr/bin/google-chrome", "/usr/bin/chromium"].find(existsSync);
  assert.ok(chromePath, "Chrome is required; set CHROME");
  const server = createServer((req, res) => {
    let path = decodeURIComponent(req.url.split("?")[0]);
    if (html && path === "/") { res.writeHead(200, { "Content-Type": "text/html" }).end(html); return; }
    for (const [from, to] of ROUTES) if (path.startsWith(from)) { path = to + path.slice(from.length); break; }
    if (path.endsWith("/")) path += "index.html";
    const file = resolve(root, `.${path}`);
    if (!file.startsWith(`${root}/`) || !existsSync(file)) { res.writeHead(404).end(); return; }
    res.writeHead(200, { "Content-Type": TYPES[extname(file)] || "application/octet-stream" });
    createReadStream(file).pipe(res);
  });
  const profile = mkdtempSync(join(tmpdir(), "zebsdsolve-chrome-"));
  let chrome, ws;
  const stop = () => { ws?.close(); chrome?.kill(); server.closeAllConnections(); };
  const wallTimeout = seconds > 0 && setTimeout(() => {
    console.error(`${name} browser test exceeded ${seconds} seconds`);
    stop(); server.close(); process.exit(1);
  }, seconds * 1000);
  async function close() {
    clearTimeout(wallTimeout); stop();
    await new Promise(resolve => server.close(resolve));
    try { rmSync(profile, { recursive: true, force: true }); } catch { /* Chrome may still be shutting down. */ }
  }
  try {
    await new Promise((resolve, reject) => { server.once("error", reject); server.listen(0, "127.0.0.1", resolve); });
    const base = `http://127.0.0.1:${server.address().port}`;
    chrome = spawn(chromePath, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run", "--no-default-browser-check", ...(webgpu ? WEBGPU : []), "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
    const wsURL = await new Promise((resolve, reject) => {
      let stderr = "";
      const timer = setTimeout(() => reject(new Error(`Chrome did not start: ${stderr.slice(-1000)}`)), 30000);
      chrome.once("error", reject);
      chrome.once("exit", (code) => { clearTimeout(timer); reject(new Error(`Chrome exited ${code}: ${stderr.slice(-1000)}`)); });
      chrome.stderr.on("data", (data) => { stderr += data; const match = /DevTools listening on (ws:\/\/\S+)/.exec(stderr); if (match) { clearTimeout(timer); resolve(match[1]); } });
    });
    ws = new WebSocket(wsURL);
    await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
    let serial = 0, pageLoaded;
    const pending = new Map();
    ws.onmessage = ({ data }) => {
      const message = JSON.parse(data);
      if (message.method === "Page.loadEventFired") pageLoaded?.();
      const request = pending.get(message.id);
      if (!request) return;
      pending.delete(message.id);
      message.error ? request.reject(new Error(message.error.message)) : request.resolve(message.result);
    };
    const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
      const id = ++serial; pending.set(id, { resolve, reject }); ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
    });
    const { targetId } = await send("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
    await send("Page.enable", {}, sessionId);
    // The body of an async function, run in the page; resolves to its return value.
    async function evaluate(expression) {
      const result = await send("Runtime.evaluate", { expression: `(async () => { ${expression} })()`, awaitPromise: true, returnByValue: true, timeout: 300000 }, sessionId);
      if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
      return result.result.value;
    }
    async function navigate(path) {
      const loaded = new Promise(resolve => { pageLoaded = resolve; });
      await send("Page.navigate", { url: base + path }, sessionId);
      await Promise.race([loaded, new Promise((_, reject) => setTimeout(() => reject(new Error("Page load timed out")), 30000).unref())]);
    }
    async function inputFiles(selector, files) {
      const { root: doc } = await send("DOM.getDocument", {}, sessionId);
      const { nodeId } = await send("DOM.querySelector", { nodeId: doc.nodeId, selector }, sessionId);
      assert.ok(nodeId, selector);
      await send("DOM.setFileInputFiles", { nodeId, files }, sessionId);
    }
    return { base, sessionId, send, evaluate, navigate, inputFiles, close };
  } catch (error) { await close(); throw error; }
}
