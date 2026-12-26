#!/usr/bin/env node
// Browser DOM/canvas interaction test for index.html.
// Dependency-free: talks Chrome DevTools Protocol over Node's built-in
// WebSocket/fetch. Uses an installed Chrome/Chromium binary in headless mode.
//
// Run from the repository root:
//   node tests/dom_canvas_interaction.mjs
// Optional: ATMOS_CHROME=/path/to/chrome node tests/dom_canvas_interaction.mjs
import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const INDEX = path.join(ROOT, "index.html");
const GOLDEN = path.join(ROOT, "tests", "golden_vectors.json");
const SAMPLE =
  "Reading cache implementation. The tests fail again. The invalidation handler looks correct. Wait, the asynchronous writer restores the stale value. Adding a version guard. Regression tests passed.";
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function findChrome() {
  if (process.env.ATMOS_CHROME) {
    assert.ok(
      fs.existsSync(process.env.ATMOS_CHROME),
      `ATMOS_CHROME not found: ${process.env.ATMOS_CHROME}`,
    );
    return process.env.ATMOS_CHROME;
  }
  const candidates = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) return candidate;
  }
  for (const name of ["google-chrome", "chromium", "chromium-browser"]) {
    const found = spawnSync("which", [name], { encoding: "utf8" });
    if (found.status === 0 && found.stdout.trim()) return found.stdout.trim();
  }
  throw new Error(
    "No Chrome/Chromium binary found; set ATMOS_CHROME to its executable path",
  );
}

class CDP {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();
  }

  async connect() {
    this.ws = new WebSocket(this.wsUrl);
    await new Promise((resolve, reject) => {
      this.ws.addEventListener("open", resolve, { once: true });
      this.ws.addEventListener("error", reject, { once: true });
    });
    this.ws.addEventListener("message", (event) => {
      const message = JSON.parse(event.data);
      if (message.id !== undefined) {
        const pending = this.pending.get(message.id);
        if (!pending) return;
        this.pending.delete(message.id);
        if (message.error) pending.reject(new Error(JSON.stringify(message.error)));
        else pending.resolve(message.result);
        return;
      }
      for (const handler of this.listeners.get(message.method) || []) {
        handler(message.params);
      }
    });
  }

  send(method, params = {}) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  on(method, handler) {
    const handlers = this.listeners.get(method) || [];
    handlers.push(handler);
    this.listeners.set(method, handlers);
  }

  waitForEvent(method, timeoutMs = 10000) {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(
        () => reject(new Error(`timeout waiting for ${method}`)),
        timeoutMs,
      );
      const handler = (params) => {
        clearTimeout(timer);
        resolve(params);
      };
      this.on(method, handler);
    });
  }

  close() {
    try {
      this.ws.close();
    } catch {
      // ignore close errors during cleanup
    }
  }
}

async function launchChrome() {
  const executable = findChrome();
  const tmpRoot = process.env.ATMOS_TMPDIR || os.tmpdir();
  fs.mkdirSync(tmpRoot, { recursive: true });
  const profile = fs.mkdtempSync(path.join(tmpRoot, "atmos-browser-"));
  const args = [
    "--headless=new",
    "--disable-gpu",
    "--hide-scrollbars",
    "--mute-audio",
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-extensions",
    "--disable-background-networking",
    "--disable-component-update",
    "--disable-sync",
    "--metrics-recording-only",
    "--remote-debugging-port=0",
    `--user-data-dir=${profile}`,
    "about:blank",
  ];
  const child = spawn(executable, args, { stdio: ["ignore", "ignore", "pipe"] });
  let stderr = "";
  const wsUrl = await new Promise((resolve, reject) => {
    const timer = setTimeout(
      () => reject(new Error(`Chrome did not expose CDP:\n${stderr}`)),
      15000,
    );
    child.stderr.on("data", (chunk) => {
      stderr += chunk.toString();
      const match = stderr.match(/DevTools listening on (ws:\/\/\S+)/);
      if (match) {
        clearTimeout(timer);
        resolve(match[1]);
      }
    });
    child.on("exit", (code) => {
      clearTimeout(timer);
      reject(new Error(`Chrome exited early (${code}):\n${stderr}`));
    });
  });
  const port = new URL(wsUrl).port;
  let pageWs = null;
  for (let attempt = 0; attempt < 100 && !pageWs; attempt++) {
    try {
      const response = await fetch(`http://127.0.0.1:${port}/json/list`);
      const targets = await response.json();
      const page = targets.find((target) => target.type === "page");
      if (page) pageWs = page.webSocketDebuggerUrl;
    } catch {
      // retry until the page target is ready
    }
    if (!pageWs) await sleep(50);
  }
  if (!pageWs) {
    child.kill("SIGKILL");
    throw new Error("Chrome page target did not appear");
  }
  return { child, profile, pageWs };
}

async function main() {
  const summary = { ok: false, checks: {} };
  const { child, profile, pageWs } = await launchChrome();
  const cdp = new CDP(pageWs);
  let serverWsUrl = null;
  try {
    await cdp.connect();
    const consoleErrors = [];
    const pageExceptions = [];
    const requests = [];
    cdp.on("Network.requestWillBeSent", (params) => {
      requests.push(params.request.url);
    });
    cdp.on("Runtime.exceptionThrown", (params) => {
      pageExceptions.push(
        params.exceptionDetails?.exception?.description ||
          params.exceptionDetails?.text ||
          JSON.stringify(params.exceptionDetails),
      );
    });
    cdp.on("Runtime.consoleAPICalled", (params) => {
      if (params.type === "error") {
        consoleErrors.push(
          params.args.map((arg) => arg.value ?? arg.description ?? "").join(" "),
        );
      }
    });
    cdp.on("Log.entryAdded", (params) => {
      if (params.entry?.level === "error") {
        consoleErrors.push(params.entry.text);
      }
    });
    await cdp.send("Page.enable");
    await cdp.send("Runtime.enable");
    await cdp.send("Network.enable");
    await cdp.send("Log.enable");

    async function evaluate(expression) {
      const result = await cdp.send("Runtime.evaluate", {
        expression,
        returnByValue: true,
        awaitPromise: true,
      });
      if (result.exceptionDetails) {
        throw new Error(
          `page evaluate failed: ${JSON.stringify(result.exceptionDetails)}`,
        );
      }
      return result.result.value;
    }

    async function waitFor(check, label, timeoutMs = 6000, intervalMs = 50) {
      const start = Date.now();
      let last;
      while (Date.now() - start < timeoutMs) {
        last = await check();
        if (last) return last;
        await sleep(intervalMs);
      }
      throw new Error(`timeout waiting for ${label} (last=${JSON.stringify(last)})`);
    }

    const statusExpression = "document.querySelector('#status').textContent";
    const pixelExpression = `(() => {
      const c = document.querySelector('#c');
      const ctx = c.getContext('2d');
      const data = ctx.getImageData(0, 0, c.width, c.height).data;
      let alpha = 0;
      let hash = 2166136261;
      for (let i = 0; i < data.length; i += 4) {
        alpha += data[i + 3];
        if ((i / 4) % 97 === 0) {
          for (let k = 0; k < 4; k++) {
            hash = Math.imul(hash ^ data[i + k], 16777619);
          }
        }
      }
      return {
        alpha,
        hash: hash >>> 0,
        width: c.width,
        height: c.height,
        clientWidth: c.clientWidth,
        clientHeight: c.clientHeight,
        dpr: Math.min(devicePixelRatio, 2),
      };
    })()`;

    function parseStatus(text) {
      const match = text.match(
        /^Control target: 20 Hz \| (\d+) updates \| (-?\d+(?:\.\d+)?(?: -?\d+(?:\.\d+)?){7})$/,
      );
      assert.ok(match, `unexpected status text: ${text}`);
      return {
        steps: Number(match[1]),
        state: match[2].split(" ").map(Number),
      };
    }

    const indexUrl = pathToFileURL(INDEX).href;
    await cdp.send("Page.navigate", { url: indexUrl });
    await waitFor(async () => {
      try {
        return await evaluate(
          `document.readyState === "complete" && location.href === ${JSON.stringify(indexUrl)} && !!document.querySelector("#status")`,
        );
      } catch {
        return false;
      }
    }, "index.html load", 10000);

    // 1. Load: no errors, only local file request.
    assert.equal(await evaluate("document.readyState"), "complete");
    const initialStatus = await waitFor(async () => {
      const text = await evaluate(statusExpression);
      if (!text) return null;
      return parseStatus(text).steps >= 3 ? text : null;
    }, "initial status updates");
    summary.checks.initial_status = initialStatus;

    const initialPixels = await evaluate(pixelExpression);
    assert.ok(initialPixels.width > 0 && initialPixels.height > 0);
    assert.equal(
      initialPixels.height,
      Math.round(initialPixels.clientHeight * initialPixels.dpr),
    );
    await waitFor(
      async () => (await evaluate(pixelExpression)).alpha > 0,
      "initial drawing",
      3000,
    );

    // 2. Update cadence: status steps advance near 20 Hz.
    const stepsT0 = parseStatus(await evaluate(statusExpression)).steps;
    const timeT0 = Date.now();
    await sleep(1000);
    const stepsT1 = parseStatus(await evaluate(statusExpression)).steps;
    const elapsedSeconds = (Date.now() - timeT0) / 1000;
    const updatesPerSecond = (stepsT1 - stepsT0) / elapsedSeconds;
    summary.checks.updates_per_second = Number(updatesPerSecond.toFixed(2));
    assert.ok(
      updatesPerSecond >= 10 && updatesPerSecond <= 30,
      `update rate ${updatesPerSecond} outside expected 10..30 Hz`,
    );

    // 3. Canvas animates between samples.
    const pixelsA = await evaluate(pixelExpression);
    await sleep(200);
    const pixelsB = await evaluate(pixelExpression);
    assert.notEqual(pixelsA.hash, pixelsB.hash, "canvas did not animate");
    assert.ok(pixelsB.alpha > 0, "canvas blank after animation");

    // 4. encode() parity against golden vectors and tokenizer edge cases.
    const golden = JSON.parse(fs.readFileSync(GOLDEN, "utf8"));
    let maxEncodeDiff = 0;
    for (const item of golden.inputs) {
      const got = await evaluate(
        `Array.from(encode(${JSON.stringify(item.text)}))`,
      );
      assert.equal(got.length, 8);
      for (let i = 0; i < 8; i++) {
        maxEncodeDiff = Math.max(maxEncodeDiff, Math.abs(got[i] - item.vector[i]));
      }
    }
    summary.checks.golden_inputs = golden.inputs.length;
    summary.checks.max_encode_diff = maxEncodeDiff;
    assert.ok(maxEncodeDiff < 1e-12, `encode parity diff ${maxEncodeDiff}`);
    const tokenCheck = await evaluate(
      `(() => {
        const v = encode('Testing 123，中文！🙂');
        const empty = encode('');
        return { length: v.length, finite: Array.from(v).every(Number.isFinite),
                 bounded: Array.from(v).every(x => Math.abs(x) <= 1),
                 emptyBounded: Array.from(empty).every(x => Math.abs(x) <= 1) };
      })()`,
    );
    assert.deepEqual(tokenCheck, {
      length: 8,
      finite: true,
      bounded: true,
      emptyBounded: true,
    });

    // 5. Typing updates target and moves rendered/control state.
    await evaluate("document.querySelector('#input').focus()");
    await cdp.send("Input.insertText", { text: "Tests failed." });
    assert.equal(
      await evaluate("document.querySelector('#input').value"),
      "Tests failed.",
    );
    const moved = await waitFor(async () => {
      const status = parseStatus(await evaluate(statusExpression));
      const maxAbs = Math.max(...status.state.map(Math.abs));
      return maxAbs >= 0.05 ? { status, maxAbs } : null;
    }, "state response to typing", 2500);
    summary.checks.max_abs_after_typing = moved.maxAbs;
    const pixelsTyped = await evaluate(pixelExpression);
    assert.notEqual(pixelsA.hash, pixelsTyped.hash);

    // 6. Reset clears canvas immediately and drawing resumes.
    const stepsBeforeReset = parseStatus(
      await evaluate(statusExpression),
    ).steps;
    const alphaAfterReset = await evaluate(`(() => {
      document.querySelector('#reset').click();
      const c = document.querySelector('#c');
      const data = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
      let alpha = 0;
      for (let i = 3; i < data.length; i += 4) alpha += data[i];
      return alpha;
    })()`);
    assert.equal(alphaAfterReset, 0, "reset did not clear canvas immediately");
    await waitFor(
      async () =>
        (await evaluate(pixelExpression)).alpha > 0 &&
        parseStatus(await evaluate(statusExpression)).steps > stepsBeforeReset,
      "drawing after reset",
      3000,
    );

    // 7. Replay sample fills incrementally, restarts cleanly, then stops.
    await evaluate("document.querySelector('#replay').click()");
    await sleep(30);
    assert.equal(await evaluate("document.querySelector('#input').value"), "");
    await sleep(650);
    const midText = await evaluate("document.querySelector('#input').value");
    assert.ok(midText.length > 0, "replay did not start");
    assert.ok(
      SAMPLE.startsWith(midText.trimEnd()),
      "replay text is not a prefix of the sample",
    );
    const midWords = midText.trim().split(" ").length;
    summary.checks.replay_words_after_650ms = midWords;
    assert.ok(midWords >= 2 && midWords <= 6, `unexpected mid words ${midWords}`);

    await evaluate("document.querySelector('#replay').click()");
    assert.equal(await evaluate("document.querySelector('#input').value"), "");
    await sleep(420);
    const restartedText = await evaluate(
      "document.querySelector('#input').value",
    );
    const restartedWords = restartedText.trim().split(" ").length;
    summary.checks.replay_words_after_restart_420ms = restartedWords;
    assert.ok(
      restartedWords >= 1 && restartedWords <= 4,
      `restart did not reset timer cleanly: ${restartedWords} words`,
    );

    const replayStart = Date.now();
    const finalText = await waitFor(async () => {
      const value = await evaluate("document.querySelector('#input').value");
      return value === SAMPLE + " " ? value : null;
    }, "replay completion", 12000, 100);
    summary.checks.replay_ms = Date.now() - replayStart;
    assert.equal(finalText, SAMPLE + " ");
    await sleep(500);
    assert.equal(
      await evaluate("document.querySelector('#input').value"),
      SAMPLE + " ",
      "replay timer kept running after completion",
    );
    const finalStatus = await waitFor(async () => {
      const status = parseStatus(await evaluate(statusExpression));
      return Math.max(...status.state.map(Math.abs)) >= 0.05 ? status : null;
    }, "state after replay", 2500);
    summary.checks.max_abs_after_replay = Math.max(
      ...finalStatus.state.map(Math.abs),
    );
    assert.ok(
      finalStatus.state.every((value) => Number.isFinite(value)),
      "non-finite control state",
    );
    assert.ok(
      finalStatus.state.every((value) => Math.abs(value) <= 1.0001),
      "control state escaped bounds",
    );

    // 8. DPR-aware resize keeps canvas backing store in sync.
    await cdp.send("Emulation.setDeviceMetricsOverride", {
      width: 760,
      height: 900,
      deviceScaleFactor: 2,
      mobile: false,
    });
    await sleep(400);
    const resized = await evaluate(pixelExpression);
    summary.checks.resized_canvas = {
      width: resized.width,
      height: resized.height,
      clientWidth: resized.clientWidth,
      clientHeight: resized.clientHeight,
      dpr: resized.dpr,
    };
    assert.equal(resized.dpr, 2);
    assert.equal(resized.width, Math.round(resized.clientWidth * 2));
    assert.equal(resized.height, Math.round(resized.clientHeight * 2));
    assert.ok(resized.alpha > 0, "canvas blank after resize");

    // 9. No external network requests and no page errors.
    const externalRequests = requests.filter(
      (url) => !url.startsWith("file://") && !url.startsWith("data:"),
    );
    summary.checks.requests = requests;
    summary.checks.external_requests = externalRequests;
    summary.checks.console_errors = consoleErrors;
    summary.checks.page_exceptions = pageExceptions;
    assert.deepEqual(externalRequests, [], "index.html attempted network access");
    assert.deepEqual(consoleErrors, [], "console errors present");
    assert.deepEqual(pageExceptions, [], "uncaught page exceptions present");

    summary.ok = true;
    summary.checks.passed = Object.keys(summary.checks).length;
  } finally {
    cdp.close();
    try {
      child.kill("SIGKILL");
    } catch {
      // ignore
    }
    await sleep(100);
    try {
      fs.rmSync(profile, { recursive: true, force: true });
    } catch {
      // best-effort cleanup
    }
  }
  console.log(JSON.stringify(summary));
}

main().catch((error) => {
  console.error(error.stack || String(error));
  process.exit(1);
});
