// Smoke test the actual video UI using Chrome DevTools Protocol (no browser downloads).
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';

const root = path.resolve(import.meta.dirname, '..');
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
const chrome = spawn('C:/Program Files/Google/Chrome/Application/chrome.exe', [
  '--headless=new', '--remote-debugging-port=9223', '--no-first-run', '--no-default-browser-check',
  `--user-data-dir=${path.join(root, '.runtime/browser-profile')}`, '--window-size=1440,1100', 'about:blank',
], { windowsHide: true, stdio: 'ignore' });
let ws;
try {
  let tabs;
  for (let i = 0; i < 100; i++) {
    try { tabs = await (await fetch('http://127.0.0.1:9223/json')).json(); break; }
    catch { await pause(200); }
  }
  assert(tabs, 'Chrome did not start');
  ws = new WebSocket(tabs.find(t => t.type === 'page').webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
  const pending = new Map();
  let sequence = 0;
  const results = { yoloResponses: 0, vlmResponses: 0, failedRequests: [], exceptions: [],
    vlmRequests: [], vlmFrames: [], overlaySeen: false };
  ws.onmessage = event => {
    const message = JSON.parse(event.data);
    if (message.id) {
      const waiter = pending.get(message.id);
      pending.delete(message.id);
      if (message.error) waiter?.reject(new Error(JSON.stringify(message.error)));
      else waiter?.resolve(message.result);
    }
    if (message.method === 'Runtime.exceptionThrown') results.exceptions.push(message.params.exceptionDetails);
    if (message.method === 'Network.requestWillBeSent' && message.params.request.url.includes('/api/vlm/analyze')) {
      const body = JSON.parse(message.params.request.postData);
      results.vlmRequests.push({ frameId: body.frameId, videoTime: body.videoTime, detections: body.detections.length });
    }
    if (message.method === 'Network.responseReceived') {
      const response = message.params.response;
      if (response.url.includes('/api/yolo/infer') && response.status === 200) results.yoloResponses++;
      if (response.url.includes('/api/vlm/analyze') && response.status === 200) results.vlmResponses++;
      if (response.status >= 400) results.failedRequests.push({ url: response.url, status: response.status });
    }
  };
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    const id = ++sequence;
    pending.set(id, { resolve, reject });
    ws.send(JSON.stringify({ id, method, params }));
  });
  const evaluate = async expression => {
    const value = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    assert(!value.exceptionDetails, JSON.stringify(value.exceptionDetails));
    return value.result.value;
  };
  await send('Page.enable');
  await send('Runtime.enable');
  await send('Network.enable');
  await send('Page.navigate', { url: 'http://127.0.0.1:3000' });
  let ready;
  for (let i = 0; i < 100; i++) {
    ready = await evaluate('Boolean(document.querySelector("video")?.readyState >= 2)');
    if (ready) break;
    await pause(200);
  }
  assert(ready, 'Default test video failed to load');
  assert(await evaluate('document.querySelector("video").videoWidth') === 720, 'Wrong test video');
  await evaluate('document.querySelector("video").pause()');
  await evaluate('[...document.querySelectorAll("button")].find(b=>b.textContent.includes("Start Real-Time Loop")).click()');
  await pause(1500);
  assert(await evaluate('document.querySelector("video").currentTime > 0 && !document.querySelector("video").paused'),
    'Realtime button must start video playback');
  const stopAt = Date.now() + 25000;
  while (Date.now() < stopAt) {
    const frame = await evaluate(`(() => {
      const overlay = document.querySelector('[data-testid="detection-overlay"]');
      const vlm = document.querySelector('[data-testid="vlm-frame"]');
      return { boxes: Number(overlay?.dataset.detectionCount || 0),
        vlmId: Number(vlm?.dataset.frameId || 0), videoTime: Number(vlm?.dataset.videoTime || 0) };
    })()`);
    if (frame.vlmId && results.vlmFrames.at(-1)?.id !== frame.vlmId) {
      results.vlmFrames.push({ id: frame.vlmId, videoTime: frame.videoTime });
    }
    if (frame.boxes && !results.overlaySeen) {
      results.overlaySeen = true;
      const screen = await send('Page.captureScreenshot', { format: 'png' });
      fs.writeFileSync(path.join(root, '.runtime/browser-boxes.png'), Buffer.from(screen.data, 'base64'));
    }
    await pause(150);
  }
  const screen = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync(path.join(root, '.runtime/browser-test.png'), Buffer.from(screen.data, 'base64'));
  results.videoEnded = await evaluate('document.querySelector("video").ended');
  results.pageText = await evaluate('document.body.innerText');
  assert(results.yoloResponses > 20, 'YOLO loop did not continue');
  assert(results.vlmResponses >= 8, 'VLM must follow successive frames instead of waiting five seconds');
  assert(results.overlaySeen, 'No bounding boxes were rendered on the actual video');
  assert(results.vlmRequests.filter(r => r.detections === 0).length >= 3,
    'VLM must continue updating on unchanged empty detections');
  assert(results.vlmFrames.length >= 8 && results.vlmFrames.at(-1).videoTime > 18,
    'Displayed VLM results did not keep up with the video');
  assert(results.vlmFrames.every((f, i, all) => i === 0 || f.id > all[i - 1].id),
    'Stale VLM response overwrote a newer result');
  assert(results.videoEnded, 'Test video did not reach the end');
  assert(results.exceptions.length === 0, 'Browser runtime exceptions');
  assert(results.failedRequests.length === 0, 'HTTP failures');
  assert(!results.pageText.includes('Detector error:') && !results.pageText.includes('VLM error:'), 'Inference errors in UI');
  fs.writeFileSync(path.join(root, '.runtime/browser-test.json'), JSON.stringify(results, null, 2));
  console.log(JSON.stringify({ ...results, pageText: undefined }, null, 2));
  await send('Browser.close');
} finally {
  ws?.close();
  if (!chrome.killed) chrome.kill();
}
