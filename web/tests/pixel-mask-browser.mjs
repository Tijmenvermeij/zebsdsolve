#!/usr/bin/env node
// The pixel mask in the browser engine (WebGPU, wasm), no npm: a scan with a cross of zeros
// through every pattern is masked, its processed patterns are 0 there whatever the cross held,
// every search method runs under it (each kernel's bindings as WebGPU infers them), and the
// Patterns panel has the controls. Node 22+: node web/tests/pixel-mask-browser.mjs
import { openBrowser } from "./browser.mjs";

const { evaluate, navigate, close } = await openBrowser({ name: "Pixel mask", seconds: 240 });
try {
  await navigate("/web/app/");
  await evaluate(`for(let i=0;i<600 && !window.ze;i++) await new Promise(r=>setTimeout(r,50));if(!window.ze)throw new Error('No engine');await ze.idle;`);
  const result = await evaluate(`
    const pause = ms => new Promise(r => setTimeout(r, ms));
    const wait = async predicate => { for (let i=0; i<2400; i++) { if (predicate()) return; await pause(50); } throw Error('timed out: '+document.querySelector('#status').textContent); };
    document.querySelector('#btn-example').click();
    await wait(() => document.querySelector('#app').dataset.busy === '1');
    await wait(() => document.querySelector('#app').dataset.busy === '0');
    const labels = [...document.querySelectorAll('label.field span')].map(e => e.textContent);
    for (const l of ['dead pixels (static bg)', 'shadow (static bg)', 'grow px']) if (!labels.includes(l)) throw Error('no control ' + l + ': ' + labels.join(','));
    const [h, w] = ze.shape(true);
    const n = 16, gap = [Math.floor(h / 2) - 1, Math.floor(h / 2)], gapc = [Math.floor(w / 2) - 1, Math.floor(w / 2)];
    const make = (fill) => {
      return (async () => {
        const out = new Float32Array(n * h * w);
        for (let c = 0; c < n; c++) {
          const p = await ze.pattern(c, 'stored', true);
          for (let r = 0; r < h; r++) for (let q = 0; q < w; q++) {
            const i = r * w + q;
            out[c * h * w + i] = (gap.includes(r) || gapc.includes(q)) ? fill(c, i) : p[i] + 1;
          }
        }
        return out;
      })();
    };
    const zeros = await make(() => 0);
    const garbage = await make((c, i) => -((c * 7919 + i * 104729) % 5000));
    const geo = ze.geometry;
    const run = async (data) => {
      ze.setPatterns(data, 4, 4, h, w);
      ze.geometry = geo;
      ze.configure({ mask_dead: true, mask_grow: 1, binning: 1, bandpass: true, dynamic_background: 'subtract' });
      const m = await ze.scoreMask(true);
      const pats = [];
      for (const c of [0, 5, 10]) pats.push(await ze.pattern(c, 'filtered', true));
      return { m, pats };
    };
    const a = await run(zeros), b = await run(garbage);
    let masked = 0, maxdiff = 0, nonzero = 0;
    for (let i = 0; i < h * w; i++) if (!a.m[i]) masked++;
    for (let k = 0; k < 3; k++) for (let i = 0; i < h * w; i++) {
      maxdiff = Math.max(maxdiff, Math.abs(a.pats[k][i] - b.pats[k][i]));
      if (!a.m[i] && a.pats[k][i] !== 0) nonzero++;
    }
    const centre = Math.floor(h / 2) * w + 3;
    if (a.m[centre] !== 0) throw Error('the cross is not masked');
    if (maxdiff > 1e-6) throw Error('masked pixels change the processed pattern: ' + maxdiff);
    if (nonzero) throw Error(nonzero + ' masked pixels are not 0');
    const errors0 = ze.state.errors.length;
    const methods = {};
    for (const method of ['spherical', 'dictionary', 'pca', 'hybrid']) {
      const r = await ze.indexCells([0, 1, 2, 3], { method, bandwidth: 32, dictGrid: 12 });
      methods[method] = r.length;
    }
    if (ze.state.errors.length !== errors0 || errors0) throw Error('GPU errors: ' + ze.state.errors.join('; '));
    return { h, w, masked, maxdiff, methods, status: document.querySelector('#status').textContent };
  `);
  console.log("pixel mask browser passed", JSON.stringify(result));
} finally {
  await close();
}
