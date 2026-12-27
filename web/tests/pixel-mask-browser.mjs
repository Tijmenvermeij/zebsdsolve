#!/usr/bin/env node
// The pixel mask in the browser engine (WebGPU, wasm), no npm: a scan with a cross of zeros
// through every pattern is masked, its processed patterns are 0 there whatever the cross held,
// every search method runs under it (each kernel's bindings as WebGPU infers them), a shadow is
// sought in a scan file's own patterns, and the Patterns panel has the controls. Node 22+: node web/tests/pixel-mask-browser.mjs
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
    for (const l of ['dead pixels', 'shadow', 'level', 'grow px']) if (!labels.includes(l)) throw Error('no control ' + l + ': ' + labels.join(','));
    // the pattern beside its simulation at every stage it is shown at: the same comparison, no error
    const facts = document.querySelector('#pat-facts'), stages = {};
    const errors = () => [...document.querySelectorAll('#log .err')].map(e => e.textContent);
    for (const stage of ['stored', 'averaged', 'filtered']) {
      const told = errors().length, pick = document.querySelector('#pat-stage');
      facts.replaceChildren(); pick.value = stage; pick.dispatchEvent(new Event('change'));
      await wait(() => /NCC/.test(facts.textContent) || errors().length > told);
      const ncc = /NCC[^-0-9]*(-?[0-9.]+)/.exec(facts.textContent);
      if (!ncc) throw Error('showing the ' + stage + ' pattern: ' + errors().slice(told).join('; '));
      stages[stage] = +ncc[1];
    }
    if (stages.stored !== stages.filtered || stages.averaged !== stages.filtered) throw Error('NCC by stage: ' + JSON.stringify(stages));
    const [h, w] = ze.shape(true);
    // on the file itself (its patterns read through the async file imports): the nickel scan has
    // no shadow, so the circle alone is left, and a level's change reads nothing again
    let onRead = null;
    const seen = []; ze.onEvent(e => { if (e.stage === 'mask') { seen.push(e); onRead?.(); } });
    ze.configure({ binning: 1, mask_shadow: false, mask_dead: false });
    const plain = await ze.scoreMask(true);
    // the shadow turned off while its patterns are read, and on again: the mask asked for, not
    // an empty one kept under its settings (without the circle, whose outside is all it takes)
    const count = async () => (await ze.scoreMask(true)).reduce((n, v) => n + !v, 0);
    ze.configure({ mask: false, mask_shadow: true });
    onRead = () => { onRead = null; ze.configure({ mask_shadow: false }); };
    const toggled = [await count()];
    if (onRead || !seen.length) throw Error('the shadow was not turned off during the read');
    ze.configure({ mask_shadow: true });
    toggled.push(await count());
    ze.configure({ mask_shadow_level: 0.4 });
    await count();
    ze.configure({ mask_shadow_level: 0.5 });
    toggled.push(await count());
    if (toggled[0] !== 0 || !(toggled[2] > 0) || toggled[1] !== toggled[2]) throw Error('turned off during the read, on again, found anew: ' + toggled.join(', ') + ' px masked');
    ze.configure({ mask: true });
    const t0 = performance.now();
    ze.configure({ mask_shadow: true, mask_dead: true });
    const filed = await ze.scoreMask(true);
    const t1 = performance.now(), reads = seen.length;
    ze.configure({ mask_shadow_level: 0.4 });
    const again = await ze.scoreMask(true);
    const shadowMs = [t1 - t0, performance.now() - t1].map(Math.round);
    if (!reads || seen.length !== reads) throw Error('mask reads: ' + reads + ', then ' + seen.length);
    if (plain.some((v, i) => v !== filed[i] || v !== again[i])) throw Error('a shadow in the circle of the nickel scan');
    ze.configure({ mask_shadow: false, mask_shadow_level: 0.5 });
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
    return { h, w, stages, toggled, shadowMs, masked, maxdiff, methods, status: document.querySelector('#status').textContent };
  `);
  console.log("pixel mask browser passed", JSON.stringify(result));
} finally {
  await close();
}
