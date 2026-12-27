#!/usr/bin/env node
// The pixel mask in the browser engine (WebGPU, wasm), no npm: a scan with a cross of zeros
// through every pattern is masked, its processed patterns are 0 there whatever the cross held,
// every search method runs under it (each kernel's bindings as WebGPU infers them), a shadow is
// sought in a scan file's own patterns, and the Patterns panel has the controls; the region it is
// sought in is drawn on the map, apart from the region of interest, and saved with a project.
// Node 22+: node web/tests/pixel-mask-browser.mjs
import { openBrowser } from "./browser.mjs";

const { evaluate, navigate, close } = await openBrowser({ name: "Pixel mask", seconds: 240 });
try {
  await navigate("/web/app/");
  await evaluate(`for(let i=0;i<600 && !window.ze;i++) await new Promise(r=>setTimeout(r,50));if(!window.ze)throw new Error('No engine');await ze.idle;`);
  await evaluate(`for (const id of ['btn-roi', 'btn-mask-region']) if (!document.getElementById(id).disabled) throw Error(id + ' without a scan');`);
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
  result.region = await evaluate(`
    const pause = ms => new Promise(r => setTimeout(r, ms));
    const wait = async (predicate, what) => { for (let i=0; i<1200; i++) { if (predicate()) return; await pause(50); } throw Error('timed out: ' + what); };
    const $ = id => document.getElementById(id);
    const same = (a, b, what) => { if (JSON.stringify(a) !== JSON.stringify(b)) throw Error(what + ': ' + JSON.stringify(a) + ', not ' + JSON.stringify(b)); };
    const drop = async files => {
      const dt = new DataTransfer(); files.forEach(f => dt.items.add(f));
      const before = ze._scanGeneration;
      window.dispatchEvent(new DragEvent('drop', { dataTransfer: dt }));
      await wait(() => ze._scanGeneration > before && $('app').dataset.busy === '0', 'scan opened');
      await ze.idle;
    };
    const file = new File([await (await fetch('/testdata/nickel/patterns_v2.h5')).arrayBuffer()], 'patterns_v2.h5');
    await drop([file]);
    const { rows, cols } = ze.scan, map = $('map');
    const region = of => ['x', 'y', 'w', 'h'].map(k => ze.settings[of + '_' + k]);
    const at = (c, r) => { const b = map.getBoundingClientRect(); return { clientX: b.left + (c + 0.5) * b.width / cols, clientY: b.top + (r + 0.5) * b.height / rows, button: 0, bubbles: true, cancelable: true }; };
    const press = (c, r, more = {}) => map.dispatchEvent(new MouseEvent('mousedown', { ...at(c, r), ...more }));
    const drag = (c, r) => window.dispatchEvent(new MouseEvent('mousemove', at(c, r)));
    const release = (c, r) => window.dispatchEvent(new MouseEvent('mouseup', at(c, r)));
    const escape = () => document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    const armed = () => ['btn-roi', 'btn-mask-region'].map(id => $(id).getAttribute('aria-pressed') === 'true');
    const boxes = () => Object.fromEntries([...$('map-over').querySelectorAll('rect[data-region]')].map(e => [e.dataset.region, ['x', 'y', 'width', 'height'].map(k => +e.getAttribute(k))]));
    const label = () => $('mask-region-text').textContent;
    const reads = []; ze.onEvent(e => { if (e.stage === 'mask') reads.push(e); });
    const settled = async () => { await pause(100); await ze.idle; await pause(100); await ze.idle; };

    ze.configure({ mask_shadow: false });
    if ($('mask-advanced').open) throw Error('the advanced controls start open');
    $('mask-advanced').open = true;
    same([label(), $('btn-mask-region').disabled, $('btn-mask-region-clear').hidden], ['shadow from region', false, true], 'at first');
    // one tool at a time
    $('btn-roi').click(); same(armed(), [true, false], 'the region of interest armed');
    $('btn-mask-region').click(); same(armed(), [false, true], 'the shadow region in its place');
    $('btn-roi').click(); same(armed(), [true, false], 'and back');
    $('btn-roi').click(); same(armed(), [false, false], 'pressed again');
    // not while a job runs
    $('btn-noise').click();
    if ($('app').dataset.busy !== '1') throw Error('no job to wait for');
    $('btn-mask-region').click();
    same([armed(), getComputedStyle($('btn-mask-region')).pointerEvents], [[false, false], 'none'], 'while a job runs');
    await wait(() => $('app').dataset.busy === '0', 'the noise fit');
    // Escape, before a drag and during one
    $('btn-mask-region').click(); escape(); same(armed(), [false, false], 'Escape');
    $('btn-mask-region').click(); press(3, 4); drag(20, 30); escape(); release(20, 30);
    same([armed(), region('mask_region'), ze.settings.mask_shadow, boxes()], [[false, false], [0, 0, 0, 0], false, {}], 'Escape during a drag');
    // a region of interest, then the shadow's, drawn from its far corner
    press(2, 1, { shiftKey: true }); drag(30, 40); release(30, 40);
    same([region('roi'), region('mask_region'), ze.settings.mask_shadow], [[2, 1, 29, 40], [0, 0, 0, 0], false], 'region of interest');
    $('btn-mask-region').click(); press(49, 44); drag(10, 5); release(10, 5);
    same([armed(), region('roi'), region('mask_region'), ze.settings.mask_shadow], [[false, false], [2, 1, 29, 40], [10, 5, 40, 40], true], 'shadow region');
    same([label(), $('btn-mask-region-clear').hidden, $('roi-text').textContent], ['shadow region 40 × 40', false, 'region 29 × 40'], 'the buttons');
    same(boxes(), { roi: [2, 1, 29, 40], mask: [10, 5, 40, 40] }, 'the boxes');
    await wait(() => reads.length, 'the region read');
    await settled();
    let count = reads.length;
    if (![...document.querySelectorAll('#log *')].some(e => e.textContent.includes('of the region 40 × 40 at column 10, row 5'))) throw Error('the region is not in the log');
    // the level and the region of interest read nothing again
    ze.configure({ mask_shadow_level: 0.4 }); await ze.scoreMask(true);
    $('btn-roi-clear').click(); await ze.scoreMask(true); await settled();
    same([region('roi'), region('mask_region'), reads.length], [[0, 0, 0, 0], [10, 5, 40, 40], count], 'region of interest cleared');
    // saved and opened again; a scan alone starts at the whole map
    const makeURL = URL.createObjectURL; let saved;
    URL.createObjectURL = blob => { saved = blob; return makeURL.call(URL, blob); };
    try { $('btn-json').click(); } finally { URL.createObjectURL = makeURL; }
    const project = JSON.parse(await saved.text());
    await drop([file]);
    same([region('mask_region'), label(), boxes()], [[0, 0, 0, 0], 'shadow from region', {}], 'another scan');
    await drop([file, new File([JSON.stringify(project)], 'saved.json')]);
    same([region('mask_region'), label(), boxes(), ze.settings.mask_shadow], [[10, 5, 40, 40], 'shadow region 40 × 40', { mask: [10, 5, 40, 40] }, true], 'the project');
    // cleared: the whole map's patterns are read
    await ze.scoreMask(true); await settled();
    count = reads.length;
    $('btn-mask-region-clear').click();
    same([region('mask_region'), label(), $('btn-mask-region-clear').hidden, boxes(), ze.settings.mask_shadow], [[0, 0, 0, 0], 'shadow from region', true, {}, true], 'cleared');
    await ze.scoreMask(true); await settled();
    if (reads.length === count) throw Error('the whole map was not read');
    // the region changed while its patterns are read: the mask is the last one's
    let once = () => { once = null; ze.configure({ mask_region_x: 0, mask_region_y: 0, mask_region_w: 20, mask_region_h: 20 }); };
    ze.onEvent(e => { if (e.stage === 'mask') once?.(); });
    ze.configure({ mask_region_x: 30, mask_region_y: 20, mask_region_w: 40, mask_region_h: 30, mask: false });
    const changed = await ze.scoreMask(true);
    if (once) throw Error('the region was not changed during the read');
    count = reads.length;
    same(Array.from(await ze.scoreMask(true)), Array.from(changed), 'after the change'); same(reads.length, count, 'reads after the change');
    ze.configure({ mask_region_w: 0 }); await ze.scoreMask(true);
    ze.configure({ mask_region_w: 20 }); same(Array.from(await ze.scoreMask(true)), Array.from(changed), 'found anew');
    const errors = [...document.querySelectorAll('#log .err')].map(e => e.textContent);
    if (errors.length || ze.state.errors.length) throw Error('errors: ' + [...errors, ...ze.state.errors].join('; '));
    return { reads: reads.length };
  `);
  console.log("pixel mask browser passed", JSON.stringify(result));
} finally {
  await close();
}
