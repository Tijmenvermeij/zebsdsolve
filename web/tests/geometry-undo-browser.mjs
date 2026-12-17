#!/usr/bin/env node
// Undo of the geometry, and the plane's view of a region, in the actual app on a toy scan, no npm.
// Node 22+: node web/tests/geometry-undo-browser.mjs
import assert from "node:assert/strict";
import { join } from "node:path";
import { openBrowser, root } from "./browser.mjs";
const { evaluate, navigate, inputFiles, close } = await openBrowser({ name: "Geometry undo", seconds: 300 });
try {
  await navigate("/web/app/");
  await evaluate(`
    const $ = (id) => document.getElementById(id);
    window.until = async (ok, what) => { for (let i = 0; i < 1200 && !ok(); i++) await new Promise((r) => setTimeout(r, 100)); if (!ok()) throw new Error(what + ' timed out: ' + $('status').textContent); };
    window.job = async (id) => { $(id).click(); await new Promise((r) => setTimeout(r, 50)); await until(() => $('app').dataset.busy !== '1', id); return $('status').textContent; };
    window.typed = async (key, v) => { const e = document.querySelector('#geometry-fields input[data-geo="' + key + '"]'); e.value = String(v); e.dispatchEvent(new Event('change')); await new Promise((r) => setTimeout(r, 100)); };
    window.region = (x, y, w, h) => ze.configure({ roi_x: x, roi_y: y, roi_w: w, roi_h: h });
    window.geo = () => JSON.stringify(ze.geometry);
    await until(() => window.ze && /^ready/.test($('status').textContent), 'WebGPU');
  `);
  await inputFiles("#file-phase", [join(root, "testdata/nickel/Ni_master_20kV.npz")]);
  const r = await evaluate(`
    const $ = (id) => document.getElementById(id), out = {};
    await until(() => !$('btn-toy').disabled && $('app').dataset.busy !== '1', 'master');
    ze.configure({ toy_seed: 5, toy_rows: 40, toy_cols: 60, toy_height: 60, toy_width: 60, toy_grains: 60, toy_counts: 60 });
    await job('btn-toy'); $('tab-geometry').click();
    out.scan = [ze.scan.rows, ze.scan.cols];

    // a plane fitted, then fits that fail (one row tells no plane) and that are stopped: undo is still the first one's
    const start = geo(); out.first = await job('btn-fit-plane'); const fitted = geo();
    region(0, 20, 60, 1); out.failed = await job('btn-fit-plane'); out.keptOnFailure = geo() === fitted;
    region(0, 0, 60, 40);
    const auto = ze.fitGeometry; ze.fitGeometry = async () => { throw new Error('fit_geometry: Cancelled'); };
    try { out.stopped = await job('btn-fit-auto'); } finally { ze.fitGeometry = auto; }
    $('btn-geo-undo').click(); out.undone = geo() === start; $('btn-geo-undo').click(); out.redone = geo() === fitted;

    // reset to file takes the whole geometry, and so does its undo
    await typed('sampleTiltDeg', 65); await typed('detectorTiltDeg', 4); const own = geo();
    $('btn-geo-file').click(); out.reset = [ze.geometry.sampleTiltDeg, ze.geometry.detectorTiltDeg];
    $('btn-geo-undo').click(); out.back = [ze.geometry.sampleTiltDeg, ze.geometry.detectorTiltDeg]; out.whole = geo() === own;
    $('btn-geo-file').click();

    // the plane's colour maps of a region: the measured cells are the region's
    region(30, 10, 20, 20); out.regionFit = await job('btn-fit-plane');
    const put = OffscreenCanvasRenderingContext2D.prototype.putImageData, maps = [];
    OffscreenCanvasRenderingContext2D.prototype.putImageData = function (img, ...a) { maps.push(img); return put.call(this, img, ...a); };
    try { document.querySelector('#plane-mode [data-mode=colour]').click(); } finally { OffscreenCanvasRenderingContext2D.prototype.putImageData = put; }
    const measured = maps.filter((m) => m.width === 60 && m.height === 40)[1];
    let inside = 0, outside = 0;
    for (let i = 0; i < 2400; i++) if (measured.data[4 * i + 3]) { const c = i % 60, y = Math.floor(i / 60); (c >= 30 && c < 50 && y >= 10 && y < 30) ? inside++ : outside++; }
    out.painted = { inside, outside };

    // the plane's name is the automatic fit's model: a strip with the pixel size off takes a tilt line
    ze.configure({ pc_levels: 1, pc_steps: 1, pc_steps_z: 1 });
    await typed('pxUm', ze.geometry.pxUm * 1.33);
    out.names = [];
    for (const [x, w] of [[50, 9], [0, 60]]) {
      region(x, 0, w, 40); await job('btn-fit-auto');
      out.names.push([document.querySelector('#fit-readout dd')?.textContent ?? '', $('plane-state').textContent]);
    }
    return out;
  `);
  console.log(JSON.stringify(r));
  assert.deepEqual(r.scan, [40, 60]);
  assert.match(r.first, /done in/);
  assert.match(r.failed, /TooFewFitPatterns/);
  assert.ok(r.keptOnFailure, "A failed fit leaves the geometry");
  assert.equal(r.stopped, "stopped");
  assert.ok(r.undone && r.redone, "A failed or stopped fit leaves the last fit's undo");
  assert.deepEqual(r.reset, [70, 0]);
  assert.deepEqual(r.back, [65, 4], "Undo of reset to file brings the tilts back");
  assert.ok(r.whole, "Undo of reset to file brings the whole geometry back");
  assert.match(r.regionFit, /done in/);
  assert.deepEqual(r.painted, { inside: 400, outside: 0 }, "The plane's view paints the region's cells alone");
  assert.deepEqual(r.names, [["tilt line", "tilt line"], ["affine", "affine plane"]], "The plane is named by the fit's model");
  console.log("Geometry undo and region view passed");
} finally {
  await close();
}
