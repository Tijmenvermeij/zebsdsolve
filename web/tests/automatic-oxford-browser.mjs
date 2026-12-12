#!/usr/bin/env node
// Actual WebGPU/WASM indexing and the native .h5oina writer on an Oxford acquisition, no npm.
// Node 22+: node web/tests/automatic-oxford-browser.mjs source.h5oina master.h5 [output.h5oina]
import assert from "node:assert/strict";
import { existsSync, statSync, writeFileSync } from "node:fs";
import { basename, dirname, extname, resolve } from "node:path";
import { openBrowser, root } from "./browser.mjs";
const acquisition = process.argv[2] && resolve(process.argv[2]), master = process.argv[3] && resolve(process.argv[3]), outputPath = process.argv[4] && resolve(process.argv[4]);
if (outputPath) {
  assert.equal(extname(outputPath).toLowerCase(), ".h5oina");
  assert.ok(existsSync(dirname(outputPath)), "Output directory must exist");
  assert.ok(!existsSync(outputPath), "Output file already exists");
  assert.notEqual(outputPath, acquisition); assert.notEqual(outputPath, master);
}
assert.ok(acquisition && master && existsSync(acquisition) && existsSync(master), "Pass existing Oxford source and EMsoft master paths");
const { sessionId, send, evaluate, navigate, close } = await openBrowser({ name: "Automatic Oxford export", seconds: 0, html: '<!doctype html><html style="background:white;color:black"><body style="background:white;color:black"><input id="source" type="file" hidden><input id="master" type="file" hidden></body></html>' });
try {
  if (outputPath) await send("Browser.setDownloadBehavior", { behavior: "allow", downloadPath: dirname(outputPath) });
  await navigate("/");
  await evaluate('while (!document.getElementById("source")) await new Promise(r => setTimeout(r, 20));');
  const { root: documentRoot } = await send("DOM.getDocument", {}, sessionId);
  for (const [selector, file] of [["#source", acquisition], ["#master", master]]) {
    const { nodeId } = await send("DOM.querySelector", { nodeId: documentRoot.nodeId, selector }, sessionId);
    await send("DOM.setFileInputFiles", { nodeId, files: [file] }, sessionId);
  }
  const result = await evaluate(`
    const require = (ok, message) => { if (!ok) throw new Error(message); };
    const { Zebsdsolve } = await import('/web/zebsdsolve.js');
    const ze = await Zebsdsolve.create({wasm:'/zig-out/web/zebsdsolve.wasm',warm:false});
    let output;
    try {
      const source = document.getElementById('source').files[0], master = document.getElementById('master').files[0];
      source.arrayBuffer = () => { throw new Error('Whole-source read is forbidden'); };
      await ze.openScan([source]); await ze.addPhase(master);
      const originalGeometry = ze.geometry;
      require(originalGeometry.pxUm > 0, 'The scan pixel size estimate is read as for other formats');
      require(ze.settings.mask === false, 'Oxford pattern mask must default to false');
      ze.configure({roi_x:164,roi_y:284,roi_w:1,roi_h:1,bandwidth:88,static_background:'average',dynamic_background:'subtract'});
      await ze.index();
      const previous = 284 * ze.scan.cols + 164;
      require(ze.exportSnapshot().results.phase[previous] === 0, 'First ROI must be indexed');
      ze.configure({roi_x:165});
      await ze.index();
      ze.configure({roi_x:0,roi_y:0,roi_w:0,roi_h:0});
      const raw = ze.exportSnapshot();
      const cell = 284 * raw.scan.cols + 165;
      require(cell === 83377, 'Expected P6 reference pixel');
      require(ze.results().phase[previous] === 0, 'First ROI must remain on the map');
      require(raw.results.phase[previous] === 0, 'First ROI must be exported with the map');
      require(raw.results.phase[cell] === 0, 'Reference point must be indexed by the Ti master');
      // Oxford's convention, set (one indexed cell cannot identify it)
      ze.frame = {axes:[2,-1,3],active:false,crystal:'x_astar_z_c'};
      const bytes = await ze.exportH5oina();
      const h = await import('/web/app/js/vendor/h5wasm/hdf5_hl.js'); await h.ready;
      h.FS.writeFile('/automatic.h5oina',bytes); output = new h.File('/automatic.h5oina','r');
      const scanRoot = output.keys().find(key => output.get(key) instanceof h.Group && output.get(key).keys().includes('EBSD'));
      require(!!scanRoot,'No Oxford output scan');
      const path = scanRoot+'/EBSD', data = output.get(path+'/Data'), header = output.get(path+'/Header'), z = output.get('zebsdsolve');
      const euler = data.get('Euler'), saved = Array.from(euler.value.slice(cell*3,cell*3+3));
      require(saved.every(Number.isFinite) && saved.some(v => v !== 0),'Oxford Euler written for the indexed cell');
      require(data.get('Phase').value[cell]===1,'Phase numbered 1..N');
      require(header.get('Phases').keys().sort().join()==='1','Oxford Header/Phases must list the master phases alone');
      const flags = data.get('Error').value;
      require(flags[cell] === 1 && flags[previous] === 1 && flags[0] === 0, 'Oxford success status does not match the map');
      require(Math.abs(header.get('Hit Rate').value[0] - 200 / flags.length) < 1e-6, 'Oxford hit rate is stale');
      for (const name of ['Processed Patterns','Unprocessed Patterns','Raw Patterns']) require(!data.get(name),'Diffraction patterns must be omitted');
      const backup = z.get('OriginalCalibration');
      require(backup?.get('Detector Orientation Euler') && backup?.get('Tilt Angle'),'Original calibration backup missing');
      require(/X \\+y Y -x Z \\+z, passive, X\\|\\|a\\* Z\\|\\|c/.test(z.get('Convention').value),'Convention recorded');
      for (const key of ['Candidates','Selected','ProvenanceJSON','PhaseIDMap']) require(!z.get(key),'No fork snapshot extras: '+key);
      ${outputPath ? `const downloadURL = URL.createObjectURL(new Blob([bytes],{type:'application/x-hdf5'}));
      const link = document.createElement('a'); link.href = downloadURL; link.download = ${JSON.stringify(basename(outputPath))}; document.body.append(link); link.click(); link.remove();` : ''}
      return {pixel:cell,rows:raw.scan.rows,cols:raw.scan.cols,sourceBytes:source.size,outputBytes:bytes.length,geometry:originalGeometry,convention:z.get('Convention').value,euler:saved,quality:{ncc:raw.results.ncc[cell],nmi:raw.results.nmi[cell],z:raw.results.z[cell]}};
    } finally { output?.close(); await ze.dispose(); }
  `);
  assert.ok(result.outputBytes < result.sourceBytes);
  if (outputPath) {
    const deadline = Date.now() + 30000;
    while ((!existsSync(outputPath) || existsSync(outputPath + ".crdownload")) && Date.now() < deadline)
      await new Promise(resolve => setTimeout(resolve, 100));
    assert.ok(existsSync(outputPath) && !existsSync(outputPath + ".crdownload"), "Browser download did not complete within 30 seconds");
    assert.equal(statSync(outputPath).size, result.outputBytes, "Downloaded size differs from browser export");
    result.outputPath = outputPath;
    writeFileSync(outputPath + ".json", JSON.stringify(result, null, 2) + "\n");
  }
  console.log(JSON.stringify(result));
  console.log('Actual WASM Oxford export passed: WebGPU indexing, the native writer, phases, flags, pattern omission and /zebsdsolve.');
} finally {
  await close();
}
