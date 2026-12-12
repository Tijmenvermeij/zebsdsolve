#!/usr/bin/env node
// Actual WebGPU/WASM indexing and automatic Oxford WORKERFS export, no npm.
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
    const { exportOxford } = await import('/web/app/js/hdf5-export.js');
    const ze = await Zebsdsolve.create({wasm:'/zig-out/web/zebsdsolve.wasm',warm:false});
    let output;
    try {
      const source = document.getElementById('source').files[0], master = document.getElementById('master').files[0];
      await ze.openScan([source]); await ze.addPhase(master);
      const originalGeometry = ze.geometry;
      require(originalGeometry.rot.every(v => v === 0), 'Imported detector residual must be zero');
      require(originalGeometry.detectorTiltDeg === 0 && originalGeometry.pxUm === 0, 'Imported tilt residual and scan translation must be zero');
      require(ze.settings.mask === false, 'Oxford pattern mask must default to false');
      ze.configure({roi_x:164,roi_y:284,roi_w:1,roi_h:1,bandwidth:88,static_background:'average',dynamic_background:'subtract'});
      await ze.index();
      const previous = 284 * ze.scan.cols + 164;
      require(ze.exportSnapshot().results.phase[previous] === 0, 'First ROI must be indexed');
      ze.configure({roi_x:165});
      await ze.index();
      ze.configure({roi_x:0,roi_y:0,roi_w:0,roi_h:0});
      const raw = ze.exportSnapshot(), ox = ze.exportOxfordSnapshot();
      const cell = 284 * ox.scan.cols + 165;
      require(cell === 83377, 'Expected P6 reference pixel');
      require(ze.results().phase[previous] === 0, 'First ROI must remain on the map');
      require(raw.results.phase[previous] === -1 && ox.results.phase[previous] === -1 &&
        ox.candidates.sweep[previous] === -1,'First ROI must stay out of the export');
      require(ox.results.phase[cell] === 0, 'Reference point must be indexed by the Ti master');
      const frame = ox.oxford_frame;
      require(frame.automatic === true && frame.convention_version === 2, 'Automatic native Oxford frame missing');
      const close = (a,b,t=1e-12) => a.length===b.length && a.every((v,i)=>Math.abs(v-b[i])<=t);
      require(close(frame.engine_to_cs1,[Math.SQRT1_2,0,0,Math.SQRT1_2]), 'Unexpected frozen sample basis');
      require(close(frame.phase_crystal_to_master[0],[Math.cos(Math.PI/12),0,0,Math.sin(Math.PI/12)]), 'Missing hexagonal crystal basis');
      source.arrayBuffer = () => { throw new Error('Whole-source read is forbidden'); };
      const bytes = await exportOxford(ox,source,frame);
      const h = await import('/web/app/js/vendor/h5wasm/hdf5_hl.js'); await h.ready;
      h.FS.writeFile('/automatic.h5oina',bytes); output = new h.File('/automatic.h5oina','r');
      const scanRoot = output.keys().find(key => output.get(key) instanceof h.Group && output.get(key).keys().includes('EBSD'));
      require(!!scanRoot,'No Oxford output scan');
      const path = scanRoot+'/EBSD', data = output.get(path+'/Data'), header = output.get(path+'/Header');
      const euler = data.get('Euler'), saved = Array.from(euler.value.slice(cell*3,cell*3+3));
      require(['rad','radians'].includes(euler.attrs.Unit.value),'Oxford Euler must declare radians');
      const expected = ox.results.euler.slice(cell*3,cell*3+3);
      require(close(saved,expected,1e-6),'Oxford Euler serialization changed orientation');
      const phaseMap = output.get('zebsdsolve/PhaseIDMap').value;
      require(data.get('Phase').value[cell]===phaseMap[0],'Oxford phase mapping differs from native selected phase');
      require(header.get('Phases').keys().sort().join()===Array.from(phaseMap,String).sort().join(),'Oxford Header/Phases must list the master phases alone');
      const flags = data.get('Error').value;
      require(flags[cell] === 1 && flags[previous] === 0 && flags[0] === 0, 'Oxford success status does not match the ROI');
      require(Math.abs(header.get('Hit Rate').value[0] - 100 / flags.length) < 1e-8, 'Oxford hit rate is stale');
      require(data.get('Pattern Center X').value[0] === 0.480416476726532, 'Oxford source PC outside the ROI was changed');
      for (const name of ['Processed Patterns','Unprocessed Patterns','Raw Patterns']) require(!data.get(name),'Diffraction patterns must be omitted');
      const backup = output.get('zebsdsolve/OriginalCalibration');
      require(backup?.get('Detector Orientation Euler') && backup?.get('Tilt Angle'),'Original calibration backup missing');
      require(close(Array.from(header.get('Detector Orientation Euler').value),ox.calibration.effective_detector_euler_radians,1e-6),'Effective detector Euler differs from native snapshot');
      require(Math.abs(header.get('Tilt Angle').value[0]-ox.calibration.effective_tilt_radians)<1e-6,'Effective tilt differs from native snapshot');
      require(close(Array.from(header.get('Specimen Orientation Euler').value),ox.calibration.source_specimen_euler_radians,1e-6),'Specimen orientation changed');
      const provenance = JSON.parse(output.get('zebsdsolve/ProvenanceJSON').value);
      require(JSON.stringify(provenance.oxford_frame)===JSON.stringify(frame),'Native frame provenance changed');
      require(JSON.stringify(provenance.calibration)===JSON.stringify(ox.calibration),'Native calibration provenance changed');
      ${outputPath ? `const downloadURL = URL.createObjectURL(new Blob([bytes],{type:'application/x-hdf5'}));
      const link = document.createElement('a'); link.href = downloadURL; link.download = ${JSON.stringify(basename(outputPath))}; document.body.append(link); link.click(); link.remove();` : ''}
      return {pixel:cell,rows:ox.scan.rows,cols:ox.scan.cols,sourceBytes:source.size,outputBytes:bytes.length,geometry:originalGeometry,frame,calibration:ox.calibration,raw:{quaternion:raw.results.quaternions.slice(cell*4,cell*4+4),euler:raw.results.euler.slice(cell*3,cell*3+3)},oxford:{quaternion:ox.results.quaternions.slice(cell*4,cell*4+4),euler:expected,savedEuler:saved,phase:data.get('Phase').value[cell]},quality:{ncc:ox.results.ncc[cell],nmi:ox.results.nmi[cell],z:ox.results.z[cell]}};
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
  console.log('Actual WASM automatic Oxford export passed: WebGPU indexing, native sample/crystal conversion, WORKERFS export, calibration/provenance, phase/Euler serialization and pattern omission.');
} finally {
  await close();
}
