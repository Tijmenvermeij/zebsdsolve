#!/usr/bin/env node
// The .h5oina through the native writer in a real browser (WebGPU/WASM), no npm. A small
// Oxford fixture is written with the vendored h5wasm, opened by the engine from a File (read in
// place, never whole), indexed in a set frame and exported by ze_export_h5oina.
// Node 22+: node web/tests/export-oxford-browser.mjs
import assert from "node:assert/strict";
import { openBrowser } from "./browser.mjs";
const { evaluate, navigate, close } = await openBrowser({ name: "Oxford export", seconds: 300, html: '<!doctype html><html style="background:white;color:black"><body style="background:white;color:black"></body></html>' });
try {
  await navigate("/");
  const result = await evaluate(`
    const require = (ok, message) => { if (!ok) throw new Error(message); };
    const h = await import('/web/app/js/vendor/h5wasm/hdf5_hl.js'); await h.ready;
    const { Zebsdsolve } = await import('/web/zebsdsolve.js');
    const put = (g, name, data, shape) => g.create_dataset({name, data, ...(shape ? {shape} : {})});
    const rows = 2, cols = 3, n = rows * cols, ph = 32, pw = 40;
    const f = new h.File('/fixture.h5oina', 'w', {libver: ['earliest', 'v108']});
    put(f, 'Manufacturer', 'Oxford Instruments'); put(f, 'Format Version', '6.0');
    const eb = f.create_group('1').create_group('EBSD'), hd = eb.create_group('Header'), d = eb.create_group('Data');
    for (const [key, v, unit] of [['X Cells', cols, 'px'], ['Y Cells', rows, 'px'], ['Pattern Width', pw, 'px'], ['Pattern Height', ph, 'px']]) put(hd, key, new Int32Array([v])).create_attribute('Unit', unit);
    for (const key of ['X Step', 'Y Step']) put(hd, key, new Float32Array([0.5])).create_attribute('Unit', 'um');
    for (const [key, v] of [['Tilt Angle', [70 * Math.PI / 180]], ['Tilt Axis', [0]], ['Scanning Rotation Angle', [0]]]) put(hd, key, new Float32Array(v)).create_attribute('Unit', 'rad');
    put(hd, 'Detector Orientation Euler', new Float32Array([0.01, 1.56, 0.02]), [1, 3]).create_attribute('Unit', 'rad');
    put(hd, 'Specimen Orientation Euler', new Float32Array([0, 0, 0]), [1, 3]).create_attribute('Unit', 'rad');
    put(hd, 'Hit Rate', new Float32Array([100]));
    const ti = hd.create_group('Phases').create_group('1');
    put(ti, 'Phase Name', ['Ti-Hex']); put(ti, 'Space Group', new Int32Array([0])); put(ti, 'Laue Group', new Int32Array([9]));
    put(hd, 'Processed Static Background', new Uint8Array(ph * pw).fill(17), [ph, pw]);
    put(d, 'Euler', new Float32Array(3 * n), [n, 3]).create_attribute('Unit', 'rad');
    put(d, 'Phase', new Uint8Array(n).fill(1)); put(d, 'Error', new Uint8Array(n).fill(1));
    put(d, 'X', Float32Array.from({length: n}, (_, i) => 0.5 * (i % cols))).create_attribute('Unit', 'um');
    put(d, 'Y', Float32Array.from({length: n}, (_, i) => 0.5 * Math.floor(i / cols))).create_attribute('Unit', 'um');
    for (const [key, v] of [['Pattern Center X', 0.5], ['Pattern Center Y', 0.6], ['Detector Distance', 0.6]]) put(d, key, new Float32Array(n).fill(v)).create_attribute('Unit', 'fraction');
    put(d, 'Mean Angular Deviation', new Float32Array(n).fill(0.01)).create_attribute('Unit', 'rad');
    let seed = 7; const random = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
    put(d, 'Processed Patterns', Uint8Array.from({length: n * ph * pw}, () => 60 + Math.floor(120 * random())), [n, ph, pw]);
    f.close();
    const source = new File([h.FS.readFile('/fixture.h5oina')], 'fixture.h5oina'); h.FS.unlink('/fixture.h5oina');
    source.arrayBuffer = () => { throw new Error('Whole-source arrayBuffer is forbidden'); };
    const master = new File([await (await fetch('/testdata/nickel/Ni_master_20kV.npz')).blob()], 'Ni_master_20kV.npz');
    const ze = await Zebsdsolve.create({wasm: '/zig-out/web/zebsdsolve.wasm', warm: false});
    let output;
    try {
      await ze.openScan([source]); await ze.addPhase(master);
      require(ze.scan.format === 'Oxford h5oina' && !('geometryFrame' in ze.scan), 'Oxford scan info');
      require(ze.geometry.pxUm > 0, 'An Oxford scan has the scan pixel size estimate');
      ze.configure({bandwidth: 16, refine_iters: 1, static_background: 'none', dynamic_background: 'none', master_smooth: 0, accept_nmi: 0.0001});
      await ze.index();
      // six cells tell no convention: Oxford's is written, and said so
      h.FS.writeFile('/fallback.h5oina', await ze.exportH5oina()); const fallback = new h.File('/fallback.h5oina', 'r');
      try {
        require(/X \\+y Y -x Z \\+z, passive, X\\|\\|a\\* Z\\|\\|c/.test(fallback.get('zebsdsolve/Convention').value) && /Oxford's \\(CS1\\)/.test(fallback.get('zebsdsolve/Convention Source').value), 'Oxford fallback convention');
      } finally { fallback.close(); h.FS.unlink('/fallback.h5oina'); }
      require(ze.frame.axes.join() === '1,2,3', 'The fallback leaves the frame alone');
      ze.frame = {axes: [2, -1, 3], active: false, crystal: 'x_astar_z_c'};
      const phase = ze.results().phase;
      const bytes = await ze.exportH5oina();
      h.FS.writeFile('/out.h5oina', bytes); output = new h.File('/out.h5oina', 'r');
      const data = output.get('1/EBSD/Data'), header = output.get('1/EBSD/Header'), z = output.get('zebsdsolve');
      for (const name of ['Processed Patterns', 'Unprocessed Patterns']) require(!data.get(name), 'Patterns must be left out');
      require(header.get('Processed Static Background').value[0] === 17, 'Header copied');
      require(header.get('Phases').keys().sort().join() === '1' && header.get('Phases/1/Reference').value[0] === 'zebsdsolve master pattern', 'Master phases 1..N alone');
      const values = Array.from(data.get('Phase').value), flags = Array.from(data.get('Error').value);
      require(values.every((v, i) => v === (phase[i] >= 0 ? phase[i] + 1 : 0)), 'Phase numbering 1..N, 0 unindexed');
      require(flags.every((v, i) => v === (phase[i] >= 0 ? 1 : 0)), 'Error flags follow the indexed cells');
      require(/X \\+y Y -x Z \\+z, passive, X\\|\\|a\\* Z\\|\\|c/.test(z.get('Convention').value), 'Convention recorded');
      require(!z.get('Convention Source'), 'A set convention is not a fallback');
      for (const key of ['Candidates', 'Selected', 'ProvenanceJSON', 'PhaseIDMap']) require(!z.get(key), 'No fork snapshot extras: ' + key);
      require(!!z.get('OriginalCalibration/Detector Orientation Euler') && !!z.get('NCC'), 'Upstream /zebsdsolve contents');
      require(Array.from(z.get('OriginalCalibration/Detector Orientation Euler').value).every((v, i) => Math.abs(v - [0.01, 1.56, 0.02][i]) < 1e-6), 'Original calibration kept');
      return {bytes: bytes.length, sourceBytes: source.size, indexed: phase.filter(p => p >= 0).length, convention: z.get('Convention').value, frame: ze.frame.text};
    } finally { output?.close(); await ze.dispose(); }
  `);
  assert.ok(result.bytes < result.sourceBytes);
  console.log(`Native Oxford export in the browser passed: ${JSON.stringify(result)}`);
} finally {
  await close();
}
