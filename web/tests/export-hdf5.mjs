// Run with Node 22+: node --experimental-default-type=module web/tests/export-hdf5.mjs
// Uses the same vendored browser HDF5 runtime. No GPU, network, Python or custom HDF5 code.
import assert from "node:assert/strict";
import * as h from "../app/js/vendor/h5wasm/hdf5_hl.js";
import { exportH5 } from "../app/js/hdf5-export.js";
await h.ready;
const n = 4;
const s = {
  schema_version: 1, version: "export-test", scan: { rows: 2, cols: 2, pat_h: 8, pat_w: 10, format: "h5_oxford" },
  geometry: { pc: [.4, .5, .6], step_x_um: 1, step_y_um: 2, sample_tilt_deg: 70 }, settings: { phase_by: "nmi" },
  phases: [{ name: "Fe", space_group: 229, laue: 11, lattice: [3, 3, 3, 90, 90, 90] }, { name: "Ni", space_group: 225, laue: 11, laue_symbol: "m-3m", lattice: [3.5, 3.5, 3.5, 90, 90, 90] }],
  results: { quaternions: [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], euler: [.1, .2, .3, 0, 0, 0, .2, .4, .6, 0, 0, 0], phase: [0, -1, 1, -1], ncc: [.8, 0, .9, 0], nmi: [.5, 0, .7, 0], z: [12, 0, 15, 0], sweep: [0, -1, 1, -1] },
  candidates: { phase_count: 2, quaternions: Array.from({ length: 8 }, () => [1, 0, 0, 0]).flat(), euler: new Array(24).fill(0), ncc: [.8, .6, .4, 0, .7, 0, .9, 0], nmi: [.5, .3, .2, 0, .4, 0, .7, 0], z: [12, 9, 8, 0, 10, 0, 15, 0], sweep: [0, 0, 0, -1, 0, -1, 1, -1] },
  pattern_centres: Array.from({ length: n }, () => [.4, .5, .6]).flat(),
  frame: { text: "X -x Y -y Z +z, passive, X||a Z||c*", map: "columns -Y, rows -X (MTEX setting 2)", mtex_setting: 2 },
};
function put(g, name, data, shape) { return g.create_dataset({ name, data, ...(shape ? { shape } : {}) }); }
function read(bytes, check) {
  h.FS.writeFile("/check.h5", bytes); const f = new h.File("/check.h5");
  try { check(f); } finally { f.close(); h.FS.unlink("/check.h5"); }
}
const bytes = await exportH5(s);
assert.deepEqual(Array.from(bytes.slice(0, 8)), [137, 72, 68, 70, 13, 10, 26, 10]);
read(bytes, (f) => {
  assert.equal(f.get("Manufacturer").value, "EMSphInx");
  assert.deepEqual(Array.from(f.get("Scan 1/EBSD/Data/Phase").value), [0, 255, 1, 255]);
  assert.deepEqual(Array.from(f.get("Scan 2/EBSD/Data/Phase").value), [1, 0, 0, 255]);
  assert.equal(f.get("Scan 1/EBSD/Header/Phase/2/Symmetry").value[0], 43);
  assert.equal(f.get("Scan 1/EBSD/Header/Phase/2/Lattice Constant a").value[0], 3.5);
  assert.deepEqual(f.get("zebsdsolve/Candidates/euler").shape, [2, 4, 3]);
});
// Indexed-but-unaccepted results belong in both ANG and HDF5.
const unaccepted = structuredClone(s); unaccepted.results.sweep[0] = -1;
read(await exportH5(unaccepted), (f) => assert.equal(f.get('Scan 1/EBSD/Data/Phase').value[0], s.results.phase[0]));
const missingMetrics = structuredClone(s);
missingMetrics.results.sweep[0] = -1;
missingMetrics.results.ncc[0] = null; missingMetrics.results.nmi[0] = -10; missingMetrics.results.z[0] = null;
missingMetrics.candidates.ncc[4] = null; missingMetrics.candidates.nmi[4] = null; missingMetrics.candidates.z[4] = null;
read(await exportH5(missingMetrics), (f) => {
  assert.equal(f.get("Scan 1/EBSD/Data/Phase").value[0], 0);
  assert.equal(f.get("Scan 1/EBSD/Data/Sweep").value[0], -1);
  assert.ok(Number.isNaN(f.get("Scan 1/EBSD/Data/CI").value[0]));
  assert.equal(f.get("Scan 2/EBSD/Data/Phase").value[0], 1);
  assert.ok(Number.isNaN(f.get("zebsdsolve/Selected/ncc").value[0]));
  assert.ok(Number.isNaN(f.get("zebsdsolve/Candidates/ncc").value[4]));
});
const candidatesOnly = structuredClone(s);
candidatesOnly.results.phase[0] = -1;
read(await exportH5(candidatesOnly), (f) => {
  assert.equal(f.get("Scan 1/EBSD/Data/Phase").value[0], 255);
  assert.equal(f.get("Scan 2/EBSD/Data/Phase").value[0], 0);
  assert.equal(f.get("Scan 3/EBSD/Data/Phase").value[0], 1);
  assert.deepEqual(Array.from(f.get("zebsdsolve/Selected/quaternions").value.slice(0,4)), [0,0,0,0]);
});
read(bytes, (f) => {
  // the snapshot's own frame, as the .ang; no Oxford provenance
  assert.equal(f.get("zebsdsolve/Frame").value, "X -x Y -y Z +z, passive, X||a Z||c*; columns -Y, rows -X (MTEX setting 2)");
  assert.equal(JSON.parse(f.get("zebsdsolve/ProvenanceJSON").value).oxford_frame, undefined);
});
const requested = structuredClone(s); requested.frame = null;
read(await exportH5(requested), (f) => assert.equal(f.get("zebsdsolve/Frame").value, "Caller-requested sample frame"));
console.log("HDF5 browser export checks passed: EMSphInx selected/alternative phases, unaccepted and missing scores, candidates without a selected phase, frame label.");
