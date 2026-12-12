// HDF5 serialization only: orientations and coordinate transformations come from the engine.
// h5wasm 0.10.3 is vendored verbatim; see vendor/h5wasm/PROVENANCE.json and LICENSE.txt.
let runtime;
async function hdf5() {
  runtime ||= import("./vendor/h5wasm/hdf5_hl.js").then(async (h) => { await h.ready; return h; });
  return runtime;
}
const TSL = [0, 1, 2, 22, 4, 42, 3, 32, 6, 62, 23, 43];
function snapshot(s) {
  if (s?.schema_version !== 1) throw new Error("Unsupported HDF5 export snapshot version.");
  const n = s.scan.rows * s.scan.cols;
  if (!Number.isSafeInteger(n) || n <= 0 || s.results.phase.length !== n || s.results.euler.length !== n * 3 || s.results.quaternions.length !== n * 4)
    throw new Error("Incomplete HDF5 export snapshot.");
  if (!s.phases.length || s.phases.length > 255) throw new Error("HDF5 export supports 1–255 master phases.");
  if (s.phases.some((p) => !Number.isInteger(p.laue) || p.laue < 1 || p.laue > 11 || !Array.isArray(p.lattice) || p.lattice.length !== 6 || !p.lattice.every((v) => Number.isFinite(v) && v > 0))) throw new Error("HDF5 export requires complete phase lattice and Laue metadata.");
  return n;
}
function currentSnapshot(s) {
  const n = snapshot(s), results = structuredClone(s.results), candidates = structuredClone(s.candidates);
  const first = selected(s, n), indexed = first.map((v) => valid(v, s.phases.length));
  const clear = (values, i, width, fill) => { for (let k = 0; k < width; k++) values[i * width + k] = fill; };
  for (let i = 0; i < n; i++) if (!indexed[i]) for (const key of Object.keys(results)) clear(results[key], i, key === "quaternions" ? 4 : key === "euler" ? 3 : 1, key === "phase" || key === "sweep" ? -1 : 0);
  for (let phase = 0; phase < candidates.phase_count; phase++) for (let i = 0; i < n; i++) {
    const j = phase * n + i, v = { phase, euler: candidates.euler.slice(3*j, 3*j+3), q: candidates.quaternions.slice(4*j, 4*j+4), ncc: candidates.ncc[j], nmi: candidates.nmi[j], z: candidates.z[j], sweep: candidates.sweep[j] };
    if (!(v.sweep >= 0) || !valid(v, s.phases.length)) for (const key of Object.keys(candidates)) if (key !== "phase_count") clear(candidates[key], j, key === "quaternions" ? 4 : key === "euler" ? 3 : 1, key === "sweep" ? -1 : 0);
  }
  return { ...s, results, candidates };
}
function group(f, path) {
  let g = f;
  for (const part of path.split("/").filter(Boolean)) g = g.get(part) || g.create_group(part);
  return g;
}
function put(g, name, data, shape) { return g.create_dataset({ name, data, ...(shape ? { shape } : {}) }); }
function provenance(f, s) {
  const g = group(f, "zebsdsolve");
  if (g.get("Producer")) throw new Error("Source already contains a zebsdsolve export; use the original acquisition file.");
  put(g, "Producer", `zebsdsolve ${s.version}`);
  put(g, "CandidateScope", "Best computed candidate per phase; independent of acceptance; no within-phase secondary peaks");
  put(g, "Frame", s.frame ? `${s.frame.text}; ${s.frame.map}` : "Caller-requested sample frame");
  put(g, "SettingsJSON", JSON.stringify(s.settings));
  put(g, "GeometryJSON", JSON.stringify(s.geometry));
  put(g, "ProvenanceJSON", JSON.stringify({ schema_version: 1, version: s.version, source_format: s.scan.format, units: { euler: "radians", lattice: "angstrom, degrees", map: "micrometres" } }));
  put(g, "PhasesJSON", JSON.stringify(s.phases));
  if (s.pattern_centres) {
    const n = s.scan.rows * s.scan.cols;
    if (s.pattern_centres.length !== n * 3 || !s.pattern_centres.every(Number.isFinite)) throw new Error("Incomplete native pattern centres.");
    put(g, "PatternCentres", new Float64Array(s.pattern_centres), [n, 3]).create_attribute("Convention", "Bruker: x from left / width; y from top / height; z / height");
  }

  const selected = g.create_group("Selected"), n = s.scan.rows * s.scan.cols;
  for (const [key, width] of [["quaternions", 4], ["euler", 3], ["phase", 1], ["ncc", 1], ["nmi", 1], ["z", 1], ["sweep", 1]]) {
    if (s.results[key]?.length !== n * width) throw new Error(`Incomplete selected ${key} snapshot.`);
    put(selected, key, Float64Array.from(s.results[key], (v) => v ?? NaN), width === 1 ? [n] : [n, width]);
  }
  const c = s.candidates;
  if (c?.phase_count) {
    const n = s.scan.rows * s.scan.cols, cg = group(f, "zebsdsolve/Candidates");
    put(cg, "PhaseCount", new Uint32Array([c.phase_count]));
    for (const [name, width] of [["quaternions", 4], ["euler", 3], ["ncc", 1], ["nmi", 1], ["z", 1], ["sweep", 1]]) {
      if (c[name]?.length !== c.phase_count * n * width) throw new Error(`Incomplete ${name} candidate snapshot.`);
      put(cg, name, new Float64Array(c[name].map((x) => x ?? NaN)), width === 1 ? [c.phase_count, n] : [c.phase_count, n, width]);
    }
  }
  return g;
}
let serial = 0;
async function fileBytes(write) {
  const h = await hdf5(), { FS } = h;
  const path = `/zebsdsolve-export-${++serial}.h5`;
  let f;
  try {
    f = new h.File(path, "w");
    write(f, h);
    f.flush(); f.close(); f = null;
    return FS.readFile(path);
  } finally {
    if (f) f.close();
    if (FS.analyzePath(path).exists) FS.unlink(path);
  }
}
function selected(s, n) {
  const r = s.results;
  return Array.from({ length: n }, (_, i) => ({ phase: r.phase[i], euler: r.euler.slice(i * 3, i * 3 + 3), q: r.quaternions.slice(i * 4, i * 4 + 4), ncc: r.ncc[i], nmi: r.nmi[i], z: r.z[i], sweep: r.sweep[i] }));
}
function valid(v, p) { return Number.isInteger(v.phase) && v.phase >= 0 && v.phase < p && v.euler.every(Number.isFinite) && v.q.every(Number.isFinite) && v.q.some((x) => x !== 0); }
function alternatives(s, n) {
  const c = s.candidates, p = s.phases.length;
  return Array.from({ length: n }, (_, i) => {
    const choices = [];
    for (let phase = 0; phase < (c?.phase_count || 0); phase++) {
      if (phase === s.results.phase[i]) continue;
      const j = phase * n + i;
      const v = { phase, euler: c.euler.slice(j * 3, j * 3 + 3), q: c.quaternions.slice(j * 4, j * 4 + 4), ncc: c.ncc[j], nmi: c.nmi[j], z: c.z[j], sweep: c.sweep[j] };
      if (v.sweep >= 0 && valid(v, p)) choices.push(v);
    }
    const metric = s.settings.phase_by === "ncc" ? "ncc" : "nmi";
    const score = (v) => Number.isFinite(v[metric]) ? v[metric] : -Infinity;
    choices.sort((a, b) => score(b) - score(a) || a.phase - b.phase);
    return choices;
  });
}
export async function exportH5(s) {
  s = currentSnapshot(s);
  const n = snapshot(s), first = selected(s, n), rest = alternatives(s, n);
  return fileBytes((f) => {
    put(f, "Manufacturer", "EMSphInx"); put(f, "Version", String(s.version));
    provenance(f, s);
    if (s.maps) {
      const maps = group(f, "zebsdsolve/Maps");
      put(maps, "Source", "Native zebsdsolve GUI map pixels; IPF-Z and detector NCC");
      for (const [key, name] of [["ipf_z", "IPFZ_RGBA"], ["ncc", "NCC_RGBA"]]) {
        const rgba = s.maps[key];
        if (!rgba || rgba.length !== n * 4) throw new Error(`Incomplete ${key} map.`);
        put(maps, name, new Uint8Array(rgba), [s.scan.rows, s.scan.cols, 4]);
      }
      put(maps, "NCC", Float64Array.from(s.results.ncc, (v, i) => s.results.phase[i] >= 0 ? v : NaN), [s.scan.rows, s.scan.cols]);
    }
    const ranks = rest.reduce((r, v) => Math.max(r, v.length + 1), 1);
    for (let rank = 0; rank < ranks; rank++) {
      const g = group(f, `Scan ${rank + 1}/EBSD`), hd = g.create_group("Header"), d = g.create_group("Data"), geo = s.geometry;
      put(hd, "nRows", new Uint32Array([s.scan.rows])); put(hd, "nColumns", new Uint32Array([s.scan.cols]));
      put(hd, "Step X", new Float64Array([geo.step_x_um])); put(hd, "Step Y", new Float64Array([geo.step_y_um]));
      put(hd, "Grid Type", "SqrGrid"); put(hd, "GridType", "SqrGrid");
      put(hd, "Sample Tilt", new Float64Array([geo.sample_tilt_deg])); put(hd, "sampleTilt", new Float64Array([geo.sample_tilt_deg]));
      const pc = hd.create_group("Pattern Center Calibration");
      const aspect = s.scan.pat_w / s.scan.pat_h;
      put(pc, "x-star", new Float64Array([geo.pc[0]])); put(pc, "y-star", new Float64Array([(1 - geo.pc[1]) / aspect])); put(pc, "z-star", new Float64Array([geo.pc[2] / aspect]));
      const phases = hd.create_group("Phase");
      s.phases.forEach((p, i) => {
        const pg = phases.create_group(String(i + 1)); put(pg, "MaterialName", p.name); put(pg, "Symmetry", new Uint32Array([TSL[p.laue]]));
        put(pg, "Space Group", new Uint32Array([p.space_group]));
        ["a", "b", "c", "alpha", "beta", "gamma"].forEach((key, j) => put(pg, `Lattice Constant ${key}`, new Float64Array([p.lattice[j]])));
      });
      const values = Array.from({ length: n }, (_, i) => rank === 0 ? first[i] : rest[i][rank - 1]);
      const good = values.map((v) => v && valid(v, s.phases.length));
      put(d, "Phase", Uint8Array.from(values, (v, i) => good[i] ? v.phase : 255));
      for (const [name, j] of [["Phi1", 0], ["Phi", 1], ["Phi2", 2]]) put(d, name, Float64Array.from(values, (v, i) => good[i] ? v.euler[j] : 0));
      for (const [name, key] of [["Metric", "ncc"], ["IQ", "nmi"], ["CI", "ncc"], ["NMI", "nmi"], ["Z", "z"], ["Sweep", "sweep"]]) put(d, name, Float64Array.from(values, (v, i) => good[i] ? v[key] ?? NaN : key === "sweep" ? -1 : 0));
      put(d, "PixelID", Uint32Array.from({ length: n }, (_, i) => i));
      put(d, "X Position", Float64Array.from({ length: n }, (_, i) => i % s.scan.cols * geo.step_x_um));
      put(d, "Y Position", Float64Array.from({ length: n }, (_, i) => Math.floor(i / s.scan.cols) * geo.step_y_um));
      put(d, "Quaternion", Float64Array.from(values.flatMap((v, i) => good[i] ? [...v.q] : [0, 0, 0, 0])), [n, 4]);
    }
  });
}
