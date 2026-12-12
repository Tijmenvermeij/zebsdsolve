// The policy follows the frozen indexing snapshot, never the current controls.
export const OXFORD_SOURCE_PC_WARNING = "Orientations were indexed with a fitted source plane. Standard Oxford pattern-centre fields retain acquisition values. Fitted values are stored in /zebsdsolve/PatternCentres.";
export function preservesSourcePC(snapshot) {
  return snapshot?.oxford_frame?.preserve_source_pattern_centres === true || Number(snapshot?.geometry?.plane_kind) > 0;
}
export function oxfordExportWarnings(snapshot) {
  return preservesSourcePC(snapshot) ? [OXFORD_SOURCE_PC_WARNING] : [];
}

export function isOxfordH5(format) {
  return /^(?:Oxford h5oina|h5_oxford)$/i.test(format || "");
}

// Saved geometry is tied to how the reader placed the detector. The fork's former calibrated
// Oxford reader (oxford-calibrated-v1/v3) turned it; its fallback (oxford-fallback-v1) and
// untagged projects used upstream's reading, which every scan now uses.
export function geometryConvention() {
  return "generic-v1";
}

export function acceptsGeometryConvention(scan, saved) {
  // Geometry of the former calibrated reader (oxford-calibrated-*) was in a turned frame.
  if (!isOxfordH5(scan?.format)) return !(typeof saved === "string" && saved.startsWith("oxford-") && saved !== "oxford-fallback-v1");
  return saved == null || saved === "generic-v1" || saved === "oxford-fallback-v1";
}
