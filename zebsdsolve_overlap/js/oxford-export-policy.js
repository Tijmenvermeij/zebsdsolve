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
