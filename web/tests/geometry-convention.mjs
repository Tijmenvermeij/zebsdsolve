import assert from 'node:assert/strict';
import {geometryConvention, acceptsGeometryConvention} from '../app/js/oxford-export-policy.js';

// Oxford scans are read as upstream does: geometry of the former calibrated reader (turned frame)
// is refused on every format; upstream's reading (generic, fallback, untagged) is accepted.
for (const format of ['Oxford h5oina', 'h5_oxford']) {
  const scan = {format};
  assert.equal(geometryConvention(scan), 'generic-v1');
  for (const saved of [undefined, 'generic-v1', 'oxford-fallback-v1']) assert.ok(acceptsGeometryConvention(scan, saved));
  for (const saved of ['oxford-calibrated-v1', 'oxford-calibrated-v2', 'oxford-calibrated-v3']) assert.ok(!acceptsGeometryConvention(scan, saved));
}
const generic = {format:'EMsoft H5'};
assert.equal(geometryConvention(generic), 'generic-v1');
for (const saved of [undefined, 'generic-v1', 'oxford-fallback-v1']) assert.ok(acceptsGeometryConvention(generic, saved));
for (const saved of ['oxford-calibrated-v1','oxford-calibrated-v2','oxford-calibrated-v3','oxford-unversioned']) {
  assert.ok(!acceptsGeometryConvention(generic, saved));
}
console.log('Former calibrated Oxford geometry is refused on every format; upstream-read geometry is kept');
