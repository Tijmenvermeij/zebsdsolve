# HDF5 exports

## EMSphInx-compatible `.h5`

The browser's `.h5` button and Python `solver.export("results.h5")` write:

- `Scan 1/EBSD`: the selected result, in raster order with the phase metadata
  of the ANG. Its orientations are in the frame the `.ang` takes when no
  convention is set explicitly (an identified one does not count): the engine's,
  turned half round about the surface normal for a scan whose signs are
  (+1, +1), so that native MTEX default imports (`setting 2`) read it for either
  scan turn. A convention set explicitly is written as it is. `zebsdsolve/Frame` names the
  frame and where the map lies in it (columns and rows as the frame's axes and
  the MTEX setting, or that none holds for a mirrored raster). Euler angles are
  radians; map steps are micrometres; lattice lengths are angstroms and lattice
  angles are degrees.
- Further scan groups: alternate-phase candidates ranked per pixel by
  `phase_by`, excluding the selected phase. These are the best stored result
  for each phase, not additional orientation peaks within the same phase.
- `zebsdsolve`: producer, settings, geometry, selected results and all retained
  phase candidates. The root `Manufacturer=EMSphInx` identifies the compatible
  layout; the producer is zebsdsolve.

Batch H5 exports additionally contain `zebsdsolve/Maps/IPFZ_RGBA` and
`NCC_RGBA` as row-major `[rows, columns, 4]` byte arrays, copied from the native
GUI maps. `zebsdsolve/Maps/NCC` stores the numeric detector NCC raster, with NaN
where no solution was computed. The maps use the existing native GUI frame and
colour settings; this adds no orientation conversion. Batch output comprises
this H5, the vendor result (H5OINA or ANG), a reopenable project/status JSON,
and standalone `_IPF-Z.png` and `_NCC.png` images, with the same stem in one
per-scan directory. The PNGs preserve native map dimensions and pixels.
**Save to Downloads** packages those five files in one ZIP per scan without an
external folder-write grant.

Export does not run another search. All computed solver solutions remain
exported, including low-scoring or unconverged matches and results whose
acceptance sweep is −1. No quality threshold is applied; users can filter
after export. Missing quality metrics are empty values, without discarding
the orientation. Pixels without a computed solution use the format's
unindexed marker. Incomplete or cancelled runs preserve the full raster.

Compatibility here targets the native MTEX EMSphInx importer and the scan-group
layout. It does not reproduce every native EMSphInx metadata field or guarantee
loading in EMSphInx's own C++ reader. `Metric` and `CI` contain detector NCC;
native EMSphInx's `Metric` is its spherical-correlation score. `IQ` currently
aliases NMI, also stored explicitly as `NMI`; it is not native EMSphInx's DCT
image-quality measurement. Compare the explicitly named quantities.

`Sample Tilt` currently retains the acquisition/engine tilt, which is not
necessarily the master simulation tilt written by native EMSphInx. Use the
recorded geometry and `zebsdsolve/Frame` for coordinate comparisons; do not
infer a general TKD conversion from this scalar header alone.

Settings and calibration are captured during indexing. Changing controls
after indexing does not relabel the old results. If a later ROI retains
results from an incompatible indexing context, export requires reindexing
the retained map with one context. Performance and IPF-colour controls are
excluded from that compatibility check.

## Oxford `.h5oina`

The `.h5oina` is upstream's native writer (`ze_export_h5oina`, `src/h5oina.zig`)
in the GUI, batch and Python alike; [conventions.md](conventions.md) describes
what it copies, replaces and leaves out. The fork keeps three changes to it:
the indexed region alone is written (cells outside it are unindexed), the
masters are listed as phases 1..N with the Laue group the export declares,
and where the acquisition's own orientations do not tell their convention
clearly, Oxford's CS1 is written when the best found is CS1 or none could be
found (too few cells), and `zebsdsolve/Convention Source` names the frame
found or the error; when the best found is another convention (an unturned
map giving CS1 turned half round, say) the export is refused, naming it, and
a convention can be set instead. `zebsdsolve` holds upstream's
contents: version, convention, NCC/NMI/Z, sweep, pattern centre, plane, what
was left out and `OriginalCalibration`. Candidates, selected snapshots,
settings, geometry and provenance JSON stay in the EMSphInx `.h5` (and the
batch's), not in the `.h5oina`.

```python
solver.export("results.h5oina")          # from the open Oxford acquisition
solver.frame = {"axes": [2, -1, 3], "active": False, "crystal": "x_astar_z_c"}
solver.export("results.h5oina")          # in a set convention
```

`reference` may only name the open scan; `engine_to_cs1` and `phase_id_map`
are no longer taken (set `solver.frame`). In the browser, open the Oxford
file, index and click **.h5oina**. The writer reads the acquisition in ranges
and never holds it whole; per-cell datasets of more than 64 values and
patterns are left out.

Before this change the fork read an Oxford acquisition with its own detector
calibration (a fixed engine-to-CS1 basis and the stored detector Euler as
the pose) and wrote `.h5oina` with its own h5wasm/h5py writers. Its `.h5oina`
exports are right. Its engine frame was turned half round about the normal
from upstream's, so its `.ang`, `.ctf` and EMSphInx `.h5` from calibrated
Oxford scans need not be in the frame now written, and their headers do not
say where the map lies; export them again from a reindexed scan. Old result checkpoints are refused by name
(`ResultCheckpointFromOlderVersionReindexScan`). Old calibrated Oxford
projects load their settings, phases and hints, not their geometry or frame:
fit, index and save them again.

The importer records crystal-frame provenance per master, separately from the
producer/container name. Verified EMsoft masters and recognized ebsdsim
`ebsdsim-master-pattern` version-3 NPZ archives use X||a, Z||c*. NPZ format
version and crystal axes are included in the phase provenance. Unverified
legacy/future NPZ versions remain unknown; their producer name alone does not
authorize a conversion.

References: [Oxford H5OINA specification](https://github.com/oinanoanalysis/h5oina/blob/master/H5OINAFile.md)
and [EMsoft crystal matrices](https://github.com/EMsoft-org/EMsoft/blob/develop/Source/EMsoftLib/crystal.f90).
The ebsdsim v3 convention was verified against pinned revision
`52afdeba84792b2a962f39d582aa0cea6182a341`:
[lattice construction](https://github.com/ZacharyVarley/ebsdsim/blob/52afdeba84792b2a962f39d582aa0cea6182a341/ebsdsim/crystal/build.py),
[Cartesian propagation directions](https://github.com/ZacharyVarley/ebsdsim/blob/52afdeba84792b2a962f39d582aa0cea6182a341/ebsdsim/lambert/kgrid.py),
and [NPZ writer](https://github.com/ZacharyVarley/ebsdsim/blob/52afdeba84792b2a962f39d582aa0cea6182a341/ebsdsim/io/save.py).
CIF setting transforms recorded as P/p have already been accounted for upstream;
they are not applied again to the stored directions or exported orientations.
