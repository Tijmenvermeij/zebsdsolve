"""zebsdsolve: EBSD pattern-centre fitting and indexing on the GPU (Zig + WGSL over WebGPU).

The plain functions in :mod:`zebsdsolve.api` (re-exported here) cover the common workflow::

    import zebsdsolve as ze

    result = ze.index("scan.h5", ["Ni.npz"], fit="geometry", bandwidth=64)
    result.quaternions, result.ncc, result.phase       # per map cell
    result.geometry["pc"], result.geometry["rot"]      # the fitted pattern centre and detector rotation

`Solver` is the engine itself, for when the steps are driven one at a time (as the web app does):
open a scan, add phases, look at patterns, fit the pattern centre, fit the plane of source points,
index.

Conventions: quaternions are (w, x, y, z) and map sample directions to crystal directions;
Bunge angles are radians. The geometry is one pose of the detector and, for each pattern, the
point of the sample the beam stood on: by the scan's steps from the map's centre, or, once a
plane of source points is fitted (`fit_plane`), where that plane says. The pattern centre (Bruker
convention: x from the left and y from the top in fractions of the pattern's width and height, z
in fractions of its height) is the source's place at the map's centre. Map cells are numbered
row-major.
"""
import ctypes
import json
import os

import numpy as np

from . import _native as _n

__version__ = "0.2.9"

_lib = None
_wgpu = None

LAUE = {1: "-1", 2: "2/m", 3: "mmm", 4: "4/m", 5: "4/mmm", 6: "-3", 7: "-3m", 8: "6/m", 9: "6/mmm", 10: "m-3", 11: "m-3m"}
# What the geometry's plane of source points is (`fit_plane`).
PLANE_KINDS = ("none", "affine", "projective")
PLANE_MODELS = ("centre", "line", "affine", "projective")
METHODS = ("spherical", "dictionary", "pca", "hybrid")
MAPS = {"ipf_x": 0, "ipf_y": 1, "ipf_z": 2, "ncc": 3, "nmi": 4, "phase": 5, "z": 6, "sweep": 7}


OVERLAP_STOP_REASONS = ("running", "component_limit", "flat_residual", "no_proposal", "unresolved_addition", "boundary", "missing_primary", "flat_target", "attempt_limit", "invalid_target", "stale_primary", "residual_screen", "replacement_limit", "stage_improvement")


class Error(RuntimeError):
    """An engine call failed; the message says which and why."""


def _load():
    global _lib, _wgpu
    if _lib is None:
        _lib, _wgpu = _n.load()
        if _lib.ze_version().decode() != __version__:
            raise Error(f"library version {_lib.ze_version().decode()} does not match the package's {__version__}")
    return _lib


def _f32(a):
    return np.ascontiguousarray(a, dtype=np.float32)


def _ptr(a, t):
    return a.ctypes.data_as(t)


class Solver:
    """One engine on one GPU device. Close it (or use it as a context manager) to free the device."""

    def __init__(self):
        lib = _load()
        self._lib = lib
        self._e = lib.ze_create(_wgpu.encode())
        if not self._e:
            buf = ctypes.create_string_buffer(512)
            n = lib.ze_create_error(buf, 512)
            raise Error(buf.raw[:n].decode() or "engine creation failed")

    def close(self):
        if getattr(self, "_e", None):
            self._lib.ze_destroy(self._e)
            self._e = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ── plumbing ──

    def _error(self):
        buf = ctypes.create_string_buffer(1024)
        n = self._lib.ze_error(self._e, buf, 1024)
        return buf.raw[:n].decode(errors="replace")

    def _check(self, rc, what):
        err = self._error()
        if rc < 0 or err:
            raise Error(f"{what}: {err or rc}")
        return rc

    @property
    def adapter(self):
        """The GPU adapter's description."""
        buf = ctypes.create_string_buffer(256)
        n = self._lib.ze_adapter(self._e, buf, 256)
        return buf.raw[:n].decode(errors="replace")

    def events(self):
        """Progress events queued since the last call, as a list of dicts."""
        out = []
        buf = ctypes.create_string_buffer(1 << 16)
        while True:
            n = self._lib.ze_events(self._e, buf, len(buf))
            if n == 0:
                break
            out += [json.loads(line) for line in buf.raw[:n].decode(errors="replace").splitlines() if line]
        return out

    def cancel(self):
        """Ask a running fit or indexing to stop at its next step."""
        self._lib.ze_cancel(self._e)

    # ── settings and geometry ──

    def configure(self, **settings):
        """Set options by name (src/settings.zig lists them all, with what they mean)."""
        if settings:
            j = json.dumps(settings).encode()
            self._check(self._lib.ze_configure(self._e, j, len(j)), "configure")
        return self

    @property
    def settings(self):
        """Every option's current value."""
        cap = 8192
        buf = ctypes.create_string_buffer(cap)
        n = self._lib.ze_settings(self._e, buf, cap)
        if n > cap:
            buf = ctypes.create_string_buffer(n)
            n = self._lib.ze_settings(self._e, buf, n)
        return json.loads(buf.raw[:n].decode())

    @property
    def has_acquisition_calibration(self):
        """Whether the current context carries acquisition calibration metadata."""
        return bool(self._lib.ze_has_acquisition_calibration(self._e))

    @property
    def geometry(self):
        """The detector geometry: a dict with pc (3), sample_tilt_deg, detector_tilt_deg, rot (3,
        rotation vector, radians, in the detector's own axes: azimuthal about its row direction,
        tilt about its column direction, twist about its normal), px_um, step_x_um, step_y_um.

        px_um is the size of one stored pattern pixel on the detector: the scan file's, or one
        set by hand, or (when neither says) the detector's width, the setting
        `detector_width_mm`, over the pattern's pixels across. With the scan's steps it says
        how far the beam moved between patterns, in pixels.

        plane_kind ("none", "affine", "projective") and plane (4 rows of 3): where the beam stood for
        each map cell once `fit_plane` has run. ``np.array(plane) @ (column, row, 1)`` is
        ``w * (PCx, PCy, PCz, 1)``, the source's place for that cell in pattern-centre
        coordinates (the matrix of Winkelmann et al. 2020 and of kikuchipy's `fit_pc`). With a
        plane, `pc` is the plane at the map's middle and the steps and the pixel size say
        nothing of where the beam stood."""
        g = _n.Geometry()
        self._lib.ze_get_geometry(self._e, ctypes.byref(g))
        return {
            "pc": list(g.pc), "sample_tilt_deg": g.sample_tilt_deg, "detector_tilt_deg": g.detector_tilt_deg,
            "rot": list(g.rot), "px_um": g.px_um, "step_x_um": g.step_x_um, "step_y_um": g.step_y_um,
            "plane_kind": PLANE_KINDS[g.plane_kind], "plane": [list(g.plane[3 * k:3 * k + 3]) for k in range(4)],
        }

    def _geometry_with(self, fields):
        """The geometry in use with the given fields changed, as the native struct."""
        g = _n.Geometry()
        self._lib.ze_get_geometry(self._e, ctypes.byref(g))
        for k, v in fields.items():
            if k in ("pc", "rot"):
                setattr(g, k, (ctypes.c_double * 3)(*[float(x) for x in v]))
            elif k == "plane":
                setattr(g, k, (ctypes.c_double * 12)(*[float(x) for x in np.asarray(v, dtype=np.float64).reshape(12)]))
            elif k == "plane_kind":
                g.plane_kind = PLANE_KINDS.index(v) if isinstance(v, str) else int(v)
            elif hasattr(g, k):
                setattr(g, k, float(v))
            else:
                raise Error(f"geometry has no field {k!r}")
        return g

    def set_geometry(self, **fields):
        """Set any of the geometry's fields, e.g. ``set_geometry(pc=(0.5, 0.2, 0.5), px_um=70)``.
        ``px_um=0`` puts the pixel size back to the scan's own, or the one its detector's width gives."""
        g = self._geometry_with(fields)
        self._lib.ze_set_geometry(self._e, ctypes.byref(g))
        return self

    def cell_under(self, cell, bandwidth=None, full=False, **fields):
        """Index one map cell and simulate it under another geometry than the one in use, which
        stays as it is: the fields given change it as for `set_geometry`, e.g.
        ``cell_under(c, pc=file_pc)`` to set two pattern centres side by side. The spherical
        correlation at `bandwidth` (the pattern-centre fit's, `fit_bandwidth`, unless given), then
        the refinement. Returns the best phase's {phase, quaternion, ncc, nmi, simulation}."""
        g = self._geometry_with(fields)
        n_ph = self._lib.ze_phase_count(self._e)
        recs = np.empty(n_ph * 8, np.float32)
        h, w = self.shape(full)
        sim = np.empty(h * w, np.float32)
        bw = int(bandwidth or self.settings["fit_bandwidth"])
        p = self._check(self._lib.ze_cell_under(self._e, int(cell), ctypes.byref(g), bw, 1 if full else 0, _ptr(recs, _n.f32p), recs.size, _ptr(sim, _n.f32p), sim.size), "cell_under")
        r = recs.reshape(n_ph, 8)[p]
        return {"phase": int(p), "quaternion": r[:4].copy(), "ncc": float(r[4]), "nmi": float(r[5]), "simulation": sim.reshape(h, w)}

    # ── scan ──

    def open(self, *paths):
        """Open a scan file, and any side files it needs after it. NORDIF's Pattern.dat needs its
        Setting.txt, which is picked up from beside it when not given; an EDAX .up1 / .up2 can take
        its scan's .ang (the map's shape, the steps, image quality and the pattern centre). The
        region of interest goes back to the whole map. A file that stores processed and
        unprocessed patterns side by side (an Oxford acquisition can) is read as the setting
        `stored_patterns` says; `scan["pattern_kinds"]` names the kinds it stores."""
        paths = [str(p) for p in paths]
        if len(paths) == 1 and paths[0].lower().endswith(".dat"):
            side = os.path.join(os.path.dirname(paths[0]), "Setting.txt")
            if os.path.isfile(side):
                paths.append(side)
        joined = "\n".join(paths).encode()
        self._check(self._lib.ze_open_scan(self._e, joined, len(joined)), "open")
        self._source_path = paths[0]
        self._opened = [os.path.abspath(p) for p in paths]
        return self

    def synthesize(self, **settings):
        """Make a toy scan from the phases loaded, in place of any scan open, and return its
        answer: a dict with quaternions (rows, cols, 4), phase (rows, cols; −1: a blank cell),
        grain (rows, cols) and geometry (the geometry it was simulated under, which is its true
        one: set it before this call, and move it afterwards to give a fit something to find).

        Keywords are settings. The microstructure, from `toy_seed`: `toy_rows` × `toy_cols`
        cells cut into `toy_grains` grains (1: a single crystal), each with a random orientation
        and phase; `toy_spread_deg` rotates every cell a little within its grain; `toy_blank` is
        the share of cells holding no crystal. The detector: patterns of `toy_height` ×
        `toy_width` pixels, `toy_contrast` of whose intensity is the simulation and the rest a
        background (flat, or a hump of `toy_background_sigma` × the width); `toy_spot`, the
        beam's spot (a disc of that diameter in cells: a cell near a boundary records every grain
        it covers, by its share); `toy_brightness_spread`, a brightness per cell. The counting: a
        Poisson draw per pixel at a mean of `toy_counts` electrons (0: none). The camera: the
        light spread by a Gaussian of `toy_psf` pixels, then `toy_bias` + `toy_gain` × light + a
        row offset of `toy_row_noise` (fresh for every row of every pattern) + read noise of
        `toy_read_noise`, rounded and clipped to `toy_bits` when set (stored as uint8 or uint16).
        All of the noise comes from `toy_noise_seed` (0: from `toy_seed`), so one microstructure
        can be recorded many times."""
        if settings:
            self.configure(**settings)
        st = self.settings
        rows, cols = st["toy_rows"], st["toy_cols"]
        n = rows * cols
        q = np.empty(4 * n, np.float32)
        ph = np.empty(n, np.int32)
        gr = np.empty(n, np.int32)
        i32p = ctypes.POINTER(ctypes.c_int32)
        self._check(self._lib.ze_synthesize(self._e, _ptr(q, _n.f32p), ph.ctypes.data_as(i32p), gr.ctypes.data_as(i32p), n), "synthesize")
        self._source_path = None
        self._opened = []
        return {"quaternions": q.reshape(rows, cols, 4), "phase": ph.reshape(rows, cols), "grain": gr.reshape(rows, cols), "geometry": self.geometry}

    def set_patterns(self, patterns):
        """Take patterns from an array: (rows, cols, h, w) or (n, h, w), uint8, uint16 or float32."""
        a = np.asarray(patterns)
        if a.ndim == 3:
            a = a[None]
        if a.ndim != 4:
            raise Error("patterns must be (rows, cols, h, w) or (n, h, w)")
        if a.dtype == np.uint8:
            pixel = 0
        elif a.dtype == np.uint16:
            pixel = 1
        else:
            a = a.astype(np.float32)
            pixel = 2
        a = np.ascontiguousarray(a)
        rows, cols, h, w = a.shape
        self._check(self._lib.ze_set_patterns(self._e, a.ctypes.data, a.nbytes, pixel, rows, cols, h, w), "set_patterns")
        self._source_path = None
        self._opened = []
        return self

    @property
    def scan(self):
        """What the scan is: map and pattern shape, pixel type, format, what metadata it carries."""
        s = _n.ScanInfo()
        self._lib.ze_scan_info(self._e, ctypes.byref(s))
        buf = ctypes.create_string_buffer(64)
        n = self._lib.ze_scan_format(self._e, buf, 64)
        fmt = buf.raw[:n].decode()
        return {
            "rows": s.rows, "cols": s.cols, "pattern_shape": (s.pat_h, s.pat_w), "dtype": ["uint8", "uint16", "float32"][s.pixel],
            "format": fmt, "has_background": bool(s.has_background), "has_pc": bool(s.has_pc), "has_px": bool(s.has_px), "geometry_frame": s.geometry_frame,
            "voltage_kv": s.voltage_kv or None, "bytes": int(s.bytes),
            "pattern_kinds": tuple(k for b, k in ((1, "processed"), (2, "unprocessed")) if s.pattern_kinds & b),
            "unprocessed": bool(s.pattern_kinds & 4),
        }

    def shape(self, full=False):
        """(height, width) of a pattern: reduced by the `binning` setting, or (`full`) as stored."""
        out = (ctypes.c_uint32 * 2)()
        self._check(self._lib.ze_pattern_shape(self._e, int(full), out), "pattern_shape")
        return int(out[0]), int(out[1])

    @property
    def pattern_shape(self):
        """(height, width) of a pattern as the search sees it: reduced by the `binning` setting."""
        return self.shape()

    def pattern(self, cell, processed=True, full=False):
        """One pattern as float32 (h, w), at the reduced size (the `binning` setting) or (`full`)
        the stored one. `processed`: True, as it is indexed (averaged with its neighbours when
        `nlpar` is on, then filtered); False, as it is stored; "averaged", averaged with its
        neighbours and not filtered (in stored levels: with `anscombe` on, by the transform's exact
        unbiased inverse); "background", not the cell's pattern but the static background
        subtracted from every pattern (an error when `static_background` subtracts none);
        "noise", not a pattern but each detector pixel's noise against the line the last
        `fit_noise` measured (1: as the line says; 0: not measured); "weights", not a pattern but
        each pixel's weight from the noise (`noise_weights`; 1 everywhere when there are none)."""
        h, w = self.shape(full)
        out = np.empty(h * w, np.float32)
        stage = {"averaged": 2, "background": 3, "noise": 4, "weights": 5}.get(processed, None) if isinstance(processed, str) else None
        if stage is None:
            stage = int(bool(processed))
        self._check(self._lib.ze_pattern(self._e, int(cell), stage, int(full), _ptr(out, _n.f32p), out.size), "pattern")
        return out.reshape(h, w)

    def nlpar_view(self):
        """What averaging with its neighbours (`nlpar`) did to the pattern `pattern` last
        returned: a dict with its `noise` as stored (standard deviation a pixel), the share of
        that noise the average keeps (`left`), the share of the average that is the pattern
        itself (`own`), and `shares`, the average's shares of the stored patterns around it
        (side × side, the pattern itself in the middle, NaN outside the map). None when the
        pattern was not averaged."""
        out = np.empty(3, np.float32)
        side = self._lib.ze_nlpar_view(self._e, _ptr(out, _n.f32p), None, 0)
        if side == 0:
            return None
        shares = np.empty(side * side, np.float32)
        self._lib.ze_nlpar_view(self._e, _ptr(out, _n.f32p), _ptr(shares, _n.f32p), shares.size)
        return {"noise": float(out[0]), "left": float(out[1]), "own": float(out[2]), "shares": shares.reshape(side, side)}

    def lattice(self, n):
        """About `n` map cells on a lattice over the whole map (every cell when it has no more):
        the cells the static background is averaged over, and a quick preview's."""
        count = self._check(self._lib.ze_lattice(self._e, int(n), None, 0), "lattice")
        out = np.empty(count, np.uint64)
        self._check(self._lib.ze_lattice(self._e, int(n), _ptr(out, _n.u64p), count), "lattice")
        return out

    @property
    def pixel_angle(self):
        """Angular width of one stored detector pixel as the master filters take it, degrees:
        the `pixel_angle_deg` setting, or the pixel at the pattern centre when that is 0."""
        return float(self._lib.ze_pixel_angle(self._e))

    def smoothing(self):
        """How the first phase's master is smoothed against aliasing, for the patterns as
        refinement compares them (settings `master_antialias`, `master_smooth`): a dict of
        k_near, k_far, the master pixels across a detector pixel's footprint nearest the
        pattern centre and farthest from it; sigma_near, sigma_far, the Gaussian's sigma each
        reads there (master pixels: the k × k box's spread less a master pixel's own, with the
        extra smoothing); levels, how many smoothings a factor √2 apart the master is kept at
        (each pixel reads the nearest); side, the master's. None without a scan or a phase."""
        r = _n.Smoothing()
        if self._check(self._lib.ze_smoothing(self._e, ctypes.byref(r)), "smoothing") == 1:
            return None
        return {"k_near": r.k_near, "k_far": r.k_far, "sigma_near": r.sigma_near, "sigma_far": r.sigma_far,
                "levels": r.levels, "side": r.side, "steps": (r.lo, r.hi, r.stride)}

    def pattern_stats(self, cells=None):
        """(mean, standard deviation) of the stored patterns of the given map cells (all of them
        by default, shaped (rows, cols)): maps of either show the microstructure before indexing."""
        s = self.scan
        whole = cells is None
        c = np.arange(s["rows"] * s["cols"], dtype=np.uint64) if whole else np.ascontiguousarray(cells, dtype=np.uint64).reshape(-1)
        out = np.empty(2 * len(c), np.float32)
        step = 4096
        for i in range(0, len(c), step):
            part = np.ascontiguousarray(c[i:i + step])
            o = out[2 * i:2 * (i + len(part))]
            self._check(self._lib.ze_pattern_stats(self._e, _ptr(part, _n.u64p), len(part), _ptr(o, _n.f32p), o.size), "pattern_stats")
        mean, std = out[0::2], out[1::2]
        return (mean.reshape(s["rows"], s["cols"]), std.reshape(s["rows"], s["cols"])) if whole else (mean, std)

    def stored_overview(self):
        """Stored acquisition quality map, or None; never computes pattern statistics."""
        n = self._check(self._lib.ze_scan_overview(self._e, None, 0), "stored_overview")
        if not n:
            return None
        values = np.empty(n, dtype=np.float32)
        self._check(self._lib.ze_scan_overview(self._e, _ptr(values, _n.f32p), n), "stored_overview")
        kind = self._lib.ze_scan_overview_kind(self._e)
        label = {1: "Band contrast", 2: "Image quality", 3: "Radon quality", 4: "Pattern quality"}[kind]
        info = self.scan
        return {"kind": kind, "label": label, "values": values.reshape(info["rows"], info["cols"])}

    # ── phases ──

    def add_phase(self, path):
        """Add a candidate phase from a master pattern (ebsdsim .npz or EMsoft .h5); returns its index."""
        p = str(path).encode()
        return self._check(self._lib.ze_add_phase(self._e, p, len(p)), "add_phase")

    def clear_phases(self):
        self._lib.ze_clear_phases(self._e)

    @property
    def phases(self):
        """The candidate phases, each a dict."""
        out = []
        for i in range(self._lib.ze_phase_count(self._e)):
            p = _n.PhaseInfo()
            self._check(self._lib.ze_phase_info(self._e, i, ctypes.byref(p)), "phase_info")
            out.append({
                "name": p.name.decode(errors="replace"), "side": p.side, "point_group": p.point_group, "space_group": p.space_group,
                "laue": LAUE.get(p.laue, "?"), "voltage_kv": p.voltage_kv,
                "n_fold": p.n_fold, "mirror": bool(p.mirror), "inversion": bool(p.inversion),
            })
        return out

    def master(self, phase=0):
        """The phase's master pattern as the search compares patterns with it (smoothed, and
        filtered as the patterns are): (2, side, side), north then south."""
        side = self.phases[phase]["side"]
        out = np.empty(2 * side * side, np.float32)
        self._check(self._lib.ze_master_image(self._e, phase, _ptr(out, _n.f32p), out.size), "master")
        return out.reshape(2, side, side)

    def simulate(self, quaternions, cells=None, phase=0, full=False):
        """Simulated patterns (n, h, w) of a phase at the given orientations, each as the map cell
        `cells[k]` would record it (the map's reference cell, its centre, by default), at the
        reduced size or (`full`) the stored one."""
        q = _f32(quaternions).reshape(-1, 4)
        n = len(q)
        if cells is None:
            s = self.scan
            cells = np.full(n, (s["rows"] // 2) * s["cols"] + s["cols"] // 2 if s["rows"] else 0)
        c = np.ascontiguousarray(cells, dtype=np.uint64).reshape(-1)
        h, w = self.shape(full)
        out = np.empty(n * h * w, np.float32)
        self._check(self._lib.ze_simulate(self._e, phase, _ptr(c, _n.u64p), _ptr(q, _n.f32p), n, int(full), _ptr(out, _n.f32p), out.size), "simulate")
        return out.reshape(n, h, w)

    # ── fits ──

    def fit_pc(self):
        """Fit the pattern centre by the voting search (settings fit_grid, pc_*). The geometry takes
        the result; returns a dict with pc, start, score, start_score, n_patterns, n_candidates, at_border."""
        r = _n.PcResult()
        self._check(self._lib.ze_fit_pc(self._e, ctypes.byref(r)), "fit_pc")
        return {
            "pc": list(r.pc), "start": list(r.start), "score": r.score, "start_score": r.start_score,
            "n_patterns": r.n_patterns, "n_candidates": r.n_candidates, "levels": r.levels, "at_border": bool(r.at_border),
        }

    @staticmethod
    def _noise_dict(r, curve):
        return {
            "a": r.a, "b": r.b, "row_sd": r.row_sd, "col_sd": r.col_sd, "row_excess": r.row_excess, "col_excess": r.col_excess,
            "corr_x": r.corr_x, "corr_y": r.corr_y, "range": (r.lo, r.hi), "quads": r.quads, "used": r.used,
            "curve": curve.reshape(-1, 3),
        }

    def fit_noise(self):
        """Measure the detector's noise from the scan: quads of patterns, three side by side along a
        map row and the middle's neighbour in the next row (settings `noise_quads`, on a lattice
        over the map), the more alike half, every stored pixel; and, once the scan is indexed
        with more than one phase, each phase's from quads of four cells indexed as it. The line
        variance = a × mean + b (stored levels) is what the generalized Anscombe transform
        (`anscombe`) works with while the settings `noise_a` and `noise_b` are 0 (the transform
        fits it on first need). Returns `noise()`."""
        r = _n.NoiseReport()
        self._check(self._lib.ze_fit_noise(self._e, ctypes.byref(r)), "fit_noise")
        return self.noise()

    def noise(self):
        """The detector's noise as last fitted (None before a fit): a dict of a, b; row_sd and
        col_sd, the offset each row (column) of a pattern shares beyond what its pixels' noise
        gives; row_excess, col_excess, how many times more the rows' (columns') means vary than
        independent pixels would make them; corr_x, corr_y, the noise's correlation with the next
        pixel along a row (column); range, the means the line was fitted over; quads, used;
        curve (bins, 3): mean, variance, pixels per bin; phases, a list of the same for each
        phase measured on its own cells (with its index, "phase"). pattern(cell, "noise")
        gives each detector pixel's noise against the scan's line."""
        r = _n.NoiseReport()
        if self._check(self._lib.ze_noise_report(self._e, ctypes.byref(r)), "noise") == 1:
            return None
        n = self._lib.ze_noise_curve(self._e, None, 0)
        curve = np.empty(n, np.float32)
        self._lib.ze_noise_curve(self._e, _ptr(curve, _n.f32p), n)
        out = self._noise_dict(r, curve)
        out["phases"] = []
        for i in range(self._lib.ze_noise_phase_count(self._e)):
            rp = _n.NoiseReport()
            c = np.empty(n, np.float32)
            p = self._lib.ze_noise_phase(self._e, i, ctypes.byref(rp), _ptr(c, _n.f32p), n)
            out["phases"].append({"phase": int(p), **self._noise_dict(rp, c)})
        return out

    def background_stats(self):
        """The static background as averaged (static_background "average"; None otherwise): a
        dict of taken, the patterns averaged (of cells, the map's); error_ratio, the average's own
        noise against one pattern's (from the noise model; 0 without one); range, its levels;
        curve (bins, 3): per bin of its levels, the mean level, the patterns' variance about the
        average there (signal and noise), and the pixels."""
        r = _n.BackgroundStats()
        curve = np.empty(96, np.float32)
        if self._check(self._lib.ze_background_stats(self._e, ctypes.byref(r), _ptr(curve, _n.f32p), curve.size), "background_stats") == 1:
            return None
        return {"taken": r.taken, "cells": r.cells, "error_ratio": r.error_ratio, "range": (r.lo, r.hi), "curve": curve[:3 * r.bins].reshape(-1, 3)}

    def pc_scores(self):
        """The last search level's votes: (scores[nz, ny, nx], pcx values, pcy values, pcz values)."""
        shape = (ctypes.c_uint32 * 3)()
        n = self._lib.ze_pc_scores(self._e, shape, None, 0, None, 0)
        nz, ny, nx = (int(v) for v in shape)
        axes = np.empty(nx + ny + nz, np.float64)
        scores = np.empty(max(n, 0), np.float32)
        self._lib.ze_pc_scores(self._e, shape, _ptr(axes, _n.f64p), axes.size, _ptr(scores, _n.f32p), scores.size)
        return scores.reshape(nz, ny, nx), axes[:nx], axes[nx:nx + ny], axes[nx + ny:]

    def pc_levels(self):
        """Every grid the last pattern-centre search scored, in order: a list of dicts with
        scores[nz, ny, nx] (the fit patterns' mean score per candidate), the candidates' x, y, z,
        the winner (ix, iy, iz: the candidate nearest the grid's choice), walked (the grid then
        moved onto a winner at its border), per fit pattern the candidate it scored highest
        under (pattern_best, rows of (ix, iy, iz)), its score there (pattern_ncc) and its score
        under every candidate (pattern_scores[n, nz, ny, nx]); and, when ballots decided
        (`pc_vote`), their density[nz, ny, nx], the choice in candidate steps (peak: x, y, z),
        and how many ballots were cast and how many lay near the choice (ballots, inliers)."""
        out = []
        for i in range(self._lib.ze_pc_level_count(self._e)):
            shape = (ctypes.c_uint32 * 3)()
            info = (ctypes.c_uint32 * 2)()
            n = self._lib.ze_pc_level(self._e, i, shape, info, None, 0, None, 0, None, None, 0)
            nz, ny, nx = (int(v) for v in shape)
            axes = np.empty(nx + ny + nz, np.float64)
            scores = np.empty(n, np.float32)
            per = np.empty(self._lib.ze_pc_level_scores(self._e, i, None, 0), np.float32)
            n_pat = per.size // n
            best = np.empty(n_pat, np.uint32)
            ncc = np.empty(n_pat, np.float32)
            self._lib.ze_pc_level(self._e, i, shape, info, _ptr(axes, _n.f64p), axes.size, _ptr(scores, _n.f32p), n, _ptr(best, _n.u32p), _ptr(ncc, _n.f32p), n_pat)

            def split(c):
                return np.stack([c % nx, (c // nx) % ny, c // (nx * ny)], -1)

            self._lib.ze_pc_level_scores(self._e, i, _ptr(per, _n.f32p), per.size)
            out.append({"scores": scores.reshape(nz, ny, nx), "x": axes[:nx], "y": axes[nx:nx + ny], "z": axes[nx + ny:],
                        "pattern_scores": per.reshape(-1, nz, ny, nx),
                        **self._pc_ballots(i, (nz, ny, nx)),
                        "winner": tuple(int(v) for v in split(np.array(int(info[0])))), "walked": bool(info[1]),
                        "pattern_best": split(best.astype(np.int64)), "pattern_ncc": ncc})
        return out

    def _pc_ballots(self, i, shape):
        info = np.empty(5, np.float64)
        n = self._lib.ze_pc_level_ballots(self._e, i, None, 0, _ptr(info, _n.f64p))
        den = np.empty(n, np.float32)
        self._lib.ze_pc_level_ballots(self._e, i, _ptr(den, _n.f32p), n, _ptr(info, _n.f64p))
        return {"density": den.reshape(shape) if n else None, "peak": tuple(float(v) for v in info[:3]), "ballots": int(info[3]), "inliers": int(info[4])}

    def fit_plane(self):
        """Fit the plane of source points: where the beam stood for every map cell, as the
        detector sees it (Winkelmann, Nolze, Cios, Tokarski and Bała, Materials 13 (2020) 2816;
        kikuchipy's `EBSDDetector.fit_pc`).

        Each fit pattern (every `plane_stride`-th cell each way, at most `plane_patterns_max`)
        is first fitted by itself: its orientation and the place of its own source against
        the detector, six unknowns a pattern, from the geometry as it stands (a source may
        move `plane_trust` pattern heights). Then the transformation of the scan's indices
        that passes through those points is fitted by least squares: `plane_kind` "affine"
        (nine numbers) or "projective" (eleven, its two slopes held near zero unless the
        points tell them). `plane_weights` "information" weighs each
        point by how sharply its own pattern tells it, which is what lets thousands of small
        patterns stand in for a few large calibration patterns; "equal" weighs them alike, as
        kikuchipy does. Points further than `plane_outlier` robust standard deviations from
        the plane are left out and the plane fitted again.

        Nothing is asked of the scan's steps, the detector's pixel size or the tilts. The
        geometry takes the plane (`geometry["plane"]`), and indexing then puts every pattern's
        source where the plane says. `plane_frame` "nominal" leaves the sample frame the
        orientations are in where it was; "follow" takes it from the plane (its normal the
        plane's, its x along the scan's rows). `fit_pc` and a pattern centre set by hand go
        back to one pattern centre and the scan's steps.

        Returns a dict: plane (4 × 3), kind, frame, pc (the source at the map's middle), start_pc
        (the pattern centre the fit began from), rot
        (the geometry's detector rotation now), n_patterns, n_used, rmsd (of the used points about the
        plane: PCx, PCy, PCz), ncc and start_ncc (the fit patterns' mean score, each at its
        own best, and before), iterations, and `said`: what the plane says of the geometry,
        each with its standard error (`*_se`, from leaving out one block of the map at a
        time): rot (the sample's frame against the nominal one: azimuthal, tilt, and the scan
        rotation; radians), sample_tilt_deg (the sample tilt that tilt makes),
        step (the beam's travel for a row and for a column, as a factor on what the steps and
        the pixel size say; 0 when either is unknown), skew (the scan's directions off a right angle, radians)."""
        r = _n.PlaneResult()
        self._check(self._lib.ze_fit_plane(self._e, ctypes.byref(r)), "fit_plane")
        return self._plane_result(r)

    def fit_geometry(self):
        """The automatic fit, from the geometry as it was given (by the scan or by
        `set_geometry`; what earlier fits left is not used, so the same scan and settings give
        the same fit): the vote for the pattern centre (`fit_pc`), then the fit patterns' own
        source points from there, and of the ways they may move over the scan the simplest the
        map supports: one centre (with the scan's steps), a tilt line (PCx the same
        everywhere, PCy and PCz along the rows) or the plane (`plane_kind`). Each is asked where
        a block of the map stands from the others; `models` gives each one's error so (`cv`,
        and `cv_se`, the standard error of its difference from the best), `model` the one taken.
        Otherwise the dict `fit_plane` returns; its start_pc is the vote's pattern centre."""
        r = _n.PlaneResult()
        self._check(self._lib.ze_fit_auto(self._e, ctypes.byref(r)), "fit_geometry")
        return self._plane_result(r)

    def _plane_result(self, r):
        inferred_tilt = not self.has_acquisition_calibration
        return {
            "plane": np.array(r.plane, dtype=np.float64).reshape(4, 3), "kind": PLANE_KINDS[r.kind], "frame": ("nominal", "follow")[r.frame],
            "model": PLANE_MODELS[r.model], "method": ("joint", "points")[r.method],
            "models": {m: {"cv": r.cv[i], "cv_se": r.cv_se[i]} for i, m in enumerate(PLANE_MODELS) if r.compared and r.cv[i] > 0},
            "pc": list(r.pc), "pc_se": list(r.pc_se), "start_pc": list(r.start_pc), "rot": list(r.rot),
            "n_patterns": r.n_patterns, "n_used": r.n_used, "rmsd": list(r.rmsd), "ncc": r.ncc, "start_ncc": r.start_ncc, "iterations": r.iterations,
            "said": {
                "rot": list(r.said_rot), "rot_se": list(r.said_rot_se),
                **({"sample_tilt_deg": self.geometry["sample_tilt_deg"] - float(np.degrees(r.said_rot[1])), "sample_tilt_se_deg": float(np.degrees(r.said_rot_se[1]))} if inferred_tilt else {}),
                "step": list(r.step), "step_se": list(r.step_se), "skew": r.skew, "skew_se": r.skew_se, "blocks": r.blocks,
            },
        }

    def plane_points(self):
        """The source points the last `fit_plane` measured, a fit pattern each: a dict of
        arrays: cells, pc (n × 3: where each pattern's own fit put its source, in
        pattern-centre coordinates), fit (n × 3: where the plane has it), ncc, used (whether
        it took part in the plane's fit)."""
        n = self._lib.ze_plane_points(self._e, None, 0)
        buf = (_n.PlanePoint * max(n, 1))()
        self._lib.ze_plane_points(self._e, buf, n)
        a = np.frombuffer(buf, dtype=np.dtype([("cell", "<u8"), ("pc", "<f8", 3), ("fit", "<f8", 3), ("ncc", "<f8"), ("used", "<u4"), ("pad", "<u4")]))[:n]
        return {"cells": a["cell"].copy(), "pc": a["pc"].copy(), "fit": a["fit"].copy(), "ncc": a["ncc"].copy(), "used": a["used"].astype(bool)}

    # ── master patterns simulated (src/simulate.zig) ──

    def set_crystal(self, crystal):
        """Set the crystal to simulate a master pattern for: a CIF (its path, or its text as
        bytes), which the engine reads into its International Tables standard setting (refusing,
        with the reason, a file that disagrees with itself); or a dict already in that setting,
        {"space_group": n, "cell": (a, b, c, α, β, γ) in Å and degrees, "sites": [{"symbol":
        "Ni" or "z": 28, "xyz": (x, y, z), "occupancy": 1, "b_iso": Å²}, …]}. Returns the
        crystal as the engine has it (see `crystal`)."""
        if isinstance(crystal, dict):
            text = json.dumps(crystal).encode()
            self._check(self._lib.ze_sim_set_crystal(self._e, text, len(text)), "set_crystal")
        else:
            if isinstance(crystal, (bytes, bytearray)):
                text = bytes(crystal)
            else:
                with open(crystal, "rb") as f:
                    text = f.read()
            self._check(self._lib.ze_sim_read_cif(self._e, text, len(text)), "set_crystal")
        return self.crystal()

    def edit_crystal(self, cell=None, sites=None):
        """Change the crystal set: `cell`, (a, b, c, α, β, γ) in Å and degrees (what the
        crystal family ties follows the free parameters: b = a for a hexagonal crystal, and so
        on); `sites`, one dict a site in order, each with its "occupancy" and "b_iso" (Å²; the
        Debye-Waller factor), either left out to keep it. How the crystal was read is kept.
        Returns the crystal as the engine has it (see `crystal`)."""
        edit = {}
        if cell is not None:
            edit["cell"] = [float(v) for v in cell]
        if sites is not None:
            edit["sites"] = [{k: float(v) for k, v in s.items() if k in ("occupancy", "b_iso")} for s in sites]
        text = json.dumps(edit).encode()
        self._check(self._lib.ze_sim_edit_crystal(self._e, text, len(text)), "edit_crystal")
        return self.crystal()

    def crystal(self):
        """The crystal set: space_group, name (its short H-M symbol), point_group (as the
        master is folded by), centring, centrosymmetric, cell (Å, degrees) and which of its
        parameters are free (`free`, six booleans), volume_nm3, density
        (g/cm³), average_z and average_a (the energy model's inputs), sites (symbol, z, xyz in
        the asymmetric unit, occupancy, b_iso in Å², multiplicity), and reading (from a CIF:
        where the symmetry came from, the setting applied, and what the file declared; else
        None)."""
        n = self._lib.ze_sim_crystal(self._e, None, 0)
        self._check(-1 if n < 0 else 0, "crystal")
        buf = (ctypes.c_ubyte * n)()
        self._lib.ze_sim_crystal(self._e, ctypes.cast(buf, ctypes.c_void_p), n)
        return json.loads(bytes(buf))

    def simulate_master(self):
        """Simulate the crystal's master pattern under the settings sim_* (the energy model's
        bins, each direction of the fundamental sector solved on the GPU). The engine keeps it: `simulated_master`, `add_simulated_phase` and
        `save_simulation` use it. Returns a dict: n_k (directions), n_sites, n_g (reflections),
        n_bins and n_bins_run (energy bins given and solved), max_beams and max_weak (the most
        beams a direction solved, and followed as weak beams), overflow (directions with more strong
        beams than one can solve, 512, whose others were followed as weak beams), failed
        (directions whose solve failed), stopped (on sim_stop), halfw, rank, last_change."""
        r = _n.SimSummary()
        self._check(self._lib.ze_sim_run(self._e, ctypes.byref(r)), "simulate_master")
        return {k: (bool(getattr(r, k)) if k == "stopped" else getattr(r, k)) for k, _ in r._fields_}

    def simulated_master(self):
        """The last simulation's master: (2, side, side) Lambert sheets, north then south,
        normalized to zero mean and unit variance."""
        side = self._lib.ze_sim_sheets(self._e, None, 0)
        self._check(side if side < 0 else 0, "simulated_master")
        out = np.empty(2 * side * side, np.float32)
        self._lib.ze_sim_sheets(self._e, _ptr(out, _n.f32p), out.size)
        return out.reshape(2, side, side)

    def add_simulated_phase(self, name="simulated"):
        """Add the last simulation as a candidate phase; returns its index."""
        b = name.encode()
        i = self._lib.ze_sim_add_phase(self._e, b, len(b))
        self._check(i if i < 0 else 0, "add_simulated_phase")
        return i

    def save_simulation(self, path):
        """Write the last simulation as an .npz in ebsdsim's layout (which ebsdsim and this
        engine both read). Returns the path."""
        n = self._lib.ze_sim_npz(self._e, None, 0)
        self._check(-1 if n < 0 else 0, "save_simulation")
        buf = (ctypes.c_ubyte * n)()
        self._lib.ze_sim_npz(self._e, ctypes.cast(buf, ctypes.c_void_p), n)
        with open(path, "wb") as f:
            f.write(bytes(buf))
        return path

    def fit_patterns(self):
        """The patterns of the last fit: (cells, phases, quaternions (n, 4), ncc)."""
        n = self._lib.ze_fit_patterns(self._e, None, None, None, None, 0)
        cells = np.empty(n, np.uint64)
        phases = np.empty(n, np.int32)
        quats = np.empty(4 * n, np.float32)
        ncc = np.empty(n, np.float32)
        self._lib.ze_fit_patterns(self._e, _ptr(cells, _n.u64p), _ptr(phases, _n.i32p), _ptr(quats, _n.f32p), _ptr(ncc, _n.f32p), n)
        return cells, phases, quats.reshape(n, 4), ncc

    # ── indexing ──

    def index_cells(self, cells, method=None, bandwidth=None, dict_grid=None):
        """Index the given map cells without storing anything: a dict of arrays shaped
        (phases, n[, 4]): quaternions, ncc, nmi, step (the rotation of the last refinement step
        that improved the match, radians: small once the refinement has settled) and z (how far
        the NMI stands above chance, in chance's standard deviations). The search is the
        settings' (`method`, `bandwidth`, `dict_grid`) unless given here."""
        c = np.ascontiguousarray(cells, dtype=np.uint64).reshape(-1)
        n_ph = self._lib.ze_phase_count(self._e)
        out = np.empty(n_ph * len(c) * 8, np.float32)
        if method is None and bandwidth is None and dict_grid is None:
            self._check(self._lib.ze_index_cells(self._e, _ptr(c, _n.u64p), len(c), _ptr(out, _n.f32p), out.size), "index_cells")
        else:
            st = self.settings
            m = METHODS.index(method if method is not None else st["method"])
            self._check(self._lib.ze_index_cells_by(self._e, _ptr(c, _n.u64p), len(c), m, int(bandwidth or st["bandwidth"]), int(dict_grid or st["dict_grid"]),
                                                    _ptr(out, _n.f32p), out.size), "index_cells")
        r = out.reshape(n_ph, len(c), 8)
        return {"quaternions": r[..., :4].copy(), "ncc": r[..., 4].copy(), "nmi": r[..., 5].copy(), "step": r[..., 6].copy(), "z": r[..., 7].copy()}

    @staticmethod
    def _overlap_diagnostics(states, amplitudes):
        """Describe the numerical candidate fit; no physical acceptance is assessed."""
        n, k = amplitudes.shape
        raw = np.ctypeslib.as_array(ctypes.cast(states, _n.f32p), shape=(n * 16,)).reshape(n, 16).copy()
        flags = raw[:, 3].astype(np.uint32)
        sums = amplitudes.sum(axis=1, keepdims=True)
        fractions = np.divide(amplitudes, sums, out=np.full_like(amplitudes, np.nan), where=sums > 1e-12)
        # Full normalized Gram conditioning uses the exact K2 ratio and native
        # bounded symmetric Jacobi for K3/4, with fail-closed assessment flags.
        fractions[(flags & 1) != 0] = np.nan
        conditioning_assessed = ((flags & (2|4)) == 0) & np.isfinite(raw[:,13])
        unresolved = (flags & 8) != 0
        skipped = (flags & 16) != 0
        status = np.where(unresolved, "numerically_unresolved",
                          np.where((flags & 2) != 0, "flat_target",
                                   np.where(skipped, "unresolved_candidate_skipped",
                                            np.where((flags & 4) != 0, "conditioning_unassessed",
                                                     np.where((flags & 1) != 0, "ill_conditioned", "solved")))))
        return {"amplitudes": amplitudes, "prepared_fractions": fractions,
                "sse": raw[:, 0], "initial_sse": raw[:, 1],
                "residual_norm": np.sqrt(np.maximum(raw[:, 0], 0)),
                "mixture_ncc": np.sqrt(np.clip(1 - np.divide(raw[:, 0], raw[:, 1], out=np.full(n,np.nan,np.float32), where=np.isfinite(raw[:,1]) & (raw[:,1]>1e-12) & np.any(amplitudes>0,axis=1)), 0, 1)),
                "single_sse": raw[:, 8:8 + k], "best_single_sse": raw[:, 14],
                "improvement_over_best_single": np.maximum(raw[:, 14] - raw[:, 0], 0),
                "component_correlation": raw[:, 12],
                "relative_gram_condition": np.where(conditioning_assessed, raw[:, 13], np.nan).astype(np.float32),
                "conditioning_assessed": conditioning_assessed,
                "residual_flat": raw[:, 0] <= 1e-8 * np.maximum(raw[:, 1], 1e-30),
                "solve_status": status,
                "objective_valid": ~unresolved,
                "attribution_unresolved": unresolved,
                "unresolved_candidate_skipped": skipped,
                "design_rank_reliable": ~unresolved & ((flags & 2) == 0),
                "flags": flags, "conditioned": (flags & 1) != 0, "flat": (flags & 2) != 0,
                "assessment": "unassessed_candidates", "model": "fixed_prepared_projection_nnls",
                "domain": "zero_mean_unit_norm_prepared_pattern",
                "physical_fractions": False, "blur_gain_parity": False}

    def overlap_cells(self, cells, max_components=2, primary="search", blur_gain=False, gain_domain="contrast", keep_n=1, polish=False, min_residual_ncc=None, polish_radius_deg=1.0, min_stage_improvement=None, refit_blur_gain_after_polish=False, residual_method=None):
        """Discover one through four candidate components with the configured search and
        GPU joint nonnegative projection fitting. residual_method can override the
        search for residuals. Hybrid and Dictionary PCA return one candidate per phase.

        Arrays are cell-major, with a component axis (n, K[, 4]). Amplitudes and
        fractions describe the fixed, once-prepared pattern domain; they are not
        physical phase fractions or the legacy GUI blur/gain objective. Correlated
        templates (|rho| >= .995) retain identities but have NaN fractions. Proposal
        NCC/NMI are search diagnostics; chance-z is deliberately absent. Results are
        unassessed candidates, including for singleton/noise inputs. Stored primary
        results and original acquisition patterns are preserved.

        V4 defaults to gain_domain='contrast': blur the full baked reference,
        center it over the mask, apply shared spatial gain, then masked-center and
        normalize for KKT-checked NNLS. blur_gain=False evaluates identity theta
        through the same contrast transform and NNLS solver. component_norms undo numerical column normalization when forming
        contrast_basis_weights, relative to the globally standardized baked-master
        basis; these are not calibrated raw-intensity or physical volume fractions.
        gain_domain='source_dc' explicitly selects legacy V3. Frozen inspection
        follows fit_model, preserving legacy results. No target or residual receives
        another background filter.

        polish=True refines each retained pose by detector Gauss–Newton on
        the signed experimental pattern minus the other fitted contributions.
        Geometry, amplitudes and blur/gain stay fixed until all poses have been
        refined. In multi-component runs, singletons keep their discovered pose.
        min_residual_ncc optionally screens EACH refined
        residual proposal before fitting; it is separate from display filtering and
        is not a calibrated confidence threshold. Rejected proposals are retained
        in profile_events. Both controls are off by default, preserving V4/V5.

        Weights are refitted at the final orientations. To refit shared blur/gain
        against the isolated component targets, enable refit_blur_gain_after_polish
        together with polish and blur_gain. The endpoint refit holds poses fixed.

        All stages must use the same resolution. Set binning=1 for stored pixels
        or full_resolution='none' for reduced pixels. Residuals stay signed and bypass all nonlinear
        preprocessing. Start with small batches: the GPU moment solver is provisional.
        """
        profile = bool(polish) or min_residual_ncc is not None
        if not isinstance(polish, (bool, np.bool_)):
            raise ValueError("polish must be a boolean")
        if not isinstance(refit_blur_gain_after_polish, (bool, np.bool_)) or (refit_blur_gain_after_polish and not (polish and blur_gain)):
            raise ValueError("Refitting blur/gain after polishing requires both polishing and blur/gain fitting")
        if isinstance(polish_radius_deg, (bool, np.bool_)) or not np.isfinite(polish_radius_deg) or not 0 < polish_radius_deg <= 5:
            raise ValueError("polish_radius_deg must be finite, greater than zero and at most 5 degrees")
        if min_residual_ncc is not None and (isinstance(min_residual_ncc, (bool, np.bool_)) or not np.isfinite(min_residual_ncc) or not -1 <= min_residual_ncc <= 1):
            raise ValueError("min_residual_ncc must be None or finite in [-1, 1]")
        staged = min_stage_improvement is not None
        if staged:
            if min_residual_ncc is None:
                raise ValueError("stage improvement requires residual NCC screening")
            if isinstance(max_components, (bool, np.bool_)) or max_components not in (2, 3, 4):
                raise ValueError("stage improvement requires two to four components")
            try:
                stage_requested = list(min_stage_improvement)
            except TypeError:
                raise ValueError("min_stage_improvement must be a three-element sequence") from None
            numerical = (int, float, np.integer, np.floating)
            if len(stage_requested) != 3 or any(
                (v is not None) if i >= max_components - 1 else
                (isinstance(v, (bool, np.bool_)) or not isinstance(v, numerical) or not np.isfinite(v) or not 0 <= v <= 1)
                for i, v in enumerate(stage_requested)
            ):
                raise ValueError("enter a ΔSSE minimum in [0, 1] for each requested addition, with None for unused stages")
            stage_requested = [None if v is None else float(v) for v in stage_requested]
            stage_minimum = [None if v is None else float(np.float32(v)) for v in stage_requested]
            if not hasattr(self._lib, "ze_overlap_stage_gate_version") or self._lib.ze_overlap_stage_gate_version() != 1:
                raise Error("stage improvement requires a current native overlap library")
        requested_min_residual_ncc = min_residual_ncc
        if min_residual_ncc is not None:
            min_residual_ncc = float(np.float32(min_residual_ncc))
        polish_radius_deg = float(np.float32(polish_radius_deg))
        if profile:
            if gain_domain != "contrast":
                raise ValueError("overlap profiling requires gain_domain='contrast'")
            if not all(hasattr(self._lib, name) for name in ("ze_overlap_cells_v6", "ze_overlap_profile_version", "ze_overlap_profile_trace_capacity")):
                raise Error("overlap profiling requires native V6 support; load a current library")
            profile_version = int(self._lib.ze_overlap_profile_version())
            if profile_version not in (1, 2, 3):
                raise Error("unsupported overlap profile version")
            if polish and blur_gain and profile_version < 2:
                raise Error("Polishing with blur/gain requires an updated native library")
            selection_version = int(self._lib.ze_overlap_profile_selection_version()) if hasattr(self._lib, "ze_overlap_profile_selection_version") else 1
            if selection_version not in (1, 2):
                raise Error("unsupported overlap selection version")
            event_flag_mask = 4095 if staged else 1023 if selection_version == 2 else 255
        if isinstance(keep_n, bool) or not isinstance(keep_n, (int, np.integer)) or not 1 <= keep_n <= 8:
            raise ValueError("keep_n must be an integer from 1 through 8")
        if residual_method is not None and residual_method not in METHODS:
            raise ValueError("unknown residual_method")
        method = self.settings["method"]
        if residual_method is not None and max_components > 1:
            method = residual_method
        if keep_n > 1 and max_components > 1:
            if gain_domain != "contrast":
                raise ValueError("keep_n > 1 requires gain_domain='contrast'")
            if method in ("hybrid", "pca"):
                raise ValueError("Hybrid and Dictionary PCA residuals support one search candidate per phase")
            if not hasattr(self._lib, "ze_overlap_cells_v5"):
                raise Error("keep_n > 1 requires native V5 overlap support; load a current library")
        if gain_domain not in ("contrast","source_dc"):
            raise ValueError("gain_domain must be 'contrast' or 'source_dc'")
        contrast=gain_domain=="contrast"
        if contrast and not hasattr(self._lib,"ze_overlap_cells_v4"):
            raise Error("contrast gain requires native V4 overlap support; load a current library or explicitly use gain_domain='source_dc'")
        if isinstance(max_components, bool) or max_components not in (1, 2, 3, 4):
            raise ValueError("max_components must be 1 through 4")
        if primary not in ("search","stored"):
            raise ValueError("primary must be 'search' or 'stored'")
        source = np.asarray(cells)
        if source.size and (not np.issubdtype(source.dtype, np.integer) or np.any(source < 0)):
            raise ValueError("cells must be nonnegative integer map-cell IDs")
        c = np.ascontiguousarray(source, dtype=np.uint64).reshape(-1)
        n, k = len(c), int(max_components)
        components = (_n.OverlapComponent * (n * k))()
        states = (_n.OverlapState * n)()
        progress = (_n.OverlapProgress * n)()
        theta=np.empty((n,7),np.float32)
        norms=np.empty((n,k),np.float32)
        winner_ranks=np.full((n,k),-1,np.int32)
        trajectory_version = int(self._lib.ze_overlap_trajectory_version()) if keep_n > 1 and k >= 3 and hasattr(self._lib, "ze_overlap_trajectory_version") else 0
        if trajectory_version not in (0, 1):
            raise Error(f"unsupported overlap trajectory version {trajectory_version}")
        source_q = np.zeros((n,k,4),np.float32)
        profile_events = []
        set_method = getattr(self._lib, "ze_overlap_set_next_method", None)
        if residual_method is not None and set_method is None:
            raise Error("residual method selection requires a current native overlap library")
        try:
            if set_method is not None:
                override = METHODS.index(residual_method) + 1 if residual_method is not None and k > 1 else 0
                self._check(set_method(self._e, override), "overlap method")
            if profile:
                capacity = int(self._lib.ze_overlap_profile_trace_capacity(self._e,n,k,int(keep_n)))
                if n and capacity <= 0:
                    raise Error("invalid V6 overlap trace capacity")
                events = (_n.OverlapProfileEvent * capacity)()
                count = _n.SZ()
                options = _n.OverlapProfileOptions(16, int(polish) | (2 if min_residual_ncc is not None else 0) | (4 if selection_version == 2 else 0) | (8 if refit_blur_gain_after_polish else 0), float(polish_radius_deg), float(min_residual_ncc or 0))
                if staged:
                    options.size = ctypes.sizeof(_n.OverlapStageOptions)
                    stage_options = _n.OverlapStageOptions(options, (ctypes.c_float * 3)(*(v or 0 for v in stage_minimum)))
                    options_pointer = ctypes.cast(ctypes.byref(stage_options), ctypes.POINTER(_n.OverlapProfileOptions))
                else:
                    options_pointer = ctypes.byref(options)
                self._check(self._lib.ze_overlap_cells_v6(self._e,_ptr(c,_n.u64p),n,k,int(primary=="stored"),int(blur_gain),int(keep_n),components,n*k,states,n,progress,n,_ptr(theta,_n.f32p),n,_ptr(norms,_n.f32p),n*k,_ptr(winner_ranks,_n.i32p),n*k,options_pointer,_ptr(source_q,_n.f32p),n*k,events,capacity,ctypes.byref(count)),"overlap_cells_v6")
                if count.value > capacity:
                    raise Error("V6 overlap trace exceeds allocated capacity")
                for event in events[:count.value]:
                    if event.cell_index >= n or event.branch not in (0,1) or event.flags & ~event_flag_mask:
                        raise Error("invalid V6 overlap event")
                    row = {name: list(event.source_q) if name == "source_q" else getattr(event,name) for name,_ in _n.OverlapProfileEvent._fields_}
                    row["cell"] = int(c[event.cell_index])
                    profile_events.append(row)
            elif contrast and keep_n > 1 and k > 1:
                self._check(self._lib.ze_overlap_cells_v5(self._e,_ptr(c,_n.u64p),n,k,int(primary=="stored"),int(blur_gain),int(keep_n),components,n*k,states,n,progress,n,_ptr(theta,_n.f32p),n,_ptr(norms,_n.f32p),n*k,_ptr(winner_ranks,_n.i32p),n*k),"overlap_cells_v5")
            elif contrast:
                self._check(self._lib.ze_overlap_cells_v4(self._e,_ptr(c,_n.u64p),n,k,int(primary=="stored"),int(blur_gain),components,n*k,states,n,progress,n,_ptr(theta,_n.f32p),n,_ptr(norms,_n.f32p),n*k),"overlap_cells_v4")
            elif blur_gain:
                self._check(self._lib.ze_overlap_cells_v3(self._e,_ptr(c,_n.u64p),n,k,int(primary=="stored"),components,n*k,states,n,progress,n,_ptr(theta,_n.f32p),n),"overlap_cells")
            else:
                self._check(self._lib.ze_overlap_cells_v2(self._e, _ptr(c, _n.u64p), n, k, int(primary=="stored"), components, n*k, states,n,progress,n), "overlap_cells")
        finally:
            if set_method is not None:
                set_method(self._e, 0)
        quats = np.empty((n, k, 4), np.float32)
        phase = np.empty((n, k), np.int32)
        amp = np.empty((n, k), np.float32)
        ncc = np.empty_like(amp)
        nmi = np.empty_like(amp)
        for b in range(n):
            for j in range(k):
                record = components[b * k + j]
                quats[b, j], phase[b, j], amp[b, j] = record.q, record.phase, record.amplitude
                ncc[b, j], nmi[b, j] = record.proposal_ncc, record.proposal_nmi
        ncc[phase<0]=np.nan;nmi[phase<0]=np.nan
        if not profile and (keep_n == 1 or k == 1):
            winner_ranks[:] = np.where(phase >= 0, np.where(np.arange(k)[None] == 0, 0, 1), -1)
        diagnostics = self._overlap_diagnostics(states, amp)
        diagnostics.update(cells=c.copy(), quaternions=quats, phase=phase,
                           proposal_ncc=ncc, proposal_nmi=nmi,
                           candidate_count=(phase >= 0).sum(axis=1).astype(np.uint32),
                           fitted_count=(amp > 1e-6).sum(axis=1).astype(np.uint32),
                           geometry=self.geometry, settings=self.settings, phases=self.phases,
                           oxford_detector_attitude_version=self.detector_attitude_version)
        for key in ("retained_order","proposed_count","active_count","stop_reason"):
            diagnostics[key] = np.array([getattr(m,key) for m in progress],np.uint32)
        for key in ("previous_sse","incremental_improvement"):
            diagnostics[key] = np.array([getattr(m,key) for m in progress],np.float32)
        diagnostics["stop_reason_name"] = np.array([OVERLAP_STOP_REASONS[int(v)] for v in diagnostics["stop_reason"]])
        diagnostics["addition_unresolved"] = diagnostics["stop_reason"] == 4
        diagnostics["objective_order"] = diagnostics["retained_order"].copy()
        diagnostics["objective_valid"] &= ~np.isin(diagnostics["stop_reason"],[6,10])
        diagnostics["solve_status"] = np.where(np.isin(diagnostics["stop_reason"],[6,10]),diagnostics["stop_reason_name"],diagnostics["solve_status"])
        # No assessed model exists for unavailable seeds/invalid targets or a
        # zero-order failed search. Preserve the known zero energy of flat input.
        unavailable=np.isin(diagnostics["stop_reason"],[6,9,10]) | ((diagnostics["retained_order"]==0) & ~diagnostics["flat"])
        diagnostics["objective_valid"][unavailable]=False
        diagnostics["solve_status"]=np.where(unavailable,diagnostics["stop_reason_name"],diagnostics["solve_status"])
        for key in ("sse","initial_sse","residual_norm","mixture_ncc","best_single_sse","improvement_over_best_single","component_correlation","relative_gram_condition","previous_sse","incremental_improvement"):
            diagnostics[key][unavailable]=np.nan
        diagnostics["single_sse"][unavailable]=np.nan
        diagnostics["prepared_fractions"][unavailable]=np.nan
        diagnostics["single_sse"][phase<0]=np.nan
        no_fit=diagnostics["retained_order"]==0
        for key in ("best_single_sse","improvement_over_best_single","component_correlation","relative_gram_condition","previous_sse","incremental_improvement"):
            diagnostics[key][no_fit]=np.nan
        diagnostics["conditioning_assessed"][no_fit]=False
        diagnostics["design_rank_reliable"][no_fit]=False
        for key in ("conditioning_assessed","design_rank_reliable","residual_flat"):
            diagnostics[key][unavailable]=False
        diagnostics["discovery_id"] = np.where(phase>=0,np.broadcast_to(np.arange(k,dtype=np.int32),(n,k)),-1)
        roi=np.empty(4,np.uint32)
        available=self._lib.ze_seed_source_roi(self._e,_ptr(roi,_n.u32p)) if primary=="stored" else 0
        diagnostics.update(max_components=k,maxComponents=k,primary=primary,seed_source_roi=roi.tolist() if available else None,
                           keep_n=int(keep_n), candidate_method=method, requested_residual_method=residual_method,
                           candidate_seed_policy="ordinary_primary_only_v1" if k == 1 else "native_single_winner_v1" if keep_n == 1 else "spherical_localmax26_pole_quotient_2_grid_steps_v1" if method == "spherical" else "dictionary_raw_top_n_v1",
                           winner_rank=winner_ranks)
        if set_method is not None:
            diagnostics["target_noise_weighting"] = "none"
        valid_trajectory = (diagnostics["retained_order"] > 0) & diagnostics["objective_valid"] & np.isfinite(diagnostics["sse"]) & (diagnostics["sse"] >= 0) & np.isfinite(diagnostics["initial_sse"]) & (diagnostics["initial_sse"] > 1e-12)
        if not profile and keep_n > 1 and k >= 3 and trajectory_version == 1:
            provenance = np.array([m._pad for m in progress], np.uint32)
            if np.any(~np.isin(provenance, [0, 1, 0xffffffff])):
                raise Error("invalid V5 overlap trajectory provenance")
            diagnostics["trajectory_source"] = np.where(provenance == 0xffffffff, -1, provenance.astype(np.int64)).astype(np.int32)
            diagnostics["trajectory_selection"] = "best_valid_final_sse_of_pooled_and_rank1_v1"
        else:
            diagnostics["trajectory_source"] = np.where(valid_trajectory, int(keep_n > 1 and k > 1), -1).astype(np.int32)
            diagnostics["trajectory_selection"] = "ordinary_primary_only_v1" if k == 1 else "rank1_only_v1" if keep_n == 1 else "greedy_pooled_v5"
        if profile:
            provenance = np.array([m._pad for m in progress],np.uint32)
            if np.any(~np.isin(provenance,[0,1,0xffffffff])):
                raise Error("invalid V6 overlap trajectory provenance")
            diagnostics.update(profile_version=profile_version, selection_version=selection_version, orientation_polish=bool(polish), refit_blur_gain_after_polish=bool(refit_blur_gain_after_polish),
                polish_radius_deg=float(polish_radius_deg), min_residual_ncc=min_residual_ncc,
                requested_min_residual_ncc=requested_min_residual_ncc, profile_precision="f32",
                source_quaternions=source_q, profile_events=profile_events,
                component_axis="selected support order; source poses and events retain proposal provenance",
                trajectory_source=np.where(provenance==0xffffffff,-1,provenance.astype(np.int64)).astype(np.int32),
                trajectory_selection="profiled_achieved_supports_v2" if selection_version == 2 else "profiled_complete_trajectories_v1",
                residual_screen={"enabled":min_residual_ncc is not None,"minimum":min_residual_ncc,"comparison":"finite inclusive >= before fitting each proposal","confidence_calibrated":False})
            if staged:
                diagnostics["stage_gate"] = dict(
                    version=1, minimum=stage_minimum, requested_minimum=stage_requested, orders=[2, 3, 4],
                    comparison="(strongest lower-order SSE in the same branch and round minus best joint SSE) divided by original prepared-pattern energy",
                    joint_candidate="positive addition only; residual NCC screened first", confidence_calibrated=False,
                )
        diagnostics.update(self._blur_gain_metadata(blur_gain,theta))
        diagnostics.update(fit_model="contrast_gain_v1" if contrast else "source_dc_gain_v1",gain_domain=gain_domain)
        if contrast:
            diagnostics.update(self._contrast_metadata(diagnostics,amp,norms,phase>=0,theta,"globally_standardized_baked_master_contrast"))
            diagnostics["contrast_basis_preparation"]={key:self.settings[key] for key in ("master_smooth","clahe","bandpass")}
        if blur_gain or contrast:
            moments=np.empty((len(self.phases),5),np.float64)
            self._check(self._lib.ze_overlap_phase_moments(self._e,_ptr(moments,_n.f64p),moments.size),"overlap_phase_moments")
            if contrast:
                provenance=dict(phase_moment_names=["source_mean","source_sd","bake_mean","bake_sd"],phase_moments=moments[:,:4].tolist(),source_dc_restored=False)
                diagnostics["contrast_basis_preparation"].update(provenance)
                if blur_gain:diagnostics["blur_gain_optimizer"].update(provenance)
            else:
                diagnostics["blur_gain_optimizer"].update(phase_moment_names=["source_mean","source_sd","bake_mean","bake_sd","effective_dc"],phase_moments=moments.tolist(),phase_dc=moments[:,4].tolist(),dc_units="baked_master_standard_deviations")
        if profile:
            diagnostics.update(
                active_count_definition="strictly_positive_compacted_support_size",
                fitted_count_definition="amplitude_above_1e-6_display_only",
                profile_optimizer={"version":profile_version,"enabled":bool(polish),
                    "geometry":"fixed","trust_centre":"immutable_native_source_pose","radius_deg":polish_radius_deg,
                    **({
                        "method":"conditional_detector_gauss_newton","scope":"retained_support_after_discovery",
                        "minimum_retained_components":1 if max_components == 1 else 2,
                        "target":"original_prepared_minus_other_frozen_contributions",
                        "angular_iterations":self.settings["refine_iters"],
                        "max_angular_step_deg":self.settings["refine_step"],
                        "nuisance_schedule":("disabled" if not blur_gain else
                            "discovery_then_isolated_endpoint" if refit_blur_gain_after_polish else "discovery_only"),
                        "publication_weights":"final_joint_nnls",
                        "event_metrics":"discovery_before_orientation_refinement"
                    } if profile_version >= 3 else {
                        "method":"bounded_crystal_frame_axis_poll_variable_projection",
                        "singleton_starts_x_radius_factors":[0,.5,-.5],"joint_starts":1,
                        "angular_step_radius_factors":[.5,.25,.125],"max_sweeps_per_scale":2,
                        "nuisance_schedule":("disabled" if not blur_gain else
                            "full_at_entry_and_after_final_pose_change" if refit_blur_gain_after_polish else "full_at_entry")
                    }),
                    "max_replacements_per_attempted_order":2,
                    "best_single_scope":"strongest_achieved_across_eligible_supports_and_both_complete_histories"})
            if blur_gain:
                optimizer=diagnostics["blur_gain_optimizer"]
                optimizer["max_evaluations_per_inner_joint_search"]=optimizer.pop("max_evaluations")
                optimizer["max_evaluations_per_inner_singleton_search"]=optimizer.pop("singleton_max_evaluations")
                optimizer.update(evaluation_bound_scope="one_inner_search_not_total_profile",
                    best_single="strongest_achieved_singleton_across_candidates_and_complete_histories",
                    best_single_refinement=("discovery_pose_and_nuisance_fit" if profile_version >= 3
                        else "same_objective_bounded_pose_and_nuisance_profiles_when_enabled"),
                    joint_singleton_seeds={"k1":"separate_coarse_and_polished_theta_tables","k_gt_1":"same_achieved_member_theta_in_both_seed_tables"})
        return diagnostics

    @property
    def detector_attitude_version(self):
        """Oxford camera convention: 2 applied, 0 fallback, None unversioned runtime."""
        query=getattr(self._lib,"ze_oxford_detector_attitude_version",None)
        return int(query(self._e)) if query is not None else None

    @property
    def phase_generation(self):
        """Native phase-asset epoch; a cheap context token without GPU reads."""
        return int(self._lib.ze_phase_generation(self._e))

    def orientation_colors(self, quaternions, phase, direction="z"):
        """Native IPF RGBA colors using exactly the stored-map key and rotations."""
        q=np.ascontiguousarray(quaternions,dtype=np.float32)
        p=np.ascontiguousarray(phase,dtype=np.int32)
        if q.shape != p.shape+(4,) or direction not in ("x","y","z"):
            raise ValueError("quaternions must have phase.shape+(4,), direction x/y/z")
        rgba=np.empty(p.shape+(4,),np.uint8)
        self._check(self._lib.ze_orientation_colors(self._e,_ptr(q,_n.f32p),_ptr(p,_n.i32p),p.size,("x","y","z").index(direction),_ptr(rgba,_n.u8p),rgba.size),"orientation_colors")
        return rgba

    def overlap_inspect(self, cell, result, row=0, selected_component=0):
        """Regenerate five prepared-domain images at CURRENT context; freeze it externally."""
        k=int(result["max_components"])
        if not 0<=row<len(result["cells"]) or not 0<=selected_component<k or int(result["cells"][row])!=int(cell):
            raise ValueError("inspection row/cell/selected component mismatch")
        records=(_n.OverlapComponent*k)()
        for j in range(k):
            records[j].q[:]=result["quaternions"][row,j]
            records[j].phase=int(result["phase"][row,j])
            records[j].amplitude=float(result["amplitudes"][row,j])
        h,w=self.shape()
        images=np.empty((5,h,w),np.float32)
        fit_model=result.get("fit_model","source_dc_gain_v1")
        if fit_model not in ("contrast_gain_v1","source_dc_gain_v1"):
            raise ValueError(f"unsupported overlap fit_model {fit_model}")
        if fit_model=="contrast_gain_v1" or result.get("blur_gain",False):
            theta=np.ascontiguousarray(result["blur_gain_theta"][row],np.float32)
            if theta.shape!=(7,):raise ValueError("expected seven frozen blur/gain parameters")
            name="ze_overlap_inspect_v4" if fit_model=="contrast_gain_v1" else "ze_overlap_inspect_v3"
            fn=getattr(self._lib,name,None)
            if fn is None:raise Error("contrast inspection requires native V4 overlap support")
            self._check(fn(self._e,int(cell),records,k,int(selected_component),_ptr(theta,_n.f32p),7,_ptr(images,_n.f32p),images.size),"overlap_inspect")
        else:
            self._check(self._lib.ze_overlap_inspect(self._e,int(cell),records,k,int(selected_component),_ptr(images,_n.f32p),images.size),"overlap_inspect")
        return dict(shape=(h,w),**{name:images[i].copy() for i,name in enumerate(("measured","conditional","selected_contribution","composite","residual"))})

    @staticmethod
    def _contrast_metadata(result,amplitudes,norms,present,theta,basis):
        norms=norms.copy();norms[~present]=np.nan
        valid_norm=present & np.isfinite(norms) & (norms>0)
        beta=np.divide(amplitudes.astype(np.float64),norms,out=np.zeros(amplitudes.shape,np.float64),where=valid_norm)
        total=beta.sum(axis=1,keepdims=True)
        reliable=(result["objective_valid"] & result["design_rank_reliable"] & ~result["flat"] & ~result["conditioned"] &
                  present.any(axis=1) & np.all(~present | valid_norm,axis=1) &
                  np.all(~present | (np.isfinite(amplitudes) & (amplitudes>=0)),axis=1) &
                  np.isfinite(total[:,0]) & (total[:,0]>0))
        weights=np.full(amplitudes.shape,np.nan,np.float32)
        np.divide(beta,total,out=weights,where=reliable[:,None] & present)
        metadata=dict(component_norms=norms,contrast_basis_weights=weights,blur_gain_theta=theta.copy(),
                      fit_model="contrast_gain_v1",gain_domain="contrast",weight_basis=basis,
                      contrast_nnls_solver="kkt_enumerated_nnls_f32_tree",contrast_anchor="masked_upper_median_radix_f32",
                      contrast_target_centering="provided_masked_f64_scalar_then_gpu_normalize" if basis=="supplied_projection_contrast" else "existing_once_prepared_target",
                      component_norm_definition="masked_l2_center_gain_blur_centered_reference")
        if "blur_gain_optimizer" in result:
            result["blur_gain_optimizer"]["gain_domain"]="blurred_mask_centered_contrast"
            result["blur_gain_optimizer"]["target_preparation"]="original_once_no_residual_background_filter"
            result["blur_gain_optimizer"].update(nnls_solver="kkt_enumerated_nnls_f32_tree",pixel_sse="tiled_tree_parallel_64_lanes",
                                                   kkt_tolerance_factor=32,kkt_float_epsilon=2**-23)
        return metadata

    def _blur_gain_metadata(self,enabled,theta):
        if not enabled:return {"blur_gain":False}
        query=getattr(self._lib,"ze_overlap_optimizer_version",None)
        version=int(query()) if query is not None else 1
        if version not in (1,2):
            raise Error(f"unsupported overlap optimizer metadata version {version}")
        fine=dict(log_rho_polish_steps=[.04375,.021875,.0109375,.00546875],
                  joint_singleton_seeds="coarse_snapshot_then_polished_after_coordinates") if version==2 else {}
        return dict(blur_gain=True,blur_gain_theta=theta.copy(),
                    model="shared_blur_gain_prepared_projection_nnls",
                    blur_gain_parameter_names=["sigma","log_rho","power","axis_y","axis_x","offset_y","offset_x"],
                    blur_gain_optimizer=dict(method="bounded_coordinate_pattern_search_variable_projection",version=version,
                        max_evaluations=104 if version==2 else 92,singleton_max_evaluations=96 if version==2 else 88,initial_steps=[1.5,.35,2,.2,.2,.06,.06],scales=[1,.5,.25],sweeps_per_scale=2,
                        bounds=[[0,5],[-float(np.log(4)),float(np.log(4))],[.25,8],[.6,1.4],[.6,1.4],[-.15,.15],[-.15,.15]],
                        sigma_units="effective_fit_pixels",gain_domain="prepared_master",physical_fractions=False,
                        convergence="fixed_budget_local_search",best_single="independently_optimized_per_discovered_pose",best_single_refinement="winning_joint_theta_single_projection",pixel_sse="direct_parallel_64_lanes",**fine))

    def fit_overlap_projections(self, patterns, projections, blur_gain=False, mask=None, gain_domain="source_dc"):
        """GPU numerical fit for supplied projections, without crystallographic search.

        patterns: (n,h,w); projections: (K,n,h,w), K=1..4. Each vector is centered
        and unit-normalized on the GPU, without filters/masks. Returns nonnegative
        amplitudes, signed residual in that normalized target domain, and the same
        diagnostics as overlap_cells. Four-template fitting is available for model
        validation. Full-Gram K3/4 spectral conditioning is assessed by the GPU's
        bounded symmetric Jacobi solver. Every whole design passes a conservative
        f32 rank check; unresolved designs
        have NaN joint outputs and retain valid independent single_sse diagnostics.
        This numerical seam defaults to legacy gain_domain='source_dc'. Explicit
        gain_domain='contrast' uses V4 and returns component_norms and basis weights
        in the supplied reference units. With blur_gain=False its theta is identity;
        blur_gain=True fits bounded shared blur/gain. mask=(row,col,radius) is in fit
        pixels. The fit is local; no target or residual is background-filtered again.
        Input arrays are never modified. Maximum 131072 pixels; use binning for discovery.
        """
        if gain_domain not in ("contrast","source_dc"):
            raise ValueError("gain_domain must be 'contrast' or 'source_dc'")
        contrast=gain_domain=="contrast"
        if contrast and not hasattr(self._lib,"ze_overlap_fit_v4"):
            raise Error("contrast gain requires native V4 overlap support; load a current library or explicitly use gain_domain='source_dc'")
        x = np.ascontiguousarray(patterns, dtype=np.float32)
        a = np.ascontiguousarray(projections, dtype=np.float32)
        if x.ndim != 3 or a.ndim != 4 or a.shape[1:] != x.shape or not 1 <= a.shape[0] <= 4 or any(v == 0 for v in x.shape):
            raise ValueError("patterns must be (n,h,w), projections (K,n,h,w), K=1..4")
        if not np.isfinite(x).all() or not np.isfinite(a).all():
            raise ValueError("patterns and projections must be finite")
        n, h, w = x.shape
        k = a.shape[0]
        amp = np.empty((n, k), np.float32)
        residual = np.empty_like(x)
        states = (_n.OverlapState * n)()
        theta=np.empty((n,7),np.float32)
        norms=np.empty((n,k),np.float32)
        if blur_gain or contrast:
            m=np.zeros(3,np.float32) if mask is None else np.ascontiguousarray(mask,np.float32)
            if m.shape!=(3,) or not np.isfinite(m).all() or m[2]<0:raise ValueError("mask must be (row,col,radius) in fit pixels")
            m=m.copy();m[2]**=2
            if contrast:
                self._check(self._lib.ze_overlap_fit_v4(self._e,_ptr(x,_n.f32p),_ptr(a,_n.f32p),n,k,h,w,_ptr(amp,_n.f32p),_ptr(residual,_n.f32p),states,_ptr(theta,_n.f32p),n,_ptr(m,_n.f32p),3,int(blur_gain),_ptr(norms,_n.f32p),n*k),"fit_overlap_projections_v4")
            else:
                self._check(self._lib.ze_overlap_fit_v3(self._e,_ptr(x,_n.f32p),_ptr(a,_n.f32p),n,k,h,w,_ptr(amp,_n.f32p),_ptr(residual,_n.f32p),states,_ptr(theta,_n.f32p),_ptr(m,_n.f32p)),"fit_overlap_projections")
        else:
            if mask is not None:raise ValueError("mask requires blur_gain=True")
            self._check(self._lib.ze_overlap_fit(self._e, _ptr(x, _n.f32p), _ptr(a, _n.f32p), n, k, h, w,
                                               _ptr(amp, _n.f32p), _ptr(residual, _n.f32p), states), "fit_overlap_projections")
        result = self._overlap_diagnostics(states, amp)
        result["residual"] = residual
        result.update(self._blur_gain_metadata(blur_gain,theta))
        result.update(fit_model="contrast_gain_v1" if contrast else "source_dc_gain_v1",gain_domain=gain_domain)
        if contrast:result.update(self._contrast_metadata(result,amp,norms,np.ones(amp.shape,bool),theta,"supplied_projection_contrast"))
        return result

    def tune(self, progress=None):
        """Fit how the work is cut up to this machine and this scan. A sample of the region is
        indexed and timed, and `batch`, `refine_pixels`, `wg_refine` and `wg_fft` each in turn
        climb from the value they have: doubled while that is faster, else halved while that
        is. The sample is sized by the bandwidth (8192 patterns up to 32, 4096 up to 64, 1024 up
        to 128, 128 beyond), so a trial stays a fraction of a second: about ten trials, seconds
        in all. Nothing stored is touched, and neither the orientations found nor which matches
        are accepted depend on these settings. Returns the settings before and after and the
        engine's summary. `progress(calls_done)` is called after each timed call; return False
        from it to stop (the best so far stays)."""
        import time

        keys = ("batch", "refine_pixels", "wg_refine", "wg_fft")
        before = {k: self.settings[k] for k in keys}
        self._check(self._lib.ze_tune_begin(self._e), "tune")
        done = 0
        while True:
            t = time.perf_counter()
            rc = self._lib.ze_tune_trial(self._e)
            seconds = time.perf_counter() - t
            if rc != 0:
                # a value this machine cannot run (out of memory, say) just loses
                message = self._error()
                if "Cancelled" in message:
                    raise Error("tune: " + message)
                seconds = -1.0
            done += 1
            more = self._lib.ze_tune_report(self._e, seconds)
            if not more or (progress is not None and progress(done) is False):
                break
        said = [e["text"] for e in self.events() if e["kind"] == "log" and e["text"].startswith("tuned on")]
        return {"before": before, "after": {k: self.settings[k] for k in keys}, "summary": said[-1] if said else ""}

    def chance(self, phase=0):
        """What normalized mutual information chance gives on this scan for a phase: (median,
        spread), measured once on a sample of the region's patterns against simulations at
        random orientations, the same for every pattern. z in the results is the NMI on that
        scale; with `accept_nmi` 0 a match is accepted at median + accept_z × spread, and
        `accept_nmi` above 0 is an absolute threshold in its place."""
        out = np.empty(2, np.float32)
        self._check(self._lib.ze_chance(self._e, int(phase), _ptr(out, _n.f32p)), "chance")
        return float(out[0]), float(out[1])

    def index_begin(self):
        """Start indexing the region of interest; `index_step` then does a few batches at a time."""
        self._check(self._lib.ze_index_begin(self._e), "index")

    def index_step(self):
        """Index the next few batches (about 4096 patterns, two batches at a time on the GPU);
        returns the number of cells left to visit (0: done)."""
        return self._check(self._lib.ze_index_step(self._e), "index")

    @property
    def index_status(self):
        """Where indexing stands: the sweep in progress (of `sweeps`) and what it searches with,
        the patterns done and in it, the cells of the region and how many are accepted."""
        st = _n.IndexStatus()
        self._lib.ze_index_status(self._e, ctypes.byref(st))
        out = {k: int(getattr(st, k)) for k in ("sweep", "sweeps", "bandwidth", "dict_grid", "done", "total", "region", "accepted")}
        out["method"] = METHODS[st.method]
        return out

    @property
    def sweep_plan(self):
        """What each sweep searches with, in order: a list of (bandwidth, dictionary grid, method)."""
        out = (ctypes.c_uint32 * 3)()
        plan = []
        for i in range(self.settings["sweeps"]):
            self._lib.ze_sweep(self._e, i, out)
            plan.append((int(out[0]), int(out[1]), METHODS[out[2]]))
        return plan

    def index(self, progress=None):
        """Index the region of interest (settings roi_*, the whole map by default), a few batches
        at a time, in settings.sweeps sweeps. `progress(status)` is called after each step
        (index_step) with `index_status`; return False from it to stop."""
        self.index_begin()
        while True:
            left = self.index_step()
            if progress is not None and progress(self.index_status) is False:
                break
            if left == 0:
                break
        return self.results()

    def results(self):
        """The stored results per map cell: a dict of arrays shaped (rows, cols[, k]):
        quaternions (4), euler (3, Bunge, radians), ncc, nmi, phase (−1: not indexed), z (how far
        the NMI stands above chance, standard deviations) and sweep (the sweep that found an
        accepted match, one at or above the threshold (`accept_nmi`, or `accept_z`) whose refinement had settled; −1: none did, and
        the cell holds the best there was)."""
        s = self.scan
        rows, cols = s["rows"], s["cols"]
        n = rows * cols

        def get(kind, dtype, k):
            a = np.empty(n * k, dtype)
            self._check(self._lib.ze_results(self._e, kind, a.ctypes.data, a.nbytes), "results")
            return a.reshape((rows, cols, k) if k > 1 else (rows, cols))

        return {
            "quaternions": get(0, np.float32, 4), "euler": get(4, np.float32, 3),
            "ncc": get(1, np.float32, 1), "nmi": get(2, np.float32, 1), "phase": get(3, np.int32, 1),
            "z": get(5, np.float32, 1), "sweep": get(6, np.int32, 1),
        }

    def map(self, kind="ipf_z"):
        """A result map as RGBA uint8 (rows, cols, 4): ipf_x, ipf_y, ipf_z, ncc, nmi, phase, z or sweep."""
        s = self.scan
        out = np.empty(s["rows"] * s["cols"] * 4, np.uint8)
        self._check(self._lib.ze_map(self._e, MAPS[kind], _ptr(out, _n.u8p), out.size), "map")
        return out.reshape(s["rows"], s["cols"], 4)

    def ipf_key(self, phase=0, size=256, lower=False):
        """The key to a phase's inverse pole figure colours, as the settings have them
        (`ipf_colors`: "classic", "hue", "perfect" or "perfect_rotation"): (rgba, box). `rgba` is uint8 (size, size, 4): the crystal
        directions that stand for all the others, in stereographic projection with the crystal's
        x to the right ([001] at the origin), transparent outside them. That is the triangle
        between [001], [101] and [111] for the cubic classes, a wedge from the c axis for any
        other, and twice either under a key that gives a class a light and a dark half. `box` is
        that region's bounding box in the projection (x0, y0, x1, y1), drawn from the image's
        lower left corner. `lower` asks for the region's part in the lower hemisphere instead,
        which only "perfect_rotation" has, and only for the classes of a single rotation axis
        (2/m, 4/m, 6/m, -3, -1): for the others the image is empty and the box all zero."""
        out = np.empty(size * size * 4, np.uint8)
        box = np.empty(6, np.float32)
        self._check(self._lib.ze_ipf_key(self._e, int(phase), int(size), int(bool(lower)), _ptr(out, _n.u8p), out.size, _ptr(box, _n.f32p)), "ipf_key")
        return out.reshape(size, size, 4), tuple(float(v) for v in box[:4])

    def stored_orientations(self):
        """The orientations the scan file stores from its maker's indexing, as it stores them:
        {"euler": (rows, cols, 3) Bunge angles in radians, "phase": (rows, cols) labels, −1 where
        not indexed}, or None when it stores none. Which frame they are in is
        `identify_frame`'s to find."""
        s = self.scan
        n = s["rows"] * s["cols"]
        e = np.empty((n, 3), np.float64)
        ph = np.empty(n, np.int32)
        if not self._check(self._lib.ze_stored_orientations(self._e, _ptr(e, _n.f64p), _ptr(ph, _n.i32p), n), "stored_orientations"):
            return None
        return {"euler": e.reshape(s["rows"], s["cols"], 3), "phase": ph.reshape(s["rows"], s["cols"])}

    def identify_frame(self, euler=None, phase=None):
        """The reference frame convention a maker's orientations are in, found against the
        results: from `euler` (Bunge angles, radians, (rows, cols, 3) or (n, 3), one per map
        cell) and `phase` (a label per cell, any integers, negative where not indexed), or with
        neither the scan file's own. Every convention of the sample's axes, the rotation's sense
        and the crystal's axes on the lattice is tried, cell by cell under each phase's own
        symmetry.

        Returns a dict: `frame` (as `frame` has it), `cells` compared, `within` (the fraction
        within 2°), `median_deg`, `runner_up_deg` (the best other convention's median: how
        clearly this one was told), `matched` (the reference's label for each phase),
        `installed` (the exports take the convention when it was told clearly: median under 5°,
        and the best other's at least twice that and 5° more), and the misorientation left
        between the reference and these results, which no convention removes and nothing
        applies: `misorientation` (rotation vector, radians, about the engine's x toward the
        detector, y the tilt axis, z out of the surface: the rotation of the sample axes that
        takes these results closest to the reference, at the map's middle),
        `misorientation_rows` and `misorientation_cols` (how much it changes from the first row
        to the last and from the first column to the last) and `misorientation_cells` (the cells
        it was measured on, those within a few degrees). A misorientation that changes over the
        map says the two geometries place the pattern centre differently as the beam moves; one
        that does not, that their detector orientations or pattern centres differ, or that
        either indexed less well."""
        cap = 8192
        buf = ctypes.create_string_buffer(cap)
        if euler is None:
            n = self._check(self._lib.ze_identify_frame(self._e, None, None, 0, buf, cap), "identify_frame")
        else:
            e = np.ascontiguousarray(np.asarray(euler, np.float64).reshape(-1, 3))
            ph = np.ascontiguousarray(np.asarray(phase, np.int32).reshape(-1))
            if len(ph) != len(e):
                raise Error("identify_frame: euler and phase differ in length")
            n = self._check(self._lib.ze_identify_frame(self._e, _ptr(e, _n.f64p), _ptr(ph, _n.i32p), len(ph), buf, cap), "identify_frame")
        return json.loads(buf.raw[:n].decode())

    @property
    def frame(self):
        """The reference frame convention the exports write orientations in: `axes` (the
        convention's sample X, Y, Z as the engine's axes, 1 x on the surface toward the
        detector, 2 y the tilt axis, 3 z out of the surface, negative reversed), `active`,
        `crystal` (x_a_z_cstar, the masters' own; x_astar_z_c; y_b_z_cstar; y_bstar_z_c) and
        `text`, a line naming it. The engine's own (kikuchipy's) until identified
        (`identify_frame`) or set; a new scan resets it."""
        buf = ctypes.create_string_buffer(1024)
        n = self._lib.ze_frame(self._e, buf, 1024)
        return json.loads(buf.raw[:n].decode())

    @frame.setter
    def frame(self, value):
        j = b"" if value is None else json.dumps({k: v for k, v in dict(value).items() if k != "text"}).encode()
        self._check(self._lib.ze_set_frame(self._e, j, len(j)), "set_frame")

    def export_snapshot(self, engine_to_cs1=None):
        """Stored results and alternate-phase candidates; optional active engine→CS1 wxyz rotation."""
        frame = None
        if engine_to_cs1 is not None:
            frame = np.ascontiguousarray(engine_to_cs1, dtype=np.float64).reshape(4)
        ptr = _ptr(frame, _n.f64p) if frame is not None else None
        n = self._check(self._lib.ze_export_snapshot(self._e, ptr, None, 0), "export_snapshot")
        buf = ctypes.create_string_buffer(n)
        self._check(self._lib.ze_export_snapshot(self._e, ptr, buf, n), "export_snapshot")
        return json.loads(buf.raw)

    def export_oxford_snapshot(self, engine_to_cs1=None):
        """Oxford CS1 results with native per-phase crystal-basis conversion.

        The default inherits the frozen original Oxford calibration. An explicit
        active wxyz engine-to-CS1 rotation supports legacy/manual inputs; it
        cannot redefine the frozen frame of a calibrated Oxford acquisition.
        """
        frame = None if engine_to_cs1 is None else np.ascontiguousarray(engine_to_cs1, dtype=np.float64).reshape(4)
        ptr = _ptr(frame, _n.f64p) if frame is not None else None
        n = self._check(self._lib.ze_export_oxford_snapshot(self._e, ptr, None, 0), "export_oxford_snapshot")
        buf = ctypes.create_string_buffer(n)
        self._check(self._lib.ze_export_oxford_snapshot(self._e, ptr, buf, n), "export_oxford_snapshot")
        return json.loads(buf.raw)

    def export(self, path, *, reference=None, engine_to_cs1=None, frame_provenance=None, phase_id_map=None):
        """Write ANG, CTF, EMSphInx-compatible H5, or a baseline-preserving Oxford H5OINA.

        H5OINA omits diffraction patterns and inherits the original Oxford
        calibration and native crystal-basis conversion automatically. Explicit
        engine_to_cs1 overrides require frame_provenance.
        Use .h5ebsd for a kikuchipy scan with patterns and an orix crystal map.
        EMSphInx H5 and Oxford H5OINA require the optional h5py dependency.
        """
        target = os.path.abspath(path)
        if os.path.exists(target) and any(os.path.exists(source) and os.path.samefile(target, source)
                                         for source in getattr(self, "_opened", [])):
            raise Error("export would replace an open source file")
        suffix = str(path).rsplit(".", 1)[-1].lower()
        if suffix in ("h5", "hdf5"):
            from .hdf5_export import write_emsphinx
            return write_emsphinx(path, self.export_snapshot())
        if suffix == "h5oina":
            from .hdf5_export import write_oxford
            if engine_to_cs1 is not None and (not isinstance(frame_provenance, str) or not frame_provenance.strip()):
                raise Error("OxfordFrameUnresolved: explicit engine_to_cs1 requires frame_provenance")
            reference = reference or getattr(self, "_source_path", None)
            if not reference:
                raise Error("H5OINA export requires the original Oxford file")
            snapshot = self.export_oxford_snapshot(engine_to_cs1)
            frame = snapshot["oxford_frame"]
            if engine_to_cs1 is not None:
                frame["provenance"] = frame_provenance.strip()
            return write_oxford(path, reference, snapshot, frame["engine_to_cs1"],
                                frame["provenance"], phase_id_map=phase_id_map)
        if suffix == "h5ebsd":
            from .hdf5_export import _temporary

            n = self._check(self._lib.ze_export_h5ebsd(self._e, None, 0), "export")
            buf = ctypes.create_string_buffer(n)
            self._check(self._lib.ze_export_h5ebsd(self._e, buf, n), "export")
            scan = self.scan
            cells = scan["rows"] * scan["cols"]
            pb = self._check(self._lib.ze_export_h5ebsd_patterns(self._e, 0, 1, None, 0), "export")
            # the patterns after the rest, read about 64 MiB at a time
            step = min(cells, max(1, (64 << 20) // pb))
            chunk = ctypes.create_string_buffer(step * pb)
            temp = _temporary(path)
            try:
                with open(temp, "wb") as f:
                    f.write(buf.raw[:n])
                    for first in range(0, cells, step):
                        k = min(step, cells - first)
                        self._check(self._lib.ze_export_h5ebsd_patterns(self._e, first, k, chunk, k * pb), "export")
                        f.write(chunk.raw[: k * pb])
                os.replace(temp, path)
            finally:
                if os.path.exists(temp):
                    os.remove(temp)
            return
        kind = {"ang": 0, "ctf": 1}.get(suffix)
        if kind is None:
            raise Error("export writes .ang, .ctf, .h5, .h5oina or .h5ebsd")
        n = self._check(self._lib.ze_export(self._e, kind, None, 0), "export")
        buf = ctypes.create_string_buffer(n)
        self._check(self._lib.ze_export(self._e, kind, buf, n), "export")
        with open(path, "wb") as f:
            f.write(buf.raw[:n])

    def bunge(self, quaternions):
        """Bunge angles (radians) of the given poses, without crystal symmetry reduction."""
        q = _f32(quaternions)
        if q.ndim < 1 or q.shape[-1] != 4:
            raise ValueError("quaternions must have shape (..., 4)")
        euler = np.empty(q.shape[:-1] + (3,), np.float64)
        flat_q, flat_euler = q.reshape(-1, 4), euler.reshape(-1, 3)
        for i in range(len(flat_q)):
            self._lib.ze_bunge(_ptr(flat_q[i:i + 1], _n.f32p), _ptr(flat_euler[i:i + 1], _n.f64p))
        return euler

    def reduce(self, quaternions, phase=0):
        """Explicit symmetry reduction: (quaternions, euler), each quaternion's
        representative in the phase's fundamental zone and its Bunge angles (radians). The zone
        uses the native proper rotations in the master's own axes (for GaN, 6mm, the six about
        c: not its Laue class's twelve, half of which turn the polar axis over)."""
        q = _f32(quaternions).reshape(-1, 4).copy()
        euler = np.empty((len(q), 3), np.float64)
        for i in range(len(q)):
            self._lib.ze_reduce(self._e, phase, _ptr(q[i:i + 1], _n.f32p), _ptr(euler[i:i + 1], _n.f64p))
        return q, euler

    def disorientation(self, a, b, phase=0):
        """Smallest rotation between orientations a and b (arrays of quaternions) under the
        phase's symmetry, radians."""
        qa = _f32(a).reshape(-1, 4)
        qb = _f32(b).reshape(-1, 4)
        out = np.empty(len(qa), np.float64)
        for i in range(len(qa)):
            out[i] = self._lib.ze_disorientation(self._e, phase, _ptr(qa[i:i + 1], _n.f32p), _ptr(qb[i:i + 1], _n.f32p))
        return out

    # ── tests and profiling ──

    def _compile_wgsl(self, code, entry):
        """Build one kernel; None when it builds, else the compiler's message."""
        msg = ctypes.create_string_buffer(4096)
        c = code.encode()
        en = entry.encode()
        n = self._lib.ze_compile_wgsl(self._e, c, len(c), en, len(en), msg, 4096)
        return None if n == 0 else msg.raw[:n].decode(errors="replace")

    def gpu_counts(self):
        """GPU traffic since the last call: dispatches, submits, reads, waits."""
        out = (ctypes.c_uint32 * 4)()
        self._lib.ze_gpu_counts(self._e, out)
        return dict(zip(("dispatches", "submits", "reads", "waits"), (int(v) for v in out)))

    def profile(self, on=True):
        """Time every dispatch on the GPU from now on; `profile_report()` prints the totals."""
        return bool(self._lib.ze_profile(self._e, int(on)))

    def profile_report(self):
        buf = ctypes.create_string_buffer(1 << 16)
        n = self._lib.ze_profile_report(self._e, buf, len(buf))
        return buf.raw[:n].decode()


def shader_modules():
    """The engine's WGSL modules as {name: source}, the text it compiles."""
    lib = _load()
    out = {}
    i = 0
    while True:
        name = ctypes.create_string_buffer(64)
        n = lib.ze_shader(i, name, 64, None, 0)
        if n == 0:
            return out
        buf = ctypes.create_string_buffer(n)
        lib.ze_shader(i, name, 64, buf, n)
        out[name.value.decode()] = buf.raw[:n].decode()
        i += 1


from .api import index, fit_pattern_center, fit_plane, load_patterns, Result  # noqa: E402,F401
