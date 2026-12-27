#!/usr/bin/env python3
"""The pixel mask (settings mask_dead, mask_shadow; src/pixmask.zig) on the GPU.

A toy scan of nickel patterns simulated under a known geometry, laid on a hump of light, with a
cross of zeros two pixels wide through the middle of every pattern (a direct detector's gaps
between its chips) and the rows and columns beside it reading 8 % low:

- the mask is the cross itself (grow widens the shadow only), and a reduced level masks every
  pixel that covers it;
- whatever the masked pixels hold changes no processed pattern (dynamic background subtracted
  or divided, by the direct and the wide blur, the band pass, CLAHE, the noise's weights), and
  they end at exactly 0;
- the NCC the device reports is the masked NCC of the pattern and the simulation computed here;
- masked indexing recovers the orientations at least as well as unmasked, by every method;
- asking for a mask the scan has nothing for changes nothing, bit for bit;
- overlap fits refuse a pixel mask.

Where the shadow is found (class Shadow): from the patterns' own averages over the map's tiles,
whatever static background is stored with them, and anew for every scan and kind of pattern;
the noise of a small map's dim corners is none, and one stored as 0 is found all the same;
dark patterns, and a few bright ones under shadows of their own beside the specimen, say nothing;
a region of the map (mask_region_*) is asked alone, and read once;
the nickel scan, which has none, loses a few corner pixels outside the circle at most.

And on patterns of their own (class FirstOrder), the blurs being first-order normalized
convolutions (a plane fitted under the blur's weights):

- a plane under the patterns is taken away exactly, up to a curved mask's edge and the image's;
- the processed pattern near a shadow's edge stays level whatever the shadow's threshold, where
  the plain average (zeroth order) leaves a band along it;
- far from any edge the masked blurs give what the unmasked ones give.

    python tests/test_pixel_mask.py     (a checkout after `zig build`)
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
try:
    import zebsdsolve as ze
except ImportError:
    sys.path.insert(0, str(ROOT / "python"))
    import zebsdsolve as ze

try:
    import h5py
except ImportError:
    h5py = None

DATA = Path(os.environ.get("ZEBSDSOLVE_TESTDATA", ROOT / "testdata"))
NI = DATA / "nickel" / "Ni_master_20kV.npz"
H = W = 60
GAP = (29, 30)
ROWS, COLS = 6, 8
PC = (0.46, 0.26, 0.55)


def random_quaternions(rng, n):
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 0] < 0] *= -1
    return q.astype(np.float32)


def circle(h, w, radius=1.0):
    r = radius * 0.5 * min(h, w)
    yy, xx = np.mgrid[:h, :w]
    return (yy - (h - 1) / 2) ** 2 + (xx - (w - 1) / 2) ** 2 <= r * r


class PixelMask(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = cls.s = ze.Solver()
        s.configure(bandwidth=48, fit_bandwidth=48, method="spherical", static_background="none", dynamic_background="subtract",
                    noise_weights=False, mask_dead=False, mask_shadow=False, mask_grow=1)
        s.add_phase(NI)
        rng = np.random.default_rng(7)
        n = ROWS * COLS
        s.set_patterns(np.zeros((ROWS, COLS, H, W), np.float32))
        s.set_geometry(pc=PC, sample_tilt_deg=70, detector_tilt_deg=0, px_um=70 * 8, step_x_um=20, step_y_um=20)
        cls.q = random_quaternions(rng, n)
        sims = s.simulate(cls.q, cells=np.arange(n))
        yy, xx = np.mgrid[:H, :W]
        hump = 100 + 600 * np.exp(-((yy - 29.5) ** 2 + (xx - 29.5) ** 2) / (2 * 22.0 ** 2))
        clean = hump * (1 + 0.12 * sims / sims.std())
        clean += 0.04 * clean.std() * rng.normal(size=clean.shape)
        clean = clean.astype(np.float32)
        cls.clean = clean.copy()
        pats = clean.copy()
        pats[:, [GAP[0] - 1, GAP[1] + 1], :] *= 0.92
        pats[:, :, [GAP[0] - 1, GAP[1] + 1]] *= 0.92
        cls.gapped = pats.copy()
        cls.gapped[:, GAP[0]:GAP[1] + 1, :] = 0
        cls.gapped[:, :, GAP[0]:GAP[1] + 1] = 0
        # the same with anything at or below 0 in the gaps (the average there stays ≤ 0)
        cls.garbage = pats.copy()
        g = -rng.uniform(0, 5000, size=cls.garbage.shape).astype(np.float32)
        gap = np.zeros((H, W), bool)
        gap[GAP[0]:GAP[1] + 1, :] = True
        gap[:, GAP[0]:GAP[1] + 1] = True
        cls.gap = gap
        cls.garbage[:, gap] = g[:, gap]

    @classmethod
    def tearDownClass(cls):
        cls.s.close()

    def use(self, pats):
        self.s.set_patterns(pats.reshape(ROWS, COLS, H, W))
        self.s.set_geometry(pc=PC, sample_tilt_deg=70, detector_tilt_deg=0, px_um=70 * 8, step_x_um=20, step_y_um=20)

    def base(self, **kw):
        st = dict(binning=1, static_background="none", dynamic_background="subtract", dynamic_sigma=0.15, clahe=False, bandpass=False,
                  noise_weights=False, noise_a=0.0, noise_b=0.0, anscombe=False, nlpar=False, mask=True, mask_radius=1.0,
                  mask_dead=True, mask_shadow=False, mask_grow=1, mask_dead_grow=0, refine=True, method="spherical")
        st.update(kw)
        self.s.configure(**st)

    def test_mask_is_the_gap(self):
        self.use(self.gapped)
        self.base()
        np.testing.assert_array_equal(self.s.score_mask(full=True), circle(H, W) & ~self.gap)
        # grow widens a shadow, not the dead pixels
        self.base(mask_grow=20)
        np.testing.assert_array_equal(self.s.score_mask(full=True), circle(H, W) & ~self.gap)
        # the dead pixels' own grow: the rows and columns beside the gap too
        self.base(mask_dead_grow=1)
        grown = np.zeros((H, W), bool)
        grown[GAP[0] - 1:GAP[1] + 2, :] = True
        grown[:, GAP[0] - 1:GAP[1] + 2] = True
        np.testing.assert_array_equal(self.s.score_mask(full=True), circle(H, W) & ~grown)
        # a mask that would leave under half the circle is not applied
        self.base(mask_dead_grow=20)
        np.testing.assert_array_equal(self.s.score_mask(full=True), circle(H, W))
        # (the hump's own fall is no shadow, at any level)
        self.base(mask_shadow=True, mask_shadow_level=0.99, mask_grow=10)
        np.testing.assert_array_equal(self.s.score_mask(full=True), circle(H, W) & ~self.gap)
        # reduced by 2: stored rows 28–31 lie in reduced rows 14 and 15
        self.base(binning=2)
        red = np.zeros((30, 30), bool)
        red[14:16, :] = True
        red[:, 14:16] = True
        np.testing.assert_array_equal(self.s.score_mask(full=False), circle(30, 30) & ~red)
        self.base(mask_dead=False)
        np.testing.assert_array_equal(self.s.score_mask(full=True), circle(H, W))

    def test_a_shadow_over_half_the_circle_is_left_out(self):
        # the top third of the detector shadowed: masked, but not when grown to over half
        lit = 0.05 + 0.95 / (1 + np.exp(-(np.arange(H) - 20.0)))
        self.use((self.gapped * lit[:, None]).astype(np.float32))
        self.base(mask_shadow=True, mask_shadow_level=0.99, mask_grow=0)
        self.s.events()
        m = self.s.score_mask(full=True)
        self.assertFalse(m[:18].any())
        np.testing.assert_array_equal(m[24:], (circle(H, W) & ~self.gap)[24:])
        self.assertFalse(any("shadow left out" in e.get("text", "") for e in self.s.events()))
        self.base(mask_shadow=True, mask_shadow_level=0.99, mask_grow=10)
        np.testing.assert_array_equal(self.s.score_mask(full=True), circle(H, W) & ~self.gap)
        self.assertTrue(any("shadow left out" in e.get("text", "") for e in self.s.events()))

    def test_masked_pixels_change_no_processed_pattern(self):
        cells = [0, 5, 17, 30]
        configs = {
            "dynamic subtract (direct blur)": dict(dynamic_sigma=0.15),
            "dynamic subtract (wide blur)": dict(dynamic_sigma=0.35),
            "dynamic divide": dict(dynamic_background="divide", dynamic_sigma=0.15),
            "dynamic divide (wide)": dict(dynamic_background="divide", dynamic_sigma=0.35),
            "band pass": dict(dynamic_background="none", bandpass=True, bp_fine=0.75, bp_coarse=6.0),
            "band pass (wide)": dict(bandpass=True, bp_fine=1.0, bp_coarse=14.0),
            "CLAHE": dict(clahe=True),
            "static average": dict(static_background="average"),
            "noise weights": dict(static_background="average", noise_weights=True, noise_a=1.0, noise_b=0.0),
            "no circle": dict(mask=False, bandpass=True, bp_fine=0.75, bp_coarse=6.0),
            "binning 2": dict(binning=2, bandpass=True),
        }
        for name, kw in configs.items():
            with self.subTest(name):
                out = []
                for pats in (self.gapped, self.garbage):
                    self.use(pats)
                    self.base(**kw)
                    full = kw.get("binning", 1) == 1
                    mask = self.s.score_mask(full=False)
                    out.append(np.stack([self.s.pattern(c, processed=True) for c in cells]))
                a, b = out
                self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all())
                self.assertLessEqual(float(np.abs(a - b).max()), 1e-6, name)
                self.assertTrue((a[:, ~mask] == 0).all(), name)
                if full:
                    self.assertTrue((a[:, self.gap] == 0).all(), name)
                if not kw.get("noise_weights"):
                    for p in a:
                        self.assertLess(abs(float(p[mask].mean())), 1e-4, name)
                        self.assertAlmostEqual(float((p[mask] ** 2).sum()), 1.0, delta=1e-4, msg=name)

    def test_ncc_is_the_masked_correlation(self):
        self.use(self.gapped)
        cells = np.arange(0, ROWS * COLS, 5)
        # (and back on: nothing cached while it was off is kept)
        for kw in (dict(refine=False), dict(refine=False, mask_dead=False), dict(refine=False), dict(refine=True), dict(refine=True, mask_dead=False)):
            self.base(**kw)
            r = self.s.index_cells(cells)
            q, ncc = r["quaternions"][0], r["ncc"][0]
            m = self.s.score_mask(full=False)
            sims = self.s.simulate(q, cells=cells)
            for k, c in enumerate(cells):
                p = self.s.pattern(int(c), processed=True).astype(np.float64)
                t = sims[k].astype(np.float64)
                t = np.where(m, t - t[m].mean(), 0)
                host = float((p * t).sum() / np.sqrt((t * t).sum()))
                self.assertLess(abs(host - float(ncc[k])), 2e-5, f"{kw} cell {c}: device {ncc[k]:.6f}, host {host:.6f}")

    def indexed(self, method, **kw):
        self.base(method=method, dict_grid=32, **kw)
        r = self.s.index()
        d = np.degrees(self.s.disorientation(r["quaternions"].reshape(-1, 4), self.q))
        return d

    def test_masked_indexing_recovers_at_least_as_well(self):
        self.use(self.gapped)
        for method in ("spherical", "dictionary", "pca", "hybrid"):
            with self.subTest(method):
                off = self.indexed(method, mask_dead=False)
                on = self.indexed(method)
                good_off, good_on = (off < 1).mean(), (on < 1).mean()
                print(f"  {method}: within 1° {good_off:.2f} unmasked, {good_on:.2f} masked; median {np.median(off):.3f}° / {np.median(on):.3f}°", flush=True)
                self.assertGreaterEqual(good_on, good_off - 1e-9, method)
                self.assertGreaterEqual(good_on, 0.9, method)

    def test_nothing_to_mask_changes_nothing(self):
        self.use(self.clean)
        res = []
        for dead in (False, True):
            self.base(mask_dead=dead, bandpass=True, clahe=True)
            np.testing.assert_array_equal(self.s.score_mask(full=True), circle(H, W))
            pats = np.stack([self.s.pattern(c, processed=True) for c in (0, 9)])
            r = self.s.index_cells(np.arange(12))
            res.append((pats, r["quaternions"], r["ncc"], r["nmi"]))
        for a, b in zip(*res):
            np.testing.assert_array_equal(a, b)

    def test_overlap_refuses_a_pixel_mask(self):
        self.use(self.gapped)
        self.base()
        with self.assertRaises(ze.Error) as ctx:
            self.s.overlap_cells([0, 1], max_components=2)
        self.assertIn("pixel mask", str(ctx.exception))


class Shadow(unittest.TestCase):
    ROWS, COLS = 9, 10
    SET = dict(binning=1, static_background="none", dynamic_background="subtract", noise_weights=False, anscombe=False, nlpar=False,
               mask=True, mask_radius=1.0, mask_dead=False, mask_shadow=True, mask_shadow_level=0.5, mask_grow=1, mask_dead_grow=0)

    @classmethod
    def setUpClass(cls):
        cls.s = ze.Solver()

    @classmethod
    def tearDownClass(cls):
        cls.s.close()

    def patterns(self, corner=None, moves=0.0, rows=ROWS, cols=COLS):
        """Noise on a hump of light falling to 0.2 in the corners, with (or without) a shadow over
        a bottom corner (0 left, 1 right) that moves out by `moves` pixels down the map; and what
        of it is dark in every row, and lit in every row."""
        yy, xx = np.mgrid[:H, :W].astype(np.float64)
        hump = 2000 * np.exp(np.log(0.2) * ((yy - 29.5) ** 2 + (xx - 29.5) ** 2) / (2 * 29.5 ** 2))
        d = (H - 1 - yy) + (xx if corner == 0 else W - 1 - xx)
        out = np.empty((rows, cols, H, W))
        rng = np.random.default_rng(2)
        for r in range(rows):
            lit = 1.0 if corner is None else 0.02 + 0.98 / (1 + np.exp(-(d - 26 - moves * r / (rows - 1)) / 1.4))
            out[r] = hump * lit * (1 + 0.1 * rng.normal(size=(cols, H, W)))
        return out, d < 26 + moves - 3, d > 26 + moves + 9

    def check(self, corner, moves=0.0):
        m = self.s.score_mask(full=True)
        _, dark, lit = self.patterns(corner, moves, 2, 1)
        self.assertFalse(m[dark].any())
        np.testing.assert_array_equal(m[lit], circle(H, W)[lit])
        return m

    def test_nickel_has_no_shadow(self):
        s = self.s
        s.open(DATA / "nickel" / "patterns_v2.h5")
        s.configure(**self.SET)
        s.events()
        np.testing.assert_array_equal(s.score_mask(full=True), circle(H, W))
        ev = s.events()
        text = [e["text"] for e in ev if "pixel mask from" in e.get("text", "")]
        self.assertEqual(len(text), 1)
        masked = int(text[0].split(" masked in all")[0].split()[-1])
        print(f"  {text[0]}", flush=True)
        self.assertLessEqual(masked, 31)
        self.assertTrue(any(e.get("stage") == "mask" for e in ev))
        # the level and the growing read no pattern again
        for kw in (dict(mask_shadow_level=0.4), dict(mask_grow=2), dict(mask_dead=True)):
            s.configure(**kw)
            s.score_mask(full=True)
            self.assertFalse(any(e.get("kind") == "progress" for e in s.events()), str(kw))

    def test_a_shadow_that_moves_with_the_beam(self):
        # (a map large enough for tiles down it: 12 pixels over 32 rows, 3 within a tile)
        pats, _, _ = self.patterns(0, 12.0, 32, 10)
        self.s.set_patterns(pats.astype(np.float32))
        self.s.configure(**self.SET)
        self.check(0, 12.0)

    def test_noise_in_dim_corners_is_no_shadow(self):
        # a few counts a pixel, corners at 0.2 of the light, maps too small for many tiles
        n = 120
        yy, xx = np.mgrid[:n, :n].astype(np.float64)
        hump = 2 * np.exp(np.log(0.2) * ((yy - 59.5) ** 2 + (xx - 59.5) ** 2) / (2 * 59.5 ** 2))
        for rows, cols in ((4, 4), (6, 6), (1, 40), (16, 16)):
            for seed in range(3):
                pats = np.random.default_rng(seed).poisson(hump, (rows, cols, n, n)).astype(np.uint8)
                self.s.set_patterns(pats)
                self.s.configure(**{**self.SET, "mask": False})
                masked = int((~self.s.score_mask(full=True)).sum())
                self.assertLess(masked, 50, f"{rows} x {cols}, seed {seed}")

    def test_a_shadow_stored_as_zero(self):
        pats, dark, _ = self.patterns()
        yy, xx = np.mgrid[:H, :W]
        zero = (H - 1 - yy) + xx < 26
        frame = (np.minimum(yy, xx) < 2) | (np.maximum(yy, xx) >= H - 2)
        gap = (abs(yy - 30) < 2) | (abs(xx - 30) < 2)
        for name, black in {"alone": zero, "in a frame of zeros": zero | frame, "with gaps": zero | gap}.items():
            for dead in (False, True):
                self.s.set_patterns(np.where(black, 0, pats).astype(np.float32))
                self.s.configure(**{**self.SET, "mask": False, "mask_grow": 0, "mask_dead": dead})
                m = self.s.score_mask(full=True)
                # the shadow and the frame, and the gaps only as dead pixels
                want = black if dead or name != "with gaps" else zero
                np.testing.assert_array_equal(m, ~want, f"{name}, mask_dead {dead}")

    def specimen(self, shadow=False):
        """A map of 32 x 32 with the specimen in its left half (under the shadow of the bottom left
        corner, or none), and on its right dark patterns, but 3 of every 64 off walls, bright and
        under a shadow of the other corner."""
        pats = self.patterns(0 if shadow else None, 0.0, 32, 32)[0]
        walls = self.patterns(1, 0.0, 32, 32)[0]
        r, c = np.mgrid[:32, :32]
        wall = (c >= 16) & (r % 8 == 5) & (c % 8 >= 5)
        pats[wall] = walls[wall]
        pats[(c >= 16) & ~wall] *= 0.02
        return pats.astype(np.float32)

    def logged(self):
        ev = self.s.events()
        return [e["text"] for e in ev if "pixel mask" in e.get("text", "")], [e for e in ev if e.get("kind") == "progress"]

    def test_dark_patterns_and_walls_are_no_shadow(self):
        for shadow in (False, True):
            self.s.set_patterns(self.specimen(shadow))
            self.s.configure(**self.SET)
            self.s.events()
            if shadow:
                self.check(0)
            else:
                np.testing.assert_array_equal(self.s.score_mask(full=True), circle(H, W))
            text, _ = self.logged()
            self.assertEqual(len(text), 1)
            self.assertIn("from 1024 patterns (512 bright ones for the shadow)", text[0])
            self.assertIn("8 of 16 map tiles used", text[0])

    def test_a_map_with_hardly_a_bright_pattern(self):
        # 5 of every 64: all the patterns are taken, and the log says so
        pats = self.patterns(0, 0.0, 32, 32)[0]
        r, c = np.mgrid[:32, :32]
        pats[~((r % 8 == 5) & (c % 8 >= 3))] *= 0.02
        self.s.set_patterns(pats.astype(np.float32))
        self.s.configure(**self.SET)
        self.s.events()
        self.check(0)
        text, _ = self.logged()
        self.assertIn("too few bright ones: all taken for the shadow", text[0])

    def test_a_region_of_the_map(self):
        s = self.s
        s.set_patterns(self.specimen())
        s.configure(**self.SET, roi_x=2, roi_y=3, roi_w=4, roi_h=5)
        whole = s.score_mask(full=True)
        np.testing.assert_array_equal(whole, circle(H, W))
        self.assertTrue(self.logged()[1])
        # three walls: their own shadow, which the whole map passes over
        s.configure(mask_region_x=21, mask_region_y=5, mask_region_w=3, mask_region_h=1)
        walls = self.check(1)
        text, _ = self.logged()
        self.assertIn("from 3 patterns of the region 3 × 1 at column 21, row 5", text[0])
        # one that reaches over the map's edge is cut to it; the level and the growing read nothing
        s.configure(mask_region_x=0, mask_region_y=0, mask_region_w=16, mask_region_h=1000)
        np.testing.assert_array_equal(s.score_mask(full=True), whole)
        text, reads = self.logged()
        self.assertIn("from 512 patterns of the region 16 × 32 at column 0, row 0", text[0])
        self.assertTrue(reads)
        for kw in (dict(mask_shadow_level=0.4), dict(mask_grow=2), dict(mask_dead=True), dict(roi_w=6),
                   dict(mask_shadow_level=0.5, mask_grow=1, mask_dead=False)):
            s.configure(**kw)
            s.score_mask(full=True)
            self.assertFalse(self.logged()[1], str(kw))
        # the region of interest is another
        self.assertEqual([s.settings[k] for k in ("roi_x", "roi_y", "roi_w", "roi_h")], [2, 3, 6, 5])
        s.configure(mask_region_w=0)
        np.testing.assert_array_equal(s.score_mask(full=True), whole)
        self.assertTrue(self.logged()[1])
        s.configure(mask_region_x=21, mask_region_y=5, mask_region_w=3, mask_region_h=1)
        np.testing.assert_array_equal(s.score_mask(full=True), walls)
        # a new scan starts at the whole map
        s.set_patterns(self.specimen())
        self.assertEqual([s.settings[f"{of}_{k}"] for of in ("roi", "mask_region") for k in "xywh"], [0] * 8)
        np.testing.assert_array_equal(s.score_mask(full=True), whole)
        # (the one-call functions set it after opening, as they do the region of interest)
        p = ze.load_patterns(self.specimen(), [0], processed=True, **self.SET, mask_region_x=21, mask_region_y=5, mask_region_w=3, mask_region_h=1)
        np.testing.assert_array_equal(p[0] != 0, walls)

    def test_found_anew_for_every_scan(self):
        s = self.s
        for corner in (0, 1):
            s.set_patterns(self.patterns(corner)[0].astype(np.float32))
            s.configure(**self.SET)
            self.assertLess(int(self.check(corner).sum()), int(circle(H, W).sum()))
        s.set_patterns(self.patterns()[0].astype(np.float32))
        s.configure(**self.SET)
        np.testing.assert_array_equal(s.score_mask(full=True), circle(H, W))
        # a toy scan (no shadow; bands as strong as a recorded pattern's) in place of one with a shadow
        s.set_patterns(self.patterns(0)[0].astype(np.float32))
        s.configure(**self.SET)
        self.check(0)
        s.add_phase(NI)
        s.set_geometry(pc=PC, sample_tilt_deg=70, detector_tilt_deg=0, px_um=70 * 8, step_x_um=20, step_y_um=20)
        s.synthesize(toy_rows=4, toy_cols=5, toy_height=H, toy_width=W, toy_grains=3, toy_contrast=0.2)
        s.configure(**self.SET)
        np.testing.assert_array_equal(s.score_mask(full=True), circle(H, W))

    @unittest.skipUnless(h5py, "needs h5py")
    def test_the_stored_background_has_no_say(self):
        # a background taken elsewhere, without the shadow, on both kinds of a file's patterns:
        # the unprocessed ones shadowed on the left, the processed ones on the right
        with tempfile.TemporaryDirectory(prefix="zebsdsolve-mask-") as tmp:
            path = Path(tmp) / "scan.h5oina"
            clean = self.patterns()[0].mean((0, 1))
            left, right = (self.patterns(c)[0].reshape(-1, H, W) for c in (0, 1))
            with h5py.File(path, "w") as f:
                g = f.create_group("1/EBSD")
                h, d = g.create_group("Header"), g.create_group("Data")
                h.create_dataset("Y Cells", data=[self.ROWS])
                h.create_dataset("X Cells", data=[self.COLS])
                h.create_dataset("Processed Static Background", data=np.clip(clean / 12, 0, 255).astype(np.uint8))
                h.create_dataset("Unprocessed Static Background", data=clean.astype(np.int16))
                d.create_dataset("Processed Patterns", data=np.clip(right / 12, 0, 255).astype(np.uint8))
                d.create_dataset("Unprocessed Patterns", data=left.astype(np.int16))
            for kind, corner in (("unprocessed", 0), ("processed", 1), ("unprocessed", 0)):
                self.s.configure(stored_patterns=kind)
                self.s.open(path)
                self.assertTrue(self.s.scan["has_background"])
                self.s.configure(**self.SET)
                self.check(corner)
            self.s.configure(stored_patterns="processed")


def _blur1(a, sigma, axis, power, trunc):
    """Correlation along an axis with g(d)·d^power, g the Gaussian of sigma out to trunc·sigma,
    zero outside the image."""
    r = int(max(1, np.ceil(trunc * sigma)))
    d = np.arange(-r, r + 1, dtype=np.float64)
    k = (np.exp(-d * d / (2 * sigma * sigma)) * d ** power)[::-1]
    return np.apply_along_axis(lambda v: np.convolve(v, k)[r:r + len(v)], axis, a)


def nc0(f, m, sigma, trunc=3.0):
    """The zeroth-order normalized convolution, blur(f · m) / blur(m) (the blurs before)."""
    b = lambda a: _blur1(_blur1(a, sigma, 1, 0, trunc), sigma, 0, 0, trunc)
    return b(np.where(m, f, 0.0)) / np.maximum(b(m.astype(np.float64)), 1e-300)


def chain0(p, m, dynamic, fine, coarse):
    """The processed pattern as the zeroth-order blurs made it (dynamic subtract, band pass,
    normalized over m)."""
    r = p.astype(np.float64)
    if dynamic:
        r = r - nc0(r, m, dynamic, 4.0)
    if coarse:
        r = nc0(r, m, fine) - nc0(r, m, coarse)
    r = np.where(m, r - r[m].mean(), 0.0)
    return r / np.sqrt((r * r).sum())


def near(invalid, r):
    """The pixels within r (Euclidean) of one in `invalid`."""
    h, w = invalid.shape
    out = np.zeros_like(invalid)
    pad = np.pad(invalid, r)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy * dy + dx * dx <= r * r:
                out |= pad[r + dy:r + dy + h, r + dx:r + dx + w]
    return out


class FirstOrder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = ze.Solver()

    @classmethod
    def tearDownClass(cls):
        cls.s.close()

    def run_on(self, pats, **kw):
        n, h, w = pats.shape
        self.s.set_patterns(pats.reshape(1, n, h, w))
        st = dict(binning=1, static_background="none", dynamic_background="none", dynamic_sigma=0.1, clahe=False, bandpass=False,
                  noise_weights=False, anscombe=False, nlpar=False, mask=False, mask_radius=1.0, mask_dead=True, mask_shadow=False,
                  mask_grow=1, mask_dead_grow=0)
        st.update(kw)
        self.s.configure(**st)
        return self.s.score_mask(full=True), np.stack([self.s.pattern(c, processed=True) for c in range(n)]).astype(np.float64)

    def test_a_plane_is_taken_away_exactly(self):
        # a plane plus noise, and the same noise on a level: what the blurs leave of either is
        # the same, up to a curved edge and a straight one at a slant (dead: 0 in every pattern)
        n = 100
        yy, xx = np.mgrid[:n, :n].astype(np.float64)
        dead = (xx ** 2 + (1.3 * yy) ** 2 < 45 ** 2) | (xx + 0.6 * (n - 1 - yy) < 25)
        noise = np.random.default_rng(1).normal(size=(n, n))
        pats = np.stack([1000 + 3 * xx - 2 * yy + noise, 1000 + noise])
        pats[:, dead] = 0
        pats = pats.astype(np.float32)
        band = ~dead & near(dead, 4)
        for name, kw in {"dynamic subtract (direct)": dict(dynamic_background="subtract", dynamic_sigma=0.05),
                         "dynamic subtract (wide)": dict(dynamic_background="subtract", dynamic_sigma=0.2),
                         "band pass (direct)": dict(bandpass=True, bp_fine=0.5, bp_coarse=6.0),
                         "band pass (wide)": dict(bandpass=True, bp_fine=1.0, bp_coarse=14.0)}.items():
            with self.subTest(name):
                m, (a, b) = self.run_on(pats, **kw)
                np.testing.assert_array_equal(m, ~dead)
                rms = float(np.sqrt((b[m] ** 2).mean()))
                diff = float(np.abs(a - b)[m].max()) / rms
                # the plain average, for the record: a band along the edges
                dyn = 100 * kw.get("dynamic_sigma", 0) if kw.get("dynamic_background") else 0
                z = [chain0(p, m, dyn, kw.get("bp_fine", 0), kw.get("bp_coarse", 0)) for p in pats]
                zd = float(np.abs(z[0] - z[1])[band].mean()) / rms
                print(f"  {name}: plane vs level, max |difference| {diff:.1e} of the rms (zeroth order: {zd:.2f} on average along the edges)", flush=True)
                self.assertLess(diff, 5e-3, name)
                self.assertGreater(zd, 0.05, name)

    def test_the_edge_stays_level_whatever_the_threshold(self):
        # a hump of light with Kikuchi-like bands and noise, shadowed softly over the top-left
        n = 100
        yy, xx = np.mgrid[:n, :n].astype(np.float64)
        rng = np.random.default_rng(3)
        hump = 1000 * np.exp(-((xx - 60) ** 2 + (yy - 60) ** 2) / (2 * 45.0 ** 2))
        lit = 0.15 + 0.85 / (1 + np.exp(-(np.hypot(xx, 1.2 * yy) - 30) / 8))
        pats = []
        for _ in range(4):
            t = np.zeros((n, n))
            for _ in range(6):
                th, off = rng.uniform(0, np.pi), rng.uniform(-50, 50)
                t += np.exp(-((xx - 50) * np.cos(th) + (yy - 50) * np.sin(th) - off) ** 2 / 8)
            pats.append(hump * lit * (1 + 0.1 * t) + rng.normal(scale=10, size=(n, n)))
        pats = np.stack(pats).astype(np.float32)
        chain = dict(dynamic_background="subtract", dynamic_sigma=0.3, bandpass=True, bp_fine=0.5, bp_coarse=6.0)
        # the masks: the smoothed average below a level × its 95th percentile, grown by one, as
        # dead pixels (what a masked pixel holds changes nothing), whatever finds a shadow
        sm = nc0(pats.mean(0), np.ones((n, n), bool), 1.5)
        top = np.sort(sm.ravel())[int(0.95 * (n * n - 1))]
        first, zeroth = [], []
        for level in (0.3, 0.4, 0.5, 0.6):
            dead = near(sm < level * top, 1)
            m, out = self.run_on(np.where(dead, 0, pats).astype(np.float32), mask_dead=True, **chain)
            np.testing.assert_array_equal(m, ~dead)
            self.assertGreater(int((~m).sum()), 500)
            band = m & near(~m, 4)
            inner = m & ~near(~m, 12)
            f = np.mean([p[band].mean() / p[inner].std() for p in out])
            z = np.mean([(q := chain0(p, m, 30, 0.5, 6))[band].mean() / q[inner].std() for p in pats])
            print(f"  level {level}: {(~m).sum()} masked; mean within 4 px of the edge / interior std: first order {f:+.2f}, zeroth {z:+.2f}", flush=True)
            first.append(f)
            zeroth.append(z)
        self.assertLess(max(abs(f) for f in first), 0.35)
        self.assertLess(max(abs(f) for f in first), 0.25 * min(abs(z) for z in zeroth))

    def test_far_from_any_edge_as_unmasked(self):
        # dead corners outside a circle of 85 pixels; scored in a circle of 19 about the middle,
        # beyond every blur's reach of the corners and the image's edge
        n = 160
        yy, xx = np.mgrid[:n, :n].astype(np.float64)
        rng = np.random.default_rng(5)
        dead = (yy - 79.5) ** 2 + (xx - 79.5) ** 2 > 85 ** 2
        hump = 500 + 800 * np.exp(-((xx - 70) ** 2 + (yy - 90) ** 2) / (2 * 50.0 ** 2))
        pats = np.stack([hump * (1 + 0.05 * rng.normal(size=(n, n))) for _ in range(2)])
        pats[:, dead] = 0
        pats = pats.astype(np.float32)
        # (the wide blur's spread stops 3 cells either side of a pixel, which leaves its weights a
        # mean offset of some 0.002 pixels the plain average carries and the fit takes away: there
        # the two differ by the background's slope times that)
        for name, kw, most in (("dynamic subtract (wide)", dict(dynamic_background="subtract", dynamic_sigma=0.08), 1e-4),
                               ("dynamic divide (direct)", dict(dynamic_background="divide", dynamic_sigma=0.05), 1e-5),
                               ("band pass (direct)", dict(bandpass=True, bp_fine=0.5, bp_coarse=6.0), 1e-5),
                               ("band pass (wide)", dict(bandpass=True, bp_fine=1.0, bp_coarse=12.5), 1e-4)):
            with self.subTest(name):
                m, on = self.run_on(pats, mask=True, mask_radius=0.24, **kw)
                self.assertEqual(int((~dead & m).sum()), int(m.sum()))
                _, off = self.run_on(pats, mask=True, mask_radius=0.24, mask_dead=False, **kw)
                d = float(np.abs(on - off).max())
                print(f"  {name}: masked vs unmasked in the middle, max |difference| {d:.1e} (values ~{np.abs(off[:, m]).mean():.1e})", flush=True)
                self.assertLess(d, most, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
