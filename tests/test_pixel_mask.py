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

    python tests/test_pixel_mask.py     (a checkout after `zig build`)
"""
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
try:
    import zebsdsolve as ze
except ImportError:
    sys.path.insert(0, str(ROOT / "python"))
    import zebsdsolve as ze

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
        # reduced by 2: stored rows 28–31 lie in reduced rows 14 and 15
        self.base(binning=2)
        red = np.zeros((30, 30), bool)
        red[14:16, :] = True
        red[:, 14:16] = True
        np.testing.assert_array_equal(self.s.score_mask(full=False), circle(30, 30) & ~red)
        self.base(mask_dead=False)
        np.testing.assert_array_equal(self.s.score_mask(full=True), circle(H, W))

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
