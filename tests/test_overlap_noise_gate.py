"""The overlap noise gate's per-cell chance level on fixed-seed synthetic nickel.

Each residual round measures v, the mean squared NCC of the phase's templates at
fixed random orientations against the residual; an added component must explain
min(1, 64 * max(1/N, v)) of the smaller model's SSE. White noise gives v ~ 1/N;
spatially correlated noise raises v and the gate with it (audit O-N1).
"""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from zebsdsolve import Solver, OVERLAP_CHANCE_DRAWS

# The gate passes the two-SD upper bound of each cell's estimate (overlap_profile.chance_bound).
CHANCE_BOUND = 1 + 2 * np.sqrt(2 / OVERLAP_CHANCE_DRAWS)

PC = (.5, .3, .55)


def unit(x):
    x = np.asarray(x, np.float64)
    x = x - x.mean(axis=(-2, -1), keepdims=True)
    return x / np.sqrt((x * x).sum(axis=(-2, -1), keepdims=True))


def smooth(a, sigma):
    """Separable Gaussian blur (reflect padding), sigma in pixels; 0 leaves white noise."""
    if sigma == 0:
        return a
    r = int(np.ceil(4 * sigma))
    x = np.arange(-r, r + 1)
    k = np.exp(-x * x / (2 * sigma * sigma))
    k /= k.sum()
    for axis in (-1, -2):
        a = np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode='reflect'), k, 'valid'), axis, a)
    return a


def random_quaternions(rng, n):
    q = rng.normal(size=(n, 4))
    return (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)


def round_chance(result):
    """chance_ncc of each searched residual round, keyed by (cell, branch, order, attempt)."""
    rounds = {}
    for e in result['profile_events']:
        if e['order'] >= 2:
            rounds[(e['cell'], e['branch'], e['order'], e['attempt'])] = e['chance_ncc']
    return rounds


class ChanceGate(unittest.TestCase):
    def solver(self, size, n, batch=8):
        s = Solver()
        self.addCleanup(s.close)
        s.configure(static_background='none', dynamic_background='none', mask=False, clahe=False, master_smooth=0,
                    bandwidth=64, refine_iters=16, batch=batch, binning=1, full_resolution='none', method='spherical')
        s.add_phase(ROOT / 'testdata/nickel/Ni_master_20kV.npz')
        s.set_patterns(np.zeros((1, n, size, size), np.float32))
        s.set_geometry(pc=PC, sample_tilt_deg=70, detector_tilt_deg=0, px_um=560 * 48 / size, step_x_um=0, step_y_um=0)
        return s

    def null(self, size, sigma, n, batch=8):
        """One crystal at primary NCC 0.7 plus white (sigma 0) or smoothed noise."""
        s = self.solver(size, n, batch)
        rng = np.random.default_rng(20261207)
        base = unit(s.simulate(random_quaternions(rng, n), cells=[0] * n))
        noise = unit(smooth(rng.normal(size=(n, size, size)), sigma))
        patterns = (base + np.sqrt(1 / .7 ** 2 - 1) * noise).astype(np.float32)
        s.set_patterns(patterns[None])
        return s, patterns

    def test_white_null_publishes_one_crystal_and_measures_one_over_n(self):
        s, _ = self.null(60, 0, 32)
        result = s.overlap_cells(np.arange(32), max_components=2)
        self.assertEqual(int((result['retained_order'] == 2).sum()), 0)
        self.assertEqual(result['selection_version'], 4)
        self.assertEqual(result['chance_draws'], OVERLAP_CHANCE_DRAWS)
        chance = np.array(list(round_chance(result).values()), np.float64)
        self.assertEqual(len(chance), 32)
        self.assertTrue(np.all(np.isfinite(chance)))
        mean = float(np.mean(chance ** 2) * 60 * 60)
        self.assertGreaterEqual(mean, .9)
        self.assertLessEqual(mean, 1.15)
        # Order-1 events have no residual round.
        self.assertTrue(all(np.isnan(e['chance_ncc']) for e in result['profile_events'] if e['order'] == 1))

    def test_correlated_null_publishes_one_crystal(self):
        for size, sigma, n in ((60, 1, 32), (120, 2, 16)):
            with self.subTest(size=size, sigma=sigma):
                s, _ = self.null(size, sigma, n)
                result = s.overlap_cells(np.arange(n), max_components=2)
                self.assertEqual(int((result['retained_order'] == 2).sum()), 0)
                # Smoothing raises the chance level well above white noise's 1/N.
                chance = np.array(list(round_chance(result).values()))
                self.assertGreater(float(np.median(chance ** 2) * size * size), 2)
                # Ungated, the noise is still taken for a second crystal in every cell.
                ungated = s.overlap_cells(np.arange(n), max_components=2, noise_gate=0)
                self.assertEqual(int((ungated['retained_order'] == 2).sum()), n)

    def test_pairs_keep_their_second_crystal(self):
        size, n = 60, 16
        s = self.solver(size, n)
        rng = np.random.default_rng(11)
        q = random_quaternions(rng, 2 * n)
        base = unit(s.simulate(q, cells=[0] * (2 * n)))
        for sigma in (0, 1):
            noise = unit(smooth(rng.normal(size=(n, size, size)), sigma))
            for a, b in ((.8, .6), (.95, .3)):
                with self.subTest(sigma=sigma, pair=(a, b)):
                    s.set_patterns((a * base[:n] + b * base[n:] + .5 * noise).astype(np.float32)[None])
                    result = s.overlap_cells(np.arange(n), max_components=2)
                    np.testing.assert_array_equal(result['retained_order'], 2)
                    for cell in range(n):
                        error = np.degrees(s.disorientation(result['quaternions'][cell], np.tile(q[n + cell], (2, 1))))
                        self.assertLess(float(error.min()), 2)
                    if sigma == 0:
                        # Never below the former white-noise gate: 64 / N of the single's SSE.
                        explained = (1 - result['sse'] / result['best_single_sse']) * size * size
                        self.assertTrue(np.all(explained >= 64), explained)

    def test_many_null_cells_keep_the_margin(self):
        # 256 cells: the estimate's scatter between cells (about sqrt(2/R)) must not
        # let a low estimate admit noise; the bound keeps the twofold margin.
        size, n = 60, 256
        for sigma in (0, .5):
            with self.subTest(sigma=sigma):
                s, _ = self.null(size, sigma, n, batch=32)
                gated = s.overlap_cells(np.arange(n), max_components=2)
                self.assertEqual(int((gated['retained_order'] == 2).sum()), 0)
                ungated = s.overlap_cells(np.arange(n), max_components=2, noise_gate=0)
                chance = {key[0]: v for key, v in round_chance(ungated).items() if key[1:] == (0, 2, 0)}
                v_gate = np.maximum(1 / size ** 2, CHANCE_BOUND * np.array([chance[c] for c in range(n)]) ** 2)
                explained = 1 - ungated['sse'] / ungated['best_single_sse']
                worst = float((explained / v_gate).max())
                print(f'\n{n} null cells sigma {sigma}: max explained / v_gate {worst:.1f} (gate needs 64)')
                self.assertLess(worst, 64)

    def test_chance_is_independent_of_batch_and_cell_order(self):
        size, n = 60, 12
        reference = None
        for batch, order in ((1, np.arange(n)), (8, np.arange(n)), (8, np.random.default_rng(5).permutation(n))):
            s, _ = self.null(size, 1, n, batch)
            result = s.overlap_cells(order, max_components=2)
            chance = {key[0]: v for key, v in round_chance(result).items() if key[1:] == (0, 2, 0)}
            rows = np.argsort(order)
            payload = dict(order=result['retained_order'][rows], sse=result['sse'][rows],
                           quaternions=result['quaternions'][rows], chance=np.array([chance[c] for c in range(n)]))
            if reference is None:
                reference = payload
                continue
            for key, value in payload.items():
                np.testing.assert_array_equal(value, reference[key], err_msg=f'{key} batch {batch}')


if __name__ == '__main__':
    unittest.main()
