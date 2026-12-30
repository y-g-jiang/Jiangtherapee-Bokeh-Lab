import unittest

import numpy as np

from tools.blind_noise import estimate


class BlindNoiseTest(unittest.TestCase):
    def test_recovers_variance_with_cfa_colour_and_texture(self):
        rng = np.random.default_rng(71032)
        levels = np.geomspace(.001, .65, 12)
        signal = np.broadcast_to(np.repeat(levels, 64), (640, 768)).copy()
        signal[::2, ::2] *= 1.2
        signal[1::2, 1::2] *= .65
        y, x = np.indices((96, signal.shape[1]))
        signal[:96] += .03 * ((x + y) % 3 == 0)
        shot, read = .00045, 1.6e-6
        raw = (rng.poisson(signal / shot) * shot
               + rng.normal(0, np.sqrt(read), size=signal.shape)).astype(np.float32)
        raw = np.rint(raw * 4096) / 4096

        fitted, diagnostics = estimate(raw)
        expected = shot * levels + read
        measured = fitted[0] * levels + fitted[1]
        self.assertGreater(fitted[0], 0)
        self.assertGreater(fitted[1], 0)
        self.assertGreater(diagnostics['bins'], 8)
        self.assertLess(np.median(np.abs(measured / expected - 1)), .15)

    def test_narrow_exposure_uses_a_constant_variance(self):
        rng = np.random.default_rng(102)
        raw = rng.normal(.03, .002, (320, 320)).astype(np.float32)
        fitted, diagnostics = estimate(raw)
        self.assertEqual(fitted[0], 0.)
        self.assertGreater(diagnostics['tiles'], 0)
        self.assertAlmostEqual(float(fitted[1]) / .002 ** 2, 1., delta=.2)
