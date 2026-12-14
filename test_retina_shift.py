from unittest import TestCase

import numpy as np
import torch

from retina_shift import calibrate, statistics, transform


class ExperimentTests(TestCase):
    def test_known_perfect_ranking_and_deferral(self):
        result = statistics(np.array([0.2, 0.8]), np.array([0, 1]), np.array([True, False]))
        self.assertEqual((result["coverage"], result["error"], result["auroc"]), (0.5, 0.0, 1.0))

    def test_underexposure_does_not_change_shape(self):
        image = np.full((1, 64, 64, 3), 100, dtype=np.uint8)
        dark = transform(image, "underexposed")
        self.assertEqual(dark.shape, image.shape)
        self.assertTrue(np.all(dark < image))

    def test_overconfident_logits_select_temperature_above_one(self):
        self.assertGreater(calibrate(torch.tensor([10., -10., 10., -10.]), np.array([1, 0, 0, 1])), 1)
