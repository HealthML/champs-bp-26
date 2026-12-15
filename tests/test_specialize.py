"""Checks of the specialisation code on synthetic data (no CHAMPS files needed)."""

import unittest

import numpy as np
import torch

from bp26.specialize import finetune
from bp26.specialize.probe import fit_linear, macro_auc
from bp26.specialize.slide_level import erase
from bp26.specialize.tile_level import compress


class ProbeTest(unittest.TestCase):
    def test_probe_recovers_a_linear_label_and_ignores_masked_cells(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(400, 8)).astype(np.float32)
        y = (x[:, :2] > 0).astype(np.float32)
        mask = np.ones_like(y)
        mask[:200, 1] = 0
        y[:200, 1] = 1 - y[:200, 1]  # wrong labels, but masked out
        w, b = fit_linear(x, y, mask, l2=0.01)
        self.assertGreater(macro_auc(y[200:], np.ones((200, 2)), x[200:] @ w + b), 0.97)

    def test_erasure_removes_the_group_mean_difference(self):
        import pandas as pd

        rng = np.random.default_rng(0)
        site = np.repeat(["a", "b"], 200)
        x = rng.normal(size=(400, 6)) + (site == "a")[:, None] * 2.0
        frame = pd.DataFrame({"site": site})
        out = erase(["site"])(frame, x)(frame, x)
        gap = np.abs(out[site == "a"].mean(0) - out[site == "b"].mean(0)).max()
        self.assertLess(gap, 1e-3)


class FinetuneTest(unittest.TestCase):
    def test_lora_starts_as_identity_and_can_be_switched_off(self):
        torch.manual_seed(0)
        layer = finetune.LoRA(torch.nn.Linear(6, 4), rank=2)
        x = torch.randn(3, 6)
        self.assertTrue(torch.equal(layer(x), layer.base(x)))
        torch.nn.init.normal_(layer.up.weight)
        self.assertFalse(torch.allclose(layer(x), layer.base(x)))
        layer.enabled = False
        self.assertTrue(torch.equal(layer(x), layer.base(x)))

    def test_loader_returns_every_item_once(self):
        finetune.FT["workers"] = 3
        data = [(i, torch.full((2,), float(i))) for i in range(10)]
        seen = torch.cat([batch[0] for batch in finetune.loader(data, 4, shuffle=False)])
        self.assertEqual(sorted(seen.tolist()), list(range(10)))
        dropped = sum(len(batch[0]) for batch in finetune.loader(data, 4, shuffle=True))
        self.assertEqual(dropped, 8)

    def test_stain_jitter_of_zero_strength_keeps_the_tile(self):
        x = torch.rand(2, 3, 8, 8).clamp(min=0.05)
        self.assertTrue(torch.allclose(finetune.stain_jitter(x, 0.0), x, atol=1e-4))
        self.assertFalse(torch.allclose(finetune.stain_jitter(x, 0.2), x, atol=1e-4))


class CompressTest(unittest.TestCase):
    def test_pca_and_rounding_keep_shape_and_the_main_axis(self):
        torch.manual_seed(0)
        signal = torch.randn(40, 6, 1) * 5
        tiles = (signal * torch.ones(12) + 0.1 * torch.randn(40, 6, 12)).half()
        small = compress(tiles, list(range(30)), dim=2, bits=8)
        self.assertEqual(small.shape, (40, 6, 2))
        first = torch.corrcoef(torch.stack([small[..., 0].float().flatten(), signal.flatten()]))
        self.assertGreater(first[0, 1].abs().item(), 0.99)
        self.assertEqual(
            set(compress(tiles, list(range(30)), 0, 1).unique().tolist()) - {0.0}, {-1.0, 1.0}
        )


if __name__ == "__main__":
    unittest.main()
