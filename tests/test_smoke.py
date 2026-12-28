"""Synthetic input tests for the four-phase decoder and the C1 streaming API."""
import sys
import unittest
from pathlib import Path

import numpy as np

MAIN = Path(__file__).resolve().parents[1] / "src" / "main"
sys.path[:0] = [str(MAIN / name) for name in
                ("e2_frozen_slip_tcn", "e3_frozen_slip_adapter_tcn", "canoe_fusion_realtime")]


class TestInterfaces(unittest.TestCase):
    def test_decoder(self):
        import torch
        from model_v2 import FrozenTokenTCN
        from model_four import E3AdapterTCN

        torch.manual_seed(42)
        x = torch.randn(1, 768, 50)
        with torch.no_grad():
            for model in (FrozenTokenTCN(), E3AdapterTCN()):
                logits = model.eval()(x)
                self.assertEqual(tuple(logits.shape), (1, 4, 400))
                self.assertTrue(torch.isfinite(logits).all())

    def test_stationary(self):
        from fusion import Fusion

        sensor = Fusion("guarded")
        gyro = np.zeros((100, 3))
        acc = np.tile([0.0, 0.0, 9.81], (100, 1))
        events = []
        for _ in range(15):
            events.extend(sensor.feed(gyro, acc))
        self.assertEqual([event["kind"] for event in events], ["end_warmup"])
        self.assertTrue(np.isnan(events[0]["raw_spm"]))
        self.assertTrue(np.isnan(events[0]["display_spm"]))
        self.assertEqual(sensor.i, 1500)
        with self.assertRaises(ValueError):
            sensor.feed(gyro, acc[:-1])


if __name__ == "__main__":
    unittest.main()
