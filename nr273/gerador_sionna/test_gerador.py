"""Testes curtos, sem treino, sem tráfego e sem armazenar uma campanha de canais."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import gerar as g
import numpy as np
import torch
from scipy.io import loadmat, savemat
from sionna.phy.channel import cir_to_ofdm_channel


class TestIndustrial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_paired_topology(self):
        req = g.Request("SH", 71)
        p, v = g.geometry(req)
        q, w = g.geometry(replace(req, scenario="DH"))
        np.testing.assert_array_equal(p, q)
        np.testing.assert_array_equal(v, w)
        self.assertFalse(
            np.array_equal(p, g.geometry(replace(req, index=72))[0])
        )
        np.testing.assert_allclose(np.linalg.norm(v, axis=1) * 3.6, 3)
        end = p + v * g.DT * req.steps
        self.assertTrue(((end >= 0) & (end <= g.HALL)).all())
        np.testing.assert_allclose(
            g.FREQ, np.arange(-49.5, 50, 1) * 1e6, atol=1e-7
        )
        self.assertEqual(g.metadata(req)["numOfTTIs"], 1000)

    def test_input(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            arr = np.array([[11.0, 48.0], [5.0, 11.0], [1.5, 1.5]])
            savemat(p / "sim_1.mat", dict(posUEs=arr))
            req = g.Request("SH", 1, users=2, positions=p)
            np.testing.assert_array_equal(g.geometry(req)[0], arr.T)
            with self.assertRaises(ValueError):
                g.geometry(replace(req, users=3))
            arr[0, 0] = 100
            savemat(p / "sim_1.mat", dict(posUEs=arr))
            with self.assertRaises(ValueError):
                g.geometry(req)
            for kw in [
                dict(chunk=0),
                dict(index=0),
                dict(scenario="UMi"),
                dict(steps=1001),
            ]:
                with self.assertRaises(ValueError):
                    replace(req, **kw)

    @torch.inference_mode()
    def test_doppler_and_ofdm(self):
        for scenario in ("SH", "DH"):
            req = g.Request(scenario, 3, users=6, steps=24, chunk=5)
            geometry = g.geometry(req)
            a, tau, los = g.cir(req, *geometry)
            ref, tau0, los0 = g.cir(replace(req, chunk=25), *geometry)
            np.testing.assert_array_equal(los, los0)
            torch.testing.assert_close(tau, tau0, rtol=0, atol=0)
            self.assertLess(
                float(torch.linalg.norm(a - ref) / torch.linalg.norm(ref)),
                2e-6,
            )
            h = g.frequency_response(a, tau)
            h0 = cir_to_ofdm_channel(
                torch.tensor(g.FREQ, dtype=torch.float32),
                ref,
                tau0,
                normalize=False,
            )
            h0 = h0[0, :, 0, 0].permute(1, 0, 3, 2).numpy()
            self.assertLess(
                np.linalg.norm(h0 - h[0]) / np.linalg.norm(h0), 5e-6
            )
            self.assertGreater(np.max(abs(h[..., 0] - h[..., -1])), 0)
            self.assertGreater(np.max(abs(h[..., 0, :] - h[..., -1, :])), 0)

    @torch.inference_mode()
    def test_nr273(self):
        req = g.Request("DH", 71, users=4, steps=9, chunk=5, grid="nr273")
        self.assertEqual(req.seeds(), replace(req, grid="legacy100").seeds())
        freq = g.metadata(req)["frequencyOffsetsHz"]
        np.testing.assert_array_equal(freq, np.arange(-136, 137) * 360000)
        a, tau, _ = g.cir(req, *g.geometry(req))
        h = g.frequency_response(a, tau, req.grid)
        ref = cir_to_ofdm_channel(
            torch.tensor(freq, dtype=torch.float32), a, tau, normalize=False
        )
        ref = ref[0, :, 0, 0].permute(1, 0, 3, 2).numpy()
        self.assertEqual(h.shape, (1, 4, 4, 273, 10))
        self.assertLess(np.linalg.norm(ref - h[0]) / np.linalg.norm(ref), 7e-6)

    def test_mat_and_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            req = g.Request("DH", 3, users=7, steps=9, chunk=4)
            out = g.generate(root, req)
            path = root / "InF-DH" / "sim_3.mat"
            self.assertEqual(Path(out["arquivo"]), path)
            mat = loadmat(path)
            self.assertEqual(mat["H"].shape, (1, 4, 7, 100, 10))
            self.assertEqual(mat["H"].dtype, np.complex64)
            self.assertEqual(mat["posUEs"].shape, (3, 7))
            self.assertEqual(mat["losUEs"].size, 7)
            cfg = mat["configChannel"]
            for name, val in dict(
                carrierFreq=6e9,
                bandwidth=1e8,
                ttiDuration=0.00025,
                numOfTxAntEle=4,
                numOfRxAntEle=1,
                numTotalOfRBs=100,
                numOfUEs=7,
                widthRB=1e6,
            ).items():
                self.assertEqual(cfg[name][0, 0].item(), val)
            with self.assertRaises(FileExistsError):
                g.generate(root, req)
            self.assertEqual(path.stat().st_size, out["tamanho_bytes"])


if __name__ == "__main__":
    unittest.main()
