"""Verifica o contrato YAML, os ambientes separados e o uso do canal no MARLSafe."""
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import yaml

from channels.channel_source import ChannelSource, _worker, prepare_config
from channels.radio import Link

ROOT = Path(__file__).resolve().parent
CONFIG = yaml.safe_load(
    (ROOT / "env_config" / "industrial_sionna.yml").read_text(encoding="utf8")
)


class TestSources(unittest.TestCase):
    def test_modes_and_defaults(self):
        self.assertEqual(ChannelSource.parse(None, ROOT), ChannelSource())
        for cfg in [
            dict(model="wrong"),
            dict(generation_mode="online"),
            dict(cache=True),
            dict(cache="false"),
            dict(scenario="DH"),
            dict(seed=-1),
            dict(seed=True),
            dict(seeds=1),
        ]:
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                ChannelSource.parse(cfg, ROOT)
        cfg = dict(
            CONFIG["channel"],
            model="sionna",
            generation_mode="online",
            cache=False,
        )
        src = ChannelSource.parse(cfg, ROOT)
        link = Link.from_yaml(CONFIG["basestations"], CONFIG["radio"])
        src.validate(link, 100, 250, 1000)
        for size, tti, steps in [
            (99, 250, 1000),
            (100, 1000, 1000),
            (100, 250, 1001),
        ]:
            with self.assertRaises(ValueError):
                src.validate(link, size, tti, steps)
        base = dict(CONFIG["basestations"], bandwidths=[10000000])
        with self.assertRaisesRegex(ValueError, "100 MHz"):
            src.validate(Link.from_yaml(base, CONFIG["radio"]), 100, 250, 1000)

    def test_cli_paths(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ):
            root = Path(tmp)
            (root / "env_config").mkdir()
            path = root / "env_config" / "demo.yml"
            cfg = dict(
                model="sionna", scenario="InF-SH", generation_mode="online"
            )
            path.write_text(yaml.safe_dump(dict(channel=cfg)), encoding="utf8")
            self.assertEqual(
                prepare_config(root, "demo", None, [1]), (path, None)
            )
            with self.assertRaisesRegex(ValueError, "sem cache"):
                prepare_config(root, "demo", root, [1])
            cfg["generation_mode"] = "offline"
            path.write_text(yaml.safe_dump(dict(channel=cfg)), encoding="utf8")
            target = root / "InF-SH"
            target.mkdir()
            (target / "sim_71.mat").touch()
            self.assertEqual(
                prepare_config(root, "demo", root, [71]), (path, target)
            )
            with self.assertRaises(FileNotFoundError):
                prepare_config(root, "demo", target, [72])
            with self.assertRaises(ValueError):
                prepare_config(root, "demo", root / "InF-DH", [71])

    @unittest.skipUnless(
        os.environ.get("TESTE_SIONNA") == "1", "Integração opcional em CPU"
    )
    def test_same_episode(self):
        from avaliar_atrasos_local import evaluate
        from test_tti import DummyPolicy

        from agents.marl_safe import MARLSafe

        spaces = MARLSafe.get_action_space()
        policies = {
            "inter_slice_sched": DummyPolicy(
                spaces["player_0"], np.array([-0.4, -0.2, -0.4])
            ),
            "intra_slice_sched": DummyPolicy(spaces["player_1"], 0),
        }
        with TemporaryDirectory() as tmp, patch(
            "avaliar_atrasos_local.ROOT", Path(tmp)
        ), patch.dict(os.environ):
            root = Path(tmp)
            os.environ.pop("SIONNA_CHANNEL_DIR", None)
            (root / "env_config").mkdir()

            def run(mode, cache, idx):
                cfg = dict(
                    CONFIG,
                    channel=dict(
                        model="sionna",
                        scenario="InF-DH",
                        generation_mode=mode,
                        seed=10,
                        directory="dados",
                        positions_dir=None,
                        cache=cache,
                    ),
                )
                (root / "env_config" / "demo.yml").write_text(
                    yaml.safe_dump(cfg), encoding="utf8"
                )
                evaluate(
                    policies,
                    idx - 1,
                    15,
                    1,
                    12,
                    root,
                    rotate_rr=True,
                    config_name="demo",
                )
                with np.load(
                    root / f"sim_{idx}.npz", allow_pickle=False
                ) as obs:
                    tag = json.loads(str(obs["channel_source_json"]))
                    self.assertEqual(tag["index"], idx)
                    self.assertEqual(obs["mcs_per_ue"].shape, (12, 100))
                    self.assertTrue((obs["capacity_bits"] > 0).any())
                    return tag["origin"], [
                        obs[k]
                        for k in (
                            "mcs_per_ue",
                            "capacity_bits",
                            "pkt_incoming",
                            "inter_observed",
                            "served_bits",
                        )
                    ]

            self.addCleanup(_worker.close)
            origin, reference = run("online", False, 1)
            self.assertEqual(origin, "memory")
            self.assertFalse((root / "dados").exists())
            for mode, cache, expected in [
                ("online", True, "cache_write"),
                ("online", True, "cache_hit"),
                ("offline", False, "file"),
            ]:
                origin, data = run(mode, cache, 1)
                self.assertEqual(origin, expected)
                for x, y in zip(data, reference):
                    np.testing.assert_array_equal(x, y)
            bad = ChannelSource.parse(
                dict(
                    model="sionna",
                    generation_mode="online",
                    cache=True,
                    directory="dados",
                    seed=11,
                ),
                root,
            )
            with self.assertRaisesRegex(ValueError, "seedMaster"):
                bad.load(1)
            self.assertEqual(len(list(root.rglob("*.mat"))), 1)


if __name__ == "__main__":
    unittest.main()
