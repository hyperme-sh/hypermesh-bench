import unittest

from harness.fleet_observation import observation
from harness.map_llama_bench import empty_scorecard


class Handoff(unittest.TestCase):
    def setUp(self):
        self.card = empty_scorecard()
        self.card["run"].update(run_id="fixture", passed=True)
        self.window = dict(stub=False, run_id="fixture", backend="cuda-jetson", runner_version="r1",
                           sustained=True, task="chat", unit="tokens",
                           samples=[dict(phase="measured", elapsed_ms=250, count=5),
                                    dict(phase="measured", elapsed_ms=750, count=7)])

    def test_tasks(self):
        for task, unit in [("chat", "tokens"), ("vision", "frames"),
                           ("speech", "audio_seconds"), ("embedding", "embeddings")]:
            out = observation(self.card, dict(self.window, task=task, unit=unit))
            self.assertEqual((out["metric"], out["rate"], out["sample_ms"], out["samples"]),
                             (unit + "_per_second", 12, 1000, 2))
            self.assertNotIn("signature", out)

    def test_rejections(self):
        for update in [dict(stub=True), dict(unit="frames"), dict(backend="unsupported"), dict(run_id="other"),
                       dict(samples=[]), dict(runner_version=""), dict(sustained=False),
                       dict(samples=[dict(phase="warmup", elapsed_ms=1, count=1)]),
                       dict(samples=[dict(phase="measured", elapsed_ms=0, count=1)])]:
            with self.assertRaises(ValueError):
                observation(self.card, dict(self.window, **update))
        for section, key, value in [("harness", "stub", True), ("run", "passed", False)]:
            with self.assertRaises(ValueError):
                observation(dict(self.card, **{section: {key: value}}), self.window)
        del self.window["samples"]
        with self.assertRaises(KeyError):
            observation(self.card, self.window)
