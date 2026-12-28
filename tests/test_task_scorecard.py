import unittest

from harness.map_llama_bench import empty_scorecard
from harness.task_scorecard import task_scorecard


class TaskScorecard(unittest.TestCase):
    def setUp(self):
        self.card = empty_scorecard()
        self.card["run"].update(run_id="run", passed=True, catalog_id="fixture",
                                device_id="host", class_id="class")
        self.window = dict(run_id="run", backend="cuda-jetson", runner_version="r1",
                           sustained=True, stub=False, task="vision", unit="frames")

    def reduce(self, workload, *samples, **updates):
        rows = [dict(phase="measured", elapsed_ms=500, **sample) for sample in samples]
        return task_scorecard(self.card, dict(self.window, workload=workload, samples=rows, **updates))

    def test_vision(self):
        result = self.reduce("classification", dict(count=1, correct=1), dict(count=3, correct=1))
        self.assertEqual(result["throughput"], {"frames_per_second": 4})
        self.assertEqual(result["quality"], {"top1_accuracy": 0.5})
        self.assertNotIn("passed", result)
        result = self.reduce("detection", dict(count=2, true_positives=3,
                                              false_positives=1, false_negatives=3))
        self.assertEqual(result["quality"], {"precision": 0.75, "recall": 0.5})
        result = self.reduce("ocr", dict(count=1, substitutions=0, insertions=0,
                                         deletions=0, reference_characters=0))
        self.assertIsNone(result["quality"]["character_error_rate"])

    def test_speech_and_embedding(self):
        result = self.reduce("whisper", dict(count=1.5, substitutions=1, insertions=1,
                                             deletions=0, reference_words=8),
                             task="speech", unit="audio_seconds")
        self.assertEqual(result["throughput"], {"audio_seconds_per_second": 3})
        self.assertEqual(result["quality"], {"word_error_rate": 0.25})
        result = self.reduce("embedding", dict(count=4, hits_at_1=3),
                             task="embedding", unit="embeddings")
        self.assertEqual(result["quality"], {"retrieval_hit_rate_at_1": 0.75})
        self.assertEqual(result["throughput"], {"embeddings_per_second": 8})

    def test_wrong_task_or_counter(self):
        with self.assertRaises(ValueError):
            self.reduce("whisper", dict(count=1))
        for correct in (True, -1, 3):
            with self.assertRaises(ValueError):
                self.reduce("classification", dict(count=2, correct=correct))
