"""Тесты без сети и без LLM. Из корня: python -m unittest task2.test_quality"""

import unittest

import httpx

from task2.check_agent import ask, summarize
from task2.confidence import LocalSignal, local_signal
from task2.evaluate import calibrate, diversify
from task2.search import Corpus, Retrieved


class QualityTests(unittest.TestCase):
    def test_threshold(self):
        self.assertTrue(local_signal(Corpus(), "тест", []).weak())
        self.assertTrue(LocalSignal(False, 0, 0).weak(0))
        self.assertFalse(LocalSignal(True, 0.50, 2).weak())
        self.assertTrue(LocalSignal(True, 0.49, 3).weak())

    def test_calibration(self):
        rows = [dict(split="manual", mode="hybrid", answerable=a, qid=str(i),
                     coverage=c, top_chunks="x" if c else "")
                for i, (a, c) in enumerate([(True, .5), (True, 0), (False, .4), (False, .8)])]
        t, grid = calibrate(rows)
        self.assertEqual(t, .5)
        self.assertEqual(grid[10]["extra_false"], 0)
        self.assertEqual(grid[10]["false_refusals"], 1)
        self.assertEqual(grid[11]["extra_false"], 1)
        with self.assertRaises(ValueError):
            calibrate([{**rows[0], "split": "blind"}])

    def test_cap(self):
        hits = [Retrieved(doc_id=d, excerpt=str(i), score=9-i, rank=i)
                for i, d in enumerate("AAABBC", 1)]
        selected = diversify(hits, 2)
        self.assertEqual([x.doc_id for x in selected], list("AABBC"))
        self.assertEqual([x.rank for x in selected], [1, 2, 3, 4, 5])
        self.assertEqual(len(diversify(hits[:3], 1)), 3)

    def test_agent_status(self):
        with httpx.Client(base_url="http://127.0.0.1", transport=httpx.MockTransport(
                lambda req: httpx.Response(503, json={"status": "error"}))) as client:
            self.assertEqual(ask(client, {"question": "тест", "qid": "q1"})[0], "error")
        stats = summarize([dict(status=s, answerable=a) for s, a in
                           [("insufficient_evidence", 0), ("answered", 1),
                            ("insufficient_evidence", 1), ("error", 0)]])
        self.assertEqual(stats["refusal_recall"], 1)
        self.assertEqual(stats["refusal_precision"], .5)
        self.assertEqual(stats["errors"], 1)


if __name__ == "__main__":
    unittest.main()
