import itertools
import math
import unittest

import numpy as np

from src.alignment import compute_cer, edit_distance, monotonic_align, normalize_text
from src.build_candidates import build_utterance_candidates
from src.ctc import ctc_log_prob, prefix_beam_search, viterbi_spans


def _log_softmax(logits):
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _collapse(path, blank_id=0):
    out = []
    prev = blank_id
    for sym in path:
        if sym != blank_id and sym != prev:
            out.append(sym)
        prev = sym
    return tuple(out)


class TestCoreMath(unittest.TestCase):
    def test_normalize_and_cer(self):
        self.assertEqual(normalize_text("<|yue|><|woitn|> 你好，World! "), "你好world")
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertAlmostEqual(compute_cer(["你好"], ["你好"]), 0.0)
        self.assertAlmostEqual(compute_cer(["你坏"], ["你好"]), 50.0)

    def test_monotonic_align_substitution_and_insertion(self):
        aligned = monotonic_align(["今", "日", "多", "天"], "今日天")
        self.assertEqual(aligned, ["今", "日", "", "天"])

    def test_ctc_log_prob_matches_bruteforce(self):
        rng = np.random.default_rng(7)
        lp = _log_softmax(rng.normal(size=(3, 3)))
        for target in [(), (1,), (1, 1), (1, 2)]:
            path_lps = [
                sum(float(lp[t, path[t]]) for t in range(3))
                for path in itertools.product(range(3), repeat=3)
                if _collapse(path, blank_id=0) == target
            ]
            expected = float(np.logaddexp.reduce(path_lps))
            self.assertAlmostEqual(ctc_log_prob(lp, target, blank_id=0), expected, places=6)

    def test_prefix_beam_and_viterbi_spans(self):
        logits = np.array([
            [-2.0, 3.0, -3.0],
            [3.0, -2.0, -3.0],
            [-2.0, 3.0, -3.0],
            [-2.0, -3.0, 3.0],
        ], dtype=np.float64)
        lp = _log_softmax(logits)
        beams = prefix_beam_search(lp, blank_id=0, beam_width=5, token_prune=3)
        best_ids, _ = max(beams, key=lambda x: ctc_log_prob(lp, x[0], blank_id=0))
        self.assertEqual(best_ids, (1, 1, 2))

        spans = viterbi_spans(lp, best_ids, blank_id=0)
        self.assertEqual(spans, [[0], [2], [3]])

    def test_build_utterance_candidates_eq1(self):
        # Vocab: 0=blank, 1="今", 2="日", 3="天", 4="气"
        vocab = {0: "", 1: "今", 2: "日", 3: "天", 4: "气"}
        logits = np.full((3, 5), -5.0, dtype=np.float64)
        logits[0, 1] = 4.0
        logits[0, 3] = 2.0
        logits[1, 3] = 2.5   # wrong top-1 "天", runner-up "日" (2.0)
        logits[1, 2] = 2.0
        logits[2, 4] = 4.0
        lp = _log_softmax(logits)

        rec, stats = build_utterance_candidates(
            lp, ref_text="今日气", decode_token=lambda tid: vocab[tid],
            blank_id=0, max_candidates=4, beam_width=5, token_prune=5,
        )
        self.assertIsNotNone(rec)
        self.assertEqual(stats["alignment_failures"], 0)
        self.assertEqual(rec["hyp_ids"], [1, 3, 4])
        self.assertEqual(rec["initially_wrong"], [0, 1, 0])
        self.assertEqual(rec["candidates"][1][:2], [3, 2])
        self.assertEqual(rec["positive_mask"][1][:2], [0, 1])

        frames = rec["aligned_spans"][1]
        pooled = np.logaddexp.reduce(lp[frames], axis=0) - math.log(len(frames))
        self.assertTrue(all(abs(pooled[t] - float(lp[frames[0], t])) < 1e-6 for t in range(5)))


if __name__ == "__main__":
    unittest.main()
