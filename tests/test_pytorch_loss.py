import unittest

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

if HAS_TORCH:
    from src.loss import CalibrationLoss, CandidateRankingLoss, kl_preservation_loss


def _exact_ctc(lp, seq_ids, blank_id=0):
    if not seq_ids:
        return lp[:, blank_id].sum()
    return -F.ctc_loss(
        lp.unsqueeze(1),
        torch.tensor(seq_ids, dtype=torch.long),
        torch.tensor([lp.shape[0]], dtype=torch.long),
        torch.tensor([len(seq_ids)], dtype=torch.long),
        blank=blank_id,
        reduction="sum",
    )


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class TestPyTorchLoss(unittest.TestCase):
    def test_ranking_loss_matches_paper_eq2_to_eq6(self):
        torch.manual_seed(0)
        logits = torch.randn(1, 5, 6, requires_grad=True)
        lp = F.log_softmax(logits, dim=-1)
        item = {
            "hyp_ids": [1, 2],
            "candidates": [[1, 3, 4, 5, 0], [2, 3, 1, 4, 5]],
            "positive_mask": [[0, 1, 0, 0, 1], [1, 0, 0, 0, 0]],
            "initially_wrong": [1, 0],
        }
        loss_fn = CandidateRankingLoss(k=5, delta_e=0.5, delta_p=0.1, alpha_e=0.95, alpha_p=0.05, blank_id=0)
        got = loss_fn(lp, torch.tensor([5]), [item])

        utt_lp = lp[0]
        # Slot 0 (wrong): positives=[3, 0] (0 deletes token), negatives=[1, 4, 5]
        s_pos0 = torch.logsumexp(torch.stack([_exact_ctc(utt_lp, [3, 2]), _exact_ctc(utt_lp, [2])]), dim=0)
        s_neg0 = torch.logsumexp(
            torch.stack([_exact_ctc(utt_lp, [c, 2]) for c in (1, 4, 5)]), dim=0
        )
        l_err = F.softplus(0.5 + s_neg0 - s_pos0)

        # Slot 1 (correct): positives=[2], negatives=[3, 1, 4, 5]
        s_pos1 = _exact_ctc(utt_lp, [1, 2])
        s_neg1 = torch.logsumexp(
            torch.stack([_exact_ctc(utt_lp, [1, c]) for c in (3, 1, 4, 5)]), dim=0
        )
        l_keep = F.relu(0.1 + s_neg1 - s_pos1)

        expected = 0.95 * l_err + 0.05 * l_keep
        self.assertTrue(torch.allclose(got, expected, atol=1e-6))

    def test_hinge_dead_zone_and_top_k_cutoff(self):
        lp = F.log_softmax(
            torch.tensor([[[0.0, 5.0, -5.0, -5.0, -5.0, -5.0],
                           [0.0, -5.0, 5.0, -5.0, -5.0, -5.0],
                           [5.0, -5.0, -5.0, -5.0, -5.0, -5.0]]], dtype=torch.float32),
            dim=-1,
        )
        # Satisfied correct slot should give exact 0 loss.
        keep_item = {
            "hyp_ids": [1, 2],
            "candidates": [[1, 3, 4, 5, 0], [2, 3, 4, 5, 0]],
            "positive_mask": [[1, 0, 0, 0, 0], [1, 0, 0, 0, 0]],
            "initially_wrong": [0, 0],
        }
        loss_k5 = CandidateRankingLoss(k=5, delta_p=0.1)
        self.assertAlmostEqual(float(loss_k5(lp, torch.tensor([3]), [keep_item])), 0.0, places=6)

        # Positive candidate at rank 5 is skipped when k=3, active when k=5.
        rank5_item = {
            "hyp_ids": [1, 2],
            "candidates": [[1, 3, 4, 5, 2], [2, 3, 4, 5, 0]],
            "positive_mask": [[0, 0, 0, 0, 1], [1, 0, 0, 0, 0]],
            "initially_wrong": [1, 0],
        }
        loss_k3 = CandidateRankingLoss(k=3)
        self.assertAlmostEqual(float(loss_k3(lp, torch.tensor([3]), [rank5_item])), 0.0, places=6)
        self.assertGreater(float(loss_k5(lp, torch.tensor([3]), [rank5_item])), 0.0)

    def test_single_token_blank_candidate_uses_all_blank_prob(self):
        lp = F.log_softmax(torch.zeros(1, 3, 4, requires_grad=True), dim=-1)
        item = {
            "hyp_ids": [1],
            "candidates": [[1, 0, 2, 3, -1]],
            "positive_mask": [[0, 1, 0, 0, 0]],
            "initially_wrong": [1],
        }
        loss = CandidateRankingLoss(k=5, delta_e=0.5, alpha_e=1.0, alpha_p=0.0)(lp, torch.tensor([3]), [item])
        s_pos = lp[0, :, 0].sum()
        s_neg = torch.logsumexp(torch.stack([_exact_ctc(lp[0], [c]) for c in (1, 2, 3)]), dim=0)
        expected = F.softplus(0.5 + s_neg - s_pos)
        self.assertTrue(torch.allclose(loss, expected, atol=1e-6))

    def test_kl_ignores_padding_frames(self):
        teacher = F.log_softmax(torch.randn(2, 6, 5), dim=-1)
        student_a = F.log_softmax(torch.randn(2, 6, 5), dim=-1)
        student_b = student_a.clone()
        student_b[0, 3:, :] += 7.0
        student_b[1, 4:, :] -= 5.0
        student_b = F.log_softmax(student_b, dim=-1)
        lens = torch.tensor([3, 4])
        self.assertTrue(torch.allclose(
            kl_preservation_loss(teacher, student_a, lens),
            kl_preservation_loss(teacher, student_b, lens),
            atol=1e-6,
        ))

    def test_calibration_loss_backward(self):
        proj = nn.Linear(8, 6)
        teacher_proj = nn.Linear(8, 6)
        feats = torch.randn(1, 5, 8)
        with torch.no_grad():
            t_lp = F.log_softmax(teacher_proj(feats), dim=-1)
        s_lp = F.log_softmax(proj(feats), dim=-1)
        batch = [{
            "hyp_ids": [1, 2],
            "candidates": [[1, 3, 4, 5, 0], [2, 3, 4, 5, 0]],
            "positive_mask": [[0, 1, 0, 0, 0], [1, 0, 0, 0, 0]],
            "initially_wrong": [1, 0],
        }]
        crit = CalibrationLoss()
        loss = crit(t_lp, s_lp, torch.tensor([5]), torch.tensor([3, 2]), torch.tensor([2]), batch)
        loss.backward()
        self.assertIsNotNone(proj.weight.grad)


if __name__ == "__main__":
    unittest.main()
