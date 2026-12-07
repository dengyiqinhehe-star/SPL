import torch
import torch.nn as nn
import torch.nn.functional as F


def _edit_seq(base_ids, pos, cand_id, blank_id):
    if cand_id == blank_id:
        return base_ids[:pos] + base_ids[pos + 1 :]
    return base_ids[:pos] + [cand_id] + base_ids[pos + 1 :]


def _ctc_seq_score(utt_log_probs, seq_ids, blank_id, cache):
    key = tuple(seq_ids)
    if key in cache:
        return cache[key]
    if not key:
        score = utt_log_probs[:, blank_id].sum()
        cache[key] = score
        return score
    T = utt_log_probs.shape[0]
    in_len = torch.tensor([T], dtype=torch.long, device=utt_log_probs.device)
    tgt = torch.tensor(key, dtype=torch.long, device=utt_log_probs.device)
    tgt_len = torch.tensor([len(key)], dtype=torch.long, device=utt_log_probs.device)
    score = -F.ctc_loss(
        utt_log_probs.unsqueeze(1), tgt, in_len, tgt_len, blank=blank_id, reduction="sum"
    )
    cache[key] = score
    return score


class CandidateRankingLoss(nn.Module):
    def __init__(self, k=5, delta_e=0.50, delta_p=0.10, alpha_e=0.95, alpha_p=0.05, blank_id=0):
        super().__init__()
        self.k = k
        self.delta_e = delta_e
        self.delta_p = delta_p
        self.alpha_e = alpha_e
        self.alpha_p = alpha_p
        self.blank_id = blank_id

    def forward(self, log_probs, frame_lengths, batch):
        log_probs = log_probs.float()
        zero = log_probs.sum() * 0.0
        err_losses, keep_losses = [], []

        for b, item in enumerate(batch):
            T = int(frame_lengths[b].item())
            base_ids = item["hyp_ids"]
            if not base_ids or T <= 0:
                continue

            utt_lp = log_probs[b, :T]
            cache = {}

            for m, (cands, pos_mask, is_wrong) in enumerate(
                zip(item["candidates"], item["positive_mask"], item["initially_wrong"])
            ):
                cands_k = cands[: self.k]
                mask_k = pos_mask[: self.k]
                pos_ids = [c for c, flag in zip(cands_k, mask_k) if flag == 1 and c >= 0]
                neg_ids = [c for c, flag in zip(cands_k, mask_k) if flag == 0 and c >= 0]
                if not pos_ids or not neg_ids:
                    continue

                pos_scores = [_ctc_seq_score(utt_lp, _edit_seq(base_ids, m, c, self.blank_id), self.blank_id, cache) for c in pos_ids]
                neg_scores = [_ctc_seq_score(utt_lp, _edit_seq(base_ids, m, c, self.blank_id), self.blank_id, cache) for c in neg_ids]
                pos_scores = [s for s in pos_scores if torch.isfinite(s)]
                neg_scores = [s for s in neg_scores if torch.isfinite(s)]
                if not pos_scores or not neg_scores:
                    continue

                s_pos = torch.logsumexp(torch.stack(pos_scores), dim=0)
                s_neg = torch.logsumexp(torch.stack(neg_scores), dim=0)

                if is_wrong:
                    err_losses.append(F.softplus(self.delta_e + s_neg - s_pos))
                else:
                    # Hinge turns off once preservation margin delta_p is satisfied.
                    keep_losses.append(F.relu(self.delta_p + s_neg - s_pos))

        loss_e = torch.stack(err_losses).mean() if err_losses else zero
        loss_p = torch.stack(keep_losses).mean() if keep_losses else zero
        return self.alpha_e * loss_e + self.alpha_p * loss_p


def kl_preservation_loss(teacher_log_probs, student_log_probs, frame_lengths):
    if teacher_log_probs.shape[1] == 0:
        return student_log_probs.sum() * 0.0
    q_lp = teacher_log_probs.detach().float()
    p_lp = student_log_probs.float()
    frame_kl = torch.sum(q_lp.exp() * (q_lp - p_lp), dim=-1)
    mask = torch.arange(q_lp.shape[1], device=q_lp.device).unsqueeze(0) < frame_lengths.unsqueeze(1)
    return frame_kl.masked_select(mask).mean() if mask.any() else student_log_probs.sum() * 0.0


class CalibrationLoss(nn.Module):
    def __init__(
        self,
        k=5,
        delta_e=0.50,
        delta_p=0.10,
        alpha_e=0.95,
        alpha_p=0.05,
        lambda_ctc=1.00,
        lambda_rank=0.20,
        lambda_kl=0.50,
        blank_id=0,
    ):
        super().__init__()
        self.lambda_ctc = lambda_ctc
        self.lambda_rank = lambda_rank
        self.lambda_kl = lambda_kl
        self.blank_id = blank_id
        self.rank_loss = CandidateRankingLoss(k, delta_e, delta_p, alpha_e, alpha_p, blank_id)

    def forward(self, teacher_lp, student_lp, frame_lengths, targets, target_lengths, batch):
        bs = max(student_lp.shape[0], 1)
        l_ctc = F.ctc_loss(
            student_lp.float().transpose(0, 1), targets, frame_lengths, target_lengths,
            blank=self.blank_id, reduction="sum", zero_infinity=True,
        ) / bs
        l_rank = self.rank_loss(student_lp, frame_lengths, batch)
        l_kl = kl_preservation_loss(teacher_lp, student_lp, frame_lengths)
        return self.lambda_ctc * l_ctc + self.lambda_rank * l_rank + self.lambda_kl * l_kl
