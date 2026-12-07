import argparse
import json
import math
from pathlib import Path

import numpy as np

from .alignment import monotonic_align, normalize_text
from .ctc import ctc_log_prob, prefix_beam_search, viterbi_spans


def build_utterance_candidates(
    log_probs,
    ref_text,
    decode_token,
    blank_id=0,
    max_candidates=20,
    beam_width=20,
    token_prune=128,
):
    beams = prefix_beam_search(log_probs, blank_id=blank_id, beam_width=beam_width, token_prune=token_prune)
    if not beams:
        return None, {"utterances": 1, "alignment_failures": 1, "nodes": 0, "competing_nodes": 0}

    best_ids, _ = max(beams, key=lambda x: ctc_log_prob(log_probs, x[0], blank_id))
    hyp_ids = [int(t) for t in best_ids]

    token_cache = {blank_id: ""}

    def tok_norm(tid):
        tid = int(tid)
        if tid not in token_cache:
            token_cache[tid] = normalize_text(decode_token(tid))
        return token_cache[tid]

    spans = viterbi_spans(log_probs, hyp_ids, blank_id=blank_id)
    targets = monotonic_align([tok_norm(t) for t in hyp_ids], normalize_text(ref_text))
    if not hyp_ids or spans is None or targets is None or len(spans) != len(hyp_ids):
        return None, {"utterances": 1, "alignment_failures": 1, "nodes": 0, "competing_nodes": 0}

    cand_rows, pos_rows, wrong_rows = [], [], []
    competing = 0
    for emitted_id, frames, target in zip(hyp_ids, spans, targets):
        # Eq. (1): frame-averaged acoustic log-probability over the Viterbi span.
        pooled = np.logaddexp.reduce(log_probs[frames], axis=0) - math.log(len(frames))
        top_idx = np.argsort(-pooled)[:max_candidates]
        cands = [emitted_id] + [int(t) for t in top_idx if int(t) != emitted_id]
        cands = cands[:max_candidates]

        pos_mask = [int(tok_norm(t) == target) for t in cands]
        wrong = int(tok_norm(emitted_id) != target)
        if any(pos_mask[:5]) and not all(pos_mask[:5]):
            competing += 1

        cand_rows.append(cands)
        pos_rows.append(pos_mask)
        wrong_rows.append(wrong)

    record = {
        "hyp_ids": hyp_ids,
        "candidates": cand_rows,
        "positive_mask": pos_rows,
        "initially_wrong": wrong_rows,
        "aligned_spans": spans,
    }
    stats = {
        "utterances": 1,
        "alignment_failures": 0,
        "nodes": len(hyp_ids),
        "competing_nodes": competing,
    }
    return record, stats


def main():
    p = argparse.ArgumentParser(description="Build frozen local candidate manifest from M_FT.")
    p.add_argument("--model_dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--bpe_model", type=Path, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--language", default="yue")
    p.add_argument("--text_norm", default="woitn")
    p.add_argument("--beam_width", type=int, default=20)
    p.add_argument("--token_prune", type=int, default=128)
    p.add_argument("--max_candidates", type=int, default=20)
    args = p.parse_args()

    import torch
    import torch.nn.functional as F
    from .sensevoice import encode_acoustic_batch, load_sensevoice

    wrapper, sp = load_sensevoice(args.model_dir, args.device, ckpt=args.checkpoint, bpe_model=args.bpe_model)
    model = wrapper.model
    model.eval()
    frontend = wrapper.kwargs["frontend"]
    tokenizer = wrapper.kwargs.get("tokenizer")
    blank_id = int(model.blank_id)

    def decode_token(tid):
        return sp.decode([int(tid)])

    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    totals = {"utterances": 0, "alignment_failures": 0, "nodes": 0, "competing_nodes": 0}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as out, torch.no_grad():
        for row in rows:
            enc_out, enc_lens = encode_acoustic_batch(
                model, frontend, tokenizer, [row["source"]], args.language, args.text_norm, torch.device(args.device)
            )
            T = int(enc_lens[0].item())
            lp = F.log_softmax(model.ctc.ctc_lo(enc_out[:, :T, :]), dim=-1).squeeze(0).float().cpu().numpy()
            rec, stats = build_utterance_candidates(
                lp, row["target"], decode_token, blank_id=blank_id,
                max_candidates=args.max_candidates, beam_width=args.beam_width, token_prune=args.token_prune,
            )
            for k, v in stats.items():
                totals[k] += v
            merged = dict(row)
            merged["num_frames"] = T
            merged.update(rec or {"hyp_ids": [], "candidates": [], "positive_mask": [], "initially_wrong": [], "aligned_spans": []})
            out.write(json.dumps(merged, ensure_ascii=False) + "\n")

    print(
        f"utterances={totals['utterances']} failures={totals['alignment_failures']} "
        f"nodes={totals['nodes']} competing_top5={totals['competing_nodes']}"
    )


if __name__ == "__main__":
    main()
