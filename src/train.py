import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .loss import CalibrationLoss
from .sensevoice import decode_utterances, encode_acoustic_batch, load_sensevoice


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def make_batches(rows, batch_tokens, rng):
    order = list(rows)
    rng.shuffle(order)
    # Sort within moderate windows so padded batch sizes stay close to the token budget.
    window = 64
    for i in range(0, len(order), window):
        order[i : i + window] = sorted(
            order[i : i + window],
            key=lambda r: int(r.get("num_frames") or max(len(r["hyp_ids"]) * 10, 1)),
        )

    batches, cur, max_len = [], [], 0
    for r in order:
        n_frames = int(r.get("num_frames") or max(len(r["hyp_ids"]) * 10, 1))
        next_max = max(max_len, n_frames)
        if cur and next_max * (len(cur) + 1) > batch_tokens:
            batches.append(cur)
            cur, max_len = [r], n_frames
        else:
            cur.append(r)
            max_len = next_max
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


def main():
    p = argparse.ArgumentParser(description="Calibrate the SenseVoice CTC output layer.")
    p.add_argument("--config", type=Path, default=Path("configs/calibration.yaml"))
    p.add_argument("--model_dir", type=Path, required=True)
    p.add_argument("--train_manifest", type=Path, required=True)
    p.add_argument("--val_manifest", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--bpe_model", type=Path, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = args.seed if args.seed is not None else int(cfg["seed"])
    set_seed(seed)
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    wrapper, sp = load_sensevoice(args.model_dir, args.device, ckpt=args.checkpoint, bpe_model=args.bpe_model)
    model = wrapper.model
    frontend = wrapper.kwargs["frontend"]
    tokenizer = wrapper.kwargs.get("tokenizer")
    blank_id = int(model.blank_id)

    for param in model.parameters():
        param.requires_grad_(False)
    for param in model.ctc.ctc_lo.parameters():
        param.requires_grad_(True)

    teacher_ctc_lo = copy.deepcopy(model.ctc.ctc_lo).eval()
    for param in teacher_ctc_lo.parameters():
        param.requires_grad_(False)

    criterion = CalibrationLoss(
        k=int(cfg["candidate_k"]),
        delta_e=float(cfg["delta_e"]),
        delta_p=float(cfg["delta_p"]),
        alpha_e=float(cfg["alpha_e"]),
        alpha_p=float(cfg["alpha_p"]),
        lambda_ctc=float(cfg["lambda_ctc"]),
        lambda_rank=float(cfg["lambda_rank"]),
        lambda_kl=float(cfg["lambda_kl"]),
        blank_id=blank_id,
    ).to(device)

    lr = float(cfg["lr"])
    warmup_start_lr = float(cfg["warmup_start_lr"])
    warmup_steps = max(int(cfg["warmup_steps"]), 1)
    optimizer = torch.optim.AdamW(model.ctc.ctc_lo.parameters(), lr=lr, weight_decay=float(cfg["weight_decay"]))

    def lr_lambda(step):
        start_ratio = warmup_start_lr / lr
        if step < warmup_steps:
            return start_ratio + (1.0 - start_ratio) * (step / warmup_steps)
        return (warmup_steps / step) ** 0.5

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    train_rows = [r for r in load_jsonl(args.train_manifest) if r.get("hyp_ids")]
    val_rows = load_jsonl(args.val_manifest)
    if not train_rows:
        raise RuntimeError("No valid training rows with non-empty candidates found.")

    rng = random.Random(seed)
    best_cer = float("inf")
    grad_clip = float(cfg["grad_clip"])
    epochs = int(cfg["epochs"])
    batch_tokens = int(cfg["batch_tokens"])
    language = cfg.get("language", "yue")
    text_norm = cfg.get("text_norm", "woitn")
    beam_width = int(cfg["eval_beam_width"])
    token_prune = int(cfg["eval_token_prune"])

    for epoch in range(1, epochs + 1):
        model.eval()
        model.ctc.ctc_lo.train()
        batches = make_batches(train_rows, batch_tokens, rng)
        epoch_loss = 0.0

        for batch in batches:
            enc_out, enc_lens = encode_acoustic_batch(
                model, frontend, tokenizer, [r["source"] for r in batch], language, text_norm, device
            )
            student_lp = F.log_softmax(model.ctc.ctc_lo(enc_out), dim=-1)
            with torch.no_grad():
                teacher_lp = F.log_softmax(teacher_ctc_lo(enc_out), dim=-1)

            tgt_seqs = [sp.encode(r["target"]) for r in batch]
            targets = torch.tensor([t for seq in tgt_seqs for t in seq], dtype=torch.long, device=device)
            tgt_lens = torch.tensor([len(seq) for seq in tgt_seqs], dtype=torch.long, device=device)

            loss = criterion(teacher_lp, student_lp, enc_lens, targets, tgt_lens, batch)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.ctc.ctc_lo.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.item())

        val_cer, _, _, _ = decode_utterances(
            wrapper, sp, val_rows, args.device,
            language=language, text_norm=text_norm, beam_width=beam_width, token_prune=token_prune,
        )
        avg_loss = epoch_loss / max(len(batches), 1)
        print(f"epoch={epoch:02d}/{epochs} train_loss={avg_loss:.4f} val_cer={val_cer:.2f}%")

        if val_cer < best_cer:
            best_cer = val_cer
            torch.save(model.state_dict(), args.output_dir / "model_best_cal.pt")

    print(f"best_val_cer={best_cer:.2f}%")


if __name__ == "__main__":
    main()
