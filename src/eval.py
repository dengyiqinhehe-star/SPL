import argparse
import json
from pathlib import Path

from .sensevoice import decode_utterances, load_sensevoice


def main():
    p = argparse.ArgumentParser(description="Evaluate CTC beam search CER.")
    p.add_argument("--model_dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--bpe_model", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--language", default="yue")
    p.add_argument("--text_norm", default="woitn")
    p.add_argument("--beam_width", type=int, default=20)
    p.add_argument("--token_prune", type=int, default=128)
    args = p.parse_args()

    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    wrapper, sp = load_sensevoice(args.model_dir, args.device, ckpt=args.checkpoint, bpe_model=args.bpe_model)
    cer, hyps, _, decoded_ids = decode_utterances(
        wrapper, sp, rows, args.device,
        language=args.language, text_norm=args.text_norm,
        beam_width=args.beam_width, token_prune=args.token_prune,
    )
    print(f"CER: {cer:.2f}% ({len(rows)} utterances)")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            for row, hyp, ids in zip(rows, hyps, decoded_ids):
                f.write(json.dumps({**row, "hypothesis": hyp, "decoded_ids": ids}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
