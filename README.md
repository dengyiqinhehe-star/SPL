# CTC Output-Layer Calibration

Reference implementation of candidate-ranked CTC output-layer calibration for SenseVoice-Small Cantonese ASR.

The method freezes the acoustic encoder and prompt embeddings, updates only the CTC linear projection (`model.ctc.ctc_lo`), and optimizes:

$$\mathcal{L}_{\mathrm{cal}} = \lambda_{\mathrm{CTC}}\mathcal{L}_{\mathrm{CTC}} + \lambda_{\mathrm{rank}}\mathcal{L}_{\mathrm{rank}} + \lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}}$$

where $\mathcal{L}_{\mathrm{rank}}$ ranks frozen top-$K$ ($K=5$) local token alternatives via exact full-sequence CTC scores with asymmetric error/preservation margins ($\delta_e=0.50$, $\delta_p=0.10$), and $\mathcal{L}_{\mathrm{KL}}$ regularizes posteriors against the frozen fine-tuned teacher over valid acoustic frames.

## Repository Layout

- `src/alignment.py` — text normalization, Levenshtein edit distance, CER, monotonic DP alignment
- `src/ctc.py` — CTC prefix beam search, exact forward CTC log-probability, Viterbi token spans
- `src/loss.py` — `CandidateRankingLoss`, `kl_preservation_loss`, `CalibrationLoss`
- `src/sensevoice.py` — SenseVoice loading, prompt-stripped acoustic encoding, beam decoding
- `src/build_candidates.py` — offline candidate extraction from `M_FT`
- `src/train.py` — output-layer calibration training loop
- `src/eval.py` — CTC beam search evaluation
- `configs/calibration.yaml` — default hyperparameters

## Setup

```bash
pip install -r requirements.txt
```

Prepare JSONL manifests following `examples/toy_manifest.jsonl` (`key`, `source`, `target`).

## Usage

### 1. Build frozen candidates from `M_FT`

```bash
python -m src.build_candidates \
  --model_dir /path/to/SenseVoiceSmall \
  --checkpoint /path/to/m_ft.pt \
  --manifest data/train.jsonl \
  --output data/train_candidates.jsonl
```

### 2. Calibrate the CTC output layer

```bash
python -m src.train \
  --config configs/calibration.yaml \
  --model_dir /path/to/SenseVoiceSmall \
  --checkpoint /path/to/m_ft.pt \
  --train_manifest data/train_candidates.jsonl \
  --val_manifest data/val.jsonl \
  --output_dir runs/cal
```

### 3. Evaluate `M_CAL`

```bash
python -m src.eval \
  --model_dir /path/to/SenseVoiceSmall \
  --checkpoint runs/cal/model_best_cal.pt \
  --manifest data/test.jsonl
```

## Tests

```bash
python -m unittest discover -s tests -v
```
