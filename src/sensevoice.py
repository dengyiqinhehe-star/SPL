import torch
import torch.nn.functional as F

from .alignment import compute_cer
from .ctc import ctc_log_prob, prefix_beam_search


def load_ckpt_weights(path, device):
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict):
        if isinstance(ckpt.get("state_dict"), dict):
            return ckpt["state_dict"]
        if isinstance(ckpt.get("model"), dict):
            return ckpt["model"]
    return ckpt


def load_sensevoice(model_dir, device, ckpt=None, bpe_model=None):
    import sentencepiece as spm
    from funasr import AutoModel

    wrapper = AutoModel(
        model=str(model_dir), trust_remote_code=True, disable_update=True,
        device=device, disable_pbar=True, fp16=False, bf16=False,
    )
    if ckpt is not None:
        wrapper.model.load_state_dict(load_ckpt_weights(ckpt, device), strict=True)

    sp_path = bpe_model or next(model_dir.glob("*.model"), None)
    if sp_path is None:
        raise FileNotFoundError("Pass --bpe_model pointing to the SentencePiece .model file")
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    return wrapper, sp


def encode_acoustic_batch(model, frontend, tokenizer, wav_paths, language, text_norm, device):
    from funasr.utils.load_utils import extract_fbank, load_audio_text_image_video

    feats, lens = [], []
    for path in wav_paths:
        wav = load_audio_text_image_video(path, fs=frontend.fs, audio_fs=16000, data_type="sound", tokenizer=tokenizer)
        speech, speech_len = extract_fbank(wav, data_type="sound", frontend=frontend)
        feats.append(speech.squeeze(0))
        lens.append(int(speech_len.item()))

    batch_speech = torch.zeros(len(feats), max(lens), feats[0].shape[-1], device=device)
    for i, f in enumerate(feats):
        batch_speech[i, : f.shape[0]] = f.to(device)
    batch_lens = torch.tensor(lens, dtype=torch.long, device=device)

    with torch.no_grad():
        b = len(wav_paths)
        lid = model.lid_dict.get(language, model.lid_dict.get("auto", 0))
        style = model.textnorm_dict.get(text_norm, 15)
        q_lang = model.embed(torch.tensor([[lid]], device=device)).repeat(b, 1, 1)
        q_ev = model.embed(torch.tensor([[1, 2]], device=device)).repeat(b, 1, 1)
        q_style = model.embed(torch.tensor([[style]], device=device)).repeat(b, 1, 1)

        enc_in = torch.cat((q_lang, q_ev, q_style, batch_speech), dim=1)
        enc_out, enc_lens = model.encoder(enc_in, batch_lens + 4)
        if isinstance(enc_out, tuple):
            enc_out = enc_out[0]
        # Strip the 4 prepended SenseVoice prompt frames.
        return enc_out[:, 4:, :].detach(), (enc_lens - 4).clamp_min(1).detach()


@torch.no_grad()
def decode_utterances(wrapper, sp, rows, device, language="yue", text_norm="woitn", beam_width=20, token_prune=128):
    model = wrapper.model
    model.eval()
    frontend = wrapper.kwargs["frontend"]
    tokenizer = wrapper.kwargs.get("tokenizer")
    blank_id = int(model.blank_id)

    hyps, refs, decoded_ids = [], [], []
    for row in rows:
        enc_out, enc_lens = encode_acoustic_batch(
            model, frontend, tokenizer, [row["source"]], language, text_norm, torch.device(device)
        )
        T = int(enc_lens[0].item())
        lp = F.log_softmax(model.ctc.ctc_lo(enc_out[:, :T, :]), dim=-1).squeeze(0).float().cpu().numpy()
        beams = prefix_beam_search(lp, blank_id=blank_id, beam_width=beam_width, token_prune=token_prune)
        best_ids, _ = max(beams, key=lambda x: ctc_log_prob(lp, x[0], blank_id))
        hyps.append(sp.decode([int(t) for t in best_ids]))
        refs.append(row["target"])
        decoded_ids.append(list(best_ids))
    return compute_cer(hyps, refs), hyps, refs, decoded_ids
