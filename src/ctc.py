import math
import numpy as np

NEG_INF = -math.inf


def _logsum(*vals):
    xs = [v for v in vals if v != NEG_INF]
    if not xs:
        return NEG_INF
    m = max(xs)
    return m + math.log(sum(math.exp(v - m) for v in xs))


def prefix_beam_search(log_probs, blank_id=0, beam_width=20, token_prune=128):
    num_frames, vocab_size = log_probs.shape
    if num_frames == 0:
        return [((), 0.0)]

    k = min(token_prune, vocab_size)
    beams = {(): (0.0, NEG_INF)}

    for t in range(num_frames):
        frame = log_probs[t]
        top_ids = np.argpartition(frame, -k)[-k:]
        cands = [(int(i), float(frame[i])) for i in top_ids]
        if blank_id not in top_ids:
            cands.append((blank_id, float(frame[blank_id])))

        nxt = {}
        for prefix, (pb, pnb) in beams.items():
            tot = _logsum(pb, pnb)
            for tid, lp in cands:
                if tid == blank_id:
                    ob, onb = nxt.get(prefix, (NEG_INF, NEG_INF))
                    nxt[prefix] = (_logsum(ob, tot + lp), onb)
                elif prefix and tid == prefix[-1]:
                    ob, onb = nxt.get(prefix, (NEG_INF, NEG_INF))
                    nxt[prefix] = (ob, _logsum(onb, pnb + lp))
                    new_p = prefix + (tid,)
                    ob2, onb2 = nxt.get(new_p, (NEG_INF, NEG_INF))
                    nxt[new_p] = (ob2, _logsum(onb2, pb + lp))
                else:
                    new_p = prefix + (tid,)
                    ob, onb = nxt.get(new_p, (NEG_INF, NEG_INF))
                    nxt[new_p] = (ob, _logsum(onb, tot + lp))

        beams = dict(sorted(nxt.items(), key=lambda x: _logsum(*x[1]), reverse=True)[:beam_width])

    return sorted(
        [(p, _logsum(pb, pnb)) for p, (pb, pnb) in beams.items()],
        key=lambda x: x[1],
        reverse=True,
    )


def _expand_blanks(token_ids, blank_id):
    ext = [blank_id]
    for tid in token_ids:
        ext.extend([int(tid), blank_id])
    return ext


def ctc_log_prob(log_probs, token_ids, blank_id=0):
    num_frames = log_probs.shape[0]
    if len(token_ids) == 0:
        return float(np.sum(log_probs[:, blank_id]))
    if num_frames < len(token_ids):
        return NEG_INF

    ext = _expand_blanks(token_ids, blank_id)
    n_states = len(ext)
    alpha = np.full(n_states, NEG_INF, dtype=np.float64)
    alpha[0] = float(log_probs[0, blank_id])
    alpha[1] = float(log_probs[0, ext[1]])

    for t in range(1, num_frames):
        nxt = np.full(n_states, NEG_INF, dtype=np.float64)
        frame = log_probs[t]
        for s in range(n_states):
            val = alpha[s]
            if s >= 1:
                val = _logsum(val, alpha[s - 1])
            if s >= 2 and ext[s] != blank_id and ext[s] != ext[s - 2]:
                val = _logsum(val, alpha[s - 2])
            if val != NEG_INF:
                nxt[s] = val + float(frame[ext[s]])
        alpha = nxt

    return _logsum(float(alpha[-1]), float(alpha[-2]))


def viterbi_spans(log_probs, token_ids, blank_id=0):
    """Return supporting acoustic frame indices for each emitted token."""
    num_frames, num_tokens = log_probs.shape[0], len(token_ids)
    if num_tokens == 0:
        return []
    if num_frames < num_tokens:
        return None

    ext = _expand_blanks(token_ids, blank_id)
    n_states = len(ext)
    dp = np.full((num_frames, n_states), NEG_INF, dtype=np.float64)
    back = np.full((num_frames, n_states), -1, dtype=np.int32)
    dp[0, 0] = float(log_probs[0, blank_id])
    dp[0, 1] = float(log_probs[0, ext[1]])

    for t in range(1, num_frames):
        frame = log_probs[t]
        for s in range(n_states):
            prev_s = s
            best = dp[t - 1, s]
            if s >= 1 and dp[t - 1, s - 1] > best:
                best, prev_s = dp[t - 1, s - 1], s - 1
            if s >= 2 and ext[s] != blank_id and ext[s] != ext[s - 2] and dp[t - 1, s - 2] > best:
                best, prev_s = dp[t - 1, s - 2], s - 2
            if best != NEG_INF:
                dp[t, s] = best + float(frame[ext[s]])
                back[t, s] = prev_s

    state = n_states - 1 if dp[-1, -1] >= dp[-1, -2] else n_states - 2
    if dp[-1, state] == NEG_INF:
        return None

    spans = [[] for _ in range(num_tokens)]
    for t in range(num_frames - 1, -1, -1):
        if state % 2 == 1:
            spans[state // 2].append(t)
        if t > 0:
            state = int(back[t, state])
            if state < 0:
                return None

    for s in spans:
        if not s:
            return None
        s.reverse()
    return spans
