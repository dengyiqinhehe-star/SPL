import math
import re
import unicodedata

_TAG_RE = re.compile(r"<\|[^|]+?\|>")


def normalize_text(text):
    text = _TAG_RE.sub("", unicodedata.normalize("NFKC", str(text))).lower()
    return "".join(c for c in text if not unicodedata.category(c).startswith(("P", "Z", "C")))


def edit_distance(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def compute_cer(hyps, refs):
    edits, chars = 0, 0
    for h, r in zip(hyps, refs):
        nh, nr = normalize_text(h), normalize_text(r)
        edits += edit_distance(nh, nr)
        chars += len(nr)
    return 100.0 * edits / chars if chars > 0 else 0.0


def monotonic_align(hyp_tokens, ref_text, len_tie=1e-3):
    """DP alignment mapping each decoded token to a contiguous reference span (or '' if spurious)."""
    n, m = len(hyp_tokens), len(ref_text)
    if n == 0:
        return [] if m == 0 else None

    dp = [[math.inf] * (m + 1) for _ in range(n + 1)]
    back = [[-1] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0

    for i in range(1, n + 1):
        tok = hyp_tokens[i - 1]
        for end in range(m + 1):
            best_cost, best_start = math.inf, -1
            for start in range(end + 1):
                if not math.isfinite(dp[i - 1][start]):
                    continue
                span = ref_text[start:end]
                cost = dp[i - 1][start] + edit_distance(tok, span) + len_tie * abs(len(tok) - len(span))
                if cost < best_cost:
                    best_cost, best_start = cost, start
            dp[i][end] = best_cost
            back[i][end] = best_start

    if back[n][m] < 0:
        return None

    spans = [""] * n
    end = m
    for i in range(n, 0, -1):
        start = back[i][end]
        spans[i - 1] = ref_text[start:end]
        end = start
    return spans
