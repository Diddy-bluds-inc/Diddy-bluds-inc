"""Shared eval helpers for the load-family trainers (52/53 line).

Extracted verbatim 2026-11-18 from train_load74.py (which carries the
superset _eval_generic with the split= kwarg; the 64/67 version is the
same body with split hard-coded to "val", so the default here is
behavior-identical for those callers). The bodies below are byte-identical
to the copies in train_load64.py, train_load67.py, train_load74.py and
train_load75.py — do NOT edit them in place here without re-verifying
against those trainers. New trainers should import from here instead of
copy-pasting; older trainers migrate one at a time, verified by a
bit-identical smoke re-run (see results/automation-audit.md).

DEV is module-global: a trainer that runs on cuda must set
eval_common.DEV after choosing its device (train_load74.py does this in
run()). Default is CPU, matching local runs.
"""
import torch
import torch.nn.functional as F

from tasks import batch_parity, get_batch
from train import masked_acc, masked_ce

DEV = torch.device("cpu")


def set_device(device):
    """Point the helpers at a device (e.g. torch.device("cuda"))."""
    global DEV
    DEV = torch.device(device)


def _mv(x, y, mask):
    return x.to(DEV), y.to(DEV), mask.to(DEV)

DEFAULT_STEPS = {"mqar": 2000, "copy": 1500, "rcopy": 1500, "parity": 1000,
                 "charlm": 1500, "switch": 2000}

# Baselines from the run (ai-architectures/results/final-report.md).
BASELINE = {
    "mqar": {"trm_attn": 86.5, "transformer": 46.7},
    "copy": {"trm_attn": 98.0, "transformer": None},
    "rcopy": {"scm": 99.1, "transformer": 71.1},
    "parity": {"trm_attn": 50.0, "transformer": 50.0},  # chance; no counter here
    "switch": {"trm_attn": 82.4, "transformer": 48.6},
    "charlm": {"trm_attn": None, "transformer": 9.96},  # perplexity
}


def _set_eval(layers, ablate=None, dense=False):
    for l in layers:
        if ablate == "read":
            l.set_ablate(read=True)
        else:
            l.set_ablate()
        l.set_dense(dense)


def _positive_entries(x, mask, task):
    """Positive stored-entry index per (batch, query position).

    The write at step s binds key_proj(x_{s-1}), so the stored entry
    for key token at position j is j+1. For a query token x[b,t] the
    positive is the first occurrence of that token among the key
    positions: even positions in the pair block for MQAR, any earlier
    position for copy. Returns (query_positions, pos_idx, valid)
    with pos_idx (B, n_q) Long and valid (B, n_q) bool; entries
    without a match (or with j >= t, i.e. no stored entry yet) are
    invalid and skipped by the loss / margin.
    """
    B, T = x.shape
    qpos = mask[0].nonzero(as_tuple=True)[0]  # same positions every row
    if task == "mqar":
        n_pairs = (T - 1) // 3
        keys = x[:, 0:2 * n_pairs:2]  # (B, P) key tokens
        q_tok = x[:, qpos]            # (B, n_q)
        match = keys.unsqueeze(2) == q_tok.unsqueeze(1)  # (B, P, n_q)
        first = match.float().argmax(dim=1)              # (B, n_q)
        valid = match.any(dim=1)
        pos_idx = first * 2 + 1  # entry j+1 for key at even position j
    elif task in ("copy", "rcopy"):
        q_tok = x[:, qpos]
        match = x.unsqueeze(2) == q_tok.unsqueeze(1)  # (B, T, n_q)
        first = match.float().argmax(dim=1)            # (B, n_q)
        valid = match.any(dim=1) & (first < qpos.unsqueeze(0))
        pos_idx = first + 1
    else:
        return None
    return qpos, pos_idx, valid


def _contrastive_loss(layers, x, mask, task):
    """Mean cross-entropy of the read scores against the positive
    entry, over layers and scored positions. Returns None when the
    task has no well-defined positive (charlm / parity / switch)."""
    found = _positive_entries(x, mask, task)
    if found is None:
        return None
    qpos, pos_idx, valid = found
    losses = []
    for l in layers:
        for qi, t in enumerate(qpos.tolist()):
            scores = l._scores[t]  # (B, N_t), graph intact
            if scores is None:
                continue
            v = valid[:, qi]
            if not v.any():
                continue
            losses.append(F.cross_entropy(scores[v], pos_idx[v, qi]))
    if not losses:
        return None
    return torch.stack(losses).mean()


def _eval_parity(model, layers, batch, length, n_batches=10, ablate=None,
                 dense=None):
    """Held-out parity accuracy at one length, optionally with an
    eval-time ablation on the same weights. No counter in this
    candidate, so parity is expected at chance — reported, never a
    kill."""
    _set_eval(layers, ablate, dense)
    model.eval()
    accs = []
    with torch.inference_mode():
        for i in range(n_batches):
            x, y, mask = batch_parity(batch, length=length, seed=90000 + i)
            x, y, mask = _mv(x, y, mask)
            logits = model(x)
            accs.append(masked_acc(logits, y, mask))
    _set_eval(layers)
    return float(sum(accs) / len(accs))


def _eval_generic(model, layers, task, batch, lm, n_batches=10,
                  ablate=None, dense=None, split="val", **kw):
    _set_eval(layers, ablate, dense)
    model.eval()
    accs, eval_losses, spreads = [], [], []
    supports, ents, betas, alphas, beta_effs = [], [], [], [], []
    expected_supports = []
    with torch.inference_mode():
        for i in range(n_batches):
            if lm:
                x, y, mask = lm.batch(batch, seed=90000 + i, split=split)
            else:
                x, y, mask = get_batch(task, batch, seed=90000 + i, **kw)
            x, y, mask = _mv(x, y, mask)
            logits = model(x)
            eval_losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
            spreads.append(sum(l.last_key_spread for l in layers) / len(layers))
            supports.append(sum(l.last_support for l in layers) / len(layers))
            ents.append(sum(l.last_read_entropy for l in layers) / len(layers))
            betas.append(sum(l.last_beta for l in layers) / len(layers))
            alphas.append(sum(l.last_alpha for l in layers) / len(layers))
            beta_effs.append(sum(l.last_beta_eff_mean for l in layers) / len(layers))
            # Expected mean support for a top-k read on a sequence of
            # length T: mean over steps of min(k, t+1) — the store
            # holds t+1 patterns at step t, so the warm-up steps
            # pull the mean below k. Comparing raw support to k
            # flags a measurement artifact, not a mechanism finding.
            k = layers[0].top_k
            T = x.shape[1]
            expected_supports.append(
                sum(min(k, t + 1) for t in range(T)) / T)
    _set_eval(layers)
    return (float(sum(accs) / len(accs)),
            float(sum(eval_losses) / len(eval_losses)),
            float(sum(spreads) / len(spreads)),
            float(sum(supports) / len(supports)),
            float(sum(ents) / len(ents)),
            float(sum(betas) / len(betas)),
            float(sum(expected_supports) / len(expected_supports)),
            float(sum(alphas) / len(alphas)),
            float(sum(beta_effs) / len(beta_effs)))


def _eval_hit_rate(model, layers, batch, n_pairs, n_batches=5, hop=2):
    """Top-1 hit rate on MQAR: for each query position, is the
    argmax read pattern the stored pattern whose key token equals
    the query token? The write at step s binds key_proj(x_{s-1}),
    so the stored pattern for key token at position j is entry
    j+1 in the store. Reported per layer, averaged.

    Vectorized (efficiency pass #3, Track 1): the old version
    looped over every (batch, position) in Python with .item()
    calls (~740k element visits per run). This version does one
    (B, P, T) boolean compare per (batch, layer). The counting is
    pure integer equality, so the result is exactly identical —
    verified old-vs-new on the same weights at 8 and 64 pairs
    (see results/automation-audit-track1.md)."""
    _set_eval(layers)
    model.eval()
    hits, total = 0, 0
    with torch.inference_mode():
        for i in range(n_batches):
            x, y, mask = get_batch("mqar", batch, seed=90000 + i,
                                   n_pairs=n_pairs, n_queries=n_pairs)
            x, y, mask = _mv(x, y, mask)
            _ = model(x)
            B, T = x.shape
            # Keys live at EVEN positions in the pair block
            # (0..2P-1); values at odd ones can coincidentally equal
            # the query token, so only even positions count. Take
            # the first matching key — duplicate keys make the
            # query ambiguous anyway.
            keys = x[:, 0:2 * n_pairs:2]  # (B, P) key tokens
            # match[b, p, t]: key p equals the token at position t.
            match = keys.unsqueeze(2) == x.unsqueeze(1)  # (B, P, T)
            first = match.float().argmax(dim=1)  # (B, T) first match
            valid = match.any(dim=1) & mask.bool()  # (B, T)
            true_idx = first * 2 + 1  # entry j+1 for key at x-pos j
            for l in layers:
                top1 = (l.last_top1_hop1 if hop == 1 else
                        l.last_top1_hop2 if hop == 2 and
                        getattr(l, "last_top1_hop2", None) is not None else
                        l.last_top1)  # (B, T) argmax pattern index
                hits += int(((top1 == true_idx) & valid).sum())
                total += int(valid.sum())
    _set_eval(layers)
    return float(hits / total) if total else 0.0


def _eval_margin(model, layers, batch, n_pairs, n_batches=5, hop=2):
    """Mean margin (s_true - best distractor score) on MQAR at the
    scored positions, per layer averaged. Positive margin means the
    true key outranks every distractor; the contrastive loss is
    supposed to push this up at load. Uses the stashed scores."""
    _set_eval(layers)
    model.eval()
    margins = []
    with torch.inference_mode():
        for i in range(n_batches):
            x, y, mask = get_batch("mqar", batch, seed=90000 + i,
                                   n_pairs=n_pairs, n_queries=n_pairs)
            x, y, mask = _mv(x, y, mask)
            _ = model(x)
            found = _positive_entries(x, mask, "mqar")
            if found is None:
                continue
            qpos, pos_idx, valid = found
            for l in layers:
                for qi, t in enumerate(qpos.tolist()):
                    # Hop-2 scores exist only on a hops=2 model; a
                    # hops=1 model's _scores_hop2 is all None, so
                    # fall back to the hop-1 scores (== _scores).
                    h2 = getattr(l, "_scores_hop2", None)
                    h2_live = (h2 is not None and
                               any(v is not None for v in h2))
                    if hop == 1:
                        sl = l._scores_hop1
                    elif h2_live:
                        sl = h2
                    else:
                        sl = l._scores
                    scores = sl[t]
                    if scores is None:
                        continue
                    v = valid[:, qi]
                    if not v.any():
                        continue
                    s = scores[v]  # (n_valid, N)
                    p = pos_idx[v, qi]
                    s_pos = s.gather(1, p.unsqueeze(1)).squeeze(1)
                    s_masked = s.clone()
                    s_masked.scatter_(1, p.unsqueeze(1), float("-inf"))
                    s_best = s_masked.max(dim=1).values
                    margins.append(float((s_pos - s_best).mean()))
    _set_eval(layers)
    return float(sum(margins) / len(margins)) if margins else 0.0


def _eval_mqar_sweep(model, layers, batch, n_batches=10, dense=None):
    """MQAR accuracy at 4/8/16/32/64/128 pairs with the same weights."""
    sweep = {}
    for P in (4, 8, 16, 32, 64, 128):
        acc, _, _, _, _, _, _, _, _ = _eval_generic(model, layers, "mqar", batch, None,
                                                    n_batches=n_batches,
                                                    n_pairs=P, n_queries=P,
                                                    dense=dense)
        sweep[str(P)] = acc
    return sweep


def _orth_fro(layer):
    # Candidate 54 diagnostic: ||W_k W_k^T - I||_F on the tied key
    # projection (key_dim x d). A random 16x64 init is already near
    # orthogonal, so the start value is the control, not zero.
    W = layer.key_proj.weight
    G = W @ W.T
    I = torch.eye(G.shape[0], device=W.device)
    return float((G - I).norm().item())


