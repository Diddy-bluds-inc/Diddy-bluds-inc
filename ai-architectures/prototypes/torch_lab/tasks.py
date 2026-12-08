"""Toy tasks for the architecture burn (torch version).

All tasks generate fresh random batches, so training and evaluation
never see the same data. Targets are scored only where the mask is 1.

Tasks:
  mqar    — multi-query associative recall: K random key->value pairs,
            then queries; the model must output the value for each query
            key. The standard diagnostic for fixed-state recall.
  copy    — copy a random sequence after a delay of filler tokens.
  parity  — output the parity of a binary sequence at the final step.
  charlm  — next-character prediction on Tiny Shakespeare (fixed
            train/val split, char vocab).

Each task returns (x, y, mask) with x,y Long tensors (B, T) and mask
float (B, T). Vocab sizes are in VOCAB.
"""
import math
import random
from pathlib import Path

import torch

VOCAB = {"mqar": 64, "copy": 16, "parity": 2, "charlm": 65, "switch": 64,
         "mqar16": 64, "mqar32": 64, "mqar64d": 64, "multihop": 64, "modadd": 98, "rcopy": 16}


def _rng(seed):
    return torch.Generator().manual_seed(seed)


def batch_mqar2(batch, n_pairs=8, n_queries=8, seed=0, vocab=64):
    g = _rng(seed)
    pairs = torch.randint(0, vocab, (batch, n_pairs, 2), generator=g)
    choice = torch.randint(0, n_pairs, (batch, n_queries), generator=g)
    qkeys = pairs.gather(1, choice.unsqueeze(-1).expand(-1, -1, 2))[:, :, 0]
    qvals = pairs.gather(1, choice.unsqueeze(-1).expand(-1, -1, 2))[:, :, 1]
    sep = torch.full((batch, 1), vocab - 1, dtype=torch.long)
    seq = torch.cat([pairs.reshape(batch, -1), sep, qkeys], dim=1)  # (B, 2P+1+Q)
    x = seq.clone()
    y = torch.zeros_like(x)
    mask = torch.zeros_like(x, dtype=torch.float32)
    qpos = torch.arange(2 * n_pairs + 1, 2 * n_pairs + 1 + n_queries)
    y[:, qpos] = qvals
    mask[:, qpos] = 1.0
    return x, y, mask


def batch_mqar2_distinct(batch, n_pairs=8, n_queries=8, seed=0,
                         key_vocab=64, val_vocab=64):
    """Candidate 65 — distinct-key MQAR. Same layout as batch_mqar2,
    but keys are sampled WITHOUT replacement per store (randperm),
    so every query key is unique and the key-collision ceiling is
    100% at every load. Values stay iid over val_vocab. Requires
    n_pairs <= key_vocab (cap 64 at key_vocab 64; use key_vocab 256
    for the 128-pair probe). Separator token is key_vocab - 1, same
    convention as batch_mqar2 (vocab - 1)."""
    assert n_pairs <= key_vocab, f"n_pairs {n_pairs} > key_vocab {key_vocab}"
    g = _rng(seed)
    keys = torch.stack([torch.randperm(key_vocab, generator=g)[:n_pairs]
                        for _ in range(batch)])
    vals = torch.randint(0, val_vocab, (batch, n_pairs), generator=g)
    pairs = torch.stack([keys, vals], dim=2)
    choice = torch.randint(0, n_pairs, (batch, n_queries), generator=g)
    qkeys = pairs.gather(1, choice.unsqueeze(-1).expand(-1, -1, 2))[:, :, 0]
    qvals = pairs.gather(1, choice.unsqueeze(-1).expand(-1, -1, 2))[:, :, 1]
    sep = torch.full((batch, 1), key_vocab - 1, dtype=torch.long)
    seq = torch.cat([pairs.reshape(batch, -1), sep, qkeys], dim=1)
    x = seq.clone()
    y = torch.zeros_like(x)
    mask = torch.zeros_like(x, dtype=torch.float32)
    qpos = torch.arange(2 * n_pairs + 1, 2 * n_pairs + 1 + n_queries)
    y[:, qpos] = qvals
    mask[:, qpos] = 1.0
    return x, y, mask


def batch_copy(batch, length=16, delay=32, seed=0, vocab=16):
    g = _rng(seed)
    seq = torch.randint(0, vocab, (batch, length), generator=g)
    filler = torch.full((batch, delay), vocab - 1, dtype=torch.long)
    cue = torch.full((batch, 1), vocab - 2, dtype=torch.long)
    full = torch.cat([seq, filler, cue, seq], dim=1)  # (B, 2L + D + 1)
    x = full[:, :-1].contiguous()
    y = torch.zeros_like(x)
    mask = torch.zeros_like(x, dtype=torch.float32)
    # At x position (length+delay) sits the cue token; the model must
    # predict seq[0] there, then seq[1], ... — so the target window
    # is slice(length+delay, 2*length+delay).
    out = slice(length + delay, 2 * length + delay)
    y[:, out] = seq
    mask[:, out] = 1.0
    return x, y, mask


def batch_reversed_copy(batch, length=16, delay=32, seed=0, vocab=16):
    """Reversed copy (candidate 36 probe): same setup as copy, but
    the output window must emit the sequence in REVERSE order.
    A stack does this by construction (push all, pop in reverse);
    a flat transformer must learn the reversal. Same delay/cue
    layout as batch_copy so the two are directly comparable.
    """
    g = _rng(seed)
    seq = torch.randint(0, vocab, (batch, length), generator=g)
    filler = torch.full((batch, delay), vocab - 1, dtype=torch.long)
    cue = torch.full((batch, 1), vocab - 2, dtype=torch.long)
    rev = seq.flip(dims=[1])
    full = torch.cat([seq, filler, cue, rev], dim=1)  # (B, 2L + D + 1)
    x = full[:, :-1].contiguous()
    y = torch.zeros_like(x)
    mask = torch.zeros_like(x, dtype=torch.float32)
    out = slice(length + delay, 2 * length + delay)
    y[:, out] = rev
    mask[:, out] = 1.0
    return x, y, mask


def batch_switch(batch, n_pairs=8, n_queries=4, seed=0, vocab=64):
    """Rule-change adaptation probe (phase 2, new task).

    Same setup as MQAR, but the answer rule flips halfway through
    the queries: part 1 answers are the stored value v, part 2
    answers are (v + 1) mod 62, signalled by a flip token. The model
    must notice the flip mid-sequence and transform what it stored,
    not just retrieve it. A fixed state that only stores pairs should
    struggle with part 2 unless it can adapt; test-time-training
    models that update as they read are the ones that might adapt.
    Tokens 62 and 63 are reserved (flip / separator); keys and
    values are sampled from 0..61. Chance: 1/62 ~= 1.6%.
    """
    g = _rng(seed)
    pairs = torch.randint(0, 62, (batch, n_pairs, 2), generator=g)
    choice = torch.randint(0, n_pairs, (batch, 2 * n_queries), generator=g)
    qkeys = pairs.gather(1, choice.unsqueeze(-1).expand(-1, -1, 2))[:, :, 0]
    qvals = pairs.gather(1, choice.unsqueeze(-1).expand(-1, -1, 2))[:, :, 1]
    sep = torch.full((batch, 1), 63, dtype=torch.long)
    flip = torch.full((batch, 1), 62, dtype=torch.long)
    seq = torch.cat([pairs.reshape(batch, -1), sep,
                     qkeys[:, :n_queries], flip,
                     qkeys[:, n_queries:]], dim=1)
    x = seq.clone()
    y = torch.zeros_like(x)
    mask = torch.zeros_like(x, dtype=torch.float32)
    q1 = torch.arange(2 * n_pairs + 1, 2 * n_pairs + 1 + n_queries)
    q2 = torch.arange(2 * n_pairs + 1 + n_queries + 1,
                      2 * n_pairs + 1 + 2 * n_queries + 1)
    y[:, q1] = qvals[:, :n_queries]
    y[:, q2] = (qvals[:, n_queries:] + 1) % 62
    mask[:, q1] = 1.0
    mask[:, q2] = 1.0
    return x, y, mask


def batch_parity(batch, length=32, seed=0):
    g = _rng(seed)
    x = torch.randint(0, 2, (batch, length + 1), generator=g)
    y = torch.zeros_like(x)
    mask = torch.zeros_like(x, dtype=torch.float32)
    parity = (x[:, :length].sum(dim=1) % 2)
    y[:, length] = parity
    mask[:, length] = 1.0
    return x, y, mask


def batch_mqar16(batch, seed=0):
    return batch_mqar2(batch, n_pairs=16, n_queries=16, seed=seed)


def batch_mqar32(batch, seed=0):
    return batch_mqar2(batch, n_pairs=32, n_queries=32, seed=seed)


def batch_mqar64_distinct(batch, seed=0):
    """Distinct-key 64-pair MQAR (Nov 26 2026, MQAR batch 5). The
    distinct 32-pair control scored 99.995%, so 64-pair is the next
    separation test. Keys sampled WITHOUT replacement (a permutation
    of all 64 keys at key_vocab 64), ceiling 100%. Same construction
    as batch_mqar2_distinct, just n_pairs=64 — causal by the same
    argument (all pair tokens precede all query positions)."""
    return batch_mqar2_distinct(batch, n_pairs=64, n_queries=64, seed=seed)


def batch_multihop(batch, n_chains=4, seed=0, vocab=64, shuffle=False):
    """2-hop MQAR (phase 7, new probe). Per example, n_chains chains
    a->b, b->c with all 3*n_chains tokens distinct (sampled from
    0..61, sep token 63). Pairs are presented as [a,b,b,c] per
    chain, then the a's are queried and the answers are the c's.
    Seq len 4*C+1+C = 21 for C=4. Chance 1/62 ~= 1.6%.
    shuffle=True swaps each chain's two pairs ([b,c,a,b]), which
    destroys the temporal/chain order — the ablation for candidate
    23 (MemReasoner): if accuracy does not drop, order is not
    doing the work.
    """
    g = _rng(seed)
    perm = torch.argsort(torch.rand(batch, 62, generator=g), dim=1)[:, : 3 * n_chains]
    toks = perm.reshape(batch, n_chains, 3)
    a, b, c = toks[:, :, 0], toks[:, :, 1], toks[:, :, 2]
    if shuffle:
        flip = torch.randint(0, 2, (batch, n_chains), generator=g).bool()
    else:
        flip = torch.zeros(batch, n_chains, dtype=torch.bool)
    first = torch.where(flip, b, a)
    second = torch.where(flip, c, b)
    third = torch.where(flip, a, b)
    fourth = torch.where(flip, b, c)
    pairs = torch.stack([first, second, third, fourth], dim=2).reshape(batch, -1)
    sep = torch.full((batch, 1), vocab - 1, dtype=torch.long)
    seq = torch.cat([pairs, sep, a], dim=1)  # (B, 4C+1+C)
    x = seq.clone()
    y = torch.zeros_like(x)
    mask = torch.zeros_like(x, dtype=torch.float32)
    qpos = torch.arange(4 * n_chains + 1, 4 * n_chains + 1 + n_chains)
    y[:, qpos] = c
    mask[:, qpos] = 1.0
    return x, y, mask


_MODADD_TRAIN = None
_MODADD_HELDOUT = None


def _modadd_splits():
    global _MODADD_TRAIN, _MODADD_HELDOUT
    if _MODADD_TRAIN is None:
        pairs = [(a, b) for a in range(97) for b in range(97)]
        _MODADD_HELDOUT = [p for p in pairs if (p[0] * 97 + p[1]) % 5 == 0]
        _MODADD_TRAIN = [p for p in pairs if (p[0] * 97 + p[1]) % 5 != 0]
    return _MODADD_TRAIN, _MODADD_HELDOUT


def batch_modadd(batch, seed=0):
    """Modular addition mod 97 (phase 7, new probe). x = [a, b, 97],
    y[2] = (a+b) mod 97. Vocab 98: 0..96 are numbers, 97 is a cue
    token. Train on 80% of pairs, eval on the held-out 20%
    ((a*97+b) % 5 == 0). The split is keyed on the seed because
    train.py calls get_batch with seeds 1000+step for training and
    90000+i for eval and passes no split flag: seeds >= 90000 draw
    held-out pairs, all other seeds draw train pairs.
    """
    g = _rng(seed)
    train_pairs, heldout_pairs = _modadd_splits()
    pool = heldout_pairs if seed >= 90000 else train_pairs
    idx = torch.randint(0, len(pool), (batch,), generator=g)
    ab = torch.tensor([pool[i] for i in idx.tolist()], dtype=torch.long)
    a, b = ab[:, 0], ab[:, 1]
    x = torch.stack([a, b, torch.full((batch,), 97, dtype=torch.long)], dim=1)
    y = torch.zeros_like(x)
    mask = torch.zeros_like(x, dtype=torch.float32)
    y[:, 2] = (a + b) % 97
    mask[:, 2] = 1.0
    return x, y, mask


def _encode_text(text, stoi):
    """str -> int tensor via stoi. Small texts use the stock direct
    path (identical values). Large texts (WikiText-103 train is
    540M chars) CANNOT use it: the [stoi[c] for c in text] list
    alone is ~15GB of Python ints. Instead encode chunk-wise with
    np.fromiter (no big list, ~20MB transient per chunk) into an
    int16 tensor (vocab < 32768 for every corpus here). batch()
    .long()s on the way out, so downstream values are identical
    to the int64 path — verified by the WT2 bit-identity check in
    notes.md (Matrix 29 build)."""
    if len(text) <= 50_000_000:
        return torch.tensor([stoi[c] for c in text], dtype=torch.long)
    import numpy as np
    parts = []
    for i in range(0, len(text), 10_000_000):
        seg = text[i:i + 10_000_000]
        arr = np.fromiter((stoi[c] for c in seg), dtype=np.int16,
                          count=len(seg))
        parts.append(torch.from_numpy(arr))
    return torch.cat(parts)


class CharLM:
    def __init__(self, path, seq_len=128, val_path=None,
                 extra_vocab_paths=None, test_path=None, stoi=None):
        """Character LM. Stock behaviour (one file, 90/10 split)
        when val_path is None. With val_path set (WikiText-2
        probe): train on `path`, evaluate on `val_path` (the
        official split — never a 90/10 split of train), vocab
        built from the UNION of train + val (+ extra vocab files
        and test if given). Stock single-file vocab KeyErrors on
        the 105 valid chars not in train — the union is mandatory.

        Candidate 188: `stoi` overrides the vocab mapping —
        the caller supplies the char->id dict (e.g. the union
        of two corpora) and every split is encoded with it
        instead of the corpus-built union. A char in a split
        but missing from the supplied stoi raises ValueError
        naming it (never silently dropped, never mapped to a
        stand-in id). With stoi given, `vocab` is len(stoi)
        and the id order is the caller's, not sorted().
        """
        if stoi is not None:
            self.stoi = dict(stoi)
            self.itos = [c for c, _ in sorted(
                stoi.items(), key=lambda kv: kv[1])]
            self.vocab = len(stoi)
            train_text = Path(path).read_text()
            if val_path is None:
                _missing = sorted(set(train_text) - set(self.stoi))
                if _missing:
                    raise ValueError(
                        "supplied stoi is missing "
                        f"{len(_missing)} chars from {path} "
                        f"(first: {_missing[:8]!r}) — a supplied "
                        "stoi must cover the corpus (candidate "
                        "188: code chars outside the WikiText "
                        "vocab are handled by the union vocab, "
                        "never silently dropped)")
                data = _encode_text(train_text, self.stoi)
                n = int(0.9 * len(data))
                self.train = data[:n]
                self.val = data[n:]
                self.test = None
                self.train_chars = len(train_text)
                self.val_chars = len(self.val)
            else:
                val_text = Path(val_path).read_text()
                test_text = None
                if test_path is not None:
                    test_text = Path(test_path).read_text()
                _missing = sorted(
                    (set(train_text) | set(val_text)
                     | (set(test_text) if test_text is not None
                        else set())) - set(self.stoi))
                if _missing:
                    raise ValueError(
                        "supplied stoi is missing "
                        f"{len(_missing)} chars from {path} / "
                        f"{val_path} (first: {_missing[:8]!r}) — "
                        "a supplied stoi must cover the corpus "
                        "(candidate 188)")
                self.train = _encode_text(train_text, self.stoi)
                self.val = _encode_text(val_text, self.stoi)
                self.test = (_encode_text(test_text, self.stoi)
                             if test_text is not None else None)
                self.train_chars = len(train_text)
                self.val_chars = len(val_text)
            self.seq_len = seq_len
            return
        train_text = Path(path).read_text()
        if val_path is None:
            chars = sorted(set(train_text))
            self.stoi = {c: i for i, c in enumerate(chars)}
            self.itos = chars
            self.vocab = len(chars)
            data = torch.tensor([self.stoi[c] for c in train_text],
                                dtype=torch.long)
            n = int(0.9 * len(data))
            self.train = data[:n]
            self.val = data[n:]
            self.test = None
            self.train_chars = len(train_text)
            self.val_chars = len(self.val)
        else:
            val_text = Path(val_path).read_text()
            all_chars = set(train_text) | set(val_text)
            for p in (extra_vocab_paths or []):
                all_chars |= set(Path(p).read_text())
            test_text = None
            if test_path is not None:
                test_text = Path(test_path).read_text()
                all_chars |= set(test_text)
            chars = sorted(all_chars)
            self.stoi = {c: i for i, c in enumerate(chars)}
            self.itos = chars
            self.vocab = len(chars)
            self.train = _encode_text(train_text, self.stoi)
            self.val = _encode_text(val_text, self.stoi)
            self.test = (_encode_text(test_text, self.stoi)
                         if test_text is not None else None)
            self.train_chars = len(train_text)
            self.val_chars = len(val_text)
        self.seq_len = seq_len

    def batch(self, batch, seed=0, split="train"):
        g = _rng(seed)
        if split == "test":
            data = self.test
        else:
            data = self.train if split == "train" else self.val
        idx = torch.randint(0, len(data) - self.seq_len - 1, (batch,), generator=g)
        offs = torch.arange(self.seq_len)
        # Vectorized gather: same idx draw as before -> bit-identical.
        x = data[idx.unsqueeze(1) + offs].long()
        y = data[idx.unsqueeze(1) + offs + 1].long()
        mask = torch.ones_like(x, dtype=torch.float32)
        return x, y, mask


def get_batch(task, batch, seed, **kw):
    if task == "mqar":
        return batch_mqar2(batch, seed=seed, **kw)
    if task == "mqar_distinct":
        return batch_mqar2_distinct(batch, seed=seed, **kw)
    if task == "copy":
        return batch_copy(batch, seed=seed, **kw)
    if task == "rcopy":
        return batch_reversed_copy(batch, seed=seed, **kw)
    if task == "parity":
        return batch_parity(batch, seed=seed, length=kw.get("length", 32))
    if task == "switch":
        return batch_switch(batch, seed=seed)
    if task == "mqar16":
        return batch_mqar16(batch, seed=seed)
    if task == "mqar32":
        return batch_mqar32(batch, seed=seed)
    if task == "mqar64d":
        return batch_mqar64_distinct(batch, seed=seed)
    if task == "multihop":
        return batch_multihop(batch, seed=seed, **kw)
    if task == "modadd":
        return batch_modadd(batch, seed=seed)
    raise ValueError(task)


