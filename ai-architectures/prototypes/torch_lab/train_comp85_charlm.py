"""Candidate 85 as a character LM (WikiText-2 probe).

Comp85 has no charlm path: its forward() dispatches by task
(parity/mqar/rcopy) with vocab-64 / 16-way heads. This probe adapts
the EXACT 85 model — Comp85Model, same construction as the joint
run (k=6, key/val 16, max_depth 32, push_dim 16, plus the TTT
block in the recall column), vocab swapped 64 -> 1153 — into the
run's charlm interface (emb -> layers -> ln -> head over vocab):

  h      = emb(x)
  h_r    = recall_layers(h) + TTT block  # 2x TwoHop, then TTT
  h_s    = stack_layers(h)               # 2x Block(SCMLayer)
  logits = mqar_head(ln_recall(h_r) + ln_stack(h_s))

The LM logits come from model.charlm_logits (single source of
truth, shared with the joint trainer's mqar path). Vocab is the
corpus union (WT2 1153, WT-103 5008 — see train.LM_VOCAB).

The counter/parity column is a parity specialist and has no role in
LM, so it is unused; rcopy_head is unused. The LM head is the
model's own mqar_head (Linear(d, vocab)) — no new parameters
beyond the vocab resize every model gets on WikiText-2.

Training is plain LM cross-entropy only: NO teacher forcing (no
gold action schedule exists for text), NO aux action CE, NO entropy
floor — the stack controller must learn its push/pop policy from
the LM loss alone. Tau follows the joint runs' cosine anneal
1.0 -> 0.1 over the run; eval at tau 0.1.

Eval mirrors train_gpu.run_gpu exactly (10 val batches seed
90000+i, 10 test batches, same seeds), so the numbers compare
directly against transformer (val 8.847 / test 8.946) and trm_ttt
(val 2.862 / test 2.935) at 1500 steps, d=128, seed 0.

Extras, in the run's style: stack diagnostics at eval (mean depth,
push/pop/noop rates, action entropy) and a stack-ablation eval
(set_ablate(stack=True) zeroes the stack top read — same semantics
as the joint run's ablate_stack): if val ppl barely moves with the
stack killed, the stack is decoration on real text.

Result: results/torch-comp85-charlm-d128-wt2.json
"""
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import checkpoint
from comp85 import Comp85Model
from dilated_conv import DilatedConvTrunk
from looped import LoopedTransformerModel
from mamba3_hybrid import Mamba3HybridModel
from train import (DEFAULT_STEPS, LM_CORPUS, LM_SUFFIX, LM_VOCAB, RESULTS,
                   _make_lm, masked_acc, masked_ce)
from filler_tokens import (parse_filler_tokens, insert_filler_tokens,
                           build_bottleneck_mask, filler_read_mass,
                           filler_layout, extend_embedding_for_filler)

ROOT = Path(__file__).resolve().parent.parent.parent


def _newton_schulz5(g, steps=5):
    """Orthogonalise a 2D gradient via Newton-Schulz iteration (Muon,
    Jordan et al. 2024). Standard coefficients (3.4445, -4.7750,
    2.0315); input normalised by its Frobenius norm first."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g / (g.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * a_mat @ a_mat
        x = a * x + b_mat @ x
    return x


class Muon(torch.optim.Optimizer):
    """Muon (Jordan et al. 2024): momentum + Newton-Schulz
    orthogonalised updates. 2D params only (the caller splits the
    groups); lr is per param-group. Nesterov momentum, then
    orthogonalise, then scale by sqrt(max(1, rows/cols)) — the
    standard formulation. No weight decay here; the AdamW group
    carries wd for the non-matrix params.

    Candidate 147 diagnostics (stashed on the optimiser for the
    result JSON): `last_ns_residual` — mean orthogonalisation
    error of the Newton-Schulz output at the last step, ||X^T X -
    I||_F / sqrt(n) for tall X (||X X^T - I||_F / sqrt(m) for
    wide X), which is 0 for an exactly (semi-)orthogonal update
    and should be < 1e-2 after 5 iterations; `first_muon_update_
    norm_sq` / `first_adamw_update_norm_sq` — the squared norms
    of the Muon update and of the AdamW-equivalent update (same
    grads, lr `adamw_lr`, step-0 bias-corrected m-hat = g, v-hat
    = g^2, i.e. lr * g / (|g| + eps)) on the same params at step
    0, so the trainer can report their ratio. The ratio uses the
    NOMINAL Muon lr (group["initial_lr"]), not the warmed-up
    step-0 lr — see the step() comment. `adamw_lr` is
    diagnostic-only; it never changes the Muon update."""
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True,
                 ns_steps=5, adamw_lr=None):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov,
                        ns_steps=ns_steps, adamw_lr=adamw_lr)
        super().__init__(params, defaults)
        self.last_ns_residual = None
        self.first_muon_update_norm_sq = None
        self.first_adamw_update_norm_sq = None

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        residuals = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                assert g.ndim == 2, \
                    f"Muon got non-2D param {tuple(g.shape)}"
                state = self.state[p]
                first_step = "momentum_buffer" not in state
                if first_step:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(group["momentum"]).add_(g)
                upd = (g.add(buf, alpha=group["momentum"])
                       if group["nesterov"] else buf)
                upd = _newton_schulz5(upd, steps=group["ns_steps"])
                # NS residual BEFORE the width scaling below: the
                # scaling (sqrt(max(1, m/n))) deliberately makes a
                # tall update non-orthonormal, so the residual is
                # measured on the raw NS output. Tall (m >= n):
                # columns should be orthonormal; wide (m < n):
                # rows should be.
                if upd.size(0) >= upd.size(1):
                    _gram = upd.T @ upd
                    _eye = torch.eye(upd.size(1), device=upd.device,
                                     dtype=upd.dtype)
                    residuals.append(float(
                        (_gram - _eye).norm()
                        / (upd.size(1) ** 0.5)))
                else:
                    _gram = upd @ upd.T
                    _eye = torch.eye(upd.size(0), device=upd.device,
                                     dtype=upd.dtype)
                    residuals.append(float(
                        (_gram - _eye).norm()
                        / (upd.size(0) ** 0.5)))
                _scale = max(1, g.size(0) / g.size(1)) ** 0.5
                if first_step and group.get("adamw_lr") is not None:
                    # Step-0 update-norm ratio inputs, on the same
                    # (clipped) grads the Muon update sees: the
                    # Muon update is lr * _scale * NS(g); the
                    # AdamW-equivalent step-0 update is adamw_lr
                    # * g / (|g| + eps) (bias correction makes
                    # m-hat = g and v-hat = g^2 at step 0, so the
                    # betas drop out). Recorded once, at step 0.
                    # The Muon lr here is the NOMINAL lr
                    # (group["initial_lr"], set by the scheduler
                    # at construction): the trainer warms up from
                    # 0.01x base, so group["lr"] at step 0 is
                    # 100x below nominal and would shrink the
                    # ratio by 100x (measured 0.0038 before this
                    # fix — the ratio is defined at the nominal
                    # lrs, not the warmed-up step-0 lr). Without
                    # a scheduler there is no initial_lr and the
                    # current lr is the nominal one.
                    _muon_lr = group.get("initial_lr",
                                         group["lr"])
                    _muon_sq = float(
                        (_muon_lr * _scale * upd).norm() ** 2)
                    _adamw_sq = float(
                        (group["adamw_lr"] * g
                         / (g.abs() + 1e-8)).norm() ** 2)
                    self.first_muon_update_norm_sq = (
                        (self.first_muon_update_norm_sq or 0.0)
                        + _muon_sq)
                    self.first_adamw_update_norm_sq = (
                        (self.first_adamw_update_norm_sq or 0.0)
                        + _adamw_sq)
                upd *= _scale
                p.add_(upd, alpha=-group["lr"])
        if residuals:
            self.last_ns_residual = (sum(residuals)
                                     / len(residuals))
        return loss


def _split_muon_params(model, scope="all"):
    """Split 85's params for candidate 100 (Muon recipe, Matrix 31):
    trunk = Block MLP linears (the width-scaled hidden layers, lr
    muon_lr); mechanism = every other 2D matrix (mixer projections,
    stack controller, push/read, TTT projections, vocab head — widths
    fixed, lr base_lr); rest = embeddings (emb.weight, pos_emb),
    biases, norms, scalars (log_lr, alpha/beta_raw) — AdamW, lr
    base_lr, wd 0.01. Returns (trunk, mechanism, rest) param lists.

    Candidate 154 adds scope="hnet-global": the scoped group is
    every 2D matrix under the H-Net global stage — the backbone
    (Comp85Model, which runs only on super-chunks) — except the
    embeddings; the mechanism slot is empty and everything else
    (encoders, decoder, router scalars, head, norms) goes to
    AdamW. Returns (scoped, [], rest). The router contributes
    nothing to the scoped group: H-Net's router params
    (router1/2_w/tau/b) are all 0-D scalars, so there are no 2-D
    router matrices to scope — the pre-registered check in the
    154 spec fires and the scope is global-stage only (see the
    candidate file). Raises ValueError if scope="hnet-global" on
    a model with no backbone.* 2-D matrices (e.g. plain comp101).

    Embedding exclusion is suffix-based (n.endswith("emb.weight"))
    so the H-Net backbone embedding ("backbone.emb.weight") is
    excluded exactly like comp101's ("emb.weight"); the old
    exact-name check would have Muon-updated the backbone
    embedding on H-Net. Behaviour on comp101 is unchanged."""
    if scope == "hnet-global":
        scoped, rest = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if (p.ndim == 2 and n.startswith("backbone.")
                    and not n.endswith("emb.weight")
                    and "pos_emb" not in n):
                scoped.append(p)
            else:
                rest.append(p)
        if not scoped:
            raise ValueError(
                "--muon-scope hnet-global needs an H-Net model "
                "(no backbone.* 2-D matrices found)")
        return scoped, [], rest
    if scope != "all":
        raise ValueError(f"unknown --muon-scope {scope!r}")
    trunk, mech, rest = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and not n.endswith("emb.weight") \
                and "pos_emb" not in n:
            (trunk if ".mlp." in n else mech).append(p)
        else:
            rest.append(p)
    return trunk, mech, rest


def _charlm_logits(model, x):
    """Full-85-model LM logits for a char batch."""
    return model.charlm_logits(x)


def _copy_mask(x, y, window=64):
    """Candidate 116 (b): copy[b,t] = target y[b,t] appeared among
    the input tokens x[b, max(0,t-window+1):t+1] — i.e. among the
    context the model can see when predicting it (causal by
    construction: only input positions <= t are consulted)."""
    copy = torch.zeros_like(y, dtype=torch.bool)
    for k in range(window):
        if k == 0:
            shifted = x
        else:
            shifted = torch.full_like(x, -1)
            shifted[:, k:] = x[:, :-k]
        copy |= (y == shifted)
    return copy


def _copy_weighted_ce(logits, y, mask, x, w, window=64):
    """Candidate 116 (b): per-token CE with positions whose target
    already appeared in the last `window` context tokens upweighted
    by `w`. Normalised by the weighted mask sum, so the loss scale
    stays comparable to plain CE. Records the copy-token fraction
    (over masked positions) on the function for the result JSON."""
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                         y.reshape(-1), reduction="none").reshape(y.shape)
    copy = _copy_mask(x, y, window)
    wgt = torch.where(copy, torch.full_like(ce, float(w)),
                      torch.ones_like(ce))
    _copy_weighted_ce.last_copy_frac = float(
        ((copy & (mask > 0)).sum() / mask.sum().clamp(min=1)))
    return (ce * mask * wgt).sum() / (mask * wgt).sum().clamp(min=1)


def _focal_weighted_ce(logits, y, mask, gamma):
    """Candidate 136: focal-weighted per-token CE — w_t =
    (1 - p_target)^gamma from the model's own softmax
    probabilities, DETACHED (a weighting, not a learnable
    target), mean-normalised to 1.0 over the masked positions
    so the loss scale stays comparable to plain CE. gamma=0.0
    gives w=1 exactly (plain CE). Records the hard-token
    weight mass (share of total weight on tokens with
    p_target < 0.1) and the mean weight on hard (p < 0.1) vs
    easy (p >= 0.9) tokens on the function for the result
    JSON. Eval stays pure unweighted CE (see _eval_lm)."""
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                         y.reshape(-1), reduction="none").reshape(y.shape)
    with torch.no_grad():
        logp = F.log_softmax(logits.float(), dim=-1)
        p_target = torch.exp(logp.gather(-1, y.unsqueeze(-1))
                             .squeeze(-1))
        w = (1.0 - p_target) ** gamma
        m = mask > 0
        w_sum = (w * m).sum().clamp(min=1)
        _focal_weighted_ce.last_hard_mass = float(
            ((w * m * (p_target < 0.1)).sum() / w_sum))
        _hard = m & (p_target < 0.1)
        _easy = m & (p_target >= 0.9)
        _focal_weighted_ce.last_hard_w = (
            float(w[_hard].mean()) if _hard.any() else None)
        _focal_weighted_ce.last_easy_w = (
            float(w[_easy].mean()) if _easy.any() else None)
        w_mean = (w * m).sum() / m.sum().clamp(min=1)
        w = w / w_mean.clamp(min=1e-12)
    return (ce * mask * w).sum() / mask.sum().clamp(min=1)


def _charlm_train_loss(model, x, y, mask, mtp=False, mtp_coef=0.5,
                       mtp_lambda=None, mtp_horizon4=False,
                       headread_sup=False, headread_sup_coef=0.5,
                       copy_reweight=1.0, copy_window=64,
                       focal_gamma=0.0, act_ponder=0.0):
    """Training loss: main next-token CE, plus (when mtp=True) the
    multi-token prediction aux terms — CE for t+2 and t+3 from the
    same hidden state, each weighted by mtp_coef (batch 7, Gloeckle
    et al. arXiv:2404.19737) — and (when headread_sup=True) the
    lattice-readout supervision aux term (batch 22): CE of the
    SHARED head reading the perblock lattice readout ALONE,
    weighted by headread_sup_coef. The readout is the same vector
    added to the hidden, so the aux loss trains the lattice states
    to be independently predictive of the next token instead of
    coasting as a conditioning signal inside the sum. Unlike MTP
    it does NOT touch the shared hidden (the main hidden keeps its
    single t+1 job), so it cannot dilute the t+1 prediction the
    way MTP did. Returns (loss, mtp2_loss, mtp3_loss, sup_loss);
    the aux losses are None when their flag is off. Candidate 134
    (mtp_lambda=(L2, L4), mtp_horizon4=True): the second offset is
    t+4 instead of t+3, the third return value is the t+4 CE, and
    the aux terms are weighted by L2 and L4 separately instead of
    one shared mtp_coef. Eval stays
    pure main CE (see _eval_lm), so the val number is comparable
    across runs. The readout is causal (z_t only) and the aux
    target is the same next-token target as the main loss, so no
    future-token path exists. Raises if sup is on but the model
    stashed no readout (sup without a headread would be a silent
    no-op). Candidate 136 (focal_gamma != 0.0): the main CE is
    focal-weighted (w_t = (1 - p_target)^gamma, detached,
    mean-normalised to 1.0) — training only, eval stays pure CE.
    Candidate 137 (act_ponder != 0.0 with an ACT model): the
    mean ponder cost the TTT layer stashed on its last forward
    (extra micro-steps + ACT remainder, 0 for a 1-step position)
    is added to the main CE, weighted by act_ponder — training
    only, eval stays pure CE. The ponder tensor carries the
    graph (its gradient reaches the halting unit through the
    ACT remainder); when the model has no ACT layer the stash
    is None and this is a no-op."""
    def _add_act_ponder(main):
        ponder = getattr(model.ttt_block.mixer, "last_act_ponder",
                         None)
        if ponder is not None and act_ponder:
            return main + act_ponder * ponder
        return main
    if not mtp and not headread_sup:
        logits = _charlm_logits(model, x)
        if copy_reweight != 1.0:
            return _add_act_ponder(_copy_weighted_ce(
                logits, y, mask, x, copy_reweight,
                copy_window)), None, None, None
        if focal_gamma != 0.0:
            return _add_act_ponder(_focal_weighted_ce(
                logits, y, mask, focal_gamma)), \
                None, None, None
        return _add_act_ponder(masked_ce(logits, y, mask)), \
            None, None, None
    h = model.charlm_hidden(x)
    logits = model.mqar_head(h)
    main = masked_ce(logits, y, mask)
    if copy_reweight != 1.0:
        main = _copy_weighted_ce(logits, y, mask, x, copy_reweight,
                                 copy_window)
    elif focal_gamma != 0.0:
        main = _focal_weighted_ce(logits, y, mask, focal_gamma)
    c2 = c3 = None
    if mtp:
        l2, l3 = model.mtp_logits(h)
        y2 = torch.empty_like(y)
        y2[:, :-1] = y[:, 1:]
        y2[:, -1] = y[:, -1]
        m2 = torch.zeros_like(mask)
        m2[:, :-1] = mask[:, 1:]
        c2 = masked_ce(l2, y2, m2)
        if mtp_horizon4:
            # Candidate 134: second offset is t+4 — target at
            # position t is the token at t+4, i.e. y[:, t+3];
            # the last three positions have no t+4 target
            # (mask 0, same fill convention as y2/y3 above).
            y4 = torch.empty_like(y)
            y4[:, :-3] = y[:, 3:]
            y4[:, -3:] = y[:, -3:]
            m4 = torch.zeros_like(mask)
            m4[:, :-3] = mask[:, 3:]
            c3 = masked_ce(l3, y4, m4)
            lam2, lam4 = mtp_lambda if mtp_lambda is not None \
                else (mtp_coef, mtp_coef)
            main = main + lam2 * c2 + lam4 * c3
        else:
            y3 = torch.empty_like(y)
            y3[:, :-2] = y[:, 2:]
            y3[:, -2:] = y[:, -2:]
            m3 = torch.zeros_like(mask)
            m3[:, :-2] = mask[:, 2:]
            c3 = masked_ce(l3, y3, m3)
            main = main + mtp_coef * (c2 + c3)
    sup = None
    if headread_sup:
        read = model.last_headread
        if read is None:
            raise ValueError(
                "lattice-headread-sup is on but the model stashed "
                "no readout — sup requires a headread (perblock); "
                "refusing to run a silent no-op")
        sup = masked_ce(model.mqar_head(read), y, mask)
        main = main + headread_sup_coef * sup
    return _add_act_ponder(main), c2, c3, sup


def _set_tau(model, tau):
    for blk in model.stack_layers:
        blk.mixer.set_tau(tau)


def _set_mlstm_step(model, step):
    """Candidate 153: tell the mLSTM mixers the training step —
    the NS5 scaffold anneals on the step count, so the cell
    needs it told to it (same pattern as _set_tau, over the
    recall mixers instead of the stack). Called in the training
    loop only, never in eval: an eval's scaffold state is the
    last training step's, which is what the anneal means."""
    for blk in getattr(model, "recall_layers", []):
        _mx = getattr(blk, "mixer", None)
        if hasattr(_mx, "set_step"):
            _mx.set_step(step)


def _eval_lm(model, lm, batch, dev, split, filler=None,
             focal_diag=False, act_diag=False):
    """(acc, loss) over 10 fresh batches, plus stack diagnostics.

    filler (candidate 127/129): None = old path exactly; otherwise
    a (k, m, filler_id) tuple — every batch gets the filler
    insertion (same deterministic layout as training) and the diag
    gains filler_attn_mass / filler_attn_mass_chance, the mean
    TwoHop read weight from real positions onto filler positions
    in the first recall block over the 10 batches, against its
    chance level. The bottleneck read mask itself lives on the
    recall mixers (set once per run by run_charlm85)."""
    model.eval()
    accs, losses = [], []
    filler_mass, filler_chance = None, None
    if filler is not None:
        fk, fm, filler_id = filler
        _, is_filler = filler_layout(lm.seq_len, fk, fm)
        mass_sum, chance_sum, mass_n = 0.0, 0.0, 0
    # Candidate 133 copy diagnostics (None when the copy channel
    # is off): the top-10 frequent tokens from the TRAIN corpus
    # define the frequent/rare split; the unigram baseline on the
    # rare split is the share of the most frequent rare token
    # among rare tokens (the accuracy of always guessing it).
    copy_diag = None
    if getattr(model, "copy_channel", 0):
        _counts = torch.bincount(lm.train, minlength=lm.vocab)
        _top10 = torch.topk(_counts, 10).indices
        _rare_counts = _counts.clone()
        _rare_counts[_top10] = 0
        copy_diag = {"gate_sum": 0.0, "gate_n": 0,
                     "correct": 0, "correct_freq": 0,
                     "correct_rare": 0, "n_freq": 0, "n_rare": 0,
                     "unigram_rare": float(_rare_counts.max())
                     / max(int(_rare_counts.sum()), 1),
                     "top10": _top10}
    # Candidate 134 MTP diagnostics (None unless mtp_horizon4):
    # t+2 / t+4 head accuracy on the eval split, against the
    # unigram baseline (accuracy of always predicting the most
    # frequent TRAIN char). Same shifted targets as training.
    mtp_diag = None
    if getattr(model, "mtp_horizon4", False):
        _counts = torch.bincount(lm.train, minlength=lm.vocab)
        mtp_diag = {"correct2": 0, "correct4": 0, "n2": 0, "n4": 0,
                    "n_unigram": 0, "n_tot": 0,
                    "top1": int(_counts.argmax())}
    # Candidate 136 focal diagnostics (None unless focal_diag):
    # val CE split into rare vs common tokens. SPEC DEVIATION,
    # documented: the spec says bottom-quartile / top-quartile
    # of types by TRAIN frequency, but at char level that split
    # is unmeasurable — the bottom quartile is 288 types with
    # <= 1 train occurrence each (148 occurrences in 10.9M
    # train chars, ~0 positions in a 10-batch eval), so its
    # "val" would be the CE of 0-2 tokens: pure noise, and a
    # verdict must never rest on it. The split below uses the
    # run's existing frequent/rare convention from candidate
    # 133: common = the top-10 most frequent train chars,
    # rare = every other type (~25-30% of eval positions, so
    # the mean is stable). Same question the spec asks —
    # does focal improve the long tail while holding the
    # frequent chars — with a split that can actually be
    # measured. Reported as perplexity, with position counts
    # so the driver can verify the split is populated.
    focal_split = None
    if focal_diag:
        _counts = torch.bincount(lm.train, minlength=lm.vocab)
        _top10 = torch.topk(_counts, 10).indices
        focal_split = {"top10": _top10,
                       "rare_sum": 0.0, "rare_n": 0,
                       "common_sum": 0.0, "common_n": 0}
    # Candidate 137 ACT diagnostics (None unless act_diag):
    # mean micro-steps per position, split by position type.
    # The split is attributed to the INPUT token at the
    # position (the mechanism acts on the TTT update for
    # that input): rare = input outside the top-10 most
    # frequent train chars, common = inside it (the 133
    # convention, same as focal); word-initial = the
    # previous input token is a space, word-internal =
    # anything else. Position 0 is excluded from the word
    # split (its predecessor is outside the batch, unknown).
    # If the model has no ACT layer the stash is None and the
    # split stays empty (all None) instead of crashing.
    act_split = None
    if act_diag:
        _counts = torch.bincount(lm.train, minlength=lm.vocab)
        _top10 = torch.topk(_counts, 10).indices
        _space_id = lm.stoi.get(" ") if hasattr(lm, "stoi") else None
        act_split = {"top10": _top10, "space_id": _space_id,
                     "sum": 0.0, "n": 0,
                     "rare_sum": 0.0, "rare_n": 0,
                     "common_sum": 0.0, "common_n": 0,
                     "wordinit_sum": 0.0, "wordinit_n": 0,
                     "wordinternal_sum": 0.0, "wordinternal_n": 0}
    # Candidate 138 expert-choice MoE diagnostics (None unless
    # moe_experts > 1): per-expert mean TRAIN frequency of the
    # input tokens each expert chose, and the rare fraction of
    # each expert's chosen tokens (top-10 = common, the 133
    # convention), plus the mean pairwise Jaccard overlap of
    # the experts' chosen token sets and the router entropy —
    # all over the 10 eval batches and all MoE blocks. The
    # choice masks are stashed per module on each forward; the
    # trainer reads them here because only it sees the token
    # ids. Overlap below ~0.5 = the experts specialise, above
    # ~0.8 = the same function N times (the spec's diagnostic
    # split). No flag needed: the model carries moe_experts.
    moe_freq = None
    if getattr(model, "moe_experts", 1) > 1:
        _counts = torch.bincount(lm.train, minlength=lm.vocab)
        _n_exp = int(model.moe_experts)
        moe_freq = {"freq": _counts.float()
                    / max(int(_counts.sum()), 1),
                    "top10": torch.topk(_counts, 10).indices,
                    "n_exp": _n_exp,
                    "freq_sum": [0.0] * _n_exp,
                    "freq_n": [0] * _n_exp,
                    "rare_n": [0] * _n_exp,
                    "overlap_sum": 0.0, "overlap_n": 0,
                    "entropy_sum": 0.0, "entropy_n": 0}
    # Candidate 139 learned state reset diagnostics (None unless
    # the model carries state_reset): mean reset rate overall,
    # split into boundary positions (the position after '.', '!',
    # '?', or a newline in the input) vs mid-sentence positions,
    # and eval CE split into the first 8 positions after a
    # sentence boundary vs all other positions. The split is
    # attributed to the INPUT token at the position (the 137
    # convention): the reset rate r_t is the gate's output for
    # input x_t, and the boundary test is whether x_{t-1} is a
    # boundary char — the gate fires at the position after a
    # boundary, before the new sentence's tokens are written.
    # Position 0 is excluded from both splits (its predecessor
    # is outside the batch, unknown). The reset rates are
    # stashed per forward on the TTT layer (last_reset_rates,
    # (B, T)); the trainer reads them here because only it
    # sees the token ids. If the stash is None the split stays
    # empty instead of crashing. No flag needed: the model
    # carries state_reset.
    reset_split = None
    if getattr(model, "state_reset", False):
        _stoi = lm.stoi if hasattr(lm, "stoi") else {}
        _bids = [_stoi.get(c) for c in (".", "!", "?", "\n")]
        reset_split = {"bids": [b for b in _bids
                                if b is not None],
                       "sum": 0.0, "n": 0,
                       "bnd_sum": 0.0, "bnd_n": 0,
                       "mid_sum": 0.0, "mid_n": 0,
                       "pb_sum": 0.0, "pb_n": 0,
                       "ot_sum": 0.0, "ot_n": 0}
    # Candidate 140 bigram diagnostics (None unless the model
    # carries bigram_embed): eval CE split into high-MI positions
    # (the pair (x_{t-1}, x_t) is in the top quartile of bigram
    # mutual information on the TRAIN text) vs low-MI positions
    # (bottom quartile), plus eval CE on rare-pair positions
    # (the pair occurs fewer than 10 times in training). MI(a,b)
    # = log [ P(a,b) / (P(a) P(b)) ] from train counts; pairs
    # never seen in training have MI -inf (in neither MI split)
    # and count 0 (in the rare split). Position 0 is excluded
    # from all three splits (its pair is outside the batch).
    # The split is attributed to the pair that conditions the
    # embedding at t — the same pair the modulation reads. The
    # gate value and the modulation-norm ratio are accumulated
    # per batch from the model's stash (see _bigram_embedded).
    # No flag needed: the model carries bigram_embed.
    bigram_split = None
    if getattr(model, "bigram_embed", False):
        _c1 = torch.bincount(lm.train, minlength=lm.vocab).float()
        _pv = lm.train[:-1].long()
        _cv = lm.train[1:].long()
        _bi = torch.bincount(_pv * lm.vocab + _cv,
                             minlength=lm.vocab * lm.vocab)
        _bi = _bi.reshape(lm.vocab, lm.vocab).float()
        _nbi = float(len(lm.train) - 1)
        _ca = _c1.unsqueeze(1).expand(lm.vocab, lm.vocab)
        _cb = _c1.unsqueeze(0).expand(lm.vocab, lm.vocab)
        _mi = torch.full((lm.vocab, lm.vocab), float("-inf"))
        _nz = _bi > 0
        _mi[_nz] = torch.log(_bi[_nz] * _nbi
                             / (_ca[_nz] * _cb[_nz]))
        _miv = _mi[_nz]
        bigram_split = {"mi": _mi, "counts": _bi,
                        "q_lo": torch.quantile(_miv, 0.25),
                        "q_hi": torch.quantile(_miv, 0.75),
                        "gate_sum": 0.0, "gate_n": 0,
                        "mod_sum": 0.0, "mod_n": 0,
                        "hi_sum": 0.0, "hi_n": 0,
                        "lo_sum": 0.0, "lo_n": 0,
                        "rare_sum": 0.0, "rare_n": 0}
    # Candidate 142 diffqk diagnostics (None unless the model
    # carries a diffqk block): mean lambda over heads, sink mass
    # on map 1, sink mass on the effective subtracted map — from
    # the block's stash (see Comp85Model.diffqk_diag; the stash
    # refreshes on every backbone_hidden forward). No flag needed:
    # the model carries the block.
    diffqk_split = None
    if getattr(model, "diffqk_block", None) is not None:
        diffqk_split = {"lam_sum": 0.0, "lam_n": 0,
                        "sink_sum": 0.0, "sink_n": 0,
                        "sinke_sum": 0.0, "sinke_n": 0}
    # Candidate 141 Mamba-3 hybrid diagnostics (None unless the
    # model carries mamba3_hybrid): mean SSM state norm and mean
    # Delta over the eval batches, from the model's stash (see
    # Mamba3HybridModel.mamba3_diag — the stash refreshes on
    # every charlm_hidden forward). No flag needed: the model
    # carries mamba3_hybrid.
    mamba3_split = None
    if getattr(model, "mamba3_hybrid", False):
        mamba3_split = {"norm_sum": 0.0, "norm_n": 0,
                        "dt_sum": 0.0, "dt_n": 0}
    # Candidate 182 dilated-conv-trunk diagnostics (None
    # unless the model carries conv_trunk): mean gate value
    # and mean skip-sum norm over the eval batches, from
    # the model's stash (see DilatedConvTrunk.conv_diag —
    # the stash refreshes on every charlm_hidden forward).
    # No flag needed: the model carries conv_trunk.
    conv_trunk_split = None
    if getattr(model, "conv_trunk", False):
        conv_trunk_split = {"gate_sum": 0.0, "gate_n": 0,
                            "skip_sum": 0.0, "skip_n": 0}
    # Candidate 143 mLSTM diagnostics (None unless the model
    # carries the mLSTM mixer): mean forget-gate value / range
    # and effective rank of the matrix state over the eval
    # batches, from the mixers' stash (see
    # Comp85Model.mlstm_diag — the stash refreshes on every
    # backbone_hidden forward). No flag needed: the model
    # carries the mixer.
    mlstm_split = None
    if getattr(model, "mixer_mlstm", False):
        mlstm_split = {"gate_sum": 0.0, "gate_n": 0,
                       "range_sum": 0.0, "range_n": 0,
                       "rank_sum": 0.0, "rank_n": 0,
                       "denom_sum": 0.0, "denom_n": 0,
                       # Candidate 153: NS residual (sticky
                       # while the scaffold is on) and the rank
                       # at the anneal step (sticky snapshot).
                       "nsres_sum": 0.0, "nsres_n": 0,
                       "rank100_sum": 0.0, "rank100_n": 0}
    # Candidate 148 LaCT diagnostics (None unless the model
    # carries the LaCT layer): mean fast-weight update norm,
    # mean / range of the surprise (per-token associative loss)
    # over the eval batches, from the layer's stash (see
    # Comp85Model.lact_diag — the stash refreshes on every
    # backbone_hidden forward), plus the post-boundary /
    # mid-chunk vals, computed here from per-position CE:
    # post-boundary = positions in the first 32 chars after a
    # chunk boundary that had a preceding chunk (t >= chunk,
    # t % chunk < 32); mid-chunk = positions at least 32 past
    # a boundary (t % chunk >= 32). No flag needed: the model
    # carries the layer.
    lact_split = None
    if getattr(model, "ttt_lact", False):
        lact_split = {"update_sum": 0.0, "update_n": 0,
                      "surprise_sum": 0.0, "surprise_n": 0,
                      "range_sum": 0.0, "range_n": 0,
                      "post_sum": 0.0, "post_n": 0,
                      "mid_sum": 0.0, "mid_n": 0}
    # Candidate 145 HGRN2 diagnostics (None unless the model
    # carries the HGRN2 mixer): per-block mean forget-gate
    # value lam, mean gate range and effective rank of the
    # matrix state over the eval batches, from the mixers'
    # stash (see Comp85Model.hgrn2_diag — the stash refreshes
    # on every backbone_hidden forward). No flag needed: the
    # model carries the mixer.
    hgrn2_split = None
    if getattr(model, "mixer_hgrn2", False):
        hgrn2_split = {"lam0_sum": 0.0, "lam0_n": 0,
                       "lam1_sum": 0.0, "lam1_n": 0,
                       "range_sum": 0.0, "range_n": 0,
                       "rank_sum": 0.0, "rank_n": 0}
    # Candidate 160 gated-residual diagnostics (None unless the
    # model carries the gate): per-block alpha over the eval
    # batches, from the model's stash (see
    # Comp85Model.residual_alpha_diag). Alpha is a parameter,
    # not a per-batch stash, so the mean over batches is the
    # value itself — the same aggregation as 150's per-block
    # lambda, as a list in trunk order [recall0, recall1, TTT,
    # stack0, stack1]. No flag needed: the model carries the
    # gate (both the learned arm and the frozen-1 ablation
    # report it; frozen-1 is [1.0] * 5 by construction).
    resid_alpha_split = None
    if getattr(model, "residual_alpha", None) is not None:
        _n_alpha = len(model.residual_alpha)
        resid_alpha_split = {"alpha_sum": [0.0] * _n_alpha,
                             "alpha_n": 0}
    # Candidate 146 hyper-connection diagnostics (None unless
    # the model carries hyper-connections): mean pairwise
    # stream cosine, read shares (a list of n means, summed
    # elementwise over batches) and B off-diagonal mass over
    # the eval batches, from the modules' stash (see
    # Comp85Model.hyperconn_diag — the cosine stash refreshes
    # on every backbone_hidden forward; the shares / mass
    # come from the parameters). No flag needed: the model
    # carries the modules.
    hyperconn_split = None
    if getattr(model, "hyperconn_n", 0):
        hyperconn_split = {"cos_sum": 0.0, "cos_n": 0,
                           "shares_sum": None, "shares_n": 0,
                           "b_sum": 0.0, "b_n": 0,
                           "gain_sum": 0.0, "gain_n": 0,
                           "gain_raw_sum": 0.0, "gain_raw_n": 0,
                           "htilde_sum": 0.0, "htilde_n": 0,
                           "htilde_range_sum": 0.0,
                           "htilde_range_n": 0}
    # Candidate 144 looped-transformer diagnostics (None unless
    # the model is the looped trunk): mean recursion-1 CE and
    # mean shared-cache attention mass over the eval batches,
    # from the model's stash (see
    # LoopedTransformerModel.lpt_diag — the stash refreshes on
    # every charlm_logits forward; the rec1 CE is computed here
    # from the stashed detached rec1 logits with the same
    # masked_ce as the main loss, so rec1 val is exactly
    # comparable to the last-recursion val). No flag needed: the
    # model carries looped=True.
    lpt_split = None
    if getattr(model, "looped", False):
        lpt_split = {"rec1_sum": 0.0, "rec1_n": 0,
                     "mass_sum": 0.0, "mass_n": 0}
    with torch.no_grad():
        for i in range(10):
            x, y, mask = lm.batch(batch, seed=90000 + i, split=split)
            if filler is not None:
                x, y, mask, _ = insert_filler_tokens(
                    x, y, mask, fk, fm, filler_id)
            x, y, mask = x.to(dev), y.to(dev), mask.to(dev)
            logits = _charlm_logits(model, x)
            losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
            if focal_split is not None:
                _ce = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    y.reshape(-1), reduction="none").reshape(y.shape)
                _m = mask > 0
                _is_common = torch.isin(
                    y, focal_split["top10"].to(y.device))
                _r = _m & ~_is_common
                _c = _m & _is_common
                focal_split["rare_sum"] += float((_ce * _r).sum())
                focal_split["rare_n"] += int(_r.sum())
                focal_split["common_sum"] += float((_ce * _c).sum())
                focal_split["common_n"] += int(_c.sum())
            if act_split is not None:
                _steps = getattr(model.ttt_block.mixer,
                                 "last_act_steps", None)
                if _steps is not None:
                    _s = _steps.to(x.device)
                    _m = mask > 0
                    _is_common = torch.isin(
                        x, act_split["top10"].to(x.device))
                    _r = _m & ~_is_common
                    _c = _m & _is_common
                    act_split["sum"] += float((_s * _m).sum())
                    act_split["n"] += int(_m.sum())
                    act_split["rare_sum"] += float((_s * _r).sum())
                    act_split["rare_n"] += int(_r.sum())
                    act_split["common_sum"] += float((_s * _c).sum())
                    act_split["common_n"] += int(_c.sum())
                    if act_split["space_id"] is not None:
                        _prev = torch.full_like(x, -1)
                        _prev[:, 1:] = x[:, :-1]
                        _pos = torch.arange(
                            x.size(1), device=x.device).unsqueeze(0)
                        _wi = _m & (_prev == act_split["space_id"])
                        _wn = (_m & (_prev != act_split["space_id"])
                               & (_pos > 0))
                        act_split["wordinit_sum"] += float(
                            (_s * _wi).sum())
                        act_split["wordinit_n"] += int(_wi.sum())
                        act_split["wordinternal_sum"] += float(
                            (_s * _wn).sum())
                        act_split["wordinternal_n"] += int(_wn.sum())
            if moe_freq is not None:
                # Candidate 138: read each expert-choice module's
                # stashed choice mask for this batch (the last
                # forward) and accumulate the per-expert token
                # frequencies / rare fractions.
                for _m in model.moe_ec_modules():
                    _mask = _m.last_choice_mask
                    if _mask is None:
                        continue
                    _xf = x.reshape(-1)
                    _f = moe_freq["freq"].to(x.device)[_xf]
                    _is_rare = ~torch.isin(
                        _xf, moe_freq["top10"].to(x.device))
                    for _e in range(moe_freq["n_exp"]):
                        _sel = _mask[_e]
                        _ne = int(_sel.sum())
                        if _ne:
                            moe_freq["freq_sum"][_e] += float(
                                _f[_sel].sum())
                            moe_freq["freq_n"][_e] += _ne
                            moe_freq["rare_n"][_e] += int(
                                (_sel & _is_rare).sum())
                    moe_freq["overlap_sum"] += _m.last_overlap
                    moe_freq["entropy_sum"] += _m.last_router_entropy
                    moe_freq["overlap_n"] += 1
                    moe_freq["entropy_n"] += 1
            if reset_split is not None:
                # Candidate 139: read the TTT layer's stashed
                # per-position reset rates for this batch and
                # accumulate the overall / boundary /
                # mid-sentence rate means and the
                # post-boundary / other CE split.
                _rr = getattr(model.ttt_block.mixer,
                              "last_reset_rates", None)
                if _rr is not None:
                    _r = _rr.to(x.device)
                    _m = mask > 0
                    reset_split["sum"] += float((_r * _m).sum())
                    reset_split["n"] += int(_m.sum())
                    _ce = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        y.reshape(-1),
                        reduction="none").reshape(y.shape)
                    if reset_split["bids"]:
                        _bids_t = torch.tensor(
                            reset_split["bids"], device=x.device)
                        _is_b = torch.isin(x, _bids_t)
                        _bnd = torch.zeros_like(_is_b)
                        _bnd[:, 1:] = _is_b[:, :-1]
                        _mid = torch.zeros_like(_is_b)
                        _mid[:, 1:] = ~_is_b[:, :-1]
                        _pb = torch.zeros_like(_is_b)
                        for _k in range(1, 9):
                            _pb[:, _k:] |= _is_b[:, :-_k]
                        _rb = _m & _bnd
                        _rm = _m & _mid
                        reset_split["bnd_sum"] += float(
                            (_r * _rb).sum())
                        reset_split["bnd_n"] += int(_rb.sum())
                        reset_split["mid_sum"] += float(
                            (_r * _rm).sum())
                        reset_split["mid_n"] += int(_rm.sum())
                        _p = _m & _pb
                        _o = _m & ~_pb
                        reset_split["pb_sum"] += float(
                            (_ce * _p).sum())
                        reset_split["pb_n"] += int(_p.sum())
                        reset_split["ot_sum"] += float(
                            (_ce * _o).sum())
                        reset_split["ot_n"] += int(_o.sum())
                    else:
                        # No boundary chars in the vocab (should
                        # not happen on WikiText-2): the CE split
                        # falls back to all-other.
                        reset_split["ot_sum"] += float(
                            (_ce * _m).sum())
                        reset_split["ot_n"] += int(_m.sum())
            if bigram_split is not None:
                # Candidate 140: read the model's stashed gate /
                # modulation-norm ratio for this batch and split
                # the CE into high-MI / low-MI / rare-pair
                # positions by the pair (x_{t-1}, x_t) that
                # conditions the embedding at t.
                if model.last_bigram_gate is not None:
                    bigram_split["gate_sum"] += \
                        model.last_bigram_gate
                    bigram_split["gate_n"] += 1
                if model.last_bigram_mod_norm is not None:
                    bigram_split["mod_sum"] += \
                        model.last_bigram_mod_norm
                    bigram_split["mod_n"] += 1
                _ce = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    y.reshape(-1),
                    reduction="none").reshape(y.shape)
                _m = mask > 0
                _mi_b = bigram_split["mi"].to(x.device)[
                    x[:, :-1], x[:, 1:]]
                _cnt_b = bigram_split["counts"].to(x.device)[
                    x[:, :-1], x[:, 1:]]
                _ce1 = _ce[:, 1:]
                _m1 = _m[:, 1:]
                _hi = _m1 & (_mi_b >= bigram_split["q_hi"])
                _lo = _m1 & (_mi_b <= bigram_split["q_lo"])
                _rare = _m1 & (_cnt_b < 10)
                bigram_split["hi_sum"] += float((_ce1 * _hi).sum())
                bigram_split["hi_n"] += int(_hi.sum())
                bigram_split["lo_sum"] += float((_ce1 * _lo).sum())
                bigram_split["lo_n"] += int(_lo.sum())
                bigram_split["rare_sum"] += float(
                    (_ce1 * _rare).sum())
                bigram_split["rare_n"] += int(_rare.sum())
            if diffqk_split is not None:
                # Candidate 142: read the block's stashed lambda /
                # sink masses for this batch.
                _dq = model.diffqk_diag()
                if _dq is not None:
                    if _dq["last_diff_lambda_mean"] is not None:
                        diffqk_split["lam_sum"] += \
                            _dq["last_diff_lambda_mean"]
                        diffqk_split["lam_n"] += 1
                    if _dq["last_sink_mass"] is not None:
                        diffqk_split["sink_sum"] += \
                            _dq["last_sink_mass"]
                        diffqk_split["sink_n"] += 1
                    if _dq["last_sink_mass_eff"] is not None:
                        diffqk_split["sinke_sum"] += \
                            _dq["last_sink_mass_eff"]
                        diffqk_split["sinke_n"] += 1
            if mamba3_split is not None:
                # Candidate 141: read the model's stashed SSM
                # state norm / Delta mean for this batch.
                if model.last_mamba3_state_norm is not None:
                    mamba3_split["norm_sum"] += \
                        model.last_mamba3_state_norm
                    mamba3_split["norm_n"] += 1
                if model.last_mamba3_delta_mean is not None:
                    mamba3_split["dt_sum"] += \
                        model.last_mamba3_delta_mean
                    mamba3_split["dt_n"] += 1
            if conv_trunk_split is not None:
                # Candidate 182: read the model's stashed
                # gate mean / skip norm for this batch.
                if model.last_conv_gate_mean is not None:
                    conv_trunk_split["gate_sum"] += \
                        model.last_conv_gate_mean
                    conv_trunk_split["gate_n"] += 1
                if model.last_conv_skip_norm is not None:
                    conv_trunk_split["skip_sum"] += \
                        model.last_conv_skip_norm
                    conv_trunk_split["skip_n"] += 1
            if mlstm_split is not None:
                # Candidate 143: read the mixers' stashed gate
                # mean / range / state rank / denominator for
                # this batch.
                _ml = model.mlstm_diag()
                if _ml is not None:
                    if _ml["last_mlstm_gate_mean"] is not None:
                        mlstm_split["gate_sum"] += \
                            _ml["last_mlstm_gate_mean"]
                        mlstm_split["gate_n"] += 1
                    if _ml["last_mlstm_gate_range"] is not None:
                        mlstm_split["range_sum"] += \
                            _ml["last_mlstm_gate_range"]
                        mlstm_split["range_n"] += 1
                    if _ml["last_mlstm_state_rank"] is not None:
                        mlstm_split["rank_sum"] += \
                            _ml["last_mlstm_state_rank"]
                        mlstm_split["rank_n"] += 1
                    if _ml["last_mlstm_denom_mean"] is not None:
                        mlstm_split["denom_sum"] += \
                            _ml["last_mlstm_denom_mean"]
                        mlstm_split["denom_n"] += 1
                    # Candidate 153: NS residual (sticky while
                    # the scaffold is on) and rank at the
                    # anneal step (sticky snapshot).
                    if _ml["last_mlstm_ns_residual"] is not None:
                        mlstm_split["nsres_sum"] += \
                            _ml["last_mlstm_ns_residual"]
                        mlstm_split["nsres_n"] += 1
                    if _ml["last_mlstm_rank_step100"] is not None:
                        mlstm_split["rank100_sum"] += \
                            _ml["last_mlstm_rank_step100"]
                        mlstm_split["rank100_n"] += 1
            if lact_split is not None:
                # Candidate 148: read the LaCT layer's stashed
                # update norm / surprise stats for this batch,
                # and split the CE into post-boundary /
                # mid-chunk positions by the position index
                # relative to the chunk boundaries (see the
                # lact_split comment above for the masks).
                _lc = model.lact_diag()
                if _lc is not None:
                    if _lc["last_lact_update_norm"] is not None:
                        lact_split["update_sum"] += \
                            _lc["last_lact_update_norm"]
                        lact_split["update_n"] += 1
                    if _lc["last_lact_surprise_mean"] is not None:
                        lact_split["surprise_sum"] += \
                            _lc["last_lact_surprise_mean"]
                        lact_split["surprise_n"] += 1
                    if _lc["last_lact_surprise_range"] is not None:
                        lact_split["range_sum"] += \
                            _lc["last_lact_surprise_range"]
                        lact_split["range_n"] += 1
                _ce = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    y.reshape(-1),
                    reduction="none").reshape(y.shape)
                _m = mask > 0
                _c = int(getattr(model, "lact_chunk", 256))
                _pos = torch.arange(
                    x.size(1), device=x.device).unsqueeze(0)
                _post = _m & (_pos >= _c) & ((_pos % _c) < 32)
                _mid = _m & ((_pos % _c) >= 32)
                lact_split["post_sum"] += float((_ce * _post).sum())
                lact_split["post_n"] += int(_post.sum())
                lact_split["mid_sum"] += float((_ce * _mid).sum())
                lact_split["mid_n"] += int(_mid.sum())
            if hgrn2_split is not None:
                # Candidate 145: read the mixers' stashed
                # per-block lambda means / gate range / state
                # rank for this batch.
                _hg = model.hgrn2_diag()
                if _hg is not None:
                    if _hg["last_hgrn2_lambda_block0"] is not None:
                        hgrn2_split["lam0_sum"] += \
                            _hg["last_hgrn2_lambda_block0"]
                        hgrn2_split["lam0_n"] += 1
                    if _hg["last_hgrn2_lambda_block1"] is not None:
                        hgrn2_split["lam1_sum"] += \
                            _hg["last_hgrn2_lambda_block1"]
                        hgrn2_split["lam1_n"] += 1
                    if _hg["last_hgrn2_gate_range"] is not None:
                        hgrn2_split["range_sum"] += \
                            _hg["last_hgrn2_gate_range"]
                        hgrn2_split["range_n"] += 1
                    if _hg["last_hgrn2_state_rank"] is not None:
                        hgrn2_split["rank_sum"] += \
                            _hg["last_hgrn2_state_rank"]
                        hgrn2_split["rank_n"] += 1
            if resid_alpha_split is not None:
                # Candidate 160: read the model's per-block
                # alpha for this batch (a parameter, so the
                # same value every batch — the mean is the
                # value itself).
                _ra = model.residual_alpha_diag()
                if _ra is not None \
                        and _ra["last_residual_alpha"] is not None:
                    for _k, _v in enumerate(
                            _ra["last_residual_alpha"]):
                        resid_alpha_split["alpha_sum"][_k] += _v
                    resid_alpha_split["alpha_n"] += 1
            if hyperconn_split is not None:
                # Candidate 146: read the HyperConn modules'
                # stashed stream cosine / read shares / B
                # off-diagonal mass for this batch.
                _hc = model.hyperconn_diag()
                if _hc is not None:
                    if _hc["last_hc_stream_cosine"] is not None:
                        hyperconn_split["cos_sum"] += \
                            _hc["last_hc_stream_cosine"]
                        hyperconn_split["cos_n"] += 1
                    if _hc["last_hc_read_shares"] is not None:
                        _sh = _hc["last_hc_read_shares"]
                        if hyperconn_split["shares_sum"] is None:
                            hyperconn_split["shares_sum"] = \
                                [0.0] * len(_sh)
                        for _i, _v in enumerate(_sh):
                            hyperconn_split["shares_sum"][_i] += _v
                        hyperconn_split["shares_n"] += 1
                    if _hc["last_hc_b_offdiag"] is not None:
                        hyperconn_split["b_sum"] += \
                            _hc["last_hc_b_offdiag"]
                        hyperconn_split["b_n"] += 1
                    if _hc["last_hc_composite_gain"] is not None:
                        hyperconn_split["gain_sum"] += \
                            _hc["last_hc_composite_gain"]
                        hyperconn_split["gain_n"] += 1
                    if _hc["last_hc_composite_gain_raw"] \
                            is not None:
                        hyperconn_split["gain_raw_sum"] += \
                            _hc["last_hc_composite_gain_raw"]
                        hyperconn_split["gain_raw_n"] += 1
                    if _hc["last_hc_htilde_std"] is not None:
                        hyperconn_split["htilde_sum"] += \
                            _hc["last_hc_htilde_std"]
                        hyperconn_split["htilde_n"] += 1
                    if _hc["last_hc_htilde_range"] is not None:
                        hyperconn_split["htilde_range_sum"] += \
                            _hc["last_hc_htilde_range"]
                        hyperconn_split["htilde_range_n"] += 1
            if lpt_split is not None:
                # Candidate 144: read the model's stashed
                # recursion-1 logits and shared mass for this
                # batch — the rec1 CE uses the same masked_ce
                # (same y, same mask) as the main loss.
                _lp = model.lpt_diag()
                if _lp["last_lpt_rec1_logits"] is not None:
                    lpt_split["rec1_sum"] += float(masked_ce(
                        _lp["last_lpt_rec1_logits"], y, mask))
                    lpt_split["rec1_n"] += 1
                if _lp["last_lpt_shared_mass"] is not None:
                    lpt_split["mass_sum"] += \
                        _lp["last_lpt_shared_mass"]
                    lpt_split["mass_n"] += 1
            if mtp_diag is not None:
                # Second forward for the hidden state (eval only,
                # no_grad — cheap vs the training loop); the aux
                # heads read h_t and predict t+2 / t+4.
                _h = model.charlm_hidden(x)
                _l2, _l4 = model.mtp_logits(_h)
                _y2 = torch.empty_like(y)
                _y2[:, :-1] = y[:, 1:]
                _y2[:, -1] = y[:, -1]
                _m2 = torch.zeros_like(mask)
                _m2[:, :-1] = mask[:, 1:]
                _y4 = torch.empty_like(y)
                _y4[:, :-3] = y[:, 3:]
                _y4[:, -3:] = y[:, -3:]
                _m4 = torch.zeros_like(mask)
                _m4[:, :-3] = mask[:, 3:]
                _c2 = (_l2.argmax(-1) == _y2) & (_m2 > 0)
                _c4 = (_l4.argmax(-1) == _y4) & (_m4 > 0)
                mtp_diag["correct2"] += int(_c2.sum())
                mtp_diag["correct4"] += int(_c4.sum())
                mtp_diag["n2"] += int((_m2 > 0).sum())
                mtp_diag["n4"] += int((_m4 > 0).sum())
                _m = mask > 0
                mtp_diag["n_unigram"] += int(
                    ((y == mtp_diag["top1"]) & _m).sum())
                mtp_diag["n_tot"] += int(_m.sum())
            if copy_diag is not None \
                    and model.last_p_copy is not None:
                # Copy accuracy: fraction of positions where the
                # argmax copy token equals the target, split into
                # frequent (top-10) vs the rest. The model stashes
                # last_p_copy (detached) on each charlm_logits
                # forward; under the copy ablation it is None, so
                # ablation evals contribute nothing here.
                _pred = model.last_p_copy.argmax(-1)
                _m = mask > 0
                _corr = (_pred == y) & _m
                _is_freq = torch.isin(y, copy_diag["top10"])
                copy_diag["correct"] += int(_corr.sum())
                copy_diag["correct_freq"] += int(
                    (_corr & _is_freq).sum())
                copy_diag["correct_rare"] += int(
                    (_corr & ~_is_freq).sum())
                copy_diag["n_freq"] += int((_m & _is_freq).sum())
                copy_diag["n_rare"] += int((_m & ~_is_freq).sum())
                if model.last_copy_gate is not None:
                    copy_diag["gate_sum"] += model.last_copy_gate
                    copy_diag["gate_n"] += 1
            if filler is not None:
                mixer = model.recall_layers[0].mixer
                m, c = filler_read_mass(mixer._scores, is_filler)
                mass_sum += m
                chance_sum += c
                mass_n += 1
    if filler is not None and mass_n:
        filler_mass = mass_sum / mass_n
        filler_chance = chance_sum / mass_n
    diag = {}
    for j, blk in enumerate(model.stack_layers):
        m = blk.mixer
        diag[f"layer{j}_mean_depth"] = round(m.last_mean_depth, 3)
        diag[f"layer{j}_push_rate"] = round(m.last_push_rate, 4)
        diag[f"layer{j}_pop_rate"] = round(m.last_pop_rate, 4)
        diag[f"layer{j}_noop_rate"] = round(m.last_noop_rate, 4)
        diag[f"layer{j}_pop2_rate"] = round(m.last_pop2_rate, 4)
        diag[f"layer{j}_action_entropy"] = round(m.last_action_entropy, 4)
    if filler is not None:
        diag["filler_attn_mass"] = filler_mass
        diag["filler_attn_mass_chance"] = filler_chance
    if copy_diag is not None:
        _tot = copy_diag["n_freq"] + copy_diag["n_rare"]
        diag["copy_gate"] = (round(copy_diag["gate_sum"]
                                   / max(copy_diag["gate_n"], 1), 4)
                             if copy_diag["gate_n"] else None)
        diag["copy_acc"] = (round(copy_diag["correct"]
                                  / max(_tot, 1), 4) if _tot else None)
        diag["copy_acc_freq"] = (round(copy_diag["correct_freq"]
                                       / max(copy_diag["n_freq"], 1), 4)
                                 if copy_diag["n_freq"] else None)
        diag["copy_acc_rare"] = (round(copy_diag["correct_rare"]
                                       / max(copy_diag["n_rare"], 1), 4)
                                 if copy_diag["n_rare"] else None)
        diag["copy_acc_unigram_rare"] = round(
            copy_diag["unigram_rare"], 4)
    if mtp_diag is not None:
        diag["mtp_acc2"] = (round(mtp_diag["correct2"]
                                  / max(mtp_diag["n2"], 1), 4)
                            if mtp_diag["n2"] else None)
        diag["mtp_acc4"] = (round(mtp_diag["correct4"]
                                  / max(mtp_diag["n4"], 1), 4)
                            if mtp_diag["n4"] else None)
        diag["mtp_unigram"] = (round(mtp_diag["n_unigram"]
                                      / max(mtp_diag["n_tot"], 1), 4)
                                if mtp_diag["n_tot"] else None)
    if focal_split is not None:
        diag["focal_rare_val"] = (
            round(float(math.exp(focal_split["rare_sum"]
                                 / max(focal_split["rare_n"], 1))), 4)
            if focal_split["rare_n"] else None)
        diag["focal_common_val"] = (
            round(float(math.exp(focal_split["common_sum"]
                                 / max(focal_split["common_n"], 1))), 4)
            if focal_split["common_n"] else None)
        diag["focal_rare_n"] = focal_split["rare_n"]
        diag["focal_common_n"] = focal_split["common_n"]
    if act_split is not None:
        def _act_mean(_sum, _n):
            return (round(float(_sum / max(_n, 1)), 4)
                    if _n else None)
        diag["last_act_mean_steps"] = _act_mean(act_split["sum"],
                                                act_split["n"])
        diag["last_act_rare_steps"] = _act_mean(
            act_split["rare_sum"], act_split["rare_n"])
        diag["last_act_common_steps"] = _act_mean(
            act_split["common_sum"], act_split["common_n"])
        diag["last_act_wordinit_steps"] = _act_mean(
            act_split["wordinit_sum"], act_split["wordinit_n"])
        diag["last_act_wordinternal_steps"] = _act_mean(
            act_split["wordinternal_sum"],
            act_split["wordinternal_n"])
        diag["last_act_rare_n"] = act_split["rare_n"]
        diag["last_act_common_n"] = act_split["common_n"]
        diag["last_act_wordinit_n"] = act_split["wordinit_n"]
        diag["last_act_wordinternal_n"] = act_split["wordinternal_n"]
    if moe_freq is not None:
        def _moe_mean(_s, _n):
            return (round(float(_s / max(_n, 1)), 6) if _n else None)
        diag["last_moe_overlap"] = (
            round(moe_freq["overlap_sum"]
                  / max(moe_freq["overlap_n"], 1), 4)
            if moe_freq["overlap_n"] else None)
        diag["last_moe_router_entropy"] = (
            round(moe_freq["entropy_sum"]
                  / max(moe_freq["entropy_n"], 1), 4)
            if moe_freq["entropy_n"] else None)
        diag["last_moe_expert_freq"] = [
            _moe_mean(moe_freq["freq_sum"][e], moe_freq["freq_n"][e])
            for e in range(moe_freq["n_exp"])]
        diag["last_moe_expert_rare_frac"] = [
            _moe_mean(moe_freq["rare_n"][e], moe_freq["freq_n"][e])
            for e in range(moe_freq["n_exp"])]
    if reset_split is not None:
        def _rs_mean(_s, _n):
            return (round(float(_s / max(_n, 1)), 4)
                    if _n else None)
        diag["last_reset_rate"] = _rs_mean(reset_split["sum"],
                                           reset_split["n"])
        diag["last_reset_boundary_rate"] = _rs_mean(
            reset_split["bnd_sum"], reset_split["bnd_n"])
        diag["last_reset_midsentence_rate"] = _rs_mean(
            reset_split["mid_sum"], reset_split["mid_n"])
        diag["last_reset_postboundary_val"] = (
            round(float(math.exp(reset_split["pb_sum"]
                                 / max(reset_split["pb_n"], 1))), 4)
            if reset_split["pb_n"] else None)
        diag["last_reset_other_val"] = (
            round(float(math.exp(reset_split["ot_sum"]
                                 / max(reset_split["ot_n"], 1))), 4)
            if reset_split["ot_n"] else None)
        diag["last_reset_boundary_n"] = reset_split["bnd_n"]
        diag["last_reset_midsentence_n"] = reset_split["mid_n"]
        diag["last_reset_postboundary_n"] = reset_split["pb_n"]
        diag["last_reset_other_n"] = reset_split["ot_n"]
    if bigram_split is not None:
        def _bg_mean(_s, _n):
            return (round(float(_s / max(_n, 1)), 4)
                    if _n else None)
        diag["last_bigram_gate"] = _bg_mean(
            bigram_split["gate_sum"], bigram_split["gate_n"])
        diag["last_bigram_mod_norm"] = _bg_mean(
            bigram_split["mod_sum"], bigram_split["mod_n"])
        diag["last_bigram_highmi_val"] = (
            round(float(math.exp(bigram_split["hi_sum"]
                                 / max(bigram_split["hi_n"], 1))), 4)
            if bigram_split["hi_n"] else None)
        diag["last_bigram_lowmi_val"] = (
            round(float(math.exp(bigram_split["lo_sum"]
                                 / max(bigram_split["lo_n"], 1))), 4)
            if bigram_split["lo_n"] else None)
        diag["last_bigram_rarepair_val"] = (
            round(float(math.exp(bigram_split["rare_sum"]
                                 / max(bigram_split["rare_n"], 1))), 4)
            if bigram_split["rare_n"] else None)
        diag["last_bigram_highmi_n"] = bigram_split["hi_n"]
        diag["last_bigram_lowmi_n"] = bigram_split["lo_n"]
        diag["last_bigram_rarepair_n"] = bigram_split["rare_n"]
    if diffqk_split is not None:
        def _dq_mean(_s, _n):
            return (round(float(_s / max(_n, 1)), 4)
                    if _n else None)
        diag["last_diff_lambda_mean"] = _dq_mean(
            diffqk_split["lam_sum"], diffqk_split["lam_n"])
        diag["last_sink_mass"] = _dq_mean(
            diffqk_split["sink_sum"], diffqk_split["sink_n"])
        diag["last_sink_mass_eff"] = _dq_mean(
            diffqk_split["sinke_sum"], diffqk_split["sinke_n"])
    if mamba3_split is not None:
        def _m3_mean(_s, _n):
            return (round(float(_s / max(_n, 1)), 4)
                    if _n else None)
        diag["last_mamba3_state_norm"] = _m3_mean(
            mamba3_split["norm_sum"], mamba3_split["norm_n"])
        diag["last_mamba3_delta_mean"] = _m3_mean(
            mamba3_split["dt_sum"], mamba3_split["dt_n"])
    if conv_trunk_split is not None:
        def _cv_mean(_s, _n):
            return (round(float(_s / max(_n, 1)), 4)
                    if _n else None)
        diag["last_conv_gate_mean"] = _cv_mean(
            conv_trunk_split["gate_sum"],
            conv_trunk_split["gate_n"])
        diag["last_conv_skip_norm"] = _cv_mean(
            conv_trunk_split["skip_sum"],
            conv_trunk_split["skip_n"])
    if mlstm_split is not None:
        def _ml_mean(_s, _n):
            return (round(float(_s / max(_n, 1)), 4)
                    if _n else None)
        diag["last_mlstm_gate_mean"] = _ml_mean(
            mlstm_split["gate_sum"], mlstm_split["gate_n"])
        diag["last_mlstm_gate_range"] = _ml_mean(
            mlstm_split["range_sum"], mlstm_split["range_n"])
        diag["last_mlstm_state_rank"] = _ml_mean(
            mlstm_split["rank_sum"], mlstm_split["rank_n"])
        diag["last_mlstm_denom_mean"] = _ml_mean(
            mlstm_split["denom_sum"], mlstm_split["denom_n"])
        diag["last_mlstm_ns_residual"] = _ml_mean(
            mlstm_split["nsres_sum"], mlstm_split["nsres_n"])
        diag["last_mlstm_rank_step100"] = _ml_mean(
            mlstm_split["rank100_sum"], mlstm_split["rank100_n"])
    if lact_split is not None:
        def _lc_mean(_s, _n):
            return (round(float(_s / max(_n, 1)), 4)
                    if _n else None)
        diag["last_lact_update_norm"] = _lc_mean(
            lact_split["update_sum"], lact_split["update_n"])
        diag["last_lact_surprise_mean"] = _lc_mean(
            lact_split["surprise_sum"], lact_split["surprise_n"])
        diag["last_lact_surprise_range"] = _lc_mean(
            lact_split["range_sum"], lact_split["range_n"])
        # Post-boundary / mid-chunk vals: exp of the mean CE
        # over the respective positions (None when the split
        # is empty — e.g. post-boundary at seq-64 / chunk 256,
        # where no boundary is ever crossed).
        def _lc_val(_s, _n):
            return (round(float(math.exp(_s / _n)), 4)
                    if _n else None)
        diag["last_lact_post_boundary_val"] = _lc_val(
            lact_split["post_sum"], lact_split["post_n"])
        diag["last_lact_mid_chunk_val"] = _lc_val(
            lact_split["mid_sum"], lact_split["mid_n"])
    if hgrn2_split is not None:
        def _hg_mean(_s, _n):
            return (round(float(_s / max(_n, 1)), 4)
                    if _n else None)
        diag["last_hgrn2_lambda_block0"] = _hg_mean(
            hgrn2_split["lam0_sum"], hgrn2_split["lam0_n"])
        diag["last_hgrn2_lambda_block1"] = _hg_mean(
            hgrn2_split["lam1_sum"], hgrn2_split["lam1_n"])
        diag["last_hgrn2_gate_range"] = _hg_mean(
            hgrn2_split["range_sum"], hgrn2_split["range_n"])
        diag["last_hgrn2_state_rank"] = _hg_mean(
            hgrn2_split["rank_sum"], hgrn2_split["rank_n"])
    if resid_alpha_split is not None:
        # Candidate 160: per-block alpha as a list in trunk
        # order (None entries impossible — the split is only
        # created when the model carries the gate — but an
        # empty split stays None instead of crashing).
        if resid_alpha_split["alpha_n"]:
            diag["last_residual_alpha"] = [
                round(float(_v / max(
                    resid_alpha_split["alpha_n"], 1)), 4)
                for _v in resid_alpha_split["alpha_sum"]]
        else:
            diag["last_residual_alpha"] = None
    if hyperconn_split is not None:
        def _hc_mean(_s, _n):
            return (round(float(_s / max(_n, 1)), 4)
                    if _n else None)
        diag["last_hc_stream_cosine"] = _hc_mean(
            hyperconn_split["cos_sum"], hyperconn_split["cos_n"])
        if hyperconn_split["shares_sum"] is not None:
            diag["last_hc_read_shares"] = [
                round(float(_v / max(
                    hyperconn_split["shares_n"], 1)), 4)
                for _v in hyperconn_split["shares_sum"]]
        else:
            diag["last_hc_read_shares"] = None
        diag["last_hc_b_offdiag"] = _hc_mean(
            hyperconn_split["b_sum"], hyperconn_split["b_n"])
        diag["last_hc_composite_gain"] = _hc_mean(
            hyperconn_split["gain_sum"],
            hyperconn_split["gain_n"])
        diag["last_hc_composite_gain_raw"] = _hc_mean(
            hyperconn_split["gain_raw_sum"],
            hyperconn_split["gain_raw_n"])
        diag["last_hc_htilde_std"] = _hc_mean(
            hyperconn_split["htilde_sum"],
            hyperconn_split["htilde_n"])
        diag["last_hc_htilde_range"] = _hc_mean(
            hyperconn_split["htilde_range_sum"],
            hyperconn_split["htilde_range_n"])
    if lpt_split is not None:
        # Candidate 144: recursion-1 val (exp of the mean rec1
        # CE over the eval batches), the last-recursion val
        # (exp of the mean main loss — the same number as the
        # run's val perplexity, recorded here so the
        # refinement gap rec1-vs-last is a same-eval
        # comparison), and the mean shared-cache attention mass.
        # rec1 val is None only if no rec1 logits were stashed
        # (never on the looped path); shared mass is None at
        # R=1 or in the unshared ablation, where no shared read
        # happens.
        def _lpt_mean(_s, _n):
            return (round(float(_s / max(_n, 1)), 4)
                    if _n else None)
        diag["last_lpt_rec1_val"] = (
            round(float(math.exp(lpt_split["rec1_sum"]
                                 / max(lpt_split["rec1_n"], 1))), 4)
            if lpt_split["rec1_n"] else None)
        diag["last_lpt_last_val"] = round(
            float(math.exp(sum(losses) / len(losses))), 4)
        diag["last_lpt_shared_mass"] = _lpt_mean(
            lpt_split["mass_sum"], lpt_split["mass_n"])
    return float(sum(accs) / len(accs)), float(sum(losses) / len(losses)), diag


def _with_warmup(opt, sched, warmup_steps):
    """Linear LR warmup (0.01x -> base over warmup_steps), then sched.
    warmup_steps=0 returns sched unchanged (old behavior exactly).
    (LinearLR requires start_factor > 0, so the warmup starts at
    1% of base LR rather than exactly zero — negligible.)
    Scheduler state is saved in the checkpoint extra (pipeline fix,
    Nov 22 2026) and restored on --resume, so warmup + resume IS
    supported for checkpoints written after the fix. Checkpoints
    from before the fix have no sched state and fall back to the
    last_epoch path — correct for plain cosine, wrong for warmup
    (the inner cosine restarts); a warmup run resuming from an old
    checkpoint should restart fresh."""
    if not warmup_steps:
        return sched
    warm = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=0.01, total_iters=warmup_steps)
    return torch.optim.lr_scheduler.SequentialLR(
        opt, [warm, sched], milestones=[warmup_steps])


def run_charlm85(steps=None, batch=64, seed=0, d=128, lr=2e-3,
                 lm_data="wikitext2", device="cuda", amp=None,
                 scale_mechanisms=False, optim="adamw", muon_lr=0.02,
                 muon_scope="all",
                 base_lr=None, eval_every=None, model_name=None,
                 result_name=None, resume=False, ckpt_interval=500,
                 stop_after=None, muon_momentum=0.95, muon_ns_steps=5,
                 muon_mech_lr=0.02, lattice=False, causal_ttt=False,
                 ttt_deltanet=False, ttt_gdn2=False, ttt_march=False,
                 ttt_focus=False, ttt_hyperloop=False,
                 ttt_longhorn=False, ttt_toaster=False,
                 ttt_deltattt=False, ttt_deltattt_mc=False,
                 ttt_deltastack=False, ttt_deltastack_s=16,
                 ttt_proteus=False, ttt_proteus_e=16,
                 ttt_miras=False, ttt_miras_delta=2.0,
                 ttt_ttcd=False, ttt_ttcd_teacher_lr_ratio=0.5,
                 ttt_ttcd_lambda=1.0, ttt_uttt=False,
                 ttt_select=False, ttt_deltaproduct=False,
                 ttt_deltaproduct_k=2, ttt_integral=False,
                 ttt_swgdn=False, ttt_swgdn_window=4,
                 ttt_muir=False, ttt_kra=False, ttt_kra_lambda=16.0,
                 ttt_origin=False, ttt_e2mom=False,
                 ttt_sleep=False, ttt_xlstm=False, ttt_xlstm71=False, ttt_adaptlr=False, ttt_twotime=False,
                 ttt_ntp=False, ttt_decay=False, ttt_mheads=False,
                 ttt_surgate=False, ttt_twolevel=0,
                 ttt_twolevel_nogate=False, ttt_chunk=16,
                 copy_channel=0, copy_channel_leaky=False,
                 mix_hyena=False, mix_gmlp=False, mix_s4d=False,
                 mix_mira=False, mix_mira_real=False,
                 mixer_hyena=False, mixer_hyena_nogate=False,
                 mixer_hyena_shortk=False,
                 mixer_mlstm=False, mlstm_heads=4, mlstm_conv=4,
                 mlstm_vector=False, mlstm_sigmoid=False,
                 mlstm_muon=False, mlstm_leaky=False,
                 mlstm_ns5=False, mlstm_ns5_anneal=None,
                 mlstm_ns5_evalonly=False,
                 ttt_lact=False, lact_chunk=256,
                 lact_adam=False, lact_linear=False,
                 lact_leaky=False,
                 mixer_hgrn2=False, hgrn2_heads=4,
                 hgrn2_expansion=32, hgrn2_conv=4,
                 hgrn2_flat=False, hgrn2_vector=False,
                 hgrn2_leaky=False,
                 hyperconn_n=0, hyperconn_leaky=False,
                 hyperconn_mhc=False, hyperconn_mhc_identity=False,
                 hyperconn_dynamic=False,
                 hyperconn_dynamic_frozen=False,
                 lattice_fixed_patch=False,
                 msmem=False, lattice_hier=False, seq_col=False,
                 lattice_lru=False, lattice_mingru=False,
                 lattice_lllm=False,
                 lattice_lstm=False, lattice_reset=False,
                 lattice_produnit=False, lattice_ste=False,
                 lattice_fsq=False,
                 stack_multipop=False,
                 mtp=False, mtp_coef=0.5, mtp_lambda=None,
                 lattice_iter2=False,
                 lattice_headread_sup=False,
                 lattice_headread_sup_coef=0.5,
                 copy_reweight=1.0,
                 focal_gamma=0.0, focal_diag=False,
                 act_max_steps=0, act_ponder=0.01, act_leaky=False,
                 act_diag=False,
                 state_reset=False, state_reset_noreset=False,
                 state_reset_leaky=False,
                 bigram_embed=False, bigram_embed_nogate=False,
                 bigram_embed_leaky=False,
                 gated_residual=False, gated_residual_frozen1=False,
                 gated_residual_leaky=False,
                 mamba3_hybrid=False, mamba3_state=64, mamba3_mimo=1,
                 swa_window=256, mamba3_ssm_only=False,
                 mamba3_swa_only=False, mamba3_leaky=False,
                 conv_trunk=False, conv_width=56,
                 conv_dilations=None, conv_layers=14,
                 conv_leaky=False,
                 looped_R=0, looped_layers=4, looped_window=64,
                 looped_shared=False, looped_leaky=False,
                 diff_attention=False, coupled_qk=False,
                 diffqk_off=False, diffqk_leaky=False,
                 pkm=False, clw=False,
                 chunk_retrieval=False,
                 lattice_film=False, lattice_headread=False,
                 lattice_keytap=False, lattice_inj=False,
                 lattice_headread_all=False,
                 lattice_headread_gate=False,
                 lattice_headread_ttt=False,
                 lattice_headread_own=False,
                 lattice_headread_ownwide=False,
                 lattice_headread_mlp=False,
                 lattice_headread_perblock=False,
                 lattice_headread_perblock_stackonly=False,
                 lattice_headread_perblock_scale=False,
                 lattice_headread_perblock_norm=False,
                 lattice_headread_perblock_concat=False,
                 lattice_headread_perblock_ctrl=False,
                 lattice_headread_perblock_midread=False,
                 lattice_headread_perblock_latfeed=False,
                 warmup_steps=0, init_std=None, tie_head=False,
                 beta2=0.999, max_depth=32, push_dim=16, pop_bias=0.0,
                 seq_len=128, griffin=False, moe=False, moe_n_experts=8,
                 moe_top_k=2, moe_expert_hidden=None,
                 moe_shared_hidden=None, moe_aux_coef=0.01,
                 moe_experts=1, moe_experts_leaky=False,
                 filler_tokens=None, filler_bottleneck=0):
    # causal_ttt (Matrix 31, Nov 21 2026 — the 101 leak fix): TTT
    # reads the fast weight before the within-chunk update. Default
    # False = the old (leaky) behavior exactly; opt in with
    # --causal-ttt. Recorded in the result JSON + "-causal" suffix.
    # stop_after: chunked long runs (Cosmortis's B 12k shape, Nov 21,
    # 2026) — chunk 1 runs the full schedule length (steps=total) but
    # stops after loop step N, so the cosine/tau schedule is identical
    # to a straight total-step run; chunk 2 resumes from the step-N
    # checkpoint with steps=total. The break is `step >= stop_after`
    # (not step+1): checkpoints are named by the loop step that just
    # ran, so only this form writes the step-N checkpoint the next
    # chunk resumes from. Default None = the old path exactly (run
    # all `steps` steps).
    # resume/ckpt_interval: checkpoint.py contract (Nov 21, 2026 —
    # the 99 d=128 repro died in a VM reboot at ~35 min with no
    # checkpoint, so this trainer is wired like the joint trainers).
    # AdamW path only: the Muon path has three optimizers and
    # --resume refuses it. Default off: a clean run is bit-identical
    # to before (saves only fire at multiples of the interval).
    # optim="muon" (candidate 100, Matrix 31, opt-in only): Muon on
    # the 2D matrix params — trunk MLPs at muon_lr, other matrices at
    # muon_mech_lr (defaults to base_lr) — AdamW (lr base_lr, wd 0.01)
    # on embeddings, biases, norms, scalars. Default optim="adamw"
    # is the old path exactly. Candidate 154 adds muon_scope:
    # "all" is the 147 behaviour; "hnet-global" puts only the
    # H-Net backbone's 2D matrices in the single Muon group (the
    # mechanism group is empty) — see _split_muon_params.
    # is the old path exactly. muon_lr default corrected Nov 21
    # ~13:15 EST from the specced 5.8e-4 to the standard 0.02: the
    # d=128 optimiser check proved 5.8e-4 freezes the trunk (30-step
    # val ppl 453.0 vs AdamW 12.57) — Muon lr is width-independent by
    # construction and takes the standard value.
    # base_lr defaults to lr. eval_every: intermediate val evals every
    # N steps (recorded in eval_history); None = final eval only.
    # result_name overrides the result filename when given.
    base_lr = base_lr if base_lr is not None else lr
    # muon_mech_lr defaults to 0.02 (corrected Nov 22 2026 — it used
    # to default to base_lr, and the d=128 check found base_lr (2e-3)
    # far too small for a Muon group; the proven candidate-100 recipe
    # is 0.02 on both Muon groups). See
    # results/torch-comp100-charlm-d128-*.json.
    muon_mech_lr = muon_mech_lr if muon_mech_lr is not None else base_lr
    # scale_mechanisms: candidate 99 (Matrix 31) — dk=dv=max(32,d//4),
    # controller hidden max(32,d//4), push_dim=max(16,d//8). Off = 85
    # exactly. On = model "comp99", result file torch-comp99-*.json.
    # amp: experiment only (mixed-precision A/B, Nov 20 2026). None =
    # amp: experiment only (mixed-precision A/B, Nov 20 2026). None =
    # full precision (the standing rule, TF32 off). "fp16" / "bf16"
    # wrap the TRAINING forward in autocast; eval + ablation eval stay
    # full precision so perplexity numbers stay comparable. Default is
    # None; no trainer default changes. GradScaler only for fp16 on CUDA.
    torch.manual_seed(seed)
    dev = torch.device(device)
    steps = steps or DEFAULT_STEPS["charlm"]
    lm = _make_lm("charlm", lm_data, seq_len=seq_len)
    vocab = lm.vocab
    assert vocab == LM_VOCAB[lm_data], \
        f"{lm_data} union vocab expected {LM_VOCAB[lm_data]}, got {vocab}"
    # S3 stack fix (Nov 22 2026): --max-depth / --push-dim /
    # --pop-bias, all default-off = old behavior exactly (32 / 16 /
    # 0.0). Non-default values get their own checkpoint namespace
    # and result suffix below, same rule as the causal/tied/init
    # prefixes — a run must never resume from weights built with a
    # different stack shape.
    # Gated DeltaNet swap (Matrix 31, Nov 22 2026): --ttt-deltanet
    # replaces the TTT fast-weight layer with DeltaLayer (gated
    # delta-rule linear attention, causal by construction — no chunk,
    # no leak, so --causal-ttt is a no-op on this path). Default-off
    # = the TTT layer exactly. Non-default gets its own checkpoint
    # namespace and result suffix below, same rule as the causal /
    # tied / init / S3 prefixes — a run must never resume from
    # weights built with a different TTT layer.
    # GDN-2 swap (Nov 23 2026): --ttt-gdn2 replaces the TTT layer
    # with GDN2Layer (DeltaNet + decoupled erase/write gates).
    # Same rules as --ttt-deltanet; mutually exclusive with it.
    # MARCH anchors swap (Nov 23 2026): --ttt-march replaces the
    # TTT layer with MarchLayer (DeltaLayer + growing state-anchor
    # bank, anchor_interval=32 at seq 128). Same rules as
    # --ttt-deltanet; mutually exclusive with it and --ttt-gdn2.
    # Focus swap (Nov 24 2026): --ttt-focus replaces the TTT
    # layer with FocusLayer (adaptive 2nd-order IIR filters +
    # local attention + MEGA gates, Lutati et al. 2305.14952).
    # Same rules as --ttt-deltanet; mutually exclusive with it,
    # --ttt-gdn2 and --ttt-march. Causal by construction.
    # Hyperloop swap (Nov 24 2026): --ttt-hyperloop replaces the
    # TTT layer with HyperloopLayer (DeltaLayer looped 2x
    # weight-tied + 2-stream hyper-connections, Zeitoun et al.
    # arXiv:2604.21254). Same rules as --ttt-deltanet; mutually
    # exclusive with it, --ttt-gdn2, --ttt-march and --ttt-focus.
    # Causal by construction (looped DeltaLayer + per-position
    # stream mixing).
    # Longhorn swap (Nov 25 2026): --ttt-longhorn replaces the
    # TTT layer with LonghornLayer (closed-form online associative
    # recall, Liu et al. arXiv:2407.14207) — no gradient step,
    # unlike DeltaNet's delta rule; the decay/write balance is
    # automatic from the closed form. Same rules as
    # --ttt-deltanet; mutually exclusive with it, --ttt-gdn2,
    # --ttt-march, --ttt-focus and --ttt-hyperloop. Causal by
    # construction (per-token recurrence sees only tokens <= t).
    # Toaster swap (Nov 25 2026): --ttt-toaster replaces the TTT
    # layer with ToasterLayer (2-layer MLP fast weight, Li et al.
    # arXiv:2611.23648) — two linear memories with a GELU between
    # them, one analytic gradient step per chunk on the
    # reconstruction loss. Same rules as --ttt-deltanet; mutually
    # exclusive with it, --ttt-gdn2, --ttt-march, --ttt-focus,
    # --ttt-hyperloop and --ttt-longhorn. Causal by construction
    # (read-before-update, always on).
    # CPU-screen variants (Nov 25 2026): --ttt-adaptlr /
    # --ttt-twotime / --ttt-ntp are flags on the base TTT layer
    # (models.py), not layer swaps. Same rules as --ttt-deltanet;
    # mutually exclusive with the swaps, combinable with each
    # other and with --lattice / --causal-ttt.
    # CPU-screen batch 2 (Nov 25 2026): --ttt-sleep swaps the TTT
    # layer for SleepReplayLayer (wake + sleep consolidation);
    # --ttt-chunk N sets the base TTT layer's chunk size (a
    # hyperparameter probe, not a mechanism); --lattice-fixed-patch
    # drives every lattice recurrence with a fixed sinusoidal
    # patch code instead of the block input (the brief §5
    # falsification probe — requires --lattice).
    # Griffin hybrid (Nov 23 2026): --griffin adds ONE full causal
    # self-attention Block at the end of the recall column, after
    # the TTT block (Griffin 3:1 rhythm: 2 TwoHop + 1 DeltaNet,
    # then attention). Default-off = the old build exactly.
    # Non-default gets its own checkpoint namespace and result
    # suffix below — a Griffin run must never resume from
    # non-Griffin weights.
    # Candidate 138 (expert-choice MoE, Dec 2 2026): --moe-experts
    # N swaps every block's dense MLP for an ExpertChoiceMoE (N
    # experts of 1/N the hidden width + a router, NO aux loss —
    # balance is by construction). Default 1 = the dense MLP
    # exactly (bit-identical default build). Mutually exclusive
    # with the token-choice --moe path (the model also fails
    # fast on this).
    if moe and moe_experts > 1:
        raise ValueError(
            "--moe (token-choice) and --moe-experts > 1 "
            "(expert-choice) are mutually exclusive")
    # Fine-grained MoE (Nov 24 2026): --moe swaps every block's
    # dense MLP for a FineGrainedMoE (models.py) — N small routed
    # experts + 1 shared expert, top-k routing, Switch aux loss
    # (moe_aux_coef * sum of per-block aux losses, added to the
    # training CE only; eval is pure CE). Default-off = the dense
    # MLP exactly. Non-default gets its own checkpoint namespace
    # and result suffix below. Causal by construction (per-token
    # routing), so the leak gate passes trivially — it is still
    # run as the Stage 1 gate.
    # Candidate 131: the nogate / shortk ablations imply the
    # Hyena mixer (same pattern as mix_mira_real implying
    # mix_mira in the model) — coerce here so the flags, the
    # checkpoint prefix and the result JSON all agree.
    if mixer_hyena_nogate or mixer_hyena_shortk:
        mixer_hyena = True
    # Candidate 143: the vector / sigmoid ablations and the
    # leaky control imply the mLSTM mixer (same pattern as
    # mixer_hyena_nogate above). --mlstm-muon implies
    # optim="muon" (the candidate-100 recipe: Muon on the 2D
    # matrices, AdamW on the rest — the mLSTM q/k/v and gate
    # projections are 2D matrices, so they land in the Muon
    # mechanism group via _split_muon_params; the switch
    # changes the optimizer for the whole model, not just the
    # mLSTM params, and the run gets the -muon checkpoint /
    # result suffix from the existing optim="muon" path).
    # Candidate 153: the NS5 scaffold arms imply the mixer too
    # (the model does the same coercion — this copy keeps the
    # flags, the checkpoint prefix and the result JSON in
    # agreement). --mlstm-ns5-anneal N implies --mlstm-ns5
    # with the anneal at N.
    if (mlstm_vector or mlstm_sigmoid or mlstm_leaky or mlstm_ns5
            or mlstm_ns5_anneal is not None or mlstm_ns5_evalonly):
        mixer_mlstm = True
    if mlstm_muon:
        optim = "muon"
    # Candidate 148: the Adam / linear arms and the leaky
    # control imply the LaCT layer (same pattern as
    # mixer_mlstm above; the model does the same).
    if lact_adam or lact_linear or lact_leaky:
        ttt_lact = True
    # Candidate 145: the flat / vector ablations and the leaky
    # control imply the HGRN2 mixer (same pattern as
    # mixer_mlstm above).
    if hgrn2_flat or hgrn2_vector or hgrn2_leaky:
        mixer_hgrn2 = True
    # Candidate 146: the leaky control implies n=4 when no
    # --hyperconn-n is given (same pattern as the hgrn2 /
    # mlstm leaky flags; the model does the same).
    # Candidate 152: --hyperconn-mhc and
    # --hyperconn-mhc-identity imply n=4 the same way.
    # Candidate 157: --hyperconn-dynamic and
    # --hyperconn-dynamic-frozen imply n=4 the same way.
    if (hyperconn_leaky or hyperconn_mhc
            or hyperconn_mhc_identity or hyperconn_dynamic
            or hyperconn_dynamic_frozen) and not hyperconn_n:
        hyperconn_n = 4
    # Candidate 134: --mtp-lambda implies mtp mode with the t+4
    # second head; --mtp alone keeps the batch-7 t+2/t+3 mode.
    mtp_horizon4 = mtp_lambda is not None
    if mtp_horizon4:
        mtp = True
    # Candidate 182 (dilated causal-conv trunk, Dec 7 2026):
    # a pure replacement trunk — when --conv-trunk is on,
    # build the conv trunk INSTEAD of Comp85Model (no lattice
    # / TTT / stack / recall column at all). The dilation
    # list and the leaky control imply the trunk (same
    # pattern as mixer_mlstm above). The dilation list
    # length defines the layer count; --conv-layers must
    # agree with it when both are given (fail fast on a
    # misconfigured arm — the (c)/(d) ablations differ from
    # (b) ONLY in the dilation schedule).
    if conv_dilations is not None or conv_leaky:
        conv_trunk = True
    if conv_trunk:
        if conv_dilations is None:
            conv_dilations = (1, 2, 4, 8, 16, 32, 64) * 2
        conv_dilations = tuple(int(v) for v in conv_dilations)
        if len(conv_dilations) != conv_layers:
            raise ValueError(
                "--conv-dilations has %d entries but "
                "--conv-layers is %d (the dilation list "
                "defines the layer count)"
                % (len(conv_dilations), conv_layers))
    # Candidate 141 (hybrid Mamba-3 SSM + SWA trunk, Dec 2
    # 2026): a pure replacement trunk — when --mamba3-hybrid
    # is on, build the hybrid model INSTEAD of Comp85Model
    # (no lattice / TTT / stack / recall column at all). The
    # hybrid must never be combined with --lattice: the two
    # trunks share nothing and a combined build would be an
    # uninterpretable mix. The ablations need the hybrid flag.
    # Candidate 142 (differential attention + coupled QK, Dec 3
    # 2026): one extra attention block in the recall column (the
    # Griffin position). The block is additive in this trunk —
    # comp101 has no attention layer to modify — so a diffqk run
    # must never resume from control weights (or vice versa); its
    # own checkpoint namespace, with the off-ablation sharing
    # the full model's namespace (same build, mechanism forced
    # off — it IS the matched control) and the leaky control
    # namespaced separately. A diffqk run must never be combined
    # with --mamba3-hybrid (a pure replacement trunk) or
    # --griffin (one attention block per column; the model also
    # fails fast on that).
    if mamba3_hybrid and (diff_attention or coupled_qk
                          or diffqk_off or diffqk_leaky):
        raise ValueError(
            "--mamba3-hybrid is a pure replacement trunk — do not "
            "combine it with --diff-attention / --coupled-qk")
    if diffqk_leaky and not (diff_attention or coupled_qk
                             or diffqk_off):
        raise ValueError(
            "--diffqk-leaky needs --diff-attention / --coupled-qk "
            "/ --diffqk-off (the block it unmasks)")
    if mamba3_hybrid:
        if lattice or causal_ttt:
            raise ValueError(
                "--mamba3-hybrid is a pure replacement trunk "
                "— do not combine it with --lattice / "
                "--causal-ttt")
        if mamba3_ssm_only and mamba3_swa_only:
            raise ValueError(
                "--mamba3-ssm-only and --mamba3-swa-only are "
                "mutually exclusive")
        model = Mamba3HybridModel(
            d=d, vocab=vocab, state_n=mamba3_state,
            mimo_r=mamba3_mimo, swa_window=swa_window,
            ssm_only=mamba3_ssm_only, swa_only=mamba3_swa_only,
            leaky=mamba3_leaky)
    elif mamba3_ssm_only or mamba3_swa_only or mamba3_leaky:
        raise ValueError(
            "--mamba3-ssm-only / --mamba3-swa-only / "
            "--mamba3-leaky need --mamba3-hybrid")
    elif conv_trunk:
        # Candidate 182 (dilated causal-conv trunk, Dec 7
        # 2026): a pure replacement trunk — same guards as
        # the mamba3 hybrid (no lattice / causal-ttt /
        # diffqk: the two trunks share nothing and a
        # combined build would be an uninterpretable mix).
        if lattice or causal_ttt:
            raise ValueError(
                "--conv-trunk is a pure replacement trunk "
                "— do not combine it with --lattice / "
                "--causal-ttt")
        if diff_attention or coupled_qk or diffqk_off \
                or diffqk_leaky:
            raise ValueError(
                "--conv-trunk is a pure replacement trunk — do "
                "not combine it with --diff-attention / "
                "--coupled-qk")
        model = DilatedConvTrunk(
            d=d, vocab=vocab, width=conv_width,
            dilations=conv_dilations, leaky=conv_leaky)
    elif conv_leaky:
        raise ValueError(
            "--conv-leaky needs --conv-trunk (the trunk it "
            "unmasks)")
    elif looped_R > 0:
        # Candidate 144 (looped transformer with shared memory,
        # Dec 3 2026): a pure replacement trunk — when
        # --looped-R is given, build the looped model INSTEAD
        # of Comp85Model (no lattice / TTT / stack / recall
        # column at all). --looped-R 0 (the default) is the
        # comp101 path exactly, so a bare trainer run is
        # unchanged. The leaky control needs the looped flag.
        if lattice or causal_ttt:
            raise ValueError(
                "--looped-R is a pure replacement trunk — do "
                "not combine it with --lattice / --causal-ttt")
        if diff_attention or coupled_qk or diffqk_off \
                or diffqk_leaky:
            raise ValueError(
                "--looped-R is a pure replacement trunk — do "
                "not combine it with --diff-attention / "
                "--coupled-qk")
        model = LoopedTransformerModel(
            d=d, vocab=vocab, n_layers=looped_layers,
            n_heads=4, n_recursions=looped_R,
            window=looped_window, shared=looped_shared,
            leaky=looped_leaky)
    elif looped_leaky:
        raise ValueError(
            "--looped-leaky needs --looped-R (the looped model "
            "whose recursion-1 attention it unmasks)")
    else:
        model = Comp85Model(d=d, k=6, vocab=vocab, key_dim=16, val_dim=16,
                            max_depth=max_depth, push_dim=push_dim,
                            scale_mechanisms=scale_mechanisms,
                            lattice=lattice, causal_ttt=causal_ttt,
                            ttt_deltanet=ttt_deltanet, ttt_gdn2=ttt_gdn2,
                            ttt_march=ttt_march, ttt_focus=ttt_focus,
                            ttt_hyperloop=ttt_hyperloop,
                            ttt_longhorn=ttt_longhorn,
                            ttt_toaster=ttt_toaster,
                            ttt_deltattt=ttt_deltattt,
                            ttt_deltattt_mc=ttt_deltattt_mc,
                            ttt_deltastack=ttt_deltastack,
                            ttt_deltastack_s=ttt_deltastack_s,
                            ttt_proteus=ttt_proteus,
                            ttt_proteus_e=ttt_proteus_e,
                            ttt_miras=ttt_miras,
                            ttt_miras_delta=ttt_miras_delta,
                            ttt_ttcd=ttt_ttcd,
                            ttt_ttcd_teacher_lr_ratio=ttt_ttcd_teacher_lr_ratio,
                            ttt_ttcd_lambda=ttt_ttcd_lambda,
                            ttt_uttt=ttt_uttt,
                            ttt_select=ttt_select,
                            ttt_deltaproduct=ttt_deltaproduct,
                            ttt_deltaproduct_k=ttt_deltaproduct_k,
                            ttt_integral=ttt_integral,
                            ttt_swgdn=ttt_swgdn,
                            ttt_swgdn_window=ttt_swgdn_window,
                            ttt_muir=ttt_muir,
                            ttt_kra=ttt_kra,
                            ttt_kra_lambda=ttt_kra_lambda,
                            ttt_origin=ttt_origin,
                            ttt_e2mom=ttt_e2mom,
                            ttt_xlstm=ttt_xlstm,
                            ttt_xlstm71=ttt_xlstm71,
                            ttt_sleep=ttt_sleep,
                            ttt_adaptlr=ttt_adaptlr,
                            ttt_twotime=ttt_twotime,
                            ttt_ntp=ttt_ntp,
                            ttt_decay=ttt_decay,
                            ttt_mheads=ttt_mheads,
                            ttt_surgate=ttt_surgate,
                            ttt_twolevel=ttt_twolevel,
                            ttt_twolevel_nogate=ttt_twolevel_nogate,
                            act_max_steps=act_max_steps,
                            act_leaky=act_leaky,
                            state_reset=state_reset,
                            state_reset_noreset=state_reset_noreset,
                            state_reset_leaky=state_reset_leaky,
                            bigram_embed=bigram_embed,
                            bigram_embed_nogate=bigram_embed_nogate,
                            bigram_embed_leaky=bigram_embed_leaky,
                            gated_residual=gated_residual,
                            gated_residual_frozen1=gated_residual_frozen1,
                            gated_residual_leaky=gated_residual_leaky,
                            ttt_chunk=ttt_chunk,
                            copy_channel=copy_channel,
                            copy_channel_leaky=copy_channel_leaky,
                            mix_hyena=mix_hyena, mix_gmlp=mix_gmlp,
                            mix_s4d=mix_s4d,
                            mix_mira=mix_mira, mix_mira_real=mix_mira_real,
                            mixer_hyena=mixer_hyena,
                            mixer_hyena_nogate=mixer_hyena_nogate,
                            mixer_hyena_shortk=mixer_hyena_shortk,
                            mixer_mlstm=mixer_mlstm,
                            mlstm_heads=mlstm_heads,
                            mlstm_conv=mlstm_conv,
                            mlstm_vector=mlstm_vector,
                            mlstm_sigmoid=mlstm_sigmoid,
                            mlstm_leaky=mlstm_leaky,
                            mlstm_ns5=mlstm_ns5,
                            mlstm_ns5_anneal=mlstm_ns5_anneal,
                            mlstm_ns5_evalonly=mlstm_ns5_evalonly,
                            ttt_lact=ttt_lact,
                            lact_chunk=lact_chunk,
                            lact_adam=lact_adam,
                            lact_linear=lact_linear,
                            lact_leaky=lact_leaky,
                            mixer_hgrn2=mixer_hgrn2,
                            hgrn2_heads=hgrn2_heads,
                            hgrn2_expansion=hgrn2_expansion,
                            hgrn2_conv=hgrn2_conv,
                            hgrn2_flat=hgrn2_flat,
                            hgrn2_vector=hgrn2_vector,
                            hgrn2_leaky=hgrn2_leaky,
                            hyperconn_n=hyperconn_n,
                            hyperconn_leaky=hyperconn_leaky,
                            hyperconn_mhc=hyperconn_mhc,
                            hyperconn_mhc_identity=(
                                hyperconn_mhc_identity),
                            hyperconn_dynamic=hyperconn_dynamic,
                            hyperconn_dynamic_frozen=(
                                hyperconn_dynamic_frozen),
                            lattice_fixed_patch=lattice_fixed_patch,
                            msmem=msmem, lattice_hier=lattice_hier,
                            seq_col=seq_col,
                            lattice_lru=lattice_lru,
                            lattice_mingru=lattice_mingru,
                            lattice_lllm=lattice_lllm,
                            lattice_lstm=lattice_lstm,
                            lattice_reset=lattice_reset,
                            lattice_produnit=lattice_produnit,
                            lattice_ste=lattice_ste,
                            lattice_fsq=lattice_fsq,
                            stack_multipop=stack_multipop,
                            mtp=mtp, mtp_coef=mtp_coef,
                            mtp_horizon4=mtp_horizon4,
                            lattice_iter2=lattice_iter2, pkm=pkm,
                            clw=clw,
                            chunk_retrieval=chunk_retrieval,
                            lattice_film=lattice_film,
                            lattice_headread=lattice_headread,
                            lattice_keytap=lattice_keytap,
                            lattice_inj=lattice_inj,
                            lattice_headread_all=lattice_headread_all,
                            lattice_headread_gate=lattice_headread_gate,
                            lattice_headread_ttt=lattice_headread_ttt,
                            lattice_headread_own=lattice_headread_own,
                            lattice_headread_ownwide=lattice_headread_ownwide,
                            lattice_headread_mlp=lattice_headread_mlp,
                            lattice_headread_perblock=lattice_headread_perblock,
                            lattice_headread_perblock_stackonly=lattice_headread_perblock_stackonly,
                            lattice_headread_perblock_scale=lattice_headread_perblock_scale,
                            lattice_headread_perblock_norm=lattice_headread_perblock_norm,
                            lattice_headread_perblock_concat=lattice_headread_perblock_concat,
                            lattice_headread_perblock_ctrl=lattice_headread_perblock_ctrl,
                            lattice_headread_perblock_midread=lattice_headread_perblock_midread,
                            lattice_headread_perblock_latfeed=lattice_headread_perblock_latfeed,
                            griffin=griffin, moe=moe,
                            moe_n_experts=moe_n_experts, moe_top_k=moe_top_k,
                            moe_expert_hidden=moe_expert_hidden,
                            moe_shared_hidden=moe_shared_hidden,
                            moe_aux_coef=moe_aux_coef,
                            moe_experts=moe_experts,
                            moe_experts_leaky=moe_experts_leaky,
                            diff_attention=diff_attention,
                            coupled_qk=coupled_qk,
                            diffqk_off=diffqk_off,
                            diffqk_leaky=diffqk_leaky,
                            pop_bias=pop_bias)
    # Batch 22 (readsup): readout supervision is a trainer loss on
    # the perblock readout — it needs the perblock headread active,
    # otherwise the model stashes no readout and the aux loss would
    # raise mid-run. Fail fast here instead.
    if lattice_headread_sup and not lattice_headread_perblock:
        raise ValueError(
            "lattice-headread-sup requires "
            "--lattice-headread-perblock (the proven readout)")
    # S1 recipe (Nov 22 2026), all default-off = old behavior exactly:
    # --init-std re-inits the embedding to N(0, std) AFTER
    # construction (the PyTorch default N(0,1) is ~50x off-spec);
    # nothing draws after construction, so no other weight moves.
    # --tie-head shares the LM head (mqar_head) weight with the
    # embedding — a new candidate shape, never in place. Init runs
    # first so the tied head gets the fresh embedding values.
    if init_std is not None:
        torch.nn.init.normal_(model.emb.weight, mean=0.0, std=init_std)
        print(f"INIT: embedding re-init N(0,{init_std})", flush=True)
    if tie_head:
        model.mqar_head.weight = model.emb.weight
        print(f"TIE: lm head tied to embedding "
              f"(params now {model.n_params()})", flush=True)
    # Candidate 127/129 filler tokens: parse the flag, grow the
    # embedding by one zero-init row (id == vocab; the LM head is
    # NOT extended — fillers are never targets, so the param delta
    # is exactly +d). The bottleneck mask (129) is built from the
    # position layout only and set on the recall mixers after the
    # model moves to dev. filler_bottleneck without --filler-tokens
    # is a configuration error — fail fast.
    filler_cfg = None
    filler_id = None
    filler_bneck_mask = None
    if filler_tokens is not None:
        fk, fm = parse_filler_tokens(filler_tokens)
        if tie_head:
            raise ValueError(
                "--filler-tokens is incompatible with --tie-head "
                "(the filler row cannot be added to a tied embedding)")
        filler_id = extend_embedding_for_filler(model, vocab, d)
        filler_cfg = (fk, fm, filler_id)
        ext_len, _is_f = filler_layout(seq_len, fk, fm)
        print(f"FILLER: k={fk} per m={fm} reals, id={filler_id}, "
              f"seq {seq_len} -> ext {ext_len}, "
              f"params now {model.n_params()}", flush=True)
        if filler_bottleneck:
            is_f_t = torch.tensor(_is_f, dtype=torch.bool)
            filler_bneck_mask = build_bottleneck_mask(
                is_f_t, int(filler_bottleneck))
            print(f"FILLER-BOTTLENECK: r={filler_bottleneck} on the "
                  f"TwoHop recall reads", flush=True)
    elif filler_bottleneck:
        raise ValueError(
            "--filler-bottleneck needs --filler-tokens")
    # Candidate 131: the bottleneck mask only works on TwoHop
    # reads — with the Hyena mixer it would silently do nothing,
    # so refuse the combination instead of running a no-op.
    if mixer_hyena and filler_bottleneck:
        raise ValueError(
            "--filler-bottleneck needs the TwoHop mixer "
            "(incompatible with --mixer-hyena)")
    model.to(dev)
    pdev = next(model.parameters()).device
    print(f"MODEL DEVICE: {pdev} (requested {dev}) params={model.n_params()} "
          f"vocab={vocab}", flush=True)
    # NB: torch.device("cuda") != torch.device("cuda:0") — compare
    # type + index (None index = any index of that type).
    assert pdev.type == dev.type and (dev.index is None
                                      or pdev.index == dev.index), \
        f"model not on {dev} (got {pdev}) — CPU fallback, abort"
    if filler_bneck_mask is not None:
        # The mask depends only on positions (same for every batch),
        # so it is set once here on the recall mixers. The TTT and
        # stack recurrences are NOT masked (see filler_tokens.py) —
        # this is a recall-read bottleneck by design.
        for _mix in model.recall_mixers():
            _mix.read_mask = filler_bneck_mask.to(dev)
    opt = None
    muon_opt_trunk = muon_opt_mech = adamw_opt = None
    scheds = []
    if optim == "muon":
        trunk, mech, rest = _split_muon_params(model, scope=muon_scope)
        muon_opt_trunk = Muon(trunk, lr=muon_lr,
                              momentum=muon_momentum,
                              ns_steps=muon_ns_steps, adamw_lr=base_lr)
        # Candidate 154: scope hnet-global has no mechanism group
        # (mech is empty) — one Muon optimiser, not two.
        muon_opt_mech = (Muon(mech, lr=muon_mech_lr,
                              momentum=muon_momentum,
                              ns_steps=muon_ns_steps, adamw_lr=base_lr)
                         if mech else None)
        adamw_opt = torch.optim.AdamW(rest, lr=base_lr, weight_decay=0.01,
                                      betas=(0.9, beta2))
        cos_steps = max(1, steps - warmup_steps)
        scheds = [
            _with_warmup(muon_opt_trunk,
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    muon_opt_trunk, T_max=cos_steps,
                    eta_min=muon_lr * 0.1), warmup_steps),
            *([_with_warmup(muon_opt_mech,
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    muon_opt_mech, T_max=cos_steps,
                    eta_min=muon_mech_lr * 0.1), warmup_steps)]
              if muon_opt_mech is not None else []),
            _with_warmup(adamw_opt,
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    adamw_opt, T_max=cos_steps, eta_min=base_lr * 0.1),
                warmup_steps),
        ]
        print(f"OPTIM: muon scope {muon_scope} trunk {len(trunk)} params "
              f"lr {muon_lr} + "
              f"mechanism {len(mech)} params lr {muon_mech_lr} + adamw "
              f"{len(rest)} params lr {base_lr} wd 0.01", flush=True)
    else:
        assert optim == "adamw", f"unknown --optim {optim}"
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01,
                                betas=(0.9, beta2))
        scheds = [_with_warmup(opt,
            torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, steps - warmup_steps), eta_min=lr * 0.1),
            warmup_steps)]
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(amp)
    scaler = None
    if amp == "fp16" and dev.type == "cuda":
        scaler = torch.amp.GradScaler("cuda", enabled=True)
    if amp is not None:
        print(f"AMP: {amp} (scaler={'on' if scaler is not None else 'off'};"
              f" eval stays full precision)", flush=True)
    # Checkpoint/resume (checkpoint.py contract): resume from the
    # latest {prefix}-step*.pt if one exists, else start fresh.
    # tau is a pure function of step, so continuing the loop from
    # step+1 rebuilds it; the cosine schedule is rebuilt the same
    # way (last_epoch set to S+1; the loaded lr is already the
    # post-step-S value — do NOT replay sched.step() in a loop).
    prefix = (f"comp101-charlm-d{d}" if lattice
              else f"comp99-charlm-d{d}" if scale_mechanisms
              else f"comp85-charlm-d{d}")
    if seed:
        prefix += f"-seed{seed}"
    # Causal runs use their own checkpoint namespace (Nov 21 2026 —
    # the 85-causal relaunch once resumed the leaky control run's
    # step-1000 weights because both shared this prefix). Without
    # the suffix, latest() can silently mix leaky and causal weights.
    if causal_ttt:
        prefix += "-causal"
    # Recipe variants get their own namespace too (Nov 22 2026) — a
    # tied-head run must never resume from untied weights (or vice
    # versa), same lesson as the causal prefix.
    if tie_head:
        prefix += "-tied"
    if init_std is not None:
        prefix += f"-init{init_std}"
    if max_depth != 32:
        prefix += f"-depth{max_depth}"
    if push_dim != 16:
        prefix += f"-push{push_dim}"
    if pop_bias:
        prefix += f"-popbias{pop_bias}"
    if ttt_deltanet:
        prefix += "-deltanet"
    if ttt_gdn2:
        prefix += "-gdn2"
    if ttt_march:
        prefix += "-march"
    if ttt_focus:
        prefix += "-focus"
    if ttt_hyperloop:
        prefix += "-hyperloop"
    if ttt_longhorn:
        prefix += "-longhorn"
    if ttt_toaster:
        prefix += "-toaster"
    if ttt_deltattt:
        prefix += "-deltattt"
    if ttt_deltattt_mc:
        prefix += "-mc"
    if ttt_deltastack:
        prefix += "-deltastack"
        if ttt_deltastack_s != 16:
            prefix += f"-s{ttt_deltastack_s}"
    if clw:
        prefix += "-clw"
    if ttt_proteus:
        prefix += "-proteus"
        if ttt_proteus_e != 16:
            prefix += f"-e{ttt_proteus_e}"
    if ttt_miras:
        prefix += "-miras"
        if ttt_miras_delta != 2.0:
            prefix += f"-delta{ttt_miras_delta}"
    if ttt_ttcd:
        prefix += "-ttcd"
        if ttt_ttcd_teacher_lr_ratio != 0.5:
            prefix += f"-tr{ttt_ttcd_teacher_lr_ratio}"
        if ttt_ttcd_lambda != 1.0:
            prefix += f"-lam{ttt_ttcd_lambda}"
    if ttt_uttt:
        prefix += "-uttt"
    if ttt_select:
        prefix += "-select"
    if ttt_deltaproduct:
        prefix += "-deltaproduct"
        if ttt_deltaproduct_k != 2:
            prefix += f"-k{ttt_deltaproduct_k}"
    if ttt_integral:
        prefix += "-integral"
    if ttt_swgdn:
        prefix += "-swgdn"
    if ttt_muir:
        prefix += "-muir"
    if ttt_kra:
        prefix += "-kra"
    if ttt_origin:
        prefix += "-origin"
    if ttt_e2mom:
        prefix += "-e2mom"
    if ttt_xlstm:
        prefix += "-xlstm"
    if ttt_xlstm71:
        prefix += "-xlstm71"
    if ttt_sleep:
        prefix += "-sleep"
    if ttt_chunk != 16:
        prefix += f"-chunk{ttt_chunk}"
    if lattice_fixed_patch:
        prefix += "-fixedpatch"
    if ttt_adaptlr:
        prefix += "-adaptlr"
    if ttt_twotime:
        prefix += "-twotime"
    if ttt_ntp:
        prefix += "-ntp"
    if ttt_decay:
        prefix += "-decay"
    if ttt_mheads:
        prefix += "-mheads"
    if ttt_surgate:
        prefix += "-surgate"
    if ttt_twolevel:
        prefix += f"-ttt2lvl{ttt_twolevel}"
        if ttt_twolevel_nogate:
            prefix += "-nogate"
    # Candidate 133: a copy-channel run must never resume from
    # non-copy weights (or vice versa) — its own namespace, with
    # the leaky control namespaced separately too.
    if copy_channel:
        prefix += f"-copychan{copy_channel}"
        if copy_channel_leaky:
            prefix += "-leaky"
    # Candidate 137: an ACT run must never resume from
    # non-ACT weights (or vice versa) — its own namespace, with
    # the leaky control namespaced separately too. The
    # max-steps-1 ablation shares the namespace with the full
    # ACT run (same build, same halt params) — it differs only
    # in the step cap, and it never resumes from a full-ACT
    # checkpoint at a different step count in the screen (all
    # screen legs run fresh, ckpt-interval 0).
    if act_max_steps:
        prefix += f"-act{act_max_steps}"
        if act_leaky:
            prefix += "-leaky"
    if griffin:
        prefix += "-griffin"
    if moe:
        prefix += "-moe"
    # Candidate 138: an expert-choice run must never resume from
    # dense or token-choice weights (or vice versa) — its own
    # namespace, with the leaky control namespaced separately
    # too. The --moe-experts 1 ablation shares the dense
    # namespace (same build as the control — it IS the control).
    if moe_experts > 1:
        prefix += f"-moeec{moe_experts}"
        if moe_experts_leaky:
            prefix += "-leaky"
    # Candidate 139: a state-reset run must never resume from
    # control weights (or vice versa) — its own namespace, with
    # the leaky control namespaced separately too. The
    # --state-reset-noreset ablation shares the reset namespace
    # (same build as the full model — the gate is present but
    # zeroed, so it IS the control).
    if state_reset:
        prefix += "-reset"
        if state_reset_leaky:
            prefix += "-leaky"
    # Candidate 140: a bigram-embed run must never resume from
    # control weights (or vice versa) — its own namespace, with
    # the leaky control namespaced separately too. The
    # --bigram-embed-nogate ablation shares the bigram namespace
    # (same build as the full model — the gate is present but
    # zeroed, so it IS the control).
    if bigram_embed:
        prefix += "-bigram"
        if bigram_embed_leaky:
            prefix += "-leaky"
    # Candidate 160: a gated-residual run must never resume
    # from control weights (or vice versa) — its own namespace,
    # with the leaky control namespaced separately too. The
    # --gated-residual-frozen1 ablation shares the gated
    # namespace (same build — the alphas are present but frozen
    # at 1.0 and the gate math skipped, so it IS the control).
    if gated_residual:
        prefix += "-gatedres"
        if gated_residual_leaky:
            prefix += "-leaky"
    # Candidate 141: a mamba3 run must never resume from control
    # weights (or vice versa) — its own namespace, with the
    # ablation variants namespaced separately too. The ablations
    # share the full model's namespace only in the sense that
    # they are different builds — they get their own suffixes so
    # a resumed run can never silently swap mixers.
    if mamba3_hybrid:
        prefix += "-mamba3"
        if mamba3_ssm_only:
            prefix += "-ssmonly"
        if mamba3_swa_only:
            prefix += "-swaonly"
        if mamba3_leaky:
            prefix += "-leaky"
    # Candidate 142: a diffqk run must never resume from control
    # weights (or vice versa) — its own namespace. The off
    # ablation shares the full model's namespace (same build,
    # mechanism forced off — it IS the matched control); the
    # diagnostic arms share it too (same build, one mechanism
    # off each). The leaky control gets its own suffix.
    if diff_attention or coupled_qk or diffqk_off or diffqk_leaky:
        prefix += "-diffqk"
        if diffqk_off:
            prefix += "-off"
        if diffqk_leaky:
            prefix += "-leaky"
    if seq_len != 128:
        prefix += f"-seq{seq_len}"
    if filler_tokens is not None:
        prefix += "-filler"
        if filler_bottleneck:
            prefix += f"-bneck{filler_bottleneck}"
    # Candidate 131: a mixer-hyena run must never resume from
    # TwoHop weights (or vice versa) — its own namespace, with
    # the ablation variants namespaced separately too.
    if mixer_hyena:
        prefix += "-mixerhyena"
        if mixer_hyena_nogate:
            prefix += "-nogate"
        if mixer_hyena_shortk:
            prefix += "-shortk"
    # Candidate 143: an mLSTM-mixer run must never resume from
    # TwoHop weights (or vice versa) — its own namespace, with
    # the ablation variants namespaced separately too. The
    # vector / sigmoid arms share the full model's build (same
    # params, mechanism changed in the forward pass) but get
    # their own suffixes so a resumed run can never silently
    # swap mixers; the leaky control gets its own suffix.
    if mixer_mlstm:
        prefix += "-mixermlstm"
        if mlstm_vector:
            prefix += "-vector"
        if mlstm_sigmoid:
            prefix += "-sigmoid"
        if mlstm_leaky:
            prefix += "-leaky"
        # Candidate 153: the NS5 scaffold arms get their own
        # suffixes so a resumed run can never silently swap
        # the read (same rule as the vector / sigmoid arms).
        if mlstm_ns5:
            prefix += "-ns5"
        if mlstm_ns5_anneal is not None:
            prefix += f"-ns5anneal{mlstm_ns5_anneal}"
        if mlstm_ns5_evalonly:
            prefix += "-ns5evalonly"
    # Candidate 148: a LaCT run must never resume from base-TTT
    # weights (or vice versa) — its own namespace, with the
    # chunk size in the namespace when it is not the spec's 256
    # (a chunk-128 run resumes from chunk-128 weights only)
    # and the Adam / linear arms and the leaky control
    # namespaced separately too.
    if ttt_lact:
        prefix += "-lact"
        if lact_chunk != 256:
            prefix += f"-c{lact_chunk}"
        if lact_adam:
            prefix += "-adam"
        if lact_linear:
            prefix += "-linear"
        if lact_leaky:
            prefix += "-leaky"
    # Candidate 145: an HGRN2-mixer run must never resume from
    # TwoHop weights (or vice versa) — its own namespace, with
    # the ablation variants namespaced separately too. The
    # flat / vector arms share the full model's build (same
    # params for flat; the vector arm's q/k projections resize
    # with E — see hgrn2.py) but get their own suffixes so a
    # resumed run can never silently swap mixers; the leaky
    # control gets its own suffix.
    if mixer_hgrn2:
        prefix += "-mixerhgrn2"
        if hgrn2_flat:
            prefix += "-flat"
        if hgrn2_vector:
            prefix += "-vector"
        if hgrn2_leaky:
            prefix += "-leaky"
    # Candidate 146: a hyper-connection run must never resume
    # from control weights (or vice versa) — its own
    # namespace, with the n=1 ablation and the leaky control
    # namespaced separately too. The n=1 arm shares the
    # control's forward (same build bar the identity params)
    # but gets its own suffix so a resumed run can never
    # silently swap the stream count.
    if hyperconn_n:
        prefix += f"-hyperconn{hyperconn_n}"
        if hyperconn_mhc:
            prefix += "-mhc"
        if hyperconn_mhc_identity:
            prefix += "-mhc-identity"
        if hyperconn_dynamic_frozen:
            prefix += "-dyn-frozen"
        elif hyperconn_dynamic:
            prefix += "-dyn"
        if hyperconn_leaky:
            prefix += "-leaky"
    # Candidate 144: a looped run must never resume from control
    # weights (or vice versa) — its own namespace, with the
    # ablation variants namespaced separately too. The unshared
    # ablation and the R=1 control share the full model's build
    # (same params, mechanism changed in the forward pass) but
    # get their own suffixes so a resumed run can never silently
    # swap recursions; the leaky control gets its own suffix.
    if looped_R > 0:
        prefix += "-looped"
        prefix += f"-r{looped_R}"
        if not looped_shared:
            prefix += "-noshared"
        if looped_leaky:
            prefix += "-leaky"
    resumed_from = None
    if resume:
        assert optim == "adamw", \
            "--resume is AdamW-only (Muon has three optimizers)"
        ckpt_path = checkpoint.latest(prefix, before_step=steps)
        if ckpt_path is not None:
            resumed_from, extra = checkpoint.load(ckpt_path, model, opt)
            # Global RNG state rides in extra: any forward-pass draw
            # must continue the same stream, or the resumed
            # trajectory diverges.
            if extra.get("rng") is not None:
                torch.set_rng_state(extra["rng"])
            if extra.get("total_steps") is not None \
                    and extra["total_steps"] != steps:
                print(f"WARNING: checkpoint was saved by a "
                      f"{extra['total_steps']}-step run, but this run has "
                      f"steps={steps} — the tau/LR schedules will differ "
                      f"from the original run", flush=True)
            if extra.get("sched") is not None:
                # Scheduler state rides in extra (pipeline fix, Nov 22
                # 2026): restores warmup + cosine position exactly, so
                # a resumed warmup run continues its schedule instead
                # of restarting from base LR.
                try:
                    for s, st in zip(scheds, extra["sched"]):
                        s.load_state_dict(st)
                except Exception as e:
                    print(f"WARNING: scheduler restore failed ({e}) — "
                          f"falling back to last_epoch", flush=True)
                    scheds[0].last_epoch = resumed_from + 1
                    scheds[0]._step_count = resumed_from + 2
            else:
                # Old checkpoint (no sched state): the pre-fix
                # fallback. Correct for plain cosine; wrong for
                # warmup (the inner cosine restarts) — a warmup run
                # resuming from an old checkpoint should restart fresh.
                scheds[0].last_epoch = resumed_from + 1
                scheds[0]._step_count = resumed_from + 2
            print(f"resumed from {ckpt_path} at step {resumed_from}",
                  flush=True)
        else:
            print(f"--resume: no checkpoint for {prefix}, starting fresh",
                  flush=True)
    start_step = (resumed_from + 1) if resumed_from is not None else 0
    t0 = time.time()
    losses = []
    filler_grad_norm = None  # candidate 127/129: step-0 filler-row
    # grad norm, set in the loop; None when fillers are off.
    mtp2_losses = []  # batch 7 (mtp): per-step t+2 CE, train only
    mtp3_losses = []  # batch 7 (mtp): per-step t+3 CE, train only
    mtp4_losses = []  # candidate 134: per-step t+4 CE, train only
    sup_losses = []  # batch 22 (readsup): per-step readout CE, train only
    copy_fracs = []  # candidate 116 (b): per-step copy-token fraction
    focal_hard_masses = []  # candidate 136: per-step hard-token
    # weight mass (share of loss weight on p_target < 0.1)
    focal_hard_ws = []  # candidate 136: per-step mean weight on
    # hard tokens (p_target < 0.1)
    focal_easy_ws = []  # candidate 136: per-step mean weight on
    # easy tokens (p_target >= 0.9)
    act_ponder_costs = []  # candidate 137: per-step mean ponder
    # cost (extra micro-steps + ACT remainder, 0 for a 1-step
    # position), before the act_ponder coefficient
    eval_history = []
    # Candidate 160: per-block alpha at the step-100
    # intermediate eval (None when the run never reaches step
    # 100 or the model carries no gate) — the spec's
    # init / step-100 / end trajectory, alongside the probe's
    # init values and the final eval's end values.
    resid_alpha_100 = None
    for step in range(start_step, steps):
        # Joint-run tau anneal, cosine 1.0 -> 0.1 over the run.
        tau = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        _set_tau(model, tau)
        _set_mlstm_step(model, step)  # candidate 153 NS5 anneal
        x, y, mask = lm.batch(batch, seed=1000 + step)
        if filler_cfg is not None:
            x, y, mask, _ = insert_filler_tokens(
                x, y, mask, filler_cfg[0], filler_cfg[1], filler_cfg[2])
        x, y, mask = x.to(dev), y.to(dev), mask.to(dev)
        if step == 0:
            print(f"BATCH DEVICE: {x.device} (requested {dev})", flush=True)
            assert x.device.type == dev.type and (dev.index is None
                                                  or x.device.index == dev.index), \
                "batch not on device — CPU fallback, abort"
        model.train()
        if amp_dtype is not None:
            with torch.autocast(device_type=dev.type, dtype=amp_dtype):
                loss, mtp2, mtp3, sup = _charlm_train_loss(
                    model, x, y, mask, mtp=mtp, mtp_coef=mtp_coef,
                    mtp_lambda=mtp_lambda,
                    mtp_horizon4=mtp_horizon4,
                    headread_sup=lattice_headread_sup,
                    headread_sup_coef=lattice_headread_sup_coef,
                    copy_reweight=copy_reweight,
                    focal_gamma=focal_gamma,
                    act_ponder=act_ponder)
        else:
            loss, mtp2, mtp3, sup = _charlm_train_loss(
                model, x, y, mask, mtp=mtp, mtp_coef=mtp_coef,
                mtp_lambda=mtp_lambda,
                mtp_horizon4=mtp_horizon4,
                headread_sup=lattice_headread_sup,
                headread_sup_coef=lattice_headread_sup_coef,
                copy_reweight=copy_reweight,
                focal_gamma=focal_gamma,
                act_ponder=act_ponder)
        if copy_reweight != 1.0:
            copy_fracs.append(_copy_weighted_ce.last_copy_frac)
        if focal_gamma != 0.0:
            focal_hard_masses.append(
                _focal_weighted_ce.last_hard_mass)
            focal_hard_ws.append(_focal_weighted_ce.last_hard_w)
            focal_easy_ws.append(_focal_weighted_ce.last_easy_w)
        if act_max_steps:
            _ap = getattr(model.ttt_block.mixer, "last_act_ponder",
                          None)
            if _ap is not None:
                act_ponder_costs.append(float(_ap.detach()))
        if mtp2 is not None:
            mtp2_losses.append(mtp2.item())
            # Candidate 134: the third return value is the t+4 CE.
            if mtp_horizon4:
                mtp4_losses.append(mtp3.item())
            else:
                mtp3_losses.append(mtp3.item())
        if sup is not None:
            sup_losses.append(sup.item())
        if moe:
            # Switch load-balancing aux loss, training only (eval is
            # pure CE). Summed over the 5 MoE blocks.
            aux = model.moe_aux_loss()
            if aux is not None:
                loss = loss + moe_aux_coef * aux
        if optim == "muon":
            assert scaler is None, "amp + muon not supported"
            for o in (muon_opt_trunk, muon_opt_mech, adamw_opt):
                if o is not None:
                    o.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in (muon_opt_trunk, muon_opt_mech, adamw_opt):
                if o is not None:
                    o.step()
        elif scaler is not None:
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if filler_cfg is not None and step == 0:
            # Candidate 128 lesson: check the mechanism is alive on
            # the FIRST step, not after the screen. A zero-gradient
            # filler embedding is a dead mechanism — stop and fix
            # the wiring instead of burning the screen on it.
            _fg = model.emb.weight.grad[filler_cfg[2]]
            filler_grad_norm = float(_fg.norm())
            print(f"FILLER-GRAD: step-0 filler-row grad norm "
                  f"{filler_grad_norm:.3e}", flush=True)
            if filler_grad_norm == 0.0:
                raise RuntimeError(
                    "filler embedding row has exactly zero gradient "
                    "after step 0 — dead mechanism, refusing to run "
                    "the screen")
        if mixer_hyena and step == 0:
            # Candidate 131 (from the 128 lesson): check the
            # filter generator is alive on the FIRST step, not
            # after the screen. A zero-gradient filter MLP is a
            # dead mechanism — stop and fix the wiring instead of
            # burning the screen on it.
            _hgn = []
            for _mix in model.recall_mixers():
                for _p in _mix.filter_mlp.parameters():
                    _hgn.append(float(_p.grad.norm())
                                if _p.grad is not None else 0.0)
            print(f"HYENA-GRAD: step-0 filter-MLP grad norms "
                  f"{['%.3e' % _g for _g in _hgn]}", flush=True)
            if all(_g == 0.0 for _g in _hgn):
                raise RuntimeError(
                    "Hyena filter MLP has exactly zero gradient "
                    "after step 0 — dead mechanism, refusing to run "
                    "the screen")
        if act_max_steps > 1 and step == 0:
            # Candidate 137 (from the 128 lesson): check the
            # halting unit is alive on the FIRST step. A
            # zero-gradient halting unit never moves — at init
            # p = 0.5 everywhere the gradient flows through the
            # ponder remainder and the soft-weighted extra
            # update, so exactly zero here means the wiring is
            # dead (e.g. the ponder was never added to the
            # loss) — stop and fix it instead of burning the
            # screen on it.
            _hw = model.ttt_block.mixer.halt_w
            _hb = model.ttt_block.mixer.halt_b
            _hgn = float(_hw.grad.norm()) \
                if _hw.grad is not None else 0.0
            _hgb = float(_hb.grad.norm()) \
                if _hb.grad is not None else 0.0
            print(f"ACT-GRAD: step-0 halt-w grad norm {_hgn:.3e} "
                  f"halt-b grad norm {_hgb:.3e}", flush=True)
            if _hgn == 0.0 and _hgb == 0.0:
                raise RuntimeError(
                    "ACT halting unit has exactly zero gradient "
                    "after step 0 — dead mechanism, refusing to "
                    "run the screen")
        if state_reset and not state_reset_noreset and step == 0:
            # Candidate 139 (from the 128 lesson): check the
            # reset gate is alive on the FIRST step. A
            # zero-gradient gate never moves — at init the
            # gate's weight is zero but its gradient is the
            # position-varying input times a shared per-chunk
            # factor, so exactly zero here means the wiring
            # is dead (e.g. the flush was never applied to
            # the state) — stop and fix it instead of burning
            # the screen on it. Skipped under --state-reset-
            # noreset: the ablation intentionally zeroes the
            # gate, so its gradient is zero by design.
            _rw = model.ttt_block.mixer.reset_w
            _rb = model.ttt_block.mixer.reset_b
            _rgn = float(_rw.grad.norm()) \
                if _rw.grad is not None else 0.0
            _rgb = float(_rb.grad.norm()) \
                if _rb.grad is not None else 0.0
            print(f"RESET-GRAD: step-0 reset-w grad norm "
                  f"{_rgn:.3e} reset-b grad norm {_rgb:.3e}",
                  flush=True)
            if _rgn == 0.0 and _rgb == 0.0:
                raise RuntimeError(
                    "state-reset gate has exactly zero gradient "
                    "after step 0 — dead mechanism, refusing to "
                    "run the screen")
        if bigram_embed and not bigram_embed_nogate and step == 0:
            # Candidate 140 (from the 128 lesson): check the pair
            # MLP and the modulation gate are alive on the FIRST
            # step. The gate starts at 0.05 (not zero, so it
            # carries gradient from step 0) and the MLP is
            # default-init (nonzero), so exactly zero here means
            # the wiring is dead (e.g. the modulation was never
            # added to the embedding) — stop and fix it instead
            # of burning the screen on it. Skipped under
            # --bigram-embed-nogate: the ablation intentionally
            # zeroes the gate, so its gradient is zero by design.
            _m1w = model.bigram_mlp1.weight
            _m2w = model.bigram_mlp2.weight
            _bg = model.bigram_gate
            _m1gn = float(_m1w.grad.norm()) \
                if _m1w.grad is not None else 0.0
            _m2gn = float(_m2w.grad.norm()) \
                if _m2w.grad is not None else 0.0
            _bgg = float(_bg.grad) \
                if _bg.grad is not None else 0.0
            print(f"BIGRAM-GRAD: step-0 mlp1 grad norm {_m1gn:.3e} "
                  f"mlp2 grad norm {_m2gn:.3e} gate grad {_bgg:.3e}",
                  flush=True)
            if _m1gn == 0.0 and _m2gn == 0.0 and _bgg == 0.0:
                raise RuntimeError(
                    "bigram pair MLP / gate has exactly zero "
                    "gradient after step 0 — dead mechanism, "
                    "refusing to run the screen")
        if gated_residual and not gated_residual_frozen1 \
                and step == 0:
            # Candidate 160 (from the 128 lesson): check every
            # residual alpha carries gradient on the FIRST step.
            # Alpha starts at 0.0, so the block weights get
            # exactly ZERO gradient at step 0 by design (the
            # gate multiplies their path) — that is the ReZero
            # dynamic, not a bug, so this check looks ONLY at
            # the alphas: dL/dalpha = sum((y - x) * dL/dx_out)
            # is nonzero whenever the block delta is nonzero.
            # Skipped under --gated-residual-frozen1: the
            # ablation freezes alpha at 1.0, so its gradient is
            # None by design.
            _ag_full = model.residual_alpha.grad
            _ag = ([float(_v) for _v in _ag_full]
                   if _ag_full is not None
                   else [0.0] * len(model.residual_alpha))
            print(f"GATED-RESIDUAL-GRAD: step-0 alpha grads "
                  f"{['%.3e' % _g for _g in _ag]}",
                  flush=True)
            if all(_g == 0.0 for _g in _ag):
                raise RuntimeError(
                    "residual alphas have exactly zero gradient "
                    "after step 0 — dead mechanism, refusing to "
                    "run the screen")
        if mamba3_hybrid and not mamba3_ssm_only \
                and not mamba3_swa_only and step == 0:
            # Candidate 141 (from the 128 lesson): check the SSM
            # projections, the phase parameters and the SWA
            # projection are alive on the FIRST step. The SSM
            # block is blocks[0] ([SSM, SSM, SWA] x 2) and the
            # first SWA block is blocks[2]. A zero gradient on
            # every SSM parameter means the state never reaches
            # the loss (e.g. the readout is disconnected); a zero
            # gradient on A_log / omega / theta means the complex
            # state is dead (e.g. the phase collapsed to real).
            # Skipped under the ablations: ssm_only has no SWA
            # mixer and swa_only has no SSM mixer, so their
            # missing parameters have no gradient by design.
            _ssm = model.blocks[0].mixer
            _swa = model.blocks[2].mixer
            def _gn(_p):
                return float(_p.grad.norm()) \
                    if _p.grad is not None else 0.0
            _bgn = _gn(_ssm.b_proj.weight)
            _cgn = _gn(_ssm.c_proj.weight)
            _tgn = _gn(_ssm.theta_proj.weight)
            _agn = _gn(_ssm.A_log)
            _ogn = _gn(_ssm.omega)
            _dgn = _gn(_ssm.D)
            _qgn = _gn(_swa.q_proj.weight)
            print(f"MAMBA3-GRAD: step-0 B-proj grad {_bgn:.3e} "
                  f"C-proj grad {_cgn:.3e} theta-proj grad "
                  f"{_tgn:.3e} A_log grad {_agn:.3e} omega grad "
                  f"{_ogn:.3e} D grad {_dgn:.3e} SWA q-proj grad "
                  f"{_qgn:.3e}", flush=True)
            if _bgn == 0.0 and _cgn == 0.0 and _tgn == 0.0 \
                    and _agn == 0.0 and _ogn == 0.0 \
                    and _dgn == 0.0 and _qgn == 0.0:
                raise RuntimeError(
                    "Mamba-3 SSM / SWA parameters have exactly "
                    "zero gradient after step 0 — dead mechanism, "
                    "refusing to run the screen")
        for s in scheds:
            s.step()
        if optim == "adamw":
            checkpoint.periodic_save(
                prefix, model, opt, step, ckpt_interval,
                extra={"rng": torch.get_rng_state(),
                       "total_steps": steps,
                       # Scheduler state rides in extra (pipeline
                       # fix, Nov 22 2026): restored on --resume so
                       # a warmup run continues its schedule instead
                       # of restarting from base LR.
                       "sched": [s.state_dict() for s in scheds]})
        losses.append(loss.item())
        if eval_every and (step + 1) % eval_every == 0 \
                and step + 1 < steps:
            _set_tau(model, 0.1)  # eval tau, as at the end
            vacc, vloss, vdiag = _eval_lm(model, lm, batch, dev, "val", filler=filler_cfg)
            _set_tau(model, tau)
            if step + 1 == 100:
                # Candidate 160: the step-100 alpha snapshot
                # for the result JSON (the intermediate eval's
                # diag already aggregates it over the eval
                # batches).
                resid_alpha_100 = vdiag.get("last_residual_alpha")
            eval_history.append({
                "step": step + 1,
                "val_ppl": round(float(math.exp(vloss)), 4),
                "train_loss": round(float(sum(losses[-50:])
                                          / len(losses[-50:])), 4),
                # Candidate 144: the looped / mamba3 replacement
                # trunks have no stack layers, so _eval_lm stashes
                # no per-layer depth keys — .get (None) instead of
                # a KeyError. Comp101 runs still populate them.
                "layer0_mean_depth": vdiag.get("layer0_mean_depth"),
                "layer1_mean_depth": vdiag.get("layer1_mean_depth"),
                "layer0_push_rate": vdiag.get("layer0_push_rate"),
                "layer1_push_rate": vdiag.get("layer1_push_rate"),
                "layer0_pop_rate": vdiag.get("layer0_pop_rate"),
                "layer1_pop_rate": vdiag.get("layer1_pop_rate"),
            })
            print(f"eval step {step + 1} val_ppl "
                  f"{math.exp(vloss):.3f} train_loss "
                  f"{eval_history[-1]['train_loss']:.3f} "
                  f"layer0_depth {vdiag.get('layer0_mean_depth')} "
                  f"layer1_depth {vdiag.get('layer1_mean_depth')}",
                  flush=True)
        if step % 250 == 0:
            print(f"step {step} loss {loss.item():.3f} tau {tau:.2f}",
                  flush=True)
        # stop_after (chunked runs): the stop-step checkpoint is
        # already written — periodic_save fires above before this
        # break, so chunk 2 resumes from exactly this step.
        if stop_after is not None and step >= stop_after:
            break
    _set_tau(model, 0.1)  # eval tau, as in the joint runs
    val_acc, val_loss, diag = _eval_lm(model, lm, batch, dev, "val",
                                       filler=filler_cfg,
                                       focal_diag=focal_diag,
                                       act_diag=act_diag)
    # Candidate 101: gate means from this val eval (last batch).
    gate_means = model.lattice_gate_means() if lattice else None
    # CPU-screen batch 4 (hierlat): coarse gate means from this
    # val eval, same timing as gate_means.
    coarse_gate_means = (model.lattice_coarse_gate_means()
                         if (lattice and lattice_hier) else None)
    # CPU-screen batch 5 (LRU lattice): mean learned decay and
    # fraction of slow dims per block, same timing as gate_means.
    lattice_decay = None
    lattice_decay_frac_slow = None
    if lattice and lattice_lru:
        decays = model.lattice_decay_means()
        vals = [d[0] for d in decays if d[0] is not None]
        fracs = [d[1] for d in decays if d[1] is not None]
        lattice_decay = (sum(vals) / len(vals)) if vals else None
        lattice_decay_frac_slow = (sum(fracs) / len(fracs)) if fracs else None
    # Latent Lattice LMs (Nov 26 2026): mean affine-update gate,
    # candidate norm and Delta per block, same timing as
    # gate_means. Gate near 1 = the stream retains history;
    # candidate norm near 0 = the stream writes nothing.
    lattice_lllm_gate = None
    lattice_lllm_cand = None
    lattice_lllm_delta = None
    if lattice and lattice_lllm:
        diags = model.lattice_lllm_means()
        gs = [d[0] for d in diags if d is not None]
        cs = [d[1] for d in diags if d is not None]
        ds = [d[2] for d in diags if d is not None]
        lattice_lllm_gate = (sum(gs) / len(gs)) if gs else None
        lattice_lllm_cand = (sum(cs) / len(cs)) if cs else None
        lattice_lllm_delta = (sum(ds) / len(ds)) if ds else None
    # CPU-screen batch 10 (Nov 26 2026): mean rule diagnostics
    # per block, same timing as gate_means. The tuple meaning
    # depends on the active rule (see comp85
    # lattice_batch10_means): lstm -> (forget, output, cell
    # norm); reset -> (gate, reset, reset_frac); produnit ->
    # (gate, cand_norm, prod_mean). Stored under generic keys
    # b10_a / b10_b / b10_c so the result JSON stays flat.
    lattice_b10_a = None
    lattice_b10_b = None
    lattice_b10_c = None
    if lattice and (lattice_lstm or lattice_reset
                    or lattice_produnit):
        diags = model.lattice_batch10_means()
        a_s = [d[0] for d in diags if d is not None]
        b_s = [d[1] for d in diags if d is not None]
        c_s = [d[2] for d in diags if d is not None]
        lattice_b10_a = (sum(a_s) / len(a_s)) if a_s else None
        lattice_b10_b = (sum(b_s) / len(b_s)) if b_s else None
        lattice_b10_c = (sum(c_s) / len(c_s)) if c_s else None
    # CPU-screen batch 23 (Nov 28 2026): mean hard-1 fraction
    # per block, same timing as gate_means. Near 0.5 the gate is
    # flipping every step and never segmented; far from 0.5 it
    # actually holds (near 0) or writes (near 1).
    lattice_ste_frac = None
    if lattice and lattice_ste:
        fracs = model.lattice_ste_means()
        vals = [f for f in fracs if f is not None]
        lattice_ste_frac = (sum(vals) / len(vals)) if vals else None
    # CPU-screen batch 11 (Nov 27 2026): mean tap diagnostics
    # per block, same timing as gate_means. The tuple meaning
    # depends on the active tap (see comp85
    # lattice_batch11_means): film -> (gamma_abs, beta_norm,
    # gate); inj -> (inj_norm, gate, None); keytap ->
    # (keytap_norm, gate, None); headread -> (headread_norm,
    # gate, None). Stored under generic keys b11_a / b11_b /
    # b11_c so the result JSON stays flat.
    lattice_b11_a = None
    lattice_b11_b = None
    lattice_b11_c = None
    midread_norm = None
    if lattice and (lattice_film or lattice_headread
                    or lattice_keytap or lattice_inj
                    or lattice_headread_all or lattice_headread_gate
                    or lattice_headread_ttt or lattice_headread_own
                    or lattice_headread_ownwide or lattice_headread_mlp
                    or lattice_headread_perblock
                    or lattice_headread_perblock_stackonly
                    or lattice_headread_perblock_scale
                    or lattice_headread_perblock_norm
                    or lattice_headread_perblock_concat
                    or lattice_headread_perblock_ctrl
                    or lattice_headread_perblock_midread
                    or lattice_headread_perblock_latfeed):
        diags = model.lattice_batch11_means()
        a_s = [d[0] for d in diags if d is not None
               and d[0] is not None]
        b_s = [d[1] for d in diags if d is not None
               and d[1] is not None]
        c_s = [d[2] for d in diags if d is not None
               and d[2] is not None]
        lattice_b11_a = (sum(a_s) / len(a_s)) if a_s else None
        lattice_b11_b = (sum(b_s) / len(b_s)) if b_s else None
        lattice_b11_c = (sum(c_s) / len(c_s)) if c_s else None
        # Batch 15: the mid-readout norm from this val eval
        # (midread / latfeed runs only; None otherwise).
        midread_norm = getattr(model, "last_midread_norm", None)
    # CPU-screen batch 5 (multipop stack): mean POP2 rate across
    # the stack layers, from this val eval's diag.
    stack_pop2_rate = None
    if stack_multipop:
        p2 = [diag[f"layer{j}_pop2_rate"]
              for j in range(len(model.stack_layers))]
        stack_pop2_rate = sum(p2) / len(p2) if p2 else None
    test_acc, test_loss, _ = _eval_lm(model, lm, batch, dev, "test", filler=filler_cfg)
    # MoE router diagnostics (last eval forward, before the ablation
    # evals overwrite them): mean router entropy, fraction of experts
    # used, max expert load. ~0 usage or a max load near 1.0 means
    # the router collapsed onto one expert.
    moe_diag = model.moe_diag() if (moe or moe_experts > 1) else {}
    # Stack ablation on the same trained weights: kill the stack top
    # read (set_ablate(stack=True)) and re-eval valid.
    for blk in model.stack_layers:
        blk.mixer.set_ablate(stack=True)
    ab_acc, ab_loss, _ = _eval_lm(model, lm, batch, dev, "val", filler=filler_cfg)
    for blk in model.stack_layers:
        blk.mixer.set_ablate(stack=False)
    # Candidate 133 copy-off ablation (same trained weights):
    # force the copy gate to 0 and re-eval valid. The gap
    # (copy-off val minus full val) must exceed 0.2 ppl or the
    # channel is decoration — the spec kills the copy-channel
    # claim even if a screen passes. The gate is restored
    # immediately after, so later code sees the trained model.
    copy_off_ab_loss = None
    if copy_channel:
        model.set_copy_ablate(True)
        _, copy_off_ab_loss, _ = _eval_lm(
            model, lm, batch, dev, "val", filler=filler_cfg)
        model.set_copy_ablate(False)
        print(f"COPY-OFF: val ppl "
              f"{math.exp(copy_off_ab_loss):.4f} vs full "
              f"{math.exp(val_loss):.4f}", flush=True)
    # Griffin ablation (same trained weights, griffin runs only):
    # bypass the attention block and re-eval valid. If the number
    # barely moves, the attention is dead weight — the premise
    # test answers against recurrence even if ppl is good.
    griffin_ab_loss = None
    if griffin:
        model.set_griffin_ablate(True)
        _, griffin_ab_loss, _ = _eval_lm(model, lm, batch, dev, "val", filler=filler_cfg)
        model.set_griffin_ablate(False)
    # Candidate 101 lattice ablations (same trained weights): the
    # lattice zeroed, then each tap zeroed in turn, re-eval valid.
    # The lattice-zero number is the gate's falsifier (must cost
    # >= 0.05 ppl or the lattice is decoration); the tap numbers
    # name which tap matters.
    lattice_diag = {}
    if lattice:
        lattice_diag["gate_means"] = gate_means
        if lattice_hier:
            lattice_diag["coarse_gate_means"] = coarse_gate_means
        model.set_lattice_ablate("all")
        _, lat_ab_loss, _ = _eval_lm(model, lm, batch, dev, "val", filler=filler_cfg)
        lattice_diag["zero_val_perplexity"] = float(math.exp(lat_ab_loss))
        for tap in ("ttt", "mlp", "ctrl"):
            model.set_lattice_ablate(tap)
            _, tap_loss, _ = _eval_lm(model, lm, batch, dev, "val", filler=filler_cfg)
            lattice_diag[f"{tap}_val_perplexity"] = float(math.exp(tap_loss))
        model.set_lattice_ablate(None)
    # Candidate 120 FSQ bypass ablation (same trained weights):
    # the lattice state passes through unquantized. If the number
    # barely moves, the model routed around the bottleneck.
    fsq_ab_loss = None
    fsq_diag_vals = {}
    if lattice_fsq:
        model.set_fsq_bypass(True)
        _, fsq_ab_loss, _ = _eval_lm(model, lm, batch, dev, "val", filler=filler_cfg)
        model.set_fsq_bypass(False)
        fsq_diag_vals = model.fsq_diag()
    # Candidate 121 retrieval-off ablation (same trained
    # weights): the chunk retriever returns zeros. If the
    # number barely moves, the retriever is decoration.
    chunkret_ab_loss = None
    chunkret_diag_vals = {}
    if chunk_retrieval:
        model.set_chunkret_bypass(True)
        _, chunkret_ab_loss, _ = _eval_lm(model, lm, batch, dev, "val", filler=filler_cfg)
        model.set_chunkret_bypass(False)
        chunkret_diag_vals = model.chunkret_diag()
    # Candidate 127/129 zero-filler ablation (same trained weights):
    # the filler embedding row is zeroed and valid is re-evaluated.
    # The gap (zeroed val minus full val) must exceed 0.2 ppl or the
    # model does not depend on the fillers — for 129 that kills the
    # bottleneck claim even if a screen passes. The row is restored
    # immediately after, so later code sees the trained weights.
    zero_filler_ab_loss = None
    if filler_cfg is not None:
        _saved_row = model.emb.weight.data[filler_cfg[2]].clone()
        with torch.no_grad():
            model.emb.weight.data[filler_cfg[2]].zero_()
        _, zero_filler_ab_loss, _ = _eval_lm(
            model, lm, batch, dev, "val", filler=filler_cfg)
        with torch.no_grad():
            model.emb.weight.data[filler_cfg[2]].copy_(_saved_row)
        print(f"ZERO-FILLER: val ppl "
              f"{math.exp(zero_filler_ab_loss):.4f} vs full "
              f"{math.exp(val_loss):.4f}", flush=True)
    total_params = model.n_params()
    unused = sum(p.numel() for n, p in model.named_parameters()
                 if n.startswith(("rcopy_head", "counter", "parity_head")))
    # MoE honest active count: total minus unused columns minus the
    # routed-expert params that are not active per token.
    moe_inactive = (model.moe_inactive_params()
                    if (moe or moe_experts > 1) else 0)
    ttt_recon = getattr(model.ttt_block.mixer, "last_recon_loss", None)
    # GDN-2 gate diagnostics (None on non-GDN-2 paths).
    gate_corr = getattr(model.ttt_block.mixer, "last_gate_corr", None)
    erase_mean = getattr(model.ttt_block.mixer, "last_erase_mean", None)
    write_mean = getattr(model.ttt_block.mixer, "last_write_mean", None)
    # MARCH anchor diagnostics (None on non-MARCH paths).
    anchor_count = getattr(model.ttt_block.mixer, "last_anchor_count",
                           None)
    null_rate = getattr(model.ttt_block.mixer, "last_null_rate", None)
    route_entropy = getattr(model.ttt_block.mixer, "last_route_entropy",
                            None)
    # Focus diagnostics (None on non-Focus paths): mean Theta and
    # its std across time bins — ~0 std means the hypernetwork is
    # not adapting per bin (the MARCH null_rate analogue).
    theta_mean = getattr(model.ttt_block.mixer, "last_theta_mean", None)
    theta_std = getattr(model.ttt_block.mixer, "last_theta_std", None)
    # Hyperloop diagnostics (None on non-Hyperloop paths): mean
    # |off-diagonal| of the hyper-connection mixer and the output
    # stream-weight entropy — ~0 off-diag means the streams never
    # mix (the DeepSeek-audit failure mode).
    hyperloop_mixer_offdiag = getattr(
        model.ttt_block.mixer, "last_mixer_offdiag", None)
    hyperloop_stream_entropy = getattr(
        model.ttt_block.mixer, "last_stream_entropy", None)
    # Longhorn diagnostics (None on non-Longhorn paths): mean beta
    # and mean eps — ~0 beta means the state is never written
    # (dead mechanism); eps is the effective per-step write
    # strength.
    longhorn_beta_mean = getattr(
        model.ttt_block.mixer, "last_beta_mean", None)
    longhorn_eps_mean = getattr(
        model.ttt_block.mixer, "last_eps_mean", None)
    # CPU-screen diagnostics (None on other paths): mean inner-LR
    # multiplier (adapt_lr; ~1.0 means the gate never engaged) and
    # the slow fast-weight norm (two_timescale; ~0 means the slow
    # memory stayed empty).
    adapt_lr_mult = getattr(model.ttt_block.mixer, "last_lr_mult", None)
    w2_norm = getattr(model.ttt_block.mixer, "last_w2_norm", None)
    # CPU-screen batch 7 diagnostics (None/empty on other paths):
    # PKM key usage / retrieval entropy / value norm (pkm).
    pkm_diag = model.pkm_diag() if pkm else {}
    # CPU-screen batch 3 diagnostics (None on other paths): mean
    # learned decay (decay; ~1.0 means the gate never engaged),
    # the surgate write fraction (~0.5 by construction) and the
    # per-head fast-weight norms (mheads; a dead head shows ~0).
    decay_lam = getattr(model.ttt_block.mixer, "last_decay", None)
    surgate_frac = getattr(model.ttt_block.mixer,
                           "last_surgate_frac", None)
    head_norms = getattr(model.ttt_block.mixer, "last_head_norms",
                         None)
    # Toaster diagnostic (None on non-Toaster paths): mean |hidden|
    # of the MLP fast weight on the last forward — ~0 means the
    # hidden layer is dead (mechanism not engaging).
    toaster_hidden_mean = getattr(
        model.ttt_block.mixer, "last_hidden_mean", None)
    # DeltaTTT diagnostics (None on non-DeltaTTT paths): mean
    # |SiLU(W1 q)| (same attribute as Toaster's hidden mean — the
    # hidden layer engaging), mean cache gate and mean |gated cached
    # contribution| (mc runs only, eval only — gate near 0 means the
    # cache never engages).
    deltattt_hidden_mean = getattr(
        model.ttt_block.mixer, "last_hidden_mean", None) \
        if ttt_deltattt else None
    deltattt_cache_gate_mean = getattr(
        model.ttt_block.mixer, "last_cache_gate_mean", None) \
        if ttt_deltattt_mc else None
    deltattt_cache_norm = getattr(
        model.ttt_block.mixer, "last_cache_norm", None) \
        if ttt_deltattt_mc else None
    # xLSTM diagnostics (None on non-xLSTM paths): mean stabilized
    # input-gate value on the last step (~0 means the cell writes
    # nothing — mechanism not engaging) and the mean retrieval
    # denominator (collapsing toward exp(-m) means the normalizer
    # is empty — nothing stored).
    xlstm_gate_mean = getattr(
        model.ttt_block.mixer, "last_gate_mean", None)
    xlstm_denom_mean = getattr(
        model.ttt_block.mixer, "last_denom_mean", None)
    # xLSTM[7:1] diagnostics (None on non-xlstm71 paths): the
    # sLSTM sub-layer's stabilized input-gate / forget-gate /
    # cell / hidden means — the sLSTM half engaging (gate ~0
    # means it writes nothing; forget ~1 means full retention;
    # cell ~0 means it stores nothing).
    xlstm71_slstm_gate_mean = getattr(
        model.ttt_block.mixer, "last_slstm_gate_mean", None)
    xlstm71_slstm_forget_mean = getattr(
        model.ttt_block.mixer, "last_slstm_forget_mean", None)
    xlstm71_slstm_cell_mean = getattr(
        model.ttt_block.mixer, "last_slstm_cell_mean", None)
    xlstm71_slstm_h_mean = getattr(
        model.ttt_block.mixer, "last_slstm_h_mean", None)
    # SleepReplay diagnostics (None on non-Sleep paths): mean sleep
    # gain (reconstruction loss drop from the sleep steps on the
    # slow state — ~0 means sleep changes nothing) and the slow
    # state norm (~0 means nothing was ever consolidated).
    sleep_gain = getattr(model.ttt_block.mixer, "last_sleep_gain",
                         None)
    sleep_slow_norm = getattr(model.ttt_block.mixer, "last_slow_norm",
                               None)
    # CPU-screen batch 6 diagnostics (None on other paths): Hyena
    # filter length / long-range mass fraction / gate activity
    # (short filter or ~0 long mass means the long conv collapsed
    # to local); gMLP mixing length / diagonal mass fraction /
    # gate activity (diag frac ~1 means the SGU is really just
    # per-token gating); S4D learned timescale / state norm / mean
    # decay (state norm ~0 means the SSM is dead).
    hyena_filter_len = getattr(model.ttt_block.mixer,
                               "last_filter_len", None)
    hyena_filter_long_frac = getattr(
        model.ttt_block.mixer, "last_filter_long_frac", None)
    hyena_gate_mean = getattr(model.ttt_block.mixer,
                              "last_hyena_gate_mean", None)
    # Candidate 131 diagnostics (None on other paths): the Hyena
    # mixer's filter shape, averaged over the two recall mixers
    # (same timing as the batch-6 diagnostics above — the last val
    # batch): 90%-mass effective length, lag-0 mass fraction and
    # gate activity. Eff len < 4 or lag-0 mass > 80% means the
    # filter collapsed to a delta and the mechanism did not engage.
    mixer_hyena_eff_len = None
    mixer_hyena_lag0_mass = None
    mixer_hyena_gate_mean = None
    if mixer_hyena:
        _effs = [getattr(m, "last_filter_eff_len", None)
                 for m in model.recall_mixers()]
        _lag0s = [getattr(m, "last_filter_lag0_mass", None)
                  for m in model.recall_mixers()]
        _gates = [getattr(m, "last_hyena_gate_mean", None)
                  for m in model.recall_mixers()]
        _effs = [v for v in _effs if v is not None]
        _lag0s = [v for v in _lag0s if v is not None]
        _gates = [v for v in _gates if v is not None]
        mixer_hyena_eff_len = (sum(_effs) / len(_effs)
                               if _effs else None)
        mixer_hyena_lag0_mass = (sum(_lag0s) / len(_lag0s)
                                 if _lag0s else None)
        mixer_hyena_gate_mean = (sum(_gates) / len(_gates)
                                 if _gates else None)
    gmlp_mix_len = getattr(model.ttt_block.mixer,
                           "last_mix_len", None)
    gmlp_diag_frac = getattr(model.ttt_block.mixer,
                             "last_diag_frac", None)
    gmlp_gate_mean = getattr(model.ttt_block.mixer,
                             "last_gmlp_gate_mean", None)
    s4d_delta_mean = getattr(model.ttt_block.mixer,
                             "last_delta_mean", None)
    s4d_state_norm = getattr(model.ttt_block.mixer,
                             "last_state_norm", None)
    s4d_a_mean = getattr(model.ttt_block.mixer,
                         "last_a_mean", None)
    mira_pole_radius = getattr(model.ttt_block.mixer,
                               "last_pole_radius", None)
    mira_pole_angle = getattr(model.ttt_block.mixer,
                              "last_pole_angle", None)
    mira_pole_complex_frac = getattr(model.ttt_block.mixer,
                                     "last_pole_complex_frac", None)
    mira_state_norm = getattr(model.ttt_block.mixer,
                              "last_state_norm", None)
    # CPU-screen batch 4 diagnostics (None on other paths):
    # msmem scale weights (softmax over the 6 half-life scales —
    # all mass on the shortest scale means the compression buys
    # nothing) and the msmem state norm.
    msmem_scale_weights = None
    msmem_state_norm = None
    if getattr(model, "msmem", None) is not None:
        msmem_scale_weights = getattr(
            model.msmem, "last_scale_weights", None)
        msmem_state_norm = getattr(model.msmem, "last_state_norm",
                                   None)
    # Causal Latent Workspace diagnostics (None on non-CLW paths):
    # per-application write-gate mean / read norm / residual norm
    # (a = after the TTT block, b = after stack0). Gate ~0.5 =
    # writes open; read norm ~0 = the slots carry nothing; resid
    # norm 0 at init (zero-init output) and > 0 once the workspace
    # engages.
    clw_a_gate_mean = getattr(model, "clw_a_gate_mean", None)
    clw_a_read_norm = getattr(model, "clw_a_read_norm", None)
    clw_a_resid_norm = getattr(model, "clw_a_resid_norm", None)
    clw_b_gate_mean = getattr(model, "clw_b_gate_mean", None)
    clw_b_read_norm = getattr(model, "clw_b_read_norm", None)
    clw_b_resid_norm = getattr(model, "clw_b_resid_norm", None)
    # Proteus diagnostics (None on non-Proteus paths): mean active
    # fraction of the fast weight over the sequence (0.531 at E=16
    # for any T divisible by E — the schedule grows linearly from
    # 1/E to 1) and the unlock step delta in tokens. Both are
    # schedule properties, set at eval time; a mean active fraction
    # of 1.0 would mean the mask never engaged.
    proteus_mean_active_frac = getattr(
        model.ttt_block.mixer, "last_proteus_mean_active", None) \
        if ttt_proteus else None
    proteus_delta = getattr(
        model.ttt_block.mixer, "last_proteus_delta", None) \
        if ttt_proteus else None
    # MIRAS diagnostics (None on non-MIRAS paths): fraction of
    # tokens whose inner error norm exceeds delta (the Huber
    # clip engages on them) and the mean per-token error norm.
    # Clip fraction near 0 means delta is too large (pure L2);
    # near 1 means delta is too small (everything clipped).
    miras_clip_frac = getattr(
        model.ttt_block.mixer, "last_miras_clip_frac", None) \
        if ttt_miras else None
    miras_err_norm = getattr(
        model.ttt_block.mixer, "last_miras_err_norm", None) \
        if ttt_miras else None
    # TTCD diagnostics (None on non-TTCD paths): the mean
    # distillation loss ||K W - K Wt||^2 (the teacher-student
    # discrepancy — must be live, not 0 and not huge) and the
    # teacher's mean reconstruction loss ||K Wt - V||^2 (should
    # be on the same order as the student's recon, not wildly
    # worse, or lambda is pulling toward a bad target).
    ttcd_distill = getattr(
        model.ttt_block.mixer, "last_ttcd_distill", None) \
        if ttt_ttcd else None
    ttcd_teacher_recon = getattr(
        model.ttt_block.mixer, "last_ttcd_teacher_recon", None) \
        if ttt_ttcd else None
    # uTTT-Dense diagnostics (None on non-uTTT paths): mean peer-read
    # norm over the five sites (base TTT + 4 added sites) — the
    # magnitude of the shared-memory read. ~0 means the shared read
    # never engages (peers contributed nothing past chunk 0, or the
    # peer snapshots are ~0); a live value means deeper sites are
    # actually reading earlier sites' memories.
    uttt_peer_norm = None
    if ttt_uttt:
        _peer_norms = []
        for _site in ([model.ttt_block.mixer]
                      + list(model.uttt_sites)):
            _v = getattr(_site, "last_uttt_peer_norm", None)
            if _v is not None:
                _peer_norms.append(_v)
        uttt_peer_norm = (sum(_peer_norms) / len(_peer_norms)
                          if _peer_norms else None)
    # Select-TTT diagnostics (None on non-Select paths): mean
    # surprise weight (~0.5 by construction) and the fraction of
    # tokens written at high strength (> 0.75).
    select_w_mean = getattr(
        model.ttt_block.mixer, "last_select_w_mean", None) \
        if ttt_select else None
    select_w_frac_high = getattr(
        model.ttt_block.mixer, "last_select_w_frac_high", None) \
        if ttt_select else None
    # Integral DeltaNet diagnostics (None on non-Integral paths):
    # mean slow-read gate (~0.05 at init by the bias -3 init).
    integral_gate_mean = getattr(
        model.ttt_block.mixer, "last_integral_gate_mean", None) \
        if ttt_integral else None
    # SWGDN diagnostics (None on non-SWGDN paths): mean weight
    # the window attention puts on the current token (~0.25-1.0
    # at init, near-uniform over the valid window; ~1.0 means
    # the mixing collapsed to the identity).
    swgdn_self_weight = getattr(
        model.ttt_block.mixer, "last_swgdn_self_weight", None) \
        if ttt_swgdn else None
    # Muir diagnostics (None on non-Muir paths): mean row scale
    # applied at the read (~1.0 = rows are small, the reweighting
    # did nothing; well below 1.0 = large rows were capped).
    muir_row_scale = getattr(
        model.ttt_block.mixer, "last_muir_row_scale", None) \
        if ttt_muir else None
    # KRA diagnostics (None on non-KRA paths): mean Frobenius
    # norm of the ridge step per chunk (~0 = the solve does
    # nothing; well above 0 the update is live).
    kra_step_norm = getattr(
        model.ttt_block.mixer, "last_kra_step_norm", None) \
        if ttt_kra else None
    # Origin diagnostics (None on non-origin paths): the learned
    # scalar gates (init 1.0 main / 0.5 origin — the origin gate
    # near 0 means the model voted against the mechanism) and the
    # origin state's Frobenius norm (~0 = the origin update never
    # moved).
    origin_gate = getattr(
        model.ttt_block.mixer, "last_origin_gate", None) \
        if ttt_origin else None
    origin_gate_main = getattr(
        model.ttt_block.mixer, "last_origin_gate_main", None) \
        if ttt_origin else None
    origin_norm = getattr(
        model.ttt_block.mixer, "last_origin_norm", None) \
        if ttt_origin else None
    # E2-TTT momentum diagnostics (None on non-e2mom paths):
    # the momentum buffer's Frobenius norm at eval (~0 = the
    # buffer never accumulated; well above 0 the direction
    # memory is live).
    e2mom_m_norm = getattr(
        model.ttt_block.mixer, "last_e2mom_m_norm", None) \
        if ttt_e2mom else None
    # Two-level fast-weight diagnostics (None on non-twolevel
    # paths): the learned slow-read gate (init 0; near 0 the
    # model never learned to use the slow state), the slow and
    # fast read norms (slow < 5% of fast = the slow state is
    # not being read), and the slow state's Frobenius norm
    # (~0 = it was never written).
    slow_gate = getattr(
        model.ttt_block.mixer, "last_slow_gate", None) \
        if ttt_twolevel else None
    slow_read_norm = getattr(
        model.ttt_block.mixer, "last_slow_read_norm", None) \
        if ttt_twolevel else None
    fast_read_norm = getattr(
        model.ttt_block.mixer, "last_fast_read_norm", None) \
        if ttt_twolevel else None
    slow_state_norm = getattr(
        model.ttt_block.mixer, "last_slow_state_norm", None) \
        if ttt_twolevel else None
    # DeltaStack diagnostics (None on non-DeltaStack paths): mean
    # pointer value over the sequence (~0 = the pointer never
    # moves, the stack never engages; pinned at s-1 = it only
    # ever pushes), mean push/pop/noop action probabilities
    # (near 1/3 each at init), mean |stack read| (~0 = the read
    # carries nothing), ||J|| after the last forward (~0 = the
    # stack was never written), and the learned sharpness gamma.
    deltastack_ptr_mean = getattr(
        model.ttt_block.mixer, "last_ptr_mean", None) \
        if ttt_deltastack else None
    deltastack_push_mean = getattr(
        model.ttt_block.mixer, "last_push_mean", None) \
        if ttt_deltastack else None
    deltastack_pop_mean = getattr(
        model.ttt_block.mixer, "last_pop_mean", None) \
        if ttt_deltastack else None
    deltastack_noop_mean = getattr(
        model.ttt_block.mixer, "last_noop_mean", None) \
        if ttt_deltastack else None
    deltastack_read_norm = getattr(
        model.ttt_block.mixer, "last_stack_read_norm", None) \
        if ttt_deltastack else None
    deltastack_stack_norm = getattr(
        model.ttt_block.mixer, "last_stack_norm", None) \
        if ttt_deltastack else None
    deltastack_gamma = getattr(
        model.ttt_block.mixer, "last_gamma", None) \
        if ttt_deltastack else None
    # CPU-screen layer label: base swap, plus any TTT flags joined.
    _ttt_layer = ("hyena" if mix_hyena else
                  "gmlp" if mix_gmlp else
                  "s4d" if mix_s4d else
                  "mira" if mix_mira else
                  "toaster" if ttt_toaster else
                  "deltattt" if ttt_deltattt else
                  "deltastack" if ttt_deltastack else
                  "xlstm71" if ttt_xlstm71 else
                  "xlstm" if ttt_xlstm else
                  "sleep" if ttt_sleep else
                  "longhorn" if ttt_longhorn else
                  "hyperloop" if ttt_hyperloop else
                  "focus" if ttt_focus else
                  "march" if ttt_march else
                  "gdn2" if ttt_gdn2 else
                  "deltanet" if ttt_deltanet else "ttt")
    _ttt_flags = [f for f, on in (
        ("adaptlr", ttt_adaptlr), ("twotime", ttt_twotime),
        ("ntp", ttt_ntp), ("decay", ttt_decay),
        ("mheads", ttt_mheads), ("surgate", ttt_surgate)) if on]
    if _ttt_flags:
        _ttt_layer = _ttt_layer + "+" + "+".join(_ttt_flags)
    # DeltaTTT + Memory Caching (Nov 28 2026): the MC flag rides on
    # the deltattt layer label.
    if ttt_deltattt_mc:
        _ttt_layer = _ttt_layer + "+mc"
    # DeltaStack (Nov 28 2026): the fused stack rides on the
    # deltastack layer label (the base label is "deltastack" via
    # the swap chain above).
    if ttt_deltastack and ttt_deltastack_s != 16:
        _ttt_layer = _ttt_layer + f"+s{ttt_deltastack_s}"
    # CPU-screen batch 4 labels (parallel branch / lattice
    # wiring / column wiring — not TTT inner-loop flags).
    if msmem:
        _ttt_layer = _ttt_layer + "+msmem"
    # Causal Latent Workspace (Nov 28 2026): the shared workspace
    # module, applied after the TTT block and after stack0.
    if clw:
        _ttt_layer = _ttt_layer + "+clw"
    # Proteus (Nov 28 2026): the unlock schedule on the base TTT
    # fast weight — zero params, so it rides on the layer label.
    if ttt_proteus:
        _ttt_layer = _ttt_layer + "+proteus"
    # MIRAS (Nov 28 2026): the Huber inner loss on the base TTT
    # fast weight — zero params, so it rides on the layer label.
    if ttt_miras:
        _ttt_layer = _ttt_layer + "+miras"
    # TTCD (Nov 28 2026): the teacher-student distillation on
    # the base TTT fast weight — zero learned params, so it
    # rides on the layer label.
    if ttt_ttcd:
        _ttt_layer = _ttt_layer + "+ttcd"
    # uTTT-Dense (candidate 107, Nov 28 2026): one shared fast-weight
    # memory read at all five sites — rides on the layer label.
    if ttt_uttt:
        _ttt_layer = _ttt_layer + "+uttt"
    # Select-TTT (candidate 108, Nov 28 2026): surprise-weighted
    # writes on the base TTT fast weight — zero params, rides on
    # the layer label.
    if ttt_select:
        _ttt_layer = _ttt_layer + "+select"
    # DeltaProduct (candidate 109, Nov 28 2026): n_h GD steps per
    # token on the base TTT fast weight — zero params, rides on
    # the layer label.
    if ttt_deltaproduct:
        _ttt_layer = _ttt_layer + "+deltaproduct"
    # Integral DeltaNet (candidate 110, Nov 28 2026): gated slow-state
    # read on the base TTT fast weight — 65 params, rides on the
    # layer label.
    if ttt_integral:
        _ttt_layer = _ttt_layer + "+integral"
    # SWGDN (candidate 111, Nov 28 2026): sliding-window
    # attention over q/k/v on the base TTT fast weight — zero
    # params, rides on the layer label.
    if ttt_swgdn:
        _ttt_layer = _ttt_layer + "+swgdn"
    # Muir (candidate 112, Nov 28 2026): matched-filter readout
    # on the base TTT fast weight — zero params, rides on the
    # layer label.
    if ttt_muir:
        _ttt_layer = _ttt_layer + "+muir"
    # KRA (candidate 113, Nov 28 2026): proximal ridge solve as
    # the chunk update on the base TTT fast weight — zero params,
    # rides on the layer label.
    if ttt_kra:
        _ttt_layer = _ttt_layer + "+kra"
    # Origin (candidate 114, Nov 28 2026): origin-anchored second
    # fast weight on the base TTT layer — two scalar gate params,
    # rides on the layer label.
    if ttt_origin:
        _ttt_layer = _ttt_layer + "+origin"
    # E2-TTT momentum (candidate 115, Nov 28 2026): momentum
    # token-wise chunk update on the base TTT layer — zero params,
    # rides on the layer label.
    if ttt_e2mom:
        _ttt_layer = _ttt_layer + "+e2mom"
    # Two-level fast-weight memory (candidate 132, Dec 2 2026):
    # slow chunk-level state read alongside the fast state —
    # rides on the layer label with the chunk size.
    if ttt_twolevel:
        _ttt_layer = _ttt_layer + f"+twolevel{ttt_twolevel}"
        if ttt_twolevel_nogate:
            _ttt_layer = _ttt_layer + "+nogate"
    # ACT per-token compute (candidate 137, Dec 2 2026): extra
    # TTT micro-updates allocated by a halting unit — rides on
    # the layer label with the step cap.
    if act_max_steps:
        _ttt_layer = _ttt_layer + f"+act{act_max_steps}"
        if act_leaky:
            _ttt_layer = _ttt_layer + "+leaky"
    # Candidate 133 (Dec 2 2026): the dynamic copy channel —
    # a soft copy readout over the last W positions, mixed with
    # the LM head by a learned gate. Rides on the layer label.
    if copy_channel:
        _ttt_layer = _ttt_layer + f"+copychan{copy_channel}"
        if copy_channel_leaky:
            _ttt_layer = _ttt_layer + "+leaky"
    if seq_col:
        _ttt_layer = _ttt_layer + "+seqcol"
    # CPU-screen batch 5 labels (lattice recurrence / stack action
    # set — not TTT inner-loop flags).
    if lattice_lru:
        _ttt_layer = _ttt_layer + "+lru"
    if lattice_mingru:
        _ttt_layer = _ttt_layer + "+mingru"
    # Latent Lattice LMs (Nov 26 2026): the paper's affine
    # Mamba-style lattice update rule.
    if lattice_lllm:
        _ttt_layer = _ttt_layer + "+lllm"
    # CPU-screen batch 10 (Nov 26 2026): three new lattice
    # update rules, all state-dependent.
    if lattice_lstm:
        _ttt_layer = _ttt_layer + "+lstmlat"
    if lattice_reset:
        _ttt_layer = _ttt_layer + "+reset"
    if lattice_produnit:
        _ttt_layer = _ttt_layer + "+produnit"
    # CPU-screen batch 23 (Nov 28 2026): hard / STE gate on the
    # GRU lattice (Bengio et al. 2013).
    if lattice_ste:
        _ttt_layer = _ttt_layer + "+ste"
    # CPU-screen batch 11 (Nov 27 2026): four new tap/readout
    # forms on the GRU lattice.
    if lattice_film:
        _ttt_layer = _ttt_layer + "+film"
    if lattice_headread:
        _ttt_layer = _ttt_layer + "+headread"
    if lattice_keytap:
        _ttt_layer = _ttt_layer + "+keytap"
    if lattice_inj:
        _ttt_layer = _ttt_layer + "+inj"
    # CPU-screen batch 12 (Nov 27 2026): headread follow-ups —
    # the batch-11 headread is the first mechanism ever to beat
    # the control on both seeds.
    if lattice_headread_all:
        _ttt_layer = _ttt_layer + "+headread-all"
    if lattice_headread_gate:
        _ttt_layer = _ttt_layer + "+headread-gate"
    if lattice_headread_ttt:
        _ttt_layer = _ttt_layer + "+headread-ttt"
    # CPU-screen batch 13 (Nov 27 2026): four more readout forms
    # on the one live direction.
    if lattice_headread_own:
        _ttt_layer = _ttt_layer + "+headread-own"
    if lattice_headread_ownwide:
        _ttt_layer = _ttt_layer + "+headread-ownwide"
    if lattice_headread_mlp:
        _ttt_layer = _ttt_layer + "+headread-mlp"
    if lattice_headread_perblock:
        _ttt_layer = _ttt_layer + "+headread-perblock"
    # CPU-screen batch 14 (Nov 27 2026): four pushes on the
    # perblock readout (batch 13's new best, 8.249).
    if lattice_headread_perblock_stackonly:
        _ttt_layer = _ttt_layer + "+headread-perblock-stackonly"
    if lattice_headread_perblock_scale:
        _ttt_layer = _ttt_layer + "+headread-perblock-scale"
    if lattice_headread_perblock_norm:
        _ttt_layer = _ttt_layer + "+headread-perblock-norm"
    if lattice_headread_perblock_concat:
        _ttt_layer = _ttt_layer + "+headread-perblock-concat"
    # CPU-screen batch 15 (Nov 27 2026): three perblock
    # follow-ups that put the readout somewhere NEW — the
    # controller (ctrl), a second depth (midread), back into
    # the lattice (latfeed).
    if lattice_headread_perblock_ctrl:
        _ttt_layer = _ttt_layer + "+headread-perblock-ctrl"
    if lattice_headread_perblock_midread:
        _ttt_layer = _ttt_layer + "+headread-perblock-midread"
    if lattice_headread_perblock_latfeed:
        _ttt_layer = _ttt_layer + "+headread-perblock-latfeed"
    if stack_multipop:
        _ttt_layer = _ttt_layer + "+multipop"
    model_name = model_name or ("comp101" if lattice
                               else "comp99" if scale_mechanisms
                               else "comp85")
    # Candidate 136: focal diagnostics, mean over the last 50
    # training steps (None when focal is off / gamma=0 — the
    # weight-mass diagnostic is only defined for gamma != 0).
    _fhw = [w for w in focal_hard_ws[-50:] if w is not None]
    _few = [w for w in focal_easy_ws[-50:] if w is not None]
    last_focal_hard_mass = (
        float(sum(focal_hard_masses[-50:])
              / len(focal_hard_masses[-50:]))
        if focal_hard_masses else None)
    last_focal_hard_w = (
        float(sum(_fhw) / len(_fhw)) if _fhw else None)
    last_focal_easy_w = (
        float(sum(_few) / len(_few)) if _few else None)
    # Candidate 137: ACT ponder cost, mean over the last 50
    # training steps (None when ACT is off — the ponder is only
    # defined for act_max_steps != 0; 0.0 for the max-steps-1
    # ablation, where no extra step is ever taken).
    last_act_ponder_cost = (
        float(sum(act_ponder_costs[-50:])
              / len(act_ponder_costs[-50:]))
        if act_ponder_costs else None)
    val_ppl_by_step = {str(e["step"]): e["val_ppl"] for e in eval_history}
    result = {
        "model": model_name,
        "task": "charlm",
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "d": d,
        "seq_len": seq_len,
        "lr": lr,
        "optim": optim,
        "muon_lr": muon_lr if optim == "muon" else None,
        "muon_scope": muon_scope if optim == "muon" else None,
        "muon_mech_lr": muon_mech_lr if optim == "muon" else None,
        "muon_momentum": muon_momentum if optim == "muon" else None,
        "muon_ns_steps": muon_ns_steps if optim == "muon" else None,
        "base_lr": base_lr if optim == "muon" else None,
        "eval_every": eval_every,
        "eval_history": eval_history,
        "val_ppl_by_step": val_ppl_by_step,
        # Candidate 147: val at step 100 (the sample-efficiency
        # diagnostic) — populated when --eval-every 100 is passed
        # on a run longer than 100 steps; None otherwise.
        "val_at_100": val_ppl_by_step.get("100"),
        "scale_mechanisms": bool(scale_mechanisms),
        "lattice": bool(lattice),
        "causal_ttt": bool(causal_ttt),
        "ttt_deltanet": bool(ttt_deltanet),
        "ttt_gdn2": bool(ttt_gdn2),
        "ttt_march": bool(ttt_march),
        "ttt_focus": bool(ttt_focus),
        "ttt_hyperloop": bool(ttt_hyperloop),
        "ttt_longhorn": bool(ttt_longhorn),
        "ttt_toaster": bool(ttt_toaster),
        "ttt_deltattt": bool(ttt_deltattt),
        "ttt_deltattt_mc": bool(ttt_deltattt_mc),
        "ttt_deltastack": bool(ttt_deltastack),
        "ttt_deltastack_s": int(ttt_deltastack_s) if ttt_deltastack else None,
        "deltastack_ptr_mean": deltastack_ptr_mean,
        "deltastack_push_mean": deltastack_push_mean,
        "deltastack_pop_mean": deltastack_pop_mean,
        "deltastack_noop_mean": deltastack_noop_mean,
        "deltastack_read_norm": deltastack_read_norm,
        "deltastack_stack_norm": deltastack_stack_norm,
        "deltastack_gamma": deltastack_gamma,
        "ttt_xlstm": bool(ttt_xlstm),
        "ttt_xlstm71": bool(ttt_xlstm71),
        "ttt_sleep": bool(ttt_sleep),
        "mix_hyena": bool(mix_hyena),
        "mix_gmlp": bool(mix_gmlp),
        "mix_s4d": bool(mix_s4d),
        "mix_mira": bool(mix_mira),
        "mix_mira_real": bool(mix_mira_real),
        "mixer_hyena": bool(mixer_hyena),
        "mixer_hyena_nogate": bool(mixer_hyena_nogate),
        "mixer_hyena_shortk": bool(mixer_hyena_shortk),
        "mixer_hyena_eff_len": mixer_hyena_eff_len,
        "mixer_hyena_lag0_mass": mixer_hyena_lag0_mass,
        "mixer_hyena_gate_mean": mixer_hyena_gate_mean,
        "mixer_mlstm": bool(mixer_mlstm),
        "mlstm_heads": int(mlstm_heads) if mixer_mlstm else None,
        "mlstm_conv": int(mlstm_conv) if mixer_mlstm else None,
        "mlstm_vector": bool(mlstm_vector),
        "mlstm_sigmoid": bool(mlstm_sigmoid),
        "mlstm_muon": bool(mlstm_muon),
        "mlstm_leaky": bool(mlstm_leaky),
        "mlstm_ns5": (bool(mlstm_ns5)
                      or mlstm_ns5_anneal is not None
                      or bool(mlstm_ns5_evalonly)),
        "mlstm_ns5_anneal": (
            int(mlstm_ns5_anneal)
            if mlstm_ns5_anneal is not None else None),
        "mlstm_ns5_evalonly": bool(mlstm_ns5_evalonly),
        "ttt_lact": bool(ttt_lact),
        "lact_chunk": int(lact_chunk) if ttt_lact else None,
        "lact_adam": bool(lact_adam),
        "lact_linear": bool(lact_linear),
        "lact_leaky": bool(lact_leaky),
        "mixer_hgrn2": bool(mixer_hgrn2),
        "hgrn2_heads": int(hgrn2_heads) if mixer_hgrn2 else None,
        "hgrn2_expansion": ((1 if hgrn2_vector
                             else int(hgrn2_expansion))
                            if mixer_hgrn2 else None),
        "hgrn2_conv": int(hgrn2_conv) if mixer_hgrn2 else None,
        "hgrn2_flat": bool(hgrn2_flat),
        "hgrn2_vector": bool(hgrn2_vector),
        "hgrn2_leaky": bool(hgrn2_leaky),
        "hyperconn_n": int(hyperconn_n) if hyperconn_n else None,
        "hyperconn_leaky": bool(hyperconn_leaky),
        "hyperconn_mhc": bool(hyperconn_mhc),
        "hyperconn_mhc_identity": bool(hyperconn_mhc_identity),
        "hyperconn_dynamic": bool(hyperconn_dynamic),
        "hyperconn_dynamic_frozen": bool(hyperconn_dynamic_frozen),
        "ttt_adaptlr": bool(ttt_adaptlr),
        "ttt_twotime": bool(ttt_twotime),
        "ttt_ntp": bool(ttt_ntp),
        "ttt_decay": bool(ttt_decay),
        "ttt_mheads": bool(ttt_mheads),
        "ttt_surgate": bool(ttt_surgate),
        "ttt_chunk": int(ttt_chunk),
        "lattice_fixed_patch": bool(lattice_fixed_patch),
        "msmem": bool(msmem),
        "clw": bool(clw),
        "ttt_proteus": bool(ttt_proteus),
        "ttt_proteus_e": int(ttt_proteus_e) if ttt_proteus else None,
        "proteus_mean_active_frac": proteus_mean_active_frac,
        "proteus_delta": proteus_delta,
        "ttt_miras": bool(ttt_miras),
        "ttt_miras_delta": float(ttt_miras_delta) if ttt_miras else None,
        "miras_clip_frac": miras_clip_frac,
        "miras_err_norm": miras_err_norm,
        "ttt_ttcd": bool(ttt_ttcd),
        "ttt_ttcd_teacher_lr_ratio": float(ttt_ttcd_teacher_lr_ratio) if ttt_ttcd else None,
        "ttt_ttcd_lambda": float(ttt_ttcd_lambda) if ttt_ttcd else None,
        "ttcd_distill": ttcd_distill,
        "ttcd_teacher_recon": ttcd_teacher_recon,
        "ttt_uttt": bool(ttt_uttt),
        "uttt_peer_norm": uttt_peer_norm,
        "ttt_select": bool(ttt_select),
        "select_w_mean": select_w_mean,
        "select_w_frac_high": select_w_frac_high,
        "ttt_deltaproduct": bool(ttt_deltaproduct),
        "ttt_deltaproduct_k": int(ttt_deltaproduct_k) if ttt_deltaproduct else None,
        "ttt_integral": bool(ttt_integral),
        "integral_gate_mean": integral_gate_mean,
        "ttt_swgdn": bool(ttt_swgdn),
        "swgdn_window": int(ttt_swgdn_window) if ttt_swgdn else None,
        "swgdn_self_weight": swgdn_self_weight,
        "ttt_muir": bool(ttt_muir),
        "muir_row_scale": muir_row_scale,
        "ttt_kra": bool(ttt_kra),
        "kra_lambda": float(ttt_kra_lambda) if ttt_kra else None,
        "kra_step_norm": kra_step_norm,
        "ttt_origin": bool(ttt_origin),
        "origin_gate": origin_gate,
        "origin_gate_main": origin_gate_main,
        "origin_norm": origin_norm,
        "ttt_e2mom": bool(ttt_e2mom),
        "e2mom_m_norm": e2mom_m_norm,
        "ttt_twolevel": int(ttt_twolevel) if ttt_twolevel else 0,
        "ttt_twolevel_nogate": bool(ttt_twolevel_nogate),
        "slow_gate": slow_gate,
        "slow_read_norm": slow_read_norm,
        "fast_read_norm": fast_read_norm,
        "slow_state_norm": slow_state_norm,
        "copy_channel": int(copy_channel) if copy_channel else 0,
        "copy_channel_leaky": bool(copy_channel_leaky),
        "copy_gate": diag.get("copy_gate"),
        "copy_acc": diag.get("copy_acc"),
        "copy_acc_freq": diag.get("copy_acc_freq"),
        "copy_acc_rare": diag.get("copy_acc_rare"),
        "copy_acc_unigram_rare": diag.get("copy_acc_unigram_rare"),
        "mtp_acc2": diag.get("mtp_acc2"),
        "mtp_acc4": diag.get("mtp_acc4"),
        "mtp_unigram": diag.get("mtp_unigram"),
        "copy_off_val_perplexity": (
            float(math.exp(copy_off_ab_loss))
            if copy_off_ab_loss is not None else None),
        "copy_off_ablation_gap": (
            (float(math.exp(copy_off_ab_loss))
             - float(math.exp(val_loss)))
            if copy_off_ab_loss is not None else None),
        "lattice_hier": bool(lattice_hier),
        "seq_col": bool(seq_col),
        "lattice_lru": bool(lattice_lru),
        "lattice_mingru": bool(lattice_mingru),
        "lattice_lllm": bool(lattice_lllm),
        "lattice_lstm": bool(lattice_lstm),
        "lattice_reset": bool(lattice_reset),
        "lattice_produnit": bool(lattice_produnit),
        "lattice_ste": bool(lattice_ste),
        "lattice_fsq": bool(lattice_fsq),
        "fsq_min_levels_used": fsq_diag_vals.get("min_levels_used"),
        "fsq_unique_codes": fsq_diag_vals.get("unique_codes"),
        "fsq_top_code_share": fsq_diag_vals.get("top_code_share"),
        "fsq_bypass_val_perplexity": (
            float(math.exp(fsq_ab_loss))
            if fsq_ab_loss is not None else None),
        "chunk_retrieval": bool(chunk_retrieval),
        "chunkret_retrieval_distance": chunkret_diag_vals.get(
            "retrieval_distance"),
        "chunkret_top1_rare_overlap": chunkret_diag_vals.get(
            "top1_rare_overlap"),
        "chunkret_off_val_perplexity": (
            float(math.exp(chunkret_ab_loss))
            if chunkret_ab_loss is not None else None),
        "lattice_film": bool(lattice_film),
        "lattice_headread": bool(lattice_headread),
        "lattice_keytap": bool(lattice_keytap),
        "lattice_inj": bool(lattice_inj),
        "lattice_headread_all": bool(lattice_headread_all),
        "lattice_headread_gate": bool(lattice_headread_gate),
        "lattice_headread_ttt": bool(lattice_headread_ttt),
        "lattice_headread_own": bool(lattice_headread_own),
        "lattice_headread_ownwide": bool(lattice_headread_ownwide),
        "lattice_headread_mlp": bool(lattice_headread_mlp),
        "lattice_headread_perblock": bool(lattice_headread_perblock),
        "lattice_headread_perblock_stackonly": bool(lattice_headread_perblock_stackonly),
        "lattice_headread_perblock_scale": bool(lattice_headread_perblock_scale),
        "lattice_headread_perblock_norm": bool(lattice_headread_perblock_norm),
        "lattice_headread_perblock_concat": bool(lattice_headread_perblock_concat),
        "lattice_headread_perblock_ctrl": bool(lattice_headread_perblock_ctrl),
        "lattice_headread_perblock_midread": bool(lattice_headread_perblock_midread),
        "lattice_headread_perblock_latfeed": bool(lattice_headread_perblock_latfeed),
        "stack_multipop": bool(stack_multipop),
        "lattice_decay_mean": lattice_decay,
        "lattice_decay_frac_slow": lattice_decay_frac_slow,
        "lattice_lllm_gate_mean": lattice_lllm_gate,
        "lattice_lllm_cand_norm": lattice_lllm_cand,
        "lattice_lllm_delta_mean": lattice_lllm_delta,
        "lattice_b10_a": lattice_b10_a,
        "lattice_b10_b": lattice_b10_b,
        "lattice_b10_c": lattice_b10_c,
        "lattice_ste_frac": lattice_ste_frac,
        "lattice_b11_a": lattice_b11_a,
        "lattice_b11_b": lattice_b11_b,
        "lattice_b11_c": lattice_b11_c,
        "midread_norm": midread_norm,
        "stack_pop2_rate": stack_pop2_rate,
        "msmem_scale_weights": msmem_scale_weights,
        "msmem_state_norm": msmem_state_norm,
        "clw_a_gate_mean": clw_a_gate_mean,
        "clw_a_read_norm": clw_a_read_norm,
        "clw_a_resid_norm": clw_a_resid_norm,
        "clw_b_gate_mean": clw_b_gate_mean,
        "clw_b_read_norm": clw_b_read_norm,
        "clw_b_resid_norm": clw_b_resid_norm,
        "adapt_lr_mult": adapt_lr_mult,
        "w2_norm": w2_norm,
        "decay_lam": decay_lam,
        "surgate_frac": surgate_frac,
        "head_norms": head_norms,
        "griffin": bool(griffin),
        "moe": bool(moe),
        "moe_n_experts": moe_n_experts if moe else None,
        "moe_top_k": moe_top_k if moe else None,
        "moe_expert_hidden": (model.moe_expert_hidden if moe else None),
        "moe_shared_hidden": (model.moe_shared_hidden if moe else None),
        "moe_aux_coef": moe_aux_coef if moe else None,
        "moe_router_entropy": moe_diag.get("router_entropy"),
        "moe_expert_usage": moe_diag.get("expert_usage"),
        "moe_max_load": moe_diag.get("max_load"),
        "moe_active_params": (total_params - unused - moe_inactive
                              if (moe or moe_experts > 1) else None),
        # Candidate 138 (expert-choice MoE): the spec's
        # diagnostics, from the final val eval's diag — mean
        # pairwise Jaccard overlap of the experts' chosen token
        # sets, the router entropy, and the per-expert mean
        # train-token frequency / rare fraction. None on
        # non-MoE runs.
        "moe_experts": moe_experts if moe_experts > 1 else None,
        "moe_experts_leaky": bool(moe_experts_leaky),
        "last_moe_overlap": diag.get("last_moe_overlap"),
        "last_moe_router_entropy": diag.get("last_moe_router_entropy"),
        "last_moe_expert_freq": diag.get("last_moe_expert_freq"),
        "last_moe_expert_rare_frac": diag.get(
            "last_moe_expert_rare_frac"),
        # Candidate 139 (learned state reset): the spec's
        # diagnostics, from the final val eval's diag — mean
        # reset rate overall / at boundary positions / at
        # mid-sentence positions, and eval val split into the
        # first 8 positions after a sentence boundary vs all
        # others, with the position counts so the driver can
        # verify the splits are populated. None on non-reset
        # runs.
        "state_reset": bool(state_reset),
        "state_reset_noreset": bool(state_reset_noreset),
        "state_reset_leaky": bool(state_reset_leaky),
        "last_reset_rate": diag.get("last_reset_rate"),
        "last_reset_boundary_rate": diag.get(
            "last_reset_boundary_rate"),
        "last_reset_midsentence_rate": diag.get(
            "last_reset_midsentence_rate"),
        "last_reset_postboundary_val": diag.get(
            "last_reset_postboundary_val"),
        "last_reset_other_val": diag.get("last_reset_other_val"),
        "last_reset_boundary_n": diag.get("last_reset_boundary_n"),
        "last_reset_midsentence_n": diag.get(
            "last_reset_midsentence_n"),
        "last_reset_postboundary_n": diag.get(
            "last_reset_postboundary_n"),
        "last_reset_other_n": diag.get("last_reset_other_n"),
        # Candidate 140 (bigram-conditioned embeddings): the
        # spec's diagnostics, from the final val eval's diag —
        # the modulation gate value and the modulation norm
        # relative to the base embedding norm, and eval val split
        # into high-MI / low-MI bigram positions and rare-pair
        # positions, with the position counts so the driver can
        # verify the splits are populated. None on non-bigram
        # runs.
        "bigram_embed": bool(bigram_embed),
        "bigram_embed_nogate": bool(bigram_embed_nogate),
        "bigram_embed_leaky": bool(bigram_embed_leaky),
        "last_bigram_gate": diag.get("last_bigram_gate"),
        "last_bigram_mod_norm": diag.get("last_bigram_mod_norm"),
        "last_bigram_highmi_val": diag.get("last_bigram_highmi_val"),
        "last_bigram_lowmi_val": diag.get("last_bigram_lowmi_val"),
        "last_bigram_rarepair_val": diag.get(
            "last_bigram_rarepair_val"),
        "last_bigram_highmi_n": diag.get("last_bigram_highmi_n"),
        "last_bigram_lowmi_n": diag.get("last_bigram_lowmi_n"),
        "last_bigram_rarepair_n": diag.get(
            "last_bigram_rarepair_n"),
        # Candidate 160 (gated residual): the config flags and
        # the per-block alpha trajectory — end-of-training
        # values from the final val eval, step-100 values from
        # the step-100 intermediate eval (None when the run
        # never reaches step 100), init values (all 0.0) from
        # the grad probe. None on non-gated runs; frozen-1
        # reports [1.0] * 5 by construction.
        "gated_residual": bool(gated_residual),
        "gated_residual_frozen1": bool(gated_residual_frozen1),
        "gated_residual_leaky": bool(gated_residual_leaky),
        "last_residual_alpha": diag.get("last_residual_alpha"),
        "last_residual_alpha_step100": resid_alpha_100,
        # Candidate 141 (hybrid Mamba-3 SSM + SWA trunk): the
        # config flags and the eval SSM diagnostics (mean state
        # norm / mean Delta from the final val eval). None on
        # non-mamba3 runs.
        "mamba3_hybrid": bool(mamba3_hybrid),
        "mamba3_state": mamba3_state if mamba3_hybrid else None,
        "mamba3_mimo": mamba3_mimo if mamba3_hybrid else None,
        "swa_window": swa_window if mamba3_hybrid else None,
        "mamba3_ssm_only": bool(mamba3_ssm_only),
        "mamba3_swa_only": bool(mamba3_swa_only),
        "mamba3_leaky": bool(mamba3_leaky),
        "last_mamba3_state_norm": diag.get(
            "last_mamba3_state_norm"),
        "last_mamba3_delta_mean": diag.get(
            "last_mamba3_delta_mean"),
        # Candidate 182 (dilated causal-conv trunk): the
        # config flags, the receptive field, and the eval
        # gate / skip diagnostics (mean gate / mean skip
        # norm from the final val eval). None on non-conv
        # runs.
        "conv_trunk": bool(conv_trunk),
        "conv_width": int(conv_width) if conv_trunk else None,
        "conv_dilations": (list(conv_dilations)
                           if conv_trunk else None),
        "conv_layers": int(conv_layers) if conv_trunk else None,
        "conv_leaky": bool(conv_leaky),
        "conv_receptive_field": (
            1 + 2 * sum(conv_dilations)) if conv_trunk else None,
        "last_conv_gate_mean": diag.get("last_conv_gate_mean"),
        "last_conv_skip_norm": diag.get("last_conv_skip_norm"),
        # Candidate 142 (differential attention + coupled QK):
        # the config flags and the eval attention diagnostics
        # (mean lambda / sink masses from the final val eval).
        # None on non-diffqk runs.
        "diff_attention": bool(diff_attention),
        "coupled_qk": bool(coupled_qk),
        "diffqk_off": bool(diffqk_off),
        "diffqk_leaky": bool(diffqk_leaky),
        "last_diff_lambda_mean": diag.get(
            "last_diff_lambda_mean"),
        "last_sink_mass": diag.get("last_sink_mass"),
        "last_sink_mass_eff": diag.get("last_sink_mass_eff"),
        # Candidate 143 (xLSTM mLSTM mixer): the eval gate /
        # rank diagnostics (mean forget-gate value / range and
        # effective rank of the matrix state from the final val
        # eval). None on non-mlstm runs.
        "last_mlstm_gate_mean": diag.get(
            "last_mlstm_gate_mean"),
        "last_mlstm_gate_range": diag.get(
            "last_mlstm_gate_range"),
        "last_mlstm_state_rank": diag.get(
            "last_mlstm_state_rank"),
        "last_mlstm_denom_mean": diag.get(
            "last_mlstm_denom_mean"),
        # Candidate 153 (NS5 scaffold): the eval NS residual
        # (mean |sigma - 1| of the orthogonalized state) and
        # the raw-state rank at the anneal step. None on
        # non-mlstm runs, and None for the residual when the
        # scaffold was never on (arm (a)) / the rank snapshot
        # when the run never reached the anneal step.
        "last_mlstm_ns_residual": diag.get(
            "last_mlstm_ns_residual"),
        "last_mlstm_rank_step100": diag.get(
            "last_mlstm_rank_step100"),
        # Candidate 148 (LaCT chunkwise TTT): the config flags
        # and the eval diagnostics (mean fast-weight update
        # norm, mean / range of the surprise, post-boundary /
        # mid-chunk vals from the final val eval). None on
        # non-LaCT runs; the update norm is None when no update
        # ran (seq-64 / chunk 256) and the post-boundary val is
        # None when no boundary was crossed.
        "last_lact_update_norm": diag.get(
            "last_lact_update_norm"),
        "last_lact_surprise_mean": diag.get(
            "last_lact_surprise_mean"),
        "last_lact_surprise_range": diag.get(
            "last_lact_surprise_range"),
        "last_lact_post_boundary_val": diag.get(
            "last_lact_post_boundary_val"),
        "last_lact_mid_chunk_val": diag.get(
            "last_lact_mid_chunk_val"),
        # Candidate 145 (HGRN2 mixer): the config flags and the
        # eval per-block lambda / state-rank diagnostics (mean
        # forget-gate value per recall block, mean gate range
        # and effective rank of the matrix state from the final
        # val eval). None on non-hgrn2 runs.
        "last_hgrn2_lambda_block0": diag.get(
            "last_hgrn2_lambda_block0"),
        "last_hgrn2_lambda_block1": diag.get(
            "last_hgrn2_lambda_block1"),
        "last_hgrn2_gate_range": diag.get(
            "last_hgrn2_gate_range"),
        "last_hgrn2_state_rank": diag.get(
            "last_hgrn2_state_rank"),
        # Candidate 146 (hyper-connections): the config flags
        # and the eval stream diagnostics (mean pairwise
        # stream cosine, read shares per stream and B
        # off-diagonal mass from the final val eval). None on
        # non-hyperconn runs; the cosine is 1.0 by definition
        # on the n=1 ablation (one stream).
        "last_hc_stream_cosine": diag.get(
            "last_hc_stream_cosine"),
        "last_hc_read_shares": diag.get("last_hc_read_shares"),
        "last_hc_b_offdiag": diag.get("last_hc_b_offdiag"),
        # Candidate 152 (mHC): the composite gain (paper §3.1
        # Amax Gain Magnitude on the per-column product of the
        # effective res matrices) and its raw counterpart (the
        # same quantity on the pre-projection B), from the
        # final val eval. For doubly-stochastic B_eff the gain
        # is exactly 1.0 by construction; the raw gain is the
        # unconstrained comparison on the same weights.
        "last_hc_composite_gain": diag.get(
            "last_hc_composite_gain"),
        "last_hc_composite_gain_raw": diag.get(
            "last_hc_composite_gain_raw"),
        # Candidate 157 (dynamic H̃): the H̃ token-variation
        # diagnostics (max-over-entries std / range of H̃
        # across tokens, from the final val eval). None on
        # non-dynamic runs; exactly 0.0 on the frozen
        # ablation (H̃ = I for all t).
        "last_hc_htilde_std": diag.get("last_hc_htilde_std"),
        "last_hc_htilde_range": diag.get(
            "last_hc_htilde_range"),
        # Candidate 144 (looped transformer with shared memory):
        # the config flags and the eval per-recursion diagnostics
        # (recursion-1 val vs last-recursion val from the final
        # val eval, and the mean shared-cache attention mass).
        # None on non-looped runs; shared mass is None at R=1
        # or in the unshared ablation (no shared read happens).
        "looped_R": looped_R if looped_R > 0 else None,
        "looped_layers": looped_layers if looped_R > 0 else None,
        "looped_window": looped_window if looped_R > 0 else None,
        "looped_shared": bool(looped_shared) if looped_R > 0 else None,
        "looped_leaky": bool(looped_leaky),
        "last_lpt_rec1_val": diag.get("last_lpt_rec1_val"),
        "last_lpt_last_val": diag.get("last_lpt_last_val"),
        "last_lpt_shared_mass": diag.get("last_lpt_shared_mass"),
        "ttt_layer": _ttt_layer,
        "gate_corr": gate_corr,
        "erase_mean": erase_mean,
        "write_mean": write_mean,
        "anchor_count": anchor_count,
        "null_rate": null_rate,
        "route_entropy": route_entropy,
        "theta_mean": theta_mean,
        "theta_std": theta_std,
        "hyperloop_mixer_offdiag": hyperloop_mixer_offdiag,
        "hyperloop_stream_entropy": hyperloop_stream_entropy,
        "longhorn_beta_mean": longhorn_beta_mean,
        "longhorn_eps_mean": longhorn_eps_mean,
        "toaster_hidden_mean": toaster_hidden_mean,
        "deltattt_hidden_mean": deltattt_hidden_mean,
        "deltattt_cache_gate_mean": deltattt_cache_gate_mean,
        "deltattt_cache_norm": deltattt_cache_norm,
        "xlstm_gate_mean": xlstm_gate_mean,
        "xlstm_denom_mean": xlstm_denom_mean,
        "xlstm71_slstm_gate_mean": xlstm71_slstm_gate_mean,
        "xlstm71_slstm_forget_mean": xlstm71_slstm_forget_mean,
        "xlstm71_slstm_cell_mean": xlstm71_slstm_cell_mean,
        "xlstm71_slstm_h_mean": xlstm71_slstm_h_mean,
        "sleep_gain": sleep_gain,
        "sleep_slow_norm": sleep_slow_norm,
        "hyena_filter_len": hyena_filter_len,
        "hyena_filter_long_frac": hyena_filter_long_frac,
        "hyena_gate_mean": hyena_gate_mean,
        "gmlp_mix_len": gmlp_mix_len,
        "gmlp_diag_frac": gmlp_diag_frac,
        "gmlp_gate_mean": gmlp_gate_mean,
        "s4d_delta_mean": s4d_delta_mean,
        "s4d_state_norm": s4d_state_norm,
        "s4d_a_mean": s4d_a_mean,
        "mira_pole_radius": mira_pole_radius,
        "mira_pole_angle": mira_pole_angle,
        "mira_pole_complex_frac": mira_pole_complex_frac,
        "mira_state_norm": mira_state_norm,
        "warmup_steps": warmup_steps,
        "init_std": init_std,
        "tie_head": bool(tie_head),
        "beta2": beta2,
        "lattice_diag": lattice_diag,
        # Candidate 141: these four are Comp85Model fields — the
        # hybrid trunk has no TTT layer / stack column, so they
        # are None on mamba3 runs instead of raising (the
        # stack_layers guard also covers the empty list).
        "ttt_dk": getattr(model, "ttt_dk", None),
        "ttt_dv": getattr(model, "ttt_dv", None),
        "ctrl_hidden": getattr(model, "ctrl_hidden", None),
        "push_dim": (model.stack_layers[0].mixer.push_dim
                     if getattr(model, "stack_layers", None)
                     else None),
        "max_depth": (model.stack_layers[0].mixer.max_depth
                      if getattr(model, "stack_layers", None)
                      else None),
        "pop_bias": pop_bias,
        "ttt_recon_loss_val": ttt_recon,
        "mtp_loss2": (float(sum(mtp2_losses[-50:]) / len(mtp2_losses[-50:]))
                      if mtp2_losses else None),
        "mtp_loss3": (float(sum(mtp3_losses[-50:]) / len(mtp3_losses[-50:]))
                      if mtp3_losses else None),
        "mtp_loss4": (float(sum(mtp4_losses[-50:]) / len(mtp4_losses[-50:]))
                      if mtp4_losses else None),
        "mtp_coef": mtp_coef if mtp else None,
        "mtp_lambda2": (mtp_lambda[0] if mtp_lambda is not None
                        else None),
        "mtp_lambda4": (mtp_lambda[1] if mtp_lambda is not None
                        else None),
        "copy_reweight": copy_reweight if copy_reweight != 1.0 else None,
        "copy_frac": (float(sum(copy_fracs) / len(copy_fracs))
                      if copy_fracs else None),
        "focal_gamma": float(focal_gamma) if focal_gamma else None,
        "focal_hard_mass": last_focal_hard_mass,
        "focal_hard_w": last_focal_hard_w,
        "focal_easy_w": last_focal_easy_w,
        "focal_rare_val": diag.get("focal_rare_val"),
        "focal_common_val": diag.get("focal_common_val"),
        "focal_rare_n": diag.get("focal_rare_n"),
        "focal_common_n": diag.get("focal_common_n"),
        "act_max_steps": int(act_max_steps) if act_max_steps else 0,
        "act_ponder": float(act_ponder) if act_max_steps else None,
        "act_leaky": bool(act_leaky),
        "act_ponder_cost": last_act_ponder_cost,
        "last_act_mean_steps": diag.get("last_act_mean_steps"),
        "last_act_rare_steps": diag.get("last_act_rare_steps"),
        "last_act_common_steps": diag.get("last_act_common_steps"),
        "last_act_wordinit_steps": diag.get("last_act_wordinit_steps"),
        "last_act_wordinternal_steps": diag.get(
            "last_act_wordinternal_steps"),
        "last_act_rare_n": diag.get("last_act_rare_n"),
        "last_act_common_n": diag.get("last_act_common_n"),
        "last_act_wordinit_n": diag.get("last_act_wordinit_n"),
        "last_act_wordinternal_n": diag.get(
            "last_act_wordinternal_n"),
        "headread_sup_loss": (float(sum(sup_losses[-50:]) / len(sup_losses[-50:]))
                              if sup_losses else None),
        "headread_sup_coef": (lattice_headread_sup_coef
                              if lattice_headread_sup else None),
        "pkm_usage": pkm_diag.get("usage"),
        "pkm_topk_entropy": pkm_diag.get("topk_entropy"),
        "pkm_value_norm": pkm_diag.get("value_norm"),
        "lattice_iter2": bool(lattice_iter2),
        "adaptation": f"Comp85Model(vocab={vocab}); logits=mqar_head(ln_recall(recall_col incl. TTT block) + ln_stack(stack_col)); counter/parity + rcopy_head unused; plain LM CE only, no teacher forcing / aux CE / entropy floor; tau cosine 1.0->0.1, eval tau 0.1" + ("; MTP aux (t+2/t+4 CE, lambdas %.2f/%.2f)" % (mtp_lambda[0], mtp_lambda[1]) if mtp_horizon4 else ("; MTP aux (t+2/t+3 CE, coef %.2f)" % mtp_coef if mtp else "")) + ("; copy-token reweight x%.1f (cand 116b)" % copy_reweight if copy_reweight != 1.0 else "") + ("; focal hard-token loss gamma %.1f (cand 136)" % focal_gamma if focal_gamma else "") + ("; ACT per-token compute max-steps %d ponder %.3f (cand 137)" % (act_max_steps, act_ponder) if act_max_steps else "") + ("; lattice iters=2/token" if lattice_iter2 else "") + ("; product-key memory branch" if pkm else "") + ("; lattice readout supervision aux CE (coef %.2f)" % lattice_headread_sup_coef if lattice_headread_sup else "") + ("; dynamic copy channel W=%d (cand 133)" % copy_channel if copy_channel else "") + ("; bigram-conditioned input embeddings (cand 140)" if bigram_embed else "") + ("; gated residual, alpha per trunk block init 0 (cand 160)" if gated_residual and not gated_residual_frozen1 and not gated_residual_leaky else "") + ("; gated residual frozen at alpha=1 (cand 160 ablation)" if gated_residual_frozen1 else "") + ("; gated residual LEAKY control (cand 160)" if gated_residual_leaky else "") + ("; hybrid Mamba-3 SSM + SWA trunk, state N=%d, MIMO R=%d, SWA window %d (cand 141)" % (mamba3_state, mamba3_mimo, swa_window) if mamba3_hybrid else "") + ("; SSM-only ablation" if mamba3_ssm_only else "") + ("; SWA-only ablation" if mamba3_swa_only else "") + ("; LEAKY control" if mamba3_leaky else "") + ("; dilated causal-conv trunk, %d layers, width %d, dilations %s, RF %d (cand 182)" % (conv_layers, conv_width, list(conv_dilations) if conv_dilations is not None else None, 1 + 2 * sum(conv_dilations) if conv_dilations is not None else 0) if conv_trunk else "") + ("; LEAKY control (filter conv peeks one position ahead)" if conv_leaky else "") + ("; mLSTM mixer, heads %d, conv %d (cand 143)" % (mlstm_heads, mlstm_conv) if mixer_mlstm else "") + ("; vector-state ablation" if mlstm_vector else "") + ("; sigmoid-gate diagnostic" if mlstm_sigmoid else "") + ("; Muon arm" if mlstm_muon else "") + ("; Muon optimiser on the comp101 baseline (cand 147)"
               + (f" scope {muon_scope} (cand 154)"
                  if muon_scope != "all" else "")
               if optim == "muon" else "") + ("; LEAKY control" if mlstm_leaky else "") + ("; LaCT chunkwise TTT, chunk %d (cand 148)" % lact_chunk if ttt_lact else "") + ("; chunkwise-Adam ablation" if lact_adam else "") + ("; linear-reduction diagnostic" if lact_linear else "") + ("; LEAKY control" if lact_leaky else "") + ("; HGRN2 mixer, heads %d, expansion %d, conv %d, lower bounds 0.0/0.9 (cand 145)" % (hgrn2_heads, hgrn2_expansion, hgrn2_conv) if mixer_hgrn2 else "") + ("; flat-hierarchy ablation (lb 0.5/0.5)" if hgrn2_flat else "") + ("; vector-expansion diagnostic (expansion 1)" if hgrn2_vector else "") + ("; LEAKY control" if hgrn2_leaky else "") + ("; hyper-connections, n=%d parallel residual streams (cand 146)" % hyperconn_n if hyperconn_n else "") + ("; mHC manifold constraints (cand 152: sigmoid pre, 2*sigmoid post, Sinkhorn doubly-stochastic res)" if hyperconn_mhc else "") + ("; mHC H^res=identity ablation (cand 152)" if hyperconn_mhc_identity else "") + ("; dynamic H-tilde hyper-connections, per-token mixing (cand 157)" if hyperconn_dynamic and not hyperconn_dynamic_frozen else "") + ("; dynamic H-tilde frozen at init, H-tilde = I (cand 157 kill-ablation)" if hyperconn_dynamic_frozen else "") + ("; LEAKY control (read shifted one position into the future)" if hyperconn_leaky else "") + ("; looped transformer, L=%d R=%d window %d shared=%s (cand 144)" % (looped_layers, looped_R, looped_window, looped_shared) if looped_R > 0 else "") + ("; unshared-loop ablation" if looped_R > 0 and not looped_shared else "") + ("; LEAKY control" if looped_leaky else ""),
        "params": total_params,
        "params_active": total_params - unused,
        "params_unused_rcopy_counter_parity": unused,
        "resumed_from": resumed_from,
        "stop_after": stop_after,
        "steps_executed": len(losses),  # steps run in THIS call
        "final_train_loss": (float(sum(losses[-50:]) / len(losses[-50:]))
                             if losses else float("nan")),
        "eval_loss": val_loss,
        "heldout_accuracy": val_acc,
        "val_perplexity": float(math.exp(val_loss)),
        "test_eval_loss": test_loss,
        "test_perplexity": float(math.exp(test_loss)),
        "test_accuracy": test_acc,
        "ablation_stack_val_perplexity": float(math.exp(ab_loss)),
        "ablation_stack_val_accuracy": ab_acc,
        "ablation_griffin_val_perplexity": (
            float(math.exp(griffin_ab_loss))
            if griffin_ab_loss is not None else None),
        # Candidate 127/129 filler tokens (None when fillers are off,
        # so old result files keep their shape exactly).
        "filler_tokens": filler_tokens,
        "filler_k": filler_cfg[0] if filler_cfg is not None else None,
        "filler_m": filler_cfg[1] if filler_cfg is not None else None,
        "filler_id": filler_cfg[2] if filler_cfg is not None else None,
        "filler_params": d if filler_cfg is not None else 0,
        "filler_ext_seq_len": (
            filler_layout(seq_len, filler_cfg[0], filler_cfg[1])[0]
            if filler_cfg is not None else None),
        "filler_bottleneck": (
            int(filler_bottleneck)
            if filler_cfg is not None and filler_bottleneck else None),
        "filler_attn_mass": diag.get("filler_attn_mass"),
        "filler_attn_mass_chance": diag.get("filler_attn_mass_chance"),
        "filler_attn_mass_vs_chance": (
            (diag.get("filler_attn_mass")
             - diag.get("filler_attn_mass_chance"))
            if diag.get("filler_attn_mass") is not None else None),
        "filler_grad_norm_step0": filler_grad_norm,
        "zero_filler_val_perplexity": (
            float(math.exp(zero_filler_ab_loss))
            if zero_filler_ab_loss is not None else None),
        "zero_filler_ablation_gap": (
            (float(math.exp(zero_filler_ab_loss))
             - float(math.exp(val_loss)))
            if zero_filler_ab_loss is not None else None),
        "stack_diag_val": diag,
        "lm_corpus": LM_CORPUS[lm_data],
        "lm_vocab": lm.vocab,
        "lm_train_chars": lm.train_chars,
        "lm_val_chars": lm.val_chars,
        "seconds": round(time.time() - t0, 1),
        "device": str(dev),
        "device_name": (torch.cuda.get_device_name(0)
                        if dev.type == "cuda" else "cpu"),
        "cuda_available": torch.cuda.is_available(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "amp": amp or "none",
        "torch_version": torch.__version__,
    }
    if optim == "muon":
        trunk, mech, rest = _split_muon_params(model, scope=muon_scope)
        result["muon_scope"] = muon_scope
        result["muon_trunk_params"] = sum(p.numel() for p in trunk)
        result["muon_mech_params"] = sum(p.numel() for p in mech)
        result["adamw_params"] = sum(p.numel() for p in rest)
        result["muon_trunk_n"] = len(trunk)
        result["muon_mech_n"] = len(mech)
        result["adamw_n"] = len(rest)
        # Candidate 147 diagnostics: mean NS residual at the last
        # step across both Muon groups (should be < 1e-2 — the
        # implementation is orthogonalising), and the step-0
        # Muon-vs-AdamW update-norm ratio on the same matrix
        # params (combined over both groups; should be in a sane
        # range, not 10x off — ~0.25-0.5 expected at muon_lr
        # 0.02 / adamw_lr 5e-3, see the Muon docstring).
        # Candidate 154: scope hnet-global has no mechanism
        # optimiser (muon_opt_mech is None) — skip it here.
        _muon_opts = [o for o in (muon_opt_trunk, muon_opt_mech)
                      if o is not None]
        _res = [o.last_ns_residual for o in _muon_opts
                if o.last_ns_residual is not None]
        result["last_muon_ns_residual"] = (
            sum(_res) / len(_res)) if _res else None
        _m_sq = sum((o.first_muon_update_norm_sq or 0.0) for o in
                    _muon_opts)
        _a_sq = sum((o.first_adamw_update_norm_sq or 0.0) for o in
                    _muon_opts)
        result["last_muon_update_norm_ratio"] = (
            (_m_sq / _a_sq) ** 0.5 if _a_sq else None)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if result_name:
        path = RESULTS / result_name
    else:
        suffix = ""
        if d != 64:
            suffix += f"-d{d}"
        if steps != DEFAULT_STEPS["charlm"]:
            suffix += f"-s{steps}"
        if seed != 0:
            suffix += f"-seed{seed}"
        if lm_data in LM_SUFFIX:
            suffix += LM_SUFFIX[lm_data]
        if amp:
            suffix += f"-amp{amp}"
        if optim == "muon":
            suffix += "-muon"
        if causal_ttt:
            suffix += "-causal"
        if warmup_steps:
            suffix += f"-warmup{warmup_steps}"
        if init_std is not None:
            suffix += f"-init{init_std}"
        if tie_head:
            suffix += "-tied"
        if max_depth != 32:
            suffix += f"-depth{max_depth}"
        if push_dim != 16:
            suffix += f"-push{push_dim}"
        if pop_bias:
            suffix += f"-popbias{pop_bias}"
        if ttt_deltanet:
            suffix += "-deltanet"
        if ttt_gdn2:
            suffix += "-gdn2"
        if ttt_march:
            suffix += "-march"
        if ttt_focus:
            suffix += "-focus"
        if ttt_hyperloop:
            suffix += "-hyperloop"
        if ttt_longhorn:
            suffix += "-longhorn"
        if ttt_toaster:
            suffix += "-toaster"
        if ttt_deltattt:
            suffix += "-deltattt"
        if ttt_deltattt_mc:
            suffix += "-mc"
        if ttt_xlstm:
            suffix += "-xlstm"
        if ttt_xlstm71:
            suffix += "-xlstm71"
        if ttt_adaptlr:
            suffix += "-adaptlr"
        if ttt_twotime:
            suffix += "-twotime"
        if ttt_ntp:
            suffix += "-ntp"
        if ttt_decay:
            suffix += "-decay"
        if ttt_mheads:
            suffix += "-mheads"
        if ttt_surgate:
            suffix += "-surgate"
        if griffin:
            suffix += "-griffin"
        if moe:
            suffix += "-moe"
        if moe_experts > 1:
            suffix += f"-moeec{moe_experts}"
            if moe_experts_leaky:
                suffix += "-leaky"
        if state_reset:
            suffix += "-reset"
            if state_reset_leaky:
                suffix += "-leaky"
        if seq_len != 128:
            suffix += f"-seq{seq_len}"
        path = RESULTS / f"torch-{model_name}-charlm{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lm-data", choices=["tiny", "wikitext2", "wikitext103", "code"],
                    default="wikitext2")
    ap.add_argument("--seq-len", type=int, default=128,
                    help="charlm sequence length (default 128 = the old"
                         " path exactly; rung 1, Nov 23 2026, uses 512)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", choices=["fp16", "bf16"], default=None,
                    help="experiment only: autocast training forward;"
                         " eval stays full precision; default none")
    ap.add_argument("--scale-mechanisms", action="store_true",
                    help="candidate 99: dk=dv=max(32,d//4), controller"
                         " hidden max(32,d//4), push_dim=max(16,d//8);"
                         " off = 85 exactly")
    ap.add_argument("--lattice", action="store_true",
                    help="candidate 101: per-block lattice streams;"
                         " off = 85 exactly")
    ap.add_argument("--causal-ttt", action="store_true",
                    help="Matrix 31 leak fix: TTT reads the fast"
                         " weight before the within-chunk update;"
                         " off = the old (leaky) behavior exactly")
    ap.add_argument("--ttt-deltanet", action="store_true",
                    help="Matrix 31 go-big: swap the TTT fast-weight"
                         " layer for Gated DeltaNet (DeltaLayer) —"
                         " per-token gated delta-rule updates, causal"
                         " by construction, so --causal-ttt is a"
                         " no-op on this path; off = the TTT layer"
                         " exactly")
    ap.add_argument("--ttt-gdn2", action="store_true",
                    help="GDN-2 proof test (Nov 23 2026): swap the"
                         " TTT fast-weight layer for Gated DeltaNet-2"
                         " (GDN2Layer) — DeltaNet with decoupled"
                         " erase/write gates; causal by construction,"
                         " so --causal-ttt is a no-op on this path;"
                         " mutually exclusive with --ttt-deltanet;"
                         " off = the TTT layer exactly")
    ap.add_argument("--ttt-march", action="store_true",
                    help="MARCH proof test (Nov 23 2026): swap the"
                         " TTT fast-weight layer for MarchLayer"
                         " (DeltaLayer + growing state-anchor bank,"
                         " anchor_interval=32 at seq 128) — causal"
                         " by construction, so --causal-ttt is a"
                         " no-op on this path; mutually exclusive"
                         " with --ttt-deltanet and --ttt-gdn2;"
                         " off = the TTT layer exactly")
    ap.add_argument("--ttt-focus", action="store_true",
                    help="Focus proof test (Nov 24 2026): swap the"
                         " TTT fast-weight layer for FocusLayer"
                         " (adaptive 2nd-order IIR filters + local"
                         " attention + MEGA gates, Lutati et al."
                         " arXiv:2305.14952) — causal by"
                         " construction, so --causal-ttt is a no-op"
                         " on this path; mutually exclusive with"
                         " --ttt-deltanet, --ttt-gdn2 and"
                         " --ttt-march; off = the TTT layer exactly")
    ap.add_argument("--ttt-hyperloop", action="store_true",
                    help="Hyperloop proof test (Nov 24 2026): swap"
                         " the TTT fast-weight layer for"
                         " HyperloopLayer (DeltaLayer looped 2x"
                         " weight-tied + 2-stream hyper-connections,"
                         " Zeitoun et al. arXiv:2604.21254) — causal"
                         " by construction, so --causal-ttt is a"
                         " no-op on this path; mutually exclusive"
                         " with --ttt-deltanet, --ttt-gdn2,"
                         " --ttt-march and --ttt-focus; off = the"
                         " TTT layer exactly")
    ap.add_argument("--ttt-longhorn", action="store_true",
                    help="Longhorn proof test (Nov 25 2026): swap"
                         " the TTT fast-weight layer for"
                         " LonghornLayer (closed-form online"
                         " associative recall, Liu et al."
                         " arXiv:2407.14207) — no gradient step,"
                         " unlike DeltaNet's delta rule; causal by"
                         " construction, so --causal-ttt is a no-op"
                         " on this path; mutually exclusive with"
                         " --ttt-deltanet, --ttt-gdn2, --ttt-march,"
                         " --ttt-focus and --ttt-hyperloop; off ="
                         " the TTT layer exactly")
    ap.add_argument("--ttt-toaster", action="store_true",
                    help="Toaster proof test (Nov 25 2026): swap"
                         " the TTT fast-weight layer for"
                         " ToasterLayer (2-layer MLP fast weight,"
                         " Li et al. arXiv:2611.23648) — two linear"
                         " memories with a GELU between them, one"
                         " analytic gradient step per chunk; causal"
                         " by construction (read-before-update), so"
                         " --causal-ttt is a no-op on this path;"
                         " mutually exclusive with --ttt-deltanet,"
                         " --ttt-gdn2, --ttt-march, --ttt-focus,"
                         " --ttt-hyperloop and --ttt-longhorn; off"
                         " = the TTT layer exactly")
    ap.add_argument("--ttt-deltattt", action="store_true",
                    help="DeltaTTT proof test (Nov 28 2026): swap"
                         " the TTT fast-weight layer for"
                         " DeltaTTTLayer (2-layer MLP fast weight,"
                         " Li et al. arXiv:2610.08553) — the"
                         " layerwise delta-rule retry of Toaster:"
                         " per-token delta-rule updates with decay"
                         " instead of one joint gradient step per"
                         " chunk, SiLU, unit-norm keys; causal by"
                         " construction (read-before-update), so"
                         " --causal-ttt is a no-op on this path;"
                         " mutually exclusive with --ttt-deltanet,"
                         " --ttt-gdn2, --ttt-march, --ttt-focus,"
                         " --ttt-hyperloop, --ttt-longhorn and"
                         " --ttt-toaster; off = the TTT layer"
                         " exactly")
    ap.add_argument("--ttt-deltattt-mc", action="store_true",
                    help="Memory Caching on the DeltaTTT layer"
                         " (Nov 28 2026, Behrouz et al."
                         " arXiv:2602.24281): cache segment-final"
                         " fast-weight snapshots at chunk"
                         " boundaries and read them back through a"
                         " learned gate; requires --ttt-deltattt")
    ap.add_argument("--ttt-deltastack", action="store_true",
                    help="DeltaStack proof test (Nov 28 2026): swap"
                         " the TTT fast-weight layer for"
                         " DeltaStackLayer (Nguyen et al. ICML"
                         " 2026, arXiv:2606.21803) — the DeltaNet"
                         " delta rule with a differentiable stack"
                         " fused into it: a stack memory J with a"
                         " moving pointer, push/pop as delta-rule"
                         " updates, and the stack read biasing the"
                         " associative update so the fast weight"
                         " learns the residual v_t - v_read_{t-1};"
                         " causal by construction (the update at t"
                         " uses only v_read_{t-1}), so"
                         " --causal-ttt is a no-op on this path;"
                         " mutually exclusive with --ttt-deltanet,"
                         " --ttt-gdn2, --ttt-march, --ttt-focus,"
                         " --ttt-hyperloop, --ttt-longhorn,"
                         " --ttt-toaster and --ttt-deltattt; off ="
                         " the TTT layer exactly")
    ap.add_argument("--ttt-deltastack-s", type=int, default=16,
                    help="DeltaStack stack capacity s (default 16,"
                         " the paper's better 340M config)")
    ap.add_argument("--ttt-proteus", action="store_true",
                    help="Proteus incremental memory activation"
                         " (Nov 28 2026, Bayat et al."
                         " arXiv:2608.16844): unlock the base TTT"
                         " fast weight's key-axis rows in E=16"
                         " blocks, one block every max(1, T//E)"
                         " tokens, gating both the read and the"
                         " gradient update; zero params, no learned"
                         " gate; cannot combine with a TTT swap or"
                         " --ttt-mheads")
    ap.add_argument("--ttt-proteus-e", type=int, default=16,
                    help="Proteus block count E (default 16, the"
                         " paper's default; dk must be divisible"
                         " by E)")
    ap.add_argument("--ttt-miras", action="store_true",
                    help="MIRAS Huber inner loss (Nov 28 2026,"
                         " Yaad, Behrouz et al."
                         " arXiv:2504.13173 eq 26): swap the base"
                         " TTT fast weight's inner regression loss"
                         " from L2 to Huber — per token, if"
                         " ||resid||_2 <= delta the gradient is"
                         " the usual L2 gradient, else the error"
                         " is replaced by delta * sign(resid), so"
                         " outlier tokens' updates are clipped;"
                         " zero params, delta is a fixed scalar;"
                         " cannot combine with a TTT swap or"
                         " --ttt-mheads")
    ap.add_argument("--ttt-miras-delta", type=float, default=2.0,
                    help="MIRAS Huber threshold delta (default"
                         " 2.0, on the per-token error-norm scale;"
                         " recon ~0.15-0.5 implies ||resid||"
                         " ~2-3)")
    ap.add_argument("--ttt-ttcd", action="store_true",
                    help="TTCD teacher-student fast weight (Nov 28"
                         " 2026, Wang et al. arXiv:2608.01672): a"
                         " slow teacher fast weight Wt supervises"
                         " the student W through a distillation"
                         " term on the inner loss — the student"
                         " update is grad_recon + lambda *"
                         " grad_distill, where grad_distill"
                         " matches the teacher's read K Wt on the"
                         " current chunk's keys, and Wt is updated"
                         " by the standard reconstruction gradient"
                         " at teacher_lr_ratio * lr, so it retains"
                         " old key-value pairs longer; zero learned"
                         " params (Wt is a runtime buffer); cannot"
                         " combine with a TTT swap, --ttt-mheads,"
                         " --ttt-miras or --ttt-proteus")
    ap.add_argument("--ttt-ttcd-teacher-lr-ratio", type=float,
                    default=0.5,
                    help="TTCD teacher learning-rate ratio"
                         " (default 0.5: the teacher moves at half"
                         " the student's rate, so it retains old"
                         " information longer)")
    ap.add_argument("--ttt-ttcd-lambda", type=float, default=1.0,
                    help="TTCD distillation weight lambda (default"
                         " 1.0: distillation and reconstruction are"
                         " on the same scale)")
    ap.add_argument("--ttt-uttt", action="store_true",
                    help="uTTT-Dense (candidate 107, Nov 28 2026):"
                         " one fast-weight memory shared across all"
                         " layers (Cai et al., arXiv:2610.05484) —"
                         " a TTT site after every block, each"
                         " reading the union of the sites' fast"
                         " weights. Requires --causal-ttt; plain"
                         " base TTT only.")
    ap.add_argument("--ttt-select", action="store_true",
                    help="Select-TTT (candidate 108, Nov 28 2026):"
                         " surprise-weighted fast-weight writes"
                         " (Wu et al., arXiv:2610.36794) — each"
                         " token's write is weighted by its"
                         " reconstruction surprise relative to"
                         " its chunk's median. Zero params; base"
                         " TTT only.")
    ap.add_argument("--ttt-deltaproduct", action="store_true",
                    help="DeltaProduct (candidate 109, Nov 28"
                         " 2026): n_h GD steps per token on the"
                         " fast weight (Siems et al.,"
                         " arXiv:2502.10297) instead of one chunk"
                         " step. Zero params; base TTT only.")
    ap.add_argument("--ttt-deltaproduct-k", type=int, default=2,
                    help="DeltaProduct steps per token (default"
                         " 2)")
    ap.add_argument("--ttt-integral", action="store_true",
                    help="Integral DeltaNet (candidate 110, Nov 28"
                         " 2026): adaptively read the slow"
                         " consolidation state alongside the fast"
                         " weight (Oh et al., arXiv:2611.32063)."
                         " 65 params; base TTT only.")
    ap.add_argument("--ttt-swgdn", action="store_true",
                    help="SWGDN (candidate 111, Nov 28 2026):"
                         " sliding-window attention over the"
                         " projected q/k/v before the delta-rule"
                         " updates (Song & Chen,"
                         " arXiv:2611.33257). Zero params; base"
                         " TTT only.")
    ap.add_argument("--ttt-swgdn-window", type=int, default=4,
                    help="SWGDN sliding-window size (default 4,"
                         " matching GDN's short-conv kernel)")
    ap.add_argument("--ttt-muir", action="store_true",
                    help="Muir (candidate 112, Nov 28 2026):"
                         " matched-filter readout of the fast"
                         " weight — saturating row reweighting so"
                         " large-norm rows cannot dominate the"
                         " read (arXiv:2611.08376). Zero params;"
                         " base TTT only.")
    ap.add_argument("--ttt-kra", action="store_true",
                    help="KRA (candidate 113, Nov 28 2026):"
                         " proximal ridge solve as the chunk"
                         " update instead of one gradient step"
                         " (arXiv:2611.23896). Zero params; base"
                         " TTT only.")
    ap.add_argument("--ttt-kra-lambda", type=float, default=16.0,
                    help="KRA ridge prior weight (default 16.0,"
                         " the chunk size)")
    ap.add_argument("--ttt-origin", action="store_true",
                    help="Origin anchor (candidate 114, Nov 28"
                         " 2026): second fast weight updated on"
                         " the first chunk only, frozen thereafter,"
                         " read summed with W through learned"
                         " scalar gates (arXiv:2611.18974). Two"
                         " scalar params; base TTT only.")
    ap.add_argument("--ttt-e2mom", action="store_true",
                    help="E2-TTT momentum (candidate 115, Nov 28"
                         " 2026): token-wise chunk update with a"
                         " momentum buffer carried across chunks"
                         " (arXiv:2608.21308). Zero params; base"
                         " TTT only.")
    ap.add_argument("--ttt-xlstm", action="store_true",
                    help="xLSTM proof test (Nov 26 2026): swap"
                         " the TTT fast-weight layer for"
                         " XLSTMLayer (mLSTM cell, Beck et al."
                         " arXiv:2405.04517) — a DH x DH matrix"
                         " memory per head with a covariance"
                         " (outer-product) update, exponential"
                         " input gating with a log-space"
                         " stabilizer, and a normalizer state;"
                         " causal by construction (strictly"
                         " per-token recurrence), so --causal-ttt"
                         " is a no-op on this path; mutually"
                         " exclusive with --ttt-deltanet,"
                         " --ttt-gdn2, --ttt-march, --ttt-focus,"
                         " --ttt-hyperloop, --ttt-longhorn and"
                         " --ttt-toaster; off = the TTT layer"
                         " exactly")
    ap.add_argument("--ttt-xlstm-7-1", dest="ttt_xlstm71",
                    action="store_true",
                    help="xLSTM[7:1] full stack (Nov 26 2026): swap"
                         " the TTT fast-weight layer for"
                         " XLSTM71Layer (Beck et al."
                         " arXiv:2405.04517) — 7 mLSTM blocks per"
                         " 1 sLSTM block (sLSTM 2nd, official"
                         " slstm_at=[1]), each in its own pre-norm"
                         " residual. Adds the sLSTM state-tracking"
                         " half (scalar cell + recurrent memory"
                         " mixing) the mLSTM-only version skipped;"
                         " causal by construction (strictly"
                         " per-token recurrence), so --causal-ttt"
                         " is a no-op on this path; mutually"
                         " exclusive with --ttt-deltanet,"
                         " --ttt-gdn2, --ttt-march, --ttt-focus,"
                         " --ttt-hyperloop, --ttt-longhorn,"
                         " --ttt-toaster, --ttt-sleep and"
                         " --ttt-xlstm; off = the TTT layer"
                         " exactly. Note: ~+23%% params over comp101"
                         " at d=64 (7 mLSTM + 1 sLSTM + inner norms)")
    ap.add_argument("--ttt-adaptlr", action="store_true",
                    help="CPU-screen variant (Nov 25 2026): learned"
                         " per-chunk multiplier on the TTT inner LR"
                         " from the chunk-mean input (0.5 + sigmoid,"
                         " zero-init so it starts at 1.0); a flag on"
                         " the base TTT layer, not a swap — combines"
                         " with --lattice / --causal-ttt and the"
                         " other cpu-screen flags, exclusive with"
                         " the TTT swaps")
    ap.add_argument("--ttt-twotime", action="store_true",
                    help="CPU-screen variant (Nov 25 2026): second"
                         " fast weight updated only every 4th chunk"
                         " and read summed with the fast one"
                         " (multi-timescale memory); a flag on the"
                         " base TTT layer — same combination rules"
                         " as --ttt-adaptlr")
    ap.add_argument("--ttt-ntp", action="store_true",
                    help="CPU-screen variant (Nov 25 2026): TTT"
                         " inner loss predicts the NEXT position's"
                         " value instead of reconstructing the"
                         " current one (TTT-NTP, Ouyang et al."
                         " arXiv:2606.21803); last pair of each"
                         " chunk dropped so no cross-chunk target;"
                         " use only with --causal-ttt — a flag on"
                         " the base TTT layer, same combination"
                         " rules as --ttt-adaptlr")
    ap.add_argument("--ttt-decay", action="store_true",
                    help="CPU-screen batch 3 (Nov 25 2026): learned"
                         " per-chunk forget/decay on the TTT fast"
                         " weight (W <- lam * W before the update,"
                         " lam = clamp(0.5 + sigmoid, max=1.0),"
                         " zero-init so lam starts at 1.0); the"
                         " retention axis — E2-TTT (Zhong et al."
                         " arXiv:2608.21308) shows decay dynamics"
                         " are what the exact kernel reproduces;"
                         " a flag on the base TTT layer, same"
                         " combination rules as --ttt-adaptlr")
    ap.add_argument("--ttt-mheads", action="store_true",
                    help="CPU-screen batch 3 (Nov 25 2026): split"
                         " the TTT fast weight into H=2 independent"
                         " heads (dk/2 x dv each), reads averaged;"
                         " same total fast-weight params as base;"
                         " runs its own chunk loop, so exclusive"
                         " with the other base-TTT flags")
    ap.add_argument("--ttt-surgate", action="store_true",
                    help="CPU-screen batch 3 (Nov 25 2026): second"
                         " fast weight updated ONLY on"
                         " high-surprisal tokens (inner recon"
                         " residual above the chunk median), read"
                         " summed with the fast one; the"
                         " surprisal-gated memory idea from SR-TTT"
                         " (arXiv:2603.06642 — headline retracted"
                         " for a leak, this is a clean causal"
                         " re-test of the mechanism); a flag on the"
                         " base TTT layer, same combination rules"
                         " as --ttt-adaptlr")
    ap.add_argument("--ttt-twolevel", type=int, default=0,
                    help="Candidate 132 (Dec 2 2026): two-level"
                         " fast-weight memory — a second delta-rule"
                         " state updated once per C tokens from a"
                         " learned-pooled chunk summary (mean-pool"
                         " + Linear key/value), read every token"
                         " alongside the fast state through its own"
                         " output projection and a learned scalar"
                         " gate (init 0); C is the chunk size (8"
                         " in the screen); 0 = old behaviour"
                         " exactly; a flag on the base TTT layer,"
                         " same combination rules as --ttt-adaptlr")
    ap.add_argument("--ttt-twolevel-nogate", action="store_true",
                    help="Candidate 132 ablation (Dec 2 2026): same"
                         " build as --ttt-twolevel but the slow"
                         " read is forced to zero (gate treated as"
                         " 0); needs --ttt-twolevel; same"
                         " parameter count")
    ap.add_argument("--ttt-sleep", action="store_true",
                    help="CPU-screen batch 2 (Nov 25 2026): swap the"
                         " TTT fast-weight layer for SleepReplayLayer"
                         " (wake + sleep consolidation — two extra"
                         " gradient steps replaying each block's"
                         " (k, v) pairs into the slow state); causal"
                         " when --causal-ttt is passed, so the sleep"
                         " phase only ever touches past chunks;"
                         " mutually exclusive with the other TTT"
                         " swaps; off = the TTT layer exactly")
    ap.add_argument("--mix-hyena", action="store_true",
                    help="CPU-screen batch 6 (Nov 26 2026): swap the"
                         " TTT fast-weight layer for HyenaLayer"
                         " (implicitly-parameterized long convolution"
                         " + data-controlled gating, Poli et al."
                         " arXiv:2302.10866) — a convolutional"
                         " sequence mixer, genuinely outside the"
                         " lattice/TTR/stack family; causal by"
                         " construction (lower-triangular Toeplitz"
                         " convolution, filter a function of lag"
                         " only); mutually exclusive with the other"
                         " TTT swaps and with --mix-gmlp /"
                         " --mix-s4d; off = the TTT layer exactly")
    ap.add_argument("--mix-gmlp", action="store_true",
                    help="CPU-screen batch 6 (Nov 26 2026): swap the"
                         " TTT fast-weight layer for GMLPLayer"
                         " (causal Spatial Gating Unit, Liu et al."
                         " arXiv:2105.08050) — token mixing via a"
                         " learned lower-triangular spatial"
                         " projection + multiplicative gating, no"
                         " attention / recurrence / convolution;"
                         " causal by construction (W is masked to"
                         " lower-triangular); mutually exclusive"
                         " with the other TTT swaps and with"
                         " --mix-hyena / --mix-s4d; off = the TTT"
                         " layer exactly")
    ap.add_argument("--mix-s4d", action="store_true",
                    help="CPU-screen batch 6 (Nov 26 2026): swap the"
                         " TTT fast-weight layer for S4DLayer"
                         " (diagonal structured SSM with HiPPO-LegS"
                         " init, Gu et al. arXiv:2111.00396 /"
                         " arXiv:2202.09729) — a trained diagonal"
                         " state-space mixer with a per-channel bank"
                         " of HiPPO timescales, distinct from the"
                         " batch-5 LRU (free decay as the lattice"
                         " rule) and the batch-4 msmem (fixed"
                         " untrained EMA bank); causal by"
                         " construction (per-token recurrence over"
                         " past only); mutually exclusive with the"
                         " other TTT swaps and with --mix-hyena /"
                         " --mix-gmlp; off = the TTT layer exactly")
    ap.add_argument("--mix-mira", action="store_true",
                    help="Candidate 119 (Dec 1 2026): swap the TTT"
                         " fast-weight layer for MiraLayer (MIRA-"
                         " style resonant-pole complex IIR, Luo et"
                         " al. arXiv:2611.09412) — static learned"
                         " complex-conjugate pole pairs in cascaded"
                         " 2nd-order lattice-ladder sections, state"
                         " never reset mid-sequence; causal by"
                         " construction (per-token recurrence over"
                         " past only); mutually exclusive with the"
                         " other TTT swaps and with --mix-hyena /"
                         " --mix-gmlp / --mix-s4d; off = the TTT"
                         " layer exactly")
    ap.add_argument("--mix-mira-real", action="store_true",
                    help="Candidate 119 ablation (Dec 1 2026): same"
                         " build as --mix-mira but the pole angles"
                         " are clamped to 0, so every pole sits on"
                         " the real axis — the real-pole ablation"
                         " the candidate's falsifier requires;"
                         " implies --mix-mira; same parameter count")
    ap.add_argument("--mixer-hyena", action="store_true",
                    help="Candidate 131 (Dec 2 2026): replace the"
                         " TwoHop read mixer in BOTH recall blocks"
                         " with a HyenaOperator (long implicit"
                         " convolution + data-controlled gating,"
                         " Poli et al. arXiv:2302.10866) — the"
                         " lattice, the TTT state and the perblock"
                         " readout are untouched, so the screen"
                         " isolates the mixer; causal by"
                         " construction (filter a function of lag"
                         " only, lower-triangular Toeplitz"
                         " convolution, per-token gate); cannot combine"
                         " with any TTT swap; off = the TwoHop"
                         " mixer exactly")
    ap.add_argument("--mixer-hyena-nogate", action="store_true",
                    help="Candidate 131 gating ablation (Dec 2"
                         " 2026): same build as --mixer-hyena but"
                         " the data-controlled gate is replaced by"
                         " a constant (convolution only); implies"
                         " --mixer-hyena; same parameter count")
    ap.add_argument("--mixer-hyena-shortk", action="store_true",
                    help="Candidate 131 short-kernel ablation (Dec"
                         " 2 2026): same build as --mixer-hyena but"
                         " the long filter is truncated to lag <="
                         " 8 (a local convolution); implies"
                         " --mixer-hyena; same parameter count")
    ap.add_argument("--mixer-mlstm", action="store_true",
                    help="Candidate 143 (Dec 3 2026): replace the"
                         " TwoHop read mixer in BOTH recall blocks"
                         " with an MLSTMMixer (mLSTM matrix memory"
                         " + causal conv-4, Beck et al."
                         " arXiv:2405.04517) — the lattice, the TTT"
                         " state and the perblock readout are"
                         " untouched, so the screen isolates the"
                         " mixer; causal by construction (the"
                         " recurrence is strictly sequential and"
                         " the conv is an explicit lower-triangular"
                         " Toeplitz multiply); cannot combine with"
                         " any TTT swap; off = the TwoHop mixer"
                         " exactly")
    ap.add_argument("--mlstm-heads", type=int, default=4,
                    help="Candidate 143: mLSTM heads (default 4;"
                         " head_dim = d / heads, 16 at d=64)")
    ap.add_argument("--mlstm-conv", type=int, default=4,
                    help="Candidate 143: causal conv kernel before"
                         " the mLSTM input (default 4)")
    ap.add_argument("--mlstm-vector", action="store_true",
                    help="Candidate 143 matrix-vs-vector ablation:"
                         " same build as --mixer-mlstm but the"
                         " matrix state is replaced by a vector"
                         " state (the diagonal of the matrix"
                         " update — a gated linear RNN with the"
                         " same gates); implies --mixer-mlstm; same"
                         " parameter count")
    ap.add_argument("--mlstm-sigmoid", action="store_true",
                    help="Candidate 143 gate diagnostic: same build"
                         " as --mixer-mlstm but the exponential"
                         " gates are replaced by sigmoid gates;"
                         " implies --mixer-mlstm; same parameter"
                         " count")
    ap.add_argument("--mlstm-muon", action="store_true",
                    help="Candidate 143 Muon arm: Muon for the"
                         " matrix-shaped parameters (the candidate-"
                         " 100 recipe — implies --optim muon; the"
                         " mLSTM projections land in the Muon"
                         " mechanism group); AdamW for the rest;"
                         " default off for the primary screen")
    ap.add_argument("--mlstm-leaky", action="store_true",
                    help="Candidate 143 Stage 1 control: the causal"
                         " conv reads x_{t+1} — must FAIL the leak"
                         " gate (proves the gate sees a conv-path"
                         " leak). Needs --mixer-mlstm")
    ap.add_argument("--mlstm-ns5", action="store_true",
                    help="Candidate 153 (Dec 3 2026) NS5 scaffold:"
                         " at read time the matrix state C_t is"
                         " replaced by its Newton-Schulz"
                         " orthogonalized version (5 iterations,"
                         " trained through, no detach) before the"
                         " read; the write still updates the raw"
                         " C_t. Implies --mixer-mlstm; adds no"
                         " parameters. On for the whole run unless"
                         " --mlstm-ns5-anneal is given")
    ap.add_argument("--mlstm-ns5-anneal", type=int, default=None,
                    help="Candidate 153 annealed scaffold: the NS5"
                         " read is on until this training step,"
                         " then the raw read (default 100 in the"
                         " spec — pass it explicitly; implies"
                         " --mlstm-ns5)")
    ap.add_argument("--mlstm-ns5-evalonly", action="store_true",
                    help="Candidate 153 inference-only diagnostic:"
                         " the NS5 read is on at eval only (the"
                         " model is trained without the scaffold);"
                         " implies --mixer-mlstm")
    ap.add_argument("--ttt-lact", action="store_true",
                    help="Candidate 148 (Dec 3 2026): replace the"
                         " TTT fast-weight layer with a LaCT"
                         " chunkwise test-time-training layer — a"
                         " per-head bias-free SwiGLU fast-weight"
                         " MLP (16->64->16 at d=64), one Muon +"
                         " L2Norm update per chunk on the"
                         " surprise-weighted associative loss"
                         " (Zhang et al. arXiv:2505.23884). Causal"
                         " by construction (read-before-update);"
                         " --causal-ttt is a no-op on this path;"
                         " off = the base TTT layer exactly")
    ap.add_argument("--lact-chunk", type=int, default=256,
                    help="Candidate 148: tokens per LaCT chunk"
                         " (default 256 — the spec's screen chunk;"
                         " at seq-64 the fast weights are never"
                         " updated within a leg, so Screen A tests"
                         " the fixed memory; Screen B needs a"
                         " chunk smaller than the sequence)")
    ap.add_argument("--lact-adam", action="store_true",
                    help="Candidate 148 chunkwise-Adam ablation:"
                         " same build as --ttt-lact but the Muon +"
                         " L2Norm update is replaced by an Adam"
                         " update (same chunking, same SwiGLU fast"
                         " weights, same surprise gate); implies"
                         " --ttt-lact; same parameter count")
    ap.add_argument("--lact-linear", action="store_true",
                    help="Candidate 148 linear-attention reduction"
                         " diagnostic: same build as --ttt-lact but"
                         " the SwiGLU fast-weight MLP is replaced"
                         " by a single linear map per head, with"
                         " the chunkwise Muon update kept; implies"
                         " --ttt-lact; fewer parameters")
    ap.add_argument("--lact-leaky", action="store_true",
                    help="Candidate 148 Stage 1 control: the chunk"
                         " update is applied mid-chunk, using the"
                         " full chunk's (k, v) — tokens read weights"
                         " written from their own chunk — must FAIL"
                         " the leak gate (proves the gate sees a"
                         " chunk-update leak). Implies --ttt-lact")
    ap.add_argument("--mixer-hgrn2", action="store_true",
                    help="Candidate 145 (Dec 3 2026): replace the"
                         " TwoHop read mixer in BOTH recall blocks"
                         " with an HGRN2Mixer (gated linear RNN"
                         " with a lower-bounded forget gate +"
                         " outer-product state expansion, causal"
                         " conv-4, Qin et al. arXiv:2404.07904)"
                         " — the lattice, the TTT state and the"
                         " perblock readout are untouched, so the"
                         " screen isolates the mixer; causal by"
                         " construction (the recurrence is strictly"
                         " sequential and the conv is an explicit"
                         " lower-triangular Toeplitz multiply);"
                         " cannot combine with any TTT swap or"
                         " another mixer; off = the TwoHop mixer"
                         " exactly")
    ap.add_argument("--hgrn2-heads", type=int, default=4,
                    help="Candidate 145: HGRN2 heads (default 4;"
                         " head_dim = d / heads, 16 at d=64)")
    ap.add_argument("--hgrn2-expansion", type=int, default=32,
                    help="Candidate 145: HGRN2 state expansion E"
                         " per head (default 32; the state is an"
                         " E x head_dim matrix per head)")
    ap.add_argument("--hgrn2-conv", type=int, default=4,
                    help="Candidate 145: causal conv kernel before"
                         " the HGRN2 input (default 4)")
    ap.add_argument("--hgrn2-flat", action="store_true",
                    help="Candidate 145 flat-hierarchy ablation:"
                         " same build as --mixer-hgrn2 but both"
                         " blocks get forget-gate lower bound 0.5"
                         " instead of 0.0 / 0.9; implies"
                         " --mixer-hgrn2; same parameter count")
    ap.add_argument("--hgrn2-vector", action="store_true",
                    help="Candidate 145 vector-expansion"
                         " diagnostic: same gates as --mixer-hgrn2"
                         " but expansion 1, so the outer product"
                         " collapses to a vector state; implies"
                         " --mixer-hgrn2 (note: the q/k"
                         " projections resize with E, so this arm"
                         " is 32,240 params lighter at d=64 — see"
                         " hgrn2.py)")
    ap.add_argument("--hgrn2-leaky", action="store_true",
                    help="Candidate 145 Stage 1 control: the causal"
                         " conv reads x_{t+1} — must FAIL the leak"
                         " gate (proves the gate sees a conv-path"
                         " leak). Needs --mixer-hgrn2")
    ap.add_argument("--hyperconn-n", type=int, default=0,
                    help="Candidate 146 (Dec 3 2026): static"
                         " hyper-connections — n parallel residual"
                         " streams wrapping the 2 recall blocks and"
                         " the 2 stack blocks of comp101 (Zhu et"
                         " al. 2024; Hyperloop arXiv:2604.21254);"
                         " each block reads a learned mix of the"
                         " streams, writes its residual delta back"
                         " through a learned write vector, and a"
                         " learned matrix B mixes the streams. The"
                         " TTT layer, the lattice readout and the"
                         " head are untouched, so the screen"
                         " isolates the residual-stream wiring."
                         " 0 = comp101 exactly (default); 1 = the"
                         " n=1 ablation (one stream, bit-identical"
                         " to the control); 4 = the primary")
    ap.add_argument("--hyperconn-leaky", action="store_true",
                    help="Candidate 146 Stage 1 control: the read"
                         " is shifted one position into the future"
                         " (position t reads the mixed stream at"
                         " t+1) — must FAIL the leak gate (proves"
                         " the gate sees a read-path leak). Implies"
                         " --hyperconn-n 4 when no --hyperconn-n"
                         " is given")
    ap.add_argument("--hyperconn-mhc", action="store_true",
                    help="Candidate 152 (Dec 3 2026): mHC "
                         "manifold-constrained hyper-connections "
                         "(DeepSeek arXiv:2512.24880) — the paper's"
                         " Eq. 8 projections on the same raw a_r /"
                         " a_w / B as 146: read = sigmoid(a_r) in"
                         " (0,1), write = 2*sigmoid(a_w) in (0,2),"
                         " mixing = Sinkhorn-Knopp(exp(B), 20"
                         " iters) doubly stochastic. Adds no"
                         " parameters. Implies --hyperconn-n 4"
                         " when no --hyperconn-n is given")
    ap.add_argument("--hyperconn-mhc-identity", action="store_true",
                    help="Candidate 152 kill-ablation: H^res fixed"
                         " to the identity matrix with the mHC"
                         " pre/post sigmoid mappings still on. If"
                         " this matches full mHC the constraint is"
                         " not the ingredient. Implies the pre/post"
                         " constraint and --hyperconn-n 4 when no"
                         " --hyperconn-n is given")
    ap.add_argument("--hyperconn-dynamic", action="store_true",
                    help="Candidate 157 (Dec 4 2026): dynamic"
                         " H-tilde hyper-connections (DeepSeek"
                         " arXiv:2512.24880) — the static mixing"
                         " matrix B is replaced by a per-token"
                         " mixing matrix computed from the block"
                         " input: H-tilde = I + softmax(W_dyn x +"
                         " beta I) - softmax(beta I), W_dyn a"
                         " learned projection (d -> n*n per"
                         " block), zero-init so H-tilde = I at"
                         " init exactly, beta = 1.0 fixed. Adds"
                         " 4160 params at d=64, n=4 (the static B"
                         " is registered but unused). Implies"
                         " --hyperconn-n 4 when no --hyperconn-n"
                         " is given")
    ap.add_argument("--hyperconn-dynamic-frozen", action="store_true",
                    help="Candidate 157 kill-ablation: the dynamic"
                         " H-tilde path held at init (W_dyn"
                         " frozen at zero, H-tilde = I for all t)"
                         " with the 146 pre/post mappings still"
                         " on. If this ties the dynamic arm the"
                         " mixing is not the ingredient. Implies"
                         " --hyperconn-dynamic and --hyperconn-n 4"
                         " when no --hyperconn-n is given")
    ap.add_argument("--ttt-chunk", type=int, default=16,
                    help="CPU-screen batch 2 (Nov 25 2026): the base"
                         " TTT layer's chunk size (default 16); a"
                         " hyperparameter probe, not a mechanism;"
                         " only affects the base TTT layer, not the"
                         " swaps")
    ap.add_argument("--lattice-fixed-patch", action="store_true",
                    help="CPU-screen batch 2 (Nov 25 2026): the"
                         " brief section 5 falsification probe —"
                         " drive every lattice recurrence with a"
                         " fixed sinusoidal patch code (patch=8)"
                         " instead of the block input, so the"
                         " hierarchy is content-independent; same"
                         " recurrence, same params; requires"
                         " --lattice; off = the learned lattice"
                         " exactly")
    ap.add_argument("--msmem", action="store_true",
                    help="CPU-screen batch 4 (Nov 25-26 2026): add"
                         " a fixed multiscale compressive memory"
                         " as a parallel branch in the recall"
                         " column, after the TTT block — a bank of"
                         " exponential moving averages at"
                         " half-lives 1..32 tokens (fixed storage,"
                         " no gradient inner loop) with a learned"
                         " readout (softmax over scales + one"
                         " projection, zero-init so it starts at"
                         " exactly 0); a different memory"
                         " structure, not a TTT inner-loop"
                         " variation; anchor Elastic Memory"
                         " (HiPPO compression, arXiv:2602.11212);"
                         " off = no branch, base model exactly")
    ap.add_argument("--clw", action="store_true",
                    help="Causal Latent Workspace (Nov 28 2026):"
                         " one shared workspace module (Zaznov,"
                         " arXiv:2610.22796) — S=4 latent slots"
                         " accumulate gated vectors from the causal"
                         " prefix (sqrt-mass normalisation) and are"
                         " read back by content addressing against"
                         " learned slot keys, anchor-fused with the"
                         " raw embedding — applied after the TTT"
                         " block in the recall column and after the"
                         " first stack layer, each recomputed from"
                         " the current state; output projection"
                         " zero-init so it starts at exactly 0;"
                         " requires --lattice; off = base exactly")
    ap.add_argument("--chunk-retrieval", action="store_true",
                    help="Candidate 121 (Dec 1 2026): chunk-level"
                         " learned dense retrieval over the"
                         " sequence's own past (in-model RETRO-"
                         " style, Borgeaud et al. arXiv:2112.04426)"
                         " — 16-token chunk summaries in a 64-chunk"
                         " FIFO, top-2 retrieved by cosine of"
                         " learned keys, cross-attended into the"
                         " trunk hidden, trained end-to-end;"
                         " applied after the TTT block in the recall"
                         " column; out-projection zero-init so it"
                         " starts at exactly 0; requires --lattice;"
                         " off = base exactly")
    ap.add_argument("--lattice-hier", action="store_true",
                    help="CPU-screen batch 4 (Nov 25-26 2026):"
                         " build every lattice as a two-level"
                         " hierarchy — a coarse stream (dim 32)"
                         " updated once per chunk from the chunk"
                         " mean conditions the fine per-token"
                         " stream's gate; a different"
                         " lattice/recurrence wiring, not a TTT"
                         " inner-loop variation; requires"
                         " --lattice; off = the single-stream"
                         " lattice exactly")
    ap.add_argument("--seq-col", action="store_true",
                    help="CPU-screen batch 4 (Nov 25-26 2026): run"
                         " the stack column on the recall column's"
                         " output instead of the raw embedding"
                         " (sequential columns, not parallel); a"
                         " different wiring, no new params; off ="
                         " parallel columns exactly")
    ap.add_argument("--lattice-lru", action="store_true",
                    help="CPU-screen batch 5 (Nov 25-26 2026):"
                         " replace the lattice recurrence with a"
                         " Linear Recurrent Unit (Orvieto et al.,"
                         " arXiv:2303.06349) — a diagonal LINEAR"
                         " recurrence, no gate and no tanh: z ="
                         " a*z + sqrt(1-a^2)*(W_in h), per-dim"
                         " learned decay; a different lattice"
                         " update rule, not a TTT variation;"
                         " requires --lattice; off = the GRU"
                         " lattice exactly")
    ap.add_argument("--lattice-mingru", action="store_true",
                    help="CPU-screen batch 5 (Nov 25-26 2026):"
                         " replace the lattice recurrence with a"
                         " minimal GRU (Feng et al.,"
                         " arXiv:2410.01201) — gate and candidate"
                         " depend on the input only, not the"
                         " previous state, and the candidate has"
                         " no tanh; a different lattice update"
                         " rule; requires --lattice; off = the"
                         " GRU lattice exactly")
    ap.add_argument("--lattice-lllm", action="store_true",
                    help="Latent Lattice LMs (Nov 26 2026): replace"
                         " the lattice recurrence with the PAPER's"
                         " affine Mamba-style update (Duggal et"
                         " al., arXiv:2611.21608, Sec. 3.2.2) —"
                         " input-dependent step size, exp decay,"
                         " SiLU candidate, learned initial state;"
                         " the gate never sees the previous state."
                         " A third lattice update rule (after the"
                         " GRU and batch 5's LRU/minGRU); the"
                         " taps are unchanged, so this isolates"
                         " the update rule — the paper's FiLM"
                         " conditioning, input injection and"
                         " depth-wise readout are NOT included;"
                         " requires --lattice; off = the GRU"
                         " lattice exactly")
    ap.add_argument("--lattice-lstm", action="store_true",
                    help="CPU-screen batch 10 (Nov 26 2026):"
                         " replace the lattice recurrence with the"
                         " full LSTM cell (Hochreiter &"
                         " Schmidhuber 1997) — forget/input/output"
                         " gates all see [h; z] (state-dependent,"
                         " the batch 9 requirement) plus a SEPARATE"
                         " cell state the GRU lacks; the one gated"
                         " recurrence never tested as the lattice"
                         " rule; forget bias init 1.0; requires"
                         " --lattice; off = the GRU lattice"
                         " exactly")
    ap.add_argument("--lattice-reset", action="store_true",
                    help="CPU-screen batch 10 (Nov 26 2026): add a"
                         " learned state-dependent RESET gate to"
                         " the GRU lattice (HM-RNN boundary"
                         " detection, Chung et al. 2016,"
                         " arXiv:1609.01704) — r = sigmoid(W_r"
                         " [h; z]) zeroes the state at learned"
                         " segment boundaries before the GRU"
                         " update, so the lattice can segment the"
                         " sequence into episodes; reset bias init"
                         " -2.0; requires --lattice; off = the"
                         " GRU lattice exactly")
    ap.add_argument("--lattice-produnit", action="store_true",
                    help="CPU-screen batch 10 (Nov 26 2026):"
                         " replace the GRU lattice candidate with"
                         " a PRODUCT-UNIT candidate (Li et al.,"
                         " arXiv:2611.18066) — tanh(W_a [h; z]) *"
                         " sigmoid(W_b [h; z]), a multiplicative"
                         " product instead of a single tanh;"
                         " requires --lattice; off = the GRU"
                         " lattice exactly")
    ap.add_argument("--lattice-ste", action="store_true",
                    help="CPU-screen batch 23 (Nov 28 2026):"
                         " binarize the GRU lattice gate with a"
                         " straight-through estimator (Bengio et"
                         " al. 2013) — forward gate is 0 or 1"
                         " (hold the state unchanged, or fully"
                         " replace it), backward gradient flows"
                         " through the sigmoid; the only way to"
                         " break the soft gate's ~2-token EMA"
                         " plateau without new params; requires"
                         " --lattice; off = the soft GRU lattice"
                         " exactly")
    ap.add_argument("--lattice-fsq", action="store_true",
                    help="Candidate 120 (Dec 1 2026): put a finite"
                         " scalar quantization bottleneck on the"
                         " carried lattice state (Mentzer et al."
                         " arXiv:2309.15505) — project the state"
                         " to 8 dims, round each dim to one of 5"
                         " fixed levels with a straight-through"
                         " estimator, project back; the state the"
                         " next step sees is always an exact"
                         " discrete code, not a smeared continuous"
                         " vector; requires --lattice; off = the"
                         " continuous lattice exactly")
    ap.add_argument("--lattice-film", action="store_true",
                    help="CPU-screen batch 11 (Nov 27 2026):"
                         " replace the additive MLP tap (w_m z)"
                         " with FiLM conditioning of the MLP input"
                         " (Perez et al. 2018; the Latent Lattice"
                         " paper's actual conditioning form,"
                         " Duggal et al. arXiv:2611.21608) —"
                         " mlp_in = ln2(x) * (1 + gamma(z)) +"
                         " beta(z), gamma/beta zero-init so the"
                         " tap starts at the identity; requires"
                         " --lattice; exclusive with the lattice"
                         " rule flags and --lattice-inj; off = the"
                         " additive w_m tap exactly")
    ap.add_argument("--lattice-headread", action="store_true",
                    help="CPU-screen batch 11 (Nov 27 2026): the"
                         " LM head also reads the last stack"
                         " block's lattice state directly through"
                         " a zero-init projection (the Latent"
                         " Lattice paper's depth-wise readout"
                         " stream, Duggal et al."
                         " arXiv:2611.21608) — a new information"
                         " path from the lattice to the head;"
                         " requires --lattice; off = the head"
                         " reads ln_recall + ln_stack only")
    ap.add_argument("--lattice-keytap", action="store_true",
                    help="CPU-screen batch 11 (Nov 27 2026): the"
                         " lattice also conditions the TTT"
                         " fast-weight KEYS (k += k_proj_lat(z) /"
                         " sqrt(dk)), so it shapes what the fast"
                         " weight STORES, not just what the query"
                         " reads; requires --lattice; off = the"
                         " query tap only")
    ap.add_argument("--lattice-inj", action="store_true",
                    help="CPU-screen batch 11 (Nov 27 2026):"
                         " inject the lattice into the BLOCK INPUT"
                         " (mixer input = ln1(x) + w_inj z,"
                         " zero-init — the Latent Lattice paper's"
                         " input injection, Duggal et al."
                         " arXiv:2611.21608), so it shapes what"
                         " the mixer reads/writes, in addition to"
                         " the w_m tap; requires --lattice;"
                         " exclusive with the lattice rule flags"
                         " and --lattice-film; off = the mixer"
                         " reads ln1(x) exactly")
    ap.add_argument("--lattice-headread-all", action="store_true",
                    help="CPU-screen batch 12 (Nov 27 2026): read"
                         " ALL five blocks' lattice states at the"
                         " LM head through ONE shared zero-init"
                         " projection (summed) — a stronger"
                         " version of the batch-11 headread, which"
                         " is the first mechanism ever to beat the"
                         " control on both seeds; requires"
                         " --lattice; exclusive with the other"
                         " headread forms; off = the plain"
                         " last-stack-block readout / no readout")
    ap.add_argument("--lattice-headread-gate", action="store_true",
                    help="CPU-screen batch 12 (Nov 27 2026): the"
                         " plain last-stack-block headread scaled"
                         " by a learned per-position sigmoid gate"
                         " on the hidden state (gate linear bias"
                         " init +2.0, so the gate starts near 1);"
                         " requires --lattice; exclusive with the"
                         " other headread forms; off = the plain"
                         " ungated readout / no readout")
    ap.add_argument("--lattice-headread-ttt", action="store_true",
                    help="CPU-screen batch 12 (Nov 27 2026): read"
                         " the TTT block's lattice state at the LM"
                         " head instead of the last stack block's"
                         " — which lattice matters at the head?;"
                         " requires --lattice; exclusive with the"
                         " other headread forms; off = the plain"
                         " last-stack-block readout / no readout")
    ap.add_argument("--lattice-headread-own", action="store_true",
                    help="CPU-screen batch 13 (Nov 27 2026): a"
                         " readout-ONLY lattice — its own GRU"
                         " LatticeStream (dim 64) driven by the"
                         " stack output and read at the head"
                         " through a zero-init projection; it"
                         " conditions no block, so the readout is"
                         " decoupled from the taps; requires"
                         " --lattice; exclusive with the other"
                         " headread forms; off = the shared-"
                         " lattice readout / no readout")
    ap.add_argument("--lattice-headread-ownwide", action="store_true",
                    help="CPU-screen batch 13 (Nov 27 2026): the"
                         " readout-only lattice at dim 128 — a"
                         " wider headread lattice; same design as"
                         " --lattice-headread-own; requires"
                         " --lattice; exclusive with the other"
                         " headread forms; off = the dim-64 own"
                         " lattice / no readout")
    ap.add_argument("--lattice-headread-mlp", action="store_true",
                    help="CPU-screen batch 13 (Nov 27 2026):"
                         " headread-all through a small MLP"
                         " (64->128 tanh ->d, last layer"
                         " zero-init) instead of the linear"
                         " projection — a nonlinear readout"
                         " transform; requires --lattice;"
                         " exclusive with the other headread"
                         " forms; off = the linear readout / no"
                         " readout")
    ap.add_argument("--lattice-headread-perblock", action="store_true",
                    help="CPU-screen batch 13 (Nov 27 2026):"
                         " headread-all with a SEPARATE zero-init"
                         " projection per lattice (summed), so"
                         " each lattice learns its own readout"
                         " scale/direction instead of sharing one;"
                         " requires --lattice; exclusive with the"
                         " other headread forms; off = the shared"
                         " projection / no readout")
    ap.add_argument("--lattice-headread-perblock-stackonly", action="store_true",
                    help="CPU-screen batch 14 (Nov 27 2026):"
                         " perblock but only the 2 STACK lattices"
                         " get their own projection (recall + TTT"
                         " lattices unread) — do the non-stack"
                         " lattices help perblock or dilute it;"
                         " requires --lattice; exclusive with the"
                         " other headread forms; off = perblock"
                         " reads all five lattices")
    ap.add_argument("--lattice-headread-perblock-scale", action="store_true",
                    help="CPU-screen batch 14 (Nov 27 2026):"
                         " perblock plus a learnable per-lattice"
                         " scalar (init 1.0) on each projection —"
                         " per-lattice weighting beyond"
                         " per-lattice direction; requires"
                         " --lattice; exclusive with the other"
                         " headread forms; off = unweighted"
                         " perblock")
    ap.add_argument("--lattice-headread-perblock-norm", action="store_true",
                    help="CPU-screen batch 14 (Nov 27 2026):"
                         " perblock plus a per-lattice LayerNorm"
                         " before each projection — unlike"
                         " lattices may have unlike scales;"
                         " requires --lattice; exclusive with the"
                         " other headread forms; off = raw"
                         " perblock")
    ap.add_argument("--lattice-headread-perblock-concat", action="store_true",
                    help="CPU-screen batch 14 (Nov 27 2026): all"
                         " five lattice states concatenated"
                         " (320-dim) through ONE zero-init"
                         " projection instead of summed"
                         " per-lattice projections — cross-lattice"
                         " mixing at the head, same param count as"
                         " perblock; requires --lattice; exclusive"
                         " with the other headread forms; off ="
                         " summed perblock")
    ap.add_argument("--lattice-headread-perblock-ctrl", action="store_true",
                    help="CPU-screen batch 15 (Nov 27 2026):"
                         " perblock readout at the head PLUS the"
                         " mean of the upstream lattices' states"
                         " fed into each stack block's controller"
                         " tap, so the stack controller sees the"
                         " upstream lattices as well as its own"
                         " block's lattice; no new params;"
                         " requires --lattice; exclusive with the"
                         " other headread forms; off = perblock"
                         " at the head only")
    ap.add_argument("--lattice-headread-perblock-midread", action="store_true",
                    help="CPU-screen batch 15 (Nov 27 2026):"
                         " perblock readout at the head PLUS a"
                         " second perblock-style readout after the"
                         " FIRST stack block (four zero-init"
                         " projections over recall x2, TTT,"
                         " stack0) added to the residual stream"
                         " before the second stack block — a"
                         " readout at two depths instead of one;"
                         " requires --lattice; exclusive with the"
                         " other headread forms; off = head"
                         " readout only")
    ap.add_argument("--lattice-headread-perblock-latfeed", action="store_true",
                    help="CPU-screen batch 15 (Nov 27 2026):"
                         " perblock readout at the head PLUS the"
                         " same mid readout (four zero-init"
                         " projections over recall x2, TTT,"
                         " stack0) fed into the second stack"
                         " block's LATTICE input only, so the"
                         " readout feeds back into the lattice"
                         " recurrence while the residual stream is"
                         " untouched; requires --lattice;"
                         " exclusive with the other headread"
                         " forms; off = head readout only")
    ap.add_argument("--lattice-headread-sup", action="store_true",
                    help="CPU-screen batch 22 (Nov 28 2026):"
                         " lattice readout supervision — an auxiliary"
                         " next-token CE loss on the perblock lattice"
                         " readout ALONE (shared head reads the"
                         " readout vector, not the full hidden),"
                         " added to the training loss with weight"
                         " --lattice-headread-sup-coef. Deep"
                         " supervision of the readout: trains the"
                         " lattice states to be independently"
                         " predictive instead of coasting as a"
                         " conditioning signal inside the sum. Eval"
                         " is unchanged (pure main CE). Requires"
                         " --lattice-headread-perblock; off = plain"
                         " main CE exactly")
    ap.add_argument("--lattice-headread-sup-coef", type=float, default=0.5,
                    help="CPU-screen batch 22 (Nov 28 2026): weight"
                         " of the readout-supervision aux CE in the"
                         " training loss (default 0.5); only used"
                         " with --lattice-headread-sup")
    ap.add_argument("--stack-multipop", action="store_true",
                    help="CPU-screen batch 5 (Nov 25-26 2026): add"
                         " a fourth stack action POP2 (pop two"
                         " items at once), so the action set is"
                         " {push, pop1, noop, pop2} — the Multipop"
                         " Adaptive Computation Stack (Yogatama et"
                         " al. 2018, ICLR 2018); a different stack"
                         " action set; off = the 3-action stack"
                         " exactly")
    ap.add_argument("--mtp", action="store_true",
                    help="CPU-screen batch 7 (Nov 26 2026):"
                         " multi-token prediction auxiliary loss"
                         " (Gloeckle et al., arXiv:2404.19737) —"
                         " train the model to predict t+2 and t+3"
                         " as well as t+1, from the same hidden"
                         " state, via small zero-init per-offset"
                         " adapters into the SHARED unembedding"
                         " (the paper's separate full heads would"
                         " add +31%% params at this vocab and"
                         " confound the screen); loss = main CE +"
                         " mtp_coef * (CE t+2 + CE t+3), training"
                         " only — eval stays pure next-token CE;"
                         " off = plain next-token CE exactly")
    ap.add_argument("--mtp-coef", type=float, default=0.5,
                    help="CPU-screen batch 7: weight of each MTP"
                         " aux CE term (default 0.5)")
    ap.add_argument("--mtp-lambda", type=float, nargs=2, default=None,
                    metavar=("L2", "L4"),
                    help="Candidate 134 (Dec 2 2026): multi-horizon"
                         " auxiliary prediction — two weights for"
                         " the t+2 and t+4 aux CE terms (loss = main"
                         " CE + L2 * CE t+2 + L4 * CE t+4). Implies"
                         " --mtp with the second offset head at t+4"
                         " instead of t+3. 0 0 = the heads are built"
                         " but the aux loss is zero-weighted (the"
                         " aux-off ablation); eval stays pure"
                         " next-token CE. Not given = batch-7"
                         " behaviour (or plain CE without --mtp)")
    ap.add_argument("--copy-reweight", type=float, default=1.0,
                    help="Candidate 116 (b) (Dec 1 2026): upweight"
                         " the training CE on copy tokens — target"
                         " chars that already appeared in the last"
                         " 64 context tokens — by this factor, to"
                         " elicit the recall capacity the model"
                         " already has (Lindqvist & Orvieto,"
                         " arXiv:2611.32969); training only, eval"
                         " stays pure next-token CE; 1.0 = off"
                         " (plain CE exactly)")
    ap.add_argument("--focal-gamma", type=float, default=0.0,
                    help="Candidate 136 (Dec 2 2026): focal"
                         " hard-token loss reweighting — per-token"
                         " CE weight (1 - p_target)^gamma from the"
                         " model's own softmax probabilities"
                         " (detached), mean-normalised to 1.0 over"
                         " the batch; gamma=1.0 is the screen value."
                         " 0.0 = plain CE exactly (the gamma=0"
                         " ablation). Eval stays pure unweighted CE")
    ap.add_argument("--focal-diag", action="store_true",
                    help="Candidate 136: report the eval val split"
                         " into rare vs common tokens in the result"
                         " JSON (focal_rare_val / focal_common_val"
                         " + position counts). Rare = every type"
                         " outside the top-10 most frequent train"
                         " chars, common = the top-10 (the 133"
                         " convention — the spec's literal type-"
                         " quartile is unmeasurable at char level:"
                         " the bottom quartile has <= 1 train"
                         " occurrence per type). On automatically"
                         " with --focal-gamma != 0; pass explicitly"
                         " for the gamma=0 ablation so its split is"
                         " recorded too")
    ap.add_argument("--act-max-steps", type=int, default=0,
                    help="Candidate 137 (Dec 2 2026): Adaptive"
                         " Compute Time per token on the TTT state"
                         " — after the base chunk update, a halting"
                         " unit (one linear d -> 1 on the state"
                         " read, sigmoid) decides per position"
                         " whether the chunk gets another"
                         " micro-update with the same (k, v), up to"
                         " this many micro-steps per position"
                         " (default 3 in the screen; the ponder"
                         " cost bounds the total). 0 = off (the old"
                         " behaviour exactly); 1 = the base layer"
                         " exactly (the single-step ablation)."
                         " A flag on the base TTT layer, same"
                         " combination rules as --ttt-twolevel")
    ap.add_argument("--act-ponder", type=float, default=0.01,
                    help="Candidate 137: ponder-cost coefficient —"
                         " the mean ponder cost (extra micro-steps"
                         " + ACT remainder, 0 for a 1-step"
                         " position) added to the training loss,"
                         " weighted by this. 0.01 is the screen"
                         " value. Training only, eval stays pure"
                         " unweighted CE")
    ap.add_argument("--act-leaky", action="store_true",
                    help="Candidate 137 Stage 1 control: the"
                         " halting unit reads the state at t+1 and"
                         " the chunk output becomes the"
                         " halt-weighted combination of the"
                         " pre-update and post-update reads — must"
                         " FAIL leak-check (proves the gate sees an"
                         " ACT-path leak). Needs --act-max-steps")
    ap.add_argument("--act-diag", action="store_true",
                    help="Candidate 137: report the eval mean"
                         " micro-steps per position in the result"
                         " JSON (last_act_mean_steps + the"
                         " rare/common and word-initial/"
                         " word-internal splits + position counts)."
                         " On automatically with --act-max-steps"
                         " != 0; pass explicitly for the"
                         " max-steps-1 ablation so its (all-1.0)"
                         " split is recorded too")
    ap.add_argument("--copy-channel", type=int, default=0,
                    help="candidate 133: dynamic copy channel — a"
                         " soft copy distribution over the last W"
                         " hidden states, mixed with the LM head by"
                         " a learned gate (init g ~= 0.1). 0 = off"
                         " (the old behaviour exactly)")
    ap.add_argument("--copy-channel-leaky", action="store_true",
                    help="candidate 133 Stage 1 control: the copy"
                         " window looks FORWARD — must FAIL"
                         " leak-check")
    ap.add_argument("--lattice-iter2", action="store_true",
                    help="CPU-screen batch 7 (Nov 26 2026): run"
                         " the lattice GRU update TWICE per token"
                         " position instead of once — more"
                         " test-time compute per token (Snell et"
                         " al., arXiv:2408.03314); a compute-depth"
                         " change, NOT a recurrence-rule change"
                         " (batch 5's LRU/minGRU changed the rule);"
                         " requires --lattice; exclusive with"
                         " lattice_lru / lattice_mingru /"
                         " lattice_hier / lattice_fixed_patch;"
                         " off = one update per token exactly")
    ap.add_argument("--pkm", action="store_true",
                    help="CPU-screen batch 7 (Nov 26 2026): add a"
                         " product-key memory (Lample et al.,"
                         " arXiv:1907.05242) as a parallel branch"
                         " in the recall column, after the TTT"
                         " block — a learned key-value associative"
                         " memory (256 keys via 16x16 product"
                         " sub-keys, exact top-4 retrieval) that"
                         " stores learned knowledge, not sequence"
                         " history; a different kind of memory,"
                         " not a fast weight, stack, or mixer"
                         " state; off = no branch, base exactly")
    ap.add_argument("--griffin", action="store_true",
                    help="Griffin proof test (Nov 23 2026): add ONE"
                         " full causal self-attention Block at the"
                         " end of the recall column, after the TTT"
                         " block (Griffin 3:1 rhythm); off = the old"
                         " build exactly")
    ap.add_argument("--moe", action="store_true",
                    help="Fine-grained MoE proof test (Nov 24 2026):"
                         " swap every block's dense MLP for a"
                         " FineGrainedMoE (N small routed experts +"
                         " 1 shared expert, top-k routing, Switch"
                         " aux loss); off = dense exactly")
    ap.add_argument("--moe-n-experts", type=int, default=8,
                    help="MoE routed experts per block (default 8)")
    ap.add_argument("--moe-top-k", type=int, default=2,
                    help="MoE routed experts active per token"
                         " (default 2)")
    ap.add_argument("--moe-expert-hidden", type=int, default=None,
                    help="MoE routed-expert hidden dim (default: d)")
    ap.add_argument("--moe-shared-hidden", type=int, default=None,
                    help="MoE shared-expert hidden dim (default: 2d)")
    ap.add_argument("--moe-aux-coef", type=float, default=0.01,
                    help="MoE Switch load-balancing aux loss coef"
                         " (default 0.01)")
    ap.add_argument("--moe-experts", type=int, default=1,
                    help="Candidate 138 (expert-choice MoE): experts"
                         " per block, each 1/N the hidden width +"
                         " a router, NO aux loss (balance is by"
                         " construction); 1 = the dense MLP exactly"
                         " (default 1)")
    ap.add_argument("--moe-experts-leaky", action="store_true",
                    help="Candidate 138 leak-gate control: the"
                         " router reads the representation at t+1;"
                         " must FAIL the gate (needs --moe-experts"
                         " > 1)")
    ap.add_argument("--state-reset", action="store_true",
                    help="Candidate 139 (learned state reset): a"
                         " per-token flush gate on the single TTT"
                         " state — one linear d -> 1 + sigmoid,"
                         " bias -3 at init, state x (1 - r_t)"
                         " before the fast-weight update; off ="
                         " the old build exactly")
    ap.add_argument("--state-reset-noreset", action="store_true",
                    help="Candidate 139 ablation: same build, the"
                         " reset gate forced to 0 — must reproduce"
                         " the control bit-identically (needs"
                         " --state-reset)")
    ap.add_argument("--state-reset-leaky", action="store_true",
                    help="Candidate 139 leak-gate control: the"
                         " reset gate reads the input at t+1 and"
                         " the chunk output mixes in the"
                         " post-update read; must FAIL the gate"
                         " (needs --state-reset)")
    ap.add_argument("--bigram-embed", action="store_true",
                    help="Candidate 140 (bigram-conditioned input"
                         " embeddings): e(c_t) + g * MLP(e(c_{t-1}),"
                         " e(c_t)), a shared two-layer MLP (2d -> d"
                         " -> d, GELU) over the concatenated pair"
                         " embeddings with a learned scalar gate"
                         " (init 0.05) and a learned BOS embedding"
                         " at t=0; off = the old build exactly")
    ap.add_argument("--bigram-embed-nogate", action="store_true",
                    help="Candidate 140 ablation: same build, the"
                         " modulation gate forced to 0 — must"
                         " reproduce the control bit-identically"
                         " (needs --bigram-embed)")
    ap.add_argument("--bigram-embed-leaky", action="store_true",
                    help="Candidate 140 leak-gate control: the"
                         " modulation reads the pair (c_t, c_{t+1})"
                         " — future information; must FAIL the gate"
                         " (needs --bigram-embed)")
    ap.add_argument("--gated-residual", action="store_true",
                    help="Candidate 160 (gated residual, ReZero):"
                         " one learned scalar alpha per trunk block"
                         " (recall0, recall1, TTT, stack0, stack1),"
                         " init exactly 0.0, multiplying the block's"
                         " total delta before the residual add, so"
                         " the block contributes alpha * (blk(x) - x)"
                         " — at init every block is skipped; off ="
                         " the old build exactly")
    ap.add_argument("--gated-residual-frozen1", action="store_true",
                    help="Candidate 160 kill-ablation: same build,"
                         " alpha fixed at 1.0, not learned, and the"
                         " gate math skipped — must reproduce the"
                         " control bit-identically (needs"
                         " --gated-residual)")
    ap.add_argument("--gated-residual-leaky", action="store_true",
                    help="Candidate 160 leak-gate control: the"
                         " effective gate is alpha divided by the"
                         " sequence-mean block-delta norm — a"
                         " normalisation over the sequence, so a"
                         " future token moves every position's gate;"
                         " must FAIL the gate (needs"
                         " --gated-residual)")
    ap.add_argument("--mamba3-hybrid", action="store_true",
                    help="Candidate 141 (hybrid Mamba-3 SSM +"
                         " sliding-window attention trunk): a pure"
                         " replacement trunk — [SSM, SSM, SWA] x 2"
                         " blocks with SwiGLU MLPs, no TTT state,"
                         " no lattice readout. Must NOT be combined"
                         " with --lattice / --causal-ttt")
    ap.add_argument("--mamba3-state", type=int, default=64,
                    help="Candidate 141: SSM state size N (default"
                         " 64; 128 is the scale variant)")
    ap.add_argument("--mamba3-mimo", type=int, default=1,
                    help="Candidate 141: MIMO rank R of the SSM"
                         " update (default 1; 4 is the scale"
                         " variant)")
    ap.add_argument("--swa-window", type=int, default=256,
                    help="Candidate 141: sliding-window attention"
                         " window in characters (default 256)")
    ap.add_argument("--mamba3-ssm-only", action="store_true",
                    help="Candidate 141 ablation: same trunk with"
                         " the SWA mixers replaced by identity"
                         " (pure Mamba-3, MLPs kept). Needs"
                         " --mamba3-hybrid")
    ap.add_argument("--mamba3-swa-only", action="store_true",
                    help="Candidate 141 ablation: same trunk with"
                         " the SSM mixers replaced by full causal"
                         " attention (SWA + MLP only). Needs"
                         " --mamba3-hybrid")
    ap.add_argument("--mamba3-leaky", action="store_true",
                    help="Candidate 141 leak-gate control: the SWA"
                         " window looks FORWARD (j in (t, t+W]) —"
                         " must FAIL the gate (needs"
                         " --mamba3-hybrid)")
    ap.add_argument("--conv-trunk", action="store_true",
                    help="Candidate 182 (pure dilated causal-"
                         "convolution trunk, WaveNet/ByteNet-"
                         "style): a pure replacement trunk — 14"
                         " gated dilated causal conv layers with"
                         " residual + skip, 1x1 head, no"
                         " attention / recurrence / TTT / H-Net."
                         " Must NOT be combined with --lattice /"
                         " --causal-ttt")
    ap.add_argument("--conv-width", type=int, default=56,
                    help="Candidate 182: internal width of the"
                         " conv trunk (default 56 — lands arm (b)"
                         " at 500,713 params, +2.5%% vs the"
                         " perblock control 488,426, inside the"
                         " +/-20%% band)")
    ap.add_argument("--conv-dilations", type=str, default=None,
                    help="Candidate 182: comma-separated dilation"
                         " list, one per layer (default the (b)"
                         " schedule 1,2,4,8,16,32,64,1,2,4,8,16,"
                         "32,64 — RF 509; (c) cycles 1,2,4 — RF"
                         " 63; (d) all 1 — RF 29). Giving a list"
                         " implies --conv-trunk; its length must"
                         " equal --conv-layers")
    ap.add_argument("--conv-layers", type=int, default=14,
                    help="Candidate 182: number of conv layers"
                         " (default 14 — must equal the length of"
                         " --conv-dilations when one is given)")
    ap.add_argument("--conv-leaky", action="store_true",
                    help="Candidate 182 leak-gate control: the"
                         " filter conv of every layer peeks one"
                         " position ahead (reads x[t+1]) — must"
                         " FAIL the gate (implies --conv-trunk)")
    ap.add_argument("--looped-R", type=int, default=0,
                    help="Candidate 144 (looped transformer with"
                         " shared memory): the shared L-layer"
                         " stack is applied R times to the same"
                         " sequence (a pure replacement trunk —"
                         " no lattice / TTT / stack / recall"
                         " column). 0 = off (the comp101 path"
                         " exactly); 2 is the screen default;"
                         " 1 is the plain-transformer base stack"
                         " (the no-loop control)")
    ap.add_argument("--looped-layers", type=int, default=4,
                    help="Candidate 144: shared stack depth L"
                         " (spec 4-6, default 4)")
    ap.add_argument("--looped-window", type=int, default=64,
                    help="Candidate 144: the prediction"
                         " recursions' own sliding window omega"
                         " in characters (default 64)")
    ap.add_argument("--looped-shared", action="store_true",
                    help="Candidate 144: recursions 2..R read"
                         " the shared cache written by recursion"
                         " 1 plus their own window (lpt). Off ="
                         " the unshared looped transformer lt"
                         " (each recursion writes its own full"
                         " cache)")
    ap.add_argument("--looped-leaky", action="store_true",
                    help="Candidate 144 leak-gate control:"
                         " recursion-1 attention is non-causal,"
                         " so the shared cache carries future"
                         " information into later recursions —"
                         " must FAIL the gate (needs"
                         " --looped-R)")
    ap.add_argument("--diff-attention", action="store_true",
                    help="Candidate 142 (differential attention):"
                         " one extra causal attention block at the"
                         " end of the recall column (the Griffin"
                         " position) with two softmax maps"
                         " subtracted by a learned per-head"
                         " lambda (init 0.8, paper"
                         " reparameterisation) + per-head RMSNorm"
                         " on the output; off = no block")
    ap.add_argument("--coupled-qk", action="store_true",
                    help="Candidate 142 (coupled QK dynamics):"
                         " the same block's Q/K evolve jointly"
                         " through 2 leapfrog steps of a small"
                         " shared MLP coupling (identity at init,"
                         " eps learned from 0.1); off = no block")
    ap.add_argument("--diffqk-off", action="store_true",
                    help="Candidate 142 off-ablation: same block"
                         " with lambda forced to 0 and the QK"
                         " dynamics replaced by identity — plain"
                         " single-map attention in the same"
                         " position. This IS the matched"
                         " standard-attention control; the full"
                         " model must beat it by > 0.2 val ppl")
    ap.add_argument("--diffqk-leaky", action="store_true",
                    help="Candidate 142 leak-gate control: the"
                         " causal mask is removed from the second"
                         " softmax map — must FAIL the gate"
                         " (needs --diff-attention / --coupled-qk"
                         " / --diffqk-off)")
    ap.add_argument("--warmup-steps", type=int, default=0,
                    help="S1 recipe: linear LR warmup over N steps"
                         " (0 = off, old behavior exactly)")
    ap.add_argument("--init-std", type=float, default=None,
                    help="S1 recipe: re-init the embedding to N(0,std)"
                         " after construction (PyTorch default N(0,1)"
                         " is ~50x off-spec; 0.02 is the GPT-2 value)")
    ap.add_argument("--tie-head", action="store_true",
                    help="S1 recipe: tie the LM head weight to the"
                         " embedding (new candidate shape — never in"
                         " place on 85/101)")
    ap.add_argument("--beta2", type=float, default=0.999,
                    help="S1 recipe: AdamW beta2 (0.95 is the S1"
                         " suggestion; 0.999 is the old default)")
    ap.add_argument("--max-depth", type=int, default=32,
                    help="S3 stack fix: stack tensor slots (32 = old"
                         " behavior exactly; 128 = seq len, nothing"
                         " falls off)")
    ap.add_argument("--push-dim", type=int, default=16,
                    help="S3 stack fix: pushed-vector width (16 = old"
                         " behavior exactly; 32 is the first probe)")
    ap.add_argument("--pop-bias", type=float, default=0.0,
                    help="S3 stack fix: init-time nudge on the pop"
                         " logit (0.0 = off, old behavior exactly;"
                         " a probe — training may unlearn it, see"
                         " results/matrix31-section.md)")
    ap.add_argument("--optim", choices=["adamw", "muon"], default="adamw",
                    help="candidate 100: muon = Muon on 2D matrices"
                         " (trunk MLPs at --muon-lr, other matrices at"
                         " --base-lr) + AdamW elsewhere; default adamw"
                         " is the old path exactly")
    ap.add_argument("--muon-lr", type=float, default=0.02,
                    help="candidate 100: Muon lr for trunk MLPs"
                         " (default corrected Nov 22 2026 — 5.8e-4 froze"
                         " the trunk, proven Nov 21; must match the"
                         " run_charlm85() default)")
    ap.add_argument("--base-lr", type=float, default=None,
                    help="candidate 100: lr for mechanism matrices +"
                         " AdamW group (default: --lr)")
    ap.add_argument("--muon-mech-lr", type=float, default=0.02,
                    help="candidate 100: Muon lr for mechanism matrices"
                         " (default 0.02, corrected Nov 22 2026 — the"
                         " old default of --base-lr (2e-3) was far too"
                         " small for a Muon group)")
    ap.add_argument("--muon-scope", choices=["all", "hnet-global"],
                    default="all",
                    help="candidate 154: which 2D matrices Muon "
                         "updates — 'all' is the 147 behaviour "
                         "(trunk MLPs at --muon-lr, other matrices "
                         "at --muon-mech-lr); 'hnet-global' puts "
                         "only the H-Net backbone's 2D matrices "
                         "(except embeddings) in a single Muon "
                         "group at --muon-lr and everything else "
                         "under AdamW (needs an H-Net model)")
    ap.add_argument("--muon-momentum", type=float, default=0.95,
                    help="candidate 147: Muon momentum (Nesterov;"
                         " default 0.95 — same as the old hardcoded"
                         " value in the Muon class)")
    ap.add_argument("--muon-ns-steps", type=int, default=5,
                    help="candidate 147: Newton-Schulz iterations in"
                         " the Muon orthogonalisation (default 5 —"
                         " same as the old hardcoded value)")
    ap.add_argument("--eval-every", type=int, default=None,
                    help="intermediate val evals every N steps")
    ap.add_argument("--model-name", default=None,
                    help="override model name in result JSON/filename")
    ap.add_argument("--result-name", default=None,
                    help="override result filename")
    ap.add_argument("--resume", action="store_true",
                    help="resume from the latest checkpoint for this"
                         " run (AdamW only; see checkpoint.py)")
    ap.add_argument("--ckpt-interval", type=int, default=500,
                    help="periodic checkpoint every N steps (0 = off)")
    ap.add_argument("--stop-after", type=int, default=None,
                    help="chunked long runs: stop after loop step N"
                         " (step-N checkpoint is written; chunk 2"
                         " resumes with --resume)")
    ap.add_argument("--filler-tokens", type=str, default=None,
                    help="candidate 127: insert K filler tokens after"
                         " every M real tokens, 'K:M' (e.g. '2:8')."
                         " One extra embedding row (id == vocab,"
                         " zero-init, +d params); no loss on filler"
                         " positions; fillers are never targets."
                         " Default off = old behaviour exactly")
    ap.add_argument("--filler-bottleneck", type=int, default=0,
                    help="candidate 129: bottleneck-mask the TwoHop"
                         " recall reads — a real-token query may read"
                         " only filler entries, the R real tokens"
                         " immediately before it, and itself; filler"
                         " queries keep the ordinary causal mask."
                         " 0 = off (the 127 config). Requires"
                         " --filler-tokens")
    args = ap.parse_args()
    run_charlm85(steps=args.steps, batch=args.batch, lr=args.lr,
                 d=args.d, seed=args.seed, lm_data=args.lm_data,
                 device=args.device, amp=args.amp,
                 scale_mechanisms=args.scale_mechanisms,
                 optim=args.optim, muon_lr=args.muon_lr,
                 muon_scope=args.muon_scope,
                 base_lr=args.base_lr, eval_every=args.eval_every,
                 model_name=args.model_name,
                 result_name=args.result_name,
                 resume=args.resume, ckpt_interval=args.ckpt_interval,
                 stop_after=args.stop_after,
                 muon_momentum=args.muon_momentum,
                 muon_ns_steps=args.muon_ns_steps,
                 muon_mech_lr=args.muon_mech_lr, lattice=args.lattice,
                 causal_ttt=args.causal_ttt, warmup_steps=args.warmup_steps,
                 init_std=args.init_std, tie_head=args.tie_head,
                 beta2=args.beta2, max_depth=args.max_depth,
                 push_dim=args.push_dim, pop_bias=args.pop_bias,
                 ttt_deltanet=args.ttt_deltanet,
                 ttt_gdn2=args.ttt_gdn2, ttt_march=args.ttt_march,
                 ttt_focus=args.ttt_focus,
                 ttt_hyperloop=args.ttt_hyperloop,
                 ttt_longhorn=args.ttt_longhorn,
                 ttt_toaster=args.ttt_toaster,
                 ttt_deltattt=args.ttt_deltattt,
                 ttt_deltattt_mc=args.ttt_deltattt_mc,
                 ttt_deltastack=args.ttt_deltastack,
                 ttt_deltastack_s=args.ttt_deltastack_s,
                 ttt_proteus=args.ttt_proteus,
                 ttt_proteus_e=args.ttt_proteus_e,
                 ttt_miras=args.ttt_miras,
                 ttt_miras_delta=args.ttt_miras_delta,
                 ttt_ttcd=args.ttt_ttcd,
                 ttt_ttcd_teacher_lr_ratio=args.ttt_ttcd_teacher_lr_ratio,
                 ttt_ttcd_lambda=args.ttt_ttcd_lambda,
                 ttt_uttt=args.ttt_uttt,
                 ttt_select=args.ttt_select,
                 ttt_deltaproduct=args.ttt_deltaproduct,
                 ttt_deltaproduct_k=args.ttt_deltaproduct_k,
                 ttt_integral=args.ttt_integral,
                 ttt_swgdn=args.ttt_swgdn,
                 ttt_swgdn_window=args.ttt_swgdn_window,
                 ttt_muir=args.ttt_muir,
                 ttt_kra=args.ttt_kra,
                 ttt_kra_lambda=args.ttt_kra_lambda,
                 ttt_origin=args.ttt_origin,
                 ttt_e2mom=args.ttt_e2mom,
                 ttt_xlstm=args.ttt_xlstm,
                 ttt_xlstm71=args.ttt_xlstm71,
                 ttt_sleep=args.ttt_sleep,
                 ttt_adaptlr=args.ttt_adaptlr,
                 ttt_twotime=args.ttt_twotime,
                 ttt_ntp=args.ttt_ntp,
                 ttt_decay=args.ttt_decay,
                 ttt_mheads=args.ttt_mheads,
                 ttt_surgate=args.ttt_surgate,
                 ttt_twolevel=args.ttt_twolevel,
                 ttt_twolevel_nogate=args.ttt_twolevel_nogate,
                 ttt_chunk=args.ttt_chunk,
                 copy_channel=args.copy_channel,
                 copy_channel_leaky=args.copy_channel_leaky,
                 mix_hyena=args.mix_hyena, mix_gmlp=args.mix_gmlp,
                 mix_s4d=args.mix_s4d,
                 mix_mira=args.mix_mira,
                 mix_mira_real=args.mix_mira_real,
                 mixer_hyena=args.mixer_hyena,
                 mixer_hyena_nogate=args.mixer_hyena_nogate,
                 mixer_hyena_shortk=args.mixer_hyena_shortk,
                 mixer_mlstm=args.mixer_mlstm,
                 mlstm_heads=args.mlstm_heads,
                 mlstm_conv=args.mlstm_conv,
                 mlstm_vector=args.mlstm_vector,
                 mlstm_sigmoid=args.mlstm_sigmoid,
                 mlstm_muon=args.mlstm_muon,
                 mlstm_leaky=args.mlstm_leaky,
                 mlstm_ns5=args.mlstm_ns5,
                 mlstm_ns5_anneal=args.mlstm_ns5_anneal,
                 mlstm_ns5_evalonly=args.mlstm_ns5_evalonly,
                 ttt_lact=args.ttt_lact,
                 lact_chunk=args.lact_chunk,
                 lact_adam=args.lact_adam,
                 lact_linear=args.lact_linear,
                 lact_leaky=args.lact_leaky,
                 mixer_hgrn2=args.mixer_hgrn2,
                 hgrn2_heads=args.hgrn2_heads,
                 hgrn2_expansion=args.hgrn2_expansion,
                 hgrn2_conv=args.hgrn2_conv,
                 hgrn2_flat=args.hgrn2_flat,
                 hgrn2_vector=args.hgrn2_vector,
                 hgrn2_leaky=args.hgrn2_leaky,
                 hyperconn_n=args.hyperconn_n,
                 hyperconn_leaky=args.hyperconn_leaky,
                 hyperconn_mhc=args.hyperconn_mhc,
                 hyperconn_mhc_identity=args.hyperconn_mhc_identity,
                 hyperconn_dynamic=args.hyperconn_dynamic,
                 hyperconn_dynamic_frozen=(
                     args.hyperconn_dynamic_frozen),
                 lattice_fixed_patch=args.lattice_fixed_patch,
                 msmem=args.msmem, lattice_hier=args.lattice_hier,
                 clw=args.clw,
                 chunk_retrieval=args.chunk_retrieval,
                 seq_col=args.seq_col,
                 lattice_lru=args.lattice_lru,
                 lattice_mingru=args.lattice_mingru,
                 lattice_lllm=args.lattice_lllm,
                 lattice_lstm=args.lattice_lstm,
                 lattice_reset=args.lattice_reset,
                 lattice_produnit=args.lattice_produnit,
                 lattice_ste=args.lattice_ste,
                 lattice_fsq=args.lattice_fsq,
                 lattice_film=args.lattice_film,
                 lattice_headread=args.lattice_headread,
                 lattice_keytap=args.lattice_keytap,
                 lattice_inj=args.lattice_inj,
                 lattice_headread_all=args.lattice_headread_all,
                 lattice_headread_gate=args.lattice_headread_gate,
                 lattice_headread_ttt=args.lattice_headread_ttt,
                 lattice_headread_own=args.lattice_headread_own,
                 lattice_headread_ownwide=args.lattice_headread_ownwide,
                 lattice_headread_mlp=args.lattice_headread_mlp,
                 lattice_headread_perblock=args.lattice_headread_perblock,
                 lattice_headread_perblock_stackonly=args.lattice_headread_perblock_stackonly,
                 lattice_headread_perblock_scale=args.lattice_headread_perblock_scale,
                 lattice_headread_perblock_norm=args.lattice_headread_perblock_norm,
                 lattice_headread_perblock_concat=args.lattice_headread_perblock_concat,
                 lattice_headread_perblock_ctrl=args.lattice_headread_perblock_ctrl,
                 lattice_headread_perblock_midread=args.lattice_headread_perblock_midread,
                 lattice_headread_perblock_latfeed=args.lattice_headread_perblock_latfeed,
                 stack_multipop=args.stack_multipop,
                 mtp=args.mtp, mtp_coef=args.mtp_coef,
                 mtp_lambda=args.mtp_lambda,
                 copy_reweight=args.copy_reweight,
                 focal_gamma=args.focal_gamma,
                 focal_diag=(args.focal_diag
                             or args.focal_gamma != 0.0),
                 act_max_steps=args.act_max_steps,
                 act_ponder=args.act_ponder,
                 act_leaky=args.act_leaky,
                 act_diag=(args.act_diag
                           or args.act_max_steps != 0),
                 lattice_headread_sup=args.lattice_headread_sup,
                 lattice_headread_sup_coef=args.lattice_headread_sup_coef,
                 lattice_iter2=args.lattice_iter2, pkm=args.pkm,
                 seq_len=args.seq_len, griffin=args.griffin,
                 moe=args.moe, moe_n_experts=args.moe_n_experts,
                 moe_top_k=args.moe_top_k,
                 moe_expert_hidden=args.moe_expert_hidden,
                 moe_shared_hidden=args.moe_shared_hidden,
                 moe_aux_coef=args.moe_aux_coef,
                 moe_experts=args.moe_experts,
                 moe_experts_leaky=args.moe_experts_leaky,
                 state_reset=args.state_reset,
                 state_reset_noreset=args.state_reset_noreset,
                 state_reset_leaky=args.state_reset_leaky,
                 bigram_embed=args.bigram_embed,
                 bigram_embed_nogate=args.bigram_embed_nogate,
                 bigram_embed_leaky=args.bigram_embed_leaky,
                 gated_residual=args.gated_residual,
                 gated_residual_frozen1=args.gated_residual_frozen1,
                 gated_residual_leaky=args.gated_residual_leaky,
                 mamba3_hybrid=args.mamba3_hybrid,
                 mamba3_state=args.mamba3_state,
                 mamba3_mimo=args.mamba3_mimo,
                 swa_window=args.swa_window,
                 mamba3_ssm_only=args.mamba3_ssm_only,
                 mamba3_swa_only=args.mamba3_swa_only,
                 mamba3_leaky=args.mamba3_leaky,
                 conv_trunk=args.conv_trunk,
                 conv_width=args.conv_width,
                 conv_dilations=(
                     [int(v) for v in
                      args.conv_dilations.split(",")]
                     if args.conv_dilations else None),
                 conv_layers=args.conv_layers,
                 conv_leaky=args.conv_leaky,
                 looped_R=args.looped_R,
                 looped_layers=args.looped_layers,
                 looped_window=args.looped_window,
                 looped_shared=args.looped_shared,
                 looped_leaky=args.looped_leaky,
                 diff_attention=args.diff_attention,
                 coupled_qk=args.coupled_qk,
                 diffqk_off=args.diffqk_off,
                 diffqk_leaky=args.diffqk_leaky,
                 filler_tokens=args.filler_tokens,
                 filler_bottleneck=args.filler_bottleneck)
