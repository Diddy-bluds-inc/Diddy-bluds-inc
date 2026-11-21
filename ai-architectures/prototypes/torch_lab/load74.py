"""Whitened Store-Conditioned Read layer — candidate 74.

52/53's sparse Hopfield read (load58.TwoHopReadLayer, hop 1)
unchanged except the SCORING GEOMETRY: per row, the store keys
K (n x d_k) are whitened by their own covariance before scoring
— K~ = (K - mu) Sigma^(-1/2), q~ = (q - mu) Sigma^(-1/2),
scores = q~ . K~ / sqrt(d_k), Sigma = cov(K) + eps*I with eps =
1e-2 FIXED (not learned: a learned eps could un-whiten the
module into decoration). Sigma^(-1/2) is a differentiable
Newton-Schulz inverse square root (5 iterations). The whitening
sees KEYS ONLY, never values — it cannot re-rank through them.
Keys, values, store, head and training are otherwise untouched.

New parameters: zero. The whitening is computed from the row's
keys at read time; the key projection trains through it.

Diagnostics: last_cond_raw / last_cond_ridge (mean condition
numbers of Sigma and Sigma + eps*I) and last_whiten_shrink
(mean lambda/(lambda+eps) over eigendirections — ~1 when the
ridge is negligible, << 1 when eps swamps Sigma), plus
last_whiten_identity_err (||W (Sigma+eps I) W^T - I||, the
inverse-sqrt exactness check), at 64/128 pairs, collected only
when track_cond is set (eval-time diagnostic runs) — the
eigendecomposition per step is skipped during training.
Newton-Schulz (5 iters) was tried first and REJECTED: it does not
converge at this condition number (||W A W - I||_max 0.55 on a
well-conditioned test matrix), so the implementation uses the
spec's Cholesky alternative, which is exact (err ~1e-6).

Fast whitening (efficiency pass #3, Nov 20 2026, Track 1):
`fast_whiten=True` (on by default since the Nov 20 200-step A/B)
replaces the per-step
Cholesky inverse-sqrt + full Kt with the algebraically identical
Mahalanobis form scores = (q-mu)^T (Sigma+eps I)^(-1) (x_i-mu),
computed from running sums S1 = sum k, S2 = sum k k^T
(O(k^2) per step instead of O(N k^2)) plus one
torch.linalg.solve per step and an O(N k) Xc @ z. Exact
arithmetic: W W^T = (Sigma+eps I)^(-1), so the scores are the
same; measured max |score diff| 2.1e-05 on scores of scale ~1
(see results/automation-audit-track1.md). Default on since
Nov 20, 2026: the 200-step A/B (mqar, train-pairs 64, seed 0)
gave loss diff 3.1e-05, held-out accuracy 0.7391 vs 0.7418, sweep
at 64 pairs identical to 4 decimals, all falsifier flags
identical, train 466.7s -> 332.7s (1.40x). Opt out via
set_fast_whiten(False) / train_load74.py --no-fast-whiten. When
track_cond is set the diagnostics need W itself, so the fast
path falls back to the Cholesky path for those runs.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class WhitenedReadLayer(nn.Module):
    def __init__(self, d, key_dim=16, val_dim=16, top_k=8,
                 max_pos=256, beta_init=1.0, beta_fixed=None,
                 alpha_init=0.5, hops=1, whiten=True, eps=1e-2,
                 fast_whiten=True):
        super().__init__()
        self.d = d
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.top_k = top_k
        self.hops = hops
        self.whiten = whiten
        self.eps = eps
        self.fast_whiten = fast_whiten
        self.track_cond = False
        self.eval_hops = None  # eval-time override: 1 = answer from hop 1
        self.ablate_read = False
        # Query-update projection for hop 2 (val_dim -> key_dim).
        # Identity init when dims match: q2 = q1 + o1 at init, per spec.
        self.hop_proj = nn.Linear(val_dim, key_dim, bias=False)
        if val_dim == key_dim:
            with torch.no_grad():
                self.hop_proj.weight.copy_(torch.eye(key_dim))
        self.dense = False
        # ONE key projection, shared by write key and query (tied).
        self.key_proj = nn.Linear(d, key_dim, bias=False)
        self.value_proj = nn.Linear(d, val_dim, bias=False)
        self.pos_emb = nn.Embedding(max_pos, val_dim)
        self.read_proj = nn.Linear(val_dim, d, bias=False)
        # beta > 0 via softplus parametrisation; init ~ beta_init.
        raw = math.log(math.exp(beta_init) - 1.0) if beta_init > 0 else -5.0
        self.beta_raw = nn.Parameter(torch.tensor(float(raw)))
        self.beta_fixed = beta_fixed
        # alpha >= 0 via softplus; init ~ alpha_init.
        a_raw = (math.log(math.exp(alpha_init) - 1.0)
                 if alpha_init > 0 else -5.0)
        self.alpha_raw = nn.Parameter(torch.tensor(float(a_raw)))
        self.last_support = 0.0
        self.last_read_entropy = 0.0
        self.last_cond_raw = 0.0
        self.last_cond_ridge = 0.0
        self.last_whiten_shrink = 0.0
        self.last_whiten_identity_err = 0.0
        self.last_top1 = None
        self.last_top1_hop1 = None
        self.last_top1_hop2 = None
        self.last_key_spread = 0.0
        self.last_beta = beta_init
        self.last_alpha = alpha_init
        self.last_beta_eff_mean = beta_init
        self._scores = []
        self._scores_hop1 = []
        self._scores_hop2 = []

    @property
    def beta(self):
        if self.beta_fixed is not None:
            return float(self.beta_fixed)
        return float(F.softplus(self.beta_raw).detach())

    @property
    def alpha(self):
        return float(F.softplus(self.alpha_raw).detach())

    def set_ablate(self, read=False):
        self.ablate_read = read

    def set_whiten(self, on=True):
        self.whiten = on

    def set_fast_whiten(self, on=True):
        """Fast whitening (default on since the Nov 20 200-step A/B).
        Same scores up to float association order; see the module
        docstring."""
        self.fast_whiten = bool(on)

    def set_track_cond(self, on=False):
        self.track_cond = on

    def _inv_sqrt(self, A):
        """Exact inverse square root via Cholesky (spec's
        alternative to Newton-Schulz; d_k <= 64 so this is cheap).
        5 NS iterations do not converge at this condition number
        (verified: ||W A W - I||_max 0.55 on a well-conditioned
        test); Cholesky is exact: if A = L L^T then A^(-1/2) =
        L^(-T). Differentiable, and A carries the eps*I ridge so
        the Cholesky factor is well-conditioned."""
        L = torch.linalg.cholesky(A)
        Linv = torch.linalg.inv(L)
        return Linv.transpose(-1, -2)

    def _whiten(self, X, q):
        """Per-row whitening of the store keys X (B, N, k) and the
        query q (B, k). Returns (K_tilde, q_tilde). Keys only —
        no values, no scores. Also records condition numbers when
        track_cond is set (eval-time diagnostic)."""
        B, N, k = X.shape
        mu = X.mean(dim=1, keepdim=True)  # (B, 1, k)
        Xc = X - mu
        denom = max(N - 1, 1)
        cov = torch.einsum("bnk,bnj->bkj", Xc, Xc) / denom
        eye = torch.eye(k, device=X.device, dtype=X.dtype)
        cov_ridge = cov + self.eps * eye
        W = self._inv_sqrt(cov_ridge)
        Kt = Xc @ W
        qt = torch.einsum("bk,bkj->bj", q - mu.squeeze(1), W)
        if self.track_cond:
            with torch.no_grad():
                ev_raw = torch.linalg.eigvalsh(cov).clamp(min=1e-12)
                ev_ridge = torch.linalg.eigvalsh(cov_ridge).clamp(min=1e-12)
                # Ridge-domination check: mean lambda/(lambda+eps)
                # over eigendirections. ~1 when the ridge is
                # negligible (whitening real); << 1 when eps swamps
                # Sigma (whitening ~ scaled identity = decoration).
                shrink = (ev_raw / (ev_raw + self.eps)).mean(dim=1)
                # Inverse-sqrt exactness: W^T (Sigma+eps I) W = I
                # (Kt = Xc W, so cov(Kt) = W^T cov W).
                Wt = W.transpose(-1, -2)
                ident = torch.einsum("bkj,bjl,blm->bkm", Wt, cov_ridge, W)
                eye = torch.eye(k, device=X.device, dtype=X.dtype)
                ident_err = (ident - eye).abs().amax(dim=(1, 2)).mean()
                self._cond_raw_sum += float(
                    (ev_raw[:, -1] / ev_raw[:, 0]).mean())
                self._cond_ridge_sum += float(
                    (ev_ridge[:, -1] / ev_ridge[:, 0]).mean())
                self._cond_white_sum += float(shrink.mean())
                self._ident_err_sum += float(ident_err)
                self._cond_steps += 1
        return Kt, qt

    def set_dense(self, dense=False):
        self.dense = dense

    def set_top_k(self, k):
        self.top_k = k

    def set_eval_hops(self, h):
        self.eval_hops = h

    def _key_spread(self, X):
        """Mean pairwise cosine similarity of stored keys. Returns
        0.0 when fewer than 2 patterns are stored."""
        B, N, _ = X.shape
        if N < 2:
            return 0.0
        Xn = X / X.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        sim = torch.einsum("bik,bjk->bij", Xn, Xn)
        idx = torch.arange(N, device=X.device)
        pair = (idx.unsqueeze(0) < idx.unsqueeze(1)).unsqueeze(0)
        # Per-batch pair count, then mean over batch (lsh.py's
        # definition): dividing a batch-summed similarity by a
        # single-batch pair count inflates the result by B.
        n = pair.sum(dim=(1, 2)).clamp(min=1)
        return float((sim * pair).sum(dim=(1, 2)).div(n).mean().detach())

    def forward(self, x):
        B, T, _ = x.shape
        device, dtype = x.device, x.dtype
        beta = (self.beta_fixed if self.beta_fixed is not None
                else F.softplus(self.beta_raw))
        alpha = F.softplus(self.alpha_raw)
        X = torch.zeros(B, 0, self.key_dim, device=device, dtype=dtype)
        V = torch.zeros(B, 0, self.val_dim, device=device, dtype=dtype)
        pos = torch.arange(T, device=device)
        outs = []
        top1s = []
        top1s_h1 = []
        top1s_h2 = []
        eff_hops = self.eval_hops if self.eval_hops is not None else self.hops
        ent_sum, support_sum, beta_eff_sum = 0.0, 0.0, 0.0
        self._cond_raw_sum = 0.0
        self._cond_ridge_sum = 0.0
        self._cond_white_sum = 0.0
        self._ident_err_sum = 0.0
        self._cond_steps = 0
        scores_list = []
        scores_list_h1 = []
        scores_list_h2 = []
        prev_xt = torch.zeros(B, self.d, device=device, dtype=dtype)
        # Fast-whitening running sums (only when the opt-in fast
        # path is on): S1 = sum of stored keys, S2 = sum of k k^T,
        # so cov costs O(k^2) per step instead of O(N k^2).
        fast = self.whiten and self.fast_whiten and not self.track_cond
        if fast:
            S1 = torch.zeros(B, self.key_dim, device=device, dtype=dtype)
            S2 = torch.zeros(B, self.key_dim, self.key_dim,
                             device=device, dtype=dtype)
        for t in range(T):
            xt = x[:, t]
            # Write key binds the PREVIOUS token's state (the key
            # token) to the current token's value — see the
            # correction note in the module docstring.
            k_t = self.key_proj(prev_xt)
            q_t = self.key_proj(xt)
            v_t = self.value_proj(xt) + self.pos_emb(pos[t])
            X = torch.cat([X, k_t.unsqueeze(1)], dim=1)
            if fast:
                S1 = S1 + k_t
                S2 = S2 + torch.einsum("bi,bj->bij", k_t, k_t)
            V = torch.cat([V, v_t.unsqueeze(1)], dim=1)
            # --- Load-adaptive temperature: sharpen with log-load.
            # N = t+1 patterns stored; at N=1 beta_eff == beta.
            N = X.shape[1]
            beta_eff = beta * (1.0 + alpha * math.log2(N))
            # --- Sparse Hopfield read: top-k + renormalise ---
            if self.ablate_read:
                read = torch.zeros(B, self.val_dim, device=device, dtype=dtype)
                top1s.append(torch.zeros(B, dtype=torch.long, device=device))
                top1s_h1.append(torch.zeros(B, dtype=torch.long, device=device))
                top1s_h2.append(torch.zeros(B, dtype=torch.long, device=device))
                scores_list.append(None)
                scores_list_h1.append(None)
                scores_list_h2.append(None)
            else:
                if self.whiten:
                    # Mahalanobis scoring in the store's own
                    # geometry (keys only). Spec: scores =
                    # q~ . K~ / sqrt(d_k), times beta_eff.
                    if fast:
                        # Algebraically identical to the Cholesky
                        # path: W W^T = (Sigma+eps I)^(-1), so
                        # q~ . K~ = (q-mu)^T A^(-1) (x_i-mu).
                        # cov from the running sums, one solve,
                        # then an O(N k) dot — no per-step
                        # Cholesky, no full Kt.
                        N = X.shape[1]
                        mu = S1 / N
                        cov = (S2 - N * mu.unsqueeze(-1)
                               * mu.unsqueeze(1)) / max(N - 1, 1)
                        eye = torch.eye(self.key_dim, device=device,
                                        dtype=dtype)
                        A = cov + self.eps * eye
                        z = torch.linalg.solve(
                            A, (q_t - mu).unsqueeze(-1)).squeeze(-1)
                        scores = (torch.einsum(
                            "bnk,bk->bn", X - mu.unsqueeze(1), z)
                            / math.sqrt(self.key_dim) * beta_eff)
                    else:
                        Kt, qt = self._whiten(X, q_t)
                        scores = (torch.einsum("bnk,bk->bn", Kt, qt)
                                  / math.sqrt(self.key_dim) * beta_eff)
                else:
                    scores = torch.einsum("bnk,bk->bn", X, q_t) * beta_eff
                scores_list.append(scores)
                scores_list_h1.append(scores)
                if self.dense or N <= self.top_k:
                    weights = torch.softmax(scores, dim=-1)
                else:
                    top_vals, top_idx = torch.topk(scores, self.top_k, dim=-1)
                    top_w = torch.softmax(top_vals, dim=-1)
                    weights = torch.zeros_like(scores)
                    weights.scatter_(1, top_idx, top_w)
                with torch.no_grad():
                    top1s.append(weights.argmax(dim=-1))
                    top1s_h1.append(weights.argmax(dim=-1))
                    ent = -(weights.clamp(min=1e-9)
                            * weights.clamp(min=1e-9).log()).sum(-1)
                    ent_sum += float(ent.mean())
                    support_sum += float((weights > 0).float().sum(-1).mean())
                    beta_eff_sum += float(beta_eff.detach())
                read = torch.einsum("bn,bnv->bv", weights, V)
                scores_list_h2.append(None)
                with torch.no_grad():
                    top1s_h2.append(top1s_h1[-1])
            outs.append(self.read_proj(read))
            prev_xt = xt
        n = float(T)
        self.last_support = support_sum / n
        self.last_read_entropy = ent_sum / n
        if self._cond_steps > 0:
            self.last_cond_raw = self._cond_raw_sum / self._cond_steps
            self.last_cond_ridge = self._cond_ridge_sum / self._cond_steps
            self.last_whiten_shrink = self._cond_white_sum / self._cond_steps
            self.last_whiten_identity_err = (
                self._ident_err_sum / self._cond_steps)
        self.last_top1 = torch.stack(top1s, dim=1)
        self.last_top1_hop1 = torch.stack(top1s_h1, dim=1)
        self.last_top1_hop2 = torch.stack(top1s_h2, dim=1)
        self.last_key_spread = self._key_spread(X)
        self.last_beta = float(beta.detach())
        self.last_alpha = float(alpha.detach())
        self.last_beta_eff_mean = beta_eff_sum / n
        self._scores = scores_list
        self._scores_hop1 = scores_list_h1
        self._scores_hop2 = scores_list_h2
        return torch.stack(outs, dim=1)
