"""Leakage-free rank-consistent multi-feature ensemble (RCME) for FR-IQA.

Everything that is learned (dense-block Ridge meta-features, scaler, base regressors,
rank-MLP early stopping, fusion weights) is fitted on the training portion only, with
reference-disjoint (grouped) inner folds.
"""
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
from scipy.stats import spearmanr, pearsonr, rankdata
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import QuantileTransformer
from sklearn.linear_model import Ridge, BayesianRidge, HuberRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
import os
NJ = int(os.environ.get('N_JOBS', 6))  # CPU threads per model (keeps the laptop responsive)
torch.set_num_threads(NJ)
GROUPS = ('pix', 'dfr', 'nr', 'clip', 'dino', 'col', 'err')  # 'vgg' is evaluated as an ablation only
# feature-view heads: extra learners restricted to subsets of the groups (decorrelated errors)
VIEWS = {
    'hand': ('pix', 'col', 'err'),
    'fid': ('pix', 'dfr', 'col', 'err'),
    'fid+dino': ('pix', 'dfr', 'col', 'err', 'dino'),
    'XGBoost:hand': ('pix', 'col', 'err'),
    'XGBoost:fid': ('pix', 'dfr', 'col', 'err'),
    'SVR:fid': ('pix', 'dfr', 'col', 'err'),
}


def score(p, y):
    s, pl = spearmanr(p, y)[0], pearsonr(p, y)[0]
    return 0.6 * s + 0.4 * pl


def base_models(seed=0):
    return {
        'CatBoost': CatBoostRegressor(iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=5.0,
                                      random_seed=seed, verbose=False, thread_count=NJ),
        'XGBoost': xgb.XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.03, subsample=0.8,
                                    colsample_bytree=0.8, random_state=seed, n_jobs=NJ),
        'LightGBM': lgb.LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=15, subsample=0.8,
                                      subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=NJ),
        'SVR': SVR(kernel='rbf', C=5.0, gamma='scale', epsilon=0.05, cache_size=2000),
        'Ridge': Ridge(alpha=10.0),
        'BayesRidge': BayesianRidge(),
        'KNN': KNeighborsRegressor(n_neighbors=15, weights='distance'),
        'RF': RandomForestRegressor(n_estimators=300, max_depth=12, random_state=seed, n_jobs=NJ),
        'ExtraTrees': ExtraTreesRegressor(n_estimators=300, max_depth=12, random_state=seed, n_jobs=NJ),
        'Huber': HuberRegressor(max_iter=500),
    }


# ----------------------------------------------------------------------------- rank MLP
class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.15),
                                 nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_rank_mlp(X, y, g, seed=0, epochs=250, lam_rank=0.8, lam_mse=0.25, patience=30, bs=256):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    ug = np.unique(g)
    val_g = set(rng.choice(ug, max(1, int(round(0.15 * len(ug)))), replace=False))
    va = np.array([x in val_g for x in g])
    mu, sd = y[~va].mean(), y[~va].std() + 1e-8
    Xt = torch.tensor(X[~va], dtype=torch.float32, device=DEVICE)
    yt = torch.tensor((y[~va] - mu) / sd, dtype=torch.float32, device=DEVICE)
    Xv = torch.tensor(X[va], dtype=torch.float32, device=DEVICE)
    model = MLP(X.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state, bad = -1e9, None, 0
    n = len(yt)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            p, t = model(Xt[idx]), yt[idx]
            dp, dt = p[:, None] - p[None, :], t[:, None] - t[None, :]
            mask = dt.abs() > 1e-6
            l_rank = nn.functional.softplus(-dp * torch.sign(dt))[mask].mean() if mask.any() else p.sum() * 0
            loss = lam_mse * nn.functional.mse_loss(p, t) + lam_rank * l_rank
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = model(Xv).cpu().numpy()
        sc = score(pv, y[va])
        if sc > best + 1e-5:
            best, bad = sc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return (model, mu, sd)


def predict_rank_mlp(pack, X):
    model, mu, sd = pack
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32, device=DEVICE)).cpu().numpy() * sd + mu


# ----------------------------------------------------------------------------- pipeline
def select(data, groups):
    cols = [i for i, n in enumerate(data['names']) if n.split('_')[0] in groups]
    dense = [k for k in data['dense'] if k.split('_')[0] in groups]
    return cols, dense


def meta_features(Dtr, ytr, gtr, alpha=None, n_splits=5):
    """OOF Ridge predictions for the training rows + a full-fit model for new rows."""
    oof = np.zeros(len(ytr))
    nf = min(n_splits, len(np.unique(gtr)))
    mu, sd = Dtr.mean(0), Dtr.std(0) + 1e-6
    Ztr = (Dtr - mu) / sd
    a = alpha if alpha is not None else float(Dtr.shape[1])
    for tr, va in GroupKFold(nf).split(Ztr, ytr, gtr):
        oof[va] = Ridge(alpha=a).fit(Ztr[tr], ytr[tr]).predict(Ztr[va])
    return oof, (mu, sd, Ridge(alpha=a).fit(Ztr, ytr))


def meta_apply(pack, Dap):
    mu, sd, r = pack
    return r.predict((Dap - mu) / sd)


class RCME:
    def __init__(self, groups=GROUPS, heads=None, fusion='bagged', use_meta=True, use_rank=True, seed=0,
                 bound=0.35, l2=0.15, inner=None, views=None):
        self.inner = inner or int(os.environ.get('INNER_FOLDS', 3))
        self.views = VIEWS if views is None else views  # extra heads on group subsets ({} disables)
        self.groups, self.heads, self.fusion = groups, heads, fusion
        self.use_meta, self.use_rank, self.seed, self.bound, self.l2 = use_meta, use_rank, seed, bound, l2

    # -- level-1: features -> per-head predictions
    def _fit_level1(self, X, D, y, g):
        st = {}
        feats = [X]
        st['dense_keys'] = list(D.keys()) if self.use_meta else []
        st['meta'] = {}
        for k in st['dense_keys']:
            oof, st['meta'][k] = meta_features(D[k], y, g)
            feats.append(oof[:, None])
        F = np.hstack(feats)
        st['qt'] = QuantileTransformer(n_quantiles=min(1000, len(y)), output_distribution='normal',
                                       random_state=self.seed).fit(F)
        Z = np.clip(st['qt'].transform(F), -5, 5)
        pool = base_models(self.seed)
        names = self.heads or (list(pool) + (['RankMLP'] if self.use_rank else []))
        st['models'] = {}
        for n in names:
            if n == 'RankMLP':
                st['models'][n] = fit_rank_mlp(Z, y, g, seed=self.seed)
            else:
                st['models'][n] = clone(pool[n]).fit(Z, y)
        for vn, vg in self.views.items():
            # view key 'Learner:name' (Learner in the pool; plain 'name' means CatBoost)
            learner, _, short = vn.rpartition(':')
            learner = learner or 'CatBoost'
            vi = self._view_idx(vg)
            if len(vi):
                key = f'{learner}:{short}' if learner != 'CatBoost' else f'CB:{short}'
                st['models'][key] = (vi, clone(pool[learner]).fit(Z[:, vi], y))
                names = names + [key]
        st['names'] = names
        return st

    def _view_idx(self, vg):
        return np.array([j for j, gr in enumerate(self.fgroups) if gr in vg], dtype=int)

    def _predict_level1(self, st, X, D):
        feats = [X]
        for k in st['dense_keys']:
            feats.append(meta_apply(st['meta'][k], D[k])[:, None])
        Z = np.clip(st['qt'].transform(np.hstack(feats)), -5, 5)
        P = np.zeros((len(Z), len(st['names'])))
        for j, n in enumerate(st['names']):
            m = st['models'][n]
            if n == 'RankMLP':
                P[:, j] = predict_rank_mlp(m, Z)
            elif isinstance(m, tuple) and not n == 'RankMLP':
                P[:, j] = m[1].predict(Z[:, m[0]])
            else:
                P[:, j] = m.predict(Z)
        return P

    def _opt_weights(self, P, y):
        K = P.shape[1]
        u = np.ones(K) / K
        Pz = (P - P.mean(0)) / (P.std(0) + 1e-8) * y.std() + y.mean()

        def loss(w):
            p = Pz @ w
            return -(0.6 * spearmanr(p, y)[0] + 0.4 * pearsonr(p, y)[0]) + self.l2 * np.sum((w - u) ** 2)

        res = minimize(loss, u, method='SLSQP', bounds=[(0, self.bound)] * K,
                       constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}], options={'maxiter': 200})
        w = np.clip(res.x, 0, None)
        return w / w.sum()

    def _greedy_weights(self, P, y, iters=50, mask=None):
        """Forward ensemble selection with replacement (Caruana et al., 2004) on the
        reference-disjoint OOF predictions, maximising 0.6*SROCC + 0.4*PLCC directly
        (the rank term has zero gradient, so gradient-based weight optimisation stalls).
        Returns the weights of the best-scoring prefix of the selection path."""
        K = P.shape[1]
        allowed = np.arange(K) if mask is None else np.where(mask)[0]
        Pz = (P - P.mean(0)) / (P.std(0) + 1e-8)
        unit = lambda v: (v - v.mean(0)) / np.linalg.norm(v - v.mean(0), axis=0)
        yr, yu = unit(rankdata(y)), unit(y)  # SROCC is the correlation of ranks; all candidates are scored at once
        counts, cur = np.zeros(K), np.zeros(len(y))
        best, best_counts = -np.inf, None
        for t in range(iters):
            n = counts.sum()
            C = (cur[:, None] * n + Pz[:, allowed]) / (n + 1)
            cand = 0.6 * (yr @ unit(rankdata(C, axis=0))) + 0.4 * (yu @ unit(C))
            k = int(np.argmax(cand))
            counts[allowed[k]] += 1
            cur = C[:, k]
            if cand[k] > best + 1e-6:
                best, best_counts = cand[k], counts.copy()
        return best_counts / best_counts.sum()

    def _bagged_greedy_weights(self, P, y, g, bags=25, frac=0.7, iters=50):
        """Bagged ensemble selection (Caruana et al., 2006): greedy selection on random
        subsets of the training references, weights averaged over bags. Reduces the
        over-fitting of plain greedy selection on small databases."""
        rng = np.random.RandomState(self.seed)
        ug = np.unique(g)
        W = np.zeros(P.shape[1])
        for _ in range(bags):
            sel = set(rng.choice(ug, max(2, int(round(frac * len(ug)))), replace=False))
            mk = np.array([x in sel for x in g])
            W += self._greedy_weights(P[mk], y[mk], iters=iters)
        return W / W.sum()

    def fit(self, data, idx):
        cols, dkeys = select(data, self.groups)
        X, y, g = data['X'][idx][:, cols], data['y'][idx], data['groups'][idx]
        D = {k: data['dense'][k][idx] for k in dkeys}
        self.cols, self.dkeys = cols, dkeys
        # group of every level-1 input column (scalar features, then one meta-feature per dense block)
        self.fgroups = [data['names'][c].split('_')[0] for c in cols] + \
                       ([k.split('_')[0] for k in dkeys] if self.use_meta else [])
        self.l1 = self._fit_level1(X, D, y, g)
        K = len(self.l1['names'])
        if self.fusion in ('opt', 'greedy', 'bagged') and K > 1:
            oof = np.zeros((len(y), K))
            for tr, va in GroupKFold(self.inner).split(X, y, g):
                st = self._fit_level1(X[tr], {k: v[tr] for k, v in D.items()}, y[tr], g[tr])
                oof[va] = self._predict_level1(st, X[va], {k: v[va] for k, v in D.items()})
            self.oof = oof
            if self.fusion == 'bagged':
                self.w = self._bagged_greedy_weights(oof, y, g)
            elif self.fusion == 'greedy':
                self.w = self._greedy_weights(oof, y)
            else:
                self.w = self._opt_weights(oof, y)
            self.oof_y, self.oof_g = y, g
            self.norm = (oof.mean(0), oof.std(0) + 1e-8, y.mean(), y.std())
        else:
            self.w = np.ones(K) / K
            self.norm = None
        return self

    def predict(self, data, idx, return_heads=False):
        X = data['X'][idx][:, self.cols]
        D = {k: data['dense'][k][idx] for k in self.dkeys}
        P = self._predict_level1(self.l1, X, D)
        if self.norm is not None:
            m, s, ym, ys = self.norm
            p = ((P - m) / s * ys + ym) @ self.w
        else:
            p = P @ self.w
        return (p, P) if return_heads else p
