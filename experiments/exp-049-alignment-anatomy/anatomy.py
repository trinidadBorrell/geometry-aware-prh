"""exp-049 stage 4 (local): how the LLMs' similarity structure differs from word counts', against vision. COCO c1.

Readers and vision layers: `feats.py`. Vision models trained without captions are averaged unless stated; LLM rows are
the mean over five LLMs (one per family) with min..max. Exploratory: raw scores (mutual 10-NN chance level is
k/(n-1) = 0.002; CKA's null is not subtracted, so CKA rows are compared across readers only).

A. Ranks. Where a reader's 10 neighbours of caption i fall in image i's ranking of all other images (near misses vs
   gross errors), and where image i's 10 visual neighbours fall in the reader's ranking.
B. Mixing. Features [x_A, sqrt(lam) x_B] (both rows unit), cosine = s_A + lam s_B: lam -> 0 lets B only break A's ties,
   lam -> inf is B alone. Mutual 10-NN and CKA (CKA(lam) from five Frobenius products of centred Grams).
C. Spectra. Centred-Gram eigenvalues (participation ratio, top-10/100 shares); swaps: one reader's eigenvectors with
   the other's eigenvalues (top r = min rank), scored by CKA and by mutual 10-NN of the PCA scores (cosine);
   and the cross-validated (5-fold, ridge) R^2 with which each reader predicts each of a vision model's top 50 PCs.
D. Clusters. k-means (K = 20, 80) of each vision model: mutual 10-NN = share of the reader's neighbours inside i's
   cluster x confirmed share among those (+ confirmed outside); CKA's numerator split exactly into a between-cluster
   part (cluster-mean features) and a within part.
E. Hubs. k-occurrence of 10-NN lists: skewness, share of neighbour slots held by the top 1% of captions, and how often
   a hub slot is confirmed by the image side.

    uv run python experiments/exp-049-alignment-anatomy/anatomy.py --stages A,B,C,D,E
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feats as Fe  # noqa: E402

OUT = Fe.RES / "exp-049-alignment-anatomy" / "anatomy"
K = 10
torch.set_num_threads(8)


def centred64(x: torch.Tensor) -> torch.Tensor:
    x = x.double()
    return x - x.mean(0, keepdim=True)


def fro(a: torch.Tensor, b: torch.Tensor) -> float:
    """<A A^T, B B^T> for centred features: ||A^T B||^2 (float64)."""
    return float((a.T @ b).pow(2).sum())


def cka(a: torch.Tensor, b: torch.Tensor) -> float:
    return fro(a, b) / np.sqrt(fro(a, a) * fro(b, b))


def ranks_of(v: torch.Tensor) -> torch.Tensor:
    """[n, n] int32: rank[i, j] = position of j in i's cosine ranking (0 = nearest; self last)."""
    s = v @ v.T
    s.fill_diagonal_(-float("inf"))
    order = s.argsort(dim=1, descending=True)
    r = torch.empty_like(order, dtype=torch.int32)
    r.scatter_(1, order, torch.arange(s.shape[0], dtype=torch.int32).expand_as(order).contiguous())
    return r


class Data:
    def __init__(self):
        t0 = time.time()
        self.rows = Fe.e1_rows()
        self.texts = Fe.texts()
        self.R = {**Fe.lexical(self.texts), **Fe.llms(self.rows)}
        self.V = Fe.vision(self.rows)
        self.n = len(self.texts)
        self.lists = {k: Fe.knn(x, K) for k, x in {**self.R, **self.V}.items()}
        self.vrank = {}
        print(f"data ready {time.time() - t0:.0f}s", flush=True)

    def rank(self, key):
        if key not in self.vrank:
            self.vrank[key] = ranks_of(self.V[key].double() if key in self.V else self.R[key].double())
        return self.vrank[key]


LLM = list(Fe.LLMS)
EMB = [f"{s}_emb" for s in LLM]
READERS = ["counts", "tfidf_wt"]


def agg(vals: dict, keys: list[str]) -> str:
    """'mean (min..max)' over keys."""
    v = np.array([vals[k] for k in keys])
    return f"{v.mean():.4f} ({v.min():.4f}..{v.max():.4f})" if len(v) > 1 else f"{v[0]:.4f}"


def rows_table(head: list[str], res: dict, fmt="{:.4f}") -> list[str]:
    """res[name][col] -> value; LLM and EMB groups averaged."""
    out = ["| reader | " + " | ".join(head) + " |", "|---|" + "---:|" * len(head)]
    groups = [(r, [r]) for r in READERS] + [("LLM layer 0 (5)", EMB), ("LLM best (5)", LLM)]
    for name, keys in groups:
        if not all(k in res for k in keys):
            continue
        out.append(f"| {name} | " + " | ".join(
            (fmt.format(np.mean([res[k][c] for k in keys])) + (f" ({min(res[k][c] for k in keys):.3g}..{max(res[k][c] for k in keys):.3g})" if len(keys) > 1 else ""))
            for c in head) + " |")  # fmt: skip
    return out


# ---------------------------------------------------------------- A. ranks


def stage_a(d: Data) -> list[str]:
    edges = [0, 10, 100, 1000, 2500, d.n]
    labels = ["< 10 (hit)", "10-99", "100-999", "1000-2499", ">= 2500"]
    fwd, back = {}, {}
    for r in READERS + EMB + LLM:
        rr = ranks_of(d.R[r].double())
        for v in Fe.NOCAP:
            pos = d.rank(v).gather(1, d.lists[r]).numpy().ravel()
            h = np.histogram(pos, bins=edges)[0] / pos.size
            fwd.setdefault(r, {}).setdefault("_", []).append(np.r_[h, np.median(pos)])
            posb = rr.gather(1, d.lists[v]).numpy().ravel()
            hb = np.histogram(posb, bins=edges)[0] / posb.size
            back.setdefault(r, {}).setdefault("_", []).append(np.r_[hb, np.median(posb)])
        del rr
    out = ["## A. Ranks\n", "Where each reader's 10 neighbours of caption i fall in image i's ranking (share of neighbour slots; median rank).\n"]
    for title, res in (("forward", fwd), ("backward", back)):
        tab = {r: dict(zip(labels + ["median"], np.mean(v["_"], 0))) for r, v in res.items()}
        if title == "backward":
            out.append("\nWhere image i's 10 visual neighbours fall in the reader's ranking of caption i.\n")
        out += rows_table(labels + ["median"], tab)
    return out


# ---------------------------------------------------------------- B. mixing


LAMS = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0, float("inf")]


def stage_b(d: Data) -> list[str]:
    out = ["\n## B. Mixing\n", "cosine = s_A + lam s_B (concatenated unit features). Mean over the four no-caption vision models; "
           "B = each LLM's best layer, then the mean over five LLMs (min..max).\n"]  # fmt: skip
    cv = {v: centred64(d.V[v]) for v in Fe.NOCAP}
    vv = {v: fro(c, c) for v, c in cv.items()}
    for a in READERS:
        ca = centred64(d.R[a])
        aa = fro(ca, ca)
        av = {v: fro(ca, cv[v]) for v in cv}
        knn_res, cka_res = {}, {}
        for b in LLM:
            cb = centred64(d.R[b])
            bb, ab = fro(cb, cb), fro(ca, cb)
            bv = {v: fro(cb, cv[v]) for v in cv}
            for lam in LAMS:
                if lam == float("inf"):
                    lst = d.lists[b]
                    ck = np.mean([bv[v] / np.sqrt(bb * vv[v]) for v in cv])
                else:
                    z = torch.cat([d.R[a], np.sqrt(lam) * d.R[b]], 1)
                    lst = d.lists[a] if lam == 0 else Fe.knn(z, K)
                    ck = np.mean([(av[v] + lam * bv[v]) / np.sqrt((aa + 2 * lam * ab + lam**2 * bb) * vv[v]) for v in cv])
                knn_res.setdefault(lam, {})[b] = np.mean([Fe.mutual(lst, d.lists[v]).mean() for v in Fe.NOCAP])
                cka_res.setdefault(lam, {})[b] = ck
        out += [f"\nA = {a}\n", "| lam | mutual 10-NN | CKA |", "|---:|---:|---:|"]
        for lam in LAMS:
            out.append(f"| {lam:g} | {agg(knn_res[lam], LLM)} | {agg(cka_res[lam], LLM)} |")
        best = {b: max(LAMS, key=lambda lam: knn_res[lam][b]) for b in LLM}
        gain = {b: knn_res[best[b]][b] - max(knn_res[0.0][b], knn_res[float('inf')][b]) for b in LLM}
        out.append(f"\nBest lam per LLM (10-NN): {best}; gain over the better endpoint: {agg(gain, LLM)}")
    return out


# ---------------------------------------------------------------- C. spectra


def eig(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Eigen-decomposition of the centred Gram via the thin SVD of centred features: (U [n, r], lam [r]) descending."""
    c = centred64(x)
    u, s, _ = torch.linalg.svd(c, full_matrices=False)
    keep = s > s[0] * 1e-6
    return u[:, keep], (s[keep] ** 2)


def stage_c(d: Data) -> list[str]:
    out = ["\n## C. Spectra\n"]
    E = {r: eig(d.R[r]) for r in READERS + LLM + ["qwen_emb"]}
    for v in Fe.VIS:
        E[v] = eig(d.V[v])
    out += ["| representation | rank | participation ratio | top-10 share | top-100 share |", "|---|---:|---:|---:|---:|"]
    for k, (_, lam) in E.items():
        p = lam / lam.sum()
        out.append(f"| {k} | {lam.numel()} | {float(lam.sum() ** 2 / (lam**2).sum()):.1f} | {float(p[:10].sum()):.3f} | {float(p[:100].sum()):.3f} |")

    def score(u, lam, r):
        z = (u[:, :r] * lam[:r].sqrt()).float()
        lst = Fe.knn(F.normalize(z, dim=1), K)
        kn = np.mean([Fe.mutual(lst, d.lists[v]).mean() for v in Fe.NOCAP])
        c = np.mean([cka(z.double(), centred64(d.V[v])) for v in Fe.NOCAP])
        return kn, c

    out += ["\nSwaps (eigenvectors of one, eigenvalues of the other, top r = min rank; flat = all r eigenvalues equal). "
            "Mutual 10-NN of the PCA scores (cosine), CKA; mean over the no-caption vision models.\n",
            "| eigenvectors | eigenvalues | r | mutual 10-NN | CKA |", "|---|---|---:|---:|---:|"]  # fmt: skip
    swap = {}
    for a in READERS:
        ua, la = E[a]
        for b in LLM:
            ub, lb = E[b]
            r = min(la.numel(), lb.numel())
            one = torch.ones(r, dtype=torch.float64)
            for key, (u, lam) in {("A", "A"): (ua, la[:r]), ("A", "B"): (ua, lb[:r]), ("A", "flat"): (ua, one),
                                  ("B", "B"): (ub, lb[:r]), ("B", "A"): (ub, la[:r]), ("B", "flat"): (ub, one)}.items():  # fmt: skip
                swap.setdefault((a,) + key, {})[b] = score(u, lam, r)
            print(f"C swap {a} {b} done", flush=True)
        for (aa, ev, el), v in swap.items():
            if aa != a:
                continue
            name = lambda z: a if z == "A" else ("LLM" if z == "B" else "flat")  # noqa: E731
            out.append(f"| {name(ev)} | {name(el)} | top min-rank | {agg({b: x[0] for b, x in v.items()}, LLM)} | {agg({b: x[1] for b, x in v.items()}, LLM)} |")
    # vision-PC capture
    out += ["\nCross-validated R^2 (5 folds, ridge, lam chosen on the folds' mean) with which a reader predicts a vision "
            "model's principal components, mean over components in each band.\n"]  # fmt: skip
    rng = np.random.default_rng(0)
    folds = np.array_split(rng.permutation(d.n), 5)
    targets, names = [], []
    for v in Fe.NOCAP:
        u, lam = E[v]
        targets.append(u[:, :50])
        names += [(v, j) for j in range(50)]
    Y = torch.cat(targets, 1)  # [n, 200], unit columns, centred
    bands = [(0, 5), (5, 20), (20, 50)]
    res = {}
    for r in READERS + EMB + LLM:
        x = centred64(d.R[r])
        best = None
        for lam_rel in (1e-3, 1e-2, 1e-1, 1.0):
            pred = torch.zeros_like(Y)
            for f in folds:
                tr = np.setdiff1d(np.arange(d.n), f)
                xt, mu = x[tr], x[tr].mean(0)
                xt = xt - mu
                g = xt @ xt.T
                lam = lam_rel * float(g.trace()) / len(tr)
                yt = Y[tr] - Y[tr].mean(0)
                alpha = torch.linalg.solve(g + lam * torch.eye(len(tr), dtype=torch.float64), yt)
                pred[f] = (x[f] - mu) @ (xt.T @ alpha) + Y[tr].mean(0)
            r2 = 1 - ((Y - pred) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
            if best is None or r2.mean() > best.mean():
                best = r2
        res[r] = {f"PC {lo + 1}-{hi}": float(best.view(4, 50)[:, lo:hi].mean()) for lo, hi in bands}
        res[r]["all 50"] = float(best.mean())
        print(f"C ridge {r} done", flush=True)
    out += rows_table([f"PC {lo + 1}-{hi}" for lo, hi in bands] + ["all 50"], res)
    return out


# ---------------------------------------------------------------- D. clusters


def stage_d(d: Data) -> list[str]:
    from sklearn.cluster import KMeans

    out = ["\n## D. Clusters\n"]
    for Kc in (20, 80):
        res = {}
        for v in Fe.NOCAP:
            lab = KMeans(Kc, n_init=4, random_state=0).fit_predict(d.V[v].numpy())
            same_v = torch.tensor(lab).long()
            cv = centred64(d.V[v])
            onehot = F.one_hot(same_v, Kc).double()
            P = onehot / onehot.sum(0, keepdim=True)  # cluster means: P^T x
            pv = onehot @ (P.T @ cv)  # each row replaced by its cluster mean (centred)
            for r in READERS + EMB + LLM:
                lst = d.lists[r]
                inside = (same_v[lst] == same_v[:, None]).double()
                hit = torch.tensor(np.array([[j in s for j in row] for row, s in zip(lst.tolist(), map(set, d.lists[v].tolist()))]), dtype=torch.float64)
                cr = centred64(d.R[r])
                pr = onehot @ (P.T @ cr)
                tot, between = fro(cr, cv), fro(pr, pv)
                norm = np.sqrt(fro(cr, cr) * fro(cv, cv))
                e = res.setdefault(r, {})
                for key, val in {"in cluster": inside.mean(), "confirmed | in": (hit * inside).sum() / inside.sum(),
                                 "confirmed | out": (hit * (1 - inside)).sum() / (1 - inside).sum(), "10-NN": hit.mean(),
                                 "CKA between": between / norm, "CKA within": (tot - between) / norm,
                                 "between share of reader": fro(pr, pr) / fro(cr, cr)}.items():  # fmt: skip
                    e.setdefault(key, []).append(float(val))
        res = {r: {k: np.mean(v) for k, v in e.items()} for r, e in res.items()}
        out += [f"\nK = {Kc} (each vision model's own clusters; mean over the four)\n"]
        out += rows_table(list(next(iter(res.values()))), res)
    return out


# ---------------------------------------------------------------- E. hubs


def stage_e(d: Data) -> list[str]:
    out = ["\n## E. Hubs\n", "k-occurrence N_10 (how often a caption is someone's neighbour). Hub = top 1% by N_10. "
           "Confirmed: neighbour slot also among the image's 10 (mean over no-caption vision models).\n"]  # fmt: skip
    res = {}
    for r in READERS + EMB + LLM + Fe.VIS:
        lst = d.lists[r]
        nk = np.bincount(lst.numpy().ravel(), minlength=d.n)
        hubs = np.argsort(-nk)[: d.n // 100]
        is_hub = np.isin(lst.numpy(), hubs)
        e = {"skew": stats.skew(nk), "max N10": nk.max(), "never a neighbour": (nk == 0).mean(), "hub slots": is_hub.mean()}
        if r not in Fe.VIS:
            hit = np.mean([np.array([[j in s for j in row] for row, s in zip(lst.tolist(), map(set, d.lists[v].tolist()))]) for v in Fe.NOCAP], 0)
            e["confirmed | hub"] = hit[is_hub].mean()
            e["confirmed | other"] = hit[~is_hub].mean()
        res[r] = e
    cols = ["skew", "max N10", "never a neighbour", "hub slots", "confirmed | hub", "confirmed | other"]
    out += rows_table(cols, res)
    out += ["\nVision models: " + "; ".join(f"{v} skew {res[v]['skew']:.1f}, max {res[v]['max N10']}, never {res[v]['never a neighbour']:.3f}" for v in Fe.VIS)]
    for r in ["counts", "qwen"]:
        nk = np.bincount(d.lists[r].numpy().ravel(), minlength=d.n)
        out.append(f"\nTop hubs of {r}: " + " | ".join(f"{nk[i]}: {d.texts[i]}" for i in np.argsort(-nk)[:5]))
    return out


# ---------------------------------------------------------------- F. directions


def ridge_cv(x: torch.Tensor, Y: torch.Tensor, folds) -> torch.Tensor:
    """Out-of-fold ridge predictions of Y [n, m] from features x, lam (relative to the mean Gram diagonal) chosen by total R^2."""
    x = centred64(x)
    n = x.shape[0]
    best, best_r2 = None, -np.inf
    for lam_rel in (1e-3, 1e-2, 1e-1, 1.0):
        pred = torch.zeros_like(Y)
        for f in folds:
            tr = np.setdiff1d(np.arange(n), f)
            mu, ym = x[tr].mean(0), Y[tr].mean(0)
            xt = x[tr] - mu
            g = xt @ xt.T
            alpha = torch.linalg.solve(g + lam_rel * float(g.trace()) / len(tr) * torch.eye(len(tr), dtype=torch.float64), Y[tr] - ym)
            pred[f] = (x[f] - mu) @ (xt.T @ alpha) + ym
        r2 = 1 - float(((Y - pred) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())
        if r2 > best_r2:
            best, best_r2 = pred, r2
    return best, best_r2


def stage_f(d: Data) -> list[str]:
    """What of DINOv2's geometry (top 100 PCs, variance-weighted) the LLMs predict beyond tfidf_wt, and the reverse."""
    from sklearn.feature_extraction.text import CountVectorizer

    out = ["\n## F. Directions one reader adds beyond the other (DINOv2)\n"]
    rng = np.random.default_rng(0)
    folds = np.array_split(rng.permutation(d.n), 5)
    c = centred64(d.V["dinov2g"])
    u, sv, _ = torch.linalg.svd(c, full_matrices=False)
    Y = u[:, :100] * sv[:100]
    pT, r2T = ridge_cv(d.R["tfidf_wt"], Y, folds)
    pL, pTL, r2s = [], [], {}
    for b in LLM:
        p1, r1 = ridge_cv(d.R[b], Y, folds)
        p2, r2 = ridge_cv(torch.cat([d.R["tfidf_wt"], d.R[b]], 1), Y, folds)
        pL.append(p1), pTL.append(p2)
        r2s[b] = (r1, r2)
        print(f"F {b} done", flush=True)
    pL, pTL = torch.stack(pL).mean(0), torch.stack(pTL).mean(0)
    out.append(f"CV R^2 of DINOv2's top-100 PC scores: tfidf_wt {r2T:.3f}; LLMs " + ", ".join(f"{b} {v[0]:.3f}" for b, v in r2s.items())
               + "; tfidf_wt + LLM " + ", ".join(f"{b} {v[1]:.3f}" for b, v in r2s.items()))
    cv = CountVectorizer(lowercase=True, binary=True, min_df=20, stop_words="english")
    xw = cv.fit_transform(d.texts).tocsc()
    words = cv.get_feature_names_out()
    nw = np.asarray(xw.sum(0)).ravel()
    for name, diff in (("LLM adds beyond tfidf_wt", pTL - pT), ("tfidf_wt adds beyond LLM", pTL - pL)):
        dc = diff - diff.mean(0)
        uu, ss, _ = torch.linalg.svd(dc, full_matrices=False)
        share = (ss**2 / (ss**2).sum()).numpy()
        out.append(f"\n### {name}: energy {float((dc**2).sum() / ((Y - Y.mean(0))**2).sum()):.3f} of DINOv2's top-100 variance; "
                   f"first directions take {', '.join(f'{x:.2f}' for x in share[:5])}\n")
        for j in range(3):
            sc = (uu[:, j] * ss[j]).numpy()
            per_word = np.asarray(xw.T @ sc).ravel() / nw
            z = (per_word - sc.mean()) / (sc.std() / np.sqrt(nw))
            hi, lo = np.argsort(-z)[:12], np.argsort(z)[:12]
            out.append(f"- direction {j + 1}: (+) " + ", ".join(words[hi]) + " | (-) " + ", ".join(words[lo]))
            out.append("  - (+) " + " / ".join(d.texts[i] for i in np.argsort(-sc)[:3]))
            out.append("  - (-) " + " / ".join(d.texts[i] for i in np.argsort(sc)[:3]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stages", default="A,B,C,D,E")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d = Data()
    for s in a.stages.split(","):
        t0 = time.time()
        lines = {"A": stage_a, "B": stage_b, "C": stage_c, "D": stage_d, "E": stage_e, "F": stage_f}[s](d)
        (OUT / f"stage_{s}.md").write_text("\n".join(lines), encoding="utf-8")
        print("\n".join(lines), flush=True)
        print(f"[stage {s}: {time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
