import argparse
import copy
import gc
import inspect
import itertools
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from scipy.interpolate import CubicSpline
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from tasks import TASK_NAMES, get_task


# Defaults for --model-a (source) / --model-b (target); run(..., model_a=, model_b=) overrides both.
MODEL_A = "meta-llama/Meta-Llama-3.1-8B"  # Model A
# MODEL_B = "Qwen/Qwen3-8B-Base"            # Model B
MODEL_B = "meta-llama/Llama-3.1-70B"
LAYER_FRAC = 0.875
BATCH = 32          # prompts per forward pass; set from --batch-size in run()


# --------------------------------------------------------------------------------------
# Model / data plumbing (unchanged)
# --------------------------------------------------------------------------------------
def resolve_quant(quant, name):
    """auto: 4-bit for 70B-class checkpoints (bf16 weights ~141 GB), bf16 otherwise."""
    if quant == "auto":
        return "4bit" if "70b" in name.lower() else "none"
    return quant


def load(name, device=0, quant="none"):
    """
    quant: none (bf16) | 8bit | 4bit (NF4). Weights go to GPU `device` only ({"": device}); if they do not fit
    this raises an OOM instead of silently offloading to CPU, which would make the sweep impractically slow.
    Hooks on model.model.layers[i] work unchanged on quantized models; centroids, graphs and steering all come from
    the SAME (quantized) model, so they stay self-consistent.
    """
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(torch_dtype=torch.bfloat16, device_map={"": device})
    if quant == "4bit":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True)
    elif quant == "8bit":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForCausalLM.from_pretrained(name, **kw).eval()
    return tok, model


def _cache_kw(model):
    """Name of the forward() argument that takes the KV cache (renamed `cache` in newer transformers)."""
    return "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"


def _keep_kw(model):
    """Ask the LM head for the last position only: the full (B, T, vocab) logits are ~1 GB per 32-prompt batch."""
    params = inspect.signature(model.forward).parameters
    for k in ("logits_to_keep", "num_logits_to_keep"):   # name depends on the transformers version
        if k in params:
            return {k: 1}
    return {}


def layer_index(model, frac=LAYER_FRAC):
    """Index of the decoder layer at depth `frac` (1.0 -> last layer; its output is pre final-norm)."""
    n = model.config.num_hidden_layers
    return min(int(frac * n), n - 1)


def concept_token_ids(tok, answer_strings):
    """First token of each concept's answer string; these are the tokens whose probabilities are read out."""
    ids = []
    for s in answer_strings:
        t = tok.encode(s, add_special_tokens=False)
        if len(t) != 1:
            print(f"[warn] {s!r} is {len(t)} tokens in this tokenizer; using the first")
        ids.append(t[0])
    assert len(set(ids)) == len(ids), f"concept first-tokens collide: {dict(zip(answer_strings, ids))}"
    return torch.tensor(ids)


@torch.no_grad()
def run_model(tok, model, texts, layer, concept_ids, batch_size=None):
    """
    Returns
      acts:  (N, d)  residual stream after decoder layer `layer`, at the last token
      probs: (N, n)  P(first token = concept m's token), from the full-vocab softmax (rows sum to <= 1)
    """
    batch_size = batch_size or BATCH
    store = {}

    def hook(_module, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        store["h"] = h[:, -1, :].float().cpu()

    handle = model.model.layers[layer].register_forward_hook(hook)
    acts, probs = [], []
    try:
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True).to(model.device)
            logits = model(**enc, use_cache=False, **_keep_kw(model)).logits[:, -1, :].float()
            acts.append(store["h"])
            probs.append(torch.softmax(logits, -1)[:, concept_ids.to(logits.device)].cpu())
    finally:
        handle.remove()
    return torch.cat(acts), torch.cat(probs)


def gate(probs, answers):
    """Accuracy over the n concept tokens, and mean probability mass on them ('other' = 1 - mass)."""
    acc = (probs.argmax(-1) == torch.as_tensor(answers)).float().mean().item()
    mass = probs.sum(-1).mean().item()
    return acc, mass


def centroids(acts, answers, n):
    """(n, d): mean activation over prompts whose correct ANSWER is concept m."""
    answers = torch.as_tensor(answers)
    return torch.stack([acts[answers == m].mean(0) for m in range(n)])


class DiffMeans:
    """
    Difference-of-means linear baseline: u = unit(mean(acts | pos concepts) - mean(acts | neg concepts)).
    s[m] = c_m . u is concept m's coordinate along u; steering x -> y moves the u-coordinate from s[x] to s[y].
    """

    def __init__(self, acts, answers, neg_ids, pos_ids, cents):
        answers = torch.as_tensor(answers)
        pos = torch.isin(answers, torch.as_tensor(list(pos_ids)))
        neg = torch.isin(answers, torch.as_tensor(list(neg_ids)))
        v = acts[pos].mean(0) - acts[neg].mean(0)
        self._set(v, cents)

    def _set(self, v, cents):
        v = torch.as_tensor(v, dtype=torch.float32)
        cents = torch.as_tensor(cents, dtype=torch.float32)
        self.raw_norm = v.norm().item()
        self.u = (v / v.norm()).float()
        self.s = (cents.float() @ self.u).numpy()        # (n,)

    @classmethod
    def from_vector(cls, v, cents):
        """A DiffMeans whose direction is a given vector v (e.g. A's DiM transported into B by rho-CCA);
        s[m] = cents[m] . unit(v)."""
        self = cls.__new__(cls)
        self._set(v, cents)
        return self


# --------------------------------------------------------------------------------------
# Concept graph: hard-coded ring, or mutual-kNN on centroid similarity   (numpy only)
# --------------------------------------------------------------------------------------
def default_k(task):
    """
    K for the mKNN graph: the task's ground-truth number of neighbours per concept (task.k; months ring -> 2,
    imdb chain -> 2). Tasks without one fall back to ceil(log2(n)). Clamped to [2, n-1].
    """
    n = task.n
    if task.k is not None:
        return min(task.k, n - 1)
    return int(min(max(2, np.ceil(np.log2(n))), n - 1))


def unique_shortest_route(adj, x, y):
    """The shortest route x -> y in `adj` if it is unique, else None (e.g. the two equal arcs of a ring)."""
    D = shortest_path(csr_matrix(adj), directed=False, unweighted=True)
    if not np.isfinite(D[x, y]):
        return None
    route, cur = [x], x
    while cur != y:
        nxt = [j for j in np.nonzero(adj[cur])[0] if D[j, y] == D[cur, y] - 1]
        if len(nxt) != 1:
            return None
        cur = int(nxt[0])
        route.append(cur)
    return route


def centroid_similarity(cents):
    """Cosine similarity between mean-centred centroids (the shared mean would otherwise dominate)."""
    C = (cents.cpu().numpy() if torch.is_tensor(cents) else np.asarray(cents)).astype(np.float64)
    C = C - C.mean(0, keepdims=True)
    C = C / np.clip(np.linalg.norm(C, axis=1, keepdims=True), 1e-12, None)
    return C @ C.T


def _connect_components(A, S):
    """Add the most-similar cross-component edge until the graph is connected. Returns (A_union, aug_mask)."""
    A, aug = A.copy(), np.zeros_like(A)
    while True:
        n_comp, lab = connected_components(csr_matrix(A), directed=False)
        if n_comp == 1:
            return A, aug
        cross = lab[:, None] != lab[None, :]
        i, j = np.unravel_index(np.argmax(np.where(cross, S, -np.inf)), S.shape)
        A[i, j] = A[j, i] = aug[i, j] = aug[j, i] = 1


def mutual_knn_graph(cents, k, connect=True):
    """
    Undirected graph with edge i-j iff j is in kNN(i) AND i is in kNN(j) under centroid cosine similarity.
    Mutual kNN can leave nodes isolated or the graph disconnected; with connect=True the most similar
    cross-component edges are added until every pair has a route.
    Returns (A_union, similarity, aug): A_union = mutual edges + artificial edges (used for routing);
    aug = 0/1 mask of ONLY the artificial edges, so the pure mutual-kNN graph is A_union - aug.
    """
    S = centroid_similarity(cents)
    n = S.shape[0]
    S_off = S.copy()
    np.fill_diagonal(S_off, -np.inf)
    nn = np.argsort(-S_off, axis=1)[:, :k]
    knn = np.zeros((n, n), dtype=bool)
    knn[np.arange(n)[:, None], nn] = True
    A = (knn & knn.T).astype(np.uint8)
    aug = np.zeros_like(A)
    if connect:
        A, aug = _connect_components(A, S_off)
    return A, S, aug


def knn_directed(cents, k):
    """(n, n) bool, row i = the k nearest neighbours of i (out-edges). Mutual edges are knn & knn.T."""
    S = centroid_similarity(cents)
    np.fill_diagonal(S, -np.inf)
    nn = np.argsort(-S, axis=1)[:, :k]
    knn = np.zeros(S.shape, dtype=bool)
    knn[np.arange(S.shape[0])[:, None], nn] = True
    return knn


def joint_graph(A_a, A_b):
    """Edges present in BOTH models' graphs (mKNN-A+B). May be disconnected; saved for analysis only."""
    return (A_a.astype(bool) & A_b.astype(bool)).astype(np.uint8)


def graph_routes(adj, pairs):
    """Fewest-hop route (list of node ids, source first) for each (x, y) in pairs."""
    _, pred = shortest_path(csr_matrix(adj), method="D", directed=False, unweighted=True, return_predecessors=True)
    routes = []
    for x, y in pairs:
        r, cur = [y], y
        while cur != x:
            cur = pred[x, cur]
            assert cur >= 0, f"no route {x}->{y}; graph is disconnected"
            r.append(int(cur))
        routes.append(r[::-1])
    return routes


def save_graph(adj, path, sim=None, aug=None):
    """adj saved as given. With aug (artificial-edge mask): `path` holds the PURE mutual-kNN edges, plus
    `_augmented.npy` (artificial edges only) and `_connected.npy` (union, what routing uses)."""
    if aug is None:
        np.save(path, adj)
    else:
        np.save(path, adj - aug)
        np.save(path.replace(".npy", "_augmented.npy"), aug)
        np.save(path.replace(".npy", "_connected.npy"), adj)
    if sim is not None:
        np.save(path.replace(".npy", "_similarity.npy"), sim)


# --------------------------------------------------------------------------------------
# Manifold: PCA subspace + spline along a route of centroids   (numpy only)
# --------------------------------------------------------------------------------------
class Manifold:
    """
    PCA is fit on the prompt activations (as in the paper; centroids alone give at most n-1 components),
    centroids are projected into it, and a cubic spline through the centroids on a route gives the path.
    z_at(route, f) are PCA coordinates at fraction f in [0, 1] along the route (f=0 source, f=1 target).
    """

    def __init__(self, cents, acts=None, n_pca=8):
        C = (cents.cpu().numpy() if torch.is_tensor(cents) else np.asarray(cents)).astype(np.float64)
        fit_on = C if acts is None else (acts.cpu().numpy() if torch.is_tensor(acts) else np.asarray(acts)).astype(np.float64)
        self.pca = PCA(n_components=n_pca).fit(fit_on)
        self.W = self.pca.components_.astype(np.float32)   # (k, d)
        self.mu = self.pca.mean_.astype(np.float32)        # (d,)
        self.Z = self.pca.transform(C)                     # (n, k) centroid coordinates
        Cc = C - C.mean(0)
        recon = (C - self.pca.mean_) @ self.pca.components_.T @ self.pca.components_ + self.pca.mean_
        Rc = recon - recon.mean(0)
        self.captured = 1 - ((Cc - Rc) ** 2).sum() / (Cc ** 2).sum()   # centroid variance inside the subspace
        self._splines = {}

    def z_at(self, route, f):
        key = tuple(route)
        if key not in self._splines:
            self._splines[key] = CubicSpline(np.arange(len(route)), self.Z[list(route)])
        return self._splines[key](f * (len(route) - 1))


# --------------------------------------------------------------------------------------
# rho-CCA route transfer: A's centroids along A's route, carried into B by rho-CCA, splined in B
# --------------------------------------------------------------------------------------
RHO_CCA_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rho-CCA", "src")


def _rho_cca():
    """Import rho_cca: the installed package if present, else the in-repo copy (rho-CCA/src)."""
    try:
        import rho_cca
    except ImportError:
        sys.path.insert(0, os.path.abspath(RHO_CCA_SRC))
        import rho_cca
    return rho_cca


def fit_pair_rho_cca(acts_a, acts_b, model_a, model_b, layer_a, layer_b, n_pca, eta=0.01):
    """
    Fit rho-CCA on paired, UNLABELLED last-token activations: row i of acts_a and acts_b is the same prompt run
    through A and B. Every prompt is a training row (no labels enter the fit; B's own PCA in Manifold is fit on the
    same prompts). n_pca: PCA width on each side before CCA (rho-CCA clamps it to n_rows - 1).
    """
    rc = _rho_cca()
    A, B = _np(acts_a).astype(np.float64), _np(acts_b).astype(np.float64)
    assert A.shape[0] == B.shape[0], "rho-CCA needs the same prompts on both sides"
    ea = rc.Endpoint(model_a, "main", int(layer_a), "resid_post", "last_token", A.shape[1])
    eb = rc.Endpoint(model_b, "main", int(layer_b), "resid_post", "last_token", B.shape[1])
    ids = tuple(f"prompt-{i}" for i in range(A.shape[0]))
    bare = rc.PairedDataset(rc.FeatureTable(ea, ids, ids, A), rc.FeatureTable(eb, ids, ids, B))
    split = rc.Split(train_ids=ids, validation_ids=(), test_ids=(), group_by_sample=tuple((i, i) for i in ids),
                     seed=None, fingerprint=bare.fingerprint(),
                     method="all prompts; unlabelled paired activations")
    data = rc.PairedDataset(bare.source, bare.partner, split)
    return rc.fit_rho_cca(rc.ModelPair(ea, eb), data, config=rc.RhoCCAConfig(eta=eta, pca_components=n_pca))


class TransportedManifold(Manifold):
    """
    A's concept centroids carried into B's residual space by a rho-CCA fit, with the Manifold interface (W, mu,
    Z, z_at) so steer_manifold_additive / steer_manifold_replace / steer_manifold_route_transfer use it unchanged.

      transported centroid   p_m = mu_B + (c^A_m - mu_A) F_A G_B,   G_B = pinv(F_B)   (minimum-norm decoder)
      subspace               W = orthonormal basis of the decoder's range (row space of G_B) in B
      path                   cubic spline through W (p_m - mu_B) along the route, as in Manifold

    additive: h += (path(f) - path(0)) W. The means cancel, so this is pure displacement transport v_A F_A G_B,
              rho-CCA's convention (no intercept).
    replace:  the W-coordinates of h are set to path(f): uses the affine anchors mu_A, mu_B (the rho-CCA training
              means, unlabelled), never B's concept labels.
    Nothing here uses B's centroids; they are only passed to agreement() as a diagnostic.
    """

    def __init__(self, fit, cents_a, weights="reliability", rank_tol=1e-8):
        if fit.source_space.mean is None or fit.partner_space.mean is None:
            raise ValueError("TransportedManifold needs a rho-CCA fit with PCA (pca_components) for the means")
        F_A = fit.linear_factor(fit.source, weights=weights)          # (d_A, k)
        F_B = fit.linear_factor(fit.partner, weights=weights)         # (d_B, k)
        G_B = np.linalg.pinv(F_B, rcond=rank_tol)                     # (k, d_B)
        mu_A, mu_B = fit.source_space.mean, fit.partner_space.mean
        C = _np(cents_a).astype(np.float64)
        self.F_A, self.G_B = F_A, G_B
        self.z_cca = (C - mu_A) @ F_A                                  # (n, k) rho-CCA coordinates of A's centroids
        self.points = mu_B + self.z_cca @ G_B                          # (n, d_B) transported centroids
        U, sv, _ = np.linalg.svd(G_B.T, full_matrices=False)
        U = U[:, sv > rank_tol * sv.max()]                             # (d_B, r) orthonormal range of the decoder
        self.W = U.T.astype(np.float32)
        self.mu = mu_B.astype(np.float32)
        self.Z = (self.points - mu_B) @ U                              # (n, r)
        self.rho, self.weights = fit.rho.copy(), fit.weights.copy()
        self.captured = float("nan")
        self._splines = {}

    def transport(self, v_a):
        """A displacement in A -> B: v_A F_A G_B (no means, no intercept; rho-CCA's transport convention)."""
        return _np(v_a).astype(np.float64) @ self.F_A @ self.G_B

    def agreement(self, cents_b):
        """Diagnostic only: per-concept cosine between transported and B's native centroids, both centred over
        concepts (1 = A's concept geometry lands exactly where B puts it, up to scale)."""
        T = self.points - self.points.mean(0)
        N = _np(cents_b).astype(np.float64)
        N = N - N.mean(0)
        return (T * N).sum(1) / np.clip(np.linalg.norm(T, axis=1) * np.linalg.norm(N, axis=1), 1e-12, None)


# --------------------------------------------------------------------------------------
# Behavior manifold (paper, sec 2.2 / 3.2): output distributions over the n concept tokens + "other",
# averaged per correct answer, sqrt-embedded (Hellinger), joined by a cubic spline through the concepts at their
# task positions: periodic for a ring task (months), open (natural boundary conditions) otherwise (imdb).
# --------------------------------------------------------------------------------------
def with_other(P):
    """(..., n) concept-token probabilities -> (..., n+1) with the 'other' class = 1 - sum."""
    P = np.asarray(P, dtype=np.float64)
    return np.concatenate([P, np.clip(1 - P.sum(-1, keepdims=True), 0, None)], -1)


def behavior_grid(probs, answers, task, n_grid=1440):
    """
    probs: (N, n) UNINTERVENED concept-token probabilities; answers: (N,) correct concept ids.
    Returns G (n_grid, n+1): unit vectors sqrt(q(theta)) along the manifold. theta runs over the task positions:
    [p_0, p_0 + period) for a periodic task, [p_0, p_{n-1}] otherwise (imdb: star values 1..10).
    q = (spline value)^2, renormalised, so G is a valid point on the Hellinger sphere.
    """
    P1 = with_other(_np(probs))
    ans = np.asarray(answers)
    H = np.sqrt(np.stack([P1[ans == m].mean(0) for m in range(task.n)]))      # (n, n+1) Hellinger centroids
    pos = task.positions
    assert np.all(np.diff(pos) > 0), "behavior_grid needs strictly increasing concept positions"
    if task.periodic:
        cs = CubicSpline(np.append(pos, pos[0] + task.period), np.vstack([H, H[:1]]), bc_type="periodic")
        S = cs(np.linspace(pos[0], pos[0] + task.period, n_grid, endpoint=False))
    else:
        cs = CubicSpline(pos, H, bc_type="natural")
        S = cs(np.linspace(pos[0], pos[-1], n_grid))
    q = S ** 2
    q /= q.sum(-1, keepdims=True)
    return np.sqrt(q)


def bc_distance(P13, G):
    """d_BC(p, M) = -log max_theta sum_i sqrt(p_i) sqrt(q_i(theta)).  P13: (..., n+1), G: (n_grid, n+1)."""
    bc = np.sqrt(P13) @ G.T
    return -np.log(np.clip(bc.max(-1), 1e-12, 1.0))


# --------------------------------------------------------------------------------------
# Steering. One hook helper, four public methods: {linear, manifold} x {additive, replace}
# --------------------------------------------------------------------------------------
class PrefixedPrompts:
    """
    Prompts with the key-value cache of everything EXCEPT the last token already computed (one pass, no edit).
    The steering edit only touches the last position's residual, and causal attention means earlier positions never
    see it, so every (route, f) needs just a one-token forward against this cache instead of a full-prompt forward.
    Cache size ~ n_prompts * (T-1) * per-token KV (Llama-70B: ~0.31 MB/token). The cache is independent of the
    steering layer. It is cropped back after each use so it can be reused.
    """

    def __init__(self, tok, model, texts, batch_size=None):
        batch_size = batch_size or BATCH
        self.batches = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True).to(model.device)
                ids, mask = enc["input_ids"], enc["attention_mask"]
                plen = ids.shape[1] - 1
                # base model only (no lm_head); no hook is registered yet, so nothing is edited here
                out = model.model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], use_cache=True)
                cache = out.past_key_values if hasattr(out, "past_key_values") else out.cache
                self.batches.append((cache, ids[:, -1:], mask, plen))


@torch.no_grad()
def _steer(tok, model, texts, layer, edit, concept_ids, batch_size=None):
    """
    Apply edit(h_last) -> h_last_new at the last token of decoder layer `layer`; return concept-token probs.
    `texts` is a list of prompts (full forward) or a PrefixedPrompts (one-token forward on a cached prefix).
    """
    batch_size = batch_size or BATCH
    concept_ids = concept_ids.to(model.device)

    def hook(_module, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        h[:, -1, :] = edit(h[:, -1, :])    # in place (no autograd): avoids cloning the whole (B, T, d) activation

    handle = model.model.layers[layer].register_forward_hook(hook)
    probs = []
    try:
        if isinstance(texts, PrefixedPrompts):
            for cache, last_ids, mask, plen in texts.batches:
                c = cache if hasattr(cache, "crop") else copy.deepcopy(cache)
                logits = model(input_ids=last_ids, attention_mask=mask, **{_cache_kw(model): c}, use_cache=True,
                               **_keep_kw(model)).logits[:, -1, :].float()
                if hasattr(cache, "crop"):
                    cache.crop(-1)         # drop the one token just appended (negative = remove, in old and new versions)
                probs.append(torch.softmax(logits, -1)[:, concept_ids].cpu())
        else:
            for i in range(0, len(texts), batch_size):
                enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True).to(model.device)
                logits = model(**enc, use_cache=False, **_keep_kw(model)).logits[:, -1, :].float()
                probs.append(torch.softmax(logits, -1)[:, concept_ids].cpu())
    finally:
        handle.remove()
    return torch.cat(probs)


def verify_prefix_cache(tok, model, texts, layer, concept_ids, tol=0.1):
    """One-off safety check: cached and full-forward steering must agree (bf16 noise only), twice in a row."""
    g = torch.Generator().manual_seed(0)
    vec = torch.randn(model.config.hidden_size, generator=g)
    edit = lambda hl: hl + vec.to(device=hl.device, dtype=hl.dtype)
    ref = _steer(tok, model, texts, layer, edit, concept_ids)
    pc = PrefixedPrompts(tok, model, texts)
    got1 = _steer(tok, model, pc, layer, edit, concept_ids)
    got2 = _steer(tok, model, pc, layer, edit, concept_ids)       # reuse: catches a cache that was not cropped back
    d1, d2 = (ref - got1).abs().max().item(), (ref - got2).abs().max().item()
    print(f"prefix-cache check: max |p_cached - p_full| = {d1:.4f} (first use), {d2:.4f} (reuse); tol {tol}")
    assert d1 < tol and d2 < tol, "cached steering disagrees with the full forward; rerun with --no-prefix-cache"


def steer_linear_additive(tok, model, texts, layer, cent_src, cent_tgt, f, concept_ids, batch_size=None):
    """h <- h + f * (c_tgt - c_src). Keeps everything the prompt carries."""
    vec = torch.as_tensor(cent_tgt - cent_src, dtype=torch.float32)
    return _steer(tok, model, texts, layer, lambda hl: hl + (f * vec).to(device=hl.device, dtype=hl.dtype),
                  concept_ids, batch_size)


def steer_linear_replace(tok, model, texts, layer, cent_src, cent_tgt, f, concept_ids, batch_size=None):
    """h <- (1 - f) c_src + f c_tgt. The WHOLE last-token residual is overwritten (paper's linear baseline)."""
    point = torch.as_tensor((1 - f) * cent_src + f * cent_tgt, dtype=torch.float32)
    return _steer(tok, model, texts, layer, lambda hl: point.to(device=hl.device, dtype=hl.dtype).expand_as(hl),
                  concept_ids, batch_size)


def steer_manifold_additive(tok, model, texts, layer, manifold, route, f, concept_ids, batch_size=None):
    """h <- h + (path(f) - path(0)), path = spline through the centroids on `route`; lives in the PCA subspace."""
    vec = torch.as_tensor((manifold.z_at(route, f) - manifold.z_at(route, 0.0)) @ manifold.W, dtype=torch.float32)
    return _steer(tok, model, texts, layer, lambda hl: hl + vec.to(device=hl.device, dtype=hl.dtype),
                  concept_ids, batch_size)


def steer_manifold_replace(tok, model, texts, layer, manifold, route, f, concept_ids, batch_size=None):
    """
    Replace only the PCA-subspace coordinates with path(f); keep the prompt's remainder r = h - mu - W^T W (h - mu):
        h <- mu + W^T z_path(f) + r  =  h + (z_path(f) - z_prompt) W,   z_prompt = W (h - mu)
    """
    z_t, cache = None, {}

    def edit(hl):
        nonlocal z_t
        if "W" not in cache or cache["W"].device != hl.device:
            cache["W"] = torch.as_tensor(manifold.W, device=hl.device)
            cache["mu"] = torch.as_tensor(manifold.mu, device=hl.device)
            z_t = torch.as_tensor(manifold.z_at(route, f), dtype=torch.float32, device=hl.device)
        x = hl.float()
        z_p = (x - cache["mu"]) @ cache["W"].T
        return (x + (z_t - z_p) @ cache["W"]).to(hl.dtype)

    return _steer(tok, model, texts, layer, edit, concept_ids, batch_size)


def steer_manifold_route_transfer(tok, model, texts, layer, manifold_tgt, route_src, f, concept_ids,
                                  mode="replace", batch_size=None):
    """
    Route transfer A -> B. `route_src` is the shortest route between the two concepts in MODEL A's graph (node ids =
    concept names, which are shared across models). Model B then builds its OWN spline through ITS OWN centroids
    along that route (manifold_tgt = B's Manifold) and steers along it with the chosen mode. Nothing from A's
    activation space is used, only the sequence of concept names, so d_model need not match.
    """
    steer = steer_manifold_replace if mode == "replace" else steer_manifold_additive
    return steer(tok, model, texts, layer, manifold_tgt, route_src, f, concept_ids, batch_size)


def steer_dim_additive(tok, model, texts, layer, dim, x, y, f, concept_ids, batch_size=None):
    """Difference-of-means baseline: h <- h + f (s_y - s_x) u, i.e. the DiM direction scaled to the centroid gap."""
    vec = (f * (dim.s[y] - dim.s[x])) * dim.u
    return _steer(tok, model, texts, layer, lambda hl: hl + vec.to(device=hl.device, dtype=hl.dtype),
                  concept_ids, batch_size)


def steer_dim_replace(tok, model, texts, layer, dim, x, y, f, concept_ids, batch_size=None):
    """Replace only the coordinate along u with (1 - f) s_x + f s_y; the rest of the residual is kept:
        h <- h + (t - h.u) u"""
    t = float((1 - f) * dim.s[x] + f * dim.s[y])

    def edit(hl):
        u = dim.u.to(device=hl.device)
        x_ = hl.float()
        return (x_ + (t - x_ @ u)[:, None] * u).to(hl.dtype)

    return _steer(tok, model, texts, layer, edit, concept_ids, batch_size)


METHODS = {
    "additive": (steer_linear_additive, steer_manifold_additive),
    "replace": (steer_linear_replace, steer_manifold_replace),
}
DIM_METHODS = {"additive": steer_dim_additive, "replace": steer_dim_replace}


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------
CONDITIONS = {
    "linear_steering_A":       ("linear A→A",           "#1f77b4", "-"),
    "linear_steering_B":       ("linear B→B",           "#1f77b4", "--"),
    "manifold_steering_A":     ("manifold A→A",         "#d95f02", "-"),
    "manifold_steering_B":     ("manifold B→B",         "#d95f02", "--"),
    "manifold_route_transfer": ("manifold A-route→B",   "#2ca02c", "-."),
    "rho_cca_route_transfer":  ("ρ-CCA A-route→B",      "#9467bd", ":"),
    "linear_rho_cca_transfer": ("linear ρ-CCA A→B",     "#17becf", ":"),
    # shuffled-pairing controls: rho-CCA refit with B's rows randomly permuted against A's (pairing destroyed)
    "rho_cca_route_transfer_shuffled":  ("ρ-CCA route→B shuffled",  "#7f7f7f", ":"),
    "linear_rho_cca_transfer_shuffled": ("linear ρ-CCA→B shuffled", "#bcbd22", ":"),
}


def _np(t):
    return t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)


def evaluate_steering_ensemble(results, task, out_png="steering.png", title=None):
    """
    results[cond]: (P pairs, S steps, n_src prompts, n) concept-token probabilities.
    results["pairs"]: list of (source, target); results["fracs"]: the S step fractions.
    Per condition and step, averaged over prompts (then pairs):
      p_target   P(target concept), renormalized over the n concept tokens
      d_intended expected distance to the intended position, in task units: task.distance between each concept's
                 task.positions and task.intended_position(x, y, f) (months: circular distance to x + f*delta on
                 the 12-month ring; imdb: |star value - interpolated star value|, so 4 -> 7 is 3, not 1). Always
                 measured on the TRUE concept axis, so a graph route that leaves it is penalised.
      off_mass   1 - sum of concept-token probabilities (fluency check)
      energy     d_BC(gamma(f), M): Bhattacharyya distance from the steered output distribution (n concepts + other)
                 to the behavior manifold of the SAME model (results["behavior_grid"][A|B]); the paper's
                 cumulative output energy is its integral over f (trapezoid), reported as E_BC(path).
                 Lower = outputs stay on distributions the model produces naturally.
    """
    pairs, fracs = results["pairs"], np.asarray(results["fracs"])
    xs = np.array([x for x, _ in pairs])
    ys = np.array([y for _, y in pairs])
    u = task.intended_position(xs, ys, fracs)                  # (P, S) intended coordinate
    D = task.distance(task.positions[None, None, :], u[:, :, None])   # (P, S, n) concept -> intended distance

    summary = {}
    for key in CONDITIONS:
        if key not in results:
            continue
        T = _np(results[key]).astype(np.float64)
        P, S, n, _ = T.shape
        mass = T.sum(-1)
        Pn = T / np.clip(mass[..., None], 1e-12, None)

        p_target = np.take_along_axis(Pn, ys[:, None, None, None].repeat(S, 1).repeat(n, 2), axis=-1)[..., 0].mean(-1)
        p_source0 = np.take_along_axis(Pn[:, 0], xs[:, None, None].repeat(n, 1), axis=-1)[..., 0].mean(-1)
        d_intended = (Pn * D[:, :, None, :]).sum(-1).mean(-1)
        off_mass = (1 - mass).mean(-1)
        energy = None
        if "behavior_grid" in results:
            G = results["behavior_grid"]["A" if key.endswith("_A") else "B"]
            P13 = with_other(T)                                                                  # (P, S, n, 13)
            energy = np.stack([bc_distance(P13[i], G).mean(-1) for i in range(P)])              # (P, S)
        trap = getattr(np, "trapezoid", None) or np.trapz
        summary[key] = dict(p_target=p_target, d_intended=d_intended, off_mass=off_mass, p_source0=p_source0,
                            energy=energy, path_energy=None if energy is None else trap(energy, fracs, axis=1))

    def ms(a):
        return f"{a.mean():.3f}±{a.std(ddof=1) / np.sqrt(len(a)):.3f}"

    print(f"{'condition':24s} {'P(src)@f=0':>13s} {'P(tgt)@f=1':>13s} {'d_intended(mean f)':>20s} {'off_mass@f=.5':>15s} {'off_mass@f=1':>14s} {'E_BC(path)':>13s}")
    mid = int(np.argmin(np.abs(fracs - 0.5)))
    for key, s in summary.items():
        print(f"{CONDITIONS[key][0]:24s} {ms(s['p_source0']):>13s} {ms(s['p_target'][:, -1]):>13s} "
              f"{ms(s['d_intended'].mean(1)):>20s} {ms(s['off_mass'][:, mid]):>15s} {ms(s['off_mass'][:, -1]):>14s} "
              f"{(ms(s['path_energy']) if s['path_energy'] is not None else 'n/a'):>13s}")
    print("mean ± s.e.m. over pairs. Under replacement, f=0 overwrites the prompt with the SOURCE centroid (linear: whole "
          "residual; manifold: subspace only), so P(src)@f=0 is not the unsteered value and need not match between "
          "linear and manifold.")

    panels = [("p_target", "P(target concept)"), ("d_intended", "expected dist. to intended position"),
              ("off_mass", "mass off concept tokens")]
    if "behavior_grid" in results:
        panels.append(("energy", "d_BC to behavior manifold (lower = on-manifold)"))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.7 * len(panels), 4))
    for ax, (m, ttl) in zip(axes, panels):
        for key, s in summary.items():
            label, c, ls = CONDITIONS[key]
            ax.plot(fracs, s[m].mean(0), color=c, ls=ls, label=label)
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("f (fraction of the way to target)")
        ax.spines[["top", "right"]].set_visible(False)
    if title:
        fig.suptitle(title, fontsize=11)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=[0, 0.12, 1, 0.95 if title else 1])
    fig.savefig(out_png, dpi=140)
    return summary


# --------------------------------------------------------------------------------------
# Layer probe: which layers of ONE model are steerable on a task (no model pair needed)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def run_model_all_layers(tok, model, texts, concept_ids, batch_size=None):
    """
    One pass, every decoder layer hooked. Returns
      acts:  (L, N, d) last-token residual after each layer (CPU, float32)
      probs: (N, n) unsteered concept-token probabilities (layer-independent)
    """
    batch_size = batch_size or BATCH
    L = model.config.num_hidden_layers
    store = {}
    hooks = []
    for li in range(L):
        def hook(_m, _i, out, li=li):
            h = out[0] if isinstance(out, tuple) else out
            store[li] = h[:, -1, :].float().cpu()
        hooks.append(model.model.layers[li].register_forward_hook(hook))
    acts, probs = [[] for _ in range(L)], []
    try:
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True).to(model.device)
            logits = model(**enc, use_cache=False, **_keep_kw(model)).logits[:, -1, :].float()
            for li in range(L):
                acts[li].append(store[li])
            probs.append(torch.softmax(logits, -1)[:, concept_ids.to(logits.device)].cpu())
    finally:
        for h in hooks:
            h.remove()
    return torch.stack([torch.cat(a) for a in acts]), torch.cat(probs)


def probe_layers(tok, model, task, args, model_name):
    """
    Steerability of every layer (stride args.probe_stride) of one model on one task, with the linear method of
    args.mode (difference of means for tasks with linear_groups) at f in {0.5, 1} on args.probe_pairs random pairs.
      dp_target   P(target)@f=1 - P(target) unsteered, renormalised over concept tokens, mean over pairs
      mass_ratio  concept-token mass at f=0.5 / unsteered mass (catches layers that push outputs off the concepts)
      ring/route  mKNN graph quality vs the true graph (recorded, used only to break ties)
    Selected layer: the largest dp_target among layers with dp_target >= probe_min_dp and
    mass_ratio >= probe_min_mass; if none qualifies, the largest dp_target * mass_ratio (with a warning).
    """
    n = task.n
    texts, answers = list(task.texts), list(task.answers)
    concept_ids = concept_token_ids(tok, task.answer_strings)
    steer_linear = METHODS[args.mode][0]
    steer_dim = DIM_METHODS[args.mode]
    all_pairs = list(itertools.permutations(range(n), 2))
    rng = np.random.default_rng(args.probe_seed)
    pairs = [all_pairs[i] for i in rng.choice(len(all_pairs), size=min(args.probe_pairs, len(all_pairs)), replace=False)]
    src = {x: [t for t, a in zip(texts, answers) if a == x] for x in range(n)}

    acts, p0 = run_model_all_layers(tok, model, texts, concept_ids)
    L = acts.shape[0]
    layers = list(range(0, L, args.probe_stride))
    if layers[-1] != L - 1:
        layers.append(L - 1)
    ans_t = torch.as_tensor(answers)
    mass0 = {x: p0[ans_t == x].sum(-1).mean().item() for x in range(n)}
    pt0 = {(x, y): (p0[ans_t == x] / p0[ans_t == x].sum(-1, keepdims=True))[:, y].mean().item() for x, y in pairs}
    acc = (p0.argmax(-1) == ans_t).float().mean().item()

    per = {li: {} for li in layers}                     # per[layer][(x, y)] = (pt@1, mass@.5)
    for x in sorted({x for x, _ in pairs}):
        pr = PrefixedPrompts(tok, model, src[x]) if not args.no_prefix_cache else src[x]
        for li in layers:
            cents = centroids(acts[li], answers, n)
            dim = DiffMeans(acts[li], answers, *task.linear_groups, cents) if task.linear_groups else None
            for xx, y in pairs:
                if xx != x:
                    continue
                out = {}
                for f in (0.5, 1.0):
                    if dim is not None:
                        P = steer_dim(tok, model, pr, li, dim, x, y, f, concept_ids)
                    else:
                        P = steer_linear(tok, model, pr, li, cents[x], cents[y], f, concept_ids)
                    out[f] = P
                P1 = out[1.0] / out[1.0].sum(-1, keepdims=True).clamp_min(1e-12)
                per[li][(x, y)] = (P1[:, y].mean().item(), out[0.5].sum(-1).mean().item())
        del pr
        gc.collect()
        torch.cuda.empty_cache()

    rows = []
    for li in layers:
        dp = float(np.mean([per[li][(x, y)][0] - pt0[(x, y)] for x, y in pairs]))
        mr = float(np.mean([per[li][(x, y)][1] / max(mass0[x], 1e-12) for x, y in pairs]))
        adj, _, aug = mutual_knn_graph(centroids(acts[li], answers, n), default_k(task))
        true = task.graph.astype(bool)
        mut = (adj - aug).astype(bool)
        tr = [unique_shortest_route(task.graph, x, y) for x, y in itertools.permutations(range(n), 2)]
        rt = graph_routes(adj, list(itertools.permutations(range(n), 2)))
        route_ok = float(np.mean([a == b for a, b in zip(rt, tr) if b is not None]))
        rows.append(dict(layer=li, depth=li / L, dp_target=dp, mass_ratio=mr,
                         graph_recall=float((mut & true).sum() / true.sum()), route_ok=route_ok))

    ok = [r for r in rows if r["dp_target"] >= args.probe_min_dp and r["mass_ratio"] >= args.probe_min_mass]
    if ok:
        best = max(ok, key=lambda r: (round(r["dp_target"], 2), r["graph_recall"] + r["route_ok"]))
    else:
        best = max(rows, key=lambda r: r["dp_target"] * r["mass_ratio"])
        print(f"[warn] no layer of {model_name} has dp_target >= {args.probe_min_dp} and mass_ratio >= "
              f"{args.probe_min_mass}; selecting the best dp_target * mass_ratio instead")
    print(f"\n{model_name} on {task.name}: {L} layers, unsteered accuracy {acc:.3f}, probe pairs {pairs}")
    print(f"{'layer':>5} {'depth':>6} {'dP(tgt)@1':>10} {'mass@.5/0':>10} {'graph':>6} {'routes':>7}")
    for r in rows:
        mark = "  <- selected" if r is best else ("  ok" if r in ok else "")
        print(f"{r['layer']:5d} {r['depth']:6.3f} {r['dp_target']:10.3f} {r['mass_ratio']:10.2f} "
              f"{r['graph_recall']:6.2f} {r['route_ok']:7.2f}{mark}")
    return dict(model=model_name, task=task.name, mode=args.mode, quant=resolve_quant(args.quant, model_name),
                n_layers=L, pairs=pairs, unsteered_accuracy=acc, criteria=dict(min_dp=args.probe_min_dp,
                min_mass=args.probe_min_mass), rows=rows, selected=dict(layer=best["layer"], depth=best["depth"],
                qualified=bool(ok)))


def probe_path(out_dir, task_name, model_name):
    return os.path.join(out_dir, f"layer_probe_{task_name}_{model_name.replace('/', '__')}.json")


def resolve_layers(args, task, model_a, model_b):
    """(layer_a, layer_b) from --layer-a/--layer-b or from the probe files in --layers-from; else None."""
    la, lb = getattr(args, "layer_a", None), getattr(args, "layer_b", None)
    src_dir = getattr(args, "layers_from", None)
    if src_dir:
        import json
        for m, cur in ((model_a, la), (model_b, lb)):
            path = probe_path(src_dir, task.name, m)
            if not os.path.exists(path):
                raise FileNotFoundError(f"no layer probe for {m} on {task.name}: {path}; run --probe-layers first")
        sel = {m: json.load(open(probe_path(src_dir, task.name, m)))["selected"]["layer"] for m in (model_a, model_b)}
        la = la if la is not None else sel[model_a]
        lb = lb if lb is not None else sel[model_b]
    if la is None and lb is None:
        return None
    if la is None or lb is None:
        raise ValueError("give both --layer-a and --layer-b (or --layers-from)")
    return int(la), int(lb)


def run_probe(args, task, models):
    """--probe-layers: probe each model separately; write layer_probe_<task>_<model>.json to --out-dir."""
    import json
    global BATCH
    BATCH = args.batch_size
    os.makedirs(args.out_dir, exist_ok=True)
    for m in dict.fromkeys(models):           # unique, order kept
        tok, model = load(m, quant=resolve_quant(args.quant, m))
        res = probe_layers(tok, model, task, args, m)
        with open(probe_path(args.out_dir, task.name, m), "w") as fh:
            json.dump(res, fh, indent=1)
        print(f"{m}: selected layer {res['selected']['layer']} (depth {res['selected']['depth']:.3f}) -> "
              f"{probe_path(args.out_dir, task.name, m)}")
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=TASK_NAMES, default="months",
                   help="steering task (see tasks/). Task-specific settings live in the task's module, e.g. "
                        "tasks/imdb.py CONFIG.")
    p.add_argument("--model-a", default=MODEL_A, help="source model A (its routes are transferred to B).")
    p.add_argument("--model-b", default=MODEL_B, help="target model B.")
    p.add_argument("--mode", choices=["additive", "replace"], default="replace",
                   help="additive: h += delta.  replace: overwrite the last-token residual (linear centroid baseline), "
                        "the coordinate along the difference-of-means direction (linear DiM baseline), or the "
                        "PCA-subspace coordinates (manifold) with the interpolated point.")
    p.add_argument("--graph", choices=["true", "ring", "mknn"], default="true",
                   help="true: the task's hard-coded ground-truth graph (months: ring, imdb: rating chain; 'ring' is "
                        "kept as an alias).  mknn: mutual-kNN graph on mean-centred centroid cosine similarity, "
                        "computed per model; manifold routes follow its shortest paths.")
    p.add_argument("--k", type=int, default=None, help="K for mKNN. Default: the task's ground-truth degree.")
    p.add_argument("--n-pairs", type=int, default=50)
    p.add_argument("--n-steps", type=int, default=50)
    p.add_argument("--n-pca", type=int, default=32)
    p.add_argument("--layer-sweep", action="store_true",
                   help="repeat everything at depths 1/8 ... 8/8 of num_hidden_layers (8x the compute). "
                        "Default: single layer at LAYER_FRAC.")
    p.add_argument("--quant", choices=["auto", "none", "8bit", "4bit"], default="auto",
                   help="weight precision for each model. auto: 4-bit for *70B*, bf16 otherwise.")
    p.add_argument("--batch-size", type=int, default=32, help="prompts per forward pass; lower it if activations OOM.")
    p.add_argument("--rho-cca", action=argparse.BooleanOptionalAction, default=True,
                   help="add the rho-CCA route-transfer condition: A's centroids along A's route, transported into B "
                        "by rho-CCA fit on paired activations of the same prompts, then splined and steered in B.")
    p.add_argument("--cca-pca", type=int, default=32, help="rho-CCA: PCA width per side before CCA.")
    p.add_argument("--cca-eta", type=float, default=0.01, help="rho-CCA: covariance regulariser eta.")
    p.add_argument("--shuffle-control", action=argparse.BooleanOptionalAction, default=True,
                   help="with --rho-cca: also refit rho-CCA on randomly re-paired prompts (B's rows permuted) and run "
                        "both rho-CCA transfer conditions through it, as a control for whether the pairing matters.")
    p.add_argument("--shuffle-seed", type=int, default=0, help="seed of the shuffled-pairing permutation.")
    p.add_argument("--probe-layers", action="store_true",
                   help="probe every layer of each model in --probe-models for steerability on --task, write "
                        "layer_probe_<task>_<model>.json (with the selected layer) to --out-dir, and exit.")
    p.add_argument("--probe-models", nargs="+", default=None, help="models to probe. Default: --model-a --model-b.")
    p.add_argument("--probe-pairs", type=int, default=10, help="random (source, target) pairs per probe.")
    p.add_argument("--probe-stride", type=int, default=1, help="probe every k-th layer (the last layer is always included).")
    p.add_argument("--probe-min-dp", type=float, default=0.5, help="steerable: P(target) rises by at least this at f=1.")
    p.add_argument("--probe-min-mass", type=float, default=0.85,
                   help="steerable: concept-token mass at f=0.5 keeps at least this fraction of its unsteered value.")
    p.add_argument("--probe-seed", type=int, default=0)
    p.add_argument("--layer-a", type=int, default=None, help="explicit decoder layer index for model A.")
    p.add_argument("--layer-b", type=int, default=None, help="explicit decoder layer index for model B.")
    p.add_argument("--layers-from", default=None,
                   help="directory of --probe-layers outputs: use each model's selected layer for this task.")
    p.add_argument("--no-prefix-cache", action="store_true",
                   help="disable the cached-prefix steering path (slower; full prompt re-run for every step).")
    p.add_argument("--out-dir", default=".")
    return p.parse_args()


def plot_concept_graphs(task, adjs, cents=None, out_png="graphs.png", title=None, augs=None):
    """
    adjs: {"A": adj, "B": adj, "joint": adj} (any subset); cents: {"A": (n,d), "B": (n,d)} optional.
    Top row: nodes at task.layout (the true graph's layout); gray = true edge, red = edge not in the true graph.
    Bottom row (needs cents): nodes at their top-2 PCA coordinates of the centroids, so edges are drawn where the
    model actually places the concepts.
    """
    n = task.n
    ring = np.asarray(task.graph).astype(bool)    # ground-truth graph
    gname = task.graph_name
    circ = np.asarray(task.layout, dtype=np.float64)
    names = list(adjs)
    rows = 2 if cents else 1
    fig, axes = plt.subplots(rows, len(names), figsize=(4.2 * len(names), 4.2 * rows), squeeze=False)
    for j, nm in enumerate(names):
        A = np.asarray(adjs[nm]).astype(bool)
        for r in range(rows):
            ax = axes[r, j]
            if r == 0:
                xy = circ
            elif nm in cents:
                C = _np(cents[nm]).astype(np.float64)
                C = C - C.mean(0)
                xy = C @ np.linalg.svd(C, full_matrices=False)[2][:2].T
            else:
                ax.axis("off")
                continue
            G = np.asarray((augs or {}).get(nm, np.zeros_like(A))).astype(bool)   # artificial edges
            for i, k in zip(*np.nonzero(np.triu(A, 1))):
                on = ring[i, k]
                if G[i, k]:   # added only to connect components: blue dashed, whether or not it is a true edge
                    ax.plot(*xy[[i, k]].T, color="#1f77b4", lw=2.0, ls="--", zorder=1)
                else:
                    ax.plot(*xy[[i, k]].T, color="#999999" if on else "#d62728", lw=1.6 if on else 2.0, zorder=1)
            ax.scatter(*xy.T, s=260, color="white", edgecolor="black", zorder=2)
            for i in range(n):
                ax.text(*xy[i], task.short_labels[i], ha="center", va="center", fontsize=7, zorder=3)
            ax.set_aspect("equal"); ax.axis("off")
            if r == 0:
                M = A & ~G   # mutual-kNN edges only
                n_e, n_off, n_aug = int(M.sum() // 2), int((np.triu(M, 1) & ~ring).sum()), int(G.sum() // 2)
                n_true = int(ring.sum() // 2)
                ax.set_title(f"{nm}: {n_e} mutual edges, {n_off} off-{gname}" +
                             (f", +{n_aug} artificial (blue)" if n_aug else "") +
                             (f", {int(((~A) & ring).sum() // 2)} {gname} edges missing" if n_off or n_e < n_true else ""),
                             fontsize=9)
            else:
                ax.set_title(f"{nm}: top-2 PCs of centroids", fontsize=9)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def plot_knn_directed(task, knns, cents=None, out_png="knn_directed.png", title=None, augs=None):
    """
    Directed kNN graph, to show WHY mutual-kNN is not degree-K: every node has exactly K out-arrows, but an edge
    survives into the mutual graph only if the arrow is reciprocated.
      black double-headed = reciprocated (a mutual-kNN edge);  gray single arrow = one-way (dropped);
      blue dashed = artificial edge added to connect components.
    knns: {"A": (n,n) bool, ...}. Top row: task.layout (true graph layout). Bottom row (needs cents): top-2 PCs.
    """
    n = task.n
    circ = np.asarray(task.layout, dtype=np.float64)
    names = list(knns)
    rows = 2 if cents else 1
    fig, axes = plt.subplots(rows, len(names), figsize=(4.6 * len(names), 4.6 * rows), squeeze=False)
    for j, nm in enumerate(names):
        K = np.asarray(knns[nm]).astype(bool)
        mutual = K & K.T
        G = np.asarray((augs or {}).get(nm, np.zeros((n, n)))).astype(bool)
        for r in range(rows):
            ax = axes[r, j]
            if r == 0:
                xy = circ
            else:
                C = _np(cents[nm]).astype(np.float64)
                C = C - C.mean(0)
                xy = C @ np.linalg.svd(C, full_matrices=False)[2][:2].T
            for i in range(n):
                for t in range(n):
                    if K[i, t] and not mutual[i, t]:
                        ax.annotate("", xy=xy[t], xytext=xy[i], zorder=1,
                                    arrowprops=dict(arrowstyle="-|>", color="#aaaaaa", lw=1.0, shrinkA=9, shrinkB=9,
                                                    connectionstyle="arc3,rad=0.12", mutation_scale=9))
            for i in range(n):
                for t in range(i + 1, n):
                    if mutual[i, t]:
                        ax.annotate("", xy=xy[t], xytext=xy[i], zorder=1,
                                    arrowprops=dict(arrowstyle="<|-|>", color="black", lw=1.8, shrinkA=9, shrinkB=9,
                                                    mutation_scale=9))
                    if G[i, t]:
                        ax.plot(*xy[[i, t]].T, color="#1f77b4", lw=2.0, ls="--", zorder=1)
            ax.scatter(*xy.T, s=260, color="white", edgecolor="black", zorder=2)
            for i in range(n):
                ax.text(*xy[i], task.short_labels[i], ha="center", va="center", fontsize=7, zorder=3)
            ax.set_aspect("equal"); ax.axis("off")
            pad = 0.15 * np.ptp(xy, axis=0).max()
            ax.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad)
            ax.set_ylim(xy[:, 1].min() - pad, xy[:, 1].max() + pad)
            if r == 0:
                deg = mutual.sum(1)
                ax.set_title(f"{nm}: {int(mutual.sum() // 2)} reciprocated of {int(K.sum())} arrows; "
                             f"mutual degree 0/1/2 = {int((deg == 0).sum())}/{int((deg == 1).sum())}/{int((deg == 2).sum())}",
                             fontsize=8)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def plot_layer_sweep(sweep_summary, depths, out_png):
    """sweep_summary[depth][cond] = summary dict from evaluate_steering_ensemble."""
    panels = [("p_target", "P(target) at f=1", lambda s: s["p_target"][:, -1].mean()),
              ("d_intended", "d_intended (mean over f)", lambda s: s["d_intended"].mean()),
              ("off_mass", "off-concept mass at f=1", lambda s: s["off_mass"][:, -1].mean())]
    if all(s["path_energy"] is not None for d in depths for s in sweep_summary[d].values()):
        panels.append(("energy", "E_BC(path), lower = on-manifold", lambda s: s["path_energy"].mean()))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.7 * len(panels), 4))
    for ax, (_, ttl, fn) in zip(axes, panels):
        for key, (label, c, ls) in CONDITIONS.items():
            ys = [fn(sweep_summary[d][key]) for d in depths if key in sweep_summary[d]]
            if ys:
                ax.plot(depths, ys, color=c, ls=ls, marker="o", ms=3, label=label)
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("layer depth (fraction of num_hidden_layers)")
        ax.spines[["top", "right"]].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.savefig(out_png, dpi=140)


def run(args, task=None, model_a=None, model_b=None):
    """
    task: a tasks.Task, or None to build the one named by args.task. Everything concept-specific (prompts, answer
    tokens, ground-truth graph, plot layout, linear baseline, evaluation distance) comes from it.
    model_a, model_b: source / target checkpoints; None -> args.model_a / args.model_b (default MODEL_A / MODEL_B).
    """
    global BATCH
    BATCH = args.batch_size
    args.prefix_cache = not args.no_prefix_cache
    os.makedirs(args.out_dir, exist_ok=True)
    task = task if task is not None else get_task(args.task)
    model_a = model_a or getattr(args, "model_a", None) or MODEL_A
    model_b = model_b or getattr(args, "model_b", None) or MODEL_B
    if getattr(args, "probe_layers", False):
        return run_probe(args, task, args.probe_models or [model_a, model_b])
    n = task.n
    steer_linear, steer_manifold = METHODS[args.mode]
    use_dim = task.linear_groups is not None
    steer_dim = DIM_METHODS[args.mode]
    explicit = resolve_layers(args, task, model_a, model_b)    # (layer_a, layer_b) or None
    if explicit and args.layer_sweep:
        raise ValueError("--layer-sweep cannot be combined with --layer-a/--layer-b or --layers-from")
    depths = ["sel"] if explicit else ([i / 8 for i in range(1, 9)] if args.layer_sweep else [LAYER_FRAC])

    def dfmt(d):
        """Depth label for prints and filenames: 0.875, or LA<a>-LB<b> for explicit per-model layers."""
        return f"LA{explicit[0]}-LB{explicit[1]}" if isinstance(d, str) else f"{d:.3f}"

    def get_layer(name, model, d):
        return explicit[0 if name == "A" else 1] if isinstance(d, str) else layer_index(model, d)
    graph_tag = "mknn" if args.graph == "mknn" else task.graph_name     # filenames: ring / chain / mknn

    texts, answers = list(task.texts), list(task.answers)
    print(f"task={task.name}: {len(texts)} prompts, {n} concepts ({', '.join(task.labels)}); "
          f"linear baseline = {'difference of means' if use_dim else 'centroid difference'}")

    rng = np.random.default_rng(0)
    all_pairs = list(itertools.permutations(range(n), 2))
    if args.n_pairs > len(all_pairs):
        print(f"[warn] --n-pairs {args.n_pairs} > {len(all_pairs)} ordered pairs; using all of them")
    idx = rng.choice(len(all_pairs), size=min(args.n_pairs, len(all_pairs)), replace=False)
    steer_pairs = [all_pairs[i] for i in idx]
    fracs = [k / args.n_steps for k in range(args.n_steps + 1)]

    src_texts = {x: [t for t, a in zip(texts, answers) if a == x] for x in range(n)}
    n_src = len(src_texts[0])
    assert all(len(v) == n_src for v in src_texts.values()), "every concept needs the same number of prompts"

    k = args.k if args.k is not None else default_k(task)

    def prompts_for(tok, model, x):
        return PrefixedPrompts(tok, model, src_texts[x]) if args.prefix_cache else src_texts[x]

    def by_source(tok, model, fn):
        """Run fn(pair_index, x, y, prompts) for every pair, grouped by source concept so each source's prefix cache
        is built once and freed before the next. Returns per-pair results in the original pair order."""
        out = [None] * len(steer_pairs)
        for x in sorted({x for x, _ in steer_pairs}):
            pr = prompts_for(tok, model, x)
            for i, (xx, y) in enumerate(steer_pairs):
                if xx == x:
                    out[i] = fn(i, x, y, pr)
            del pr
            gc.collect()
            torch.cuda.empty_cache()
        return out

    def sweep(tok, model, layer, concept_ids, cent, manifold, routes, dim):
        if dim is not None:
            linear = lambda pr, x, y, f: steer_dim(tok, model, pr, layer, dim, x, y, f, concept_ids)
        else:
            linear = lambda pr, x, y, f: steer_linear(tok, model, pr, layer, cent[x], cent[y], f, concept_ids)
        res = by_source(tok, model, lambda i, x, y, pr: (
            torch.stack([linear(pr, x, y, f) for f in fracs]),
            torch.stack([steer_manifold(tok, model, pr, layer, manifold, routes[i], f, concept_ids) for f in fracs])))
        return torch.stack([r[0] for r in res]), torch.stack([r[1] for r in res])      # (P, S, n_src, n) each

    def linear_transfer_sweep(tok, model, layer, concept_ids, tm, dim_t):
        if dim_t is not None:
            linear = lambda pr, x, y, f: steer_dim(tok, model, pr, layer, dim_t, x, y, f, concept_ids)
        else:
            linear = lambda pr, x, y, f: steer_linear(tok, model, pr, layer, tm.points[x], tm.points[y], f, concept_ids)
        return torch.stack(by_source(tok, model, lambda i, x, y, pr: torch.stack([linear(pr, x, y, f) for f in fracs])))

    def route_transfer_sweep(tok, model, layer, concept_ids, manifold_B, routes_A):
        res = by_source(tok, model, lambda i, x, y, pr: torch.stack([
            steer_manifold_route_transfer(tok, model, pr, layer, manifold_B, routes_A[i], f, concept_ids, mode=args.mode)
            for f in fracs]))
        return torch.stack(res)

    # keyed by depth: state[d][name] = (cents, manifold, routes);  results[d] = {cond: tensor}
    state = {d: {} for d in depths}
    results = {d: {} for d in depths}
    adjs = {d: {} for d in depths}
    augs = {d: {} for d in depths}
    bgrids = {d: {} for d in depths}
    acts_A, layers = {}, {d: {} for d in depths}        # A's activations kept (CPU) for the rho-CCA fit with B
    rho_fits = {}
    dims = {d: {} for d in depths}

    for name, path in (("A", model_a), ("B", model_b)):
        tok, model = load(path, quant=resolve_quant(args.quant, path))
        concept_ids = concept_token_ids(tok, task.answer_strings)
        print(f"{name} ({path}): {torch.cuda.memory_allocated() / 1e9:.1f} GB on GPU after load, "
              f"quant={resolve_quant(args.quant, path)}")
        if args.prefix_cache:
            verify_prefix_cache(tok, model, src_texts[0][:8], get_layer(name, model, depths[0]), concept_ids)

        for d in depths:
            layer = get_layer(name, model, d)
            acts, p = run_model(tok, model, texts, layer, concept_ids)
            acc, mass = gate(p, answers)
            print(f"{name} depth={dfmt(d)} layer={layer} accuracy={acc:.3f} concept-token mass={mass:.3f} "
                  f"(chance {1 / n:.3f})")
            if acc < 0.5:
                print(f"[warn] {name} layer {layer} is below 50% on the task; steering results will be hard to interpret")

            cent = centroids(acts, answers, n)
            bgrids[d][name] = behavior_grid(p, answers, task)
            manifold = Manifold(cent, acts=acts, n_pca=args.n_pca)
            print(f"{name} depth={dfmt(d)}: {args.n_pca} PCA dims capture {manifold.captured:.3f} of centroid variance")
            dim = None
            if use_dim:
                dim = DiffMeans(acts, answers, *task.linear_groups, cent)
                dims[d][name] = dim
                print(f"{name} depth={dfmt(d)}: difference-of-means |v|={dim.raw_norm:.3f}; centroid coordinates "
                      + " ".join(f"{lab}:{s:+.2f}" for lab, s in zip(task.short_labels, dim.s)))
            layers[d][name] = layer
            if args.rho_cca and name == "A":
                acts_A[d] = acts
            if args.rho_cca and name == "B":
                a_acts = acts_A.pop(d)
                variants = {"": np.arange(len(texts))}
                if args.shuffle_control:
                    variants["_shuffled"] = np.random.default_rng(args.shuffle_seed).permutation(len(texts))
                rho_fits[d] = {}
                for tag_, perm in variants.items():
                    # shuffled: A's row i is paired with B's row perm[i]; A's centroids, routes and DiM are unchanged
                    fit = fit_pair_rho_cca(a_acts, acts[torch.as_tensor(perm)], model_a, model_b, layers[d]["A"],
                                           layer, args.cca_pca, args.cca_eta)
                    tm = TransportedManifold(fit, state[d]["A"][0])
                    lin = DiffMeans.from_vector(tm.transport(dims[d]["A"].u * dims[d]["A"].raw_norm), tm.points) \
                        if use_dim else None
                    agree = tm.agreement(cent)
                    rho_fits[d][tag_] = dict(fit=fit, tm=tm, dim=lin, agree=agree,
                                             perm=None if tag_ == "" else perm)
                    print(f"depth={dfmt(d)}: rho-CCA{tag_ or ''} k={fit.n_components} (PCA {fit.source_space.pca_width}/"
                          f"{fit.partner_space.pca_width}), train rho top-5 "
                          + " ".join(f"{r:.2f}" for r in fit.rho[:5])
                          + f"; transported vs B-native centroid cosine mean {agree.mean():.3f}")
            del acts

            stem = f"d{dfmt(d)}_{name}"
            if args.graph != "mknn":
                adj = np.asarray(task.graph, dtype=np.uint8)
                aug = np.zeros_like(adj)
                save_graph(adj, os.path.join(args.out_dir, f"adjacency_{task.graph_name}_{stem}.npy"))
            else:
                adj, sim, aug = mutual_knn_graph(cent, k)
                save_graph(adj, os.path.join(args.out_dir, f"adjacency_mknn_k{k}_{stem}.npy"), sim, aug)
                print(f"{name} depth={dfmt(d)}: mKNN k={k}: {int((adj - aug).sum() // 2)} mutual edges"
                      + (f" + {int(aug.sum() // 2)} artificial edges added to connect components" if aug.any() else ""))
            routes = graph_routes(adj, steer_pairs)
            adjs[d][name] = adj
            augs[d][name] = aug
            state[d][name] = (cent, manifold, routes)

            results[d][f"linear_steering_{name}"], results[d][f"manifold_steering_{name}"] = sweep(
                tok, model, layer, concept_ids, cent, manifold, routes, dim)

            if name == "B":
                rA = state[d]["A"][2]
                rB = state[d]["B"][2]
                n_diff = sum(a != b for a, b in zip(rA, rB))
                print(f"depth={dfmt(d)}: A's route differs from B's own route for {n_diff}/{len(rA)} pairs")
                if n_diff == 0:   # identical routes -> route transfer == B->B manifold; skip the compute
                    results[d]["manifold_route_transfer"] = results[d]["manifold_steering_B"]
                else:
                    results[d]["manifold_route_transfer"] = route_transfer_sweep(
                        tok, model, layer, concept_ids, state[d]["B"][1], rA)
                for tag_, rf in rho_fits.get(d, {}).items():
                    # manifold: always run; even with identical routes, A's activations drive the path
                    results[d][f"rho_cca_route_transfer{tag_}"] = route_transfer_sweep(
                        tok, model, layer, concept_ids, rf["tm"], rA)
                    # linear: A's linear baseline carried into B (centroid difference -> transported centroids
                    # p_y - p_x; difference of means -> v_A F_A G_B), steered with the same mode as linear B->B
                    results[d][f"linear_rho_cca_transfer{tag_}"] = linear_transfer_sweep(
                        tok, model, layer, concept_ids, rf["tm"], rf["dim"])

        print(f"{name}: peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    true_routes = [unique_shortest_route(task.graph, x, y) for x, y in steer_pairs]
    sweep_summary = {}
    for d in depths:
        tag = f"{args.mode}_{graph_tag}_d{dfmt(d)}"
        if args.graph == "mknn":
            save_graph(joint_graph(adjs[d]["A"] - augs[d]["A"], adjs[d]["B"] - augs[d]["B"]),
                       os.path.join(args.out_dir, f"adjacency_mknn_k{k}_d{dfmt(d)}_joint.npy"))
        # how often does each route equal the true graph's shortest route (pairs whose shortest route is not
        # unique, e.g. the two arcs at ring distance 6, are excluded)?
        for name in ("A", "B"):
            ok = [r == t for r, t in zip(state[d][name][2], true_routes) if t is not None]
            print(f"depth={dfmt(d)} {name}: {np.mean(ok):.2f} of routes equal the true {task.graph_name}'s shortest route")

        gdict = dict(adjs[d])
        if args.graph == "mknn":
            gdict["joint"] = joint_graph(adjs[d]["A"] - augs[d]["A"], adjs[d]["B"] - augs[d]["B"])
        plot_concept_graphs(task, gdict, {nm: state[d][nm][0] for nm in ("A", "B")},
                            os.path.join(args.out_dir, f"{task.name}_graph_{graph_tag}_d{dfmt(d)}.png"),
                            title=f"{task.name}: {graph_tag} graph" + (f" (k={k})" if args.graph == "mknn" else "")
                                  + f", depth={dfmt(d)}", augs=augs[d])

        if args.graph == "mknn":
            kn = {nm: knn_directed(state[d][nm][0], k) for nm in ("A", "B")}
            for n_, M_ in kn.items():
                np.save(os.path.join(args.out_dir, f"adjacency_knn_directed_k{k}_d{dfmt(d)}_{n_}.npy"), M_.astype(np.uint8))
            plot_knn_directed(task, kn, {nm: state[d][nm][0] for nm in ("A", "B")},
                              os.path.join(args.out_dir, f"{task.name}_graph_knn_directed_d{dfmt(d)}.png"),
                              title=f"{task.name}: directed kNN (k={k}), depth={dfmt(d)}", augs=augs[d])

        res = results[d]
        res["task"], res["labels"] = task.name, list(task.labels)
        res["pairs"], res["fracs"] = steer_pairs, fracs
        res["routes"] = {nm: state[d][nm][2] for nm in ("A", "B")}
        res["mode"], res["graph"], res["depth"], res["adjacency"] = args.mode, graph_tag, d, adjs[d]
        res["artificial_edges"] = augs[d]
        res["linear_baseline"] = "difference_of_means" if use_dim else "centroid_difference"
        if use_dim:
            res["dim"] = {nm: dict(u=dm.u, s=dm.s, raw_norm=dm.raw_norm) for nm, dm in dims[d].items()}
        res["models"] = {"A": model_a, "B": model_b}
        res["layers"] = dict(layers[d])
        res["positions"], res["periodic"], res["period"] = task.positions, task.periodic, task.period
        res["behavior_grid"] = bgrids[d]
        for tag_, rf in rho_fits.get(d, {}).items():
            fit, tm = rf["fit"], rf["tm"]
            res[f"rho_cca{tag_}"] = dict(
                rho=fit.rho, weights=fit.weights, n_components=fit.n_components,
                pca_width=(fit.source_space.pca_width, fit.partner_space.pca_width), eta=fit.eta,
                layers=dict(layers[d]), transported_centroids=tm.points.astype(np.float32), agreement=rf["agree"],
                n_negative_rho=fit.n_negative_rho, permutation=rf["perm"],
                linear_dim=None if rf["dim"] is None else dict(u=rf["dim"].u, s=rf["dim"].s, raw_norm=rf["dim"].raw_norm))
        torch.save(res, os.path.join(args.out_dir, f"{task.name}_results_{tag}.pt"))
        print(f"\n=== depth {dfmt(d)} ===")
        sweep_summary[d] = evaluate_steering_ensemble(
            res, task, os.path.join(args.out_dir, f"{task.name}_steering_{tag}.png"),
            title=f"mode={args.mode}, graph={graph_tag}, depth={dfmt(d)}")

    if args.layer_sweep:
        plot_layer_sweep(sweep_summary, depths,
                         os.path.join(args.out_dir, f"{task.name}_layer_sweep_{args.mode}_{graph_tag}.png"))


if __name__ == "__main__":
    run(parse_args())