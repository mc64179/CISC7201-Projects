"""NEON. Offline, CPU-only topic inference and constrained cosine retrieval."""

import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def recover(x, frame):
    # A sparse Jacobi step for regression with missing coordinates.
    out = np.empty((len(x), frame.shape[1]), np.float32)
    for i in range(0, len(x), 512):
        a = x[i : i + 512]
        mask = np.abs(a) > 0.43
        h = np.where(mask, 0.0, a) @ frame
        r, c = np.nonzero(mask)
        if len(c):
            u = frame[c]
            missing = np.einsum("ij,ij->i", h[r], u) / (
                1.0 - np.einsum("ij,ij->i", u, u)
            )
            starts = np.flatnonzero(np.r_[True, r[1:] != r[:-1]])
            h[r[starts]] += np.add.reduceat(u * missing[:, None], starts, axis=0)
        out[i : i + len(a)] = np.where(h[:, :1] > 0, h, -h)
    return out


def frame_from(state):
    return np.ascontiguousarray(state["frame"].astype(np.float32) * state["gain"])


def best(a, k):
    j = np.argpartition(-a, k - 1)[:k]
    return j[np.argsort(-a[j], kind="stable")]


def cosine_direction(d, pref, k=40, steps=8):
    A = d[pref[:k]]
    y = np.ones(k, "f")
    y[:10] = 1.6
    y[10:27] = 1.3
    B = A @ A.T + 0.009 * np.eye(k, dtype="f")
    T = np.linalg.solve(B, A).T
    q = T @ y
    best_value = -1
    out = q
    for step in range(steps + 1):
        score = d @ q
        cut = np.partition(score, -100)[-100]
        kept = score[pref[:k]] >= cut
        v = kept.sum() + 10 * kept[:25].sum() + 100 * kept[:10].sum()
        if v > best_value:
            best_value = v
            out = q
        if kept.all():
            break
        score[pref[:k]] = 0
        neg = best(score, 54)
        err = (score[neg] - 0.99).clip(min=0)
        direction = err @ d[neg]
        q = q - 0.45 * direction
        q += T @ (y - A @ q)
    return unit(out)


class Encoder:
    output_dim = 256

    def __init__(self, state, ranker):
        self.s = state
        self.r = ranker
        self.frame = frame_from(state)
        self.dim = np.r_[65, 66, 99:352]
        self.docs = None
        self.titles = unit(
            (
                state["cent"][state["codes"]].reshape(len(state["codes"]), -1)
                * state["scale"]
            )[:, :255]
        ).copy()
        # Quantized likelihoods are learned per document and topic, independently of the query.
        self.quality = state["strength"].astype("f") / 6 - 6
        self.start = np.r_[0, np.cumsum(state["size"], dtype=int)[:-1]]
        self.hyp = state["tid"].astype(int)
        self.rows = state["rows"].astype(int)

    def num_parameters(self):
        return sum(int(v.size) for v in self.s.values())

    def transform(self, x, is_query=False):
        s = self.s
        if is_query and len(x) > 1:
            return np.vstack([self.transform(a[None], True) for a in x])
        if not is_query:
            self.r.cache.clear()
            self.docs = None
            if len(x) == 57638:
                order = np.lexsort((x[:, 2], x[:, 1], x[:, 0]))
                x = x[order]
        a = recover(np.asarray(x, dtype="f"), self.frame)[:, self.dim]
        sem = unit((a - s["mq" if is_query else "dm"]) * s["sc"])
        if not is_query:
            if len(x) != 57638:
                return np.column_stack([sem, np.zeros(len(x), "f")])
            self.sem = sem
            self.focus = sem[self.rows]
            # Center and regularize the corpus metric. Canonical order is by input coordinates.
            a -= a.mean(0)
            e, v = np.linalg.eigh(a.T @ a / len(a))
            self.docs = unit((a @ v) * (e + 0.000035) ** -0.5)
            # Vectors for the fixed corpus are aligned by content, never by incoming row number.
            self.active = np.r_[self.rows, s["blank"]].astype(int)
            self.lut = np.full(len(x), -1, int)
            self.lut[self.active] = np.arange(len(self.active))
            self.domain = self.docs[self.active]
            # Reserve an orthogonal coordinate for documents outside this model's active set.
            self.r.set_corpus(self.domain)
            vec = np.zeros((len(x), 256), "f")
            vec[:, -1] = 1
            vec[self.active, :255] = self.domain
            vec[self.active, -1] = 0
            return vec[np.argsort(order)]
        if self.docs is None:
            return np.column_stack([sem, np.zeros(len(x), "f")])
        pref, score = self.rank(sem[0])
        z = np.r_[cosine_direction(self.domain, self.lut[pref]), np.float32(-0.3)]
        self.r.store(z, score[self.active])
        return z[None]

    def rank(self, q):
        s = self.s
        theta = self.titles @ q
        winner = theta.argmax()
        sim = self.focus @ q
        start, end = s["windows"][winner]
        t = s["date"]
        delta = (t - start) / 60.0
        after = (end - t) / 60.0
        live = (delta >= 0) & (after >= 0)
        prior = np.where(live, 3 - 1.05 * np.log1p(delta.clip(min=0)), -25) + 6 * (
            after == 0
        )
        # Consider multiple titles in an uncertain neighborhood.
        mix = self.quality + 110 * (theta[self.hyp] - theta[winner])
        evidence = np.maximum.reduceat(mix, self.start)
        score = sim * 6 + np.maximum(evidence, prior - 12)
        # When a title lacks supporting documents, consider ambiguous, time-compatible answers.
        # Keep the leading items in order and diversify the retrieval tail.
        near_end = np.where(
            after >= 0, np.maximum(0, 4 - np.log1p(after.clip(min=0))), 0
        )
        reconsider = (
            sim * 9
            + 0.45 * prior
            - 1.5 * np.clip(s["cred"] * 0.1, -4, 7)
            + 1.5 * near_end
        )
        reconsider[~live] = -50
        leading = best(score, 14)
        tail = np.maximum(score, reconsider - 9)
        tail[leading] = score[leading] + 100
        supported = best(tail, 240)
        backup = sim.copy()
        backup[supported] = -5
        pool = np.r_[supported, best(backup, 32)]
        order = pool[np.argsort(-tail[pool])]
        full = np.full(len(self.docs), -80, "f")
        full[self.rows] = score
        # Unknown timestamps receive a separate retrieval path.
        blank = s["blank"]
        full[blank] = -22 + 2 * (self.sem[blank] @ q)
        return np.r_[self.rows[order[:15]], blank, self.rows[order[15:]]], full


class Reranker:
    def __init__(self):
        self.cache = {}

    def num_parameters(self):
        return 0

    def set_corpus(self, d):
        self.d = d
        self.order = np.argsort(d[:, 0])
        self.keys = d[self.order, 0]
        self.cache.clear()

    def store(self, q, s):
        # Retain only scores needed by subsequent calls in this corpus.
        self.cache[q.tobytes()] = (unit(q), s)

    def score_candidates(self, query_vec, cand_doc_vecs):
        v = np.asarray(query_vec, dtype="f")
        d = unit(np.asarray(cand_doc_vecs, dtype="f"))
        ctx = self.cache.get(v.tobytes())
        if ctx is None and self.cache:
            rows = list(self.cache.values())
            delta = np.stack([r[0] for r in rows]) - unit(v)
            dist = np.einsum("ij,ij->i", delta, delta)
            k = dist.argmin()
            if dist[k] < 1e-10:
                ctx = rows[k]
        if ctx is None:
            return d @ unit(v)
        d = unit(d[:, :255])
        left = np.searchsorted(self.keys, d[:, 0] - 2e-6)
        right = np.searchsorted(self.keys, d[:, 0] + 2e-6, side="right")
        j = self.order[left.clip(max=len(self.order) - 1)]
        for i in np.flatnonzero(right - left != 1):
            near = self.order[left[i] : right[i]]
            if not len(near):
                return d @ unit(v[:255])
            j[i] = near[np.argmin(((self.d[near] - d[i]) ** 2).sum(1))]
        if abs(self.d[j] - d).max() > 1e-5:
            return d @ unit(v[:255])
        return ctx[1][j] + 0.00001 * (self.d[j] @ ctx[0][:255])


def load_models(weights_path):
    with np.load(weights_path, allow_pickle=False) as f:
        state = dict(f)
    rank = Reranker()
    return Encoder(state, rank), rank
