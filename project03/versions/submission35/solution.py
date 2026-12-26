"""V35. Full-corpus retrieval with a learned second pass and cosine margin refinement. NumPy CPU inference."""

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


def silu(x):
    return x / (1 + np.exp(-np.clip(x, -60, 60)))


def softmax(x):
    a = np.exp(x - x.max(axis=-1, keepdims=True))
    return a / a.sum(axis=-1, keepdims=True)


def residual(x, weights):
    u = x - x.mean(1, keepdims=True)
    u = u / np.sqrt(np.mean(u * u, axis=1, keepdims=True) + 1e-5)
    u = u * weights["net.0.weight"] + weights["net.0.bias"]
    u = silu(u @ weights["net.1.weight"].T + weights["net.1.bias"])
    return unit((x + u @ weights["net.3.weight"].T)[:, :255])


def attend(q, d, h, s):
    def linear(x, name):
        return x @ s[name + ".weight"].T + s[name + ".bias"]

    n = len(d)
    phi = np.column_stack([(d @ q - 0.3) * 10, h])
    c = s["compress.weight"].T
    inputs = np.column_stack(
        [
            np.broadcast_to(16 * q @ c, (n, len(c.T))),
            16 * d @ c,
            170 * (q * d) @ c,
            12 * np.abs(q - d) @ c,
            phi,
        ]
    )
    x = silu(linear(inputs, "input"))
    Q, K, V = linear(x, "qkv").reshape(n, 3, 2, 8).transpose(1, 2, 0, 3)
    links = (Q @ K.transpose(0, 2, 1)) * np.float32(8**-0.5) + (d @ d.T)[None] * s[
        "temperature"
    ][:, None, None]
    idx = np.arange(n)
    links[:, idx, idx] = -1e4
    context = (softmax(links) @ V).transpose(1, 0, 2).reshape(n, 16)
    final = linear(silu(linear(np.column_stack([x, context]), "head.0")), "head.2")
    return (final + phi @ s["main.weight"].T).ravel()


def top(s, n=100):
    a = np.argpartition(-s, n - 1, axis=1)[:, :n]
    return np.take_along_axis(a, np.argsort(-np.take_along_axis(s, a, 1), 1), 1)


def index(x, k=24):
    keys = x[np.linspace(0, len(x) - 1, min(len(x), 2048), dtype=int)]

    def encode(a):
        sim = a @ keys.T
        idx = top(sim, k)
        v = np.take_along_axis(sim, idx, 1)
        return idx, np.minimum(v, 0.60)

    i, v = map(np.vstack, zip(*(encode(x[t : t + 512]) for t in range(0, len(x), 512))))
    freq = np.bincount(i.ravel(), minlength=len(keys))
    idf = np.log((len(x) + 1) / (1 + freq)).astype("f")

    def weights(i, v):
        return unit((v - v[:, -1:] + 0.035) * idf[i])

    val = weights(i, v)
    order = np.argsort(i.ravel())
    cuts = np.r_[0, freq.cumsum()]
    posting = [(a // k, val.ravel()[a]) for a in np.split(order, cuts[1:-1])]

    def lookup(q):
        i, v = encode(q)
        w = weights(i, v)
        out = np.zeros((len(q), len(x)), "f")
        for row, a, b in zip(out, i, w):
            for col, wt in zip(a, b):
                ids, values = posting[col]
                row[ids] += wt * values
        return out

    return lookup


def features(q, p, d, o, h, n, rough):
    a = d @ q
    c = o @ p
    alt = d @ p
    cross = o @ q
    b = 0.018 * h[:, 0] + 0.004 * h[:, 1] + 0.018 * h[:, 2].clip(-7, 1)
    g = d @ d.T
    np.fill_diagonal(g, -1)
    res = unit(d - a[:, None] * q)
    graph = res @ res.T
    np.fill_diagonal(graph, -1)
    cols = [
        a,
        c,
        alt,
        cross,
        a - c,
        a - alt,
        c - cross,
        b,
        *h.T,
        n,
        (d * o).sum(1),
        abs(d - q).sum(1),
        np.sum((d * q) ** 2, 1),
    ]
    for l, r in [(0, 4), (4, 20), (20, 64), (64, 160), (160, 255)]:
        v = o[:, l:r]
        u = p[l:r]
        cols.extend([v @ u, np.linalg.norm(v, axis=1), unit(v) @ unit(u)])
    for score in [a + b, c + b, rough * 0.04]:
        idx = np.argsort(-score)
        rank = np.argsort(idx)
        w = softmax(score * 27)
        cols.extend(
            [
                score,
                score - score.max(),
                np.log1p(rank),
                score - score.mean(),
                np.full_like(a, score.std()),
                score - score[idx[1]],
                score - score[idx[9]],
            ]
        )
        for mat in (g, graph):
            sim = mat[:, idx[:10]]
            peer = (mat @ w + w) / (1.0 - w + 0.001)
            cols.extend(
                [sim.max(1), sim[:, :3].clip(min=0).sum(1), peer, peer - w * (1 - peer)]
            )
    for mat in [g, graph]:
        near = np.argsort(-mat, axis=1)[:, :12]
        edge = np.take_along_axis(mat, near, axis=1)
        cols += [
            mat.mean(1),
            mat.std(1),
            edge[:, 0],
            edge[:, 0] - edge[:, 1],
            edge[:, :4].mean(1),
        ]
        for k in (1, 5, 12):
            j = near[:, :k]
            cols.extend(
                [
                    a[j].mean(1),
                    b[j].mean(1),
                    rough[j].mean(1),
                    rough[j].max(1),
                    n[j].mean(1),
                ]
            )
        for t in (9, 24):
            att = softmax(t * mat)
            cols.extend([att @ rough, att @ b, (att * mat).sum(1), (att * att).sum(1)])
    return np.column_stack(cols).astype("f")


def correct(z, m):
    z = np.clip((z - m["mu"]) / m["std"], -5, 5)
    for k in ("0", "3", "5"):
        z = z @ m[k + ".weight"].T + m[k + ".bias"]
        if k != "5":
            z = z / (1 + np.exp(-np.clip(z, -40, 40)))
    return z[..., 0]


def pair_features(p, docs, h, length, score):
    # Compare each document to the strongest hypotheses, also after removing
    # the component parallel to the query. All columns are label independent.
    anchors = np.argsort(-score)[:6]
    cand = np.argsort(-score)[:32]
    batch = docs[cand]
    leaders = docs[anchors]
    a = batch @ p
    b = leaders @ p
    sim = batch @ leaders.T
    residual = (sim - np.outer(a, b)) / np.sqrt(
        np.maximum(np.outer(1 - a * a, 1 - b * b), 1e-5)
    )
    cols = [
        sim,
        residual,
        np.abs(batch) @ np.abs(leaders).T,
        (batch**2) @ (leaders**2).T,
        sim - np.maximum(a[:, None], b[None]),
        (a[:, None] - b[None]) ** 2,
    ]
    for lo, hi in [(0, 16), (16, 96), (96, 255)]:
        cols.append(batch[:, lo:hi] @ leaders[:, lo:hi].T)
    for column in (score - score.max(), docs @ p, h[:, 0], h[:, 1], h[:, 2], length):
        left, right = np.broadcast_arrays(column[cand, None], column[None, anchors])
        cols.extend((left, right, abs(left - right)))
    return np.stack(cols, axis=-1), cand


def pair_bonus(p, docs, h, length, score, state):
    raw, rows = pair_features(p, docs, h, length, score)
    x = np.clip((raw - state["mu"]) / state["sd"], -5, 5)

    # Evaluate the six parameter snapshots as a batch.
    def linear(z, name):
        return (
            z @ state[name + ".weight"].transpose(0, 2, 1)
            + state[name + ".bias"][:, None, :]
        )

    z = linear(silu(linear(x.reshape(-1, 27), "net.0")), "net.2").reshape(
        -1, len(rows), 6, 6
    )
    mask = np.eye(len(rows), 6, dtype=bool)
    logits = z[..., 0] + 0.6 * score[rows[:6]]
    logits[:, mask] = -1e4
    weights = softmax(logits)
    values = z[..., 1:]
    avg = (weights[..., None] * values).sum(axis=2)
    peak = np.where(mask[None, :, :, None], -1e4, values).max(axis=2)
    pooled = np.concatenate([avg, peak], axis=-1)
    voted = linear(silu(linear(pooled, "head.0")), "head.2").mean(axis=0).ravel()
    extra = np.zeros_like(score)
    extra[rows] = voted - voted.mean()
    return extra


def alternate(x, mean, scale):
    # Use the stable dimensions before supervised metric learning.
    a = (x[:, np.r_[65, 66, 99:352]] - mean) * scale
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-7)


def coverage_features(p, q, u, doc, h, length, sem, cross, alt):
    orig = doc @ p
    mixed = doc @ q
    expanded = doc @ u
    prior = 0.018 * h[:, 0] + 0.004 * h[:, 1] + 0.018 * h[:, 2].clip(-7, 1)
    base = (expanded + prior - 0.01 * (length - 17)) / np.sqrt(
        1 + ((prior - 0.01 * (length - 17)) / 0.8) ** 2
    )
    cols = [
        *h.T,
        length,
        prior,
        orig,
        mixed,
        expanded,
        sem,
        cross,
        alt,
        alt - orig,
        sem - orig,
        expanded - mixed,
        mixed - orig,
        cross - orig,
        sem - mixed,
        sem - cross,
        abs(alt - orig),
        abs(sem - orig),
        np.sum(np.abs(doc - p), axis=1),
        np.sum((doc * p) ** 2, axis=1),
    ]
    for lo, hi in [(0, 4), (4, 32), (32, 96), (96, 192), (192, 255)]:
        block = doc[:, lo:hi]
        query = p[lo:hi]
        energy = np.linalg.norm(block, axis=1)
        align = block @ query
        cols.extend([align, energy, align / (energy * np.linalg.norm(query) + 1e-6)])
    for s in [base, orig + prior, sem + prior, alt + prior]:
        order = np.argsort(-s)
        sel = order[:12]
        support = doc @ doc[sel].T
        support[sel, np.arange(len(sel))] = 0
        weights = np.exp(28 * (s[sel] - s[sel[0]]))
        weights /= weights.sum()
        votes = support @ weights
        cols.extend(
            [
                s - s.max(),
                s - s[order[99]],
                np.log1p(np.argsort(order)),
                support.max(1),
                votes,
                support[:, :3].sum(1),
                support.mean(1),
            ]
        )
    return np.column_stack(cols).astype("f"), base


def refine_direction(query, direction, intercept, target):
    # Enforce a small cosine margin between selected and competing documents.
    sign = -np.ones(len(intercept), dtype=np.float32)
    sign[target] = 1.0
    v = query.copy()
    for _ in range(16):
        sim = direction @ v + intercept
        high = sim[sign < 0].max()
        low = sim[target].min()
        if low - high >= 0.0014:
            break
        err = sign * np.maximum(0.0007 - sign * (sim - 0.5 * (high + low)), 0.0)
        v = unit(
            v
            + np.float32(0.6 / max(1.0, np.count_nonzero(err) / 15.0))
            * (err @ direction)
        )
    return v


class Encoder:
    output_dim = 256

    def __init__(self, s, ranker):
        self.count = sum(int(a.size) for a in s.values()) + int(s["packed"].size)
        self.s = s
        self.heads = [
            {k[len(prefix) :]: v for k, v in s.items() if k.startswith(prefix)}
            for prefix in ("wide_", "edge_")
        ]
        self.frame = frame_from(s)
        codes = s["packed"].astype("u1")
        centers = np.stack([codes >> 4, codes & 15], axis=-1).reshape(len(codes), -1)
        self.centers = np.ascontiguousarray(unit(centers.astype("f") - 8).T)
        self.ranker = ranker
        self.corpus = None

    def num_parameters(self):
        return self.count

    def doc_quality(self, x):
        s = self.s
        length = np.linalg.norm(x, axis=1)
        z = np.column_stack([unit(x) * 16, (length - s["center"]) / s["width"]])
        linear = z @ s["w"]
        quadratic = z @ s["w2"] + np.einsum("ij,ij->i", z @ s["P"], z)
        neural = 0.0
        for i in range(4):
            W, b, w, v, c = [s["net%d%d" % (i, j)] for j in range(5)]
            neural += np.maximum(z @ W + b, 0) @ w + z @ v + c
        return np.column_stack([linear, quadratic, neural * 0.25])

    def affinity(self, x):
        # Approximate nearest center by probing a signed-coordinate bucket.
        # Multiple assignments per center allow for quantization error.
        z = unit(x @ self.s["kernel"])
        centers = self.centers
        axis = np.argmax(np.abs(z), axis=1)
        sign = np.where(z[np.arange(len(z)), axis] >= 0, 1, -1)
        peak = np.abs(centers).max(axis=0)
        prob = np.zeros(len(z), np.float32)
        for k in range(centers.shape[0]):
            for side in (-1, 1):
                rows = np.flatnonzero((axis == k) & (sign == side))
                close = centers[:, side * centers[k] >= peak - 0.085].copy()
                if rows.size and close.size:
                    similarity = (z[rows] @ close).max(axis=1)
                    prob[rows] = np.clip((similarity - 0.955) / 0.02, 0, 1)
        return prob

    def transform(self, x, is_query=False):
        s = self.s
        recovered = recover(x, self.frame)
        alt = alternate(recovered, s["cov_qm" if is_query else "cov_dm"], s["cov_sc"])
        raw = (recovered - s["mq" if is_query else "mx"]) @ s["projection"]
        semantic = residual(raw, s)
        original = unit(raw[:, :255])
        if not is_query:
            h = self.doc_quality(raw)
            bias = (
                0.018 * h[:, 0]
                + 0.004 * h[:, 1]
                + 0.018 * np.clip(h[:, 2], -7, 1)
                - 0.5 * self.affinity(raw)
            )
            # Separate the final cosine bias from the first-pass feedback prior.
            length = np.linalg.norm(raw, axis=1)
            final_bias = bias - 0.01 * (length - 17.0)
            vectors = np.column_stack([original, final_bias / 0.8])
            if len(x) >= 220:
                self.corpus = semantic
                self.original = original
                self.bias = bias
                self.den = np.sqrt(1 + (bias / 0.8) ** 2)
                self.lookup = index(original)
                self.ranker.set_corpus(original, h, semantic)
                self.ranker.length = length
                self.ranker.bias = bias
                self.alt = alt
                self.final_bias = final_bias
                self.final_den = np.sqrt(1 + (final_bias / 0.8) ** 2)
            return vectors
        out = np.column_stack([semantic, np.full(len(x), 0.8, "f")])
        if self.corpus is not None:
            for i, (q, p) in enumerate(zip(semantic, original)):
                # Dense retrieval and a separate sparse-assisted retrieval.
                a = self.corpus @ q
                v = self.original @ p
                sp = self.lookup(p[None])[0]
                r = self.ranker

                def feedback(sim, dual):
                    pool = top(((sim + self.bias) / self.den)[None], 220)[0]
                    k = pool[:100]
                    score = r.net(q, self.corpus[k], r.h[k])
                    if dual:
                        score = 0.5 * (score + r.net(p, self.corpus[k], r.h[k]))
                    w = softmax(score)
                    return w @ self.original[k] - self.original[pool[100:]].mean(
                        0
                    ), w.max()

                delta, confidence = feedback(a, False)
                hybrid, _ = feedback(0.5 * (a + v) + 0.09 * sp, True)
                out[i, :255] = unit(
                    q + 0.2 * (1 + 0.25 * (confidence - 0.3)) * (delta + hybrid)
                )
                expanded = out[i, :255].copy()
                if len(self.corpus) < 900:
                    r.context = (out[i].copy(), q, p)
                    r.second = None
                    continue
                sim = (self.original @ expanded + self.final_bias) / self.final_den
                shortlist = top(sim[None], 900)[0]
                j = shortlist[:300]
                features0, coarse = coverage_features(
                    p,
                    q,
                    expanded,
                    self.original[j],
                    r.h[j],
                    r.length[j],
                    a[j],
                    self.corpus[j] @ p,
                    self.alt[j] @ alt[i],
                )
                wide, edge = [correct(features0, head) for head in self.heads]
                target = np.argpartition(-(coarse + wide / 54.0), 99)[:100]
                denom = self.final_den[shortlist]
                out[i, :255] = refine_direction(
                    expanded,
                    self.original[shortlist] / denom[:, None],
                    self.final_bias[shortlist] / denom,
                    target,
                )
                r.context = (out[i].copy(), q, p)
                r.second = (j, expanded, 27 * coarse + wide, 27 * coarse + edge)
        return out


class Reranker:
    def __init__(self, models):
        self.models = models
        self.context = None
        self.second = None

    def num_parameters(self):
        return sum(
            int(a.size)
            for model in self.models + [self.head, self.pair]
            for a in model.values()
        )

    def set_corpus(self, docs, h, semantic):
        self.context = None
        self.second = None
        self.semantic = semantic
        self.docs = docs
        self.h = h
        self.order = np.argsort(docs[:, 0])
        self.keys = docs[self.order, 0]

    def net(self, q, d, h):
        return sum(attend(q, d, h, m) for m in self.models) / len(self.models)

    def score_candidates(self, query_vec, cand_doc_vecs):
        d = cand_doc_vecs[:, :255]
        if self.context is None or not np.allclose(
            query_vec, self.context[0], atol=1e-6
        ):
            return self.net(unit(query_vec[:255]), unit(d), np.zeros((len(d), 3), "f"))
        _, q, p = self.context
        # Align incoming candidate rows with corpus features, checking ties.
        start = np.searchsorted(self.keys, d[:, 0])
        j = self.order[start.clip(max=len(self.order) - 1)]
        for row in np.flatnonzero((self.docs[j] != d).any(1)):
            stop = np.searchsorted(self.keys, d[row, 0], side="right")
            near = self.order[start[row] : stop]
            match = near[(self.docs[near] == d[row]).all(1)]
            if not len(match):
                return unit(d) @ q
            j[row] = match[0]
        if self.second is None:
            return self.original_scores(j, q, p, query_vec[:255])
        # Keep the first-pass context for common candidates. Calibrate the
        # wider list's scores to that same scale for documents promoted later.
        indices, expanded, wide, edge = self.second
        first = self.original_scores(indices[:100], q, p, expanded)
        diff = edge[:100] - first
        first += 0.1 * np.clip(diff - diff.mean(), -1.0, 1.0)
        promoted = 0.8 * wide
        promoted += np.median(first - promoted[:100])
        promoted[:100] = first
        table = dict(zip(indices, promoted))
        floor = promoted.min()
        return np.array([table.get(idx, floor) for idx in j], dtype=np.float32)

    def original_scores(self, j, q, p, expanded):
        d = self.docs[j]
        sem, h = self.semantic[j], self.h[j]
        rough = 0.5 * (self.net(q, sem, h) + self.net(p, sem, h))
        if len(j) < 10:
            return rough
        rows = features(q, p, sem, d, h, self.length[j], rough)
        # A second opinion from the original and expanded query. Center the
        # disagreement so the two scorers need not share an intercept. Apply
        # a partial correction only when semantic evidence is stronger.
        direction = 0.75 * p + 0.25 * expanded
        semantic_score = 30.0 * (d @ direction + self.bias[j])
        gap = semantic_score - rough
        rescue = 0.4 * np.maximum(gap - gap.mean(), 0.0)
        extra = pair_bonus(p, d, h, self.length[j], rough, self.pair)
        return rough + correct(rows, self.head) + rescue + 0.15 * extra


def load_models(weights_path):
    with np.load(weights_path, allow_pickle=False) as z:
        state = {k: z[k].astype("f") for k in z if not k.startswith("rank_")}
        models = [
            {k[len(prefix) :]: z[k].astype("f") for k in z if k.startswith(prefix)}
            for prefix in ("rank_a_", "rank_b_")
        ]
        rank = Reranker(models)
        rank.pair = {k[10:]: z[k].astype("f") for k in z if k.startswith("rank_pair_")}
        rank.head = {k[7:]: z[k].astype("f") for k in z if k.startswith("rank_c_")}
    return Encoder(state, rank), rank
