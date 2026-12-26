import io
import lzma

import numpy as np


def unit_rows(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, np.float32(1e-8))




def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), np.float32(1e-8))


def local_features(query, docs, lengths, semantic, landmarks):
    direct = docs @ query
    strongest = np.argsort(-direct, kind="stable")
    ranks = np.argsort(strongest, kind="stable")
    mean = direct.mean()
    spread = direct.std()
    result = [
        direct, lengths, direct - direct.max(), direct - mean,
        (direct - mean) / max(float(spread), 1e-6), np.log1p(ranks),
        np.full_like(direct, spread), np.full_like(direct, direct.max()),
    ]
    close = strongest[:30]
    core = docs[close]
    graph = docs @ core.T
    graph[close, np.arange(len(close))] = 0
    for n in (3, 8, 20):
        near = graph[:, :n]
        result.extend((near.mean(axis=1), near.max(axis=1), (near**2).mean(axis=1)))
    for temp in (8., 19., 36.):
        weights = np.exp(temp * (direct[close] - direct[close[0]]))
        weights /= weights.sum()
        for cut in (.0, .22, .45):
            result.append(np.maximum(graph - cut, 0) @ weights)
    all_edges = docs @ docs.T
    np.fill_diagonal(all_edges, 0)
    for n in (3, 8, 20):
        near = np.argpartition(all_edges, -n, axis=1)[:, -n:]
        edges = np.take_along_axis(all_edges, near, axis=1)
        neighbor = direct[near]
        result.extend((edges.mean(1), neighbor.mean(1), neighbor.max(1),
                       (edges*neighbor).sum(1) / np.maximum(edges.sum(1), 1e-6)))
    result.append(all_edges.mean(1))
    topic = docs @ semantic
    target = query @ semantic
    energy = np.zeros(len(docs), dtype=np.float32)
    cross_total = np.zeros(len(docs), dtype=np.float32)
    for left, right in ((0, 8), (8,24), (24,48), (48,80), (80,128), (128,160)):
        section = topic[:, left:right]
        desired = target[left:right]
        dot = section @ desired
        power = np.sum(section ** 2, axis=1)
        dot_norm = np.maximum(np.sqrt(power) * np.linalg.norm(desired), 1e-8)
        result.extend((dot, power, dot/dot_norm))
        energy += power
        cross_total += dot
    result.extend((direct-cross_total, 1-energy))
    doc_clusters = docs @ landmarks.T
    closest = np.partition(doc_clusters, -8, axis=1)[:, -8:]
    result.extend((closest.max(1), closest.mean(1), doc_clusters.std(1)))
    return np.array(result, dtype=np.float32).T


class PackedTrees:
    def __init__(self, state, prefix):
        self.columns = state[prefix + "features"]
        self.thresholds = state[prefix + "thresholds"]
        self.left = state[prefix + "left"]
        self.right = state[prefix + "right"]
        self.values = state[prefix + "values"]
        self.depth = int(state[prefix + "depth"])
        self.parameter_count = sum(int(state[name].size)
                                   for name in state.files if name.startswith(prefix))

    def predict(self, features):
        rows = np.arange(len(features))[:, None]
        trees = np.arange(len(self.columns))[None, :]
        nodes = np.zeros((len(features), len(self.columns)), dtype=np.int32)
        for _ in range(self.depth):
            columns = self.columns[trees, nodes]
            go_left = features[rows, columns] <= self.thresholds[trees, nodes]
            nodes = np.where(go_left, self.left[trees, nodes], self.right[trees, nodes])
        return self.values[trees, nodes].sum(axis=1)


def adjust_query(query, docs, logits, strength, ridge):
    # The correction is regularized in embedding space to preserve the original direction.
    direct = docs @ query
    center = np.median(logits)
    corrections = np.clip(logits - center, -3.5, 3.5)
    cutoff = np.partition(direct, -100)[-100]
    influence = .15 + .85 * np.exp(-np.abs(direct - cutoff) * 11)
    design = (docs - docs.mean(axis=0)) * np.sqrt(influence[:, None])
    normal = design.T @ design
    normal.flat[::len(normal)+1] += ridge
    step = np.linalg.solve(normal, design.T @ (corrections * np.sqrt(influence)))
    return normalize(query + strength * step)


def best_ids(values, count):
    pool = np.argpartition(-values, count - 1)[:count]
    return pool[np.argsort(-values[pool], kind="stable")]


def ordered_floor(values, floor, margin):
    sc = (values + np.arange(len(values), dtype=np.float32) * margin).copy()
    totals = []
    widths = []
    for value in sc:
        totals.append(float(value))
        widths.append(1)
        while len(totals) > 1 and totals[-2] * widths[-1] < totals[-1] * widths[-2]:
            total = totals.pop()
            width = widths.pop()
            totals[-1] += total
            widths[-1] += width
    left = 0
    for total, width in zip(totals, widths):
        sc[left:left+width] = max(total/width, floor + margin*(len(sc)-1))
        left += width
    return sc - np.arange(len(sc), dtype=np.float32) * margin


def encode_isotonic(query, corpus, winners, ridge, margin, rounds, guard, price=0):
    preferred = corpus[winners]
    for _ in range(rounds):
        scores = corpus @ query
        nearby = best_ids(scores, guard + len(winners))
        rivals = nearby[~np.isin(nearby, winners)][:guard]
        current = scores[winners]
        blockers = scores[rivals]
        if np.all(np.diff(current) < -margin / 3) and current[-1] > blockers[0] + margin / 3:
            break
        floor = blockers[price] + margin
        target = ordered_floor(current, floor, margin)
        rivals_delta = np.minimum(floor - margin - blockers, 0)
        vectors = np.concatenate((preferred, corpus[rivals]), axis=0)
        gram = vectors @ vectors.T
        gram.flat[::len(gram) + 1] += np.float32(ridge)
        delta = np.concatenate((target-current, rivals_delta))
        query = query + np.linalg.solve(gram, delta) @ vectors
        query = query / max(float(np.linalg.norm(query)), 1e-8)
    return query


class Encoder:
    def __init__(self, state, semantic, landmarks):
        self.basis = np.ascontiguousarray(
            state["basis_codes"].astype(np.float32) * state["basis_scales"]
        )
        # The two byte planes preserve each original half-precision coefficient.
        projection = np.ascontiguousarray(state["projection_bytes"].T).view("<f2")
        self.projection = np.ascontiguousarray(projection.reshape(len(self.basis), -1), dtype=np.float32)
        self.mean = state["mean"]
        self.query_offset = state["query_offset"]
        self.doc_offset = state["doc_offset"]
        self.output_dim = int(self.projection.shape[1])
        self.anchors = np.ascontiguousarray(
            (state["anchor_codes"].astype(np.float32) * state["anchor_scales"]).T
        )
        self.anchor_signs = state["anchor_signs"]
        self.neighbors = int(state["neighbors"])
        self.feedback_strength = float(state["feedback"]) if "feedback" in state else 0.0
        self._corpus = None
        self.semantic = semantic
        self.landmarks = landmarks
        self.retrieval = PackedTrees(state, "retrieve_")
        self.correction_strength, self.ridge = map(float, state["correction"])
        self.raw_corpus = None
        self.reference_ranker = None
        counted = ("basis_codes", "basis_scales", "mean", "query_offset", "doc_offset",
                   "anchor_codes", "anchor_scales", "anchor_signs", "neighbors", "feedback",
                   "correction", "semantic", "landmarks")
        self._parameter_count = self.retrieval.parameter_count + int(self.projection.size)
        self._parameter_count += sum(int(state[name].size) for name in counted)
        self._lengths = None

    def _orient(self, projected):
        # Local anchors vote on a consistent sign for each direction.
        similarity = projected @ self.anchors
        magnitude = np.abs(similarity)
        nearby = np.argpartition(magnitude, -self.neighbors, axis=1)[:, -self.neighbors:]
        scores = np.take_along_axis(similarity, nearby, axis=1)
        weights = np.abs(scores) ** 8
        votes = np.sum(np.sign(scores) * weights * self.anchor_signs[nearby], axis=1)
        signs = np.where(votes < 0, np.float32(-1), np.float32(1))
        return projected * signs[:, None]

    def _expand(self, projected):
        documents = self._corpus
        queries = unit_rows(projected)
        for start in range(0, len(queries), 32):
            batch = queries[start:start + 32]
            similarities = batch @ documents.T
            neighbors = np.argpartition(similarities, -380, axis=1)[:, -380:]
            scores = np.take_along_axis(similarities, neighbors, axis=1)
            order = np.argsort(-scores, axis=1)
            neighbors = np.take_along_axis(neighbors, order, axis=1)
            close = np.take_along_axis(scores, order[:, :4], axis=1)
            weights = np.exp(np.float32(30) * (close - close[:, :1]))
            foreground = np.einsum(
                "bn,bnd->bd", weights, documents[neighbors[:, :4]], optimize=False
            ) / weights.sum(axis=1, keepdims=True)
            background = documents[neighbors[:, 110:380]].mean(axis=1)
            expanded = unit_rows(
                batch + np.float32(self.feedback_strength) * (foreground - np.float32(0.75) * background)
            )
            for j, (query, ep, indices) in enumerate(zip(batch, expanded, neighbors[:, :256])):
                candidates = documents[indices]
                features = local_features(
                    query, candidates, self._lengths[indices], self.semantic, self.landmarks
                )
                logits = self.retrieval.predict(features)
                batch[j] = adjust_query(ep, candidates, logits, self.correction_strength, self.ridge)
                batch[j] = self._encode_ranking(ep, batch[j])
        return unit_rows(queries)

    def _encode_ranking(self, expanded, corrected):
        original = unit_rows(expanded[None])[0] @ self._corpus.T
        candidates = best_ids(original, 100)
        relevance = self.reference_ranker.predict(expanded, self.raw_corpus[candidates])
        winners = candidates[np.argsort(-relevance, kind="stable")[:10]]
        return encode_isotonic(corrected, self._corpus, winners, 0.025, 0.0013, 4, 60, 3)

    def transform(self, x, is_query=False):
        output = np.empty((len(x), self.output_dim), dtype=np.float32)
        offset = self.query_offset if is_query else self.doc_offset
        for start in range(0, len(x), 768):
            batch = np.asarray(x[start:start + 768], dtype=np.float32)
            observed = np.abs(batch) < 0.45
            centered = np.where(observed, batch - self.mean, np.float32(0))
            rows, cols = np.nonzero(~observed)
            if rows.size:
                missing_basis = self.basis[cols]
                for _ in range(2):
                    scores = centered @ self.basis
                    centered[rows, cols] = np.einsum(
                        "ij,ij->i", scores[rows], missing_basis, optimize=False
                    )
            projected = centered @ self.projection + offset
            output[start:start + len(batch)] = self._orient(projected)
        if self.feedback_strength:
            if is_query and self._corpus is not None:
                return self._expand(output)
            if not is_query and len(output) >= 380:
                if self._corpus is None or len(output) >= len(self._corpus):
                    self.raw_corpus = output
                    self._corpus = unit_rows(output)
                    self._lengths = np.linalg.norm(output, axis=1)
        return output

    def num_parameters(self):
        return self._parameter_count + self.reference_ranker.num_parameters()


def rank_features(query, docs, spectral, landmarks):
    q = query / max(float(np.linalg.norm(query)), 1e-8)
    lengths = np.maximum(np.linalg.norm(docs, axis=1), 1e-8)
    d = docs / lengths[:, None]
    similarity = d @ q
    order = np.argsort(-similarity, kind="stable")
    ordinal = np.argsort(order, kind="stable")
    features = [
        similarity,
        lengths,
        (similarity - similarity.mean()) / max(float(similarity.std()), 1e-6),
        similarity - similarity.max(),
        similarity - np.median(similarity),
        np.log1p(ordinal),
    ]
    graph = d @ d.T
    np.fill_diagonal(graph, 0)
    for k in (3, 8, 20):
        neighbors = np.argpartition(graph, -k, axis=1)[:, -k:]
        edges = np.take_along_axis(graph, neighbors, axis=1)
        neighbor_scores = similarity[neighbors]
        features.extend((edges.mean(axis=1), neighbor_scores.mean(axis=1),
                         neighbor_scores.max(axis=1)))
    for temperature in (9., 23., 40.):
        weights = np.exp(temperature * (similarity - similarity.max()))
        for threshold in (.15, .34):
            features.append(np.maximum(graph - threshold, 0) @ weights / weights.sum())
    anchor_scores = d @ landmarks.T
    top = np.partition(anchor_scores, -8, axis=1)[:, -8:]
    features.extend((top.max(axis=1), top.mean(axis=1), anchor_scores.std(axis=1),
                     similarity - .35 * top.mean(axis=1), similarity - .35 * top.max(axis=1)))
    doc_terms = d @ spectral
    query_terms = q @ spectral
    blocks = ((0, 8), (8, 24), (24, 48), (48, 80), (80, 128), (128, 192))
    total = np.zeros(len(d), dtype=np.float32)
    energy = np.zeros(len(d), dtype=np.float32)
    for start, stop in blocks:
        local = doc_terms[:, start:stop]
        target = query_terms[start:stop]
        cross = local @ target
        power = np.sum(local * local, axis=1)
        total += cross
        energy += power
        norm = np.sqrt(power) * np.linalg.norm(target)
        features.extend((cross, cross / np.maximum(norm, 1e-8), power))
    features.extend((similarity - total, 1 - energy))
    for k in (10, 26, 64):
        indices = np.argsort(-np.abs(query_terms))[:k]
        terms = doc_terms[:, indices]
        target = query_terms[indices]
        features.extend(((terms * target).sum(axis=1), (terms * terms) @ (target * target)))
    return np.array(features, dtype=np.float32).T


def decode_array(state, name, dtype, shape):
    return np.ascontiguousarray(state[name].T).view(dtype).reshape(shape)


class ReferenceRanker:
    def __init__(self, state):
        self.spectral = np.ascontiguousarray(
            decode_array(state, "base_spectral", "<f2", (256, 192)), dtype=np.float32
        )
        self.landmarks = np.ascontiguousarray(
            decode_array(state, "base_landmarks", "<f2", (192, 256)), dtype=np.float32
        )
        self.columns = state["base_features"]
        self.left = state["base_left"]
        self.right = state["base_right"]
        self.thresholds = decode_array(state, "base_thresholds", "<f4", self.columns.shape)
        self.values = decode_array(state, "base_values", "<f4", self.columns.shape)
        self.mix = float(state["base_mix"])
        self.depth = int(state["base_depth"])

    def predict(self, query, documents):
        features = rank_features(query, documents, self.spectral, self.landmarks)
        rows = np.arange(len(documents))[:, None]
        trees = np.arange(len(self.columns))[None, :]
        nodes = np.zeros((len(documents), len(self.columns)), dtype=np.int32)
        for _ in range(self.depth):
            columns = self.columns[trees, nodes]
            go_left = features[rows, columns] <= self.thresholds[trees, nodes]
            nodes = np.where(go_left, self.left[trees, nodes], self.right[trees, nodes])
        return features[:, 0] * self.mix + self.values[trees, nodes].sum(axis=1)

    def num_parameters(self):
        arrays = (self.spectral, self.landmarks, self.columns, self.left,
                  self.right, self.thresholds, self.values)
        return sum(int(array.size) for array in arrays) + 2


class Reranker:
    def score_candidates(self, query_vec, cand_doc_vecs):
        return normalize(cand_doc_vecs) @ normalize(query_vec)

    def num_parameters(self):
        return 0


def load_models(weights_path):
    with lzma.open(weights_path, "rb") as file:
        payload = io.BytesIO(file.read())
    with np.load(payload, allow_pickle=False) as state:
        semantic = np.ascontiguousarray(state["semantic"], dtype=np.float32)
        landmarks = np.ascontiguousarray(state["landmarks"], dtype=np.float32)
        encoder = Encoder(state, semantic, landmarks)
        encoder.reference_ranker = ReferenceRanker(state)
        return encoder, Reranker()
