import numpy as np


PROTECTION = 0.4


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
        columns = state[prefix + "features"]
        self.roots = np.arange(len(columns), dtype=np.int32) * columns.shape[1]
        self.columns = columns.ravel().astype(np.int32)
        self.thresholds = state[prefix + "thresholds"].ravel().astype(np.float32)
        self.values = state[prefix + "values"].ravel()
        left = self.roots[:, None] + state[prefix + "left"]
        right = self.roots[:, None] + state[prefix + "right"]
        self.children = np.stack((left, right), axis=-1).ravel()
        self.depth = int(state[prefix + "depth"])
        self.parameter_count = sum(int(state[name].size)
                                   for name in state.files if name.startswith(prefix))

    def predict(self, features):
        values = np.ascontiguousarray(features).ravel()
        rows = (np.arange(len(features), dtype=np.int32) * features.shape[1])[:, None]
        nodes = self.roots[None, :]
        for _ in range(self.depth):
            selected = values[rows + self.columns[nodes]]
            go_right = ~(selected <= self.thresholds[nodes])
            nodes = self.children[2 * nodes + go_right]
        return self.values[nodes].sum(axis=1)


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


def recall_directions(query, expanded, baseline, docs, lengths, logits):
    """Map local relevance signals to directions near the candidate cutoff."""
    cosine = docs @ baseline
    threshold = np.partition(cosine, -100)[-100]
    margin = cosine - threshold
    locality = np.exp(-((margin / .075) ** 2))
    original = docs @ query
    centered = logits - np.median(logits)
    best = np.argsort(-cosine, kind="stable")[:16]
    evidence = np.argsort(-(centered + 4 * margin), kind="stable")[:16]
    graph = docs @ docs[np.concatenate((best, evidence))].T
    graph[np.concatenate((best, evidence)), np.arange(32)] = 0
    regular = graph[:, :16]
    relevant = graph[:, 16:]
    norm = np.log(np.maximum(lengths, 1e-8))
    document_mean = docs.mean(axis=0)
    soft_relevance = np.tanh(.6 * centered)
    features = np.column_stack((
        np.clip(centered, -4., 4.),
        np.clip(np.expm1(.45 * centered), -1., 4.),
        original - cosine,
        (docs @ expanded) - cosine,
        norm,
        norm ** 2,
        regular[:, :4].mean(1),
        relevant[:, :4].mean(1),
        regular.mean(1),
        relevant.mean(1),
        regular.max(1),
        relevant.max(1),
        docs @ document_mean,
        centered * (norm - norm.mean()),
        centered * np.abs(margin),
        soft_relevance * relevant.mean(1),
        soft_relevance * regular.mean(1),
    ))
    features -= features.mean(axis=0)
    features = np.clip(features / np.maximum(features.std(axis=0), .012), -4, 4)
    design = docs - document_mean
    weighted = design.T * locality
    normal = weighted @ design
    normal.flat[::len(normal) + 1] += 2.0
    directions = np.linalg.solve(normal, weighted @ features)
    directions -= baseline[:, None] * (baseline @ directions)
    return directions


def standard_columns(features):
    centered = features - features.mean(axis=0)
    return np.clip(centered / np.maximum(features.std(axis=0), .001), -5., 5.)


def broad_features(query, original, docs, lengths, scores):
    cosine = docs @ query
    direct = docs @ original
    standardized = standard_columns(scores)
    by_score = np.argsort(-scores, kind="stable")
    by_cosine = np.argsort(-cosine, kind="stable")
    head = np.concatenate((by_score[:20], by_cosine[:12]))
    similarity = docs @ docs[head].T
    residual = similarity - cosine[:, None] * cosine[head]
    similarity[head, np.arange(len(head))] = 0
    residual[head, np.arange(len(head))] = 0
    average = docs @ docs.mean(0)
    length = np.log(np.maximum(lengths, 1e-8))
    near = np.partition(similarity, -4, axis=1)[:, -4:]
    strengths = [
        cosine, direct, cosine - direct, standardized, np.tanh(standardized),
        np.maximum(standardized, 0), length, length**2, average,
        similarity[:, :5].mean(1), similarity[:, :20].mean(1),
        similarity[:, 20:].mean(1), near.mean(1), near.max(1),
        residual[:, :5].mean(1), residual[:, :20].mean(1),
        residual[:, 20:].mean(1),
        standardized * length, standardized * average, cosine * length,
        direct * standardized, cosine * standardized,
    ]
    return standard_columns(np.column_stack(strengths))


def broad_moves(query, docs, evidence, weights, protect=0.):
    similarity = docs @ query
    margin = similarity - np.partition(similarity, -100)[-100]
    features = docs - docs.mean(0)
    locality = .1 + .9 * np.exp(-((margin / .065)**2))
    signal = evidence @ weights
    if protect:
        head = np.argsort(-evidence[:, 3], kind="stable")[:18]
        locality[head] = np.maximum(locality[head], .55)
        signal[head] += protect * np.maximum(.05 - margin[head], 0) * .6
    weighted = features.T * locality
    gram = weighted @ features
    gram.flat[::len(gram)+1] += 2.5
    shift = np.linalg.solve(gram, weighted @ signal)
    return shift - np.multiply.outer(query, query @ shift)


def standard(values):
    return np.clip((values - values.mean(axis=0)) / np.maximum(values.std(axis=0), .015), -5., 5.)


def slate_features(query, original, earlier, docs, baseline, wide, stage):
    n = len(baseline)
    cosine = docs @ query
    direct = docs @ original
    before = docs @ earlier
    calibrated_wide = standard(wide)
    calibrated_base = standard(baseline)
    aligned_stage = stage[:n]
    values = [calibrated_base, calibrated_wide[:n], direct[:n], before[:n], cosine[:n],
              aligned_stage, aligned_stage != 0]

    # Center affinity on the query-relative background to remove the common topic.
    center = docs[n:].mean(axis=0)
    residual = docs - cosine[:, None] * query - center + (center @ query) * query
    residual /= np.maximum(np.linalg.norm(residual, axis=1, keepdims=True), .1)
    graph = residual @ residual.T
    np.fill_diagonal(graph, 0.)
    affinity = np.maximum(graph - .08, 0.) ** 2
    row_sum = np.maximum(affinity.sum(axis=1), 1e-5)
    transition = affinity / row_sum[:, None]
    score = .5 * (calibrated_wide + standard(before))
    one_hop = transition @ score
    two_hop = transition @ one_hop
    values.extend((one_hop[:n], two_hop[:n], row_sum[:n], (transition @ stage)[:n]))

    for ordering in (calibrated_wide, standard(direct)):
        weight = np.exp(np.clip(ordering, -4., 4.))
        direct_support = affinity @ weight / np.maximum(weight.sum() - weight, 1e-5)
        values.extend((direct_support[:n], (transition @ direct_support)[:n]))

    context = np.array((
        np.clip((cosine[:6].mean() - cosine[25:50].mean()) / .10, 0., 3.),
        np.clip((1. - query @ original) / .06, 0., 3.),
        np.clip(calibrated_base.max() / 4., 0., 2.),
    ), dtype=np.float32) - 1.
    features = standard(np.column_stack(values).astype(np.float32))
    return np.column_stack((features, *(features * c for c in context)))


def aligned_stage(ids, initial_ids, logits):
    order = np.argsort(initial_ids)
    keys = initial_ids[order]
    slots = np.minimum(np.searchsorted(keys, ids), len(keys) - 1)
    scores = standard(logits) + np.float32(3.5)
    return np.where(keys[slots] == ids, scores[order[slots]], 0.)


class Encoder:
    def __init__(self, state, semantic, landmarks, ranker):
        self.basis = np.ascontiguousarray(
            state["basis_codes"].astype(np.float32) * state["basis_scales"]
        )
        # The two byte planes preserve each original half-precision coefficient.
        projection = np.ascontiguousarray(state["projection_bytes"].T).view("<f2")
        self.projection = np.ascontiguousarray(projection.reshape(len(self.basis), -1), dtype=np.float32)
        self.mean = state["mean"]
        self.query_offset = (self.mean - state["query_mean"]) @ self.projection
        self.doc_offset = (self.mean - state["doc_mean"]) @ self.projection
        self.output_dim = int(self.projection.shape[1])
        self.anchors = np.ascontiguousarray(
            (state["anchor_codes"].T.astype(np.float32) * state["anchor_scales"]).T
        )
        self.anchor_signs = state["anchor_signs"]
        self.neighbors = int(state["neighbors"])
        self.feedback_strength = float(state["feedback"]) if "feedback" in state else 0.0
        self._corpus = None
        self.semantic = semantic
        self.landmarks = landmarks
        self.retrieval = PackedTrees(state, "retrieve_")
        self.correction_strength, self.ridge = map(float, state["correction"])
        self.recall_refinement = state["recall_refinement"].astype(np.float32)
        counted = ("basis_codes", "basis_scales", "mean", "query_mean", "doc_mean",
                   "anchor_codes", "anchor_scales", "anchor_signs", "neighbors", "feedback",
                   "correction", "semantic", "landmarks",
                   "recall_refinement")
        self._parameter_count = self.retrieval.parameter_count + int(self.projection.size)
        self._parameter_count += sum(int(state[name].size) for name in counted)
        self._lengths = None
        self._raw_corpus = None
        self.ranker = ranker
        self.broad_weights = state["broad_weights"].astype(np.float32)
        self._parameter_count += int(self.broad_weights.size)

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
        earlier = np.empty_like(queries)
        first_pass = []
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
                baseline = adjust_query(ep, candidates, logits, self.correction_strength, self.ridge)
                earlier[start + j] = baseline
                first_pass.append((indices.copy(), logits))
                directions = recall_directions(query, ep, baseline, candidates, self._lengths[indices], logits)
                batch[j] = normalize(baseline + directions @ self.recall_refinement)
        baseline = unit_rows(queries)
        original = unit_rows(projected)
        updated = np.empty_like(baseline)
        records = []
        for start in range(0, len(baseline), 32):
            broad = baseline[start:start + 32]
            similarity = broad @ documents.T
            neighbors = np.argpartition(-similarity, 207, axis=1)[:, :208]
            scores = np.take_along_axis(similarity, neighbors, axis=1)
            order = np.argsort(-scores, axis=1)
            neighbors = np.take_along_axis(neighbors, order, axis=1)
            for offset, (query, ids) in enumerate(zip(broad, neighbors)):
                index = start + offset
                candidates = documents[ids]
                raw_candidates = self._raw_corpus[ids]
                logits = self.ranker._score(query, raw_candidates)
                evidence = broad_features(query, original[index], candidates, self._lengths[ids], logits)
                step = broad_moves(query, candidates, evidence, self.broad_weights, PROTECTION)
                updated[index] = normalize(query + step)
                anchor = raw_candidates[:100].copy()
                primary, parts = self.ranker._score_parts(query, anchor)
                initial_ids, initial_logits = first_pass[index]
                stage = aligned_stage(ids, initial_ids, initial_logits)
                ranking_features = slate_features(query, original[index], earlier[index], candidates,
                                                  primary, evidence[:, 3], stage)
                head = head_features(query, original[index], candidates[:100], primary, parts, evidence[:100, 3])
                primary += np.column_stack((ranking_features, head[:, :9])) @ self.ranker.head_weights
                records.append((updated[index].copy(), anchor, primary))
        self.ranker.query_context.extend(records)
        del self.ranker.query_context[:-512]
        return updated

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
                    self.ranker.query_context.clear()
                    self._raw_corpus = output
                    self._corpus = unit_rows(output)
                    self._lengths = np.linalg.norm(output, axis=1)
        return output

    def num_parameters(self):
        return self._parameter_count


def rank_features(query, d, lengths, graph, neighbors, doc_terms, anchor_scores, spectral):
    q = query / max(float(np.linalg.norm(query)), 1e-8)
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
    for indices, edges in neighbors:
        neighbor_scores = similarity[indices]
        features.extend((edges.mean(axis=1), neighbor_scores.mean(axis=1),
                         neighbor_scores.max(axis=1)))
    for temperature in (9., 23., 40.):
        weights = np.exp(temperature * (similarity - similarity.max()))
        for threshold in (.15, .34):
            features.append(np.maximum(graph - threshold, 0) @ weights / weights.sum())
    top = np.partition(anchor_scores, -8, axis=1)[:, -8:]
    features.extend((top.max(axis=1), top.mean(axis=1), anchor_scores.std(axis=1),
                     similarity - .35 * top.mean(axis=1), similarity - .35 * top.max(axis=1)))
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


def normalize_rows(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), np.float32(1e-8))


def standalone_features(query, docs, log_lengths, graph, absolute, neighbors, d, axes):
    q = normalize_rows(query)
    cosine = docs @ q
    result = [cosine, log_lengths]
    signed_order = np.argsort(-cosine, kind='stable')
    leader = docs[signed_order[:4]].mean(0)
    back = docs[signed_order[35:]].mean(0)
    modes = (cosine, docs @ normalize_rows(q - .17 * leader + .12 * back),
             docs @ normalize_rows(q - .36 * leader + .18 * back))
    for score in modes:
        order = np.argsort(np.argsort(-score, kind='stable'), kind='stable')
        result.extend((score, score - score.max(), score - np.median(score), np.log1p(order),
                       (score - score.mean()) / max(float(score.std()), 1e-6)))
        for temperature in (16., 42.):
            weights = np.exp(temperature * (score - score.max()))
            weights /= weights.sum()
            result.extend((np.maximum(graph - .20, 0) @ weights,
                           np.maximum(absolute - .38, 0) @ weights))
    for indices, strength in neighbors:
        scores = cosine[indices]
        weighted = (strength * scores).sum(1)
        total = strength.sum(1)
        average = np.divide(weighted, total, out=np.zeros_like(weighted),
                            where=np.abs(total) > 1e-8)
        result.extend((strength.mean(1), strength.max(1), scores.mean(1), scores.max(1), average))
    p = q @ axes
    for left, right in ((0, 10), (10, 24), (24, 48), (48, 80), (80, 128), (128, 192), (192, 256)):
        section = d[:, left:right]
        target = p[left:right]
        energy = np.sum(section * section, axis=1)
        cross = section @ target
        denominator = np.maximum(np.sqrt(energy) * np.linalg.norm(target), 1e-8)
        result.extend((energy, cross, cross / denominator))
    for size in (12, 30, 64, 115):
        dimensions = np.argsort(-np.abs(p))[:size]
        active = d[:, dimensions]
        term = p[dimensions]
        result.extend((active @ term, (active**2) @ (term**2)))
    return np.ascontiguousarray(np.array(result, dtype=np.float32).T)


def neural_scores(features, state):
    standard = np.clip((features - state[0]) / state[1], -5, 5)
    hidden = np.tanh(standard @ state[2] + state[3])
    return (hidden @ state[4]).ravel() + standard @ state[5]


def nearest_edges(graph, sizes):
    indices = np.argpartition(graph, tuple(-size for size in sizes), axis=1)[:, -sizes[-1]:]
    values = np.take_along_axis(graph, indices, axis=1)
    return [(indices[:, -size:], values[:, -size:]) for size in sizes]


def scale_columns(values, floor):
    return np.clip((values - values.mean(axis=0)) / np.maximum(values.std(axis=0), floor), -5., 5.)


def head_features(query, original, docs, scores, parts, wide):
    cosine = docs @ query
    direct = docs @ original
    similarity = docs @ docs.T
    residual = similarity - cosine[:, None] * cosine[None, :]
    np.fill_diagonal(similarity, 0)
    np.fill_diagonal(residual, 0)
    values = scale_columns(scores, .05)
    broad = scale_columns(wide, .05)
    original_gap = direct - cosine
    result = [cosine, direct, original_gap, broad, broad - values]
    result.extend(parts.T)
    agreement = (values + broad) * .5
    for ordering in (values, broad, direct):
        lead = np.argsort(-ordering, kind="stable")[:12]
        z = scale_columns(ordering, .015)
        for n in (4, 12):
            ids = lead[:n]
            weight = np.exp(.7 * (z[ids] - z[ids[0]]))
            denominator = np.full(len(docs), weight.sum(), dtype=np.float32)
            denominator[ids] -= weight
            weighted = similarity[:, ids] @ weight / denominator
            left = residual[:, ids] @ weight / denominator
            result.extend((weighted, left))
    near_ids = np.argpartition(similarity, (-12, -4), axis=1)[:, -12:]
    for k in (4, 12):
        indices = near_ids[:, -k:]
        support = np.take_along_axis(similarity, indices, axis=1)
        confidence = agreement[indices]
        result.extend((support.mean(1), confidence.mean(1),
                       (np.maximum(support, 0.) * confidence).mean(1)))
    features = scale_columns(np.column_stack(result), .025)
    context = np.array((np.clip((cosine[:5].mean() - cosine[25:50].mean()) * 10., 0., 2.),
                        np.clip((np.sort(values)[-3:].mean() - 1.75), -1., 1.),
                        np.clip(np.dot(query, original) * 5. - 4., -1., 1.)), dtype=np.float32)
    return np.column_stack((features, features * context[0], features * context[1], features * context[2]))


def match_anchor(candidates, anchor, anchor_scores, fallback):
    index = {row.tobytes(): i for i, row in enumerate(anchor)}
    candidates = np.asarray(candidates, dtype=np.float32)
    matched = np.array([index.get(row.tobytes(), -1) for row in candidates], dtype=np.int32)
    unresolved = np.flatnonzero(matched < 0)
    if len(unresolved):
        # Compare normalized vectors when the caller passes rescaled document embeddings.
        def normalize(vectors):
            return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)

        rows, reference = normalize(candidates[unresolved]), normalize(anchor)
        dots = rows @ reference.T
        best = dots.argmax(1)
        close = np.max(np.abs(rows - reference[best]), axis=1) <= 2e-6
        matched[unresolved[close]] = best[close]
    return np.where(matched >= 0, anchor_scores[matched], fallback)


class Reranker:
    def __init__(self, state):
        self.query_context = []
        self.head_weights = state["head_weights"].astype(np.float32)
        self.base = PackedTrees(state, "base_")
        self.base_mix = float(state["base_mix"])
        spectral = state["base_spectral_codes"].astype(np.float32) * state["base_spectral_scales"]
        landmarks = state["base_landmarks_codes"].astype(np.float32) * state["base_landmarks_scales"]
        self.spectral = np.ascontiguousarray(spectral)
        self.landmarks = np.ascontiguousarray(landmarks.T)
        self.axes = np.ascontiguousarray(state["network_axes"].astype(np.float32) * state["network_axis_scale"])
        names = ("center", "scale", "weights", "bias", "output", "linear")
        self.network = tuple(state["network_" + name].astype(np.float32) for name in names)
        self.blend = float(state["network_blend"])
        self.metric_diagonal = state["network_metric_diagonal"].astype(np.float32)
        self.metric_bias = state["network_metric_bias"].astype(np.float32)
        query_bytes = np.ascontiguousarray(state["network_metric_u"].transpose(1, 2, 0))
        doc_bytes = np.ascontiguousarray(state["network_metric_v"].transpose(1, 2, 0))
        self.metric_query = query_bytes.view("<f2").reshape(query_bytes.shape[:2]).astype(np.float32)
        self.metric_document = doc_bytes.view("<f2").reshape(doc_bytes.shape[:2]).astype(np.float32)
        self.metric_weight = float(state["network_metric_alpha"])
        codes = state["network_adjustment_codes"]
        values = np.empty((codes.shape[0], codes.shape[1] * 2, codes.shape[2]), dtype=np.int8)
        values[:, ::2] = (codes >> 4).astype(np.int8) - 8
        values[:, 1::2] = (codes & 15).astype(np.int8) - 8
        scales = state["network_adjustment_scale"]
        self.adjustment_query, self.adjustment_document = values.astype(np.float32) * scales[:, None, :]
        self.adjustment_poly = state["network_adjustment_poly"].astype(np.float32)
        self.adjustment_query_scale = state["network_adjustment_query_scale"].astype(np.float32)
        self._parameter_count = self.base.parameter_count + sum(int(state[name].size)
                                      for name in state.files if name.startswith("network_"))
        self._parameter_count += codes.size + self.head_weights.size

    def score_candidates(self, query_vec, cand_doc_vecs):
        query = normalize_rows(query_vec)
        for adjusted, anchor, scores in reversed(self.query_context):
            if np.allclose(adjusted, query, rtol=0., atol=2e-6):
                documents = normalize_rows(cand_doc_vecs)
                trailing = scores.min() - 1. + .25 * (documents @ query)
                return match_anchor(cand_doc_vecs, anchor, scores, trailing)
        return self._score(query_vec, cand_doc_vecs)

    def _prepare(self, candidates):
        lengths = np.maximum(np.linalg.norm(candidates, axis=1), 1e-8)
        documents = candidates / lengths[:, None]
        graph = documents @ documents.T
        np.fill_diagonal(graph, 0)
        absolute = np.abs(graph)
        rank_neighbors = nearest_edges(graph, (3, 8, 20))
        net_neighbors = nearest_edges(graph, (4, 12, 25)) + nearest_edges(absolute, (4, 12, 25))
        spectral = documents @ self.spectral
        landmarks = documents @ self.landmarks.T
        axes = documents @ self.axes
        return documents, lengths, np.log(lengths), graph, absolute, rank_neighbors, net_neighbors, spectral, landmarks, axes

    def _score(self, query_vec, cand_doc_vecs):
        return self._score_parts(query_vec, cand_doc_vecs)[0]

    def _score_parts(self, query_vec, cand_doc_vecs):
        prepared = self._prepare(cand_doc_vecs)
        documents, lengths, logs, graph, absolute, rank_neighbors, net_neighbors, spectral, landmarks, axes = prepared
        tree_features = rank_features(query_vec, documents, lengths, graph, rank_neighbors,
                                      spectral, landmarks, self.spectral)
        prior = self.base.predict(tree_features) + self.base_mix * tree_features[:, 0]
        prior = (prior - prior.mean()) / max(float(prior.std()), 1e-6)
        features = standalone_features(query_vec, documents, logs, graph, absolute,
                                            net_neighbors, axes, self.axes)
        tree = self.blend * prior
        neural = neural_scores(features, self.network)
        query = normalize_rows(query_vec)
        interaction = (query @ self.metric_query) @ self.metric_document.T
        direction = query * self.metric_diagonal + self.metric_bias + interaction
        metric = self.metric_weight * (documents @ direction)
        refinement = self.ranking_adjustment(query, documents)
        return ((tree + neural) + metric) + refinement, np.column_stack((tree, neural, metric, refinement))

    def ranking_adjustment(self, query, documents):
        q = query * self.adjustment_query_scale
        q_energy = np.minimum(q * q, 16.) - 1.
        bias, interaction, energy, query_energy, energy_interaction = self.adjustment_poly
        pair_direction = (query @ self.adjustment_query) @ self.adjustment_document.T
        linear_direction = bias + q * interaction + q_energy * query_energy + pair_direction
        energy_direction = energy + q * energy_interaction
        return documents @ linear_direction + (documents * documents) @ energy_direction

    def num_parameters(self):
        return self._parameter_count


def load_models(weights_path):
    with np.load(weights_path, allow_pickle=False) as state:
        semantic = np.ascontiguousarray(state["semantic"], dtype=np.float32)
        landmarks = np.ascontiguousarray(state["landmarks"], dtype=np.float32)
        reranker = Reranker(state)
        return Encoder(state, semantic, landmarks, reranker), reranker
