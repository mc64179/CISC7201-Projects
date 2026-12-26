import io
import lzma
from pathlib import Path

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
    nearest = np.argpartition(all_edges, (-20, -8, -3), axis=1)[:, -20:]
    proximity = np.take_along_axis(all_edges, nearest, axis=1)
    for n in (3, 8, 20):
        near = nearest[:, -n:]
        edges = proximity[:, -n:]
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


def recall_shift(query, expanded, baseline, docs, lengths, logits, coefficients):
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
    shift = np.linalg.solve(normal, weighted @ (features @ coefficients))
    return shift - baseline * (baseline @ shift)


class DocumentPrior:
    def __init__(self, state):
        self.kernel = state['prior_kernel']
        packed = state['prior_radial']
        radial = np.stack([packed >> 4, packed & 15],axis=-1).reshape(len(packed),-1)
        self.topics = np.ascontiguousarray(unit_rows(radial.astype(np.float32)-8).T)
        self.models = []
        for i in range(4):
            items = [state['prior_model%d%d'%(i,k)].astype(np.float32) for k in range(5)]
            items[0] *= state['prior_gain%d'%i]
            self.models.append(items)
        self.linear = state['prior_linear']
        self.hidden = state['prior_hidden'].astype(np.float32)
        self.bias = state['prior_bias']
        self.output = state['prior_output']
        self.contrast = state['prior_contrast']
        self.center_score = state['prior_center']
        self.offset = state['prior_offset']
        self.matrix = np.zeros((256,256),dtype=np.float32)
        triangle = np.triu_indices(256)
        self.matrix[triangle] = state['prior_quadratic']
        self.matrix[(triangle[1],triangle[0])] = self.matrix[triangle]
        self.parameter_count = packed.size + sum(int(state[k].size) for k in state.files if k.startswith('prior_'))
        self.vectors = None
        self.last_query = None
        self.original_query = None

    def predict(self, documents):
        quality = documents @ self.linear + self.offset
        quality += np.sum((documents @ self.matrix)*documents,axis=1)
        projected = unit_rows(documents @ self.kernel)
        evidence = np.empty(len(documents),dtype=np.float32)
        for start in range(0,len(documents),384):
            block = slice(start,start+384)
            sims = projected[block] @ self.topics
            evidence[block] = sims.max(1)
        confidence = np.clip((evidence-.90)/.05,0,1)
        retrieval = .04*quality - .20*confidence
        hidden = np.maximum(documents @ self.hidden + self.bias, 0)
        nonlinear = hidden @ self.output
        nonlinear -= self.center_score
        ranking = .8*quality + .6*nonlinear - 8*confidence
        contrast = documents @ self.contrast[:256] + hidden @ self.contrast[256:]
        return retrieval, ranking, confidence, quality, nonlinear, contrast

    def encode_documents(self, vectors):
        normalized = unit_rows(vectors)
        shift, bonus, confidence, quality, nonlinear, contrast = self.predict(normalized)
        encoded = normalized.copy()
        encoded[:,0] = np.clip(shift/.55,-.35,.12)
        if self.vectors is None or len(vectors) >= len(self.vectors):
            self.reference = encoded.copy()
            self.reference_norm = np.linalg.norm(encoded,axis=1).clip(min=1e-8)
            self.axis = normalized[:,0].copy()
            self.bias_axis = encoded[:,0].copy()
            z = normalized*16
            neural = sum(np.maximum(z@W+b,0)@w + z@v + o for W,b,w,v,o in self.models)*.25
            density = np.sum((normalized @ (normalized.T@normalized/len(z))) * normalized,1)
            density = (density-density.mean())/max(float(density.std()),1e-7)
            self.neural = neural
            prior = .025*quality - .52*confidence + .013*np.clip(neural,-7,1)-.012*density
            encoded[:,0] = prior/.8
            self.vectors = vectors
            self.normalized = normalized
            self.bonus = bonus
            self.confidence = confidence
            self.quality = quality
            self.nonlinear = nonlinear
            self.contrast_scores = contrast
            # Match normalized input vectors to their cached full embeddings.
            self.lengths = np.maximum(np.linalg.norm(normalized[:,1:],axis=1),1e-8)
            keys = normalized[:,-1] / self.lengths
            self.index = np.argsort(keys)
            self.keys = keys[self.index]
        return encoded

    def encode_queries(self, vectors, original=None):
        self.last_query = vectors[-1] if len(vectors) else None
        self.original_query = normalize(original[-1]) if original is not None and len(original) else self.last_query
        encoded = vectors.copy()
        encoded[:,0] = .55
        return encoded

    def recover(self, query, candidates):
        q = query.copy()
        q[0] = 0
        q = normalize(q)
        if self.last_query is not None and np.allclose(q[1:],normalize(self.last_query[1:]),atol=1e-6):
            q = self.last_query
        if self.vectors is not None and len(self.vectors):
            semantic = unit_rows(candidates[:,1:])
            offsets = np.searchsorted(self.keys,semantic[:,-1])
            nearby = self.index[np.clip(offsets[:,None]+np.arange(-2,3),0,len(self.keys)-1)]
            delta = self.normalized[nearby,1:] - semantic[:,None,:]*self.lengths[nearby,None]
            distances = np.einsum('ijk,ijk->ij',delta,delta)
            best = np.argmin(distances,axis=1)
            if distances.min(axis=1).max() < 1e-9:
                indices = nearby[np.arange(len(best)),best]
                return q,self.vectors[indices],self.bonus[indices],indices
        vectors = candidates.copy()
        vectors[:,0] = 0
        docs = unit_rows(vectors)
        return q,docs,self.predict(docs)[1],None


class Encoder:
    def __init__(self, state, semantic, landmarks):
        self.basis = np.ascontiguousarray(
            state["basis_codes"].astype(np.float32) * state["basis_scales"]
        )
        self.projection = state["projection_codes"].astype(np.float32) * state["projection_scale"]
        self.mean = state["mean"]
        self.query_offset = (self.mean - state["query_mean"]) @ self.projection
        self.doc_offset = (self.mean - state["doc_mean"]) @ self.projection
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
        self.recall_refinement = state["recall_refinement"].astype(np.float32)
        counted = ("projection_scale", "basis_codes", "basis_scales", "mean", "query_mean", "doc_mean",
                   "anchor_codes", "anchor_scales", "anchor_signs", "neighbors", "feedback",
                   "correction", "semantic", "landmarks",
                   "recall_refinement")
        self._parameter_count = self.retrieval.parameter_count + int(self.projection.size)
        self._parameter_count += sum(int(state[name].size) for name in counted)
        self._lengths = None
        self.prior = DocumentPrior(state)
        self._parameter_count += self.prior.parameter_count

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
                baseline = adjust_query(ep, candidates, logits, self.correction_strength, self.ridge)
                shift = recall_shift(query, ep, baseline, candidates, self._lengths[indices], logits,
                                     self.recall_refinement)
                batch[j] = normalize(baseline + shift)
        return unit_rows(queries)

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
                expanded = self._expand(output)
                result = np.empty_like(expanded)
                for i, query in enumerate(expanded):
                    result[i] = self.decoder.feedback(query, output[i])
                return result
            if not is_query and len(output) >= 380:
                if self._corpus is None or len(output) >= len(self._corpus):
                    self._corpus = unit_rows(output)
                    self._lengths = np.linalg.norm(output, axis=1)
        if is_query:
            return self.prior.encode_queries(unit_rows(output))
        return self.prior.encode_documents(output)

    def num_parameters(self):
        return self._parameter_count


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


def normalize_rows(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), np.float32(1e-8))


def standalone_features(query, candidates, axes):
    q = normalize_rows(query)
    docs = normalize_rows(candidates)
    cosine = docs @ q
    graph = docs @ docs.T
    np.fill_diagonal(graph, 0.)
    absolute = np.abs(graph)
    result = [cosine, np.log(np.maximum(np.linalg.norm(candidates, axis=1), 1e-8))]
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
    for edges in (graph, absolute):
        for size in (4, 12, 25):
            neighborhood = np.argpartition(edges, -size, axis=1)[:, -size:]
            strength = np.take_along_axis(edges, neighborhood, axis=1)
            neighbors = cosine[neighborhood]
            weighted = (strength * neighbors).sum(1)
            total = strength.sum(1)
            average = np.divide(weighted, total, out=np.zeros_like(weighted),
                                where=np.abs(total) > 1e-8)
            result.extend((strength.mean(1), strength.max(1), neighbors.mean(1),
                           neighbors.max(1), average))
    d = docs @ axes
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


class Reranker:
    def __init__(self, state, prior):
        self.prior = prior
        self.pair_weights = state['network_pair_weights']
        self.neighbor_weights = state['network_neighbor_weights']
        self.list_weights = state['network_list_weights']
        self.query_view = state['network_left'].astype(np.float32) * state['network_left_scale']
        self.doc_view = state['network_right'].astype(np.float32) * state['network_right_scale']
        self.base = PackedTrees(state, "base_")
        self.base_mix = float(state["base_mix"])
        spectral = state["base_spectral_codes"].astype(np.float32) * state["base_spectral_scales"]
        landmarks = state["base_landmarks_codes"].astype(np.float32) * state["base_landmarks_scales"]
        self.spectral = np.ascontiguousarray(spectral)
        left, right = state['network_view_codes'].astype(np.float32)
        axes = self.spectral[:, :len(left)]
        self.view_query = (axes @ left) * state['network_view_scale']
        self.view_doc = axes @ right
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
        # Two coefficients per adjustment byte, two bytes per metric coefficient.
        self._parameter_count += codes.size - self.metric_query.size - self.metric_document.size

    def feedback(self, query, original):
        p = self.prior
        key = p.encode_queries(query[None], original[None])[0]
        cosine = p.normalized @ query
        sim = (cosine-query[0]*p.axis+.55*p.bias_axis)/p.reference_norm
        order = np.argpartition(-sim,219)[:220]
        order = order[np.argsort(-sim[order])]
        ref = order[:100]
        scores = self.first_pass(key,p.reference[ref],cosine)
        weights = np.exp(.60*(scores-scores.max()))
        change = (weights/weights.sum()) @ p.normalized[ref] - p.normalized[order[100:]].mean(0)
        final = normalize(query+.4*change)
        final[0] = .8
        self.context = (final.copy(),key,ref,scores)
        return final

    def score_candidates(self, query_vec, cand_doc_vecs):
        ctx = getattr(self,'context',None)
        if ctx is None or not np.allclose(ctx[0],query_vec,atol=1e-6):
            return self.first_pass(query_vec,cand_doc_vecs)
        _,key,ref,prior = ctx
        query,raw,bonus,ids = self.prior.recover(key,cand_doc_vecs)
        if ids is None:
            return self.base_score(query,raw) + bonus
        # Calibrate late entrants against the first-pass retrieval boundary.
        p = self.prior
        margin = p.normalized[ids] @ query - p.normalized[ref[-1]] @ query
        scores = np.median(prior) + 15.*margin + bonus - 3.
        i,j = np.nonzero(ids[:,None] == ref)
        scores[i] = prior[j]
        return scores

    def first_pass(self, query_vec, cand_doc_vecs, similarity=None):
        query, raw, bonus, indices = self.prior.recover(query_vec,cand_doc_vecs)
        scores = self.base_score(query,raw)
        if indices is not None and len(self.prior.vectors) >= 100:
            if similarity is None:
                similarity = self.prior.normalized @ query
            size = min(len(similarity), 208)
            nearby = np.argpartition(-similarity, size-1)[:size]
            nearby = nearby[np.argsort(-similarity[nearby])]
            anchor = nearby[:100]
            previous = self.base_score(query,self.prior.vectors[anchor])
            new, old = np.nonzero(indices[:,None]==anchor)
            scores[new] += .65*(previous[old]-scores[new])
            extra = nearby[~np.isin(nearby, indices)][:108]
            context = np.concatenate((indices, extra))
            original = self.prior.original_query if query is self.prior.last_query else query
            quality = self.prior.quality[indices]
            features = self.pair_features(self.prior.normalized[indices], query, original,
                                          scores + 1.4 * quality, quality,
                                          self.prior.normalized[context], self.prior.confidence[context])
            scores += features @ self.pair_weights
            # Compare the unexpanded question with each candidate in the paired subspace.
            alignment = (self.prior.normalized[indices] @ self.doc_view) @ (original @ self.query_view)
            scores += .15 * (alignment - alignment.mean()) / max(float(alignment.std()), 1e-6)
            base = scores + bonus
            leader = np.argmax(base)
            evidence = .8 * quality + .6 * self.prior.nonlinear[indices]
            features = self.neighbor_features(self.prior.normalized[context], query, original,
                                              scores + evidence, self.prior.quality[context],
                                              self.prior.confidence[context])
            adjusted = base + features @ self.neighbor_weights
            slate = self.list_features(self.prior.normalized[indices], original, query,
                                       adjusted, features[:, :44])
            adjusted += slate @ self.list_weights
            # Keep a finite preference for the initial winner so a challenger can overtake it.
            adjusted[leader] += .75
            # Use the score margin to limit corrections on close decisions.
            top = np.partition(adjusted, -2)[-2:]
            gap = top[1] - top[0]
            strength = .30 * min(.25 + .5 * float(gap), 1.6)
            adjusted += strength * self.prior.contrast_scores[indices]
            # Use a second, paired-view metric to refine the order below the top result.
            best = np.argmax(adjusted)
            margin = adjusted[best] - np.partition(adjusted, -2)[-2]
            direction = self.view_doc @ (original @ self.view_query)
            match = self.prior.normalized[indices] @ direction
            match = (match - match.mean()) / max(float(match.std()), 1e-8)
            adjusted += .10 * np.clip(2. / (1. + margin), .25, 1.5) * match
            adjusted[best] = max(adjusted[best], adjusted.max() + .001)
            return adjusted
        return scores + bonus

    @staticmethod
    def list_features(docs, original, query, scores, neighbors):
        order = np.argsort(-scores, kind='stable')
        gaps = scores - scores[order[0]]
        cosine = docs @ original
        graph = docs @ docs.T
        residual = graph - np.outer(cosine, cosine)
        norm = np.sqrt(np.maximum(1 - cosine*cosine, .001))
        residual /= np.outer(norm, norm)
        fields = [np.log1p(np.argsort(order)), gaps]
        for edges in (graph, residual):
            np.fill_diagonal(edges, -1)
            for temp in (.6, 1.4):
                probs = np.exp(temp * gaps)
                other = np.maximum(probs.sum() - probs, 1.e-6)
                fields.append((edges @ probs + probs) / other)
                fields.append(np.maximum(edges - .35, 0) @ probs / other)
                affinity = np.exp(12 * (edges - .6))
                np.fill_diagonal(affinity, 0)
                fields.append(np.log(np.maximum(affinity @ probs / other, 1.e-7)))
            fields.append(edges[:, order[:4]].max(1))
        context = np.column_stack(fields)
        context = np.clip((context-context.mean(0)) / np.maximum(context.std(0), .01), -4, 4)

        bands = []
        for start, end in ((0,64), (64,128), (128,192), (192,224), (224,240),
                           (240,248), (248,256), (0,192), (0,240)):
            block = docs[:, start:end]
            raw = original[start:end]
            match = block @ raw
            length = np.linalg.norm(block, axis=1)
            bands.extend((match, match / np.maximum(length, .01), length,
                          block @ (raw - query[start:end])))
        bands = np.column_stack(bands)
        bands = np.clip((bands-bands.mean(0)) / np.maximum(bands.std(0), .001), -4, 4)
        x = np.column_stack((neighbors, context, bands)).astype(np.float32)
        return np.column_stack((x, x * np.clip(x[:, 3:4], -2, 3), x*x))

    @staticmethod
    def neighbor_features(docs, query, original, score, quality, confidence):
        count = len(score)
        cosine = docs @ query
        direct = docs @ original
        # Compare ordinary neighborhoods with those after removing the query direction.
        direction = normalize_rows(docs - query[None, :] * cosine[:, None])
        prior = 1 / (1 + np.exp(1.5 - quality))
        features = np.column_stack([confidence - prior, confidence, quality, direct, cosine])
        fields = [direct[:count], cosine[:count], quality[:count], score]
        for vectors in (docs, direction):
            edges = vectors[:count] @ vectors.T
            np.fill_diagonal(edges, -1)
            for temperature in (9., 22.):
                weights = np.exp(temperature * (edges - .6))
                weights /= weights.sum(1, keepdims=True)
                fields.extend((weights @ features).T)
                fields.append(np.sum(weights * edges, 1))
                for group in (confidence, 1 - confidence):
                    prob = weights * group
                    prob /= np.maximum(prob.sum(1, keepdims=True), 1.e-6)
                    fields.extend([prob @ direct, np.sum(prob * edges, 1)])
        x = np.column_stack(fields)
        x = np.clip((x - x.mean(0)) / np.maximum(x.std(0), .005), -4, 4)
        best = np.sort(score)[-3:]
        strength = np.clip((best[-1] - best[0]) / 2, 0, 3) - 1
        return np.column_stack((x, x * np.clip(x[:, 3:4], -2, 3), x*x, x*strength, x*x[:, 2:3]))

    @staticmethod
    def pair_features(docs, query, original, base, quality, context, confidence):
        direct = docs @ original
        cosine = docs @ query
        graph = docs @ context.T
        # Candidates are the first rows in context. Exclude their self-matches.
        np.fill_diagonal(graph, -1)
        features = [cosine, direct, direct - cosine, base, quality]
        relevance = context @ original
        for temperature in (7., 16., 28.):
            weights = np.exp(temperature * (graph - .6))
            weights /= weights.sum(axis=1, keepdims=True)
            features.extend([weights @ confidence, weights @ relevance,
                             np.sum(weights * graph, axis=1)])
        x = np.column_stack(features)
        x = np.clip((x - x.mean(0)) / np.maximum(x.std(0), .01), -4, 4)
        top = np.argsort(-base)[:3]
        strength = np.clip((base[top[0]] - base[top[2]]) / 2, 0, 3) - 1
        return np.column_stack([x, x * np.clip(x[:, 3:4], -2, 3), x * strength, x * x])

    def base_score(self, query_vec, cand_doc_vecs):
        tree_features = rank_features(query_vec, cand_doc_vecs, self.spectral, self.landmarks)
        prior = self.base.predict(tree_features) + self.base_mix * tree_features[:, 0]
        prior = (prior - prior.mean()) / max(float(prior.std()), 1e-6)
        features = standalone_features(query_vec, cand_doc_vecs, self.axes)
        baseline = self.blend * prior + neural_scores(features, self.network)
        query = normalize_rows(query_vec)
        documents = normalize_rows(cand_doc_vecs)
        interaction = (query @ self.metric_query) @ self.metric_document.T
        direction = query * self.metric_diagonal + self.metric_bias + interaction
        previous = baseline + self.metric_weight * (documents @ direction)
        score = previous + self.ranking_adjustment(query, documents)
        return score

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
    payload = lzma.decompress(Path(weights_path).read_bytes())
    with np.load(io.BytesIO(payload), allow_pickle=False) as state:
        semantic = np.ascontiguousarray(state["semantic"], dtype=np.float32)
        landmarks = np.ascontiguousarray(state["landmarks"], dtype=np.float32)
        encoder = Encoder(state, semantic, landmarks)
        encoder.decoder = Reranker(state,encoder.prior)
        return encoder,encoder.decoder
