import numpy as np


class Encoder:
    def __init__(self, basis_codes, basis_scales, projection, mean, query_mean, doc_mean):
        self.basis = np.ascontiguousarray(basis_codes.astype(np.float32) * basis_scales)
        self.projection = np.ascontiguousarray(projection, dtype=np.float32)
        self.mean = mean
        # Center in the input space for imputation and apply domain centering
        # in the output space once the missing coordinates have been filled.
        self.query_offset = (mean - query_mean) @ self.projection
        self.doc_offset = (mean - doc_mean) @ self.projection
        self.output_dim = int(self.projection.shape[1])
        self._parameter_count = int(basis_codes.size + basis_scales.size + projection.size
                                    + mean.size + query_mean.size + doc_mean.size)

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
            output[start:start + len(batch)] = centered @ self.projection + offset
        return output

    def num_parameters(self):
        return self._parameter_count


def candidate_features(query, docs, centroid):
    doc_norm = np.maximum(np.linalg.norm(docs, axis=1), 1e-8)
    query_norm = np.maximum(np.linalg.norm(query), 1e-8)
    d = docs / doc_norm[:, None]
    q = query / query_norm
    similarity = d @ q

    nearest = d @ d.T
    np.fill_diagonal(nearest, -1)
    top_neighbors = np.argpartition(nearest, -8, axis=1)[:, -8:]
    neighbor_sim = np.take_along_axis(nearest, top_neighbors, axis=1)
    neighbor_query = similarity[top_neighbors]

    cross = d * q
    blocks = np.array_split(cross, 6, axis=1)
    features = [
        similarity,
        similarity * doc_norm,
        doc_norm,
        np.full(len(d), query_norm, dtype=np.float32),
        similarity - similarity.max(),
        similarity - similarity.mean(),
        (similarity - similarity.mean()) / max(float(similarity.std()), 1e-6),
        np.argsort(np.argsort(-similarity, kind="stable"), kind="stable") / (len(d) - 1),
        d @ centroid,
        neighbor_sim.max(axis=1),
        neighbor_sim.mean(axis=1),
        neighbor_query.max(axis=1),
        neighbor_query.mean(axis=1),
        (neighbor_sim * neighbor_query).sum(axis=1) / np.maximum(neighbor_sim.sum(axis=1), 1e-6),
        nearest.mean(axis=1),
    ]
    features.extend(block.sum(axis=1) for block in blocks)
    for block in np.array_split(d, 6, axis=1):
        features.append(np.linalg.norm(block, axis=1))
    return np.asarray(features, dtype=np.float32).T


class Reranker:
    def __init__(self, centroid, node_features, thresholds, left, right, values, mix):
        self.centroid = centroid
        self.node_features = node_features
        self.thresholds = thresholds
        self.left = left
        self.right = right
        self.values = values
        self.mix = float(mix)

    def score_candidates(self, query_vec, cand_doc_vecs):
        features = candidate_features(query_vec, cand_doc_vecs, self.centroid)
        rows = np.arange(len(cand_doc_vecs))[:, None]
        trees = np.arange(len(self.node_features))[None, :]
        nodes = np.zeros((len(cand_doc_vecs), len(self.node_features)), dtype=np.int32)
        # Leaf entries point back to themselves and all trees have depth at most four.
        for _ in range(4):
            columns = self.node_features[trees, nodes]
            go_left = features[rows, columns] <= self.thresholds[trees, nodes]
            nodes = np.where(go_left, self.left[trees, nodes], self.right[trees, nodes])
        return features[:, 0] * self.mix + self.values[trees, nodes].sum(axis=1)

    def num_parameters(self):
        return int(self.centroid.size + self.node_features.size + self.thresholds.size
                   + self.left.size + self.right.size + self.values.size + 1)


def load_models(weights_path):
    with np.load(weights_path, allow_pickle=False) as state:
        encoder = Encoder(
            state["basis_codes"], state["basis_scales"], state["projection"],
            state["mean"], state["query_mean"], state["doc_mean"]
        )
        reranker = Reranker(
            state["rank_centroid"], state["rank_features"], state["rank_thresholds"],
            state["rank_left"], state["rank_right"], state["rank_values"], state["rank_mix"]
        )
    return encoder, reranker
