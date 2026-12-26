from pathlib import Path

import numpy as np
import torch


class Encoder:
    def __init__(self, scale):
        self.scale = scale
        self.output_dim = int(scale.size)

    def transform(self, x, is_query=False):
        return np.ascontiguousarray(x[:, :self.output_dim] * self.scale, dtype=np.float32)

    def num_parameters(self):
        return self.output_dim


class Reranker:
    def score_candidates(self, query_vec, cand_doc_vecs):
        return cand_doc_vecs @ query_vec

    def num_parameters(self):
        return 0


def load_models(weights_path):
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    return Encoder(state["scale"].numpy()), Reranker()


if __name__ == "__main__":
    weights = Path(__file__).with_name("weights.pt")
    if weights.exists():
        raise SystemExit("weights.pt already exists")
    torch.save({"scale": torch.ones(32)}, weights)
