import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from solution import load_models


def encode(model, x, is_query):
    out = np.asarray(model.transform(x, is_query=is_query), dtype=np.float32)
    if out.shape != (len(x), model.output_dim) or not np.isfinite(out).all():
        raise ValueError("Invalid encoder output")
    return out


def normalize(x):
    return x / np.maximum(1e-8, np.linalg.norm(x, axis=1, keepdims=True))


def main():
    root = Path(__file__).resolve().parent
    data = root / "Datasets"
    enc, rank = load_models(root / "weights.pt")
    counts = (enc.num_parameters(), rank.num_parameters())
    if type(enc.output_dim) is not int or not 1 <= enc.output_dim <= 256:
        raise ValueError("Invalid output_dim")
    if any(type(n) is not int or n < 0 for n in counts) or sum(counts) > 2_500_000:
        raise ValueError("Invalid parameter count")
    docs = encode(enc, np.load(data / "corpus_2048d.npy", mmap_mode="r"), False)
    corpus = normalize(docs)
    queries = np.load(data / "val_queries_2048d.npy", mmap_mode="r")
    labels = json.loads((data / "val_qrels.json").read_text())
    if len(queries) != 500 or len(labels) != len(queries):
        raise ValueError("Expected 500 validation queries with matching labels")
    recall = ndcg = 0.0
    for x, relevant in zip(queries, labels):
        query = encode(enc, x[None], True)
        sims = (normalize(query) @ corpus.T)[0]
        top = np.argpartition(-sims, 99)[:100]
        top = top[np.argsort(-sims[top])]
        scores = np.asarray(rank.score_candidates(query[0], docs[top]))
        if scores.shape != (100,) or not np.isfinite(scores).all():
            raise ValueError("Expected 100 finite reranker scores")
        best = top[np.argsort(-scores, kind="stable")[:10]]
        rel = set(relevant)
        if rel:
            recall += len(rel.intersection(top)) / len(rel)
            ideal = sum(1 / math.log2(i + 2) for i in range(min(10, len(rel))))
            ndcg += sum(1 / math.log2(i + 2) for i, doc in enumerate(best) if doc in rel) / ideal
    print(f"Public validation ({len(queries)} queries): Recall@100={recall/len(queries):.6f}  nDCG@10={ndcg/len(queries):.6f}")
    with TemporaryDirectory(dir=root) as temp:
        path = Path(temp) / "submission.zip"
        with ZipFile(path, "w", ZIP_DEFLATED) as archive:
            for name, limit in (("solution.py", 256_000), ("weights.pt", 12_000_000)):
                if not 0 < (root / name).stat().st_size <= limit:
                    raise ValueError(f"{name} exceeds the file limits")
                archive.write(root / name, name)
        if path.stat().st_size > 2_000_000:
            raise ValueError("ZIP exceeds 2,000,000 bytes")
        path.replace(root / "submission.zip")
    print("Ready to upload: submission.zip")


if __name__ == "__main__":
    main()
