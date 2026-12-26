# 金融问题检索与重排序

编码 2,048 维问题和文档向量，从 57,638 条文档中检索候选并重排前十。保留关键提交包中的代码和配套权重，并单列源目录 final 中的提交。

安装 requirements.txt 中的依赖。解压 Datasets.zip 后，将所选版本的 solution.py 和 weights.pt 放到含有 check_submission.py 和 Datasets/ 的评估目录，再运行 python check_submission.py。

[代码演变](EVOLUTION.md)

## 数据

Datasets.zip 共 680,552,232 字节，SHA-256 为 d6efbcfca77a3df9ac2ac708636afce2b63a2419c419c3e176b8a0318efbc301。

- Datasets/corpus_2048d.npy
- Datasets/train_queries_2048d.npy
- Datasets/train_candidates.npy
- Datasets/train_queries_2048d_view2.npy
- Datasets/dae_corpus_indices.npy
- Datasets/dae_corpus_2048d_view2.npy
- Datasets/train_qrels.json
- Datasets/val_queries_2048d.npy
- Datasets/val_candidates.npy
- Datasets/val_qrels.json
