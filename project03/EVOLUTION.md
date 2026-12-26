# 代码演变

按源文件名整理。顶层定义变化以表中前一行为参照。同名定义内部的改动可直接比较代码。

- 早期提交包含编码器和候选文档特征。submission6 加入树模型与查询调整。submission14 加入多阶段候选特征。submission21 引入文档先验与神经评分。submission34 与 submission35 保留两种后期实现，分别可见向量恢复和余弦方向，以及残差与注意力相关实现。

| 源文件或提交包 | 快照 | 行数 | 顶层定义变化 |
| --- | --- | ---: | --- |
| 课程起始模板 | [solution.py](solution.py) | 36 | + Encoder, Reranker, load_models |
| submission.zip | [versions/submission/solution.py](versions/submission/solution.py) | 114 | + candidate_features |
| submission6.zip | [versions/submission6/solution.py](versions/submission6/solution.py) | 369 | + PackedTrees, ReferenceRanker, adjust_query, best_ids, decode_array, encode_isotonic, local_features, normalize, ordered_floor, rank_features, unit_rows / − candidate_features |
| submission14.zip | [versions/submission14/solution.py](versions/submission14/solution.py) | 656 | + aligned_stage, broad_features, broad_moves, head_features, match_anchor, nearest_edges, neural_scores, normalize_rows, recall_directions, scale_columns, slate_features, standalone_features, standard, standard_columns / − ReferenceRanker, best_ids, decode_array, encode_isotonic, ordered_floor |
| submission21.zip | [versions/submission21/solution.py](versions/submission21/solution.py) | 578 | + DocumentPrior, recall_shift / − aligned_stage, broad_features, broad_moves, head_features, match_anchor, nearest_edges, recall_directions, scale_columns, slate_features, standard, standard_columns |
| submission34.zip | [versions/submission34/solution.py](versions/submission34/solution.py) | 224 | + best, cosine_direction, frame_from, recover, unit / − DocumentPrior, PackedTrees, adjust_query, local_features, neural_scores, normalize, normalize_rows, rank_features, recall_shift, standalone_features, unit_rows |
| submission35.zip | [versions/submission35/solution.py](versions/submission35/solution.py) | 570 | + alternate, attend, correct, coverage_features, features, index, pair_bonus, pair_features, refine_direction, residual, silu, softmax, top / − best, cosine_direction |
| final/submission.zip | [versions/final/solution.py](versions/final/solution.py) | 730 | + DocumentPrior, PackedTrees, adjust_query, local_features, neural_scores, normalize, normalize_rows, rank_features, recall_shift, standalone_features, unit_rows / − alternate, attend, correct, coverage_features, features, frame_from, index, pair_bonus, pair_features, recover, refine_direction, residual, silu, softmax, top, unit |
