# 代码演变

按源文件名整理。顶层定义变化以表中前一行为参照。同名定义内部的改动可直接比较代码。

- Project 01 - V30: unresolved order identity conflicts with compact lookup.
- Project 01 - V31: avoid propagating contradictory creation totals to shipments.
- Project 01 - V32: guard incomplete receipt evidence and reduce repeated work.
- Project 01 - V33: keep V32 decisions while reducing cross-file peak memory.
- Project 01 - V34: check direct predecessors and complete cancellation coverage.
- Project 01 - V35: require the canonical two-decimal money representation.
- 

| 源文件或提交包 | 快照 | 行数 | 顶层定义变化 |
| --- | --- | ---: | --- |
| V30.py | [V30.py](V30.py) | 773 | + lexical_tie_rank, normalize_identifier, normalize_order_identifier, normalize_phone, normalize_text, parse_numbers_fast, parse_time_keys, value_hash |
| V31.py | [V31.py](V31.py) | 793 | — |
| V32.py | [V32.py](V32.py) | 824 | — |
| V33.py | [V33.py](V33.py) | 842 | + check_detail_field, report_uncaught_exception |
| V34.py | [V34.py](V34.py) | 850 | — |
| V35.py | [V35.py](V35.py) | 860 | — |
| validate_numeric_sample.py | [validate_numeric_sample.py](validate_numeric_sample.py) | 305 | + get_decimal, parse_numeric / − check_detail_field, lexical_tie_rank, normalize_identifier, normalize_order_identifier, normalize_phone, normalize_text, parse_numbers_fast, parse_time_keys, report_uncaught_exception, value_hash |
