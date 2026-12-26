# Lotus Arena 违规账号识别

根据模拟游戏的封禁、登录、比赛和举报等记录识别违规账号。选取 v2、v6、v13、v24、v34 和无编号本地方案。无编号文件沿用磁盘上的原名。

在此目录运行 python -m zipfile -e Datasets.zip .，再运行 python project_02_solution.py。依赖见代码导入。

[代码演变](EVOLUTION.md)

## 数据

Datasets.zip 共 35,646,481 字节，SHA-256 为 82806de8db38302a27db5567b498878e4a059e41ad31e92bf35b23c19a60dbb9。

- Datasets/banned_players.csv
- Datasets/labels.csv
- Datasets/logins.csv
- Datasets/match_stats_part1.csv
- Datasets/match_stats_part2.csv
- Datasets/matches.csv
- Datasets/players.csv
- Datasets/reports.csv
