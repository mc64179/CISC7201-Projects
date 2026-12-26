# 订单事件异常识别

核查八个订单事件分片的字段格式、生命周期、包裹关联与资金一致性。V35 将金额格式收紧到固定两位小数。源目录验证笔记记录本地新增 7,200 个唯一事件 ID。

在此目录运行 python V35.py。原始 V35 验证记录随代码保存。

[代码演变](EVOLUTION.md)

## 数据

Datasets.zip 共 359,832,806 字节，SHA-256 为 30a7be247395547f10048a0fc059cb64f6c09944e30ce7a45b0a056323aedf6d。

- events_part2.csv
- events_part3.csv
- events_part4.csv
- events_part5.csv
- events_part6.csv
- events_part7.csv
- events_part8.csv
- events_part1.csv
