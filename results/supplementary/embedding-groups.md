# 嵌入配置分组诊断

完整签名、架构 ID、所有方法的组内比较和预算选择见 analysis.json。n<10 不计算排序相关性；选择结果仅作描述，候选不足 k 标记不可评估。所有组和四档预算均披露。

| split | group | group n | budget | n | AdaEmb/total min–median–max | ranking |
|---|---|---:|---:|---:|---|---|
| development | G01 | 7 | 10M | 4 | 69.0% / 75.6% / 88.9% | descriptive_only_n_lt_10 |
| development | G01 | 7 | 20M | 7 | 47.9% / 69.0% / 88.9% | descriptive_only_n_lt_10 |
| development | G01 | 7 | 30M | 7 | 47.9% / 69.0% / 88.9% | descriptive_only_n_lt_10 |
| development | G01 | 7 | 50M | 7 | 47.9% / 69.0% / 88.9% | descriptive_only_n_lt_10 |
| development | G02 | 2 | 10M | 2 | 46.9% / 47.2% / 47.5% | descriptive_only_n_lt_10 |
| development | G02 | 2 | 20M | 2 | 46.9% / 47.2% / 47.5% | descriptive_only_n_lt_10 |
| development | G02 | 2 | 30M | 2 | 46.9% / 47.2% / 47.5% | descriptive_only_n_lt_10 |
| development | G02 | 2 | 50M | 2 | 46.9% / 47.2% / 47.5% | descriptive_only_n_lt_10 |
| development | G03 | 5 | 10M | 4 | 34.7% / 46.4% / 61.0% | descriptive_only_n_lt_10 |
| development | G03 | 5 | 20M | 5 | 32.0% / 39.8% / 61.0% | descriptive_only_n_lt_10 |
| development | G03 | 5 | 30M | 5 | 32.0% / 39.8% / 61.0% | descriptive_only_n_lt_10 |
| development | G03 | 5 | 50M | 5 | 32.0% / 39.8% / 61.0% | descriptive_only_n_lt_10 |
| development | G04 | 1 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G04 | 1 | 20M | 1 | 35.6% / 35.6% / 35.6% | descriptive_only_n_lt_10 |
| development | G04 | 1 | 30M | 1 | 35.6% / 35.6% / 35.6% | descriptive_only_n_lt_10 |
| development | G04 | 1 | 50M | 1 | 35.6% / 35.6% / 35.6% | descriptive_only_n_lt_10 |
| development | G05 | 5 | 10M | 2 | 48.0% / 49.1% / 50.2% | descriptive_only_n_lt_10 |
| development | G05 | 5 | 20M | 5 | 28.1% / 42.7% / 50.2% | descriptive_only_n_lt_10 |
| development | G05 | 5 | 30M | 5 | 28.1% / 42.7% / 50.2% | descriptive_only_n_lt_10 |
| development | G05 | 5 | 50M | 5 | 28.1% / 42.7% / 50.2% | descriptive_only_n_lt_10 |
| development | G06 | 1 | 10M | 1 | 34.4% / 34.4% / 34.4% | descriptive_only_n_lt_10 |
| development | G06 | 1 | 20M | 1 | 34.4% / 34.4% / 34.4% | descriptive_only_n_lt_10 |
| development | G06 | 1 | 30M | 1 | 34.4% / 34.4% / 34.4% | descriptive_only_n_lt_10 |
| development | G06 | 1 | 50M | 1 | 34.4% / 34.4% / 34.4% | descriptive_only_n_lt_10 |
| development | G07 | 3 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G07 | 3 | 20M | 2 | 56.6% / 56.7% / 56.8% | descriptive_only_n_lt_10 |
| development | G07 | 3 | 30M | 2 | 56.6% / 56.7% / 56.8% | descriptive_only_n_lt_10 |
| development | G07 | 3 | 50M | 3 | 14.3% / 56.6% / 56.8% | descriptive_only_n_lt_10 |
| development | G08 | 3 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G08 | 3 | 20M | 1 | 18.4% / 18.4% / 18.4% | descriptive_only_n_lt_10 |
| development | G08 | 3 | 30M | 2 | 11.6% / 15.0% / 18.4% | descriptive_only_n_lt_10 |
| development | G08 | 3 | 50M | 3 | 9.9% / 11.6% / 18.4% | descriptive_only_n_lt_10 |
| development | G09 | 5 | 10M | 5 | 70.1% / 88.6% / 93.9% | descriptive_only_n_lt_10 |
| development | G09 | 5 | 20M | 5 | 70.1% / 88.6% / 93.9% | descriptive_only_n_lt_10 |
| development | G09 | 5 | 30M | 5 | 70.1% / 88.6% / 93.9% | descriptive_only_n_lt_10 |
| development | G09 | 5 | 50M | 5 | 70.1% / 88.6% / 93.9% | descriptive_only_n_lt_10 |
| development | G10 | 1 | 10M | 1 | 82.9% / 82.9% / 82.9% | descriptive_only_n_lt_10 |
| development | G10 | 1 | 20M | 1 | 82.9% / 82.9% / 82.9% | descriptive_only_n_lt_10 |
| development | G10 | 1 | 30M | 1 | 82.9% / 82.9% / 82.9% | descriptive_only_n_lt_10 |
| development | G10 | 1 | 50M | 1 | 82.9% / 82.9% / 82.9% | descriptive_only_n_lt_10 |
| development | G11 | 1 | 10M | 1 | 63.0% / 63.0% / 63.0% | descriptive_only_n_lt_10 |
| development | G11 | 1 | 20M | 1 | 63.0% / 63.0% / 63.0% | descriptive_only_n_lt_10 |
| development | G11 | 1 | 30M | 1 | 63.0% / 63.0% / 63.0% | descriptive_only_n_lt_10 |
| development | G11 | 1 | 50M | 1 | 63.0% / 63.0% / 63.0% | descriptive_only_n_lt_10 |
| development | G12 | 6 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G12 | 6 | 20M | 6 | 60.8% / 66.9% / 78.2% | descriptive_only_n_lt_10 |
| development | G12 | 6 | 30M | 6 | 60.8% / 66.9% / 78.2% | descriptive_only_n_lt_10 |
| development | G12 | 6 | 50M | 6 | 60.8% / 66.9% / 78.2% | descriptive_only_n_lt_10 |
| development | G13 | 2 | 10M | 1 | 78.0% / 78.0% / 78.0% | descriptive_only_n_lt_10 |
| development | G13 | 2 | 20M | 2 | 64.8% / 71.4% / 78.0% | descriptive_only_n_lt_10 |
| development | G13 | 2 | 30M | 2 | 64.8% / 71.4% / 78.0% | descriptive_only_n_lt_10 |
| development | G13 | 2 | 50M | 2 | 64.8% / 71.4% / 78.0% | descriptive_only_n_lt_10 |
| development | G14 | 4 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G14 | 4 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| development | G14 | 4 | 30M | 4 | 45.4% / 47.7% / 61.7% | descriptive_only_n_lt_10 |
| development | G14 | 4 | 50M | 4 | 45.4% / 47.7% / 61.7% | descriptive_only_n_lt_10 |
| development | G15 | 6 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G15 | 6 | 20M | 4 | 43.1% / 59.2% / 81.7% | descriptive_only_n_lt_10 |
| development | G15 | 6 | 30M | 6 | 34.6% / 44.2% / 81.7% | descriptive_only_n_lt_10 |
| development | G15 | 6 | 50M | 6 | 34.6% / 44.2% / 81.7% | descriptive_only_n_lt_10 |
| development | G16 | 2 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G16 | 2 | 20M | 2 | 35.9% / 46.2% / 56.6% | descriptive_only_n_lt_10 |
| development | G16 | 2 | 30M | 2 | 35.9% / 46.2% / 56.6% | descriptive_only_n_lt_10 |
| development | G16 | 2 | 50M | 2 | 35.9% / 46.2% / 56.6% | descriptive_only_n_lt_10 |
| development | G17 | 6 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G17 | 6 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| development | G17 | 6 | 30M | 1 | 44.3% / 44.3% / 44.3% | descriptive_only_n_lt_10 |
| development | G17 | 6 | 50M | 4 | 29.1% / 30.5% / 44.3% | descriptive_only_n_lt_10 |
| development | G18 | 2 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G18 | 2 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| development | G18 | 2 | 30M | 1 | 32.8% / 32.8% / 32.8% | descriptive_only_n_lt_10 |
| development | G18 | 2 | 50M | 2 | 20.8% / 26.8% / 32.8% | descriptive_only_n_lt_10 |
| development | G19 | 3 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G19 | 3 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| development | G19 | 3 | 30M | 0 | NA | descriptive_only_n_lt_10 |
| development | G19 | 3 | 50M | 3 | 14.7% / 15.1% / 21.7% | descriptive_only_n_lt_10 |
| development | G20 | 2 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G20 | 2 | 20M | 2 | 88.7% / 89.8% / 90.9% | descriptive_only_n_lt_10 |
| development | G20 | 2 | 30M | 2 | 88.7% / 89.8% / 90.9% | descriptive_only_n_lt_10 |
| development | G20 | 2 | 50M | 2 | 88.7% / 89.8% / 90.9% | descriptive_only_n_lt_10 |
| development | G21 | 6 | 10M | 1 | 90.9% / 90.9% / 90.9% | descriptive_only_n_lt_10 |
| development | G21 | 6 | 20M | 6 | 74.2% / 80.8% / 90.9% | descriptive_only_n_lt_10 |
| development | G21 | 6 | 30M | 6 | 74.2% / 80.8% / 90.9% | descriptive_only_n_lt_10 |
| development | G21 | 6 | 50M | 6 | 74.2% / 80.8% / 90.9% | descriptive_only_n_lt_10 |
| development | G22 | 2 | 10M | 2 | 71.7% / 71.8% / 71.9% | descriptive_only_n_lt_10 |
| development | G22 | 2 | 20M | 2 | 71.7% / 71.8% / 71.9% | descriptive_only_n_lt_10 |
| development | G22 | 2 | 30M | 2 | 71.7% / 71.8% / 71.9% | descriptive_only_n_lt_10 |
| development | G22 | 2 | 50M | 2 | 71.7% / 71.8% / 71.9% | descriptive_only_n_lt_10 |
| development | G23 | 1 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G23 | 1 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| development | G23 | 1 | 30M | 1 | 94.8% / 94.8% / 94.8% | descriptive_only_n_lt_10 |
| development | G23 | 1 | 50M | 1 | 94.8% / 94.8% / 94.8% | descriptive_only_n_lt_10 |
| development | G24 | 1 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G24 | 1 | 20M | 1 | 93.6% / 93.6% / 93.6% | descriptive_only_n_lt_10 |
| development | G24 | 1 | 30M | 1 | 93.6% / 93.6% / 93.6% | descriptive_only_n_lt_10 |
| development | G24 | 1 | 50M | 1 | 93.6% / 93.6% / 93.6% | descriptive_only_n_lt_10 |
| development | G25 | 1 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G25 | 1 | 20M | 1 | 71.6% / 71.6% / 71.6% | descriptive_only_n_lt_10 |
| development | G25 | 1 | 30M | 1 | 71.6% / 71.6% / 71.6% | descriptive_only_n_lt_10 |
| development | G25 | 1 | 50M | 1 | 71.6% / 71.6% / 71.6% | descriptive_only_n_lt_10 |
| development | G26 | 4 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G26 | 4 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| development | G26 | 4 | 30M | 2 | 88.4% / 88.9% / 89.4% | descriptive_only_n_lt_10 |
| development | G26 | 4 | 50M | 4 | 61.2% / 77.7% / 89.4% | descriptive_only_n_lt_10 |
| development | G27 | 1 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G27 | 1 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| development | G27 | 1 | 30M | 1 | 63.6% / 63.6% / 63.6% | descriptive_only_n_lt_10 |
| development | G27 | 1 | 50M | 1 | 63.6% / 63.6% / 63.6% | descriptive_only_n_lt_10 |
| development | G28 | 2 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G28 | 2 | 20M | 1 | 67.4% / 67.4% / 67.4% | descriptive_only_n_lt_10 |
| development | G28 | 2 | 30M | 2 | 65.6% / 66.5% / 67.4% | descriptive_only_n_lt_10 |
| development | G28 | 2 | 50M | 2 | 65.6% / 66.5% / 67.4% | descriptive_only_n_lt_10 |
| development | G29 | 2 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G29 | 2 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| development | G29 | 2 | 30M | 0 | NA | descriptive_only_n_lt_10 |
| development | G29 | 2 | 50M | 2 | 71.4% / 73.8% / 76.2% | descriptive_only_n_lt_10 |
| development | G30 | 2 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G30 | 2 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| development | G30 | 2 | 30M | 0 | NA | descriptive_only_n_lt_10 |
| development | G30 | 2 | 50M | 0 | NA | descriptive_only_n_lt_10 |
| development | G31 | 3 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G31 | 3 | 20M | 2 | 72.5% / 72.6% / 72.8% | descriptive_only_n_lt_10 |
| development | G31 | 3 | 30M | 3 | 48.3% / 72.5% / 72.8% | descriptive_only_n_lt_10 |
| development | G31 | 3 | 50M | 3 | 48.3% / 72.5% / 72.8% | descriptive_only_n_lt_10 |
| development | G32 | 3 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G32 | 3 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| development | G32 | 3 | 30M | 3 | 89.5% / 93.5% / 95.3% | descriptive_only_n_lt_10 |
| development | G32 | 3 | 50M | 3 | 89.5% / 93.5% / 95.3% | descriptive_only_n_lt_10 |
| development | G33 | 2 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G33 | 2 | 20M | 2 | 88.7% / 92.7% / 96.7% | descriptive_only_n_lt_10 |
| development | G33 | 2 | 30M | 2 | 88.7% / 92.7% / 96.7% | descriptive_only_n_lt_10 |
| development | G33 | 2 | 50M | 2 | 88.7% / 92.7% / 96.7% | descriptive_only_n_lt_10 |
| development | G34 | 3 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| development | G34 | 3 | 20M | 3 | 94.6% / 96.2% / 96.3% | descriptive_only_n_lt_10 |
| development | G34 | 3 | 30M | 3 | 94.6% / 96.2% / 96.3% | descriptive_only_n_lt_10 |
| development | G34 | 3 | 50M | 3 | 94.6% / 96.2% / 96.3% | descriptive_only_n_lt_10 |
| final | G01 | 1 | 10M | 1 | 75.3% / 75.3% / 75.3% | descriptive_only_n_lt_10 |
| final | G01 | 1 | 20M | 1 | 75.3% / 75.3% / 75.3% | descriptive_only_n_lt_10 |
| final | G01 | 1 | 30M | 1 | 75.3% / 75.3% / 75.3% | descriptive_only_n_lt_10 |
| final | G01 | 1 | 50M | 1 | 75.3% / 75.3% / 75.3% | descriptive_only_n_lt_10 |
| final | G02 | 5 | 10M | 5 | 49.9% / 69.3% / 71.3% | descriptive_only_n_lt_10 |
| final | G02 | 5 | 20M | 5 | 49.9% / 69.3% / 71.3% | descriptive_only_n_lt_10 |
| final | G02 | 5 | 30M | 5 | 49.9% / 69.3% / 71.3% | descriptive_only_n_lt_10 |
| final | G02 | 5 | 50M | 5 | 49.9% / 69.3% / 71.3% | descriptive_only_n_lt_10 |
| final | G03 | 4 | 10M | 4 | 38.0% / 42.0% / 46.5% | descriptive_only_n_lt_10 |
| final | G03 | 4 | 20M | 4 | 38.0% / 42.0% / 46.5% | descriptive_only_n_lt_10 |
| final | G03 | 4 | 30M | 4 | 38.0% / 42.0% / 46.5% | descriptive_only_n_lt_10 |
| final | G03 | 4 | 50M | 4 | 38.0% / 42.0% / 46.5% | descriptive_only_n_lt_10 |
| final | G04 | 8 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G04 | 8 | 20M | 6 | 40.1% / 43.0% / 64.5% | descriptive_only_n_lt_10 |
| final | G04 | 8 | 30M | 8 | 31.0% / 41.2% / 64.5% | descriptive_only_n_lt_10 |
| final | G04 | 8 | 50M | 8 | 31.0% / 41.2% / 64.5% | descriptive_only_n_lt_10 |
| final | G05 | 1 | 10M | 1 | 36.3% / 36.3% / 36.3% | descriptive_only_n_lt_10 |
| final | G05 | 1 | 20M | 1 | 36.3% / 36.3% / 36.3% | descriptive_only_n_lt_10 |
| final | G05 | 1 | 30M | 1 | 36.3% / 36.3% / 36.3% | descriptive_only_n_lt_10 |
| final | G05 | 1 | 50M | 1 | 36.3% / 36.3% / 36.3% | descriptive_only_n_lt_10 |
| final | G06 | 1 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G06 | 1 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| final | G06 | 1 | 30M | 0 | NA | descriptive_only_n_lt_10 |
| final | G06 | 1 | 50M | 1 | 15.1% / 15.1% / 15.1% | descriptive_only_n_lt_10 |
| final | G07 | 4 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G07 | 4 | 20M | 1 | 41.8% / 41.8% / 41.8% | descriptive_only_n_lt_10 |
| final | G07 | 4 | 30M | 2 | 19.6% / 30.7% / 41.8% | descriptive_only_n_lt_10 |
| final | G07 | 4 | 50M | 4 | 9.5% / 14.7% / 41.8% | descriptive_only_n_lt_10 |
| final | G08 | 4 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G08 | 4 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| final | G08 | 4 | 30M | 1 | 11.9% / 11.9% / 11.9% | descriptive_only_n_lt_10 |
| final | G08 | 4 | 50M | 4 | 7.8% / 8.1% / 11.9% | descriptive_only_n_lt_10 |
| final | G09 | 1 | 10M | 1 | 79.5% / 79.5% / 79.5% | descriptive_only_n_lt_10 |
| final | G09 | 1 | 20M | 1 | 79.5% / 79.5% / 79.5% | descriptive_only_n_lt_10 |
| final | G09 | 1 | 30M | 1 | 79.5% / 79.5% / 79.5% | descriptive_only_n_lt_10 |
| final | G09 | 1 | 50M | 1 | 79.5% / 79.5% / 79.5% | descriptive_only_n_lt_10 |
| final | G10 | 1 | 10M | 1 | 78.3% / 78.3% / 78.3% | descriptive_only_n_lt_10 |
| final | G10 | 1 | 20M | 1 | 78.3% / 78.3% / 78.3% | descriptive_only_n_lt_10 |
| final | G10 | 1 | 30M | 1 | 78.3% / 78.3% / 78.3% | descriptive_only_n_lt_10 |
| final | G10 | 1 | 50M | 1 | 78.3% / 78.3% / 78.3% | descriptive_only_n_lt_10 |
| final | G11 | 4 | 10M | 4 | 59.5% / 63.5% / 88.2% | descriptive_only_n_lt_10 |
| final | G11 | 4 | 20M | 4 | 59.5% / 63.5% / 88.2% | descriptive_only_n_lt_10 |
| final | G11 | 4 | 30M | 4 | 59.5% / 63.5% / 88.2% | descriptive_only_n_lt_10 |
| final | G11 | 4 | 50M | 4 | 59.5% / 63.5% / 88.2% | descriptive_only_n_lt_10 |
| final | G12 | 3 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G12 | 3 | 20M | 3 | 80.3% / 80.5% / 91.6% | descriptive_only_n_lt_10 |
| final | G12 | 3 | 30M | 3 | 80.3% / 80.5% / 91.6% | descriptive_only_n_lt_10 |
| final | G12 | 3 | 50M | 3 | 80.3% / 80.5% / 91.6% | descriptive_only_n_lt_10 |
| final | G13 | 3 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G13 | 3 | 20M | 3 | 56.3% / 69.8% / 70.1% | descriptive_only_n_lt_10 |
| final | G13 | 3 | 30M | 3 | 56.3% / 69.8% / 70.1% | descriptive_only_n_lt_10 |
| final | G13 | 3 | 50M | 3 | 56.3% / 69.8% / 70.1% | descriptive_only_n_lt_10 |
| final | G14 | 2 | 10M | 1 | 69.8% / 69.8% / 69.8% | descriptive_only_n_lt_10 |
| final | G14 | 2 | 20M | 2 | 58.6% / 64.2% / 69.8% | descriptive_only_n_lt_10 |
| final | G14 | 2 | 30M | 2 | 58.6% / 64.2% / 69.8% | descriptive_only_n_lt_10 |
| final | G14 | 2 | 50M | 2 | 58.6% / 64.2% / 69.8% | descriptive_only_n_lt_10 |
| final | G15 | 4 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G15 | 4 | 20M | 3 | 68.0% / 73.1% / 84.0% | descriptive_only_n_lt_10 |
| final | G15 | 4 | 30M | 4 | 55.1% / 70.5% / 84.0% | descriptive_only_n_lt_10 |
| final | G15 | 4 | 50M | 4 | 55.1% / 70.5% / 84.0% | descriptive_only_n_lt_10 |
| final | G16 | 4 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G16 | 4 | 20M | 3 | 53.2% / 58.1% / 68.0% | descriptive_only_n_lt_10 |
| final | G16 | 4 | 30M | 4 | 37.2% / 55.7% / 68.0% | descriptive_only_n_lt_10 |
| final | G16 | 4 | 50M | 4 | 37.2% / 55.7% / 68.0% | descriptive_only_n_lt_10 |
| final | G17 | 1 | 10M | 1 | 75.2% / 75.2% / 75.2% | descriptive_only_n_lt_10 |
| final | G17 | 1 | 20M | 1 | 75.2% / 75.2% / 75.2% | descriptive_only_n_lt_10 |
| final | G17 | 1 | 30M | 1 | 75.2% / 75.2% / 75.2% | descriptive_only_n_lt_10 |
| final | G17 | 1 | 50M | 1 | 75.2% / 75.2% / 75.2% | descriptive_only_n_lt_10 |
| final | G18 | 3 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G18 | 3 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| final | G18 | 3 | 30M | 2 | 44.5% / 54.4% / 64.2% | descriptive_only_n_lt_10 |
| final | G18 | 3 | 50M | 3 | 29.6% / 44.5% / 64.2% | descriptive_only_n_lt_10 |
| final | G19 | 2 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G19 | 2 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| final | G19 | 2 | 30M | 0 | NA | descriptive_only_n_lt_10 |
| final | G19 | 2 | 50M | 2 | 20.5% / 20.7% / 20.9% | descriptive_only_n_lt_10 |
| final | G20 | 2 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G20 | 2 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| final | G20 | 2 | 30M | 1 | 28.8% / 28.8% / 28.8% | descriptive_only_n_lt_10 |
| final | G20 | 2 | 50M | 2 | 15.4% / 22.1% / 28.8% | descriptive_only_n_lt_10 |
| final | G21 | 2 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G21 | 2 | 20M | 2 | 83.7% / 88.5% / 93.3% | descriptive_only_n_lt_10 |
| final | G21 | 2 | 30M | 2 | 83.7% / 88.5% / 93.3% | descriptive_only_n_lt_10 |
| final | G21 | 2 | 50M | 2 | 83.7% / 88.5% / 93.3% | descriptive_only_n_lt_10 |
| final | G22 | 1 | 10M | 1 | 88.6% / 88.6% / 88.6% | descriptive_only_n_lt_10 |
| final | G22 | 1 | 20M | 1 | 88.6% / 88.6% / 88.6% | descriptive_only_n_lt_10 |
| final | G22 | 1 | 30M | 1 | 88.6% / 88.6% / 88.6% | descriptive_only_n_lt_10 |
| final | G22 | 1 | 50M | 1 | 88.6% / 88.6% / 88.6% | descriptive_only_n_lt_10 |
| final | G23 | 5 | 10M | 5 | 70.0% / 73.7% / 82.9% | descriptive_only_n_lt_10 |
| final | G23 | 5 | 20M | 5 | 70.0% / 73.7% / 82.9% | descriptive_only_n_lt_10 |
| final | G23 | 5 | 30M | 5 | 70.0% / 73.7% / 82.9% | descriptive_only_n_lt_10 |
| final | G23 | 5 | 50M | 5 | 70.0% / 73.7% / 82.9% | descriptive_only_n_lt_10 |
| final | G24 | 3 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G24 | 3 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| final | G24 | 3 | 30M | 2 | 93.1% / 95.1% / 97.2% | descriptive_only_n_lt_10 |
| final | G24 | 3 | 50M | 3 | 82.8% / 93.1% / 97.2% | descriptive_only_n_lt_10 |
| final | G25 | 3 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G25 | 3 | 20M | 1 | 86.5% / 86.5% / 86.5% | descriptive_only_n_lt_10 |
| final | G25 | 3 | 30M | 3 | 74.8% / 79.2% / 86.5% | descriptive_only_n_lt_10 |
| final | G25 | 3 | 50M | 3 | 74.8% / 79.2% / 86.5% | descriptive_only_n_lt_10 |
| final | G26 | 2 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G26 | 2 | 20M | 2 | 69.6% / 77.8% / 86.1% | descriptive_only_n_lt_10 |
| final | G26 | 2 | 30M | 2 | 69.6% / 77.8% / 86.1% | descriptive_only_n_lt_10 |
| final | G26 | 2 | 50M | 2 | 69.6% / 77.8% / 86.1% | descriptive_only_n_lt_10 |
| final | G27 | 3 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G27 | 3 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| final | G27 | 3 | 30M | 0 | NA | descriptive_only_n_lt_10 |
| final | G27 | 3 | 50M | 3 | 65.5% / 70.2% / 72.0% | descriptive_only_n_lt_10 |
| final | G28 | 3 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G28 | 3 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| final | G28 | 3 | 30M | 2 | 56.9% / 70.7% / 84.6% | descriptive_only_n_lt_10 |
| final | G28 | 3 | 50M | 3 | 52.2% / 56.9% / 84.6% | descriptive_only_n_lt_10 |
| final | G29 | 3 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G29 | 3 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| final | G29 | 3 | 30M | 3 | 61.2% / 61.9% / 66.0% | descriptive_only_n_lt_10 |
| final | G29 | 3 | 50M | 3 | 61.2% / 61.9% / 66.0% | descriptive_only_n_lt_10 |
| final | G30 | 3 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G30 | 3 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| final | G30 | 3 | 30M | 0 | NA | descriptive_only_n_lt_10 |
| final | G30 | 3 | 50M | 2 | 53.4% / 62.6% / 71.7% | descriptive_only_n_lt_10 |
| final | G31 | 2 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G31 | 2 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| final | G31 | 2 | 30M | 0 | NA | descriptive_only_n_lt_10 |
| final | G31 | 2 | 50M | 0 | NA | descriptive_only_n_lt_10 |
| final | G32 | 2 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G32 | 2 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| final | G32 | 2 | 30M | 1 | 51.9% / 51.9% / 51.9% | descriptive_only_n_lt_10 |
| final | G32 | 2 | 50M | 1 | 51.9% / 51.9% / 51.9% | descriptive_only_n_lt_10 |
| final | G33 | 3 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G33 | 3 | 20M | 0 | NA | descriptive_only_n_lt_10 |
| final | G33 | 3 | 30M | 3 | 92.3% / 96.7% / 97.9% | descriptive_only_n_lt_10 |
| final | G33 | 3 | 50M | 3 | 92.3% / 96.7% / 97.9% | descriptive_only_n_lt_10 |
| final | G34 | 4 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G34 | 4 | 20M | 4 | 88.8% / 89.8% / 93.2% | descriptive_only_n_lt_10 |
| final | G34 | 4 | 30M | 4 | 88.8% / 89.8% / 93.2% | descriptive_only_n_lt_10 |
| final | G34 | 4 | 50M | 4 | 88.8% / 89.8% / 93.2% | descriptive_only_n_lt_10 |
| final | G35 | 3 | 10M | 0 | NA | descriptive_only_n_lt_10 |
| final | G35 | 3 | 20M | 3 | 85.1% / 92.6% / 93.6% | descriptive_only_n_lt_10 |
| final | G35 | 3 | 30M | 3 | 85.1% / 92.6% / 93.6% | descriptive_only_n_lt_10 |
| final | G35 | 3 | 50M | 3 | 85.1% / 92.6% / 93.6% | descriptive_only_n_lt_10 |
