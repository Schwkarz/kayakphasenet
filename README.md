# KayakPhaseNet

单腕运动手表的皮艇划桨四阶段识别与划艇逐桨桨频分析。皮艇四阶段依次为入水、拉桨、出水和回桨。

## 代码入口

| 任务 | 入口 | 用途 |
| --- | --- | --- |
| 皮艇四阶段识别 | [时序卷积解码器](src/main/e2_frozen_slip_tcn/model_v2.py) · [残差适配器](src/main/e3_frozen_slip_adapter_tcn/model_four.py) | 将 50 个特征向量解码成 400 个采样点的四类得分 |
| 跨运动员评估 | [按人留出](src/main/phase_loso/nested.py) · [实验配置](configs/phase_loso/protocol.yaml) | 外层留出测试运动员，内层选训练轮数 |
| 预训练对照 | [SLIP](src/main/slip_depth/) · [多编码器](src/main/other_pretrained_imu/) · [Oxford](src/main/oxford_compare/) | 比较预训练模型及特征层 |
| 划艇实时桨频 | [单轴追踪与滤波](src/main/canoe_derivative_20261216/) · [六轴融合](src/main/canoe_fusion_realtime/fusion.py) | 按时间顺序输入手表信号，逐桨更新桨频 |
| 实验脚本 | [训练](scripts/train/) · [评估](scripts/eval/) · [汇总](scripts/aggregate/) · [绘图](scripts/plot/) | 运行实验、核对预测、生成图表 |

## 用合成数据检查接口

在仓库根目录运行以下命令。测试使用随机特征和静止信号，无需运动员数据或预训练权重。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

解码器输入形状为 `[批量, 768, 50]`，输出为 `[批量, 4, 400]`。划艇的 `Fusion("guarded").feed(gyro, accel)` 接收同一时段的两组 `[N, 3]` 数组，采样率 100 Hz，单位分别为 rad/s 和 m/s²。

## 实验环境

这是项目算法的脱敏源码快照。仓库用代号表示运动员和测试场次，并用示例路径表示服务器目录。正式实验在实验室 GPU 服务器的 `kayak` 环境中运行。重现实验需使用相应版本的私有数据清单、预训练权重、特征缓存和上游模型实现。历史实验的路径和校验值以实验室归档为准。

数据集按日期存放在实验室 NAS。手表采集端见 [kayak_track](https://github.com/Schwkarz/kayak_track)。
