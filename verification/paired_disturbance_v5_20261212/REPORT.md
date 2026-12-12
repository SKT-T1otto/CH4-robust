# 第四章 v5 同场景四工况冻结回放

## 当前状态

v5 名义训练尚未生成检查点。已登记 24 个不同物理场景和每场的四套物理参数。目前完成的训练策略回放为 0 场，新增碰撞和超时的阶段分布待测。每个权重需完成 96 场，三个种子都可用时共 288 场。

## 工况与统计

场景全部来自已登记的 `mismatch_development`，按场景索引取齐 24 场。四个分支使用相同训练权重、障碍、初始艇位、目标初态和逐步外生随机数。控制器保留原始 400 步时限、v5 发现艇跟踪、延迟交接及五步捕获规则。权重在 CPU 上冻结，探索关闭。

| 工况 | 四艇水平推力倍率与水阻倍率 | 公共水流分量幅值 |
|---|---|---|
| 普通 | 各艇均为 1 | 0.10 m/s |
| 仅推力和水阻变化 | 每艇推力从 [0.85, 1.10]、水阻从 [0.85, 1.20] 抽取并固定于整场 | 0.10 m/s |
| 仅水流扰动 | 各艇均为 1 | 偶数索引 0.05 m/s，奇数索引 0.15 m/s，各 12 场 |
| 两者叠加 | 复用本场参数变化组的四艇取值 | 复用本场水流组的幅值 |

登记文件 `design.json` 含每场物理指纹、场景种子和四个分支的具体参数。规范化设计摘要为 `469a151afda7696d8143aa81bf8cb05e00d4f65706029cdd4b2408924a87c2e7`。运行时的 `registration.json` 会记录实际使用的设计摘要和权重摘要。

每种受扰工况分别与本场普通工况配对。新增失败为普通成功、受扰后碰撞或超时。阶段以执行艇首次收到目标消息的物理步为界，到达消息的当步计入交接后。原有失败转换类型、受扰后恢复成功和全部终止类型也分别统计。多个种子重复使用相同场景，汇总分母是“种子×场景”的配对数。

## Linux 运行

适用于已包含 v5 跟踪模块的第四章项目，验证时使用的仓库版本为 `02cd8b89fc44`。将小压缩包复制到 Linux 家目录后执行。

```bash
conda activate AUV
cd ~/AUV-Thesis/CH4-research
python -m zipfile -e ~/ch4_v5_paired_replay.zip .
python -B -m unittest -v ch4_nominal_baseline_v2.tests.test_paired_disturbance
```

主种子 2729 第 20 回合的模型边界和验证点都写完后，可先做一次早期诊断。

```bash
python -B -u -m ch4_nominal_baseline_v2.paired_disturbance \
  --source work/ch4/nominal_retrained_v5 --seeds 2729 --episode 20 --execute
```

结果写入 `work/ch4/paired_v5_ep0020_2729/`。其中 `REPORT.md` 给出阶段判断，`cases.csv` 列出逐场配对，`summary.json` 保存完整的终止类型转换矩阵。中断后重跑同一命令，会复用已经完成且通过校验的场景。源训练目录只读。

三个种子第 200 回合均已封存时，在命令中改用 `--seeds 2729 3733 4751 --episode 200`。省略种子和回合参数会选择已有权重的种子，以及它们在 200 回合以内共有的最后一个完整验证点，选择过程只用文件可用性和回合数。

如需把权重带回 Windows 运行，同一入口支持只导出推理包。

```bash
python -B -m ch4_nominal_baseline_v2.paired_disturbance \
  --source work/ch4/nominal_retrained_v5 --seeds 2729 --episode 20 \
  --export-weights "$HOME/ch4_v5_ep20_2729.pt" --execute
```

将该文件放入 Windows 第四章的 `3090结果` 后，回放命令使用 `--source "3090结果/ch4_v5_ep20_2729.pt"`。原始封存点的网络摘要会在导出和加载时核对。

## 验证和文件

Windows 专项测试覆盖物理因素隔离、实际送达边界、失败类型转换、按回合选择已封存权重、便携权重校验以及中断续跑。受控短回放在第 3 步发布发现，第 4 步送达并触发原生障碍碰撞，四种工况均与原 v5 评估器的终止原因、步数、回报和完成代价一致。短回放使用测试用冻结网络，仅验证程序。既有的 v5 发现艇跟踪回归也已运行。

本次新增三份程序 `ch4_nominal_baseline_v2/paired_disturbance.py`、`paired_weights.py`、`paired_outcomes.py`，一份测试 `ch4_nominal_baseline_v2/tests/test_paired_disturbance.py`，本目录的 `design.json` 和本报告，以及 `work/ch4/paired_v5_delivery_20261212/ch4_v5_paired_replay.zip`。保护目录的既有字节清单核验涵盖 CH3 的 369 个文件、CH4 的 103 个文件和 CH5 的 318 个文件，全部匹配。
