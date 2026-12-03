# 第四章 MADDPG v3 修复验证

2026-12-03 在 Windows 的 AUV 环境用 CPU 验证。主训练入口为 `python -B ch4_cli.py train`，现有 Linux 命令 `python -B -m ch4_nominal_baseline_v2.retrain train` 调用相同实现。普通工况与参数随机化均使用四个确定性 Actor、每艇一个集中式 Critic、28 维本艇观测和 3 维残差动作。历史 SAC 对照使用 `ch4_cli.py compare-sac`。其绝对动作和额外观测使历史分数仅适合按原协议单列。[Linux 运行说明](../../ch4_nominal_baseline_v2/RETRAIN.md)

## 四项复现

| 修复 | 验证输入 | 实际结果 |
| --- | --- | --- |
| 搜索进度按执行的 A 点分配计算 | 冻结 D2 在开发场景 001 的第 24 步，2 号艇 A 为 (13, 13, 6.5)，B 为 (3, 5, 2.5)，步末 (2.981, 5.772, 2.046) | 环境记录进入 B，A 到达奖为零，Actor 的第 20 维在动作前后均为 0，回放中下一观测也为 0。另一个真实物理步中人为布置本艇进入 A，三艘搜索艇步末进度分别为 1、0、0。 |
| 待命奖连续计数 | 同一场景第 16–20 步，执行艇接近同一有效待命终点，并连续低于速度阈值 | 计数为 1、2、3、4、5，第 20 步触发原始 1.2 分待命奖。失稳、换终点、无效分配的测试都重置计数。另一个受控交接片段仍需完整五步才捕获成功。 |
| 配对代价区间 | 100 个合成物理场景，三个种子在每场都比 D2 节省 10 步 | 新验收与从已完成回执离线重算均得到浮点区间 `[10.0, 10.0]`，高成功率标签单独保存。离线重算遇到被改动的逐场回执会报错。 |
| 按回合范围导出 | 临时研究有第 20、40 回合两点，按第 20 回合绘图 | CSV 与四个子图的数据均只含第 20 回合，训练根目录的全程 CSV 保留两点。另从本机已传回的 Linux v1 总表导出截至第 60 回合的 9 个点，三个种子各含 20、40、60，源 CSV 字节一致。仅有汇总 CSV 的点只能画图，正式选点仍需逐点收据。 |

本次对搜索进度采用“已奖励的首次到达次数 / 已实际执行的有效分配数”，重复发送同一终点沿用原分配。待命奖沿用每回合一次的发放规则。执行艇的中间跟踪点记账与对最终待命点的计时各自更新。[机制证据](evidence.json)

## 训练与扰动入口

普通工况和参数随机化两种真实训练入口分别使用临时经验回放触发两轮 MADDPG 更新。参数随机化使用已登记的共同流速幅值和各艇阻力、推力范围。在扰动开发场景的首个物理步，冻结 MADDPG 和 D2 使用相同的参数和初始 Actor 观测。主 CLI 两种训练预览、显式 SAC 对照的配置预览及来源验证均成功。新版的收敛、成功率和鲁棒性需根据完整训练与配对评估测量。

## 回归与来源

以下两组共 60 项测试通过。没有启动长训练，也没有使用独立验收集的新任务结果。

```bash
python -B -m unittest -q ch4_nominal_baseline_v2.tests.test_nominal_retrain ch4_nominal_baseline_v2.tests.test_search_arrival ch4_nominal_baseline_v2.tests.test_v3_protocol
python -B -m unittest -q checks.chapter4.test_nominal_learner checks.chapter4.test_nominal_exploration ch4_nominal_baseline_v2.tests.test_amplitude
```

- 第一组 23 项，覆盖实际 A/B、待命/捕获、训练/冻结观测、验收区间、归档报告、CLI 和扰动配对。
- 第二组 37 项，覆盖学习器更新、探索、回放、动作门和旧幅度实验的回归。
- 新协议 `ch4.repaired_nominal_training.v3` 对名义与随机化研究分别登记来源身份。v1/v2 数据可离线分析，新训练使用独立目录。
- 受保护历史目录清单逐文件 SHA-256 核对通过，CH3 为 369 个、CH4 为 103 个、CH5 为 318 个。

本次在第四章项目内持久新增以下文件。验证中的临时训练、绘图和归档夹具结束后自动清理。

- [任务反馈](../../ch4_nominal_baseline_v2/mission_feedback.py)、[归档报告读取](../../ch4_nominal_baseline_v2/archived_reports.py)、[v3 回归测试](../../ch4_nominal_baseline_v2/tests/test_v3_protocol.py)
- [第四章入口来源登记](../../provenance/ch4/source_v0020.json)、[MADDPG 来源登记](../../provenance/ch4/nominal_maddpg/source_v0011.json)
- [机制证据](evidence.json)、本报告 `REPORT.md`
