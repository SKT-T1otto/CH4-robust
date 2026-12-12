# 工作二 · Step 1–2　在线辨识与参数条件化 MADDPG

[本轮 Windows 验证报告](../verification/ch4_conditioned_maddpg_steps12_20261213/REPORT.md) · [辨识算法与推导](../ch4_identification/STEP45.md)

这是 v5 旁的独立研究模块。原 `ch4_cli.py` 和普通工况训练程序不切换网络或读取新回放。新增内容只在显式创建下述运行环境和学习器时启用。保持四艇、每艇 28 维观测与 3 维动作、门控、任务奖励、交接、物理过程和原探索规则不变。条件只供中央训练。策略直接执行时仍只读取原观测。

## Windows 复现

从第四章项目根目录运行，需要本项目的原始 v5 配置、Step 4.5 数据与清单。没有外部模型依赖。已完成的实验可以直接阅读报告。复跑须使用 `work/ch4` 下的新目录，避免覆盖已有结果。

```powershell
$py = 'D:\anaconda\anaconda\envs\AUV\python.exe'
& $py -X utf8 -B -m unittest -q ch4_conditioned_maddpg.test_conditioning ch4_conditioned_maddpg.test_rank
& $py -X utf8 -B -m ch4_conditioned_maddpg.mechanism --condition all
$run = 'work/ch4/work2_recheck_01'
& $py -X utf8 -B -u -m ch4_conditioned_maddpg.mechanism --condition all --output $run --execute
& $py -X utf8 -B -u -m ch4_conditioned_maddpg.archive --input $run --execute
& $py -X utf8 -B -u -m ch4_conditioned_maddpg.audit --input $run --execute
```

- [mechanism.py](mechanism.py) 检查校准、训练场景来源和父清单。省略 `--execute` 时只读检查。实际执行先写 plan.json，再产生 live.json。正常控制和带上下文控制各取一段，最多六条动作比较分支。整个命令最多 8 段，每段至多 32 步，临时模型各手动更新 4 轮。无正式训练、无检查点。
- `--condition none|point|full|all` 选择 Critic 消融。`all` 在相同样本顺序下比较三个模型，另有一个原版 v5 数值对照。`--route profile_shared|B`、`--sharing robust|solo`、`--sigma 0|0.001|0.005|0.01` 控制本次实时辨识。默认 profile_shared、robust、0.005 m/s、种子 2729。种子决定训练场景顺序及初始模型，某些前缀可能没有适用的分支。无支持时不补造分支。
- [archive.py](archive.py) 单独复用 Step 4.5 已存的 72 条 D2 航迹，每条只取前 32 步或到原终止点。固定原主噪声和第一次重复，两条辨识路线都核对。速度对比只用 profile_shared。它不随实时实验的噪声或路线开关更改。结果写入 prefixes.json。
- [audit.py](audit.py) 从保存值逐步重算折扣回报、指令一致性、排序和可避免遗憾，并用两条完整历史记录检查长前缀、已结束艇与终止时刻。结果写入 audit.json，含耗时测量。后两项不推进仿真。

## 一次转移的时序

[online.py](online.py) 中的 `OnlineIdentifier` 只接收水平位置、测量速度、已裁剪的下发加速度、已完成步的有效性以及在役状态。已知量为名义水阻、相对水速场形状、0.2 s 步长、0.15 推进记忆系数和预先选定的速度噪声等级。推力与水阻倍率真值、水流真值、干预标签、场景号和未来状态均未传给辨识器。

1. `reset(v0)` 在每个回合重置，清空滤波记忆、残差连续性与来源历史。前 8 步使用名义点、全宽度、零可信来源及无支持标志。
2. 动作前取 `observer.context` 得到独立的 4×9 副本。Actor 接收 4×28 本艇观测。系统按原动作门控与导航合成执行一次。辨识使用推进器未知倍率作用前的实际物理指令，回放动作仍是执行门控后实际施加的归一化残差。
3. `observe(t, position, command, measured_next, free, active, terminal=...)` 每次只追加刚完成的物理转移，速度读数在相邻步共用。即使某行因接触或限速不能参与拟合，滤波记忆也会更新。当已完成步数为 8、13、18……时重新求解已知前缀，其他时刻保持。当前版本针对最长 400 步的 v5 任务，使用前缀重算，尚未优化为恒定开销的递推算法。
4. 每个拟合时刻使用自己的运动历史计算两项拟合统计量，默认按 Step 4.5 同时可用的集中训练假设进行融合。可用 `delivered[接收艇, 来源艇]` 控制当次可见性。估计和回退只使用截至此刻的证据。结束艇立即恢复无支持，原任务终止时下一帧全部无支持。执行动作门暂时关闭并不等于任务终止。
5. [runtime.py](runtime.py) 在原生转移检查通过后、进入回放前写入 `context` 和 `next_context`。测量流与探索、回放、环境随机数隔离。使用 `mission(...)` 同时安装原 v5 发现艇跟踪和反馈。
6. [replay.py](replay.py) 按原环形槽位、采样索引和训练来源同步保存两帧。支持 `state_dict` 与同类回放恢复。旧版缺少两帧的回放不能作为新回放载入。训练用 ContextTrainingReplay，评估或回归用 ContextReplay。模拟分支单独使用 NominalReplay。

## 条件化网络

[learner.py](learner.py) 的 `ConditionedLearner(config, initialization_seed, mode)` 使用原单 Critic MADDPG。原 v5 配置只标识共同底座，新增模型身份在 `learner.identity`。没有复用旧检查点。输入维数如下。

| mode | Actor | 每个集中 Critic | 每艇新增字段 |
| --- | ---: | ---: | --- |
| none | 28 | 124 | 无 |
| point | 28 | 136 | 水流幅值、水阻倍率、推力倍率 |
| full | 28 | 160 | 另外含本艇水流区间宽度、队友信息占比、可用来源数、隔离来源数、冲突回退、有效支持 |

保留原 124 维输入的 LayerNorm。额外字段按固定物理尺度归一化后按艇展平，第一层对应列初始化为零，其他列与原始模型共享同一初始化。这样可以隔离更换输入归一化和初始网络权重造成的差别。训练时梯度可以更新新增列。前 3 项以名义值为中心，尺度为 0.05、0.20、0.15。其余尺度为 0.10、1、3、3、1、1。回放始终存原单位的 9 项，point 在组装网络输入时只选前 3 项。

在线 Critic 和 Actor 损失取当前帧，目标 Critic 只对未终止行取下一帧。目标 Actor 只读取下一观测，应用下一动作门控。更新本艇 Actor 时其他艇沿用真实执行残差，行为禁用行不更新本艇。每轮先计算目标，再更新四个 Critic 与符合条件的 Actor，最后软更新。回报沿用原始团队奖励。

## 后续接入

实际接入点见 [live.py](live.py) 的 `run`、`collect` 和 [runtime.py](runtime.py) 的 `mission`。创建学习器、TrainingPolicy、ContextTrainingReplay，令 `mission(..., mode="train", explore=True, sensor_seed=...)` 产生可前进的运行环境。在原调度的更新时刻取 `learner.update(replay.sample(batch_size))`。正式接入第三章最终底座时还需对齐回合调度、实验身份、恢复和独立验收。短测中的手动更新不用于指定正式训练频率。

[rank.py](rank.py) 在有效艇联合约束的公共水流幅值交集上取 10% 和 90% 两个位置。它们是确定性的压力样本。先由公共幅值得到各艇可行的水阻切片，再在该水阻下求推力范围。接收艇分别选择高阻低推、低阻高推，其他有支持的艇取条件中点，无支持艇的个体倍率固定为名义值。至少需两艇有证据且接收艇有支持，交集为空则跳过。这个控制实验使用本艇可行区间，未对已融合的联合后验进行概率采样。

对每套动力学计算三个动作的效用。某动作的最坏遗憾等于该动作相对各模型最佳参考动作的最大差距。可避免遗憾等于等权均值最优动作的最坏遗憾减去三个动作中最小的最坏遗憾，均值并列时取其中最小者。只有动作排序差距和可避免遗憾都大于预设尺度，才视为值得进一步检验的冲突。该诊断不参与梯度、在线选动作或奖励。
