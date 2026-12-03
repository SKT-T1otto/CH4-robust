# Linux 复现 · 修复导航后的名义 MADDPG

本实验从随机初始化训练四艇的单 Critic 残差 MADDPG。训练、D2 对照和冻结评估都安装同一公开导航端点修复，使用相同的原生任务判据。训练只使用已登记训练场景，有 OU 探索。验证全程关闭探索。名义控制使用原学习率、原残差尺度，倍率为 1。

当前协议为 `ch4.repaired_nominal_training.v4`。搜索艇每次物理动作前记录已安装分配的有效终点 A。艇从 0.9 m 半径外或边界进入半径内且新位置可达时，该次分配发一次原到点奖。接到分配时已处在圈内不发奖。改路、临时保持和重发同一终点保留原领取状态。A 换至 C 后再回 A 算新分配。观测索引 19（第 20 维）为本艇已获得 A 点到达奖的分配次数除以已实际执行的有效分配次数，初值为零。内部搜索点 B 可继续用于地图记账。训练和冻结逐场记录中的 `search_arrivals` 给出各次得奖的艇号、步数、分配序号和坐标。

执行艇在旧待命点完成连续五步时领取原待命奖。若地图随后换点，下一次 Actor 输入和回放中的下一观测立即显示新点的待命进度为零（索引 21）。同一回合的待命奖只领一次。交接后，执行艇与目标必须连续五个完整物理步相距不超过 0.8 m。v4 在步首、步末及各次世界边界或障碍反弹时刻检查同步距离，任一时刻出圈都会清零捕获计数。

新名义训练默认写入 `work/ch4/nominal_retrained_v4/`，参数随机化训练写入 `work/ch4/randomized_maddpg_v4/`。v4 从随机初始化开始，同一版本、训练域、种子和平台的检查点可用于恢复。

## 从头训练与恢复

将本次修改同步到运行第四章实验的 Linux 仓库后执行。程序从随机初始化开始。

```bash
conda activate AUV
cd ~/AUV-Thesis/CH4-research
python -B -u -m ch4_nominal_baseline_v2.retrain train --execute --until 200
```

默认依次运行三个训练种子 2729、3733、4751，每个种子共 200 个回合。程序先跑一遍修复后 D2 的 32 场参照。每个种子在第 20、40、…、200 回合保存完整训练状态，再冻结验证同一组 32 场。这个预算对应 600 个训练回合、960 个学习策略开发验证回合与 32 个 D2 参照回合。原生终止最多 400 步。不同机器的速度可用第一个训练块与验证块实际用时估算。

若想先用一个种子排查明显退化，可先执行下面这条，再执行上面的 200 回合命令。两次使用同一输出目录。重复同一命令会复用完整结果，训练从最近一次每 20 回合保存的边界恢复，包含优化器、回放、探索和场景排列。意外中断时，未保存的训练回合需要重算，已保存的冻结验证逐场续跑。

```bash
python -B -u -m ch4_nominal_baseline_v2.retrain train --execute --seeds 2729 --until 60
```

## 曲线和开发选点

```bash
python -B -m ch4_nominal_baseline_v2.retrain report --execute --until 200
cat work/ch4/nominal_retrained_v4/reports/until_0200/curves.csv
```

每次完成 32 场验证会更新研究根目录的全程 `curves.csv`，可以在另一终端读。显式报告写到 `reports/until_XXXX/`，CSV、PNG 与选点使用相同截止回合。训练列取最近 20 个完整训练回合的均值，验证列取 32 场的冻结策略均值。回报是团队未折扣的回合累计奖励。表中还有碰撞数、交接数、交接后成功率及惩罚完成步数。画图用 Matplotlib。

```bash
python -B -m ch4_nominal_baseline_v2.retrain report --execute --until 200 --plot
```

已有 v1、v2、v3 研究可从 `study.json`、逐点收据或已传回的 `curves.csv` 离线导出指定窗口。只有逐点收据参与正式选点。导出到单独目录，源数据可来自 Linux 或 Windows。

```bash
python -B ch4_cli.py report --output work/ch4/nominal_retrained_v2 --until 60 --plot --execute
```

若已有完整的 `admission/result.json`、选点记录和四组逐场回执，在这条报告命令加 `--recompute-admission`，即可导出数值上下界均经重算的 `admission_recomputed.json`。

本次预先约定连续三个开发验证点作为稳定窗口，例如 160、180、200。每一点的三个种子平均成功率应至少为 70%，每个种子每一点至少成功 20/32，同时每个种子在三个点间最多相差 2 场。窗口末端三种子平均惩罚完成步数必须低于修复后的 D2。成功按实际完成步数计，失败统一计 500 步。多个窗口合格时，以末端的三种子平均代价最低者为候选，同值取更早的回合。三个种子使用同一个回合编号。

在成功率稳定时，结合验证回报、碰撞和交接后条件成功率解释曲线。总回报可以因完成搜索、部分接近等中间行为增加。单个回报峰值不能替代任务完成。以上窗口定义是本次开发的选点规则。200 回合仍在改善时，可以在开启独立验收前把 `train` 和 `report` 的 `--until` 改到 500，从当前边界继续。若已经低位持平或反复退化，先检查失败原因和训练方式。

## 独立验收和冻结

```bash
python -B -u -m ch4_nominal_baseline_v2.retrain admit --execute --until 200
```

三个种子必须都完成指定预算，且存在合格窗口。程序先写入 `admission/selection.json`，锁定三个权重，再在单独的 100 个物理场景上分别评估三个权重与 D2，共 400 个冻结回合。恢复中断的验收可重复原命令。开启验收后不再在同一研究目录追加训练。若开发预算扩展至 500，这条命令也使用 `--until 500`。

`admission/result.json` 的 `admitted` 遵循既有工程标准：跨种子平均成功率至少 60%，各种子至少 50%，相对 D2 的配对完成代价改善的 95% 置信区间下界大于零，且各种子的搜索、执行窗口覆盖率分别至少 80%、40%。窗口覆盖按该组场景中实际出现过原协议规定的有效阶段窗口的比例计算。先在每个场景内对三个种子的代价取平均，再按物理场景配对自助重采样 10,000 次。

本次另设较高的研究目标。只有通过工程验收，且独立集平均成功率至少 70%、各种子至少 60%，`meets_high_success_target` 才为真。报告列出每个种子的实际成功率和碰撞数。主展示权重事先指定种子 2729，位置由 `selection.json` 中 `policies["2729"]["checkpoint"]` 给出。后续鲁棒对比仍保留三个种子及配对场景。

## 参数随机化 MADDPG 与扰动评估

名义与随机化组使用相同的单 Critic MADDPG、每艇 28 维输入、3 维残差动作、训练场景顺序和探索预算。随机化组按回合独立抽取公共流速幅值（0.05、0.10、0.15 m/s 等概率），以及每艇的阻力倍率（0.85–1.20）和水平推力倍率（0.85–1.10，区间内均匀）。训练种子和回合号确定训练用物理样本。开发扰动评估用场景种子确定样本，使所有权重和 D2 在每一场面对相同参数。逐场记录保存实际参数，Actor 只读取本艇观测。两组仍在普通工况进行原名义选点和准入。

```bash
python -B -u ch4_cli.py train --training-domain randomized --seeds 2729 --until 60 --execute
python -B ch4_cli.py evaluate --training-domain nominal --seeds 2729 --until 60 --execute
python -B -u ch4_cli.py stress --training-domain nominal --seeds 2729 --until 60 --execute
python -B -u ch4_cli.py stress --training-domain randomized --seeds 2729 --until 60 --execute
```

`stress` 读取该回合已封存的权重，用 24 个开发场景保存逐场结果到各研究目录的 `mismatch_development/`。以上是物理参数随机化对照和扰动评估。在线动力学辨识及模型分歧下的鲁棒策略属于后续研究方法。历史 SAC 入口的观测和绝对动作协议不同，其结果应单列。
