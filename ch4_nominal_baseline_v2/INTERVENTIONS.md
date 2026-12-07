# v4 单艇残差冻结对照

在保存原 v4 训练目录的 Linux 机器执行。使用 AUV 环境和原来的普通工况。程序执行六场冻结回放，并在已有训练观测上评估九个检查点。

```bash
conda activate AUV
cd ~/AUV-Thesis/CH4-research
RUN="$HOME/AUV-Thesis/CH4-research/work/ch4/nominal_v4_rcZ3zO"
python -B -m unittest -v ch4_nominal_baseline_v2.tests.test_interventions
python -B -u -m ch4_nominal_baseline_v2.interventions --study "$RUN"
python -B -u -m ch4_nominal_baseline_v2.interventions --study "$RUN" --execute
```

若程序位于独立克隆目录，切换到该克隆后执行，`RUN` 仍指向原训练目录。预检核对研究配置、九个检查点标记和两组原始开发验证回执。执行时校验检查点文件和网络摘要。

| 场景 | 原策略 | 干预起点 | 操作 |
|---|---|---|---|
| 028 | 4751，200 ep | 第一个物理步 | 仅将 2 号搜索艇的学习残差置零 |
| 008、020 | 3733，200 ep | 执行艇实际收到目标负载的物理步 | 仅将 3 号执行艇的学习残差置零 |

两支从相同初始状态、逐步随机流及权重独立重放。同一状态下其他艇使用自己的冻结 Actor。各艇后续根据各自分支的新观测闭环行动。原策略必须重现该场的完整原始回执。程序逐步比较干预前的轨迹、动作、奖励及状态摘要，再比较分支步的决策状态、原始 Actor 动作、门控，以及物理积分前的艇位、艇速、推进器记忆、目标、已送达负载、导航点和地图。在交接当步，Actor 已经给出动作，环境随后交付目标信息，再推进物理状态。程序以实际交付的物理步对齐，真实目标状态只用于事后测量。

动作饱和率使用 2729 第 200 ep 检查点中所有有来源记录的训练观测。2729、3733、4751 各自的第 20、80、200 ep 冻结权重使用同一批观测。按决策时是否已交接、艇号和实际动作门分组，统计原始无噪声三轴输出中绝对值至少 0.99 的分量。分母为对应的开门步数乘三。某艇某阶段没有有效观测时，饱和率留空。该指标衡量共同输入上的策略行为。

结果在项目的 `work/ch4/frozen_interventions/` 新目录。终端最后一行 `File to transfer:` 指向本次结果压缩包。

- `REPORT.md` 和 `summary.json` 给出两支的终止结果、干预边界校验、028 碰撞前横向命令、008 和 020 的最近距离与最长保持。
- `scene_028.json.gz`、`scene_008.json.gz`、`scene_020.json.gz` 保存逐步 Actor 输出、动作门、施加动作及艇位。跟随场景还记录决策航点、物理导航点、预测会合点及当时已知的占据格，便于回查艇是否跟着错误的导航点前进。
- `follow.csv` 保存两支从交接到终止的艇目标距离、步内距离极值、相对速率和连续保持计数。安装 Matplotlib 时同时生成 `follow.png`。
- `saturation.csv` 和 `saturation_by_scene.csv` 给出九份冻结网络在共同观测上的饱和分量数及分母。
