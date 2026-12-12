# 第四章工作一 · Step 4.4 独立场景和中间水流幅值检验

[实验报告](../verification/ch4_motion_identification_step44_20261212/REPORT.md) · [冻结的 Step 4.3](STEP43.md) · [场景生成](generalization_collect.py) · [辨识器](joint_flow.py) · [评分与诊断](generalization_study.py)

## 复现实验

在第四章工程根目录、Windows 的 AUV 环境执行。需要原 v5 D2 工程、Step 1–4.3 及其源文件、校准值与清单。D2 为零学习残差，不需要训练或恢复检查点。

```powershell
python -B -m unittest -v ch4_identification.test_generalization ch4_identification.test_feedback ch4_identification.test_fusion ch4_identification.test_split_flow ch4_identification.test_adaptive ch4_identification.test_identification
python -B -u -m ch4_identification.generalization_collect --workers 5 --execute
python -B -u -m ch4_identification.generalization_study --execute
python -B -m ch4_identification.generalization_report --execute
python -B -u -m ch4_identification.generalization_audit --execute
python -B -m ch4_identification.generalization_plot --execute
```

采集、评分和报告省略 `--execute` 时只做输入核验。已经生成注册文件且采集仍在运行时，可以在第二个终端给评分命令增加 `--follow`，逐个处理已发布的完整场景。该选项会持续等到采集清单就绪。采集若中断，应恢复同一协议的采集。默认目录为 `work/ch4/identification_d2_v5_generalization` 和 `work/ch4/identification_d2_v5_generalization_scores`，只复用哈希匹配的结果。重做实验时在 work/ch4 下选两个新目录，分别通过采集的 `--output`、评分的 `--source` 与 `--output`、报告和复算的 `--source` 与 `--input` 指定。绘图使用评分目录的 `--input`。

## 设计与独立性

采用原有 M20 三维未知障碍和移动目标生成器。使用 44612000 至 44612023 连续 24 个新种子，逐个检查种子、物理指纹、角色和时长。对照历史排除表与 v5 训练、验证、名义验收、扰动开发和确认预留组，不从任何已有组抽取回合。新数据仍来自同一类物理模型。检验对象是新布局和幅值插值。

同一场景 8 个回合的初态摘要必须相同。nominal 的水流幅值为 0.10 m/s，水阻和推力倍率为 1。另 7 个回合沿用 v5 的按艇抽样，固定同场景的水阻和推力，幅值依次为 0.050、0.075、0.090、0.100、0.110、0.125、0.150 m/s。b100 只有艇体参数变化。各回合自行产生完整航迹，不能假定不同水流下后续经过相同的位置。

主分析为 0.005 m/s 测量噪声下四个中间幅值的五步速度误差，比较 cooperative 与 solo。四个幅值在同一物理场景内等权，再对 24 个场景等权。0.075 与 0.125 称为 middle，0.090 与 0.110 称为 near。0.050 与 0.150 的同场景对照用于辨别区间端点效应，0.100 单列。无噪声测一次，0.001、0.005、0.010 m/s 各测三次。测量随机数键使用新场景种子，复用同一场景、艇、时刻和重复编号的噪声，各幅值与方法配对。旧数据未混入新样本。配对差为前者减后者，误差更小时为负。百分比用场景均值之比。重采样的单位为场景，共 10,000 次，种子 121204。未做多重比较校正，探索性比较仅用于研判结构。

## 固定的比较与信息边界

从 t=8 起每五个物理步做一次估计，使用截至 t−1 的转移。先估计所有艇，再按原始日志的运动标记筛分可评分转移。运动预测从实测水平速度和记录位置出发，使用后续已记录指令，逐步积分预测位置和速度。v5 只在连续五步自由运动成立时计入。艇体误差为倍率 MAE，flow_mae 为公共幅值 MAE，v1 与 v5 为水平速度向量的平均欧氏误差，原始单位均为 m/s。NMAE 为三项参数误差按各自先验宽度归一后的均值。

- B 单独给水流调权，水阻和推力共用权重。profile_shared 三项共用权重。冻结原校准乘数、24 步统计窗口、0.7 阈值和物理边界，未依新场景拟合参数。
- local 是原单艇估计，step42 只改变水流点，point 仅在接收有效时重估艇体参数。solo 和 cooperative 都在每个有效计划时刻进行白化条件最小二乘，前者使用本艇估计，后者使用 Step 4.2 接收规则和融合点。另保留累计 CLS 和固定名义估计。
- 可用供体必须是同场景同一时刻的其他艇，原始区间有效且最近转移有效。原规则要求本艇归一化宽度至少 0.5、供体至少窄 0.2。接收后取所有约束的交集，再限制到本艇原水阻支持的幅值范围。把本艇估计投影到可行交集，已经在其中就不移动。所有候选只读初始的一跳证据，无回传。
- all_fresh 取消宽度筛选，保留其余约束。same_gate_midpoint 在原接收条件下取可行交集中点。mirrored 将供体区间沿名义幅值镜像，作为错误信息压力测试。
- known_flow_gate 和 known_flow_all 在原接收时刻、全部有效时刻分别输入真实幅值，仍受本艇可行区间和收缩规则限制。truth 使用全部真实参数但初始速度仍含噪声。clean_start 系列仅在评分时换成无噪声初速，辨识输入保持不变。以上均为离线反事实诊断，不进入策略或部署候选，误差也不构成数学下界。

## 探索性对照 · 传递水流拟合信息

[实现](joint_flow.py) 中的 profile_solo 和 profile_pool 是一对独立的对照方法，名称中的 profile 与路线 profile_shared 含义不同。它们都可搭配 B 或 profile_shared 的原权重。该设计在新数据采集前登记，未接入实际通信系统。

单艇的白化无约束回归给出系数 $\hat b=(\hat u,\hat d,\hat w)$ 与 Gram 矩阵 G。水流幅值为 β 时，线性系数需满足 $w-\beta d=0$。记 $\beta_0=0.1$、$c=(0,-\beta_0,1)^T$、$r=c^T\hat b$、$V=c^TG^{-1}c$，用物理范围内的阻力估计 $\bar d$ 作斜率。把该方向的回归损失近似为

$$
Q_i(\Delta\beta)=\frac{(r_i-\bar d_i\Delta\beta)^2}{V_i}.
$$

每艘艇只形成两个标量 $g_i=\bar d_i r_i/V_i$、$I_i=\bar d_i^2/V_i$。本艇与可用队友的贡献各计一次，公共幅值候选为

$$
\beta_0+\frac{\sum_i g_i}{\sum_i I_i}.
$$

无信息时返回名义点。沿用接收艇原水流权重向名义值收缩，投影到本艇可行幅值区间，再用本艇自己的历史重估水阻和推力。profile_solo 只用本艇两项，profile_pool 包含有效且新鲜的队友，profile_gate 只在原接收条件满足时用团队候选。profile_mirrored 将队友的 g 取反，保留 I。该方法改变了离线消息的含义。两个标量不代表真实带宽、可靠性或时延已经等价，也未证明艇间误差独立。

## 诊断文件

[汇总脚本](generalization_report.py) 生成逐场表 scenes.csv、场景等权均值 means.csv、逐组原始统计 mechanisms.csv、配对差与区间 results.json。[独立复算](generalization_audit.py) 按艇逐条还原接收条件，并从原始指令重建执行机构记忆、测量噪声、评分掩码与运动预测。[绘图](generalization_plot.py) 根据汇总文件生成 generalization.png。

mechanisms.csv 中 n 和 n5 是原始参数和五步预测评分点数。peer、wide、offered、accepted、narrowed、moved 依次记录有效队友、本艇宽、存在通过宽度条件的供体、接受交集、区间变窄、水流点改变。better、worse 衡量幅值误差变化。moved5、better5、worse5 使用有效五步预测样本。moved5_gain 是被改变样本上单艇减协同的五步误差之和，除以全部 n5 可恢复按评分点加权的总体差。它与场景等权主结果的分母不同。early 为第 8–23 步，middle 为第 24–47 步，late 为第 48 步起。weak 继承原定义，表示最近 24 步估计不受支持或设计矩阵条件数至少为 30。各分组仅在评分时使用。
