# 第四章工作一 · Step 4.3 协同水流约束反馈辨识

[验证结论](../verification/ch4_motion_identification_step43_20261212/REPORT.md) · [前一阶段定义](STEP42.md) · [求解器](hull_feedback.py) · [配对实验](feedback_study.py) · [回归测试](test_feedback.py)

## 在 Windows AUV 环境复现

在本项目根目录运行。需要原 v5 D2 轨迹、Step 2 到 4.2 逐场结果、公共消息和对应清单。无需策略权重。第二条命令仅做输入检查。绘图依赖 Matplotlib 和中文字体。

```powershell
python -B -m unittest -v ch4_identification.test_feedback ch4_identification.test_fusion ch4_identification.test_split_flow ch4_identification.test_adaptive ch4_identification.test_identification
python -B -m ch4_identification.feedback_study
python -B -u -m ch4_identification.feedback_study --execute
python -B -m ch4_identification.feedback_report --execute
python -B -m ch4_identification.feedback_audit --execute
python -B -m ch4_identification.feedback_control --execute
python -B -m ch4_identification.feedback_panel --execute
```

默认目录为 `work/ch4/identification_d2_v5_feedback`。同一协议可复用已完成的场景。完整重算时给第三条命令追加 `--output work/ch4/<新目录>`，随后四条命令追加指向同一路径的 `--input`。已有结果受写入保护。报告命令省略 `--execute` 可只读核验原始配对、协议与摘要。

## 数据流

- 在第 8 步开始，每 5 步给 4 艘艇同步计算估计。每艘艇仅使用本艇到上一转移为止的实发指令、位置、含噪水平速度、有效标记与 Step 4.1 队友公共水流区间。当前估计不写回历史，不二次转发。
- 冻结 Step 3.1 的窗口、校准乘数、阈值和权重。B 单独给水流调权，水阻和推力共用权重。profile_shared 使用同一套物理方向偏离统计量，三个参数共用权重。
- 保留 Step 4.2 的来源、时序和物理相容规则。接收艇区间至少占先验宽度的 50%，候选艇至少窄 20 个百分点。以本艇与队友的边界交集为 J，以原水阻对应可行切片上距离本艇原估计最近的值为 β₄₂。没有接收、原始集合无效、原始或白化回归不受数据支持时，主实验原样返回 Step 4.2。
- 所有主比较固定输出 β₄₂。公共区间仅作用于本艇私有参数求解。假设消息同步送达。实际发送调度、通信质量、动作、任务、MADDPG、经验回放和仿真动力学均未修改。

## 本艇条件回归

用 d₀ 表示本艇名义水阻，k 是水阻倍率，s 是推力倍率，d=d₀k，u=(1−Δtd)s，w=dβ。若 a 是滤波后的实发指令、F(p) 是位置决定的单位幅值流场，水平运动满足

$$
v_{t+1}-v_t=\Delta t\,[u a_t-d v_t+w F(p_t)].
$$

相邻速度增量共享一次测量误差。沿用 Step 3.1 的因果 Cholesky 白化，用名义水阻近似噪声相关结构，遇到失效转移就断开链。此处同时用白化后的数据计算条件拟合损失。设 G、$\hat b$ 分别为白化设计矩阵的 Gram 矩阵和无约束解。预设区间方案最小化

$$
\min_{u,d}\ \max_{\beta\in J}
  (b_\beta-\hat b)^T G(b_\beta-\hat b),\qquad
  b_\beta=(u,d,\beta d)^T.
$$

固定 u 和 d 时，损失关于 β 为凸二次函数，最大值必在端点取得。两端损失之差可提出因子 $2(H-L)d$，剩下的是关于 u 和 d 的仿射式。因 d 为正，等损失线至多把可行多边形分成两块。求解器枚举两端二次型的驻点、每条边和等损失线上的极值点以及交点，筛除不可行解，选取最大损失最小的候选。若 J 为单点，则退化为条件最小二乘。

本艇原始联合系数带约束的是**最终报告的点**。d 限制在本艇投影与 $[w_{min}/\beta_{42},w_{max}/\beta_{42}]$ 的交集中，u 限制在原始系数带与 $[(1-\Delta t d)s_{min},(1-\Delta t d)s_{max}]$ 的交集中。区间端点用于压力损失，未要求同一组艇参在两个端点都落入系数带。先做上述优化，再用各路线冻结的权重向名义倍率 1 收缩，依次恢复水阻和推力的可行性。最优性仅对应收缩前的二变量问题。

## 比较与输出

| 名称 | 作用 |
| --- | --- |
| local / step42 | 原单艇估计 / 仅更新公共幅值 |
| feedback | 主实验。仅在 Step 4.2 接收且有数据支持时，以融合区间 J 求解最坏损失 |
| wide | 将损失中的 J 换成本艇原区间 I，接收条件、最终 β₄₂ 及可行域相同。两者差值隔离区间收窄的影响 |
| point | 同一触发条件下，用单点 β₄₂ 拟合，单独检验最坏端点处理的作用 |
| raw_wide / raw_feedback | 用原始未白化的回归损失替代白化损失，保持权重不变 |
| reflected42 / reflected43 | 沿先验中点镜像队友区间，重新判相容性，分别只更改水流或追加区间重估 |

[报告脚本](feedback_report.py) 核验 24 个场景和三组汇总，生成 `report/scenes.csv`、`holdout.csv`、`paired.json` 和 `feedback.png`。配对差为前者减后者，按 8 个物理场景重采样 10,000 次，种子 121204。n、n5 汇总评分点数量，其他列先合并重复再按场景等权。CSV 中 same_delta 和 same_interval 字段是“接收且水流点未变”的误差差乘以指示变量后的**无条件均值**。v5 只在连续五步有效的集合计算。子组条件均值见归因文件。

### 看到主比较结果后增加的诊断

1. [独立核对与归因](feedback_audit.py) 在主噪声下从原始运动标记重建评分样本，用实发指令和测量噪声重新推演 48 个开发留出回合。独立消去 u 并对 d 做一维数值搜索。local_loss 只在重估的目标函数中换回本艇原水流点，最终 β₄₂、物理约束、触发和权重保持不变。`report/attribution.json` 保存逐场数据和未移动水流点的子组原始计数、按评分点汇总的均值。
2. [独立单艇对照](feedback_control.py) 在原留出组比较每个有效且有数据支持的计划时刻都进行单点重估的两个版本。solo 完全不使用队友，cooperative 在原 Step 4.2 接收成功时用融合值，否则用本艇值。二者重估时刻相同。mirrored 与 mirrored_point 分别检查全时和接收触发的镜像消息。每次重现原 point 作为一致性检查。结果在 `report/local_control.json`。
3. [补齐其余场景](feedback_panel.py) 在相同实现下复用留出记录，并对原校准和开发组独立计算，输出 `report/all_scenes.csv` 和 `report/gains.png`。包括 24 个场景、6 工况、4 档噪声、2 路线、8 方法。所有这些对照都用于机制分析，未重新标定模型或选取新参数。
