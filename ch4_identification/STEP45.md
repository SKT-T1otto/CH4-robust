# 第四章工作一 · Step 4.5 信息互补和本艇残差一致性检查

[新场景消融报告](../verification/ch4_motion_identification_step45_20261212/REPORT.md) · [Step 4.4 的拟合信息](STEP44.md) · [融合实现](consistent_flow.py) · [受控消息回放](consistency_replay.py) · [测试](test_consistency.py)

## Windows 复现

在第四章项目根目录、原 AUV 环境运行。原场景、校准文件和此前清单须在原位。D2 不需要策略权重。采集与评分各有独立的受保护目录，复用已完成且校验通过的场景。

```powershell
python -B -m unittest -v ch4_identification.test_consistency ch4_identification.test_generalization ch4_identification.test_feedback ch4_identification.test_fusion ch4_identification.test_split_flow ch4_identification.test_adaptive ch4_identification.test_identification
python -B -u -m ch4_identification.consistency_collect --workers 5 --execute
python -B -u -m ch4_identification.consistency_study --execute
python -B -m ch4_identification.consistency_report --execute
python -B -u -m ch4_identification.consistency_audit --execute
python -B -m ch4_identification.consistency_plot --execute
```

[采集](consistency_collect.py) 默认使用 `work/ch4/identification_d2_v5_consistency`，[评分](consistency_study.py) 使用 `work/ch4/identification_d2_v5_consistency_scores`。采集的注册文件生成后，可以在第二个终端对评分命令加 `--follow` 逐场处理，直到采集清单生成。若采集中断，应先恢复采集。需要重算时指定 work/ch4 下的新目录，给采集加 `--output`，给评分加 `--source` 和 `--output`，给汇总和复核加 `--source` 和 `--input`，给绘图加 `--input`。采集、评分、汇总省略 `--execute` 可只读检查。

## 4.5.1 信息互补

每个回合只共享场景共同的水流幅值信息。沿用 Step 4.4 本艇累计白化运动回归和拟合信息表示。艇 i 的回归系数为 $b_i=(u_i,d_i,w_i)^T$，其中 $u_i=(1-\Delta t d_i)s_i$，$d_i=d_{0i}k_i$，$w_i=\beta d_i$。接收艇独立维护本艇白化 Gram 矩阵 $G_i$、无约束解 $\hat b_i$ 和物理可行集。$\bar d_i$ 是对 $\hat d_i$ 做本艇物理范围截断的正数。令 $c(b)=(0,-b,1)^T$，$\beta_0=0.10$ m/s。

$$
I_i=\frac{\bar d_i^2}{c(\beta_0)^TG_i^{-1}c(\beta_0)},\qquad
g_i=\frac{I_i}{\bar d_i}\,c(\beta_0)^T\hat b_i .
$$

每艘艇只向其他艇提供当前 $g_i,I_i$，从未融合过的本艇前缀形成。供体必须有有效支持，且最近一次转移可用。剔除自身、无效信息与未到达消息。队友的点建议为 $b_j^*=\beta_0+g_j/I_j$。重复时刻不叠加旧的公共统计量，每条接收链路只使用本次的一份信息，避免累计历史被重复计数。此处假定同刻送达，未修改仿真通信机制。

## 4.5.2 本艇历史运动残差检验

将队友的水流建议代入接收艇的本地白化运动回归。在线性等式 $c(b_j^*)^Tb_i=0$ 下消去本艇私有回归系数，白化残差平方和相对无约束最小二乘的增量恰为

$$
\Delta Q_{ij}=\frac{(c(b_j^*)^T\hat b_i)^2}{c(b_j^*)^TG_i^{-1}c(b_j^*)}.
$$

这是本艇历史运动对对方建议的相容性检查。用发送方信息量近似传递不确定度。令 $a_t=\sigma+2\times10^{-7}\sqrt{2t}$，使用与前期相同的舍入误差量级。以共同完成的物理前缀长度 t 计算噪声尺度，无需新增供体计数字段。

$$
e_{ij}=\frac{c(b_j^*)^T\hat b_i}{\bar d_i},\quad
V_{i|j}=\frac{a_t^2 c(b_j^*)^T G_i^{-1} c(b_j^*)}{\bar d_i^2},\quad
V_j=\frac{a_t^2}{I_j},\quad
z_{ij}=\frac{e_{ij}}{\sqrt{V_{i|j}+V_j}} .
$$

额外残差公式在白化线性等式模型下成立。发送方尺度使用近似剖面曲率，艇间误差相关、测量误差进入回归输入等因素都会影响 z 的分布。固定使用标准正态的双侧 95% 参考值 $c_*=1.959964$ 来定义相容尺度，未将其解释为校准后的检验显著性或误报率。原有单艇窗口 24 步、权重阈值 0.7、区间相对宽度 0.5 和宽度差 0.2 均冻结，未做新一轮搜索。

## 4.5.3 抑制异常及持续矛盾回退

求使 $|z_{ij}|\le c_*$ 所需的最小供体方差放大量。只调低来自该艇的贡献，始终保留接收艇自己的信息。

$$
\widetilde V_{ij}=\max\big(V_j, e_{ij}^2/c_*^2-V_{i|j}\big),\qquad
\lambda_{ij}=V_j/\widetilde V_{ij}.
$$

1. 首次冲突立即将 $g_j$ 与 $I_j$ 同乘 $\lambda_{ij}$，保留建议的方向和中心，只减少其权重。
2. 同一接收艇对同一来源连续两次出现同方向越界、且有新增本艇有效转移时，将该来源权重置零。沿用相同旧数据不会推进确认。历史是累计前缀，两次检查相关，不作为两次独立统计试验。
3. 其他可信来源仍可使用。若当前所有有效来源都被隔离，则精确回退到 profile_solo。完全无消息时也返回对应单艇结果，另行统计，不计为冲突回退。
4. 一旦恢复相容就允许该来源重新贡献。冲突方向翻转会重新进行一次软抑制，断链重置连续记录。结果按回合独立计算，不保留跨回合的回退状态。

$$
\beta_i^{\mathrm{team}}=\beta_0+
\frac{g_i+\sum_{j\ne i}\lambda_{ij}g_j}{I_i+\sum_{j\ne i}\lambda_{ij}I_j}.
$$

按原路线的水流权重向名义值收缩，再投影到接收艇的幅值区间，最后用本艇历史重估水阻与推力。profile_shared 是预设主路线，三参数使用共同的偏离权重。B 给水流分配独立权重。SAC 和新训练不在本次实验中。

## 4.5.4 方法与压力条件

| 方法 | 作用 |
| --- | --- |
| profile_solo | 纯单艇拟合信息基准 |
| interval | Step 4.2 原区间投影并按 Step 4.3 同频重估 |
| profile_pool | Step 4.4 全部有效队友的拟合信息求和 |
| robust | 本艇残差抑制加持续冲突回退 |
| suppression_only | 仅抑制，不隔离。分离持续冲突回退的效果 |
| interval_solo | 区间法自身的单艇基准。用于区分单艇方法变化和协同贡献 |

每一场景运行普通工况、中间幅值联合扰动、端点联合扰动三种完整物理回合。中间幅值 0.070、0.085、0.115、0.130 m/s 依场景编号均衡分配，各 6 场。端点为 0.050、0.150 m/s，各 12 场，同一场景下两种联合扰动共用相同艇体参数。中间幅值分组没有在每个场景中重复四个幅值，主比较在 24 个完整场景上进行。各场景测量误差重复在场景内部先平均。固定预测间隔 5 步，数据截至 t−1，t 从 8 起。后续指令与真实运动只用于评分。

| 接收条件 | 构造 |
| --- | --- |
| clean | 原始消息 |
| one_reflected | 每场指定一名供体，其发给他艇的水流偏离方向反转，供体身份均衡轮换 |
| all_reflected | 所有外来消息沿名义幅值镜像，仅翻转 g，保持 I |
| common_bias | 所有外来建议统一偏移 ±0.020 m/s，符号均衡，区间端点裁剪到物理边界 |
| burst | 第 28 步至第 68 步前外来消息镜像，随后全部恢复 |
| missing | 无队友消息，用来验证单艇退化行为 |

区间法的错误信息按对应幅值变换施加于收到的区间端点。本艇数据、航迹和指令保持不变。估计器只读取变换后的接收内容，不读取受影响者名单。条件属于离线压力测试，不代表真实故障的发生概率。

[统计](consistency_report.py) 导出 scenes.csv、means.csv、diagnostics.csv、results.json。场景等权配对差为前者减后者，越小越好。区间按 24 个物理场景整组重采样 10,000 次，种子 121204。以单一方法同一场景异常减正常计算压力代价，worst_three_mean 是代价最大的三场均值，各方法所涉场景可不同。计数分母分为本艇评分点和有效收发链路，区别于按场景等权的误差。误差信号不用于在线选优。

额外诊断 `excess_vs_pool` 按场景先扣除各方法自己的正常消息误差，再计算鲁棒汇总与信息汇总的差，并用同一批场景重采样估计区间。只在信息汇总的平均新增误差为正时解释其相对比例。新增误差降幅与总预测误差降幅分开报告。

分时段诊断 `v5_contributions` 使用既定的 t < 28、28 ≤ t < 68、t ≥ 68 三段。对每段误差求和后，除以该场景的全程有效五步预测次数，再在各场景间取平均。该段没有数据时贡献记为零。相减可拆分协同收益和错误代价，三段之和等于全程配对差。分段归因是探索性分析，未用于选参数。

每个配对差另附中位数和逐场留一分析 `leave_one_out`，后者列出逐次去掉一场后 24 个均值的最小值与最大值，用于检查个别短回合的影响。该范围不代表置信区间。所有主结果均保留 24 个场景。

## 与 MADDPG 的后续接口

[只读诊断接口](consistency_context.py) 导出每艘艇 9 个字段，包含三项倍率或幅值估计、本地幅值区间宽度、加权队友信息占比、可用与隔离的来源数、冲突回退标记和支持状态。[独立复核](consistency_audit.py) 同时导出主工况主噪声首个重复的 profile_shared 上下文。读取 `Context.at(t)` 得到 4×9 数组，首次估计前或者最近输出超过有效决策间隔时使用名义点及无支持标记。场景编号和模式只作 CSV 索引，绝不能输入策略。队友信息占比表示收缩前的相对贡献，不等同于置信概率。

当前 Actor 的 28 维输入、3 维动作、集中 Critic 的 124 维联合输入和经验回放完全保留。下一步可在独立训练分支中首先测试集中 Critic 条件化。将 4 艘艇的上下文展平后作为辅助输入，与原联合输入拼接为 160 维。样本分别保存当前和下一决策时刻可获得的上下文，目标网络仍遵守终止屏蔽和原有动作门控。比较原 MADDPG、只给点估计和同时给不确定性及回退标记三组。若再引入不同参数假设下的风险目标，应先为每个假设生成物理一致的下一状态和回报。该接口尚未参与网络计算或策略更新。
