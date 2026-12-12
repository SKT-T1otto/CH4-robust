# CH4-robust：多AUV动力学不确定性下的鲁棒强化学习

第四章的主学习器是四艇残差 MADDPG，每艇有一个确定性 Actor 和一个集中式 Critic。名义训练、动力学参数随机化训练和冻结评估共用任务环境、地图、动作权限与奖励。仓库另保留早期 SIRSA A+B 的多智能体 SAC 对照原型。

## 从这里开始

- [工作二 Step 3.1 训练、配对分析与短程角色对照](ch4_conditioned_maddpg/RUN.md)
- [工作一多工况辨识](ch4_identification/README.md) · [多艇一致性检验](ch4_identification/STEP45.md)
- [工作二在线辨识和条件化 Critic](ch4_conditioned_maddpg/README.md)
- [MADDPG v5 的发现艇跟踪、Linux 训练与冻结评估](ch4_nominal_baseline_v2/RETRAIN.md)
- [第四章入口与快照边界](CH4_START_HERE.md)
- [A+B v2实现、对照、消融及运行命令](docs/chapter4/implementation_ab_v2_20261113/README.md)
- [2026-11-15机制验证报告](docs/chapter4/implementation_ab_v2_20261113/VALIDATION.md)
- [34页v2研究方案](docs/chapter4/research_plan_v2_20261113/output/pdf/CH4_SIRSA_AB_详细研究方案_20261113_v2.pdf)
- [v1实现与原SIRSA适配边界](docs/chapter4/README.md)

## 完整代码范围

| 路径 | 内容 |
|---|---|
| `core/` | 原四艇环境、动力学、任务判定、地图和公共规划接口 |
| `chapter3_bser/` | 第四章所需的冻结强化学习/任务运行底座及其父版本实现 |
| `ch4_nominal_baseline_v2/` | 当前 MADDPG v5 任务反馈、训练调度、报告和验收 |
| `ch4_identification/` | 单艇辨识、协同水流估计、鲁棒融合与消融 |
| `ch4_conditioned_maddpg/` | 训练期 Critic 条件化、同预算实验与冻结策略分析 |
| `chapter4_interval_robust/` | 单 Critic MADDPG 学习器及旧 SAC 区间方法 |
| `configs/`、`checks/` | 原底座与第四章配置、对照/消融、机制检查和夹具 |
| `cli.py`、`ch4_cli.py`、`tools/`、`scripts/` | 底座和第四章运行、审计与验证入口 |
| `provenance/`、`_snapshot/`、`verification/` | 不可变父版本映射、来源演化和验证器依赖的证据 |
| `docs/`、`references/legacy_ch4_source/` | 研究/实现说明、原计划及只读旧CH4参考；后者不进入运行依赖 |

## 工作二 Linux 入口

在 AUV 环境中从仓库根目录运行。当前 Git 版本包含所需脚本，无需叠加历史更新包或复制 Windows 权重。

```bash
bash ch4_conditioned_maddpg/step31_linux.sh check
```

检查通过后可用 `bash ch4_conditioned_maddpg/step31_linux.sh start` 显式启动小预算训练。默认每组 2048 个团队步，12 个开发场景，三组共 144 场冻结评估。下节的 `ch4_cli.py` 命令用于 v5 基座。

## 本地或Linux启动

使用独立Python环境；已验证环境为Python 3.10.20、NumPy 2.2.6和PyTorch 2.11.0。依赖清单见`requirements.txt`及`requirements-ch4.txt`。Linux须按本机CUDA/CPU环境安装对应PyTorch，不自动安装原SIRSA的TensorFlow/MuJoCo研究栈。

```text
git clone https://github.com/SKT-T1otto/CH4-robust.git
cd CH4-robust
python -B ch4_cli.py train --until 60 --seeds 2729
python -B -u ch4_cli.py train --until 60 --seeds 2729 --execute
python -B ch4_cli.py report --until 60 --plot --execute
```

第一条预览 MADDPG 计划，第二条从随机初始化训练或从同一协议的回合边界继续，第三条导出指定区间的曲线。SAC 使用单独的对照子命令，已有历史说明中的 `ch4_cli.py` 命令需在脚本名后加 `compare-sac`。

```text
python -B ch4_cli.py compare-sac matrix --config configs/ch4/experiment_ab_v2.json
python -B ch4_cli.py compare-sac verify --execute --config configs/ch4/experiment_ab_v2.json --output work/ch4/manual_verify_n0_001
```

SAC 机制检查使用新目录。MADDPG 的可恢复训练默认使用 `work/ch4/nominal_retrained_v5/`。

## 历史 SAC 对照的研究状态

v2采用21D联合参数、165D合法历史输入、33D带候选执行器记忆的Critic上下文。A+B、共享×时序四格和Width/C/Memory消融已实现；N0/N1各20项机制检查、v1的22项回归检查及受限端到端恢复练习通过。

尚未完成长训练、正式多种子性能、原SIRSA复现或实物验证，不能据机制通过声称算法优于基线。父快照继承的path-option provenance和pure-MARL manifest问题保留，未通过重签旧清单消除。代码来源身份不等于论文成果验收。

原SIRSA论文与固定提交归属、许可证情况见[UPSTREAM](docs/chapter4/UPSTREAM.md)。上游下载归档留在本地`work/`，不在本仓库再分发；不补造上游许可证。第三方论文全文也不作为本次代码上传内容。

[继承的第三章README原文](docs/chapter4/github_release_20261115/README_INHERITED_ACTIVE.md)仅作来源历史，当前第四章操作请使用上述入口。
