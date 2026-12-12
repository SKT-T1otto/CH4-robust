# 工作二 Step 3.1 运行和复核

已从 GitHub 取得本版本时，直接用仓库中的入口。早期 [离线部署和实验口径](STEP31.md) 中的解压步骤只适用于旧版 v5。工作一与工作二早期记录中的 `work/ch4` 路径对应原机实验数据。它们未随仓库分发。Step 3.1 的训练、评估和本页诊断可以从新训练产生的数据开始。

## Linux 训练

在已安装项目依赖的 AUV 环境下进入仓库。预检会校验源文件、运行随包单元测试并核对配置。只有上一步成功才会执行下一步。

```bash
conda activate AUV
cd ~/AUV-Thesis/CH4-research
bash ch4_conditioned_maddpg/step31_linux.sh check &&
bash ch4_conditioned_maddpg/step31_linux.sh start
```

预检最后一行应显示种子 2729、三个输入维度 124/136/160、每组 2048 个团队步、898 轮更新、144 场评估。训练从同一个初始化开始，Critic 分别使用无附加信息、点估计和完整辨识信息。目标保持团队折扣回报。日志按回合和整组配对场景更新。

```bash
bash ch4_conditioned_maddpg/step31_linux.sh status
```

确认任务已中断后才使用 `bash ch4_conditioned_maddpg/step31_linux.sh resume`。完成后用 `bash ch4_conditioned_maddpg/step31_linux.sh pack` 复核并打包。该包不包含网络参数，需要做角色对照时保留原机目录。在新终端仍须激活 AUV 并进入仓库。参数覆盖方式见 [STEP31.md](STEP31.md)。

## 比较首批和新增场景

在 Linux 运行目录直接分析。

```bash
RUN=work/ch4/step31_s2729_t2048_n12
python -B -m ch4_conditioned_maddpg.paired_review "$RUN"
```

在 Windows 解压 Linux 回传包后，使用 `python -B -m ch4_conditioned_maddpg.paired_review "3090结果/step31_s2729_t2048_n12" --portable`。若要写出报告，加 `--output work/ch4/paired_review_2729_2048 --execute`，目录须尚未使用。预览与落盘都先检查逐场证据。

工具分开汇总全部场景、最早四场、追加场景。每次移除一个配对物理场景，重新计算成功率差、回报差和完成代价差。观察改善是否仅由一个场景贡献。附加场景仍是开发数据。报告只展示 full 相对 none，`changes.json` 同时保留 point 相对 none、full 相对 point 的结果。训练步数和评估场景数都改变时，须在同一场景集合内比较。

## 复查早期执行艇碰撞

[role_probe.py](role_probe.py) 仅针对三个方法共同出现的交接前执行艇碰撞，原终止时刻须在前 32 步内。下列示例使用 Windows 小预算研究，参数仅用于定位已发生的问题，不会改变训练场景、奖励或控制规则。请在生成该研究的主机上使用原始完整目录及同版本环境。预检后仅在显式指定 `--execute` 时运行。

```bash
python -B -m ch4_conditioned_maddpg.role_probe \
  --source work/ch4/conditioned_step31_win_2729 --seed 2729 --index 2 \
  --condition combined --workers 3 --output work/ch4/role_probe_repeat --execute
```

运行至多八条、每条不超过 32 步的无噪声回放。D2 所有艇使用零残差。none 与 full 分别运行全艇、仅搜索艇、仅执行艇三种组合。point 复现原始结果。未使用学习残差的艇仍执行导航先验。各原策略终局、步数、碰撞艇、送达与团队回报须与原记录完全一致。前缀没有终局时记录 `terminal=false`。逐步记录包含执行艇动作门、归一化残差、加速度指令、待命终点与障碍距离。各组只在匹配的物理步内比较。

[Windows 复核结论](../verification/ch4_step31_windows_release_20261213/REPORT.md) · [首次实测结果](../verification/ch4_conditioned_maddpg_step31_20261213/REPORT.md)
