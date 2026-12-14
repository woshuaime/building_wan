# MeasDiff3D-A1 · 881

**400 步，已提面，缺测墙面 20 cm 覆盖率 20.21%。**

[成品](../../../outputs/三维补全/MeasDiff3D-A1-881/) · [报告](../../../docs/reports/20261214_MeasDiff3D_A1_881_单栋端到端补全_实验报告.md) · [材料](../../../MeasDiff3D/A1/MeasDiff3D_A1_Server_Package_v1/runs/A1_881/) · [返回实验索引](../../README.md)

在项目根目录查看最后一次训练状态与正式结果。

```bash
python3 -B experiments/pointcloud_vace/measdiff3d_a1_881/progress.py --once
( source MeasDiff3D/A1/env_881.sh && bash scripts/status.sh )
```

查看顺序为 `comparison.mp4`、`generated.mp4`、`raw_world.ply`、`fused_world.ply` 和两份 OBJ。原生解码同目录可取。最新运行已结束，无需暂停、恢复或重新训练。

<details>
<summary>原实验方案、参数与阶段记录</summary>

以下命令保留用于追溯。运行状态、可用材料和收件位置按本页顶部及[当前目录](../../../docs/PROJECT_STRUCTURE.md)核对。

## 2026-12-14　MeasDiff3D-A1 881 正式训练启动

本次只拟合 881，检验从实测点生成缺失建筑主体并恢复米制几何的能力。旧 A 的结果和权重保持原样。服务器系统主机名 `vccip`，账号 `scj`，RTX A6000 0 号卡，UUID `GPU-b6fb252e-60d3-3ee2-db86-c0117a1ab943`。以下时间为东京时间，服务器日志标记为 UTC+08。

- 工程为 `/mnt/windowsE/chuanjun/building_wan/MeasDiff3D/A1/MeasDiff3D_A1_Server_Package_v1`，运行目录为其下 `runs/A1_881`。ZIP 为 5,118,321 字节，SHA-256 为 `28d2b21fd874e8d69b85351ba3e5fccb0696860b7f43207711c3e424d1427745`。93 项检查与 92 个有效载荷文件校验通过。运行身份为 `01ccd4268cc485519232ea872a2b369ce2a56795fa5094c842120ac3162ccb9b`。
- 只读复用 `/mnt/windowsE/chuanjun/building_wan/MeasDiff3D/A_881_eebaf483fdd0/.venv/bin/python`，Python 3.10.13、PyTorch 2.11.0+cu128、diffusers 0.35.2、transformers 4.49.0。基座 Wan2.1-VACE-1.3B 版本 `574e6a744642ce3bee319afc31496b88bde8aac4`。程序校验了 VACE、T5、VAE 和分词器。启动设置保存在工程上一级的 `env_881.sh`。未修改上传包源码、旧环境或公共模型。
- G16 配置为 16 个独立视角、320×320、6,400 个视觉 Token、96 通道控制及 17 维 Adapter。677 个实测点，5,985 次强提示、235 次弱提示。4,336 处进入实测一致性监督，1,649 处冲突从三项附加几何监督排除。训练用完整 GT，推理只读实测条件、文本、冻结解码头和对应权重，先固定几何再评价。
- 18:51:22 直接执行包内 `bash scripts/start_background.sh`，没有接入旧队列。独立 tmux `md3d_A1_881_365b53a5ad`，控制器 PID 1019950，初段训练 PID 1020376。V1+ 校正 60 步通过留出视角 2、6、10、14 的 GT 回环，内部深度 P50/P95 为 0.0270/0.1057 m，内部覆盖率 100%，IoU 0.99753。
- 真实模型完成隔离的 3 步更新，从第 1 步恢复重放第 2 步，222 个张量最大绝对差为 0，原生和 V1+ 几何梯度均通过。预检后还原初值，以新优化器和随机状态从第 0 步开始。18:52:58 正式 7/400 步，步 6 和 7 的损失为 0.644338、0.239354，裁剪前梯度范数为 1.060125、0.034767，正式峰值分配 14,264.554 MiB，预留 15,220 MiB。
- 计划总计 400 次 AdamW 更新，seed 81619，rank 8，batch 1，学习率 1e-4，联合损失为流匹配加 0.10 前景、0.10 米制深度和 0.05 实测一致性，每五步一次高噪声。每 25 步保存检查点。100 和 400 步分别用 seed 82581 从高斯噪声进行 16 步 Euler 采样。100 步只作预览与记录，程序自动从 101 步继续。原生和主分支 V1+ 分开保存，两种场独立提面。启动时尚无生成质量结论。

## 只读检查与控制

```bash
cd /mnt/windowsE/chuanjun/building_wan/MeasDiff3D/A1/MeasDiff3D_A1_Server_Package_v1
bash scripts/status.sh
tail -n 2 runs/A1_881/logs/train.jsonl
tail -n 12 runs/A1_881/logs/console.log
```

安全暂停用 `bash scripts/pause.sh`，核实 PAUSED、退出码 75 且对应会话退出后，再在同一目录执行 `(source ../env_881.sh && bash scripts/start_background.sh resume)`。只在需要恢复时使用。阶段切换会更换工作进程，核实最新步数读 `status/progress.json` 与正式更新日志。

运行目录下保留 `checkpoints/`、`snapshots/step_000100/` 与 `snapshots/step_000400/`。最终先核实 `SUMMARY.json`、`REPORT.md` 和 `timing.json`，再在运行目录执行 `sha256sum -c RETURN_A1_881.zip.sha256`。最终快照重点看 `scores/comparison.mp4`、`raw/881/generated.mp4` 和 `recovery/primary/` 的原始点、融合点及提面记录。若为 INCOMPLETE，按两路 `reconstruction.json` 查明缺失网格或场约束情况。回传包保留检查点指针，权重和优化器留在服务器。

## 2026-12-14　A1 终端进度与显存核对

在 VS Code 集成终端直接运行下面的只读查看器。按 Ctrl+C 结束查看，训练由另一独立 tmux 会话继续执行。

```bash
python3 /mnt/windowsE/chuanjun/building_wan/experiments/pointcloud_vace/measdiff3d_a1_881/progress.py
```

默认每两秒刷新，从 `status/progress.json` 取正式更新数，按当前训练段近期的日志时间差估算剩余训练用时，未计后续采样、评价和归档。两次采样均按对应的训练步读取 `sampler.jsonl`。面板单列训练与采样进度条，400 步训练完成后还要关注几何恢复、评价与打包状态。加 `--once` 只打印一次。`--editor` 只向项目下的 `logs/pointcloud_vace/measdiff3d_a1_881/A1_881_实时进度.txt` 发布状态，有正在发布的进程时不必重复运行。

东京时间 19:14:15，已完成第 100 步预览及其评分，确认同一任务从 100 步恢复到 332/400 步。GPU 0 在第二训练段的 30 次一秒间隔采样中，整卡用量为 15,602 MiB，计算利用率均值 85.4%。本段 PyTorch 峰值分配 13.93 GiB，峰值预留 14.84 GiB。完整模型每步处理 16 个独立视角（6,400 个视觉 Token），逐块开启激活重算，几何监督轮换一对相对视角。此前 [GT 视频 V2](../../../docs/reports/20261119_GT视频V2_三轮全量微调_训练完成报告.md) 每窗 17 帧共 7,800 个视觉 Token，关闭梯度重算，历史整卡峰值为 32.79 GiB。两者实测配置不同，未做单因素显存对照。

## 2026-12-14　MeasDiff3D-A1 881 归档与网格复核

400 次更新、两次各 16 步采样、四组点云与八个 OBJ 均已核实，控制器 19:19:22（东京）退出 0。主分支 400 步前景 IoU 0.8334，实测引导网格缺测墙面 20 cm 覆盖率 20.21%。从本实验运行目录只带回 `RETURN_A1_881.zip` 及 `RETURN_A1_881.zip.sha256`，所有训练状态留在服务器。[完整报告](../../../docs/reports/20261214_MeasDiff3D_A1_881_单栋端到端补全_实验报告.md)

</details>
