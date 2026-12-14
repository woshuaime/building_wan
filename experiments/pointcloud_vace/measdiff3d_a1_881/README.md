# MeasDiff3D-A1 · 881 单栋端到端补全

## 2026-12-14　MeasDiff3D-A1 881 正式训练启动

本次只拟合 881，检验从实测点生成缺失建筑主体并恢复米制几何的能力。旧 A 的结果和权重保持原样。服务器系统主机名 `vccip`，账号 `scj`，RTX A6000 0 号卡，UUID `GPU-b6fb252e-60d3-3ee2-db86-c0117a1ab943`。以下时间为东京时间，服务器日志标记为 UTC+08。

- 工程为 `/mnt/windowsE/chuanjun/building_wan/MeasDiff3D_A1/28d2b21fd874/MeasDiff3D_A1_Server_Package_v1`，运行目录为其下 `runs/A1_881`。ZIP 为 5,118,321 字节，SHA-256 为 `28d2b21fd874e8d69b85351ba3e5fccb0696860b7f43207711c3e424d1427745`。93 项检查与 92 个有效载荷文件校验通过。运行身份为 `01ccd4268cc485519232ea872a2b369ce2a56795fa5094c842120ac3162ccb9b`。
- 只读复用 `/mnt/windowsE/chuanjun/building_wan/MeasDiff3D/A_881_eebaf483fdd0/.venv/bin/python`，Python 3.10.13、PyTorch 2.11.0+cu128、diffusers 0.35.2、transformers 4.49.0。基座 Wan2.1-VACE-1.3B 版本 `574e6a744642ce3bee319afc31496b88bde8aac4`。程序校验了 VACE、T5、VAE 和分词器。启动设置保存在工程上一级的 `env_881.sh`。未修改上传包源码、旧环境或公共模型。
- G16 配置为 16 个独立视角、320×320、6,400 个视觉 Token、96 通道控制及 17 维 Adapter。677 个实测点，5,985 次强提示、235 次弱提示。4,336 处进入实测一致性监督，1,649 处冲突从三项附加几何监督排除。训练用完整 GT，推理只读实测条件、文本、冻结解码头和对应权重，先固定几何再评价。
- 18:51:22 直接执行包内 `bash scripts/start_background.sh`，没有接入旧队列。独立 tmux `md3d_A1_881_365b53a5ad`，控制器 PID 1019950，初段训练 PID 1020376。V1+ 校正 60 步通过留出视角 2、6、10、14 的 GT 回环，内部深度 P50/P95 为 0.0270/0.1057 m，内部覆盖率 100%，IoU 0.99753。
- 真实模型完成隔离的 3 步更新，从第 1 步恢复重放第 2 步，222 个张量最大绝对差为 0，原生和 V1+ 几何梯度均通过。预检后还原初值，以新优化器和随机状态从第 0 步开始。18:52:58 正式 7/400 步，步 6 和 7 的损失为 0.644338、0.239354，裁剪前梯度范数为 1.060125、0.034767，正式峰值分配 14,264.554 MiB，预留 15,220 MiB。
- 计划总计 400 次 AdamW 更新，seed 81619，rank 8，batch 1，学习率 1e-4，联合损失为流匹配加 0.10 前景、0.10 米制深度和 0.05 实测一致性，每五步一次高噪声。每 25 步保存检查点。100 和 400 步分别用 seed 82581 从高斯噪声进行 16 步 Euler 采样。100 步只作预览与记录，程序自动从 101 步继续。原生和主分支 V1+ 分开保存，两种场独立提面。启动时尚无生成质量结论。

## 只读检查与控制

```bash
cd /mnt/windowsE/chuanjun/building_wan/MeasDiff3D_A1/28d2b21fd874/MeasDiff3D_A1_Server_Package_v1
bash scripts/status.sh
tail -n 2 runs/A1_881/logs/train.jsonl
tail -n 12 runs/A1_881/logs/console.log
```

安全暂停用 `bash scripts/pause.sh`，核实 PAUSED、退出码 75 且对应会话退出后，再在同一目录执行 `(source ../env_881.sh && bash scripts/start_background.sh resume)`。只在需要恢复时使用。阶段切换会更换工作进程，核实最新步数读 `status/progress.json` 与正式更新日志。

运行目录下保留 `checkpoints/`、`snapshots/step_000100/` 与 `snapshots/step_000400/`。最终先核实 `SUMMARY.json`、`REPORT.md` 和 `timing.json`，再在运行目录执行 `sha256sum -c RETURN_A1_881.zip.sha256`。最终快照重点看 `scores/comparison.mp4`、`raw/881/generated.mp4` 和 `recovery/primary/` 的原始点、融合点及提面记录。若为 INCOMPLETE，按两路 `reconstruction.json` 查明缺失网格或场约束情况。回传包保留检查点指针，权重和优化器留在服务器。
