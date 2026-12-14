# 20 栋 Mesh 视频

**40 次推理，20 条同步对比，待人工复核。**

[成品](../../../outputs/三维补全/20栋Mesh对照/) · [报告](../../../docs/reports/20261207_044010_20栋Mesh_线性与循环LoRA_实验报告.md) · [材料](../../../runs/pointcloud_vace/dense_mesh_lora_pair/run_20261207_044010/) · [返回实验索引](../../README.md)

<details>
<summary>原实验方案、参数与阶段记录</summary>

以下命令保留用于追溯。运行状态、可用材料和收件位置按本页顶部及[当前目录](../../../docs/PROJECT_STRUCTURE.md)核对。

同一批残缺 Mesh 视频各跑 `C_lin17/step600` 和 `C_ring17/step600`。底座为官方 Wan2.1-VACE-1.3B，两个历史 LoRA 各在独立进程加载到 VACE 分支，倍率 1。20 栋共 40 次推理。每次用同一条 81 帧输入、同一逐帧掩码和同一噪声种子。保留 832×480、16 fps，30 步、CFG 5、shift 5、seed 20261018。

## 掩码与交付

原始资料在 `data/pointcloud_vace/20栋_密集墙面铺面_最终交付/`。配套输入掩码在同级 `20栋_密集墙面铺面_最终交付_掩码.zip`，含同编号的 20 条无损黑白 MP4 和来源清单。脚本逐帧用当前视频的背景色和可见 Mesh 轮廓估计缺口。白区为轮廓凸包内的背景，已有面片及其边缘作为黑区保留条件。自动掩码可能包含建筑凹部的背景或遗漏超出可见轮廓的缺口。完整 OBJ 和旧相机不参与条件。

每栋产生一条 `2496×520` 三栏 MP4，从左至右为原始残缺输入、线性版原生输出、循环版原生输出。解码和帧时间戳核验通过后发布成片。运行结果位于 `runs/pointcloud_vace/dense_mesh_lora_pair/run_<东京时间>/`。其中仅有成片和一份 `实验报告.md`。正式报告在队列收尾后同步到 `docs/reports/`，另列实际完成量、异常、耗时及显存。视觉结论留待人工复核。

## 运行入口

在项目根目录执行以下命令。`make-masks` 生成或校验已有掩码包。`check` 完整解码 20 对输入并验证掩码和权重。`start` 创建新目录，在独立 tmux 会话后台运行。

```bash
/home/shi/miniconda3/envs/scj/bin/python -B experiments/pointcloud_vace/dense_mesh_lora_pair/run.py make-masks
CUDA_VISIBLE_DEVICES='' /home/shi/miniconda3/envs/scj/bin/python -B experiments/pointcloud_vace/dense_mesh_lora_pair/run.py check
/home/shi/miniconda3/envs/scj/bin/python -B experiments/pointcloud_vace/dense_mesh_lora_pair/run.py start
```

终端显示逐栋采样、去噪进度和成片数量。`start` 输出 tmux 会话名及交付路径，日常可直接读 `实验报告.md`。每次推理独立进程。配对的两个预测只在活动内存中短暂保留，成片写入前有一次临时编码。失败按栋记录，剩余建筑继续，退出时有未完成项则返回非零。项目 GPU 锁防止与已有 GPU 队列并行。


## 2026-12-07　20 栋 Mesh 配对推理与成片完成

固定 run 于东京 08:24:28 完成两版共 40 次推理，发布 20 条逐帧解码通过的三栏 MP4。检查时间戳为 0–5 秒，间隔 1/16 秒。峰值已分配显存 18.40 GiB，逐栋视觉效果待复核。 [交付目录](../../../runs/pointcloud_vace/dense_mesh_lora_pair/run_20261207_044010/) · [正式报告](../../../docs/reports/20261207_044010_20栋Mesh_线性与循环LoRA_实验报告.md)

</details>
