# 实验索引

按研究问题找代码、下载和原始证据。**成品**打开可下载目录，**报告**说明真实结果与局限，**材料**进入原运行或数据。分支没有独立成品时只列现有证据。服务器文件未随 Git 分发。

[当前研究](../PROJECT_CONTEXT.md) · [新实验模板](_template/README.md) · [上传目录](../upload/) · [全部报告](../docs/reports/README.md) · [历史清理范围](../docs/PROJECT_STRUCTURE.md)

## [MeasDiff3D_Research](../MeasDiff3D_Research/README.md)

[A 分支](../MeasDiff3D_Research/A/)研究直接几何生成。以下是同一栋 881 的两轮独立实验。

| 研究问题 | 已核实状态 | 服务器入口 |
| --- | --- | --- |
| [MeasDiff3D-A1 · 881](pointcloud_vace/measdiff3d_a1_881/README.md) | 400 步，已提面，缺测墙面 20 cm 覆盖率 20.21%。 | [成品](../outputs/三维补全/MeasDiff3D-A1-881/) · [报告](../docs/reports/20261214_MeasDiff3D_A1_881_单栋端到端补全_实验报告.md) · [材料](../MeasDiff3D_Research/A/A1/MeasDiff3D_A1_Server_Package_v1/runs/A1_881/) |
| [MeasDiff3D-A · 881](pointcloud_vace/measdiff3d_a_881/README.md) | 200 步。第 06 阶段提面失败，仅有视频和点云。 | [成品](../outputs/三维补全/MeasDiff3D-A-881/) · [报告](../docs/reports/20261214_MeasDiff3D_A_881_单栋训练推理与成网失败_实验报告.md) · [材料](../MeasDiff3D_Research/A/A_881_eebaf483fdd0/runs/A_881/) |

## 其他三维补全实验

| 研究问题 | 已核实状态 | 服务器入口 |
| --- | --- | --- |
| [20 栋 Mesh 视频](pointcloud_vace/dense_mesh_lora_pair/README.md) | 40 次推理，20 条同步对比，待人工复核。 | [成品](../outputs/三维补全/20栋Mesh对照/) · [报告](../docs/reports/20261207_044010_20栋Mesh_线性与循环LoRA_实验报告.md) · [材料](../runs/pointcloud_vace/dense_mesh_lora_pair/run_20261207_044010/) |
| [天然建筑网格补全](pointcloud_vace/mesh_depth_repair/README.md) | 5,374 步，96 栋四方法。第 2,687 步入选，视觉待复核。 | [成品](../outputs/三维补全/天然建筑网格补全/) · [报告](../docs/reports/20261201_天然建筑网格补全_两轮训练与96栋验证.md) · [材料](../runs/pointcloud_vace/mesh_depth_repair/run_20261130_024021/) |
| [天然建筑三栋验收](pointcloud_vace/mesh_depth_full/README.md) | 358、3538、1796 在几何验收中止，正式更新 0 次。 | [报告](../docs/reports/20261130_天然建筑网格_VACE三栋成网验收_实验报告.md) · [材料](../runs/pointcloud_vace/mesh_depth_full/run_20261130_020852/) |
| [几何 GT 制备](pointcloud_vace/mesh_gt_sampling/README.md) | 15,890 份局部坐标 PLY，按同名 ID 加回偏移恢复世界坐标。 | [报告](../docs/reports/20261113_全部OBJ完整几何GT点云_生成与清理报告.md) · [材料](../data/pointcloud_vace/mesh_gt_pointcloud_stable/) |

## 点云与视频

| 研究问题 | 已核实状态 | 服务器入口 |
| --- | --- | --- |
| [点纹与视差](pointcloud_vace/adapter_gt_v2_parallax/README.md) | 32,241 步，八栋原始预测与对比齐全，视觉待复核。 | [成品](../outputs/点云补全/点纹与视差/) · [报告](../docs/reports/20261122_035139_GT视频V2_点纹与视差_实验报告.md) · [材料](../runs/pointcloud_vace/adapter_gt_v2_parallax/run_20261122_035139/) |
| [三维框架监督](pointcloud_vace/adapter_gt_v2_structure/README.md) | 只完成 CPU 准备，保留数据库。 | [材料](../runs/pointcloud_vace/adapter_gt_v2_structure/run_20261120_044354/) |
| [屋顶增量](pointcloud_vace/adapter_gt_v2_roof/README.md) | 保留屋顶分支权重和八栋配对结果。 | [成品](../outputs/点云补全/屋顶增量/) · [报告](../docs/reports/20261120_GT视频V2_屋顶增量_014636_实验报告.md) · [材料](../runs/pointcloud_vace/adapter_gt_v2_roof/run_20261120_014636/) |
| [GT 视频 V2](pointcloud_vace/adapter_gt_v2/README.md) | 10,747 栋三轮训练，原八栋留出评估完成。 | [成品](../outputs/点云补全/GT视频V2/) · [报告](../docs/reports/20261120_GT视频V2_八栋留出验证视频_实验报告.md) · [材料](../runs/pointcloud_vace/adapter_gt_v2/run_20261117_225803/) |
| [RGB 辅助](pointcloud_vace/adapter_gt_v2/scripts/validate_rgb.py) | 原八栋评估，保留增量权重。 | [成品](../outputs/点云补全/RGB辅助/) · [报告](../docs/reports/20261120_GT视频V2_RGB辅助_041625_实验报告.md) · [材料](../runs/pointcloud_vace/adapter_gt_v2_rgb/run_20261120_041625/) |
| [单张参考图引导](pointcloud_vace/reference_guidance_eval/README.md) | 一栋、三种条件、两个种子。保留六条原片及对比。 | [成品](../outputs/点云补全/单张参考图引导/) · [报告](../docs/reports/20261112_VACE单张参考图引导V2_实验报告.md) · [材料](../runs/pointcloud_vace/reference_guidance_eval/run_20261112_025414/) |
| [固定三维补点](pointcloud_vace/fixed_points_three/README.md) | 三栋五栏对照。Origin 是实测参考，也有天然缺口。 | [成品](../outputs/点云补全/固定三维补点/) · [报告](../docs/reports/20261110_三栋固定三维补点_与D3000对照_实验报告.md) · [材料](../runs/pointcloud_vace/fixed_points_three/交付_20261110_234704/) |
| [D 组八栋验收](pointcloud_vace/adapter_d_eval/README.md) | 八栋各 81 帧，成品选檐口、屋顶、墙面各一例。 | [成品](../outputs/点云补全/D组结构Adapter/) · [报告](../docs/reports/20261110_点云D组_八栋81帧推理与自动指标_实验报告.md) · [材料](../runs/pointcloud_vace/adapter_d_eval/run_20261110_150749/) |
| [D 组结构 Adapter](pointcloud_vace/adapter_d/README.md) | 完成 3,000 步，保留正式 Adapter 与 LoRA。 | [成品](../outputs/点云补全/D组结构Adapter/) · [报告](../docs/reports/20261110_点云D组_八视角结构Adapter微调_训练阶段实验报告.md) · [材料](../runs/pointcloud_vace/adapter_d/run_20261110_050724/) |
| [0 号建筑 · V3](pointcloud_vace/0_v3_base/README.md) | 三墙缺损对照，仍有成片点纹。 | [成品](../outputs/点云补全/原版VACE基线/) · [报告](../docs/reports/20261109_0号建筑点云_V3三墙对照_Wan21_VACE原版_实验报告.md) · [材料](../runs/pointcloud_vace/0_v3_base/run_20261109_175027/) |
| [0 号建筑 · V2](pointcloud_vace/0_v2_base/README.md) | 原版 VACE 基线。保留原始生成和对比。 | [成品](../outputs/点云补全/原版VACE基线/) · [报告](../docs/reports/20261109_0号建筑点云_Wan21_VACE原版基线_实验报告.md) · [材料](../runs/pointcloud_vace/0_v2_base/run_20261109_021750/) |

## VACE 对照

| 研究问题 | 已核实状态 | 服务器入口 |
| --- | --- | --- |
| [Orbit17](vace/complex12_orbit17_pair/README.md) | 线性和循环各 600 步，40 条轨迹。 | [成品](../outputs/VACE对照/Orbit17/) · [报告](../docs/reports/20261029_Complex12_Orbit17_线性与循环窗口配对实验报告.md) · [材料](../runs/vace/complex12_orbit17_pair/run_20261027_200842/) |
| [C_mix](vace/complex12_cmix_pilot/README.md) | 300 步，16 条轨迹。CS10 有新增条纹。 | [成品](../outputs/VACE对照/C_mix/) · [报告](../docs/reports/20261027_Complex12_C_mix_混合训练与配对评测报告.md) · [材料](../runs/vace/complex12_cmix_pilot/run_20261026_222008/) |
| [OriginalHard](vace/complex12_originalhard_eval/README.md) | 60 条轨迹，复用 40 条、新增 20 条。 | [成品](../outputs/VACE对照/OriginalHard/) · [报告](../docs/reports/20261026_Complex12_OriginalHard_已有权重评测报告.md) · [材料](../runs/vace/complex12_originalhard_eval/run_20261026_012033/) |
| [Complex12 Rev1](vace/complex12_rev1/README.md) | C、U、S 各 300 步，五方法共 60 条轨迹。 | [成品](../outputs/VACE对照/Complex12/) · [报告](../docs/reports/20261022_Complex12_Rev1_十二栋单轨实验报告.md) · [材料](../runs/ComplexSingleOrbit_Rev1_Pilot_20261022/) |
| [八栋 81 帧评估](vace/pilot8_lora81/README.md) | P04、P06 是训练样本，其余六栋用于迁移检查。 | [成品](../outputs/VACE对照/八栋建筑补全/) · [报告](../docs/reports/20261020_Pilot8_八栋建筑补全与81帧评估.md) · [材料](../runs/vace/lora300_eval81/run_20261020_194300_145372/) |
| [屋顶 17 帧微调](vace/pilot8_lora17/README.md) | P04、P06 各 150 步。第 100 和 300 步权重保留。 | [材料](../runs/vace/lora_roof_smoke/run_20261020_165237_150325_2048720/) |
| [硬边界回贴](vace/pilot8_composite/README.md) | 八栋 CPU 诊断。原始预测与回贴画面分开。 | [材料](../runs/vace/composite_check/) |
| [八栋原版基线](vace/pilot8_base/README.md) | 八栋 81 帧原始结果，供微调结果对照。 | [材料](../runs/vace/test/) |

## 早期 T2V

| 研究问题 | 已核实状态 | 服务器入口 |
| --- | --- | --- |
| [A6000 单轨](t2v/single_orbit/README.md) | 保留五份关键权重、六条对照视频和不可重建的缓存。 | [材料](../runs/validation/validation_all_single_orbit/) |
| [双 3060 与 A100](t2v/early_experiments/README.md) | A100 保留四份阶段权重。旧环境和预算仅供追溯。 | [材料](../checkpoints/building_wan/) |
