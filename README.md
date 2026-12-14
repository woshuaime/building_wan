# building_wan · 建筑补全实验

从残缺建筑的实测点云出发，研究 Wan2.1-VACE 能否生成缺失的墙面与屋顶，再把多视角预测还原到原始米制坐标。

当前研究从 [MeasDiff3D_Research](MeasDiff3D_Research/README.md) 进入。A 研究直接几何生成，F 研究测量信息传播，B 研究扩散过程中的三维反馈。下表的 881 实验属于 [A 分支](MeasDiff3D_Research/A/)。

## 先看结果

| 要查看的内容 | 服务器入口 | 阅读建议 |
| --- | --- | --- |
| 881 最新结果 | [A1 成品](outputs/三维补全/MeasDiff3D-A1-881/) · [详细报告](docs/reports/20261214_MeasDiff3D_A1_881_单栋端到端补全_实验报告.md) | 先看 `comparison.mp4`，再看 `raw_world.ply` 和 `measured_guided_world.obj` |
| 881 旧版对照 | [A 成品](outputs/三维补全/MeasDiff3D-A-881/) | 旧版仅导出视频和点云，成网失败 |
| 跨建筑实验 | [三维补全](outputs/三维补全/) · [点云补全](outputs/点云补全/) · [VACE 对照](outputs/VACE对照/) | 每组一份 `实验报告.md`。按建筑 ID 对照同一输入 |
| 实验依据 | [实验索引](experiments/README.md) · [报告库](docs/reports/README.md) | 查原始运行、权重、验证范围和已知问题 |

## 在实验室主机上工作

通过 VS Code Remote SSH 连接 `lab-codex`，打开 `/mnt/windowsE/chuanjun/building_wan`。**所有从实验室主机传来的文件都放在根目录 [upload/](upload/)**，有子目录也在这里查找。下载时从 [outputs/](outputs/) 选择文件或整组目录，在实验室主机继续分析。日常不需要打包回传。

结果和原始上传文件只存在服务器上。Git 保存源码、配置和正式报告。查工作进度读[当前状态](PROJECT_CONTEXT.md)，接手读[交接](SESSION_HANDOFF.md)，查命令读[操作手册](TRAINING.md)。[目录职责](docs/PROJECT_STRUCTURE.md)列出迁移路径和清理范围。

> 2026-12-14 更新，时间采用东京时间。下方折叠区保留历次原文。旧的 `outputs/<任务>/<run>` 现从 `runs/` 进入，原 `upload/` 报告转到 `docs/reports/`。历史命令、状态与进程号仅对应记录当时。

<details>
<summary>展开历次记录与原始正文</summary>

# BuildingFiller建筑补全项目与演进记录

最近补记：2026-10-23（UTC+08:00，北京时间）。本文件持续保留项目发展路线、原有项目介绍、结果入口和后续阶段更新。历史正文已恢复在原文件内，后续进展按日期追加；归档仅作备份，无需离开本文件才能阅读旧记录。

阅读顺序：[此前累计正文](#history-records) → [2026-10-23阶段更新](#update-20261023) → [本次历史恢复及生效约定](#history-repair)。旧段落的“当前”“下一步”、命令和PID按其记录时点理解；较晚的更正与实际完成证据在后文，旧命令不因此重新执行。

截至本次修复：Pilot8系列及Complex12的C/U/S各300更新、五方法60条81帧已完成。本次仅修复文档；[实验入口](experiments/README.md)和[文档索引](docs/DOCUMENTATION_INDEX.md)仍可直接使用。

## 项目发展时间线

| 阶段 | 已保留的过程与结果 |
| --- | --- |
| 2026-09-04—09-08：双3060 | 1912视频、17帧片段的T2V实验；参数、更新数和视角覆盖问题保留 |
| 2026-09：A100 | 缓存准备失败、导入/依赖问题及之后正式训练，39份保留权重 |
| 2026-09-23—09-29：A6000单轨 | 统一prompt划分与缓存、反复原生崩溃、续训与权重平铺、29个验证视频；终态证据仍待核实 |
| 2026-10-14—10-15：审计与诊断 | 游标/进程/验证工具修复，真实GPU诊断及按要求停止清理；根因未确认 |
| 2026-10-18—10-19：BuildingFiller P01 | 数据交接、图像/Mask/相机验证、VACE权重核查和执行器准备 |
| 2026-10-20：Pilot8 | 八例Base、CPU Composite、P04/P06 LoRA17、LoRA300八例81帧；中途失败、授权重跑和最终观察都保留 |
| 2026-10-22—10-23：Complex12 Rev1 | 配对方案、B/CS04保存后异常、B/L完成、C中断后恢复、C/U/S各300更新、60条轨迹与最终评测 |
| 2026-10-23：结构与文档 | 实验目录整理；先前把长期MD缩成摘要的做法在本次纠正，恢复原文并续记最新状态 |

<a id="history-records"></a>

## 一、此前累计正文：此次整理前长期保留的内容

以下完整保留原有记录顺序、参数、命令、过程和当时结论，只调整标题层级。原记录中的未完成状态与后来完成状态共同构成历史，不能用后者替换前者。

<!-- RESTORED_HISTORY_BEGIN -->
### 建筑视频 Wan LoRA 与 VACE 条件补全

P01–P08已完成原始VACE-1.3B的81帧补全、三方可视化和CPU缺口回贴。当前研究推进到P04/P06的17帧条件补全LoRA小样本验证：检查模型能否学会训练题上的完整表面恢复。

首轮已由用户在服务器终端执行并正常完成。2026-10-20 17:05:32（北京时间）核查：300次真实更新、两例各150次、6次17帧推理全部完成，100/300步LoRA与两例各四项成果齐全，总耗时749.247秒。五个代表视角中P04屋顶凹槽和P06开口均明显改善；完整视频时序和进一步人工验收待查看。当前先查看结果，不重复启动。

详细数据关系、参数、运行证据、成果说明和判断标准见 [P04/P06 LoRA实验说明](docs/VACE_P04_P06_LORA_SMOKE.md)；日常操作见 [TRAINING.md](TRAINING.md)。

#### 开发入口

- [项目规则](AGENTS.md)：编辑、训练授权、数据保护及检查要求。
- [当前状态](PROJECT_CONTEXT.md)：以实际产物为依据，区分历史报告和已核对事实。
- [操作手册](TRAINING.md)：当前 A6000 预检、续训和验证命令。
- [实验台账](EXPERIMENTS.md)：双 3060、A100 和 A6000 的独立实验记录。
- [会话交接](SESSION_HANDOFF.md)：下一次开发的入口与未解决问题。
- [BuildingFiller P01 与 VACE 准备](docs/BUILDINGFILLER_P01_VACE_HANDOFF.md)：三机边界、PowerShell SCP 命令、实际数据验证与 17 帧最小实验方案。
- [P04/P06 VACE LoRA实验](docs/VACE_P04_P06_LORA_SMOKE.md)：当前两例17帧训练、Base/100/300公平比较、GT监督路径、显存说明及结果检查。
- [VACE 权重与执行历史](docs/VACE_P01_EXECUTION.md)：官方模型、八例81帧执行、P01复用和既往故障证据。
- [2026-10-14 审计](docs/PROJECT_AUDIT_20261014.md)：已确认的问题、修改及验证范围。

#### 代码与数据流

历史 T2V：建筑渲染视频 → 固定 train/val/test 划分 → 视频 latent/文本 context 缓存 → DiT LoRA 训练 → 固定 prompt/seed 视频对比 → 人工检查与像素诊断。

已完成VACE基线：BuildingFiller原始包 → 真实样本/帧号验收 → ModelMask适配 → 原始VACE整序列81帧 → `outputs/vace/test/01–08/`。每例四文件包含原始预测和Before/Prediction/GT对照。

已完成CPU诊断：原始预测 + Damaged + 原推理ModelMask → 只替换缺口的Composite → `outputs/vace/composite_check/01–08/`。保留区域改善，P04凹槽和P06黑洞仍在。

当前条件训练：P04/P06原始PNG连续17帧 → GT监督目标 + Damaged/Mask/文本条件 → 同一份vace LoRA → 同条件17帧Base/LoRA-100/LoRA-300比较 → `outputs/vace/lora_roof_smoke/run_<时间>/`。旧T2V LoRA和缓存不参与。

- `code/Python_3D_Scanner/training/`：项目训练入口、历史数据工具、验证和报告工具。
- `code/DiffSynth-Studio/`：第三方引擎；项目逻辑优先放在项目层。
- `scripts/`：当前 A6000 入口与历史 A100/Slurm 入口。不要仅凭文件名选择环境。
- `configs/vace_roof_smoke_v1.json`：当前两例LoRA固定窗口、训练预算、推理参数和文本。
- `configs/single_orbit_same_prompt_v1/`：历史T2V冻结划分，1992/234/118，共2344个视频。
- `data/`、`models/`、`cache/`、`checkpoints/`、`outputs/`：原始或生成产物，默认只读。
- `logs/`：运行日志和历史暂停记录；旧记录中的路径可能已迁移。
- `docs/`：审计、兼容入口和 Claude worker 说明；当前状态统一指向根目录文档。
- `.pre_git_sync_20260924/`：历史快照，不作为当前运行入口。

当前 A6000 环境使用 `/home/shi/miniconda3/envs/scj/bin/python`。扫描器的 `requirements.txt` 属于历史 Windows GUI 环境，不是训练环境完整依赖清单。

扫描器 README 描述的桌面采集、OBJ 冻结与三元组渲染是历史设计；当前工作副本没有 `code/Python_3D_Scanner/src/` 和对应数据集工作流文档。需要从原始采集项目恢复并审查后再开发这部分，不能据此声称桌面工具可运行。

本轮LoRA已由用户手动授权并启动；文档维护只读取进度，不重启现有任务。训练题效果需结合真实可视化判断，不能写成独立测试成绩或81帧一致性结论。
<!-- RESTORED_HISTORY_END -->

<a id="update-20261023"></a>

## 二、2026-10-23：阶段更新与当前资料补全

下面继续保留357b09f阶段补充的结果、参数和操作说明。该阶段曾把历史移到归档、部分原文页改成导航；这一文档组织做法已由第三节的用户更正取代，实验事实和既有检查结果保留。

<!-- RETAINED_UPDATE_BEGIN -->
### BuildingFiller 建筑序列补全研究

文档核对日期：2026-10-23（UTC+09:00）。本仓库当前研究 **给定残缺建筑、Exact缺损位置和文本时，VACE能否恢复完整建筑序列**。历史Wan T2V实验学习外观与环绕生成，单独保留。

最新Complex12 Rev1实验已经完成：C/U/S各300次真实优化器更新；B/L/C/U/S共60条81帧轨迹、4860张原始预测、12条同步视频及12张总览。当前文档维护不启动训练或推理。

#### 从哪里开始

| 目的 | 入口 |
| --- | --- |
| 直接观看最新十二栋结果 | [视频、总览、指标和结论](runs/ComplexSingleOrbit_Rev1_Pilot_20261022/00_看结果/README_从这里开始.md) |
| 了解各项研究想法的关系 | [实验总目录](experiments/README.md) |
| 核对当前完成状态和遗留问题 | [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) |
| 查看参数、方法与实验结论 | [EXPERIMENTS.md](EXPERIMENTS.md) |
| 查状态、使用CPU检查和定位故障 | [TRAINING.md](TRAINING.md) |
| 接手工作或新建实验 | [SESSION_HANDOFF.md](SESSION_HANDOFF.md)、[目录约定](docs/PROJECT_STRUCTURE.md) |
| 查所有项目文档及历史范围 | [文档索引](docs/DOCUMENTATION_INDEX.md) |

#### 当前结果说明什么

普通LoRA C在Complex12验证集的缺损区MAE比Base降低64.21%，四栋验证建筑均有改善。S的平均缺损/结构指标稍好于U，但验证MAE仅降低1.80%、结构Sobel仅降低0.19%，且主要由CS12贡献；部分屋檐与端墙弯折仍在，保留区变化和全图闭环误差增加。

这支持建筑补全LoRA在本数据分布上的迁移；尚不能认定结构加权稳定胜出，不能推断完整三维恢复或高频闪烁已经消除。完整口径、反例和训练/验证差异见 [中文报告](runs/ComplexSingleOrbit_Rev1_Pilot_20261022/00_看结果/最终实验结论.md)。

#### 项目内的实验关系

1. **Pilot8 Base**：八栋原始VACE-1.3B完整81帧补全。
2. **CPU Composite**：只把Base预测贴入Exact，诊断已知区域变化；不是新的模型预测。
3. **LoRA17**：P04/P06各17帧、300更新，验证训练链路与训练题恢复。
4. **LoRA81**：同一LoRA-300扩展到八例81帧，不新增训练。
5. **Complex12 Rev1**：独立8栋训练/4栋验证，比较普通、均匀缺损、结构带加权；旧LoRA仅作L参考。
6. **历史T2V**：双3060、A100和A6000单轨实验；不混用其初始化、划分或缓存。

#### 代码、实验与结果如何分开

| 目录 | 职责 | 维护原则 |
| --- | --- | --- |
| [experiments/](experiments/README.md) | 一个想法一夹，专用源码、配置入口、runs链接 | 新想法不覆盖旧run |
| [scripts/](scripts/README.md) | 公共适配器、兼容入口、服务器工具及CPU测试 | 已有跨实验导入路径保留 |
| code/Python_3D_Scanner/ | 项目训练入口和历史数据工具 | 当前GUI源码缺失，见该目录README |
| code/DiffSynth-Studio/ | 第三方引擎 | 优先在项目层实现变化 |
| [configs/](configs/README.md) | 既有冻结配置与划分 | 历史配置不随新想法改写 |
| data/、models/ | 原始包、数据与基础模型 | 默认只读 |
| cache/、checkpoints/ | 历史共享缓存及权重 | 新实验不能混用未确认来源 |
| [outputs/](runs/README.md) | 视频、预测、指标、实验权重、运行记录 | 保持已有物理路径 |
| logs/ | 运行和诊断记录 | 原生异常记录保留 |
| [docs/](docs/README.md) | 专题说明、文档索引及历史快照 | 当前事实与历史证据分开 |

Complex12的13个专用Python脚本位于experiments/vace/complex12_rev1/scripts/；原run/scripts保留兼容链接。runs链接只导航，Git不会沿链接打包大型成果。

#### 数据与模型边界

训练：同帧GT作为FlowMatch监督目标；Damaged白区填灰127、二值Exact转ModelMask、文本作为VACE条件。推理：只读Damaged、Exact和文本，GT与结构图不进入条件。评估：模型原始预测相对GT比较，已知区域相对Damaged比较，真实预测000/080单独计闭环。

Exact是配对数据提供的缺损定位，本项目尚未评估自动检测缺口。Complex12的000–079是80个独立视角，080输入重复首帧；预测080保留真实模型输出，不复制000。

#### 当前环境与完成标准

服务器项目根为/mnt/windowsE/chuanjun/building_wan；解释器为/home/shi/miniconda3/envs/scj/bin/python。实际环境为Python3.10.13、PyTorch2.11.0+cu128、CUDA runtime12.8、DiffSynth2.1.5、PEFT0.17.1，单卡A6000。旧A100的mv2v和Windows采集环境只属于历史记录。

完成必须同时有真实更新/退出证据、可读预测、统一评测与视觉结论；启动脚本、保存权重或loss下降都不能单独代替完成。原生崩溃根因仍未确认。研究建议不构成自动启动下一轮实验的授权，具体规则见 [AGENTS.md](AGENTS.md)。
<!-- RETAINED_UPDATE_END -->

<a id="history-repair"></a>

## 三、2026-10-23：恢复原文件内的持续历史

用户明确要求长期MD保留“从以前到现在”的更新。先前仅保留当前摘要、让读者另找归档的处理不符合要求；本次将上述旧正文直接恢复到原文件，同时保留后续更新，没有回退实验结果或把完成状态改回执行中。

以后在本文件按日期追加阶段进展、失败与修复、参数变更、结论和核查范围。需要纠正旧结论时，说明原判断、后来的证据及新结论；原记录继续保留。可以在顶部维护简短状态和阅读索引，不能用摘要或归档链接替换历史正文。

本次修复依据原文件备份及Git记录恢复，没有补造新的运行经历；原数据、权重、视频、指标、冻结报告和现有非Markdown工作保持原样。此次检查与恢复范围见[文档索引](docs/DOCUMENTATION_INDEX.md)中的后续补记。

## 四、2026-10-24：可带回家阅读的实验报告

本次补记采用UTC+09:00。根目录新增 [upload/](docs/reports/README.md)，用于保存每一组实验的独立详细报告，方便复制到另一台机器分析下一步。

首份为 [Complex12 Rev1十二栋单轨完整实验报告](docs/reports/20261022_Complex12_Rev1_十二栋单轨实验报告.md)。正文直接包括数据身份、五种方法、损失与采样、实际参数、运行异常和恢复、训练/验证数值、十二栋视觉观察、问题帧与下一步建议；只复制这一份MD也能理解实验。原视频、权重和指标留在原run，未搬动。

Complex12仍为C/U/S各300真实更新、五方法60条81帧已完成。本次仅整理报告和同步文档。以后每组实验完成后都在upload新增对应报告，并在原长期MD内继续追加历史，不能用报告入口替代旧正文。详细约定见 [upload/README.md](docs/reports/README.md) 与 [AGENTS.md](AGENTS.md) 第10节。


## 2026-10-26：OriginalHard 结果与效果复核

[最新观看入口](runs/vace/complex12_originalhard_eval/run_20261026_012033/00_看结果/README_从这里开始.md)位于outputs/vace/complex12_originalhard_eval/run_20261026_012033/00_看结果，不在旧Complex12目录。已有权重五方法60条81帧（40复用、20新推理），0新训练，12视频/12图/指标与结论齐全。

CS09/11改善明显，CS10/12仍有错误连接和坡面，CS12首尾形状不一致；S没有稳定压过C/U。可单独复制的详细[OriginalHard报告](docs/reports/20261026_Complex12_OriginalHard_已有权重评测报告.md)已补齐，保留参数、真实执行、逐栋数值、反例帧和下一步建议。旧成果及本文件历史原样保留。


## 2026-10-26：C_mix 固定配比实验启动与后续交接

2026-10-26T22:26:41+08:00：普通C_mix已实际发生33/300更新，后续队列为16条推理、配对指标与视频。入口：[C_mix实验](experiments/vace/complex12_cmix_pilot/README.md) / [结果目录](runs/vace/complex12_cmix_pilot/run_20261026_222008/00_看结果/README_从这里开始.md)。按用户最新要求，启动后结束对话，视觉复核及最终报告待另行通知。


## 2026-10-27：C_mix 完整评测、视觉复核与收尾

按用户后续通知，C_mix已完成报告与视觉收尾。真实数量为一个普通C_mix的300更新（250 Rev1/50 OriginalHard）、16条81帧/1296张原始PNG、32视频、6张固定Hard问题图及1张新增Rev1反例。此前33/300与等待复核的内容是当时快照，继续保留。

直接打开[结果入口](runs/vace/complex12_cmix_pilot/run_20261026_222008/00_看结果/README_从这里开始.md)，优先看Hard CS10、Hard CS12，再看Rev1 CS10的B020条纹反例。[便携完整报告](docs/reports/20261027_Complex12_C_mix_混合训练与配对评测报告.md)与run报告内容相同，内含训练/数据/参数、完整指标、逐栋结构观察、执行记录与结果路径。

本轮未达到同时改善Hard并保持Rev1的目标：Hard CS10连接面、CS12折面/首尾仍未解决；Rev1有10/12栋缺口MAE退步，CS10从0.009775升到0.127054并出现GT没有的条纹。建议保留旧C参考。下一步仅建议当前入口纯Rev1的小范围复现对照，未启动。本次收尾没有新GPU训练/推理、覆盖旧run或搬动大成果。


## 2026-10-27：Orbit17线性/循环配对实验已启动

核查时间：2026-10-27T20:16:32+09:00（UTC+09:00）。用户已授权线性组和循环组都执行，并要求确认实际开始训练后结束本轮对话。当前status=running，C_lin17已完成22/600次真实AdamW更新，C_ring17为0/600（待串行执行），推理0/40；日志已有有限loss及参数实际变化。这是启动快照，不是两组完成或效果验证。

固定run：`/mnt/windowsE/chuanjun/building_wan/outputs/vace/complex12_orbit17_pair/run_20261027_200842`。专用源码与说明：[Orbit17实验](experiments/vace/complex12_orbit17_pair/README.md)；[结果导航](runs/vace/complex12_orbit17_pair/run_20261027_200842/00_看结果/README_从这里开始.md)。tmux=`complex12_rev1:orbit17_pair`（%3），runner PID 2469437，GDB worker PID 2469491；源码提交`1a82bd5`。

这轮比较普通C的线性17帧窗和跨079→000的循环窗；每组600更新，300/600分预算配对，Rev1训练、Hard只评测。自动计算与交付计划为40条81帧/3240原PNG、48视频，完成后等待后续视觉复核及报告。所有旧实验历史继续保留。


## 2026-10-29：Orbit17配对实验复核与最终报告完成

计算于2026-10-27T23:41:29+09:00结束，用户随后通知复核/报告收尾；10月28日至29日完成本次复核。实际run为`outputs/vace/complex12_orbit17_pair/run_20261027_200842`。两组各600真实AdamW更新、40条81帧/3240原PNG、48视频、7固定问题图和4张最终七行探针总览齐全；另保留4张早期探针图与1张覆盖图。45个队列worker均单次启动、EXIT 0；线性300→600为计划内完整optimizer/RNG恢复，循环连续0→600，没有失败后回放或新增GPU任务。

[详细便携报告](docs/reports/20261029_Complex12_Orbit17_线性与循环窗口配对实验报告.md)；[直接看结果](runs/vace/complex12_orbit17_pair/run_20261027_200842/00_看结果/README_从这里开始.md)。报告直接列出方案、执行、四组与逐栋指标、300/600配对和固定问题帧。主要结论：循环通常降低缺口像素误差，但未稳定改善闭环；Hard CS12显著改善（两组600都有收益），CS10关键连接仍错。Rev1均值改善但ring仍有4栋MAE退步。历史正文和前轮C_mix失败结论保留。

下一步仅建议第二训练随机序列的600更新线性/循环配对复验，检验像素收益与首尾代价是否可重复；尚未执行或排队。Hard未训练建筑仅CS12，是开发验证，不能夸大泛化。旧run、权重、原始数据/预测和已有报告保持不变；本次收尾不自动开启任何训练、推理或新模块。


## 2026-11-09：0号建筑点云原版VACE基线完成与详细报告

[详细实验报告](docs/reports/20261109_0号建筑点云_Wan21_VACE原版基线_实验报告.md)已统一归档到[upload报告目录](docs/reports/README.md)。本轮在A6000上只执行一次原版Wan2.1-VACE-1.3B masked video editing，无LoRA/训练；81帧832×480/16FPS、30步、CFG5、seed20261018，正常退出0，总耗时339.223秒。原始81PNG、raw_vace.mp4、三栏对比视频与五张关键帧已保存于`outputs/pointcloud_vace/0_v2_base/run_20261109_021750`。

生成墙面呈密集规则点阵、暗底和面片感，尚未匹配周围稀疏观测点；已知点有重绘。输入首尾相同，生成白区首尾MAE75.957650/255，未获得一致闭环。全部81帧建筑区域静态复核及两视频完整解码已完成，未做实时播放或三维验证。用户再次要求以后每组实验完成/失败收尾主动在upload生成详细报告、同步长期MD；原历史正文和旧run保留。


## 2026-11-09：0号点云V3三墙对照授权启动

[V3实验入口](experiments/pointcloud_vace/0_v3_base/README.md)。本组仅一次原版VACE推理，沿用V2实际配置；输入保留A/B选区并仅在C墙增加白区与灰填充，81帧832×480/16FPS。当前已完成CPU准备，正式派发与第1步证据看新run的launch.json和sampling_started.json；确认第1步后立即结束本轮会话，不等待结果或预写效果。结果在outputs/pointcloud_vace/0_v3_base/run_20261109_175027，后续报告统一在upload补齐，V2及历史正文保留。


## 2026-11-09：0号点云V3三墙对照完成报告

[详细报告](docs/reports/20261109_0号建筑点云_V3三墙对照_Wan21_VACE原版_实验报告.md)已归档至[upload索引](docs/reports/README.md)。固定run`outputs/pointcloud_vace/0_v3_base/run_20261109_175027`完成单次原版Wan2.1-VACE-1.3B推理，无LoRA/训练；81帧832×480/16FPS、30步、CFG5、seed20261018，正常退出0，334.8306秒。81原PNG、两视频、五关键帧齐全。

新增C墙和原A/B均仍有暗底点阵面片，未达到自然稀疏观测点外观；旧选区输出纹理也发生变化。相同输入000/080的V3三墙白区首尾MAE46.411138/255，C48.216107，未获得稳定闭环。两版162原PNG与V3两视频重新解码、全部V3建筑区域静态复核完成，未实时播放或三维验证。本轮不新跑GPU，历史正文和旧V2结果保留。


## 2026-11-10：天然残缺点云 D 组结构 Adapter

[实验入口](experiments/pointcloud_vace/adapter_d/README.md)。用户仅授权八视角Adapter＋VACE注意力LoRA的D组微调，原版VACE冻结，3,000次更新，832×480连续17帧，首步成功即交接。run为outputs/pointcloud_vace/adapter_d/run_20261110_050724，首步/完成以run真实记录为准。15,881份实测点云及配对mesh已按任务单解压并删除经验证的源ZIP；mesh仅用于弱监督，未知缺口不计损失。八栋评测、其他对照及upload完成报告待后续用户通知，不能自动启动。


## 2026-11-10：D组八视角Adapter训练阶段完成

唯一run `outputs/pointcloud_vace/adapter_d/run_20261110_050724` 已完成3000次更新，2026-11-10 13:04:49（UTC+09）退出0；Adapter/LoRA最终权重及完整恢复点通过CPU读回核查。[训练阶段报告](docs/reports/20261110_点云D组_八视角结构Adapter微调_训练阶段实验报告.md)已归档。有效弱区仅162/3000批（5.4%），视频效果尚待验收；八栋推理、其他对照及evaluate.py未启动。状态查询不能重跑成功训练，旧启动记录保留。


## 2026-11-10：D组八栋开发建筑视频验收启动

[八栋评测入口](experiments/pointcloud_vace/adapter_d_eval/README.md)。用户授权D-3000最终增量的8次81帧推理，run为outputs/pointcloud_vace/adapter_d_eval/run_20261110_150749；实际首步看sampling_started.json。沿用832×480/30步/CFG5/seed20261018，原相机与输入，结构分支剔除隐藏实测点。后台自动保存原始PNG/视频、对比与evaluate.py指标；首步即交接，完整效果与报告留后续复核。无新训练或A/B/C组预算。


## 2026-11-10：D组八栋视频与自动指标生成完成

固定run `outputs/pointcloud_vace/adapter_d_eval/run_20261110_150749` 已完成8条81帧/648原PNG、8原视频＋8对比视频及全部指标，2026-11-10 16:02:08（UTC+09）退出0，耗时47分20秒。[生成完成报告](docs/reports/20261110_点云D组_八栋81帧推理与自动指标_实验报告.md)已归档。16条视频及696张PNG重新完整解码通过；人工视觉复核待进行，自动指标存在高参考背景误填与首尾差异疑点。以status/exit判断完成，不把progress旧running字段当重跑依据；本次没有新GPU任务。


## 2026-11-11：三栋固定三维补点对照完成（11月10日实验）

[实验入口](experiments/pointcloud_vace/fixed_points_three/README.md)；[详细报告](docs/reports/20261110_三栋固定三维补点_与D3000对照_实验报告.md)；[三条四栏视频](runs/pointcloud_vace/fixed_points_three/交付_20261110_234704/)。01=eave_3230、04=strip_5016、07=wall_10416，复用D-3000现有输出，CPU生成固定三维点并按原轨迹渲染各81帧，新训练/新Wan推理均为0。

三栋全部候选冻结后才读取参考RGB/隐藏坐标评分。候选/保留分别99/43、20/6、0/0；三栋000/080无损帧一致、观测XYZ/RGB不改。04背景误填29.865%→0.239%，但前景漏补41.615%→100%；全候选0.3米仅覆盖10/42点，候选位置/条带覆盖是首要瓶颈，筛选和浅色参考也有问题。07通过拒绝新增避免黑块，不是天然缺口恢复。9视频/508PNG完整读回、全部243帧静态联系图及原像素局部复核完成，未实时播放；500步模块等待用户看完后另行安排。历史正文保留。


## 2026-11-11：交付目录精简为视频和报告

按用户要求，三栋结果统一放在[简洁交付文件夹](runs/pointcloud_vace/fixed_points_three/交付_20261110_234704)，只有01/04/07三条四栏视频和一份实验报告。中间文件收进内部归档，旧链接继续有效；以后默认也只交付成品视频和报告。


## 2026-11-11：五组点云实验中间文件已实际删除

按用户追加要求，V2/V3、D训练、D八栋推理和本轮三栋的中间文件均已删除，不再保留.archive或旧三栋run入口。保留23条视频、五组报告及D最终Adapter/LoRA权重；当前三栋仍只看[三视频一报告](runs/pointcloud_vace/fixed_points_three/交付_20261110_234704)。各报告新增清理说明，历史正文中的日志/帧/配置等路径不再可用；没有重跑实验。


## 2026-11-11：三栋视频改为上二下三的五栏对照

01/04/07三条[最终视频](runs/pointcloud_vace/fixed_points_three/交付_20261110_234704)已替换为五栏版式。上排居中为Origin原始点云、未填灰的残缺点云；下排为灰填VACE输入、D-3000输出、固定三维补点。原四栏中的实测参考就是原始点云，已改标Origin；新增的独立画面来自reference/damaged.mp4，用于呈现剔点后未填灰的输入。各81帧/16 FPS，每栏832×480；目录仍恰好三视频与实验报告.md。仅CPU媒体拼版，原实验数值和结论不变；[同一份报告](docs/reports/20261110_三栋固定三维补点_与D3000对照_实验报告.md)开头已更新当前路径。


## 2026-11-12：五栏视频点数与mesh使用说明

三栋五栏视频已在原交付目录更新点数双行标题：01固定739＝696＋43，04固定4603＝4597＋6，07固定823＝823＋0；Origin为739/4639/823点。D输出只有视频，三维点数标为不适用。下排分别是灰填编辑占位、D视频预测、固定点云渲染；D训练用过mesh弱监督，推理不读mesh。仍只保留三条视频和原报告，原实验结论不变。


## 2026-11-12：单张参考图V2循环17帧对照启动

用户授权并要求首条正式带参考推理启动即交接。[实验入口](experiments/pointcloud_vace/reference_guidance_eval/README.md)，run=`outputs/pointcloud_vace/reference_guidance_eval/run_20261112_025414`；wall_13697、78/79/000–014，中心006，A无参考/B残缺参考/C补全草稿参考，各seed20261018/20261019，共6条17帧，原D-3000权重，无训练。B首步于2026-11-12T02:55:30.865386+09:00完成，原生参考条件与Adapter/CFG布局已共同通过实际采样。后台自动保存视频与简单对照；完整视觉复核和upload报告待用户后续通知。旧结果保持原样，历史正文继续保留。


## 2026-11-12：单张参考图V2生成阶段已完成

`outputs/pointcloud_vace/reference_guidance_eval/run_20261112_025414`已于03:01:57（UTC+09）正常退出0，397.451秒完成六条17帧A/B/C配对推理，另有一条对比视频和五张关键帧；新训练0，状态complete_awaiting_visual_review。用户本次只要求查看进度，视觉复核和正式报告仍等待后续通知；原启动快照保留，不重跑成功任务。


## 2026-11-12：单张参考图V2交付精简

用户要求按既有MD规则精简，`outputs/pointcloud_vace/reference_guidance_eval/run_20261112_025414`已实际删除参考图、关键帧、缓存、配置、日志、指标与状态等中间文件，无隐藏归档。现只留`00_对比视频.mp4`、六条`A/B/C_seed_<seed>.mp4`和`report.md`；视频原样保留，无重编码或GPU重跑。当前完成状态和参数读report.md，旧status命令/分组路径属于清理前历史。说明已同步upload，标注视觉待复核，完整效果分析留待用户通知。


## 2026-11-13：全部OBJ完整几何GT离线采样已启动

用户授权仅制作完整几何GT，输入data/pointcloud_vace/sample-data-organized/mesh全部15,890个OBJ，输出data/pointcloud_vace/mesh_gt_pointcloud同名二进制PLY；50,000面积均匀候选→官方PyTorch3D CUDA FPS16,384，XYZ double/法向float，局部float32仅用于GPU选索引。作者仓库已下载且未实例化有删除行为的CustomDataset。合成网格完整调用已通过，独立tmux mesh_gt_20261113_022544、PID1768992运行；启动快照成功77/15,890、失败0，不等待结束，不自动验证/训练。代码见experiments/pointcloud_vace/mesh_gt_sampling，日志/依赖/编译临时物在数据盘mesh_gt_runtime；本轮日志和缓存是用户明确要求的运行材料，不能套用旧视频组清理范围删除运行中作业或GT。


## 2026-11-13：全部几何GT生成完成，按用户要求删除过程材料

全量生成已于2026-11-13T05:00:16.607566+09:00结束，实际耗时9,271.255秒；清理前summary为complete，日志BATCH_FINISHED记录成功15,890、跳过0、失败0，原PID1768992已结束。最终目录`/mnt/windowsE/chuanjun/building_wan/data/pointcloud_vace/mesh_gt_pointcloud/`实有15,890个同编号PLY，每栋16,384点，XYZ double/法向float，约8.73GiB；目录没有其他产物。只核对完成状态与数量，未做逐栋质量验收或新训练/推理。

用户本次明确要求删除中间结果，已实际删除整个mesh_gt_runtime及4,498个文件（74,406,620字节），包括日志/状态/启动记录、依赖安装副本、编译产物和缓存；仅用于查看日志的tmux已关闭，没有隐藏备份。项目及第三方源码、原始数据、最终PLY和其他实验保留。旧runtime路径和启动快照继续作为历史，不能因日志缺失重跑；未来如明确重用采样器须先重建运行依赖。[完成与清理报告](docs/reports/20261113_全部OBJ完整几何GT点云_生成与清理报告.md)保留参数和真实计数，点云目录只留GT。


## 2026-11-14：上传stable版GT配对审查与坐标说明

当前GT实际位于`/mnt/windowsE/chuanjun/building_wan/data/pointcloud_vace/mesh_gt_pointcloud_stable/`：15,890个PLY及coordinate_offsets.csv；旧mesh_gt_pointcloud目录/下载ZIP当前不存在。全部GT已完整读取，每栋16,384点，格式、长度、有限值、法向和偏移表检查问题0；GT与15,890个OBJ编号完全相同。15,881份残缺实测点云（13,841 PLY/2,040 XYZ）按编号全部有唯一GT，另外9个GT无残缺文件：15896/15901/15902/15903/15908/15914/15915/15987/16109，与原始数量相符。

该上传版GT已平移到局部坐标，原始残缺点云/OBJ仍是世界坐标。使用时GT_world=GT_local+offset，或Damaged_local=Damaged_world-offset，同栋用coordinate_offsets.csv同一偏移；该CSV是必要元数据，不能当中间文件删除。全部GT加回偏移后处于同编号OBJ边界；0/10416/13697三栋全部GT点贴合各自mesh，残缺到GT中位距离约0.0873/0.0505/0.0817米。建筑级配对成立，点数/点序不同，未逐栋检查所有表面质量；不能直接混用局部GT与世界坐标残缺。仅只读审查，无数据修改或新GPU任务；[原报告已追加本次审查](docs/reports/20261113_全部OBJ完整几何GT点云_生成与清理报告.md)。


## 2026-11-15 项目全景与代码结构报告

新增[供其他AI分析的详细报告](docs/reports/20261115_建筑与点云补全_项目全景代码结构与当前困难报告.md)，汇总T2V、BuildingFiller VACE各组、点云D、固定三维补点、单参考图及最新完整几何GT，并说明数据、代码调用关系、困难和待判断的路线。当前D输出RGB视频，尚无可靠的端到端三维点云补全；新stable GT未接入正式训练。

本次目录核查确认15,881份实测残缺、15,890个OBJ和15,890份stable GT及偏移CSV仍在，D最终两份权重哈希一致；点云六组现存30视频、6份run报告和两份增量。旧微调任务/划分/case/evaluate.py、0_v2/0_v3输入及V3 config当前缺失，不能按旧命令直接重现。只更新文档，未训练、推理、重建数据或删除成果；原历史正文保留。


## 2026-11-18　GT 视频 V2 全训练划分

新上传的配对视频已接入八视角 Adapter 和 VACE LoRA 微调。10,747 栋训练建筑各取三个不同的 17 帧窗口，当前在 RTX A6000 上制作整帧缓存。数据、参数、进度和恢复入口见[实验说明](experiments/pointcloud_vace/adapter_gt_v2/README.md)。


## 2026-11-19　GT 视频 V2 训练计算候选通过配对核对

GT 视频 V2 三轮微调正在正式训练。在同一 A6000 上做了两组正常速度对照与一组严格参数更新核对，已从第 3,073 步切换到通过核对的新训练路径。 [阶段报告](docs/reports/20261119_GT视频V2_A6000训练计算提速对照_阶段报告.md)。


## 2026-11-19　GT 视频 V2 三轮训练完成

GT 视频 V2 三轮微调于北京时间 21:46:36 正常退出。10,747 栋训练建筑各取三个不同窗口，完成 32,241 次更新。最终 Adapter 与 LoRA 已配套交付，视频效果待单独验证。 [交付目录](runs/pointcloud_vace/adapter_gt_v2/run_20261117_225803/交付_训练完成/) · [训练完成报告](docs/reports/20261119_GT视频V2_三轮全量微调_训练完成报告.md)


## 2026-11-20　GT 视频 V2 八栋验证成片

8 栋留出建筑的三栏环绕验证已完成。每栋 81 帧，成品合计 8 条 MP4。 [验证视频](runs/pointcloud_vace/adapter_gt_v2/run_20261117_225803/验证视频_八栋_20261119/) · [验证报告](docs/reports/20261120_GT视频V2_八栋留出验证视频_实验报告.md)。


## 2026-11-20　GT 视频 V2 开源推理内核实测

GT 视频 V2 的 A6000 验证新增归一化优化。同一建筑完整 81 帧与已发布预测的 RGB 值全部一致。 [开源内核对照报告](docs/reports/20261120_GT视频V2_A6000开源推理内核对照_实验报告.md)。


## 2026-11-20　GT 视频 V2 播放偏色修复与交付清理

八栋成片已修复常见播放器中的粉绿色偏；本组只留八条视频、两份训练权重和一份报告。 [2825 对照视频](runs/pointcloud_vace/adapter_gt_v2/run_20261117_225803/验证视频_八栋_20261119/02_ID2825.mp4) · [交付报告](runs/pointcloud_vace/adapter_gt_v2/run_20261117_225803/实验报告.md)


## 2026-11-20　GT 视频 V2 独立预测视频

八栋验证各补充一条只显示模型预测的 MP4。 [独立 Prediction 视频](runs/pointcloud_vace/adapter_gt_v2/run_20261117_225803/Prediction_八栋/)

## 2026-11-20　GT V2 三维框架与点分布

联合训练入口已准备，采用每栋共享的三维框架、面内固定点分布和 VACE 原生 RGB 监督。按手动占卡流程执行全训练集三轮，保留第五轮续训入口。 [操作说明](experiments/pointcloud_vace/adapter_gt_v2_structure/README.md)

## 2026-11-20　V2 屋脊与点纹正式续训

新 run 已在 A6000 完成首个正式更新。原三轮 V2 Adapter 与 LoRA 继续训练三轮，使用 GT mesh 结构区域和原稀疏点 GT 视频监督。后台完成训练后自动生成原八栋的 81 帧预测、三栏对比和逐栋报告。 [训练入口及操作说明](experiments/pointcloud_vace/adapter_gt_v2/README.md)

## 2026-11-21　V2 点纹续训交付

三轮 32,241 次更新和原八栋验证已经完成。色偏及同机位首尾变化减轻，深色点芯和可辨屋脊长度均退步。当前交付仅留 8 条预测、8 条三栏对比、两份最终权重和一份实验报告。 [三栏对比](runs/pointcloud_vace/adapter_gt_v2_rgb/run_20261120_041625/三栏对比/) · [实验报告](docs/reports/20261120_GT视频V2_RGB辅助_041625_实验报告.md)


## 2026-11-30　天然建筑深度 VACE 三栋验收与全量训练

独立 run 为 `outputs/pointcloud_vace/mesh_depth_full/run_20261130_020852`。三栋 358/3538/1796 的直接与 VAE 成网共六项全部通过且验收进程退出 0，队列才从原版 Wan2.1-VACE-1.3B 启动新 LoRA。正式两轮均全覆盖 10,747 栋，最多按冻结的 96 栋对照决定第三轮。 这是启动时快照。真实 VAE 三栋最终验收、正式更新及模型效果以 run 的后续记录为准。 [方法与进度](experiments/pointcloud_vace/mesh_depth_full/README.md)


## 2026-11-30　三栋成网验收结束

同一 run 已于上海 02:09:23 按阈值停止。三栋 GT 深度直接成网全部通过，三栋 Wan VAE 往返未达标。358、3538、1796 的最差主要墙覆盖分别为 85.49%、77.99%、44.14%，门限 90%。1796 的超距预测竖墙占 14.67%，门限 5%；正式训练 0 次更新。 [阶段报告](docs/reports/20261130_天然建筑网格_VACE三栋成网验收_实验报告.md)


## 2026-11-30　天然网格 VACE 全量训练

358、3538、1796 经两周期相位深度编码、原生 Wan VAE 和局部平面成网，在同一原门槛下的最差墙覆盖分别为 99.41%、98.70%、91.23%。1796 的假墙面积比例为 1.06%。正式 run 为 `outputs/pointcloud_vace/mesh_depth_repair/run_20261130_024021`。 [三栋诊断、正式验收和训练启动](docs/reports/20261130_天然建筑网格_VAE深度与前景拆分_修复验收和全量训练启动.md)


## 2026-11-30　第一轮完整训练已结束，轮末验证在第七栋中断

上海 12:06:48 已完成第一轮第 2,687 次正式更新，10,747 个训练 ID 各访问一次。轮末固定 96 栋验证已有 6 栋保存网格并完成评分。第 7 栋（219 号）已保存采样潜变量和相机参数，尚无最终网格或评分。12:11:07 验证进程以 −11（SIGSEGV）退出，队列停止，第二轮尚未开始。 本组以天然残缺实测 XYZ 点云构造观测深度，完整 OBJ 提供配对监督，VACE 预测多视角深度与前景，TSDF 融合及平面调整后产出世界坐标三角网格。 [同一实验的阶段报告](docs/reports/20261130_天然建筑网格_VAE深度与前景拆分_修复验收和全量训练启动.md)


## 2026-11-30　第一轮验证从 219 号恢复

上海 16:37:24，原 run 重新进入第 2,687 步的 96 栋验证。219 号复用原采样并完成评分（204,848 个三角面）；恢复后首个新建筑 257 号也已生成有效结果。16:38:25 按指标文件核查已完成 8/96 栋正确条件。前一轮 10,747 栋训练和原有验证结果均已复用。 [同一实验的恢复记录](docs/reports/20261130_天然建筑网格_VAE深度与前景拆分_修复验收和全量训练启动.md)


## 2026-11-30　第一轮 96 栋验证完成，第二轮开始更新

同一实验已完成第一轮全部 104 次验证，第二轮于上海 17:34:42 完成首次更新。 [本组阶段报告](docs/reports/20261130_天然建筑网格_VAE深度与前景拆分_修复验收和全量训练启动.md)

## 2026-12-07　20 栋密集墙面 Mesh 的线性与循环 LoRA 对照

20 条残缺 Mesh 视频已配齐逐帧二值掩码，选用两份 Orbit17 的 step600 LoRA，在 tmux 中后台运行。交付按栋生成三栏视频，并附一份实验报告。 [实验入口](experiments/pointcloud_vace/dense_mesh_lora_pair/README.md) · [交付目录](runs/pointcloud_vace/dense_mesh_lora_pair/run_20261207_044010/)


## 2026-12-07　20 栋 Mesh 配对推理与成片完成

20 栋的两版 VACE 补全共 40 次推理和 20 条三栏成片已完成。 [交付目录](runs/pointcloud_vace/dense_mesh_lora_pair/run_20261207_044010/) · [正式报告](docs/reports/20261207_044010_20栋Mesh_线性与循环LoRA_实验报告.md)


## 2026-12-14　MeasDiff3D-A 881 单栋训练与推理完成，成网失败

881 的 200 步训练和 16 步采样已完成，两条深度视频和点云已保存。06 未能从多视角深度提取网格，返回包只含部分结果。 [实验入口](experiments/pointcloud_vace/measdiff3d_a_881/README.md) · [阶段报告](docs/reports/20261214_MeasDiff3D_A_881_单栋训练推理与成网失败_实验报告.md)

## 2026-12-14　881 墙面缺失复核

881 的正式深度视频几乎只显示坡屋顶，未补出连续墙面。详见[同视角复核](docs/reports/20261214_MeasDiff3D_A_881_单栋训练推理与成网失败_实验报告.md)和服务器上的[五栏对照视频](runs/pointcloud_vace/measdiff3d_a_881/review_20261214_1541/881_depth_comparison.mp4)。

## 2026-12-14　MeasDiff3D-A1 881 正式训练启动

[A1 单栋实验](experiments/pointcloud_vace/measdiff3d_a1_881/README.md)已在 RTX A6000 上完成真实预检并开始训练。东京时间 18:52:58 核实 7/400 步。100 步仅作预览，最终生成与几何结果待核实。

## 2026-12-14　MeasDiff3D-A1 881 归档与网格复核

[A1 单栋实验](experiments/pointcloud_vace/measdiff3d_a1_881/README.md)已完成 400 步并生成网格，回传校验通过。实测引导网格仍有明显墙体空缺。[完整报告](docs/reports/20261214_MeasDiff3D_A1_881_单栋端到端补全_实验报告.md)

</details>

## 2026-12-14　目录整理与交接

项目改为实验室主机直连。上传、结果和正式报告分别从 [upload](upload/)、[outputs](outputs/) 和[报告库](docs/reports/README.md)进入。

## 2026-12-15　研究入口与分支

服务器研究入口统一为 `MeasDiff3D_Research/`。[实验索引](experiments/README.md)按研究分支列出 881 两轮结果。
