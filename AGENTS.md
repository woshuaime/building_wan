# 项目工作规则

**2026-12-14 生效。** 用户已改用实验室主机 SSH 直连服务器。以下目录、交付与文档职责取代旧文中同主题的指令。其他研究约束、历史记录、CPU 检查和 Git 规则继续有效。

- **研究总入口为 [MeasDiff3D_Research](MeasDiff3D_Research/README.md)。** A 是直接几何生成分支，初版 A 和 A1 是该分支的实验版本。沿用各自运行身份。
- **上传只查根目录 `upload/`。** 实验室主机发来的文件一律从这里按准确文件名递归定位，有哈希则核验，保留原始包。不得另建实验专用上传根目录，不把报告和结果写入收件目录。
- **`outputs/` 只放正式成品。** 使用 `outputs/<研究方向>/<实验名>/`，名称简短，不附时间戳、哈希或任务号。每组一份 `实验报告.md` 和选定视频、对照图、点云或网格，使用实体文件。未生成的成果如实注明。用户自行下载，默认不增加回传包或发送文件。
- 每组独立源码放 `experiments/`，实跑目录用 `runs/`，日志、缓存和权重分别用 `logs/`、`cache/`、`checkpoints/`。已部署的 A 和 A1 保持各自包内结构。按[目录约定](docs/PROJECT_STRUCTURE.md)和[实验模板](experiments/_template/README.md)执行，冻结配置验签后只在内存解析迁移路径。
- 每组收尾都写[正式报告](docs/reports/README.md)，包括部分失败和待复核结果。按[文档分工](docs/DOCUMENTATION_INDEX.md)维护根目录六份 Markdown。原有历史、失败和更正留在原文件，顶部保持短小，新增记录按日期追加，细节用链接引用。
- 实际 GPU 任务沿用先授权、再核实、记录和 Git 同步的规则。终端显示进度。无授权不启动、补跑、扩预算或改阈值。缺少已清理的产物不能作为重跑依据。清理仅限已确认范围，保护原始数据、模型、关键权重、仍被读取的预测及未复核材料。
- 修改前读取本文件、[当前状态](PROJECT_CONTEXT.md)、[台账](EXPERIMENTS.md)、[操作手册](TRAINING.md)和[实验索引](experiments/README.md)，检查工作区和实际进程。提交只含本次变更，忽略私有收件、运行文件与独立 Git 工作区。

> 2026-12-14 更新，时间采用东京时间。下方折叠区保留历次原文。旧的 `outputs/<任务>/<run>` 现从 `runs/` 进入，原 `upload/` 报告转到 `docs/reports/`。历史命令、状态与进程号仅对应记录当时。

<details>
<summary>展开历次记录与原始正文</summary>

# Project Rules

更新：2026-10-23（UTC+09:00）。当前事实见 [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md)，文档清单见 [docs/DOCUMENTATION_INDEX.md](docs/DOCUMENTATION_INDEX.md)。以下工作规则继续有效；历史实验参数仅适用于其对应run。

## 1. 项目范围

当前项目研究BuildingFiller残缺建筑序列的VACE条件补全。八例基线、CPU缺口回贴、P04/P06两例17帧LoRA及八例81帧扩展评估均已完成；最新Complex12 Rev1也已完成C/U/S各300更新及五方法60条81帧轨迹。接手先从experiments/README.md查看现有run和成果，不自动另起GPU任务。

历史Wan2.1-T2V-1.3B LoRA用于灰色建筑外观、环绕视角和视频时序学习；单轨统一prompt、逐栋prompt和Cap3D的划分及缓存规则仍适用于各自历史实验，不能混入VACE条件补全实验。

目录职责：

- experiments：每个研究想法独立目录，放专用代码、配置入口、结果链接和说明；新运行按docs/PROJECT_STRUCTURE.md组织。
- code/Python_3D_Scanner：数据划分、缓存、训练入口和验证入口。
- code/DiffSynth-Studio：第三方训练与推理引擎。项目层能解决的问题不要直接改第三方核心。
- scripts：已有公共适配器、兼容启动入口、训练/验证工具和CPU回归。Complex12专用源码位于experiments/vace/complex12_rev1/scripts。
- configs：固定的数据划分和实验配置。

## 2. 当前服务器环境

当前 A6000 服务器项目根目录：

    /mnt/windowsE/chuanjun/building_wan

当前使用的 Conda 环境和 Python：

    /home/shi/miniconda3/envs/scj
    /home/shi/miniconda3/envs/scj/bin/python

已确认的运行条件：

- GPU：1张NVIDIA RTX A6000，标称48GB；历史监控显示约47.99GiB总显存，实际空闲量以运行时查询为准。
- PyTorch：2.11.0+cu128。
- 训练使用单进程、单卡，不使用 DDP。
- A6000 训练脚本通过 WAN_PYTHON 覆盖 Python 路径；在服务器上应显式指定 scj，再执行脚本。

A100 的 mv2v 环境和 /home/share/CHUANJUN/building_wan 路径只属于历史实验，不能当作当前 A6000 实验的默认路径。

## 3. 当前VACE实验与历史T2V配置

已完成的两例VACE smoke配置是 `configs/vace_roof_smoke_v1.json`，详细说明见 `docs/VACE_P04_P06_LORA_SMOKE.md`。以下预算只属于该历史实验；Complex12使用自己run中的冻结配置，不能混用：

- 仅P04/source1227和P06/source1848，各固定B000–B016，512×512，GT/Damaged/Exact同帧；B080不参与选窗。
- GT用于官方FlowMatch训练监督；Damaged填灰127与二值ModelMask用于VACE条件。推理不读取GT，不使用GT首尾帧或视频初始化。
- 新建vace分支LoRA，rank=alpha=16，目标q/k/v/o/ffn.0/ffn.2；只优化A/B参数，冻结DiT仍保留反向传播。
- 恒定5e-5 AdamW、wd0、batch/accum1、clip1、workers0、checkpointing、seed20261018；300次实际更新，两例交替各150，仅保存100/300。BF16骨干/autocast和FP32 LoRA参数。
- 顺序为两例17帧Base、300更新训练、两例LoRA-100、两例LoRA-300、CPU制图；最多6次17帧推理，各阶段fresh进程，LoRA只加载到vace、倍率1，不累加融合。
- 原test/composite_check及数据、模型保持只读；输出在独立 `outputs/vace/lora_roof_smoke/run_<时间>/`，只保存指定权重、配置、loss与两例各四项可视化。
- `run_vace_roof_smoke.sh` 无参数或 `--dry-run` 只做CPU准备；用户执行 `--run` 或 `--tmux` 才启动GPU。首轮已有完整结果，不得将启动命令当作日常状态查询或自动再跑一轮。
- OOM、非有限值、断梯度或进程异常立即停止，不自动扩预算、降规格、重试、续训或重跑81帧。此LoRA学过P04/P06，不能冒充无泄漏初始化或泛化实验。

历史 `building_wan_a6000_single_orbit` 使用：

- data/single_orbit_videos
- configs/single_orbit_same_prompt_v1
- 训练 1992、验证 234、测试 118
- 384×384、81 帧
- 原训练物理 batch 2、梯度累积 2；当前脚本和续训默认 batch 1、累积 4，有效 batch 均为 4
- LoRA rank 16、学习率 2e-5、8 epochs
- dataset_num_workers=0
- 共享文本 context 的 compact-sft-shared-context-bf16-v2 缓存；格式名不保证 latent 的落盘 dtype，训练时转为 BF16

该历史T2V实验所有视频使用同一条prompt，因此可以共用一份文本context。以后使用逐栋prompt时必须重新设计并生成缓存；当前VACE任务不使用这份旧T2V缓存。

## 4. 文件和数据规则

- data/、models/、cache/、已有 checkpoints/ 和 outputs/ 默认只读，不擅自删除。
- 新实验必须使用独立输出目录，不能覆盖历史权重。
- 新想法先建experiments/<任务>/<想法>/，新产物放outputs/<任务>/<想法>/<run>/。已有大型结果不为整理而搬动；runs链接只导航，不复制成果。正式源码不再放进outputs。
- 训练崩溃后先保留旧输出，再把续训结果写到独立目录。
- .safetensors LoRA文件不能用--resume_from_checkpoint当作完整训练状态；历史T2V入口的增量续训使用--lora_checkpoint。当前VACE smoke入口没有完整状态resume，不将旧T2V参数套用到本轮。
- 同一缓存目录或输出目录不能被两个进程同时写入。
- 不把 Cap3D prompt、测试集或验证集混入本轮训练。

## 5. 训练和故障处理规则

- 未经用户明确要求，不执行 sbatch、不启动正式训练、不启动验证推理。
- A6000 原训练曾因 free(): invalid next size (normal) 在约 2742 个 batch 处退出；worker 0 下仍复现过原生崩溃，根因未确认，不能声称已修复。
- 续训脚本是 scripts/resume_wan81_a6000.sh，默认读取平铺目录内的 step-2400.safetensors，输出到独立的 checkpoints/building_wan_a6000_single_orbit_resumed_<时间>。可用 --dry-run 只读检查；不得把它当作自动下一步。
- 最高 checkpoint、日志 step 和 optimizer update 不是同一概念。当前 logger step 每个物理 batch 加一，续训必须从来源参数换算样本预算，不恢复 optimizer/RNG/shuffle。
- 历史T2V训练完成证据待核实，29个固定条件验证视频已经生成，见PROJECT_CONTEXT.md；不要凭旧交接自动补训或重新推理。该说明不覆盖当前VACE run的真实更新与完成状态。
- 续训前必须确认没有旧训练进程；推荐在 tmux 中运行，断开 SSH 后任务仍可继续。
- 黄色警告、NVML 提示和低 GPU 利用率不能直接当成训练失败；以 Python traceback、进程状态和输出文件为准。
- GPU计算利用率与显存占用比例分开解释；显存约8GiB不表示没有GPU训练。文档记录运行状态时附核查时刻，区分CPU测试、更新已发生、进程正常退出和视觉效果确认。

## 6. 修改和验证

修改前：

1. 读取本文件、PROJECT_CONTEXT.md、TRAINING.md 和 EXPERIMENTS.md。
2. 检查 git status、当前分支和最近提交。
3. 核对实际服务器路径、Python 路径、缓存数量和输出目录。

修改后至少执行：

    git diff --check
    bash -n scripts/train_wan81_a6000.sh scripts/resume_wan81_a6000.sh
    /home/shi/miniconda3/envs/scj/bin/python -m py_compile code/Python_3D_Scanner/training/wan_train_entry.py scripts/validate_wan81_a6000.py
    /home/shi/miniconda3/envs/scj/bin/python -m unittest discover -s scripts/tests -v
    git status --short

不得声称执行了没有执行的训练、验证或服务器命令。

GPU任务运行时，CPU回归可显式设置 `CUDA_VISIBLE_DEVICES=''`，不启动额外CUDA计算；不要为文档维护中断、重启或修改正在运行的训练配置。

## 7. Git 和交接

本地仓库是 D:\building_wan，远程仓库是 git@github.com:woshuaime/building_wan.git。提交文档或代码后，先检查 diff，再推送 main，最后在服务器执行 git pull --ff-only origin main。不要用强制推送覆盖他人的提交。

用户于2026-10-20设定持续工作要求：**每次用户实际启动GPU训练或推理后，都主动更新项目文档并进行Git记录，不必再次等待用户提醒或另问是否提交。**

- 每次后续接手、阶段结束或失败时，先核对实际run、进程/终端、配置、更新数、退出码和已有成果。运行中写带时刻的快照，结束后更新为真实成功/失败，不把保存权重或loss下降单独当作成功。
- 同步PROJECT_CONTEXT.md、EXPERIMENTS.md、TRAINING.md和SESSION_HANDOFF.md；必要时更新README与专项说明，记录参数、数据身份/帧号、权重和结果路径、耗时/显存、效果及未验证事项。
- 完成相关检查后，审查差异，只提交本轮相关代码、配置和文档，再按既有main流程推送origin；不得把不相关未提交工作一并打包。核实GitHub账号、远程和提交结果，不强推。
- 模型、LoRA权重、原始数据、视频/图片成果、临时文件、日志和环境安装产物默认不入Git；在文档中记录实际保存位置。该持续授权不等于允许自动启动新GPU任务、追加训练预算或修改冻结参数。

重要工作完成后同步更新：

- PROJECT_CONTEXT.md：当前真实状态和下一步。
- EXPERIMENTS.md：实验台账。
- TRAINING.md：可执行命令和排错方法。
- SESSION_HANDOFF.md：下一次会话需要知道的事实。

chuanjun.code-workspace 只描述本地 Windows 工作区，不写服务器 Linux 绝对路径；除非本地目录结构发生变化，否则保持不动。

根目录 PROJECT_CONTEXT.md / TRAINING.md / EXPERIMENTS.md / SESSION_HANDOFF.md 是长期累计文档，必须在原文件内保留历史正文并追加最新进展。docs/ 原迁移记录也已恢复原文及后续更新；归档和 .pre_git_sync_20260924/ 作为额外备份。扫描器 src/ 当前缺失，不能把历史 GUI 操作描述当作已验证能力。

## 8. Complex12完成记录与文档维护

- Complex12 Rev1的固定run为outputs/ComplexSingleOrbit_Rev1_Pilot_20261022；C/U/S各300真实optimizer更新、B/L/C/U/S共60条81帧、4860张原始预测、12视频/12总览及指标报告已经完成。日常查看experiments/vace/complex12_rev1/scripts/status.py，不把resume.sh当状态查询。
- 训练CS01/03/05/06/07/09/10/11，验证CS02/04/08/12；17帧连续窗训练、81帧评估，训练seed20261022、推理seed20261018。C/U/S使用共同新初始化，各自新优化器与相同随机序列；L仅为旧P04/P06参考。
- C从40更新恢复完整optimizer/RNG到300；B/CS04保存完整预测后原生退出−6，独立验证后保留有效成果。这些事实不等于原生故障根因已经解决，也不授权重复成功任务。
- 专用源码、数据身份、loss映射、指标口径与局限见experiments/vace/complex12_rev1/README.md及原run。不能将历史T2V的weights-only续训或两例smoke预算套到Complex12。
- 当前状态与历史过程统一在根目录四份长期文档；docs/PROJECT_CONTEXT、EXPERIMENTS、HANDOFF、PROGRESS保留早期正文、后续更新和根入口。专题和实验README负责细节，run中的报告/配置/日志作为冻结证据。
- 文档全面维护针对项目自有当前说明，不改第三方文档、原始数据包说明、已有run报告和历史快照。更正历史事实时另记补充和日期，不把原日志改成成功记录。
- 2026-10-23的Markdown更新保留现有非Markdown工作区修改，只提交相关文档；没有训练、推理、依赖更新或外部worker调用。完成证据与检查以docs/DOCUMENTATION_INDEX.md和实际Git记录为准。

## 9. 2026-10-23用户更正：长期MD必须在原处持续积累

用户明确要求一直存在的MD保留“从以前到现在”的更新。此前ccfe24d/357b09f将部分长期文档压缩成当前摘要、把历史仅放归档的处理不符合这一要求；本次恢复原文件正文并保留后续更新。

- README、PROJECT_CONTEXT、EXPERIMENTS、TRAINING、SESSION_HANDOFF和AGENTS持续维护；可以更新顶部状态，但不得以当前摘要替换历次正文。
- 新阶段按日期追加，保留原实验目的、方案、参数、执行、失败、排错、结果、结论和未解决事项。已有文档的记录顺序不因整理而丢失。
- 后来完成不删除“当时尚未完成”的快照；后来发现错误，应另记原判断、纠正依据和新结论。过时命令注明适用时期，不能当新启动指令。
- docs/history或Git只作备份与追溯，不能成为读者查看原有历史的唯一途径；不再把长期文档改成仅有跳转链接的入口页。
- 新想法仍用独立experiments目录和run；目录整理不能顺带删减主文档的演进记录。

### 已形成的规则沿革

| 时期 | 规则背景与持续保留的内容 |
| --- | --- |
| 2026-09的T2V阶段 | 独立划分、统一prompt缓存、权重增量续训及物理batch步号口径 |
| 2026-10-14/15审计诊断 | 进程身份、输出隔离、真实退出与原生故障未确认的边界 |
| 2026-10-20 VACE两例及八例评估 | 固定预算、GT隔离、不自动重试；GPU执行后主动更新文档与Git |
| 2026-10-22/23 Complex12 | 该run单独授权、配对初始化/采样、真实300更新与完整恢复状态 |
| 2026-10-23目录整理 | 想法、公共代码、run分开；大型成果不搬动 |
| 2026-10-23本次纠正 | 长期MD原文恢复，今后追加更新，不用摘要或归档替代历史正文 |

## 10. 2026-10-24：每组实验保留可携带的详细报告

本节日期采用UTC+09:00。用户要求每完成一组实验，在项目根目录 `upload/` 生成对应的详细Markdown，便于复制到家中机器分析下一步，同时更新一直维护的MD。该要求在后续实验交接中持续有效。

- `upload/README.md` 维护索引与写作要求；文件建议命名为 `<实验日期>_<实验组或版本>_实验报告.md`，独立run有独立身份，不覆盖旧组报告。
- 报告必须可独立阅读，写清跑的是什么、为什么跑、实际怎么跑、完整执行与失败恢复、参数和数据划分、训练与验证结果、逐样本视觉问题、局限及下一步建议。关键数字直接写入正文，不能只给服务器链接或loss曲线。
- 只按真实记录报告完成量；失败/未完成阶段明确标注。区分计划与执行、临时检查与正式更新、图像复核与视频播放、推测与证据。
- 报告、索引、对应实验README和根目录PROJECT_CONTEXT/EXPERIMENTS/TRAINING/SESSION_HANDOFF同步维护；原文件按日期追加，不以upload报告或新的摘要代替历史正文。
- 文档写入upload；大体积数据、权重、预测和视频留在原run，不为整理而搬动。目录名称不构成自动向外部机器传输文件的授权。
- 完成报告不等于授权下一轮GPU任务；下一步建议单列，不能据此自动续训、改模块或重跑成功轨迹。

本次已为完成的Complex12 Rev1补齐[独立报告](docs/reports/20261022_Complex12_Rev1_十二栋单轨实验报告.md)，既有冻结run报告保留原样；没有新训练、推理或媒体重编码。


## 11. 2026-10-26：OriginalHard 已有权重评测完成

固定run为 `outputs/vace/complex12_originalhard_eval/run_20261026_012033`，B/L/C/U/S共60条81帧、4860 PNG、12视频/12总览与指标/报告完成；40条复用CS01–08，20条新增CS09–12，新增训练0。专用源码见experiments/vace/complex12_originalhard_eval/scripts，完整报告见[upload](docs/reports/20261026_Complex12_OriginalHard_已有权重评测报告.md)。完成状态经本次复核收尾，不能把启动时的awaiting_visual_review历史删掉。

CS09/10/11是旧训练建筑的新缺损，只有CS12是旧验证建筑的新缺损。CS09/11有效，CS10连接面错误，CS12错误折面与首尾不一致；S相对C/U的困难四栋平均MAE仅低1.97%/1.49%，不宣称结构加权稳定胜出。全81帧联系图复核与实际播放应区分。

下一实验建议是固定骨干和预算的困难缺损数据覆盖对照，尚未执行或获新GPU授权。只读查看progress或无参数resume.sh，不把已完成推理当作默认下一步。旧权重、旧run、失败日志和长期文档历史继续保护。


## 2026-10-26：C_mix 固定配比实验启动与后续交接

用户新授权`outputs/vace/complex12_cmix_pilot/run_20261026_222008`的一组C_mix 300更新与16条推理。从共享初始化、新优化器开始，8/4划分不变；旧表新增局部Random(20261026)版本分配250 Rev1/50 Hard，条件缓存按版本隔离，合法零权重不补步。代码位于experiments/vace/complex12_cmix_pilot/scripts。

2026-10-26T22:26:41+08:00核查真实更新33，tmux complex12_rev1:cmix_pilot。普通路径/字段/脚本问题已获授权自行修复，同一run中断后恢复剩余任务，不重复成功GPU任务。用户随后要求训练启动即可结束、报告另行通知；自动队列完成指标与媒体后标记awaiting_visual_review，不提前写视觉结论。无追加配比、预算或新模块授权，原长期历史保留。


## 2026-10-27补充：C_mix 完成与解释边界

C_mix固定run为`outputs/vace/complex12_cmix_pilot/run_20261026_222008`；用户已通知完成视觉、报告与文档/Git收尾。实际300更新（Rev1 250/Hard 50）、16条81帧/1296PNG、32视频与完整配对指标；6固定Hard帧保留并新增Rev1 CS10/B020。最终结论见[便携报告](docs/reports/20261027_Complex12_C_mix_混合训练与配对评测报告.md)，此前启动快照继续保留。

本轮没有同时改善Hard并保持Rev1：Hard CS10/CS12结构未解决，Rev1 CS10有明显新条纹；不要将交付完整写成模型效果成功。只读状态用当前run的resume.sh无参数，不以执行入口重新运行成功任务。下一项纯Rev1复现对照仅是建议，不构成GPU授权；本次收尾没有新训练/推理。

图像复核覆盖全部16×81帧及原尺寸问题图，但不是实时视频播放、定量闪烁或三维验证。报告与长期MD按实际证据记录，旧冻结run、原始输入/权重/预测及历史正文保持不变。


## 2026-10-27：Orbit17线性/循环配对实验已启动

用户明确授权`outputs/vace/complex12_orbit17_pair/run_20261027_200842`的C_lin17与C_ring17各600更新和40条推理，并要求启动后结束对话。2026-10-27T20:16:32+09:00真实快照：线性22/600、循环0/600待队列、推理0/40；tmux complex12_rev1:orbit17_pair。普通C、Rev1训练8/验证4、共享初始化与各组新AdamW，Hard不训练。线性前300原表保留；补表seed20261027、循环起点seed20261028；跨界整17帧编码，不训练080。

代码在experiments/vace/complex12_orbit17_pair/scripts。线性300四探针提前核对后自动继续线性600和循环600，两组都运行；有300/600匹配预算比较。同run完整恢复与成功任务复用，禁止为刷新状态重跑。日常resume.sh无参数只读；每10步完整恢复、300/600权重，各组缓存/状态按身份区分。自动结束标记awaiting_visual_review，完整视觉与upload报告待用户后续通知；14项专项和298项CPU检查已通过。此前C_mix失败及历史正文继续保留，新阶段不能倒改旧结论。


## 2026-10-29：Orbit17配对实验复核与最终报告完成

本轮用户已通知完成Orbit17复核与报告。计算于2026-10-27T23:41:29+09:00结束，用户随后通知复核/报告收尾；10月28日至29日完成本次复核。实际run为`outputs/vace/complex12_orbit17_pair/run_20261027_200842`。两组各600真实AdamW更新、40条81帧/3240原PNG、48视频、7固定问题图和4张最终七行探针总览齐全；另保留4张早期探针图与1张覆盖图。45个队列worker均单次启动、EXIT 0；线性300→600为计划内完整optimizer/RNG恢复，循环连续0→600，没有失败后回放或新增GPU任务。

[详细便携报告](docs/reports/20261029_Complex12_Orbit17_线性与循环窗口配对实验报告.md)；[直接看结果](runs/vace/complex12_orbit17_pair/run_20261027_200842/00_看结果/README_从这里开始.md)。同预算ring600降低13/16输入的缺口MAE，但全图首尾误差15/16更高，不能将循环窗写成稳定闭环解法。Hard CS12主要折面在lin600/ring600中均改善，CS10/B024关键连接仍错；Rev1 ring相对旧C仍有4栋MAE退步，未见C_mix式CS10条纹。

本次CPU完整解码3240原PNG、48条视频及16张展示PNG；全部40条000–080通过连续静态联系图复核（缩略内容），7张固定问题图按完整512内容检查。没有实时视频播放、定量闪烁或三维验证，不能把文件可读写成模型效果全达标。原evaluate.done的待复核状态与既有启动正文保留为历史，当前交付状态以progress和logs/final_review.done.json为准。

长期MD继续原处追加；run报告与upload同内容。结束标记complete表示交付完成，不是结构均修复。下一项第二随机序列配对复验仅为建议，无新GPU授权；不要把旧awaiting_visual_review快照当作重跑理由。


## 2026-11-09：再次确认每组实验报告统一归档与点云基线收尾

用户再次明确要求：以后每次实验完成，都主动生成详细实验报告并更新项目MD。沿用第10节已建立的根目录`upload/`作为统一报告目录，`upload/README.md`维护索引；不另建零散目录，不因有run日志就省略报告，不必再次询问是否写报告。

- 完成或失败收尾时均记录实际模型/权重/LoRA、输入与数据身份、完整参数与prompt、执行/失败/恢复、真实完成量、资源、逐样本视觉问题、结论与局限；无训练/无GT等不适用项目明确写出。
- 只完成部分阶段也生成注明状态的报告；视觉未复核就标注待复核。若用户要求启动即结束，先完成启动交接，后续确认任务结束或接手收尾时补齐，不能为了等报告而持续监控，更不能重跑成功GPU任务。
- 报告登记索引，同步README、对应实验README和PROJECT_CONTEXT/EXPERIMENTS/TRAINING/SESSION_HANDOFF；历史正文在原处持续保留，按日期追加。
- 本次0号点云run已正常退出0，单次81帧/30步、无LoRA；[独立报告](docs/reports/20261109_0号建筑点云_Wan21_VACE原版基线_实验报告.md)已生成。静态复核发现密集点阵面片、已知点重绘和首尾不一致，不宣称点云效果成功。运行时`complete_awaiting_visual_review`作为历史证据保留，本次复核依据见`outputs/pointcloud_vace/0_v2_base/run_20261109_021750/report_review_20261109_024727/final_review.json`。


## 2026-11-09：V3三墙对照报告与完成边界

用户通知本组已结束并要求按项目MD写报告。本次已核对固定run`outputs/pointcloud_vace/0_v3_base/run_20261109_175027`单次原版VACE、无LoRA/训练、81帧30步、worker退出0；东京18:03:56（服务器17:03:56）结束，334.8306秒。完整[便携报告](docs/reports/20261109_0号建筑点云_V3三墙对照_Wan21_VACE原版_实验报告.md)已生成并登记upload。

C区以V3mask减V2mask定义，旧A/B用V2白区联合统计，不在无标签包内臆造永久墙面ID；约5.72米为用户描述。C和A/B仍呈暗底规则点纹/面片，不能称稀疏点云补全成功。V3白区首尾MAE46.411138/255，C48.216107，A/B41.056499；局部A/B比旧版下降不冒充整体闭环改善。共同已知区保留MAE2.470153/255，对照V2同区域2.380387。

本次仅CPU完整解码、静态复核与报告/Git收尾，未实时播放、未三维点跟踪、无新GPU任务。旧运行时status和启动正文保留，本次复核证据新增`outputs/pointcloud_vace/0_v3_base/run_20261109_175027/report_review_20261109_185922/final_review.json`。后续建议仍需另行GPU授权。


## 2026-11-10：天然残缺点云 D 组结构 Adapter

[实验入口](experiments/pointcloud_vace/adapter_d/README.md)。用户仅授权八视角Adapter＋VACE注意力LoRA的D组微调，原版VACE冻结，3,000次更新，832×480连续17帧，首步成功即交接。run为outputs/pointcloud_vace/adapter_d/run_20261110_050724，首步/完成以run真实记录为准。15,881份实测点云及配对mesh已按任务单解压并删除经验证的源ZIP；mesh仅用于弱监督，未知缺口不计损失。八栋评测、其他对照及upload完成报告待后续用户通知，不能自动启动。
本run使用独立tmux和既有GPU锁，原模型只读；仅Adapter及rank8/alpha8的VACE q/k/v/o LoRA训练。保留首次更新与整百步完整AdamW/RNG恢复状态，不把仅增量权重当完整恢复点。启动OOM退路由本次任务单明确授权，不能推广为其他历史run的自动重试授权。


## 2026-11-10：D组八视角Adapter训练阶段完成

唯一run `outputs/pointcloud_vace/adapter_d/run_20261110_050724` 已完成3000次更新，2026-11-10 13:04:49（UTC+09）退出0；Adapter/LoRA最终权重及完整恢复点通过CPU读回核查。[训练阶段报告](docs/reports/20261110_点云D组_八视角结构Adapter微调_训练阶段实验报告.md)已归档。有效弱区仅162/3000批（5.4%），视频效果尚待验收；八栋推理、其他对照及evaluate.py未启动。状态查询不能重跑成功训练，旧启动记录保留。


## 2026-11-10：D组八栋开发建筑视频验收启动

[八栋评测入口](experiments/pointcloud_vace/adapter_d_eval/README.md)。用户授权D-3000最终增量的8次81帧推理，run为outputs/pointcloud_vace/adapter_d_eval/run_20261110_150749；实际首步看sampling_started.json。沿用832×480/30步/CFG5/seed20261018，原相机与输入，结构分支剔除隐藏实测点。后台自动保存原始PNG/视频、对比与evaluate.py指标；首步即交接，完整效果与报告留后续复核。无新训练或A/B/C组预算。


## 2026-11-10：D组八栋视频与自动指标生成完成

固定run `outputs/pointcloud_vace/adapter_d_eval/run_20261110_150749` 已完成8条81帧/648原PNG、8原视频＋8对比视频及全部指标，2026-11-10 16:02:08（UTC+09）退出0，耗时47分20秒。[生成完成报告](docs/reports/20261110_点云D组_八栋81帧推理与自动指标_实验报告.md)已归档。16条视频及696张PNG重新完整解码通过；人工视觉复核待进行，自动指标存在高参考背景误填与首尾差异疑点。以status/exit判断完成，不把progress旧running字段当重跑依据；本次没有新GPU任务。


## 2026-11-11：用户要求简洁交付，只给视频和报告

用户明确更正：交付内容要简洁，只看最终视频和报告。以后默认把成品视频与一份报告放进单独交付文件夹；不将逐帧PNG、调试图、开发试产物、CSV和运行日志混进交付目录，也不在回复中逐项罗列。必要配置、日志与复现证据归入内部归档；没有明确需求时不额外生成成批过程展示文件。upload仍按既有规则保留正式报告，长期MD历史继续追加。

本次三栋的简洁交付目录为`outputs/pointcloud_vace/fixed_points_three/交付_20261110_234704`，只有三条四栏视频和实验报告.md。旧run已收入同级.archive，旧run路径保留符号链接以兼容历史引用；没有删除数据、重新编码视频或重跑实验。


## 2026-11-11：用户进一步明确实际删除中间文件，不用隐藏归档替代

用户已明确选择：V2、V3、D组训练、D组八栋推理，以及本轮三栋，均删除中间文件，保留视频和报告。本次已实际删除逐帧PNG、调试图、候选/观测NPZ与PLY、CSV、日志、配置、PID/状态记录、缓存和过程checkpoint；三栋的.archive及旧run符号链接也已删除，不再保留隐藏副本。五组现存23条视频、每组一份报告；upload的正式报告继续保留。D组最终adapter_final.safetensors与lora_final.safetensors作为正式训练成果保留，过程恢复状态和初值已删除。

该次明确授权覆盖上述已完成点云实验的中间产物，不涉及原始data、预训练models、源码、其他实验或运行中作业。以后交付按用户要求保持简洁，不用另藏一份过程目录代替清理。保留报告中的实际参数、数值和结论；不为补回已删证据而自动重跑。历史MD的原路径/状态/恢复命令属于清理前记录，当前接手应读取最新清理说明，不能因marker或缓存缺失就判断没完成或重启任务。


## 2026-11-11：当前三栋视频的五栏版式

当前fixed_points_three交付已按用户要求改成上二下三：上排Origin原始实测点云/未填灰的残缺点云，下排灰填输入/D-3000/固定三维补点。Origin沿用原实测参考，仍有天然缺损，不称完整mesh真值。目录仍只有3条五栏视频与1份报告；旧四栏和临时文件已删。本次为CPU展示更新，不恢复已删点集、不重跑GPU、不改历史指标。


## 2026-11-12：五栏视频点数与mesh使用说明

本次三栋展示已加整栋三维点数及“观测＋新增”标注，数字不等于当前帧可见点数。对只有RGB视频、没有XYZ点集的D输出，应标三维点数不适用，并给出条件点数；不能数纹理点或把不适用写成0。解释时区分粗框投影填灰、模型生成面片、固定点精灵渲染，并如实保留D训练曾用mesh弱监督的事实；未做消融时不将生成失败单独归因于mesh。当前仍三视频一报告，不重建已删除点集。


## 2026-11-12：单张参考图V2循环17帧对照启动

用户授权并要求首条正式带参考推理启动即交接。[实验入口](experiments/pointcloud_vace/reference_guidance_eval/README.md)，run=`outputs/pointcloud_vace/reference_guidance_eval/run_20261112_025414`；wall_13697、78/79/000–014，中心006，A无参考/B残缺参考/C补全草稿参考，各seed20261018/20261019，共6条17帧，原D-3000权重，无训练。B首步于2026-11-12T02:55:30.865386+09:00完成，原生参考条件与Adapter/CFG布局已共同通过实际采样。后台自动保存视频与简单对照；完整视觉复核和upload报告待用户后续通知。旧结果保持原样，历史正文继续保留。
本轮后续接手先读run的status/exit，不重复成功调用；启动授权不扩展为训练、多栋或81帧预算。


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


## 2026-11-20　验证任务的实时进度

以后启动视频验证时，在用户查看的终端显示实时进度条。多栋任务同时显示已完整核验的成片数与总栋数、当前建筑及采样步数，并按实测标明预计剩余时间。区分采样、视频编码和成片核验；生成失败时如实显示退出状态。当前 GT 视频 V2 队列在原 tmux 窗口内显示面板，进度信息不写入视频交付目录。


## 2026-11-20　GT 视频 V2 播放偏色修复与交付清理

本组收尾交付只保留一份实验报告、两份最终权重和八条验证视频。以后用户要求只留报告、权重和视频时，清理范围要覆盖已完成的本组 run 和确认独占的实验缓存。先确认归属、作业终态、最终权重完整性和后续验证的实际读取路径，再实际删除过程材料。灰度点云对比视频使用常规 8 位 H.264 yuv420p 和明确的 BT.709 色彩信息；交付前需在播放器里核对输入、预测和 GT 的显示。

## 2026-11-21　V2 RGB 续训交付清理

用户确认清理已完成的 `outputs/pointcloud_vace/adapter_gt_v2_rgb/run_20261120_041625`。八条原生预测归入 `Prediction/`，八条三栏视频归入 `三栏对比/`，保留最终 Adapter 和 LoRA。逐栋观察并入一份实验报告，过程恢复点和其余运行文件已实际删除。 [归档报告](docs/reports/20261120_GT视频V2_RGB辅助_041625_实验报告.md)

</details>

## 2026-12-14　目录整理与交接

用户明确将 `upload/` 改为实验室主机唯一收件目录，`outputs/` 改为按实验名浏览的成品目录。正式报告归 `docs/reports/`。旧文中写报告到 upload、把运行目录放在 outputs 或例行回传的约定自此停止执行。

## 2026-12-15　研究入口与分支

研究名称与实验版本分开记录。独立研究仓库沿用私有同步，服务器上的 `MeasDiff3D_Research/A/` 仅供导航。
