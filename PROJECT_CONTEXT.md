# 当前研究状态

**2026-12-15 · [MeasDiff3D_Research](MeasDiff3D_Research/README.md) 的 A 分支已复核 881。** A1 能提取网格，墙体恢复仍未达标。目前的证据只覆盖单栋拟合。旧 A 与 A1 的条件、监督和更新预算同时变化，不能据此归因于某一个模块。

| 在同一栋 881 上比较 | A · 200 步 | A1 · 100 步预览 | A1 · 400 步 |
| --- | ---: | ---: | ---: |
| GT 可见墙面有预测深度的像素占比 | 4.84% | 7.78% | 89.66% |
| 同一分母下轴向误差 ≤ 20 cm 的占比 | 0.16% | 0.91% | 15.38% |

这解释了为什么轮廓看起来更完整，墙面仍有缺口。从 20,380 个缺测墙面参考点出发，A1 在 20 cm 内的覆盖率由未融合点云的 63.71% 降到跨视角支持点的 36.02%，实测引导网格只剩 20.21%，下半墙为 9.79%。像素有深度、点云覆盖和网格覆盖使用不同分母。[指标与生成记录](docs/reports/20261214_MeasDiff3D_A1_881_单栋端到端补全_实验报告.md)

**下一步复核**　先在[同一组结果](outputs/三维补全/MeasDiff3D-A1-881/)对照生成与 GT，再用相同视角依次查看未融合点、融合点和两种网格，分辨深度偏移、跨视角剔除和提面损失。保留原坐标、原始预测和门槛。尚未授权新训练或干预。

另有两组需区分计算和视觉验收。[天然建筑网格](docs/reports/20261201_天然建筑网格补全_两轮训练与96栋验证.md)完成 96 栋验证，入选第 2,687 步。[点纹与视差](docs/reports/20261122_035139_GT视频V2_点纹与视差_实验报告.md)完成 32,241 步和八栋采样，两组均保留待复核材料。

[实验台账](EXPERIMENTS.md) · [结果索引](experiments/README.md) · [接手顺序](SESSION_HANDOFF.md)

> 2026-12-14 更新，时间采用东京时间。下方折叠区保留历次原文。旧的 `outputs/<任务>/<run>` 现从 `runs/` 进入，原 `upload/` 报告转到 `docs/reports/`。历史命令、状态与进程号仅对应记录当时。

<details>
<summary>展开历次记录与原始正文</summary>

# 项目上下文与持续更新记录

最近补记：2026-10-23（UTC+08:00，北京时间）。本文件持续保留项目目标、历次状态、失败与修复、结果证据和仍未解决的问题。历史正文已恢复在原文件内，后续进展按日期追加；归档仅作备份，无需离开本文件才能阅读旧记录。

阅读顺序：[此前累计正文](#history-records) → [2026-10-23阶段更新](#update-20261023) → [本次历史恢复及生效约定](#history-repair)。旧段落的“当前”“下一步”、命令和PID按其记录时点理解；较晚的更正与实际完成证据在后文，旧命令不因此重新执行。

截至本次修复：Pilot8系列及Complex12的C/U/S各300更新、五方法60条81帧已完成。本次仅修复文档；[实验入口](experiments/README.md)和[文档索引](docs/DOCUMENTATION_INDEX.md)仍可直接使用。

<a id="history-records"></a>

## 一、此前累计正文：截至2026-10-22的累计记录

以下完整保留原有记录顺序、参数、命令、过程和当时结论，只调整标题层级。原记录中的未完成状态与后来完成状态共同构成历史，不能用后者替换前者。

<!-- RESTORED_HISTORY_BEGIN -->
### Project Context

更新时间：2026-10-22T20:00:17+08:00。Complex12 Rev1的B/L基线均已完成12/12条，共24轨迹/1944原始PNG；当前C训练实际9/300次更新，U/S尚未开始。实验尚未完成；后续固定三组step300评测。

#### 当前：Complex12 Rev1十二栋单轨小试（执行中）

- B/L阶段已齐：24条81帧/1944 PNG；L的12个worker全部exit0，逐条验证旧LoRA确实改变vace权重，scale1，来源仅P04/1227、P06/1848旧训练。C已从新共享初始化启动（此快照实际9/300更新）；U、S随后各自新建优化器并使用同表300行。100/200只留完整恢复状态，正式评测只用step300；不额外导出100/200的仅LoRA版本。实时训练更新见run/training/C_progress.json及progress.json。

- Base阶段结束快照：12条完整轨迹、972张512×512原始PNG，累计模型加载至保存2217.2秒，峰值allocated17.140GiB；11个worker正常exit0，CS04保存后exit-6但81帧均独立验证可用，没有重跑。L阶段已启动；终端会逐条打印唯一旧LoRA绝对路径、vace分支和scale1，并验证实际权重变化。

- 18:54:17 B/CS04完成30步、VAE解码、81 PNG保存及读回后，发生`free(): invalid next size (fast)`，worker退出-6、父任务停止。独立CPU再次解码全部81帧，确认配置/尺寸/数量一致，保留有效输出，不重新消耗GPU；异常事实保存在run的`logs/errors.md`和`checks/B_CS04_post_exit_validation.json`。后续只继续缺失任务，使用已有GDB退出监测器采集真实退出码和异常堆栈；4项CPU退出监测测试通过，未更换环境/模型/训练参数，未声称根因修复。

- 本轮明确授权来自2026-10-22任务书及9节补充交付规范；其C/U/S各300次训练授权仅适用于本轮，不受上轮“只推理”限制。范围固定12栋、512×512、单轨81帧、16FPS；不扩数据、不加seed/预算、不改骨干。
- Run：`/mnt/windowsE/chuanjun/building_wan/outputs/ComplexSingleOrbit_Rev1_Pilot_20261022`。数据：`/mnt/windowsE/chuanjun/building_wan/data/buildingfiller_import/Complex12/BuildingFiller_Complex12_512_Rev1_20261022`；原包SHA校验并解压，包内verify_package.py --decode-images退出0，5832张PNG/12栋、72闭环对及Rev1人工accepted已确认。原始数据保持只读；本轮脚本、缓存、配置、权重、预测和媒体都在run内。
- 划分：训练CS01/03/05/06/07/09/10/11，验证CS02/04/08/12；CS09–12沿用Rev1局部缺口。全部A2 Medium、35°仰角；000–079独立视角，080输入闭环重复，预测080真实保留。
- B=原VACE-1.3B；L=`outputs/vace/lora_roof_smoke/run_20261020_165237_150325_2048720/training/lora_update0300.safetensors`，仅迁移参考；C/U/S从同一份新初始化开始，各自新建AdamW。rank=alpha16、vace q/k/v/o/ffn.0/ffn.2、FP32 LoRA/BF16骨干、lr5e-5/wd0/clip1、batch1/accum1/checkpointing，训练seed20261022。固定300真实更新，只比较step300。
- 共同采样表300行：先均匀抽训练建筑，再抽Exact非空17帧窗口，起点0–63；保留内部黑帧，E空不排除，不使用080。共同时间步/噪声/其他随机种子，GT与条件先选17帧再编码。C原损失；S=1+2E；U=1+(2sumE/sumM)M，额外总权重相等；E=7×7膨胀raw_visible后与Exact相交。M/E映射本窗口[0]/[1–4]/[5–8]/[9–12]/[13–16]及8×8 max，实际loss网格1×5×64×64。
- 所有推理81帧/30步/CFG5/shift5/seed20261018、统一用户英文prompt、原中文negative、LoRA scale1。每条轨迹fresh进程/原始Base，只读取Damaged+Exact派生条件与文本；GT RGB/结构不进入推理，不回贴或强制闭环。
- 实际联调：CS06、CS09各C/U/S临时更新，共6次，loss有限/梯度有效/参数改变；不计入正式预算。CS09 Base81已退出0，179.3秒，峰值17.140GiB allocated，81原始PNG可读并抽看五视角；计入60条。其余仍在运行，不能写成训练/全评测成功。
- 顺序：联调→CS09 B81→其余B/L基线→C/U/S训练→三组各12条81帧→指标/可视化→视觉复核与中文结论。真实终端为`vace_p01_17f:5.0`，窗口`complex12_rev1`，pane `%5`；父PID 3148978，实时打印真实步数/耗时/已完成轨迹数。串行GPU锁，无第二个GPU任务。
- 输出入口`00_看结果/`：每栋2×4同步视频（Before/GT/B/L；C/U/S/空位）及7行5列总览；目标60轨迹/4860原始PNG、12视频/12总览。正式权重`checkpoints/C|U|S/step300.safetensors`及必要恢复状态；metrics按000–079、楼内像素加权、跨楼等权，train/val分开，闭环单列。尚未完成最终交付。
- 检查：298项项目CPU回归通过（51.000秒）；4项配对/损失/标签检查、4项指标聚合/Sobel检查通过；语法、编译、diff检查通过。仅旧L训练prompt的来源字段曾因浅拷贝写成当前英文，已纠正并记录`provenance/config_metadata_correction.json`；实际训练/推理设置没有变化，既有结果有效，无GPU重跑。

更新时间：2026-10-20 20:09:57 +09:00。LoRA-300八例81帧评估全部完成，八个worker和两个批次均退出0；32项成果通过验收，GPU已空闲，本轮停止。

持续工作约定：用户每次实际启动GPU训练或推理后，主动核实进度/最终状态、更新项目文档，并提交推送本轮相关代码、配置和文档；不等再次提醒。数据、模型、成果媒体与日志留在原目录，不入Git。该规则已写入AGENTS.md和SESSION_HANDOFF.md。

#### 当前：LoRA-300八例81帧评估完成

- 成果根目录：`outputs/vace/lora300_eval81/run_20261020_194300_145372/`。01–08各恰好四文件：原始LoRA视频、Before/Base/LoRA-300/GT四栏视频、四行五列总览、五栏Mask图，共32项、26,961,833 bytes。没有回贴、调色或美化。
- 唯一权重仍为 `outputs/vace/lora_roof_smoke/run_20261020_165237_150325_2048720/training/lora_update0300.safetensors`，终端逐例打印绝对路径；只加载vace、scale1，每例fresh原始VACE-1.3B。固定B000–B080/512×512/16FPS/30步/CFG5/seed20261018及原正负文本。
- 八例Base均复用 `outputs/vace/test/01–08/01_补全结果.mp4`，执行代码/冻结配置及隐式默认参数已核对一致。Damaged填灰127和原Exact生成的二值ModelMask不变，P01/P02/P03各27张全黑Mask保留；GT仅在推理返回后读取。
- 先完成P04→P06，查看全部81帧缺口对照并在终端明确确认整体改善后，才按原授权执行P01→P02→P03→P05→P07→P08。两个批次分别369.2秒、1129.4秒，合计1498.6秒；八例峰值均allocated17.141GiB/reserved25.832GiB，全部worker与批次退出0。
- P04屋顶凹槽全环绕持续填平；P06黑洞在所有81帧保持闭合，后半圈未重新开洞。两者仍有轻微表面痕迹/侧向轮廓起伏，是训练题的81帧扩展验证，不能归为未见建筑迁移。
- 六例迁移中P05/P07/P08明显改善；P01/P02改善有限；P03整体基本持平、部分后段视角变差。P05前半圈仍有小凹点且首尾不完全一致，P07端面尚有灰度不均。已查看八例全部81帧局部对照、五视角总览和最大Mask图；逐例数值与限制见EXPERIMENTS.md。
- 16个视频在制图阶段均完整解码并检查帧序/面板内容，终态再次确认81帧/16FPS、原始512×512、比较2048×544、H.264 High/yuv420p/BT.709；16张PNG可读。总览统一B000/B020/B040/B060/B080，Mask图按原Mask最大白区选帧。临时查看图已清理。
- 原test/composite_check/小样本run及输入包69项文件大小和mtime不变。tmux `vace_p01_17f:4.0` / `%4`已回shell，NVML无计算/图形进程。新训练0、Base补跑0；本轮实际LoRA推理9次，包含首次制图失败后经用户明确授权重跑的P04一次。
- 后续建议保持VACE骨干不变，优先扩大建筑补全LoRA训练集并保留独立测试建筑，之后再研究几何/Depth约束；这是后续方向，不是执行授权。本轮完成即停。
- 归档检查：空CUDA_VISIBLE_DEVICES下完整298项CPU回归通过（50.927秒），规定及新增入口的语法/编译检查、git diff检查通过；原有其他未提交文件状态与接手快照一致。

#### 历史：首次81帧评估在CPU制图阶段停止

- 首次P04真实30/30步与VAE解码完成，模型加载至返回175.2秒，峰值17.141GiB allocated /25.832GiB reserved。随后 `comparison_panel` 接收到PIL对象而非NumPy数组，抛出 `TypeError: a bytes-like object is required, not 'Image'`，worker和批次均退出1，未启动P06。
- 原始MP4曾在临时目录编码完成，但失败时临时目录被清理；当时未保留预测，不能用首次推理评价视觉效果。修复统一转换制图像素类型，并先将原始MP4保存到最终样本目录；后续CPU制图失败可用 `--render-only` 完成，不需重新推理。用户回复“直接修复，然后再重跑”后，才执行上方已完成批次。
- 修复后298项CPU测试通过（53.124秒），包括81帧PIL输出制图、全部媒体解码、CPU制图失败后01保留且补图不改01。语法/编译/diff通过；没有用CPU结果冒充正式预测。

- 首次失败的实际tmux为 `vace_p01_17f:4.0`，窗口名 `lora300_eval81`，pane `%4`。18:24:35 +09:00启动快照不能覆盖其最终退出1；同一窗口随后承载了获授权的成功批次。
- 唯一权重：`outputs/vace/lora_roof_smoke/run_20261020_165237_150325_2048720/training/lora_update0300.safetensors`。该run已完成300更新，用户确认17帧有效；本轮只加载vace分支，scale1，不训练、不叠加其他LoRA。
- 新结果只写 `outputs/vace/lora300_eval81/`。顺序P04→P06，完成后先查看全环绕效果；仅当仍整体明显优于Base才执行P01/P02/P03/P05/P07/P08。每例独立进程重载原模型，异常即停，不自动重试。
- 八例Base均复用 `outputs/vace/test/01–08/01_补全结果.mp4`。执行入口和冻结配置确认81帧B000–B080、512、16FPS、30步、CFG5、seed20261018及正负文本一致；旧入口隐式cfg_merge/denoising_strength/VAE tile参数与现用显式参数一致。媒体自身不能反推seed，复用依据为既有执行证据和配置。
- Damaged/Exact用原Pilot8包，填灰127与二值Mask规则不变，全黑帧保留；GT像素只在推理返回后读取用于比较，不回贴或调色。每例四文件：原始LoRA视频、四栏81帧视频、四行五列总览、五栏Mask图。
- CPU准备已核对唯一权重metadata/结构、八例81帧输入与Base完整解码；297项CPU测试、规定语法/编译/diff检查通过。未做重复大文件SHA、依赖更新或模型改造。

#### 已完成：P04/P06 VACE条件LoRA首轮

详细说明见 [P04/P06 LoRA实验](docs/VACE_P04_P06_LORA_SMOKE.md)。当前run为 `outputs/vace/lora_roof_smoke/run_20261020_165237_150325_2048720/`，真实会话为 `vace_p01_17f`、窗口3、pane `%3`；不要误找尚未创建的 `vace_roof_smoke` 会话，也不要重复执行启动命令。

| 核查项 | 17:05:32的实际证据 |
| --- | --- |
| Base | 两例17帧均完成，worker退出0，阶段耗时61.052秒 |
| 训练 | `runtime.status=complete, stage=complete`；loss.csv连续300条，P04/P06各150条；训练worker退出0 |
| 真实梯度 | 终端前5步均确认有效梯度、LoRA参数变化、优化器仅含LoRA |
| 两份权重 | `training/lora_update0100.safetensors`、`lora_update0300.safetensors`，各43,780,800 bytes |
| 后评估 | 100/300各两次推理完成，累计6/6，四个GPU阶段均退出0 |
| 最终成果 | training四文件，04/06各四文件；视频17帧/16FPS可解码，PNG可读，自有临时目录已清理 |
| 耗时与峰值 | 总耗时749.247秒；训练阶段550.933秒，峰值15.139GiB allocated/15.393GiB reserved；全流程峰值15.867/17.385GiB |

可重连 `tmux attach-session -t vace_p01_17f`，选择窗口3查看完成记录；当前不需要再启动。已抽看两张五行总览：P04在100/300步后屋顶凹槽和台阶明显改善，P06开口表现为接近GT的连续表面，不只是变亮。该观察覆盖B000/B004/B008/B012/B016，完整17帧闪烁与人工验收仍待视频查看，runtime保留 `visual_assessment=pending_user_review`。

终端Mask内RGB MAE（0–255）为P04 Base27.2225→100步1.7813→300步1.5860，P06为46.3986→1.3737→1.3068。Mask外相对Damaged的平均变化也下降，但包含大量背景，不能替代建筑局部或几何评估；指标和视觉限制详见专门说明。

- 新固定配置 `configs/vace_roof_smoke_v1.json`；P04/source1227与P06/source1848均选B000–B016，分别为139483和206570个Exact白像素的17帧窗口。遍历B000–B079内64个连续窗口，最大总白区、并列最早，排除B080；读取真实原始PNG与相机，不用历史视频截图训练。
- 正负文本逐字继承已成功VACE冻结配置。GT仅经官方InputVideoEmbedder编码监督目标；Damaged经原 `adapt_images` 填灰127、Exact二值RGB作为真实 `vace_video_mask` 进入官方VACE条件Unit。冻结VAE/T5编码可内存复用，不缓存可训练VACE输出、不复用旧T2V缓存。
- 只训练vace的q/k/v/o/ffn.0/ffn.2 LoRA，rank=alpha=16、dropout0、biasnone、无RSLoRA/DoRA；150个Linear、300个A/B张量、10,936,320参数。BF16骨干和autocast，LoRA参数FP32以保留小更新；AdamW恒定5e-5、wd0、batch/accum1、clip1、checkpointing、workers0、seed20261018，仅300次真实更新，两例交替各150次，只存100/300。
- 实际完成的顺序为Base两次17帧→训练300更新→100权重两次17帧→300权重两次17帧→CPU制图。各GPU阶段独立进程，原始权重重新加载，LoRA倍率1仅fuse到vace，不叠加100/300，没有重跑81帧、重试或降规格。
- 准备阶段的 `--dry-run`、本地DiffSynth2.1.5接口/meta层匹配、实际512×512×17条件loader及294项CPU回归均通过；这些是启动前证据。用户随后启动的GPU实测进度见上表，不再沿用“尚未加载正式模型/未创建run”的旧状态。
- 实际输出为training两LoRA、experiment.json、loss.csv，04/06各四项可视化，共12文件；没有永久逐帧预测、输入副本或额外报告。临时预测数组已清理。该LoRA学过P04/P06，只能称训练题重建验证，不是泛化或81帧一致性证据。

#### 最新结果：仅替换缺损区域的CPU合成

- `scripts/composite_vace_results.py` 在现有tmux的 `vace_composite` 窗口实际执行，八例全部SUCCESS，耗时46.0秒、退出0、GPU推理0次。输出 `outputs/vace/composite_check/01–08/`，每例严格三文件：`01_仅缺口补全.mp4`、`02_四方视频对比.mp4`、`03_关键帧对比.png`。
- 使用已验收Pilot8包的真实源元数据、相机与512帧序列，包括身份已匹配的P01副本；复用原推理 `adapt_images` 从Exact生成二值ModelMask，不扩张、收缩、反转或羽化。白区逐像素取原预测MP4解码值，黑区取Damaged，GT只用于对照和关键帧选择；全黑帧原样保留Damaged。
- 两个视频均81帧/16FPS，分别512×512、2048×544，采用CPU H.264 High/yuv420p/BT.709，完整解码与RGB/帧序检查通过。总览2560×2176、四行五列，保留B000/B080，并优先展示最大Mask、可见Mask内RGB误差最大的视角及全黑视角；选择仅为诊断展示，不作为独立量化评估。
- 编码前黑区与Damaged完全一致，白区与Raw Prediction完全一致；MP4允许正常有损量化。P01颜色和主体保留改善，但有矩形拼接细缝；P04屋顶凹槽、P06深色洞口仍在，说明简单回贴不能恢复缺口内部结构。其他例也存在不同程度补丁边界，不能宣称三维一致性已解决。
- 原 `test/` 的32个文件SHA/大小/mtime均未变，源ZIP大小/mtime未变，自有临时目录已清理，无新日志/JSON/输入副本。272项CPU测试及规定语法/编译/diff检查通过；完成后停止，没有启动后续Mask或模型实验。

#### 已完成：八例结果升级为 Before / Prediction / GT

- 已完成八例CPU重排及后续播放偏色修复，终端P01–P08均SUCCESS、退出0、GPU推理次数0。八个三栏视频已全部替换为H.264 High/yuv420p/BT.709；独立比对修复前后32文件，只有八个02改变，八个原始预测与16张PNG全SHA不变，各目录仍恰好四文件，自有临时目录清理通过。完整266项CPU回归通过，哈希证据见EXPERIMENTS.md。
- 独立入口 `scripts/reorganize_vace_results.py`，不导入Torch/DiffSynth、不读取模型权重；默认只读验收，显式 `--apply` 才安全替换已有对比图像。缺少原始预测必须停止，没有模型回退。
- 输出仍为 `outputs/vace/test/01–08/`，每例恰好四项：原始 `01_补全结果.mp4`、`02_补前_补后_GT_三栏对比.mp4`、`03_补前_补后_GT_三行总览.png`、`04_缺损_Mask_预测_GT_四栏验证.png`。
- 原始MP4不移动、不重新编码，前后SHA256、inode、大小、mtime一致；四栏图核对本例B020源身份后仅改名，内容不变。三栏81帧/16FPS/1536×544，三行总览2560×1632，五列B000/B020/B040/B060/B080；每个主体保持512×512，不美化或GT回贴。
- 原三栏视频使用libx264rgb/gbrp（High 4:4:4 Predictive），FFmpeg像素检查通过，但用户播放器出现紫绿偏色；原先验收没有覆盖播放器兼容性。现改为CPU libx264/High/yuv420p/BT.709有限范围、CRF12与faststart。校验同时要求正确编码/像素格式/色彩标签及全部81帧各栏与原图误差受控（每通道MAE与均值偏差均≤3，99%像素绝对误差≤12/255），PNG仍逐像素相等；只允许常规编码量化，不进行调色或美化。
- 已有新版布局若使用RGB 4:4:4，`--apply`仅重新制作02三栏视频，原始预测和两张PNG的SHA/inode/mtime保持不变；已有兼容视频只读核验。交接包CRC、载荷哈希、图像、帧号和相机仍完整验收，各例原始黑Mask不改。
- 同分区、test目录以外的独占临时目录先生成并验收，再逐例替换三项衍生成果；失败回滚旧文件，回滚异常保留明确恢复路径。不得重新调用旧GPU入口处理新版文件名。

#### 历史阶段：校验失败排错，显式续跑 P04–P08（后续已成功）

- tmux实际错误是P04的 `Reused component SHA256 mismatch: text_encoder`，位于sample_preflight，尚未加载该例模型；不是CUDA OOM。P02/P03各30步与81帧解码/四文件发布已成功，实测峰值17.14GiB allocated /25.73GiB reserved；P01已有终端证据同为完整81帧成功。
- 文本编码器原件11,361,845,432bytes，连续三次独立完整 `sha256sum` 均为批准值 `d92de679881d38af9c89eff7bb1b6d6c9d96cb2b69831e4027e9ecabdd38eb23`，inode/size/mtime/ctime稳定。此前失败没有保存实际hash，暂不能复现或判断底层读取、内存或文件系统原因；不宣称硬件/磁盘问题已修复，也不认定权重持续损坏。
- `verify_file_sha256` 仍单次完整读取、任一不符即停止；新增expected/actual/path/size及读取前后stat，检测文件原地变化/替换，不自动重试或绕过校验，不修改批准hash或权重。
- 新显式命令为 `bash /mnt/windowsE/chuanjun/building_wan/scripts/run_vace_building_test.sh --resume --tmux`。先完整验收已有连续成功前缀的四文件/81帧/逐像素源身份，父进程和gate再比对四项hash，确认不变后只排队P04→P08。P01/P02/P03只读复用；普通首次启动依然拒绝已有02–08，显式恢复也拒绝不完整、错号、非连续、额外或软链接结果，不删除/覆盖任何既有文件。
- 已有 `test/01–03` 验收通过：P01与保留原件四SHA相同；P02对应source763，P03对应source871，总览五个Damaged与四栏Damaged/Mask/GT均逐像素匹配。`04–08`不存在，无失败半成品需清理。配置、文本、模型身份、81帧和四文件约束保持不变。
- 恢复入口实际 `--resume --dry-run` 通过（32.1s），列出的唯一GPU队列是P04–P08，权重全SHA、当前环境与七例CPU接口通过。完整250项CPU回归通过（本轮新增44项），语法/编译/diff检查通过；未执行resume GPU分支，原件/输入/冻结JSON未变，未提交Git。

#### 此前阶段：复用 P01，准备 P02–P08

- 已执行 `scripts/run_vace_building_test.sh --prepare`，全部七例预检通过后仅复制 P01；`test/` 当前仅有 `01/`，且恰好四个有效文件，`02–08` 尚未创建。原件为 `outputs/vace/P01_465_81f_20261019_171510_1691517/`。两个视频均 81 帧/16FPS，原始预测 512×512；总览及四栏的 Damaged/Mask/GT 与原始源465数据逐像素对应。
- 新交接包为 `data/buildingfiller_import/P02_P08_20261020/BuildingFiller_Pilot8_AllRes_v1.zip`，SHA256 `7f8eff9ddb3c05e43fe5a8623258f9dceb6fa61d547b244c4f2d441099b4fcf4`。包含全部八例和三种分辨率；CRC、6077 项载荷哈希、5832 张 PNG 实际解码、1944 个帧/相机绑定及几何绑定检查通过。包内 P01 仅核查身份，不导入或补全。
- 固定映射为 `02/P02/763`、`03/P03/871`、`04/P04/1227`、`05/P05/1259`、`06/P06/1848`、`07/P07/2297`、`08/P08/939`。P05/P07 的 family ID 不等于 source ID；以真实元数据为准。各样本均有 81 张 512×512 GT/Damaged/Exact 和配套相机。
- 有效人工验收均为 accepted，几何/渲染证据校验通过；包内历史快照的 pending/not_run 不覆盖 hash-bound 验收。`generation_evidence_verified=true`，但 `training_ready=false`、`generation_verified=false` 仍保持原义；只用于本次视觉功能验证，不能冒充训练发布或模型补全成功。
- 各自原始黑 Exact 保留：P02 为 023–049；P03 为 000–016、071–080；P04–P08 没有黑帧。不能套用 P01 的 046–072。Exact 二值白区生成、RGB 三通道、Damaged 白区填灰127，均在内存转换；模型条件无 GT RGB，GT B020 只在真实预测返回后读取。
- `scripts/vace_building_test.py` 与 P01 入口共用完整 81 帧执行核心，固定原始 VACE-1.3B、无 LoRA、B000–B080、512×512、16FPS、seed20261018、30步、CFG5、full BF16/tiled VAE，不分段或降规格。正负 prompt 逐字复用 P01 冻结配置。P01 旧实验没有 manifest，历史 seed/权重/prompt 不能仅从媒体独立反推；用户已确认成功，保留的成功执行代码和冻结配置未见参数差异，不能把这一限制伪装成独立运行溯源证据。
- 正式 VACE/T5/VAE/Tokenizer 完整哈希通过；A6000 探测时空闲约 47.13GiB、无其他 GPU 进程，项目盘约 358.8GiB。启动时全七例统一门禁，随后每例重新检查；父进程不初始化 CUDA，各样本独立子进程串行释放模型，不安装/下载/修改第三方核心。
- 用户启动命令为 `bash /mnt/windowsE/chuanjun/building_wan/scripts/run_vace_building_test.sh --tmux`，只执行 P02→P08。终端显示真实30步、当前例数、已完成数量、实际耗时和按已完成样本估算的批量 ETA。不写日志/JSON/输入或预测 PNG；自有系统临时目录编码并验收后只发布四文件。任何失败立即停止，已有结果不覆盖；部分批量成功后再次启动会拒绝既有 `02–08`，不得自动重算或跳过。

#### 历史准备：P01 81 帧极简视觉验证（已由后续真实结果更新）

- 新入口 `scripts/run_vace_p01_465_81f.sh --tmux`：前台可见或复用当前 tmux，真实 30 步及 VAE 进度，不写日志或 JSON。`--dry-run` 已实际通过完整模型 SHA256、环境和 81 帧 CPU loader 检查，没有创建实验输出。
- 复用冻结 17 帧 JSON 的 prompt/seed20261018/steps30/CFG5/BF16/512/16FPS 与同一 ModelMask 转换，仅在内存改为 source000–080/81 帧和四文件输出策略；原 JSON 字节不改。81 帧是一次整序列调用，不分段、不回退 offload、不降低规格。B080 正常进入模型，预测不复制 B000。
- 原 ZIP/81 组 Damaged+Exact/相机一致，046–072 共 27 张全黑标签原样保留。GT RGB 在模型返回后才单独读取 B020，唯一用于四栏对照，不进条件。
- VACE/T5/VAE/Tokenizer 完整官方固定哈希通过；A6000 空闲约 47.13 GiB、无其他 GPU 任务，项目盘约 358.8 GiB 可用。81 的 latent T=21、tokens21504，当前 SDPA 高效后端启用、长度合法，真实峰值尚未测，OOM 即停止而不改配置。
- 成功目录 `outputs/vace/P01_465_81f_<UTC时间>_<PID>/` 仅含 `01_补全结果.mp4`、`02_补前补后对比.mp4`、`03_补前补后总览.png`、`04_四栏验证.png`。不保存定量指标、输入副本、预测 PNG、运行报告；必要视频/图像先在本次独占系统 `/tmp` 目录编码验收，正常退出/失败清理，仅发布四个文件。原生 worker 失败由父进程接管；不是模型质量的正式定量验收。

#### 1. 目标与边界

当前任务是 Damaged + 独立适配的 ModelMask + 文本 → 原始 VACE 补全视频，GT 只用于评估。BuildingFiller 在个人 Windows 电脑独立制作数据，经实验室 Windows 主机转入 Linux 项目；Windows `D:\P01_465` 不能当作服务器路径。第一例为源 465、A1 Medium、删除表面积约 5.679%，不用历史 T2V LoRA。

历史 Wan2.1-T2V-1.3B LoRA 学习灰色、无纹理建筑 mesh 的体块、完整环绕和时序稳定性；单轨统一 prompt 的划分、缓存及权重保持独立。逐栋描述和 Cap3D 必须使用独立划分检查、缓存及输出。

BuildingFiller 已交接完整/残缺/移除 mesh 三元组与对齐 RGB/Exact 的 P01 数据；旧扫描器 GUI 源码仍缺失。当前 LoRA 对比及人工数据验收都没有证明 VACE 补全或三维重建能力。

#### 2026-10-20 17 帧准备历史（输出已由用户删除）

- 正式文件位于 `models/Wan2.1-VACE-1.3B/574e6a744642ce3bee319afc31496b88bde8aac4/diffusion_pytorch_model.safetensors`，7,146,067,848 bytes，完整 SHA256 匹配官方 `c46a6f5f7d32c453c3983bbc59761ea41cd02ad584fb55d1a7ee2b76145847a2`。1264/439 总/VACE 张量和双分支注册结构通过；T5/VAE/Tokenizer 完整哈希同样通过。
- 阶段 A 证据在 `outputs/vace_model_audit/P01_465_20261020_20261019T161614Z/`。A6000 CUDA/BF16 可用，空闲约 47.1 GiB，NVML 没有其他计算/图形进程；没有 `nvidia-smi` 命令不等于没有 GPU。tmux 3.2a、ffmpeg/ffprobe 已有，项目盘空闲约 359 GiB。
- 实际 CPU 准备在 `outputs/vace/P01_465_17f_baseline_cpu_prepare_20261020_20261019T162331/`，源 005–021、17 帧 RGB Mask/条件帧，当前 DiffSynth CPU 加载器合同通过；GT 仅另存评估，未进模型。
- `scripts/run_vace_p01_465_17f.sh` 由用户终端启动后只运行一次真实 17 帧模型调用。父进程实时转发无缓冲 stdout/stderr，保存 `run.log`/`worker.log`；真实 scheduler tqdm、VAE tile 进度、阶段状态可见，不改 vendor。失败保留真实退出码并停止，不自动重试、降规格或切换 offload。
- GPU 子进程正常退出且完成标记有效后，父进程才运行独立 `scripts/vace_p01_results.py`：验证原始 PNG/MP4，生成 B020 两栏、四栏、005/010/015/020 两行总图、同步对比视频及诊断指标。进程成功不等于补全质量或三维质量达标；没有预测时不伪造图。
- 本轮未执行 `--run`，没有 GPU 原始输出或效果结论；下一步是用户执行终端命令。冻结 JSON 的旧状态字段保留其冻结时含义，实际模型路径/哈希以运行 manifest 为准，参数字节未改。

#### 2026-10-19 权重核查与执行器历史

- 官方正式 VACE 文件为 7,146,067,848 bytes，SHA256 `c46a6f5f7d32c453c3983bbc59761ea41cd02ad584fb55d1a7ee2b76145847a2`，HF revision `574e6a744642ce3bee319afc31496b88bde8aac4`；远程约 130 KB 文件头与本地 DiT/VACE 双分支注册结构匹配。
- 扩展搜索找到 `/mnt/windowsE/szq/HuggingFaceWeights/Wan/Wan2.1-1.3B-VACE/diffusion_pytorch_model.safetensors`，但大小少 32 bytes、SHA256 为 `fcd12e2a8fab331ba0ab28dca371d90036a868287767f35677ff3f8e74db0969`。即使用官方文件头重建哈希仍不匹配，张量载荷不等同正式文件，禁止用作原始基线；其他训练/merged 权重也不使用。
- 现有 T5/VAE 全文件 SHA256 与官方 DiffSynth ModelScope 转换组件一致；Tokenizer 哈希固定，可全部复用，新增大文件仅约 7.15 GB。项目盘可用约 366 GiB。HF 下载 HEAD 200、文件头 Range 206，官方模型/公用组件元数据均可访问；未下载大模型。
- `scripts/vace_p01.py` 默认只读，`--prepare` 仅 CPU，`--run` 明确触发 GPU 子进程。冻结 JSON 逐字节 SHA256 校验，禁止擅改 005–021、512×512、16 fps、seed 20261018、30 步、CFG 5；不加载 LoRA。GPU 入口使用项目锁、校验全部权重哈希、禁用下载，并记录真实子进程退出。
- 真实准备结果在 `outputs/vace/P01_465_17f_baseline_cpu_prepare_20261019/`：17 张独立 RGB ModelMask、17 张填灰条件帧、原 Damaged/Exact 副本及单独 GT 评估目录。实际落盘文件经 DiffSynth CPU 预处理为 `[1,3,17,512,512]`，Mask 0/1，通过。没有生成预测或调用 VAE/DiT。
- 权重与网络证据在 `outputs/vace_model_audit/P01_465_20261019/`；来源与组件哈希在 `configs/vace_p01_model_sources_v1.json`。下载计划脚本 `scripts/download_vace_p01.sh` 默认不联网、不写模型目录；只执行过 dry-run。
- 当前只缺官方 VACE 文件和用户后续下载/GPU 授权。完整模型加载、真实峰值显存和生成效果未测，不承诺一定不 OOM；显式 CPU offload 是独立可选策略，不自动改变冻结参数。

#### 2026-10-18 P01 接收检查记录

- 执行环境为 SSH Linux `vccip`，用户 `scj`；不能直接检查 Windows 主机 D 盘或其 OpenSSH 配置。本轮没有执行 SCP；已有文件位于 `data/buildingfiller_import/P01_465/`。
- ZIP SHA256 `5a966a269866a1423c1efa38937fcce6ec6984f8fda78c35395abccab83d5bb8`；ZIP CRC、262 项载荷哈希、243 PNG 实际解码、81 帧三角色/相机对齐、三对首尾闭合及随包校验器均通过。Exact 为 0/255，046–072 共 27 张全黑，合法保留。
- 新审计副本及报告在 `outputs/buildingfiller_handoff/P01_465_20261018/`；原 ZIP/Exact/Damaged 未改。其他七例和 768/1024 图片不在本次服务器载荷检查范围。
- RTX A6000 CUDA 可用，总显存约 47.4 GiB、探测时空闲约 47.1 GiB；DiffSynth 2.1.5 离线导入通过。已有 T2V DiT 没有 VACE 分支。共享 T5/VAE/tokenizer 存在；`/home/shi/.cache` 无读取权限，未把模型缺失结论扩展到未检查位置。
- 冻结计划 `configs/vace_p01_465_17f_v1.json`：连续源 005–021、17 帧、512×512、16 fps、原始 VACE-1.3B、不加载 LoRA。当前 pipeline 需要 RGB 三通道 Mask 列表，直接 L 模式会报错。基于 Exact 二值化、复制通道和 Damaged 白区填 RGB127 的 CPU 内存合同检查通过，但未落盘派生输入或调用模型。
- 下一步需明确 VACE 权重位置、实现项目专用执行器并落盘独立派生输入；GPU 推理必须等待用户确认。`training_ready=false` 保留，GT-oracle Mask 必须在结果中披露。

#### 2. 2026-10-14 核对到的状态

- 项目路径：`/mnt/windowsE/chuanjun/building_wan`；Git 分支 `main`，本次修改前提交 `8a3720e`。
- Python：`/home/shi/miniconda3/envs/scj/bin/python`；本次确认 PyTorch `2.11.0+cu128`、CUDA runtime `12.8`、CUDA 可用。历史硬件记录为单张 RTX A6000，约 47.4 GiB；本次未重做完整硬件/显存测试。
- `data/single_orbit_videos` 有 2344 个视频；冻结划分 train 1992、val 234、test 118，视频路径存在，文件名集合无交叉。当前单轨划分按视频名处理；没有在本次审计中证明源 OBJ 身份无泄漏。
- 缓存递归计数为 1992 个 `.pth`，共享 context 和 v2 格式标记存在。10-15 已全量只读检查：latent 均为 FP32，shape 为 (1,16,21,48,48)，全部有限且不携带梯度；共享 context 为 BF16，shape 为 (1,512,4096)，同样有限且不携带梯度。训练输入再转为 BF16。
- `checkpoints/building_wan_a6000_single_orbit_all/` 平铺 28 份 LoRA，step-400 至 step-11200，每 400 一个。三段训练参数、loss 和两份 run manifest 改名保留。本次 28 份 LoRA 的 safetensors 头部均可读，每份 600 个张量；未重新扫描所有张量有限值。
- `checkpoints/building_wan/` 保留 A100 历史的 39 份权重，不与当前单轨结果混用。
- `outputs/validation/9.28/` 有 5 个阶段对比视频。
- `outputs/validation/validation_all_single_orbit/` 有基础模型及全部 28 份权重的 29 个视频；元数据记录 2026-09-29 17:08:36（Asia/Shanghai）全部完成，参数为 384×384、81 帧、seed 20260924、30 推理步、CFG 5、18 fps。
- 全部验证目录已有 `_review/` 截图、拼图和 v1 像素指标。v1 前景占比计算有分母问题，应标为历史诊断；v2 写入独立目录，不覆盖旧结果。

以上视频数量与元数据核对不替代本次重新解码，也不代表视觉质量已接受。

#### 3. 配置与步数口径

| 项目 | 原训练 | 后续续训 / 当前脚本默认 |
|---|---|---|
| 物理 batch | 2 | 1 |
| 梯度累积 | 2 | 4 |
| 有效 batch | 4 | 4 |
| 数据 worker | 2（保存参数） | 0 |
| 分辨率 / 帧数 | 384×384 / 81 | 相同 |
| LoRA rank / 学习率 | 16 / 2e-5 | 相同 |
| 计划训练长度 | 8 epochs | 相同的总样本预算，跳过此前预算 |

`step-N` 和 `loss.csv` 的 step 是 dataloader batch 计数，每个物理 batch 增加一次，并不是梯度累积后的 optimizer update 数。改 batch 后不能只用 `N × 当前 batch` 推算累计样本。

续训使用 `--lora_checkpoint`，恢复 LoRA 权重；不恢复 optimizer、scheduler、RNG、未提交的累积梯度或相同 shuffle 顺序。跳过 batch 表示近似样本预算续跑，不是精确恢复训练状态。

#### 4. 训练完成状态：待进一步核实

此前文档报告“2026-09-29 02:25 自然完成 8 epochs，最后 step-11200”。保留这一历史报告，但本次不能独立确认正常结束：

- 最高现存权重是 step-11200。
- 最后一段 loss 从 3601 到 11562，共 7962 行。
- 最后一段参数为 batch 1、initial 3600、skip 6000、1992 样本、8 epochs；按当前引擎语义，耗尽配置预算应到 `3600 + (1992×8 - 6000) = 13536`。
- 保留日志尾部停在 523/1992，没有独立成功退出记录；不存在历史 `training_completion.json`。

这些不一致可能来自日志/产物缺失或实际运行差异，不能推断已经完成，也不能据此认定某次崩溃。不得自动补训。今后的项目训练入口仅在引擎正常返回、最终保存完成后写 `training_completion.json`。

#### 5. 已知故障与修复范围

- 原训练在日志 batch 2742 发生 `free(): invalid next size (normal)`。这是原生内存 abort 记录，未见 GPU OOM 报错；根因未确认。
- worker 改为 0、batch 改为 1 后仍记录过 `free(): invalid next size (fast)`；不能声称 worker 0 已消除故障。
- LoRA 被误传给 `--resume_from_checkpoint` 的 600 unexpected keys 问题已通过 `--lora_checkpoint` 修复；该参数也不提供 optimizer 状态恢复。
- 本次修复平铺后的续训默认路径、累计样本/batch 换算、项目进程识别、Python 传递、启动失败报告和新输出目录隔离。
- 当前训练/续训/验证入口共享 launcher 锁；Python 验证依据解析后的 run 参数加锁，缩写参数同样受保护。旧进程仍需检查。其他绕过入口的命令不受该锁协调。
- 当前 Python 验证预检不写输出目录；只在用户明确要求 `--run` 时保存配置及生成视频。

#### 6. 历史 T2V 待办

当前优先事项以本文件前面的 P01 / VACE 接收检查为准；下列待办属于历史训练与采集器维护，不触发自动训练或推理。

1. 补齐训练终态证据与源 OBJ 身份对应关系，核实已有预算和数据防泄漏。
2. 基于已生成视频做人工检查和多 seed 对比，选择 checkpoint，避免自动选最后一份权重。
3. 评估逐栋 prompt 时设计新缓存，不复用共享 context。
4. 如维护历史采集器，先恢复并审查缺失的扫描器源代码，落实“冻结一次、切分冻结 mesh、无额外变换地渲染三元组”。当前 VACE 读取独立 BuildingFiller 包，按 P01 交接方案实现。

数据、模型、缓存、已有权重和输出保持默认只读。新实验使用独立输出目录。Windows workspace 文件保持不动。

#### 7. 本轮复审问题已修正

复审发现并修正：验证缩写参数绕过锁；打乱分组下短 batch 的样本预算推断；暂停等号参数解析。短 batch 的局部 epoch 游标现在拒绝猜测，完整 epoch 边界仍可换算；当前 1992 样本、batch 1/2 的历史换算不变。

补测发现 scj Python 的 os/signal 没有 pidfd 接口；停止入口改为使用系统 Python 的 pidfd 控制，重复核对进程启动时间和项目命令。通过临时 CPU 进程验证了只记录不终止、两种输出参数的暂停/终止、身份不匹配拒绝发信号，以及缩写验证命令在锁被占用时拒绝启动。以上早期代码审计未运行正式 GPU 训练/推理；随后获授权的 GPU 诊断见下一节。

权重头部预检改为 safetensors NumPy 后端，不加载 PyTorch，非法游标在打开权重文件前拒绝。补充严格退出码测试，避免把 native abort 当作正常的参数拒绝；正式训练的原生崩溃根因仍未确认。

#### 8. 2026-10-14 至 15：真实 GPU 诊断

此前用户授权诊断并选择跑完剩余 2336 个 batch；最新停止和清理要求已覆盖此前继续运行的授权，不得自动续跑。
GDB 基线从 step-11200 续跑，在新增第 166 个 batch 后（loss step 11366）
触发 SIGSEGV，退出码 255；检测位置为 UnsafeViewBackward0 析构/计算图释放。
该基线已结束，原始权重和历史输出未覆盖。

2026-10-15 独立 Valgrind 主机内存检查覆盖 196 个真实 batch，报告 0 个
内存访问错误；按诊断计划主动停止，退出码 143，不算完成训练预算。
CPU 运算校验 120 秒退出 0，8 GiB memtester 一轮完整通过；这些范围内未发现
硬件错误，不能据此排除所有硬件故障。主机为 i9-14900K，微码 0x12f。

同日全量抽取缓存：1992 个 latent 均为 FP32，shape (1,16,21,48,48)，
全部有限且不携带梯度；共享 BF16 context 也有限、shape (1,512,4096)。
GPU memcheck 实际覆盖 4 个完整 batch / 一次累积更新，报告 0 个内存错误；
因开销较大主动停止，原计划 8 batch 未完成。固定种子普通反向 256-batch
对照正常结束，说明故障并非每次必现。

项目入口新增可选 WAN_SERIAL_BACKWARD（默认 0）与 WAN_TRAINING_SEED。
串行完整预算测试于 10-15 06:07（Asia/Shanghai）结束：2336 个连续 batch，
logger step 11201–13536；loss 全部有限，末值 0.00538101838901639。
6 份新权重各 600 个 BF16 张量均有限，键名和形状与来源一致。
GDB 明确记录 Python exited normally；旧调试命令随后因 py-bt 不可用返回 1，
这是调试器误报，已与 Python 正常退出证据分开核对。新版 scripts/wan_gdb.py
已修复此误判；正常退出、Python 错误、SIGABRT、SIGSEGV 有 CPU 集成回归。
该 GPU 长测启动早于 GDB 修复，不能说已使用新版 helper 验证。

按用户要求，已删除完整串行测试及两轮串行短测的 3 个输出目录、8 份权重、
对应日志和临时监督脚本，共 350824306 bytes；仅保留文档结果摘要。
历史平铺 28 份权重、缓存、验证视频和非串行崩溃证据保留；step-11200
SHA256 仍为 4a085810854b550cdd912e3edebfbe74f4d9229dc67abd623fe84dc002743161。
核对清理前后均无训练进程，tmux 诊断会话已结束，没有重启任何 GPU 作业。

一次完整预算未复现不证明串行反向根治故障；首次非法写入未定位，根因仍未
确认。历史正式训练的终态也不能由本次独立 weights-only 诊断补证。
详见 [原生崩溃诊断](docs/NATIVE_STABILITY_20261014.md)。
<!-- RESTORED_HISTORY_END -->

<a id="update-20261023"></a>

## 二、2026-10-23：阶段更新与当前资料补全

下面继续保留357b09f阶段补充的结果、参数和操作说明。该阶段曾把历史移到归档、部分原文页改成导航；这一文档组织做法已由第三节的用户更正取代，实验事实和既有检查结果保留。

<!-- RETAINED_UPDATE_BEGIN -->
### 当前项目状态

核对日期：2026-10-23（UTC+09:00）。最新正式实验已结束；此次仅更新项目Markdown。实验入口统一在 [experiments/README.md](experiments/README.md)。

#### 1. 当前可确认的成果

| 实验 | 已完成范围 | 可读证据 |
| --- | --- | --- |
| Pilot8 Base | 8栋×81帧，每栋4项可视化 | [结果](runs/vace/test/) |
| Pilot8 Composite | 8栋CPU硬边界回贴，每栋3项结果 | [结果](runs/vace/composite_check/) |
| P04/P06 LoRA17 | 300真实更新、两例各150、6次17帧比较、100/300权重 | [run](runs/vace/lora_roof_smoke/run_20261020_165237_150325_2048720/) |
| Pilot8 LoRA81 | 八例81帧、32项成果，复用Base | [run](runs/vace/lora300_eval81/run_20261020_194300_145372/) |
| Complex12 Rev1 | C/U/S各300，60轨迹、4860PNG、12视频、12总览 | [完成状态](runs/ComplexSingleOrbit_Rev1_Pilot_20261022/progress.json) |

Complex12最终状态为complete。源记录完成时刻2026-10-23T02:59:37+08:00，换算本页时区为2026-10-23T03:59:37+09:00。旧记录自身时区不改写。

#### 2. Complex12实验身份

物理run：outputs/ComplexSingleOrbit_Rev1_Pilot_20261022/。数据来自data/buildingfiller_import/Complex12/BuildingFiller_Complex12_512_Rev1_20261022/，使用Rev1的accepted索引。

- 训练：CS01/03/05/06/07/09/10/11；验证：CS02/04/08/12，未参与训练或检查点选择。
- B为Base；L为旧P04/P06 LoRA-300迁移参考；C/U/S从共同新初始化出发，各自新AdamW、相同采样和随机序列。
- C为原目标；U均匀增加缺损区权重；S增加结构带权重。U/S总额外权重相等。
- 17帧连续窗口训练，81帧整轨推理，512×512、16FPS、30步、CFG5；训练seed20261022，推理seed20261018，LoRA scale1。
- 只比较各组step300；100/200仅恢复点。预测没有回贴、调色或强制闭环。
- 冻结配置ID：e42ab127a6625942953bea743e31b89fc8e00dcd6604fdd3ac61b5935561c495。

完整参数、样本源号、损失映射、实际耗时/显存见 [Complex12实验页](experiments/vace/complex12_rev1/README.md)。

#### 3. 效果结论与证据边界

C相对Base的验证缺损MAE降低64.21%。S相对U验证MAE降低1.80%、结构Sobel降低0.19%；验证均值优势集中于CS12，其余三栋S的MAE略差于U。S的保留区变化及全图闭环误差高于C/U。

CS02、CS03、CS10的大黑槽/黑洞持续改善；CS04、CS06、CS09、CS12仍有细折线、弯曲交界或浅凹。CS07的S在B010附近有小灰斑。已查看60条轨迹的连续帧图及关键帧，不等同于实时高频闪烁测量或三维几何验证。

旧P04/P06是LoRA17的训练题；Complex12 CS06为源1251，不能混同旧P06源1848。CS09–CS12只代表复杂屋顶背景下局部屋面/邻墙补全，跨屋脊挑战主要看CS06。

#### 4. 环境、目录与历史T2V

当前项目与Python均位于本服务器；Python3.10.13、torch2.11.0+cu128、DiffSynth2.1.5、PEFT0.17.1。GPU为单张A6000；历史显存读数不能当作当前空闲容量。

Complex12源码已归到experiments/vace/complex12_rev1/scripts/，原run/scripts为兼容链接，原resume.sh不变。源码位置与结果位置分离，新想法按 [目录约定](docs/PROJECT_STRUCTURE.md) 创建。

历史A6000 T2V保留28份LoRA、29个比较视频和1992个.pth样本缓存；A100目录保留39份LoRA。A6000最后loss step11562、最高权重11200与推算预算末步13536不同，完整8 epochs自然结束仍待证实。logger物理batch步号不能当optimizer更新数。

#### 5. 未解决事项及停止边界

- B/CS04保存完整81帧后原生退出−6；独立验证有效输出后复用，没有重跑。原生退出根因未确认。
- 挂载恢复后C从保存的40次更新续至300；后续U/S各300。已成功轨迹未重复运行。
- 单轨T2V尚缺源OBJ级身份映射的完整泄漏核查与可靠训练终态证据。
- 扫描器src/及两份GUI工作流源文档缺失，不能据此安装运行历史GUI。
- 文档中记载的Claude默认模型字符串不是服务可用性证明；本次没有调用外部worker/API。

当前没有待自动继续的GPU任务。报告提出的配对重复实验只是建议。完整结果从 [00_看结果](runs/ComplexSingleOrbit_Rev1_Pilot_20261022/00_看结果/README_从这里开始.md) 打开；过程快照见 [历史索引](docs/DOCUMENTATION_INDEX.md)。
<!-- RETAINED_UPDATE_END -->

<a id="history-repair"></a>

## 三、2026-10-23：恢复原文件内的持续历史

用户明确要求长期MD保留“从以前到现在”的更新。先前仅保留当前摘要、让读者另找归档的处理不符合要求；本次将上述旧正文直接恢复到原文件，同时保留后续更新，没有回退实验结果或把完成状态改回执行中。

以后在本文件按日期追加阶段进展、失败与修复、参数变更、结论和核查范围。需要纠正旧结论时，说明原判断、后来的证据及新结论；原记录继续保留。可以在顶部维护简短状态和阅读索引，不能用摘要或归档链接替换历史正文。

本次修复依据原文件备份及Git记录恢复，没有补造新的运行经历；原数据、权重、视频、指标、冻结报告和现有非Markdown工作保持原样。此次检查与恢复范围见[文档索引](docs/DOCUMENTATION_INDEX.md)中的后续补记。

## 四、2026-10-24：Complex12独立报告与持续交付约定

本次补记采用UTC+09:00；原运行日志的UTC+08:00时间保持不变。本次工作是完成实验的文档交付，未启动GPU任务。新增 [upload目录](docs/reports/README.md) 和 [Complex12详细报告](docs/reports/20261022_Complex12_Rev1_十二栋单轨实验报告.md)，便于用户单独复制MD回家分析。

报告依据冻结run中的resolved_config、共同采样表、C/U/S更新记录、worker完成/退出记录、指标CSV和既有连续帧视觉记录编写。正式完成状态仍为C/U/S各300更新、60条81帧、4860张预测、12视频及12总览。报告保留B/CS04退出−6但完整成果经独立检查后复用、C从update40恢复optimizer/RNG等经过，没有把异常改写为从未发生。

当前结论：C对B的缺口MAE在训练/验证集分别降低71.00%/64.21%；S对U的验证缺口MAE仅降低1.80%，四栋中仅CS12更好。S相对C的验证保留区MAE和全图闭环误差分别增加4.35%/20.38%，复杂屋脊仍有亮缝、折面和凹槽。建议先验证C/U/S多训练种子下的配对收益是否稳定；该建议未执行。

用户新增持续要求：每组实验结束都在upload保留对应的完整报告，正文自包含关键参数、结果、局限和下一步；同日同步根长期MD、对应实验README与报告索引。保留所有既有历史，旧数据、权重、媒体和冻结run报告维持原位。报告整理不等于自动传输或下一轮实验授权。


## 2026-10-26：OriginalHard 已有权重评测启动快照

核查时间：2026-10-26T01:27:12+09:00。用户已授权对上传的 OriginalHard 使用已有 B/L/C/U/S 跑完整 81 帧，并要求“旧的相同的就不用跑了”。本轮新增训练更新为 **0**，C/U/S 沿用已完成的 Rev1 step300，L 为旧 P04/P06 参考。

新实验入口：[OriginalHard](experiments/vace/complex12_originalhard_eval/README.md)。真实 run：`/mnt/windowsE/chuanjun/building_wan/outputs/vace/complex12_originalhard_eval/run_20261026_012033`。源码位于 experiments/vace/complex12_originalhard_eval/scripts，旧大结果保持原位。

逐帧核对后，CS01–CS08 的 GT/Damaged/Exact/结构图及相机记录与旧版一致，五方法共40条预测已解码后链接复用；CS09–CS12 的缺损不同，新增20条推理。最终展示60条，其中40条复用、20条新推理。新缺损中的CS09/10/11来自旧训练身份，CS12来自旧验证身份；应单独汇总四栋及3/1子组，不能称为十二栋新建筑泛化。

此刻 runner PID 1678408 实际存活，tmux 为 complex12_rev1:originalhard81；状态 running，当前 infer_L_CS09，有效轨迹 41/60（复用40，新推理1）。这是一条运行中快照，不代表全部推理、媒体或视觉结论已经完成。

推理保持512×512/81帧/16FPS/30步/CFG5/seed20261018及Rev1实际文本；GT仅用于后评测，原始预测不回贴。最终按原约定交付12视频、12总览、分身份及困难样本指标、中文结论和upload独立报告。下一步是继续现有队列和复核，不追加训练。


### 2026-10-26 后续交接：用户要求启动后即可结束对话

用户进一步明确“跑起来就行，就可以结束这轮对话了，不需要实时监控，我在vscode的tmux能看到过程即可”。01:31:02（UTC+09:00）核查时，runner与C/CS09 worker实际存活，C去噪17/30，40条复用、2条新增已完成；VS Code所连tmux客户端位于complex12_rev1的originalhard81窗口。

按此要求结束本轮主动跟踪，保留既有队列继续运行。队列包含剩余推理、统一指标、12栋视频/总览和复核图；计算结束状态为awaiting_visual_review。详细视觉分析、最终中文结论、upload实验报告和完成文档需下次接手核对真实产物后补齐，不能将本轮“已启动”写成“实验已全部完成”。长期文档的历史正文和旧实验产物继续保留。


## 2026-10-26：OriginalHard 完整轨迹复核与结果收尾

复核记录：2026-10-26T02:41:09+09:00（UTC+09:00）。本次接手已核对20个新worker退出0、40条复用，共60条81帧/4860 PNG，12视频/12总览和统一指标均完成；用户要求审查困难结构效果后，逐段查看CS09–CS12全部81帧联系图及六个原尺寸问题帧。新增训练更新0，本次没有启动新GPU任务。此前启动/待复核快照按原文保留。

run：`/mnt/windowsE/chuanjun/building_wan/outputs/vace/complex12_originalhard_eval/run_20261026_012033`。直接观看入口：[00_看结果](runs/vace/complex12_originalhard_eval/run_20261026_012033/00_看结果/README_从这里开始.md)；完整可携带报告：[OriginalHard已有权重评测](docs/reports/20261026_Complex12_OriginalHard_已有权重评测报告.md)。最终结论在run的00_看结果/最终实验结论.md，核查后progress更新为complete。完成指执行和报告完整，不表示补全质量全部合格。

CS09、CS11明显改善；CS10连接面/折线仍错，C的MAE最低；CS12错误折面及首尾形状差异明显，旧L反而最好。新缺损四栋B/L/C/U/S的MAE为0.069922/0.036078/0.036619/0.036443/0.035899。S比B降低48.66%，但比C/U只低1.97%/1.49%；S相对C保留区变化增加4.17%、全图闭环误差增加13.78%，不能称S稳定胜出。CS12的S首尾缺损区误差0.126121，L为0.029390。

身份不能混淆：CS01–CS08输入不变且五方法复用；CS09/10/11是旧训练建筑新缺损，仅CS12为旧验证建筑新缺损。不是12栋全新建筑泛化，不能用完整8/4均值掩盖困难4栋。视觉结论来自连续静态帧与原尺寸图，视频有程序全帧解码证据，本次未做实时播放或量化高频闪烁。

下一步建议调整为固定VACE骨干、普通C和总预算的数据覆盖对照，加入更丰富跨屋脊/屋墙连接缺损并按家族隔离验证，再判断几何/Depth是否必要。这一建议来自新的CS10/12失败证据，未启动；旧Rev1的多种子S建议和历史依据保留。

收尾实测：2026-10-26T02:42:50+09:00，progress=complete；60轨迹/4860 PNG与12总览可读，12视频完整解码证据齐全。298项CPU回归（57.214秒）及9项专用检查通过；详细检查见文档索引和run/logs/final_review.done.json。


## 2026-10-26：C_mix 固定配比实验启动与后续交接

核查时间：2026-10-26T22:26:41+08:00。用户授权一组普通C_mix的300更新、16条81帧推理及配对指标/视频，随后要求确认训练启动即可结束对话，视觉复核和最终报告等待另行通知。当前running，已记录33/300次真实优化器更新、推理0/16；这不是完成或效果确认。

实际run：`/mnt/windowsE/chuanjun/building_wan/outputs/vace/complex12_cmix_pilot/run_20261026_222008`。研究入口：[C_mix](experiments/vace/complex12_cmix_pilot/README.md)，观看入口：[00_看结果](runs/vace/complex12_cmix_pilot/run_20261026_222008/00_看结果/README_从这里开始.md)。tmux为`complex12_rev1:cmix_pilot`（%2），runner PID 2179781，GDB worker PID 2179822。

从旧Rev1 shared_initialization及原始VACE开始，新AdamW，普通C损失与参数不变。旧300行顺序/窗口/随机字段保留；局部Random(20261026)按CS09/10/11抽20/14/16行Hard，合计Rev1 250/Hard 50。验证CS02/04/08/12任何版本不入训练。条件缓存按版本、建筑、窗口隔离；合法零scheduler权重计数、不重抽不补步。两版改变了缺损位置与连接线索，不是同一缺口单纯扩大。

队列依次完成300更新、Hard CS09–12和Rev1 CS01–12共16条/1296原始PNG、原指标与分组/逐栋新旧变化、Rev1退步项、32视频和六张固定问题帧。旧C结果复用；Hard CS01–08展示复用新Rev1；不重跑B/L/U/S。计算结束标记awaiting_visual_review，用户通知后再进行完整视觉复核、run中文报告和同内容upload报告。当前不提前写效果结论。

本轮9项专用CPU检查通过（0.658秒），298项项目CPU回归通过（50.410秒），规定shell语法/Python编译与差异检查通过；没有额外GPU试跑。旧run、数据、第三方引擎及19项无关工作区修改保持原样。冻结配置ID：`386098b4cc71d7a446b5d2dcba635e8a8a3142dcaa3e6bd8629299406fb0c545`。


## 2026-10-27：C_mix 完整评测、视觉复核与收尾

日期采用UTC+09:00；计算和媒体于服务器2026-10-26T23:43:28+08:00完成，即2026-10-27T00:43:28+09:00。用户随后通知执行此前约定的复核、报告和文档/Git收尾。此前启动快照不删除。

- 实际run：`/mnt/windowsE/chuanjun/building_wan/outputs/vace/complex12_cmix_pilot/run_20261026_222008`；[直接看结果](runs/vace/complex12_cmix_pilot/run_20261026_222008/00_看结果/README_从这里开始.md)，[完整可携带报告](docs/reports/20261027_Complex12_C_mix_混合训练与配对评测报告.md)。
- C_mix从Rev1共同初始化和新AdamW执行300真实更新，不是旧C继续训练；实际250次Rev1/50次Hard（CS09/10/11为20/14/16）。合法scheduler零权重为Rev1 4步/Hard 3步，照常计数、没有补步；优化器最终step范围[300,300]。
- 原训练8栋CS01/03/05/06/07/09/10/11、验证4栋CS02/04/08/12不变。512²、17帧训练、rank/alpha16、lr5e-5、普通C；300表的原随机/窗口字段不改。变化为缺损位置和连接线索，不是同洞扩大。
- 新推理先Hard CS09–12四条，再Rev1十二条；16×81帧、1296PNG、32视频均完成。每条seed20261018、30步、CFG5及旧VAE/提示词；GT不进推理，不回贴、不替换080。旧C两版结果直接复用，没有重跑B/L/C/U/S。
- 本run的1训练+16推理+1CPU评估worker全部一次START、EXIT 0，无实际恢复/重试。训练约27分06秒，计算至媒体墙钟80分26秒；训练/推理PyTorch峰值allocated约15.139/17.143GiB。
- 16条完整000–080序列按连续联系图复核；6固定问题图和新增Rev1 CS10/B020按原512内容复核。没有冒充实时视频播放、定量闪烁或三维验证。

结论：Hard训练三栋平均MAE−1.62%，但Sobel+7.86%；CS10 MAE−4.07%/Sobel+12.06%，关键连接仍错。Hard验证CS12 MAE−1.78%、MSE+9.65%、Sobel+5.01%，缺口闭环0.115625→0.117000，形状/首尾未解决。Rev1训练MAE+158.67%，验证均值−0.68%，但10/12栋MAE退步；CS10新增百叶/栅格状条纹，MAE+1199.74%。16输入known MAE及全图首尾误差均上升。

当前决策：保留旧C参考，不将本轮C_mix视为替代权重。结论只适用于250/50固定预算；Hard CS10仅14行且2行零时间权重，Hard唯一未训练建筑CS12只是开发验证。下一项仅建议当前入口纯Rev1对照复现（300更新、Rev1 CS10与Hard CS10/12三条推理），先定位显著退化来源；尚未授权/执行下一轮。所有历史数据、权重、原始预测保持不变。


## 2026-10-27：Orbit17线性/循环配对实验已启动

核查时间：2026-10-27T20:16:32+09:00（UTC+09:00）。用户已授权线性组和循环组都执行，并要求确认实际开始训练后结束本轮对话。当前status=running，C_lin17已完成22/600次真实AdamW更新，C_ring17为0/600（待串行执行），推理0/40；日志已有有限loss及参数实际变化。这是启动快照，不是两组完成或效果验证。

固定run：`/mnt/windowsE/chuanjun/building_wan/outputs/vace/complex12_orbit17_pair/run_20261027_200842`。专用源码与说明：[Orbit17实验](experiments/vace/complex12_orbit17_pair/README.md)；[结果导航](runs/vace/complex12_orbit17_pair/run_20261027_200842/00_看结果/README_从这里开始.md)。tmux=`complex12_rev1:orbit17_pair`（%3），runner PID 2469437，GDB worker PID 2469491；源码提交`1a82bd5`。

两组均只用Rev1训练8栋CS01/03/05/06/07/09/10/11，验证CS02/04/08/12不变；Hard只评测。普通C、原VACE骨干、共享初始LoRA与各自新AdamW，rank/alpha16、lr5e-5、17帧、BF16骨干/FP32 LoRA等原设置保持。线性窗起点0–63，循环窗起点0–79按模80取17帧，080不入训练；跨界先同步取完整17帧再编码。原线性前300行保留；后300行用局部Random(20261027)，循环起点另用Random(20261028)，其他随机字段逐行配对。合法零scheduler权重照常计数，不重抽补步。

已启动的同一队列包含：线性0→300、四条81帧复现探针与CPU提前核对、完整状态恢复线性301→600、循环0→600、循环300四条探针、两组600各16条正式预测，最后统一CPU评测和视频。提前核对保留复现证据，不因主观效果选择性取消循环组。总预算两组各600、40条81帧、3240原PNG；计划48视频、7固定问题图和4张七行探针总览。旧C两版原预测直接复用，无新增B/L/U/S/C_mix推理。

本次实测14项Orbit17专项CPU检查通过（1.466秒），298项项目CPU回归通过（50.203秒），规定shell语法/Python编译及git diff --check通过；没有额外GPU试跑。准备时覆盖图首次因服务器缺少matplotlib失败，随后改用现有Pillow生成并通过；没有安装依赖，未重复GPU任务，prepare.log保留实际错误与后续成功。旧run、原始数据、模型、第三方源码及19项既有无关工作区修改保持原样且不纳入本轮提交。

每10更新保存完整恢复状态，300/600保存LoRA，300另保留恢复点；两组状态独立。缓存按版本/建筑/完整有序frame_ids/编码设置区分，放在新run。自动队列完成后标记awaiting_visual_review；之后按用户通知进行完整轨迹视觉复核、run最终中文报告及upload同内容便携报告。此时不能预先宣称循环优于线性，也不能把视频解码当人工播放或三维验证。新预算、配比或模块不自动展开。


## 2026-10-29：Orbit17配对实验复核与最终报告完成

复核收尾记录时间：2026-10-29T01:08:32+09:00（UTC+09:00）。计算于2026-10-27T23:41:29+09:00结束，用户随后通知复核/报告收尾；10月28日至29日完成本次复核。实际run为`outputs/vace/complex12_orbit17_pair/run_20261027_200842`。两组各600真实AdamW更新、40条81帧/3240原PNG、48视频、7固定问题图和4张最终七行探针总览齐全；另保留4张早期探针图与1张覆盖图。45个队列worker均单次启动、EXIT 0；线性300→600为计划内完整optimizer/RNG恢复，循环连续0→600，没有失败后回放或新增GPU任务。

[详细便携报告](docs/reports/20261029_Complex12_Orbit17_线性与循环窗口配对实验报告.md)；[直接看结果](runs/vace/complex12_orbit17_pair/run_20261027_200842/00_看结果/README_从这里开始.md)。

两组仅用Rev1训练8栋、验证4栋不变，Hard只评测；普通C、共同初始LoRA与新AdamW、600预算相同。线性起点0–63，循环模80起点0–79，完整17帧同步读取后编码，080不训练。原线性前300行保留，扩表seed20261027、循环起点seed20261028，其他逐步随机字段配对。每组600中12步合法零时间权重按表计数，不补步。循环600有127个跨界窗，跨训练8栋的000/079曝光139/135，线性为7/15。

同为600更新，ring对lin在16输入中MAE 13个改善、Sobel 10个改善，但known MAE 12个退步、全图首尾MAE 15个退步，Hard四栋缺口首尾全部退步。四组MAE变化分别为Rev1训练−7.73%、验证−2.68%、Hard训练身份三栋−11.98%、Hard验证CS12−12.56%；不能写成循环普遍解决闭环。

Hard CS12旧C/lin600/ring600缺口MAE为0.056055/0.023890/0.020890，主要错误折面明显缓解；缺口首尾为0.115625/0.017480/0.018376。两组600均改善，预算贡献不可归于循环独有。Hard CS10/B024连接仍错，B058局部有改善；ring相对lin MAE−17.07%仍不代表结构修复。Rev1整体均值改善，ring相对旧C仍有CS01/06/08/10四栋MAE退步；未见前轮C_mix CS10大面积条纹。lin300四探针对旧C的MAE差在±0.72%内，为近似复现，不是逐bit复现。

本次CPU完整解码3240原PNG、48条视频及16张展示PNG；全部40条000–080通过连续静态联系图复核（缩略内容），7张固定问题图按完整512内容检查。没有实时视频播放、定量闪烁或三维验证，不能把文件可读写成模型效果全达标。原evaluate.done的待复核状态与既有启动正文保留为历史，当前交付状态以progress和logs/final_review.done.json为准。

下一步仅建议第二训练随机序列的600更新线性/循环配对复验，检验像素收益与首尾代价是否可重复；尚未执行或排队。Hard未训练建筑仅CS12，是开发验证，不能夸大泛化。旧run、权重、原始数据/预测和已有报告保持不变；本次收尾不自动开启任何训练、推理或新模块。


## 2026-11-09：0号建筑点云原版VACE单次基线准备

记录时间：2026-11-09T02:20:32.991939+09:00。用户明确授权仅一次原版VACE推理，要求确认实际GPU推理后立即结束会话，不等待完成。本节为启动前准备快照，不是完成或视觉效果结论。

- 研究入口：[0号点云基线](experiments/pointcloud_vace/0_v2_base/README.md)；独立run：`/mnt/windowsE/chuanjun/building_wan/outputs/pointcloud_vace/0_v2_base/run_20261109_021750`。专用源码在experiments/pointcloud_vace/0_v2_base/scripts/run.py，复用既有官方VACE加载与参数适配，不改第三方核心。
- 输入为data/pointcloud_vace/0_v2的src_video.mp4、src_mask.mp4、prompt.txt；两视频完整解码均81帧832×480/16FPS，时间戳逐帧一致，mask严格0/255且白区全部对应RGB127。原始英文prompt要求离散稀疏彩色点，逐字使用；negative为空、无扩写，无输入修复或mask重制。
- 一次整序列masked video editing：Wan2.1-VACE-1.3B原始官方权重，无LoRA/训练/旧T2V缓存，30步、CFG5、seed20261018、shift5、VACE scale1、BF16、tiled VAE、full memory。Python为/home/shi/miniconda3/envs/scj/bin/python。启动前NVML没有其他GPU进程，RTX A6000可用；nvidia-smi命令及pynvml模块缺失，已使用项目既有ctypes NVML检查，不安装依赖。
- 独立后台父进程监督唯一worker，不重试。日志run.log、实际参数config.json、prompt副本、输入绝对路径及SHA256、run.pid/worker.pid、status.json和最终exit.json自动保存。sampling_started.json只在首个扩散步骤完成且CUDA同步后生成。
- 正常结束先保存raw_vace.mp4及81张raw_frames原始PNG，后尝试input_mask_raw.mp4及五张比较PNG；原始结果不回贴、不被可视化覆盖。无未填灰原始观测视频，不将src_video冒充完整原始视频。
- 本次只启动；是否生成分离点、是否实心墙、漂移/闪烁和已知点变化均待后续查看。未生成完成报告，不宣称模型效果成功，不启动第二次推理。旧实验run及既有无关工作区修改原样保留。

只读进度：`tail -n 40 /mnt/windowsE/chuanjun/building_wan/outputs/pointcloud_vace/0_v2_base/run_20261109_021750/run.log`；状态：`cat /mnt/windowsE/chuanjun/building_wan/outputs/pointcloud_vace/0_v2_base/run_20261109_021750/status.json`。最终视频与exit.json仅在对应阶段实际完成后出现，不通过重新执行入口查看状态。


### 2026-11-09 后台派发快照

2026-11-09T02:22:09.011787+09:00：输入与pipeline CPU预处理检查通过，官方VACE/T5/VAE及tokenizer完整SHA核验通过；298项项目CPU回归通过（62.672秒），父进程成功/原生异常/普通失败三项模拟检查、规定shell语法/Python编译及diff检查通过。实际启动独立session 3508602，后台父PID 3508602、worker PID 3508606，stdin为/dev/null、stdout/stderr重定向run.log；run.pid与worker.pid已落盘。此快照仅确认后台派发，采样验收看本run的sampling_started.json及run.log中的真实diffusion_sampling步数；退出与效果仍待实际完成。用户要求一旦确认实际GPU推理就停止主动跟踪，因此不在本轮等待完整结果。


## 2026-11-09：0号建筑点云基线完成复核与报告

核查时间：2026-11-09T03:02:26.659705+09:00。此前“后台派发/待复核”是历史快照，本次用户要求报告后已核对真实结果。固定run：`outputs/pointcloud_vace/0_v2_base/run_20261109_021750`。原版Wan2.1-VACE-1.3B、无LoRA，单次81帧832×480/16FPS、30步/CFG5/seed20261018/shift5/VACE scale1，训练0、重试0；worker返回0，东京02:27:48（服务器01:27:48）结束。总耗时339.2228秒，allocated/reserved峰值18.3960/31.0273GiB。

[详细便携报告](docs/reports/20261109_0号建筑点云_Wan21_VACE原版基线_实验报告.md)覆盖实际输入、原始prompt、模型及组件哈希、条件参数、后台流程、时区、资源、逐帧段观察和局限。本次重新完整解码81原PNG与两视频，静态联系图覆盖全部000–080建筑区域，原像素局部检查000/020/032/047/060/080。实际效果：生成暗底密集点阵/网格面，与稀疏观测点失配；已知点重绘；输入000/080及mask完全相同，原预测白区首尾MAE75.957650/255。全81已知区像素加权MAE2.409225/255，仅作保留程度检查，非GT恢复指标。

交付完成不表示点云补全达标。未实时播放、未量化闪烁/三维漂移，缺完整GT；不能将点纹理等同三维点恢复。原运行时status和日志保留，本次报告复核记录新增在`outputs/pointcloud_vace/0_v2_base/run_20261109_021750/report_review_20261109_024727`。没有新GPU任务。以后每组实验完成或失败收尾均主动在upload生成报告并同步长期MD；启动即结束任务在后续确认完成/接手时补齐，不为报告监控或重跑。


## 2026-11-09：0号建筑点云V3三墙对照启动准备

快照时间：2026-11-09T17:52:02.437838+09:00。用户已明确授权本组仅一次原版VACE视频补全，并要求确认本run第1/30步完成或sampling_started.json生成后立即结束会话。实际输入与V2是不同文件，V3保留A/B选区、只增加C墙约5.72米空区（米制尺寸为用户描述，未独立测量）。无新增训练/LoRA/参数搜索授权。

研究入口：[V3三墙实验](experiments/pointcloud_vace/0_v3_base/README.md)；本run：`outputs/pointcloud_vace/0_v3_base/run_20261109_175027`。已有解压输入与data/pointcloud_upload/0_v3_input.zip的三个成员逐字节一致；视频SHA256前16位16eb946b679a056a，mask前16位db445e937f7f0e9a。两视频均81帧832×480/16FPS、逐帧时间戳对齐；mask严格0/255、白区对应RGB127，提示词为包内原文且与V2字节相同。V2白像素移除0，新增C白像素跨81帧合计487026，新增区域外RGB变化0；000/080输入和mask相同。

代码只在experiments/pointcloud_vace/0_v3_base/scripts/run.py做prepare适配，worker/采样/保存/supervise与V2相同；正式model与inference字段已与V2 run_20261109_021750/config.json逐项相等：原版Wan2.1-VACE-1.3B、无LoRA，seed20261018、30步、CFG5、shift5、VACE scale1、BF16、tiled VAE、full memory，negative为空、无扩写。实际传vace_video和vace_video_mask，080保留真实预测，不分段/抽帧/缩放；无旧训练缓存。

本快照为prepare完成、正式GPU尚未派发；原版权重/T5/VAE/tokenizer完整校验与现有scj/A6000环境检查通过，无其他GPU作业。实际派发身份看本run launch.json、run.pid/worker.pid；第1步完成证据为sampling_started.json或日志completed_steps=1，加载完成不算。后台按V2自动保存raw_vace.mp4、81 raw_frames、三栏input_mask_raw.mp4、日志、配置和真实exit.json。

效果留待输出后复核，不预写C墙补全、A/B点阵或闭环结论；后续完成或明确失败收尾时报告写`upload/20261109_0号建筑点云_V3三墙对照_Wan21_VACE原版_实验报告.md`并登记upload索引。旧V2/mesh实验和原长期历史保留，不重复已成功推理。


### 2026-11-09：V3三墙对照后台派发快照

2026-11-09T17:58:21.608660+09:00：已派发独立session 4037385，父PID 4037385、GPU worker PID 4037389，stdin=/dev/null，日志为`/mnt/windowsE/chuanjun/building_wan/outputs/pointcloud_vace/0_v3_base/run_20261109_175027/run.log`，身份另存本run launch.json/run.pid/worker.pid。本快照记录后台派发，正式采样验收以本run sampling_started.json或completed_steps=1日志为准。实际配置逐项等同V2，V3输入指纹及包内prompt已核验；298项CPU检查通过（51.218秒），规定语法/编译/diff检查通过。用户要求首步完成即结束会话，不等待完整媒体或效果；后台将自动保存本次产物及真实退出，后续再补upload详细报告，不重跑成功任务。


## 2026-11-09：V3三墙对照完成、配对复核与报告

核查时间：2026-11-09T19:04:30.027162+09:00。本组此前准备、派发与首步验收记录继续保留；当前已确认完整结束。run：`outputs/pointcloud_vace/0_v3_base/run_20261109_175027`；[完整报告](docs/reports/20261109_0号建筑点云_V3三墙对照_Wan21_VACE原版_实验报告.md)。一次原版VACE-1.3B视频/mask补全，无LoRA/训练，V2正式model/inference逐项相等；81帧832×480/16FPS、30步/CFG5/seed20261018/shift5/VACE scale1/BF16。worker退出0，东京18:03:56.401结束（服务器17:03:56.401），耗时334.8306秒，allocated/reserved峰值18.3960/31.0273GiB；81原PNG/两视频/五关键帧齐全。

C=V3白区减V2白区，累计487026像素×帧，出现在000–023及070–080；原A/B没有删除，新区之外输入RGB完全相同。V3的C前段为黑底规则点列，回程更暗更碎，旧A/B仍有点阵面片且纹理改变。共同已知区MAE为V2 2.380387、V3 2.470153/255；旧A/B两版输出差66.223931/255，只说明变化不说明改善。

输入000/080及mask相同，V3白区并集首尾MAE46.411138/255，C48.216107，旧A/B41.056499；A/B比V2的75.957650下降45.95%，仍不能宣称三墙闭环解决。新增C在V2不是生成任务，不能把两版C输出差当GT补全质量。

本次重新完整解码两版162原PNG、V3两视频，静态查看全部81建筑区域及9个同帧原像素局部；未实时播放、未量化闪烁/三维漂移，无完整GT。报告阶段没有新GPU任务；运行时status/日志不改，最终复核证据新增于`outputs/pointcloud_vace/0_v3_base/run_20261109_175027/report_review_20261109_185922`。启动Git推送曾超时，原记录保留，本轮收尾同步处理。


## 2026-11-10：天然残缺点云 D 组八视角 Adapter 正式训练启动交接

记录时间：2026-11-10T05:12:38.059111+09:00。用户新授权只实现并启动 D 组，确认首次真实 AdamW 更新后结束会话；八栋开发样例、evaluate.py、A/B/C 对照和视频验证均待训练后另开会话。新实验入口：[D组结构Adapter](experiments/pointcloud_vace/adapter_d/README.md)。

固定 run：`outputs/pointcloud_vace/adapter_d/run_20261110_050724`；独立 tmux `apc2mesh_D_20261110_050724`，启动 shell/随后exec的supervisor PID `129571`。为先登记真实作业身份，启动器使用一次性start.ready放行；放行后无Codex/SSH依赖。GPU worker PID在worker.pid，正式首步凭first_update.json的两组参数改变、AdamW step=1及恢复点保存确认，不能把本段准备快照或模型加载当首步。完整日志run.log、状态status.json、退出exit.json自动记录。

源包apc2mesh_adapter_full_v1.zip已在CRC/数量/任务单可读验证后删除，导入记录为data/pointcloud_vace/apc2mesh_full_v1_import.json。目标目录下有15,881份pointcloud和15,891个mesh文件，完整微调任务与sample-data-organized同级；旧V2/V3保留。仅按候选空间划分.csv中use=train的10,747栋取样，本轮固定3,000栋/3,000更新，seed20261110。原始点云作输入，mesh与一次生成的候选点只给监督；真实互补扫描证据缺失，不虚构真实补充标签。已知/真实补充/弱区分别面积归一，权重1/1/0.3，未知缺口0。首批为11613/Paide、026–042，弱候选38点。

复用V3原版Wan2.1-VACE-1.3B及scj环境，原参数全部冻结；只优化新Adapter142,929参数和VACE self/cross attention q/k/v/o rank=alpha8 LoRA2,949,120参数，共3,092,049。AdamW lr1e-4/wd0/clip1，BF16骨干/FP32增量、batch1/accum1、832×480、连续17帧、gradient checkpointing，原prompt、无旧LoRA。首步后每100步保存完整恢复状态，结束独立保存adapter_final.safetensors和lora_final.safetensors。启动OOM只按任务单依次启用CPU激活卸载、必要时13帧，实际配置与各失败尝试独立记录；首步成功后不自动重跑。

8项专项CPU检查与298项项目CPU回归通过（51.151秒）；计划3,000对点云指纹/解析及mesh配对全部通过，mesh替换不会改变RGB/mask/几何输入。PEFT原地插入接口差异已在CPU联调修正；无额外GPU试跑。包内原渲染入口引用未随包提供的旧路径，本轮训练读取/渲染适配详见实验README，未修改上传脚本或原始点。19项既有无关工作区修改保持原样。

训练完成或明确失败后，按项目规则在upload补详细实验报告并登记索引，同步长期MD；本轮启动交接不等待训练完成，不预写模型效果。只读进度：`tail -n 30 /mnt/windowsE/chuanjun/building_wan/outputs/pointcloud_vace/adapter_d/run_20261110_050724/run.log`。


## 2026-11-10：D组八视角Adapter训练完成，待视频验收

2026-11-10T14:54:28+09:00核查：固定run `outputs/pointcloud_vace/adapter_d/run_20261110_050724` 已完成3,000/3,000次真实AdamW更新、3,000栋use=train建筑，2026-11-10T13:04:49+09:00正常退出0，28382.635秒（7小时53分）。原版VACE冻结，Adapter142929＋注意力LoRA2949120参数；17帧832×480/BF16配置未降级，无OOM或重试。最终两类增量及完整恢复点已CPU读回验证，264个optimizer参数step均为3000；峰值allocated/reserved为15.109656/15.361328GiB。

[训练阶段详细实验报告](docs/reports/20261110_点云D组_八视角结构Adapter微调_训练阶段实验报告.md)已归档。弱目标构造成功165批，当前窗口有效弱区162批（5.4%）、其中有效时间权重159批；真实互补监督0，其余主要为可靠观测区学习。结构上游首次非零梯度在第3步，累计2492批；最终全部24个Adapter/240个LoRA张量改变。该结果证明执行完成，墙面稀疏点、檐口、漂移/闭环效果均尚未验证。八栋推理、evaluate.py及其他对照仍等待用户新授权，本次状态收尾GPU任务0。

完成证据见本run training_complete.json/exit.json及completion_review_20261110_145428/completion_check.json。此前启动快照和全部历史保留；不能把待评测状态当作需要重跑训练。


## 2026-11-10：D-3000八栋验收推理后台队列启动

记录时间：2026-11-10T15:12:52.791443+09:00。用户新授权生成训练后D组的八栋验收视频，要求确认进入实际采样后立即交接。新入口：[D组八栋评测](experiments/pointcloud_vace/adapter_d_eval/README.md)。唯一run `outputs/pointcloud_vace/adapter_d_eval/run_20261110_150749`，独立tmux `apc2mesh_D_eval_20261110_150749`，启动shell/随后exec的supervisor PID 459101；本段记录真实队列身份，当前等待一次性start.ready放行，实际GPU worker见worker.pid，首步验收以本run sampling_started.json为准。

只加载训练run_20261110_050724的最终Adapter与LoRA-3000，在同一原版Wan2.1-VACE-1.3B基座上串行推理eave_3230、roof_12512、roof_5670、strip_5016、wall_10416、wall_13697、wall_2534、wall_8079，共8次完整81帧调用。832×480/16FPS，30步/CFG5/seed20261018/shift5/VACE scale1，原prompt逐字使用，negative为空，无扩写或帧080替换。原骨干BF16、增量FP32。

八栋均为diagnostic_only且未进入实际3000栋训练，是开发验收、不是盲测。结构特征先剔除全部hidden_original_point_ids，只用观测P和包内原相机，不读mesh/隐藏点/目标RGB。两个输入视频均完整解码与时间对齐，648/648帧观测P重建在mask外与上传RGB逐值相同；CFG正负两路共享同一32760-token几何。7项专项CPU检查及298项项目CPU回归（50.512秒）通过，原训练源码与19项无关修改保留。

后台每栋自动保存81张raw_frames、raw_vace.mp4、四栏input_mask_D_target.mp4、5张对比PNG/overview及原evaluate.py指标；GT只在原始预测保存后由CPU读取。全队列汇总metrics_summary.json/csv及真实exit.json，完成标记awaiting_visual_review。主run.log同步采样进度，原始预测不回贴或覆盖；不重跑成功轨迹，不训练其他组。wall_10416无隐藏实测点，其恢复指标null应按指标支持量解释。

本轮首步采样确认后即结束，不等待8栋结果，不提前写效果结论。后续完成/失败及视觉复核时追加upload报告；训练阶段报告保留，不能把本启动记录当已生成视频。只读进度：`tail -n 30 -f /mnt/windowsE/chuanjun/building_wan/outputs/pointcloud_vace/adapter_d_eval/run_20261110_150749/run.log`。


## 2026-11-10：D-3000八栋视频和自动指标全部完成

本次状态核查确认run `outputs/pointcloud_vace/adapter_d_eval/run_20261110_150749` 已完成8/8条81帧推理，8个GPU worker全部exit0，无重试；全队列2026-11-10T16:02:08+09:00退出0，2839.762秒。8原始视频＋8四栏对比、648原PNG＋48展示PNG、8份指标和JSON/CSV汇总齐全，本次CPU重新完整解码16视频/1296帧及696张PNG通过。峰值allocated/reserved为18.601651/31.675781GiB。

[八栋推理与自动指标报告](docs/reports/20261110_点云D组_八栋81帧推理与自动指标_实验报告.md)已归档。参考背景误填29.865%–87.838%，7个可计算白区首尾MAE为50.356–83.551/255；高点中心命中不能抵消背景误填。wall_10416无隐藏实测点，恢复类指标null；wall_2534首帧白区为空，白区首尾MAE无定义。当前仅完整性与自动指标复核，未人工看图/实时播放或三维跟踪，status为complete_awaiting_visual_review，不将生成完成写成视觉效果通过。

progress.json的running是最后批次快照，completed_cases已有8/8；以status.json/exit.json及新completion_check为完成依据，不重启已成功推理。原始日志/配置/视频和启动历史保留，本次新增GPU任务0。下一阶段是现有视频视觉复核；新训练或其他组仍需用户授权。


## 2026-11-11：固定三维补点三栋实验收尾

2026-11-11 00:00（UTC+09）静态复核：11月10日新run `outputs/pointcloud_vace/fixed_points_three/run_20261110_234704` 已完成01/eave_3230、04/strip_5016、07/wall_10416各81帧固定点渲染与四栏视频，计算在23:57:12（UTC+09）退出0，正式生成/渲染/评分24.285秒。新代码位于experiments/pointcloud_vace/fixed_points_three/scripts，仅CPU，不加载Wan/Adapter/LoRA；D对照复用run_20261110_150749同名case，未重跑或改旧run。

输入先剔除43/42/0点，剩余696/4597/823点用于法向、表面、间距、条带和颜色；三栋全部候选及筛选冻结后，新进程才读隐藏坐标/目标RGB，mesh未读。生成/保留99/43、20/6、0/0，全部观测XYZ/RGB保持原样，原相机/背景/精灵/遮挡验证与81帧damaged逐RGB相同。三栋独立000/080及无损视频解码均完全一致。

[独立详细报告](docs/reports/20261110_三栋固定三维补点_与D3000对照_实验报告.md)已归档。01背景误填87.838%→2.167%，但漏补7.238%→70.370%，檐口未证明正确；04误填29.865%→0.239%而漏补41.615%→100%，未同时改善。04全20候选0.1/0.2/0.3米覆盖4/10/10个隐藏点，最近距离中位/P90为0.746171/2.217914米；保留6点为2/6/9个、1.942997/3.910702米，且6点RGB231/238/220均低于既有前景阈值。07不新增点，全81帧与实测参考相同，恢复类指标分母为0，不解释为天然缺口修好。

当前判断是先解决候选位置与条带覆盖，再处理选择/疏密/颜色。已完整读回9视频/508PNG；243固定帧联系图和12原像素四栏局部、01表面归属、04覆盖图完成静态复核，未实时播放。原D八栋中仅这三栋在本次看图，其余五栋仍未人工复核。当前status=complete_with_documented_limitations，交付完成不代表效果全达标。500步微调尚未执行，等用户另行安排；无新GPU授权推断。


## 2026-11-11：按用户要求精简交付

三栋固定三维补点的当前交付入口是[四文件目录](runs/pointcloud_vace/fixed_points_three/交付_20261110_234704)，仅三条四栏视频和实验报告.md；中间产物已收进fixed_points_three/.archive/run_20261110_234704，原run路径通过符号链接继续可读。成品与原视频/报告SHA256一致，无重编码、重算或新训练。效果结论不变，今后默认将过程证据与简洁交付分开。


## 2026-11-11：按用户明确范围完成实际清理

用户回答“都删，只删中间文件、保留视频和报告”，范围是0_v2_base、0_v3_base、adapter_d训练、adapter_d_eval八栋及fixed_points_three本轮。已删除PNG/NPZ/PLY/CSV、日志/配置/状态/PID、样本准备与缓存、过程权重和完整恢复状态；本轮.archive及旧run链接已实际删除，不再只是转移归档。23条视频和两份D最终增量的SHA256核对未变，五组各自保留实验报告.md，upload五份正式报告保留并注明清理。原始数据、预训练模型、源码与其他实验不在清理范围。

当前三栋入口仍为[outputs/pointcloud_vace/fixed_points_three/交付_20261110_234704](runs/pointcloud_vace/fixed_points_three/交付_20261110_234704)，恰好3 MP4＋1 MD。V2/V3各保留2视频，D八栋保留16视频；D训练只保留报告与checkpoints中的adapter_final.safetensors/lora_final.safetensors。训练已完成3000更新，但optimizer/RNG恢复点已删除，不再可做原完整状态恢复。最新状态以报告为准，不通过缺失旧status判断没跑完，也不自动补跑。


## 2026-11-11：三栋五栏视频完成，当前入口更新

用户要求加入Origin并改为上二下三。上排居中为Origin原始点云、未填灰的残缺点云；下排为灰填VACE输入、D-3000输出、固定三维补点。原四栏中的实测参考就是原始点云，已改标Origin；新增的独立画面来自reference/damaged.mp4，用于呈现剔点后未填灰的输入。成片2496×1136、81帧/16 FPS，三条均完整解码通过。当前文件为交付目录内01_檐口_五栏对比.mp4、04_长墙_五栏对比.mp4、07_墙面_五栏对比.mp4及实验报告.md；旧四栏成片已删除，未留副本或中间目录。

本次只用CPU拼版，不重新拟合候选、训练或推理。固定补点画面从已保留旧四栏的第三栏原尺寸裁出，其余使用原case与D视频；旧原始点集/无损帧没有恢复。五栏展示经过H.264重编码，不用于重新计算原指标或首尾无损相等结论。原实验数值保留在同一份upload报告，原始数据、权重与其他组视频不变。298项CPU检查通过；19项无关工作区修改保留。


## 2026-11-12：五栏视频点数与mesh使用说明

本次按用户要求给三栋五栏视频补齐点数与来源。01原739/残696/新增43/固定739；04原4639/残4597/新增6/固定4603；07原823/残823/新增0/固定823。来源点数包括遮挡点，D仅输出RGB视频，没有可报告的三维点数；不按纹理计数。原始/剔点数由原点云和case核对，固定点数沿用已完成报告记录，不重建已删点集。下排左灰块是粗框投影mask内RGB127占位，中为D生成面片，右为固定点精灵渲染；D训练用mesh弱监督而推理结构只读残缺P。不能把模型面片错误证明为mesh监督的单一因果。本次无GPU/候选生成/评分，三条2496×1248、81帧/16 FPS均完整解码，298项CPU检查通过。


## 2026-11-12：VACE单张参考图V2六条循环17帧推理启动

用户已授权本轮实现与六条推理，随后明确要求“启动任务即可结束，视频与报告后续再通知”。唯一run为`outputs/pointcloud_vace/reference_guidance_eval/run_20261112_025414`，[实验入口](experiments/pointcloud_vace/reference_guidance_eval/README.md)。本轮不训练。

`wall_13697`循环起点78，实际`78,79,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14`，中心原006；原始3259点剔除24个hidden IDs后3235点作为条件，原相机、八个来源视角与空间锚点不变。草稿只读复用D八栋run中wall_13697的raw_vace.mp4第006帧；B用未填灰观测，C用白区草稿/黑区观测合成，A无参考。三个条件固定，seed20261018/20261019，每seed按B/C/A串行，共6次正式调用，额外草稿调用0。

沿用Wan2.1-VACE-1.3B及D-3000最终Adapter/LoRA，rank=alpha8/scale1；17帧832×480/16FPS、30步/CFG5/shift5/VACE scale1，原prompt、negative为空，BF16骨干/FP32增量。原生参数`vace_reference_image`编码额外参考latent；参考位置同时补零结构特征和门控，真实视频按抽取后17帧重编码。A为5个视频latent/7800token，B/C为1参考+5视频latent/9360token；参考不作为第18帧。B/C沿用同seed同形状原生噪声；A与B/C的视频噪声未强行匹配。

正式首步：2026-11-12T02:55:30.865386+09:00，B/20261018完成1/30步、2次实际CFG调用，VACE context `[1,96,6,60,104]`、采样latent `[1,16,6,60,104]`、结构 `[1,9360,64]`，真实首个VACE控制块前的Adapter注入已确认，梯度关闭；参考位置几何残差为零。独立tmux `vace_ref_v2_20261112_025414`，supervisor PID 1259517、首worker PID 1259530。证据为本run sampling_started.json与logs/B_20261018.loaded.json；加载记录为24个Adapter状态张量、240个LoRA参数张量。

后台独立于Codex/SSH，项目GPU锁下fresh worker串行运行，自动保存六条原始17帧视频、一个双seed输入/A/B/C对照视频、五张关键帧及mask外保真指标；不批量保存原始逐帧PNG。完成后标记complete_awaiting_visual_review。17帧首尾不同相机，旧81帧同视角首尾MAE不适用；没有XYZ恢复或三维效果结论。本次按用户要求只交接启动，完整视觉复核、report.md和upload正式报告待后续通知；不预写效果。成功任务复用，不因旧实验中间文件已清理而补跑旧81帧。

两项本轮CPU检查及298项项目CPU回归通过（50.875秒）；既有shell语法、Python编译和diff检查通过。19项既有无关工作区文件保持原样。只读查询：

```bash
/home/shi/miniconda3/envs/scj/bin/python experiments/pointcloud_vace/reference_guidance_eval/scripts/run.py status outputs/pointcloud_vace/reference_guidance_eval/run_20261112_025414
```


## 2026-11-12：单张参考图V2六条推理已完成，等待效果复核

用户本次要求打开终端查看进展。只读核查确认固定run `outputs/pointcloud_vace/reference_guidance_eval/run_20261112_025414`已于2026-11-12T03:01:57.680784+09:00完成，队列退出0、397.451秒（6分37秒），六个正式GPU worker均退出0。A/B/C各seed20261018/20261019，共6条17帧/102个原始预测画面，另有一条双seed四栏对比视频和五张指定关键帧；所有七条视频的17帧/16FPS完整解码检查在保存时通过。各调用峰值allocated最大为16.012017GiB。无新训练、额外草稿或成功任务重跑。

当前`complete_awaiting_visual_review`，原先首步启动快照继续保留。用户本次只查看进展；没有新增视频生成、人工视觉复核或正式报告。补墙质量、相邻视角稳定性及三维路线结论均等待后续通知，report.md与upload正式报告仍待补。对比视频为本run `comparisons/comparison.mp4`。原队列tmux随正常退出结束，查看进度不重新启动六条推理，也不启动新训练。


## 2026-11-12：用户要求精简单张参考图V2交付，已实际清理

本轮`outputs/pointcloud_vace/reference_guidance_eval/run_20261112_025414`现只有7条正式MP4和`report.md`，无子目录或隐藏归档。直接看`00_对比视频.mp4`；其余为A/B/C两seed的六条原始正式视频，同目录文件名为`A/B/C_seed_<seed>.mp4`。只改文件布局，原视频原样保留，未重编码或重跑。

已实际删除52个中间文件（7729998字节）：参考图、关键帧、RGB/mask和几何缓存、配置、日志、指标JSON、PID/锁与状态记录；本轮临时预览和CPU测试输出也已清理。删除前将参数、完整prompt、实际帧号、参考来源、六次耗时与观测区MAE、资源和正常退出事实写入同目录说明，并保存到[upload生成阶段报告](docs/reports/20261112_VACE单张参考图引导V2_实验报告.md)。该说明标注视觉待复核，不替代后续效果分析。

原有启动和完成快照在长期MD原处保留，其旧JSON/缓存/分组目录和状态命令属于清理前历史。当前进度直接读report.md，不因旧marker缺失判断未完成或重启任务。本次只清理本轮中间文件，原始data、基座与D-3000权重、源码和其他实验未改。后续交付继续只留成品视频与一份报告，中间材料用完实际清理，不另藏一份。


## 2026-11-13：全部mesh生成16,384点完整几何GT，后台已启动

用户授权按“下载APC2Mesh作者代码→程序内临时网格调通→后台全量生成”的顺序执行，启动确认即交接。[专用源码与说明](experiments/pointcloud_vace/mesh_gt_sampling/README.md)。本轮只制作几何GT，不启动VACE训练或验证。

数据项目为`/mnt/windowsE/chuanjun/building_wan/data/pointcloud_vace`，输入`sample-data-organized/mesh/`的全部15,890个OBJ，不按实测pointcloud配对筛选。输出`mesh_gt_pointcloud/<原编号>.ply`，每栋16,384点、binary_little_endian，XYZ double、nx/ny/nz float。原OBJ只读；精确重复三角形与零面积面被忽略，按剩余面实际面积均匀采50,000候选点，再GPU FPS取16,384点及同索引三角面法向。顶点与候选点float64，以double包围盒中心平移后仅局部float32坐标进入GPU，最终从原double世界坐标候选数组取回结果。数字建筑ID为固定PCG64种子，其他ID为稳定BLAKE2b种子，FPS固定从候选索引0开始。

作者代码已按任务要求克隆到数据项目`third_party/APC2Mesh`，commit6cb68e6dbf15e2aa69463440d1153f9abd1d7b8b；已阅读dataset_pcc.py的__getitem__和point_ops，没有实例化初始化会删不配对mesh的CustomDataset。作者旧构建架构sm_37在本机CUDA12.4兼容性调用报错，按本轮授权改用PyTorch3D0.7.9官方CUDA `pytorch3d.ops.sample_farthest_points`；源码commit8698dfb41d95aae8bba89445bb34cedc7c2538f6，仅构建所需FPS算子和Python接口，未改FPS算法。复用scj的PyTorch2.11.0+cu128和A6000，Ninja/Trimesh及FPS安装到数据盘mesh_gt_runtime/deps，依赖缓存、编译、CUDA缓存、临时文件和日志均在mesh_gt_runtime中，原Conda环境不变。

程序调试仅用临时构造的百万量级坐标立方体，附加重复面/零面积面，完整执行50,000→16,384、GPU选索引、二进制PLY写出及类型读回；2026-11-13T02:23:32+09通过，0.881秒，14面清为12面。没有从正式数据选四栋、没有质量验收、预览或视频渲染。项目规定298项CPU回归已实跑73.307秒，其中2项在数据盘临时目录清理时报DirectoryNotEmpty，遗留临时目录已清理；不声称整套全通过。GT专用完整调用已通过，shell语法、Python编译和diff检查通过。

全量tmux=`mesh_gt_20261113_022544`，PID1768992，2026-11-13T02:25:45+09实际进入生成。一次启动核查快照为2026-11-13T02:26:30.556644+09：成功77、跳过0、失败0、总15,890，进程正常运行。关闭Codex/SSH不影响运行，后续不持续监控或等待完成，不自动启动验证/训练。日志绝对路径`/mnt/windowsE/chuanjun/building_wan/data/pointcloud_vace/mesh_gt_runtime/logs/generate_20261113_022544.log`；同名前缀summary.json自动记录成功/跳过/失败与最终complete或complete_with_failures。输出绝对路径`/mnt/windowsE/chuanjun/building_wan/data/pointcloud_vace/mesh_gt_pointcloud`。单栋先临时写再原子更名，恢复跳过完整正式PLY，单栋失败记ID/错误并继续。项目GPU锁保护单写者，启动入口不作状态查询，成功输出不重复采样；完整完成/失败报告留后续接手据实补写。


## 2026-11-13：全部几何GT生成完成，按用户要求删除过程材料

全量生成已于2026-11-13T05:00:16.607566+09:00结束，实际耗时9,271.255秒；清理前summary为complete，日志BATCH_FINISHED记录成功15,890、跳过0、失败0，原PID1768992已结束。最终目录`/mnt/windowsE/chuanjun/building_wan/data/pointcloud_vace/mesh_gt_pointcloud/`实有15,890个同编号PLY，每栋16,384点，XYZ double/法向float，约8.73GiB；目录没有其他产物。只核对完成状态与数量，未做逐栋质量验收或新训练/推理。

用户本次明确要求删除中间结果，已实际删除整个mesh_gt_runtime及4,498个文件（74,406,620字节），包括日志/状态/启动记录、依赖安装副本、编译产物和缓存；仅用于查看日志的tmux已关闭，没有隐藏备份。项目及第三方源码、原始数据、最终PLY和其他实验保留。旧runtime路径和启动快照继续作为历史，不能因日志缺失重跑；未来如明确重用采样器须先重建运行依赖。[完成与清理报告](docs/reports/20261113_全部OBJ完整几何GT点云_生成与清理报告.md)保留参数和真实计数，点云目录只留GT。

本次文档收尾检查：diff、shell语法和Python编译通过；CUDA_VISIBLE_DEVICES为空时实跑298项CPU回归，66.111秒，仍有两项在TemporaryDirectory清理时报DirectoryNotEmpty（test_stage_lora_targets_only_vace_with_multiplier_one、test_actual_flow_loss_backpropagates_through_frozen_dit_and_saves_deltas），与启动阶段同类错误。未改无关测试或采样代码，检查临时目录和输出已实际删除，不保留日志副本。


## 2026-11-14：上传stable版GT配对审查与坐标说明

当前GT实际位于`/mnt/windowsE/chuanjun/building_wan/data/pointcloud_vace/mesh_gt_pointcloud_stable/`：15,890个PLY及coordinate_offsets.csv；旧mesh_gt_pointcloud目录/下载ZIP当前不存在。全部GT已完整读取，每栋16,384点，格式、长度、有限值、法向和偏移表检查问题0；GT与15,890个OBJ编号完全相同。15,881份残缺实测点云（13,841 PLY/2,040 XYZ）按编号全部有唯一GT，另外9个GT无残缺文件：15896/15901/15902/15903/15908/15914/15915/15987/16109，与原始数量相符。

该上传版GT已平移到局部坐标，原始残缺点云/OBJ仍是世界坐标。使用时GT_world=GT_local+offset，或Damaged_local=Damaged_world-offset，同栋用coordinate_offsets.csv同一偏移；该CSV是必要元数据，不能当中间文件删除。全部GT加回偏移后处于同编号OBJ边界；0/10416/13697三栋全部GT点贴合各自mesh，残缺到GT中位距离约0.0873/0.0505/0.0817米。建筑级配对成立，点数/点序不同，未逐栋检查所有表面质量；不能直接混用局部GT与世界坐标残缺。仅只读审查，无数据修改或新GPU任务；[原报告已追加本次审查](docs/reports/20261113_全部OBJ完整几何GT点云_生成与清理报告.md)。

2026-11-14文档收尾：diff、shell语法与Python编译检查通过。CUDA关闭后实跑298项项目CPU回归，63.766秒，仍有既有两项TemporaryDirectory清理DirectoryNotEmpty错误；不写为全通过，不与本次GT全量数据检查问题0混淆。检查临时目录与日志均已删除，未修改无关测试或数据。

2026-11-14 Git同步交接：本次审查已本地提交；GitHub SSH的22端口和443备用连接均超时，尚未推送，也未执行依赖推送成功的pull。报告与数据审查结论已保存，不受网络故障影响；网络恢复后同步现有main提交即可，不需要重复GT审查或启动GPU。


## 2026-11-15 项目全景报告与当前数据接入缺口

按用户要求新增[项目全景、代码结构及困难报告](docs/reports/20261115_建筑与点云补全_项目全景代码结构与当前困难报告.md)，可单独交给其他AI分析下一步。当前主线为天然残缺建筑点云：D-3000与既定视频已完成，固定三维补点覆盖不足，单参考图六条生成完成但效果待专门复核，完整几何GT准备完成而新训练尚未开始。

22:22:37（UTC+09）目录核查：实测15,881份（PLY13,841/XYZ2,040）、OBJ15,890、stable GT15,890及15,890行coordinate_offsets.csv；原点云/OBJ为世界坐标、GT为局部坐标。两份D最终权重SHA与原记录一致，六组保留30视频/6份run报告/2权重。旧微调任务目录、旧0_v2/0_v3输入和V3 config现不存在，本次没有更改或删除这些资产，不推断其缺失原因。

源码核实：D的read_cloud只支持带RGB的ASCII输入，新GT为无RGB的binary PLY；当前训练没有stable GT/offset接入，不能只换路径启动。D仍输出RGB而非XYZ，162/3000批有有效弱区，缺少匹配模块消融。报告区分已证实问题、原因假设与可讨论路线，不构成新增GPU授权。

2026-11-15本次检查：规定shell语法、Python编译与git diff --check通过；CUDA_VISIBLE_DEVICES为空时298项CPU回归全部通过，53.461秒。11份已有Markdown历史正文逐字节保留，综合报告15个本地链接有效；接手的19项无关代码内容哈希不变。当前检查通过不代表历史原生故障或临时目录错误根因已解决。GitHub插件账号和SSH身份均确认为woshuaime，本次SSH认证已恢复；后续提交同步按main流程执行。

2026-11-15 Git同步结果：综合报告主提交fa2a4b2已推送origin/main，服务器git pull --ff-only origin main成功并显示已是最新，分支差异0/0。11月14日因网络超时待同步的df9ca4a、f6b7a7e也已随此次推送正常同步；保留旧失败记录，不重跑数据审查或GPU任务。


## 2026-11-18　GT 视频 V2 全量微调开始制作整帧缓存

11 月 15 日记录的数据接入缺口已在本组解决。固定 run 为 `outputs/pointcloud_vace/adapter_gt_v2/run_20261117_225803`。正式训练集为上传清单的 10,747 栋，三轮共 32,241 个 832×480、连续 17 帧窗口。官方 Wan2.1-VACE-1.3B 冻结，训练八视角 Adapter 和 15 个 VACE 块的 rank-8 LoRA。新旧缓存策略和恢复方式见[实验说明](experiments/pointcloud_vace/adapter_gt_v2/README.md)。

东京时间 04:14，用户选择整帧重建。原程序已在完整文件边界退出 130，当时磁盘上有 2,893 个旧分块窗口。新缓存从零计数，使用原 schedule 和初始化。新进程接管同一 GPU 锁，三栋正式训练输入已与官方整帧目标和全部 96 个条件通道核对，最大绝对误差均为 0。切换时正式更新为 0，效果验证待用户另行发起。

东京 04:16 补记。25 个整帧窗口已写盘并读回，稳定 20 个窗口平均 2.116 秒/窗口，全量缓存约 19.0 小时。训练配置 B 的 5+20 次临时更新通过，0.485 样本/秒。


## 2026-11-18　GT 视频 V2 清理旧分块缓存

东京时间 04:26:14，根据用户要求实际删除 2,893 个旧分块窗口，释放约 6.51 GB（6.06 GiB）。整帧程序 PID 330533 持续运行，删除后检查到 231/32,241 个整帧窗口已落盘，仍处于缓存阶段。整帧续跑沿用新的缓存目录。旧目录的小型 `shared.pt`（约 5.2 MB）保留给整帧重新校验时的文本条件读取。


## 2026-11-19　GT 视频 V2 正式训练速度复核

32,241 个整帧窗口于东京 00:25 完成后，任务进入正式训练。原 B 配置第 1,221 次更新前近期 300 步均值 2.608 秒，早先的长停顿使终端估计接近 30 小时。用户要求在本机 RTX A6000 48 GB 核对加速可行性，从完整恢复点隔离测速。

第 1,271 次更新恢复点的严格配对核对通过。25 步后两类增量权重的变化与梯度完全一致，正式续跑只启用进度写盘和显存查询优化，生产 GPU 数值路径沿用原 B 配置。

东京 01:48 正式进度 1,323/32,241。剔除测速已读取的首批窗口，正式第 1,297–1,321 步平均 2.515 秒/窗口，优化前最近 300 步平均 2.608 秒。按这批实际速度，剩余约 21.6 小时。整卡峰值 32.79 GiB。

东京 01:53 已正式更新 1,439/32,241，回读第 1,402 步完整 optimizer/RNG 恢复点成功。正式训练中提前读取的第 1,365–1,389 步平均 2.089 秒，中位数 2.090；关闭后的第 1,397–1,421 步平均 2.837 秒，中位数 2.293，该段含一次计划保存。预取已自动保留。相对优化前 300 步均值 2.608 秒，近期正式每步耗时约低 20%。按开启时的实测速度估计，还需 17.9 小时，磁盘停顿和保存可能延长耗时。


## 2026-11-19　GT 视频 V2 训练计算候选通过配对核对

东京 02:58，GT 视频 V2 在第 3,072 步的完整恢复点上完成 VACE 层间计算对照并续跑。新路径的两轮均值为 2.0350 秒/步，原路径为 2.0656 秒/步。严格 25 步的梯度、参数变化和随机状态一致。优化符合原选型规则，计划外推本轮净省约 7 分钟。 [阶段报告](docs/reports/20261119_GT视频V2_A6000训练计算提速对照_阶段报告.md)。

11 月 19 日北京时间 14:30（东京 15:30）复核，正式日志连续记录了 21,832/32,241 次更新，已进入第 3 轮。正式进程正在使用新计算路径，进度记录的最近完整恢复点为第 21,730 步。最近 1,000 个正式更新含读取及保存，平均每步 2.504 秒。按剩余 10,409 步外推，约需 7 小时 14 分钟，预计北京时间当日 21:45 左右结束。


## 2026-11-19　GT 视频 V2 三轮训练完成

本组最终状态为 completed，训练 worker 和 supervisor 退出码均为 0。32,241 条正式日志与固定样本表逐条吻合，每轮覆盖全部 10,747 栋。训练阶段墙钟共 22 小时 18 分 52 秒，全程整卡采样峰值 32.79 GiB。前述运行中估计现可用实际结束时刻北京时间 11 月 19 日 21:46:36 对照。 [训练完成报告](docs/reports/20261119_GT视频V2_三轮全量微调_训练完成报告.md)


## 2026-11-19　GT 视频 V2 八栋留出验证启动

东京 23:40，用户授权使用三轮最终权重生成 8 栋验证建筑的完整环绕视频。首栋 358 已开始 30 步推理。此次按输入视频的实测显示点数分层取样，8 栋均来自原 validation 划分。 [实验说明](experiments/pointcloud_vace/adapter_gt_v2/README.md)。


## 2026-11-20　GT 视频 V2 验证进度与采样提速

东京 00:09，8 个验证视频已完成 5 个，第 6 栋 2016 正在生成。当前 tmux 第 5 个窗口顶部显示整队出片与单栋采样进度。第 6 栋的两个相同时间步各核对正负两支，均逐值相同；预热后的完整采样双分支从 10.261 秒降至 9.749 秒。第 4 个采样步起已使用该实现。 [实验说明](experiments/pointcloud_vace/adapter_gt_v2/README.md)。


## 2026-11-20　GT 视频 V2 八栋验证成片

东京 00:23:58，原八栋验证队列退出 0。8 栋均来自 905 栋验证集，原始输入和 GT 两栏均通过全 648 帧逐像素复核，中央为原始预测。 [验证视频](runs/pointcloud_vace/adapter_gt_v2/run_20261117_225803/验证视频_八栋_20261119/) · [验证报告](docs/reports/20261120_GT视频V2_八栋留出验证视频_实验报告.md)。


## 2026-11-20　GT 视频 V2 开源推理内核实测

A6000 的默认长序列注意力已使用 Flash。新的 Triton 归一化保留 PyTorch 原有归约次序，已接入 GT V2 验证候选。建筑 6485 在包含前次加速的基准上由 9.827 秒/步降到 9.304 秒/步；81 帧对照原视频，97,044,480 个 RGB 通道值全部一致。 [开源内核对照报告](docs/reports/20261120_GT视频V2_A6000开源推理内核对照_实验报告.md)。


## 2026-11-20　GT 视频 V2 播放偏色修复与交付清理

用户在预览建筑 2825 时发现整幅粉色、标题绿色。原输入和 GT 的底色实为浅灰。已从无损原片转为常规 H.264 yuv420p，完整核对 648 帧，浏览器实播 8/8。2825 预测屋檐的粗暗边和墙面片状纹理仍可见。本组 run 仅剩八条视频、两份最终权重和一份报告。 [交付报告](runs/pointcloud_vace/adapter_gt_v2/run_20261117_225803/实验报告.md)


## 2026-11-20　GT 视频 V2 独立预测视频

本组在三栏成片之外交付 8 条独立 Prediction MP4，每条 832×480、81 帧、16 fps。 [独立 Prediction 视频](runs/pointcloud_vace/adapter_gt_v2/run_20261117_225803/Prediction_八栋/)


## 2026-11-20　GT V2 屋顶增量与 LoRA 短对照启动

北京时间 01:46 启动单卡 A6000 屋顶增量实验。已有 V2 Adapter 与 LoRA 权重核验通过，首窗实际缓存完成并通过 GPU 反传检查。短对照与最终效果等待进程运行。 [实验说明](experiments/pointcloud_vace/adapter_gt_v2_roof/README.md)

## 2026-11-20　旧屋顶增量完成与三维框架方案

旧 run `outputs/pointcloud_vace/adapter_gt_v2_roof/run_20261120_014636` 于东京 04:52:49 由原 tmux worker 退出 0。实际 1,152 次更新、4 条短对照、8 条正式 81 帧预测及 8 条三栏成片。选中 roof 分支。平均屋面首尾差 37.95 → 37.98，深色点芯比例 5.9% → 5.4%，GT 约 11.7%，自动效果门槛未通过。358、2825 已抽帧复核，完整人工复核待进行。 [便携报告](docs/reports/20261120_GT视频V2_屋顶增量_014636_实验报告.md)

新方案从实测点预测每栋共享三维框架、表面与点集，按冻结相机投影约束 VACE 原生 RGB。用户要先备好代码并自行选择占卡时间。默认原 10,747 栋全量三轮，手动可续到五轮，成片验收原八栋。 [实验入口](experiments/pointcloud_vace/adapter_gt_v2_structure/README.md)

截至东京 05:01:56，三维框架 run 的 CPU 标签已准备 10,747 栋训练和 8 栋验证。数据库完整性检查通过，约 3.63 GiB。两阶段共 53,735 窗已经固定，默认运行只取前三轮。正式 GPU 更新与采样均为 0。

## 2026-11-20　V2 屋脊、点纹与短时变化训练已启动

北京时间 04:17 在空闲 A6000 启动独立会话 `v2_rgb_20261120_041625`。旧屋顶采样已自然完成。本轮从原三轮 V2 的 Adapter/LoRA 重新建立优化器与学习率调度，正式训练预算 32,241 次，使用原 VACE 原生 RGB。首个真实样本 1163 已做一次正式更新、完成辅助反传确认并写入完整恢复点。北京时间 04:17:59 核实 4/32,241 步，其中 1 步实际启用 RGB。长期效果和八栋推理留待训练完成。 首步证据（原文件已清理，见[实验报告](docs/reports/20261120_GT视频V2_RGB辅助_041625_实验报告.md)） · [运行说明](experiments/pointcloud_vace/adapter_gt_v2/README.md)

东京时间 14:47:46，同一 run 已进入第 2 轮，完成 14,121/32,241 次更新，2,887 次启用 RGB 辅助。原训练 PID 2866703 持续运行，最近完整恢复点 14,094 已通过 CPU 读回。查看用的进度面板此前在读取更新中的文件时退出，已在用户所在的 tmux「训练」窗口恢复。 训练日志（原文件已清理，见[实验报告](docs/reports/20261120_GT视频V2_RGB辅助_041625_实验报告.md)）

## 2026-11-21　V2 RGB 续训八栋复核与交付

同一 run 于东京 02:58:37 完成 32,241 次更新，其中 6,581 次启用 RGB 辅助。训练器累计 21 小时 40 分 49 秒，PyTorch 峰值分配 34.30 GiB。03:39:02 完成原八栋各 81 帧的验证和量化，三个工作进程均退出 0。逐栋按帧复查，CPU 读取两份最终权重及全部 16 条成片，三栏成片的 16 fps 播放流程通过。 [复核及执行记录](docs/reports/20261120_GT视频V2_RGB辅助_041625_实验报告.md)

相较原 V2，八栋平均首尾屋面亮度差 37.94→15.23，屋脊可辨长度 87.0%→65.3%，屋面深色点芯 5.89%→0.65%（GT 11.72%）。同一批可辨屋脊位置误差小幅下降，直度接近原版。CPU 原变换复算发现面积缩放已使 GT 深点芯降至 3.77%，下一轮优先做原像素尺度的等预算对照。本次复核没有新增 GPU 计算。

依据用户确认，本轮只保留 `Prediction/`、`三栏对比/`、`交付_训练完成/` 和 `实验报告.md`。日志、运行状态、分栋简报及完整恢复点已清理，上文所载运行期路径属于历史。 [本轮交付](runs/pointcloud_vace/adapter_gt_v2_rgb/run_20261120_041625/)

## 2026-11-21　V2 点纹分布补充复核

按同机位、相同暗像素数复核八栋，屋面连片减少，墙面较大空隙在七栋增大。原像素尺度及区分离散点和连片的监督仍是优先方向。 [点形与分布复核](docs/reports/20261120_GT视频V2_RGB辅助_041625_实验报告.md#point-texture-review)

## 2026-11-22　V2 原尺寸视差组准备完成

原尺寸点纹与视差组已准备独立 run `adapter_gt_v2_parallax/run_20261122_035139`，状态 prepared，正式更新 0。按用户要求由用户手动启动。训练从旧 V2 的最终 Adapter 和 LoRA 接续，前次 RGB 交付作为同机位对照。[启动与恢复说明](experiments/pointcloud_vace/adapter_gt_v2_parallax/README.md)

## 2026-11-23　V2 原尺寸视差组已暂停

用户于东京时间 19:31 手动启动 `run_20261122_035139`，随后请求暂停。19:33:57 队列标记 paused，训练进程按暂停退出码 75 退出，GPU 已释放。训练停在首个更新前，进度 0/32,241。旧 V2 初始化权重与排程校验通过，已用 CPU 读回 `checkpoints/shared.pt`。续跑使用原 run 的 `resume.sh`，从第 1 步开始。[运行状态](runs/pointcloud_vace/adapter_gt_v2_parallax/run_20261122_035139/progress.json)

## 2026-11-24　V2 原尺寸视差组已排队

东京时间 00:12:19，`run_20261122_035139` 已进入后台 GPU 队列，当前 0/32,241 步。队列追踪前序作业根进程的 PID 和启动时刻，等推理和后续 GPU 评估全部退出后，再通过驱动核对 GPU 和项目锁并启动训练。[运行状态](runs/pointcloud_vace/adapter_gt_v2_parallax/run_20261122_035139/progress.json)

## 2026-11-24　V2 原尺寸视差组已接管 GPU

东京时间 01:12:11，前序作业结束、队列取得 GPU，开始原 run 的正式训练。01:53:24 核实已更新 596/32,241 次，RGB 辅助 127 次，验证 0/8，最新落盘为第 520 步。CPU 读回该恢复点的增量、AdamW、调度器及随机状态。首个 RGB 正式步已更新原 Adapter、LoRA 与新视差投影。 [进度](runs/pointcloud_vace/adapter_gt_v2_parallax/run_20261122_035139/train_progress.json)


## 2026-11-30　天然建筑深度 VACE 三栋验收与全量训练

上海时间 2026-11-30 02:09:15，A6000 上的 Wan VAE 已完成建筑 358 的真实 17 帧 GT 编码。进程 PID 4133749，输入 [17, 512, 512, 3]，潜变量 [1, 16, 5, 64, 64]。 独立 run 为 `outputs/pointcloud_vace/mesh_depth_full/run_20261130_020852`。三栋 358/3538/1796 的直接与 VAE 成网共六项全部通过且验收进程退出 0，队列才从原版 Wan2.1-VACE-1.3B 启动新 LoRA。正式两轮均全覆盖 10,747 栋，最多按冻结的 96 栋对照决定第三轮。 这是启动时快照。真实 VAE 三栋最终验收、正式更新及模型效果以 run 的后续记录为准。 [运行状态](runs/pointcloud_vace/mesh_depth_full/run_20261130_020852/status.json) · [实验协议](experiments/pointcloud_vace/mesh_depth_full/README.md)


## 2026-11-30　三栋成网验收结束

同一 run 已于上海 02:09:23 按阈值停止。三栋 GT 深度直接成网全部通过，三栋 Wan VAE 往返未达标。358、3538、1796 的最差主要墙覆盖分别为 85.49%、77.99%、44.14%，门限 90%。1796 的超距预测竖墙占 14.67%，门限 5%；正式训练 0 次更新。 [阶段报告](docs/reports/20261130_天然建筑网格_VACE三栋成网验收_实验报告.md)


## 2026-11-30　天然网格 VACE 修复通过并启动全量训练

358、3538、1796 经两周期相位深度编码、原生 Wan VAE 和局部平面成网，在同一原门槛下的最差墙覆盖分别为 99.41%、98.70%、91.23%。1796 的假墙面积比例为 1.06%。正式 run 为 `outputs/pointcloud_vace/mesh_depth_repair/run_20261130_024021`。 上海时间 02:41:11，10,747 栋正式训练已完成第 1 次 AdamW 更新。建筑为 13295, 1443, 9499, 2744，FlowMatch loss 0.083558，裁剪前梯度范数 0.058875，本步 12.60 秒，PyTorch 峰值已分配显存 17.03 GiB。 [阶段报告](docs/reports/20261130_天然建筑网格_VAE深度与前景拆分_修复验收和全量训练启动.md)


## 2026-11-30　第一轮完整训练已结束，轮末验证在第七栋中断

上海 12:06:48 已完成第一轮第 2,687 次正式更新，10,747 个训练 ID 各访问一次。轮末固定 96 栋验证已有 6 栋保存网格并完成评分。第 7 栋（219 号）已保存采样潜变量和相机参数，尚无最终网格或评分。12:11:07 验证进程以 −11（SIGSEGV）退出，队列停止，第二轮尚未开始。 本组以天然残缺实测 XYZ 点云构造观测深度，完整 OBJ 提供配对监督，VACE 预测多视角深度与前景，TSDF 融合及平面调整后产出世界坐标三角网格。 [同一实验的阶段报告](docs/reports/20261130_天然建筑网格_VAE深度与前景拆分_修复验收和全量训练启动.md)


## 2026-11-30　第一轮验证从 219 号恢复

上海 16:37:24，原 run 重新进入第 2,687 步的 96 栋验证。219 号复用原采样并完成评分（204,848 个三角面）；恢复后首个新建筑 257 号也已生成有效结果。16:38:25 按指标文件核查已完成 8/96 栋正确条件。前一轮 10,747 栋训练和原有验证结果均已复用。 [同一实验的恢复记录](docs/reports/20261130_天然建筑网格_VAE深度与前景拆分_修复验收和全量训练启动.md)


## 2026-11-30　第一轮 96 栋验证完成，第二轮开始更新

上海时间 17:34:17，正确条件 96 栋和错配条件 8 次均已保存评分，验证进程 17:34:18 以退出码 0 结束。17:34:42 完成第二轮首个正式更新（累计第 2,688 步）。 截至上海 17:35:18，累计更新 2,693/5,374，第二轮已访问 24 栋。 [本组阶段报告](docs/reports/20261130_天然建筑网格_VAE深度与前景拆分_修复验收和全量训练启动.md)

## 2026-12-07　20 栋密集墙面 Mesh 的线性与循环 LoRA 对照启动

用户授权 20 栋各跑两份 Orbit17 step600 LoRA 并后台交付。原 ZIP 仅有视频，已另制 `data/pointcloud_vace/20栋_密集墙面铺面_最终交付_掩码.zip`。20 条掩码共 1,620 帧，黑白像素无损往返，原生 832×480、16 fps。掩码依据当前视频的可见面片和轮廓估计，未取得人工真值。抽看了 10830、6613、881、15833 的掩码叠加帧。

东京 04:40:10 派发 tmux `mesh_lora_pair_20261207_044010`，队列 PID 1543539。04:40:52 正在核验官方基座 SHA-256，两版预测 0/40、成片 0/20。最终状态看交付目录内的报告。 [实验入口](experiments/pointcloud_vace/dense_mesh_lora_pair/README.md) · [运行报告](runs/pointcloud_vace/dense_mesh_lora_pair/run_20261207_044010/实验报告.md)

东京 04:43:31 已确认首栋 10830 的 C_lin17 完成第 1/30 步，CUDA 同步后已分配 15.18 GiB。此刻两版权重对照成片为 0/20，后台队列继续执行。


## 2026-12-07　20 栋 Mesh 配对推理与成片完成

东京 08:24:28，固定 run `outputs/pointcloud_vace/dense_mesh_lora_pair/run_20261207_044010` 完成 40/40 次推理和 20/20 条三栏成片，耗时 3 小时 44 分 18 秒。交付目录为 20 条 MP4 和一份报告。回访确认 tmux 与队列进程已结束，20 条成片重新完整解码通过，视觉效果待逐栋复核。 [交付目录](runs/pointcloud_vace/dense_mesh_lora_pair/run_20261207_044010/) · [正式报告](docs/reports/20261207_044010_20栋Mesh_线性与循环LoRA_实验报告.md)


## 2026-12-14　MeasDiff3D-A 881 单栋训练与推理完成，成网失败

东京时间 11:44:04 获得 A6000，11:58:15 在 06 退出 1，状态 `partial`。固定运行目录 `MeasDiff3D/A_881_eebaf483fdd0/runs/A_881`。00–05 已验收，200 步训练和 16 步采样无需重跑。原始视频及点云可读，网格和独立 GT 评分均缺失。视觉质量留待用户查看。 [实验报告](docs/reports/20261214_MeasDiff3D_A_881_单栋训练推理与成网失败_实验报告.md)

## 2026-12-14　881 墙面缺失复核

用户查看 881 后指出生成结果几乎只有屋顶。按全部 16 个视角的 GT 墙面像素统计，GT 回环的有效深度覆盖率为 99.82%，从噪声采样的原生解码只有 6.87%，V1+ 正式输出降至 4.84%。缺墙已出现在跨视角融合前。详见[报告末节](docs/reports/20261214_MeasDiff3D_A_881_单栋训练推理与成网失败_实验报告.md)。

## 2026-12-14　MeasDiff3D-A1 881 正式训练启动

A1 独立目录为 `MeasDiff3D_A1/28d2b21fd874/MeasDiff3D_A1_Server_Package_v1`，运行在其 `runs/A1_881`。东京时间 18:52:58 已完成 7 次正式更新，状态为 RUNNING。旧 A 保留原样，A1 从冻结基座新建 Adapter 和 LoRA。100 步预览后按同一预算继续至总计 400 步。见[启动记录](experiments/pointcloud_vace/measdiff3d_a1_881/README.md)。

## 2026-12-14　A1 终端进度与显存核对

东京时间 19:14:15，A1 已完成 100 步预览和两路评价，正式训练 332/400 步。已为正在使用的 VS Code 终端增加独立[只读进度条](experiments/pointcloud_vace/measdiff3d_a1_881/README.md)。没有更改训练配置，最终结果待核。

## 2026-12-14　MeasDiff3D-A1 881 归档与网格复核

东京时间 19:19:22，A1 881 控制器退出 0，最终状态 EXTRACTED。100 步预览后按计划继续到 400 步，两次快照均已评价。主引导网格的缺测墙面 20 cm 覆盖率 20.21%，下半缺测墙面为 9.79%。仅验证单栋拟合。[复核报告](docs/reports/20261214_MeasDiff3D_A1_881_单栋端到端补全_实验报告.md)

</details>

## 2026-12-14　目录整理与交接

重新核对 A、A1 和网格训练终态。当前研究重点改为分析墙面深度在多视角一致性检查和提面中的损失，计算与视觉结论分开记录。

## 2026-12-15　研究入口与分支

[研究总览](MeasDiff3D_Research/README.md)区分 A、F、B。此前记录中的 881 对比只涉及 A 的两个版本。
