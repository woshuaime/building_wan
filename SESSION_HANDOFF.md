# 接手清单

最近核对于 2026-12-15。服务器 `lab-codex` 的系统主机名为 `vccip`，账号 `scj`。工作区为 `/mnt/windowsE/chuanjun/building_wan`。

1. 用户说“上传好了”，先递归查看根目录 [upload/](upload/)。用户要看或下载结果，直接进入 [outputs/](outputs/)。两个方向分开，默认不外传。
2. 当前研究见[项目状态](PROJECT_CONTEXT.md)。A1 已在第 400 步导出，墙体恢复未达标。初版 A 在第 06 阶段成网失败。保留两个上传包、运行记录、权重和已有归档。没有待自动启动的新实验。
3. 查[当前命令](TRAINING.md)，从[实验索引](experiments/README.md)定位配置和原始证据。旧记录中的 PID 和 `outputs/` 路径按历史理解。旧网格监视会话 `mesh_resume_1130_1637` 中留有读取旧日志路径的 `tail`，本次未操作该会话。以 `runs/pointcloud_vace/mesh_depth_repair/run_20261130_024021/status.json` 为准。
4. [迁移与清理表](docs/PROJECT_STRUCTURE.md)说明删除边界和路径变化。保留 A 内共享环境。研究总入口为 [MeasDiff3D_Research](MeasDiff3D_Research/README.md)，使用独立 Git 工作区。
5. 每次先检查 `git status --short`。服务器上原有一组未提交的 A6000 工具和测试修改，本轮按原样保留。勿顺带提交或丢弃。

> 2026-12-14 更新，时间采用东京时间。下方折叠区保留历次原文。旧的 `outputs/<任务>/<run>` 现从 `runs/` 进入，原 `upload/` 报告转到 `docs/reports/`。历史命令、状态与进程号仅对应记录当时。

<details>
<summary>展开历次记录与原始正文</summary>

# 会话交接与持续更新记录

最近补记：2026-10-23（UTC+08:00，北京时间）。本文件持续保留历次会话接手事实、用户约定、阶段进度、故障处理和交接结果。历史正文已恢复在原文件内，后续进展按日期追加；归档仅作备份，无需离开本文件才能阅读旧记录。

阅读顺序：[此前累计正文](#history-records) → [2026-10-23阶段更新](#update-20261023) → [本次历史恢复及生效约定](#history-repair)。旧段落的“当前”“下一步”、命令和PID按其记录时点理解；较晚的更正与实际完成证据在后文，旧命令不因此重新执行。

截至本次修复：Pilot8系列及Complex12的C/U/S各300更新、五方法60条81帧已完成。本次仅修复文档；[实验入口](experiments/README.md)和[文档索引](docs/DOCUMENTATION_INDEX.md)仍可直接使用。

<a id="history-records"></a>

## 一、此前累计正文：截至2026-10-22的累计记录

以下完整保留原有记录顺序、参数、命令、过程和当时结论，只调整标题层级。原记录中的未完成状态与后来完成状态共同构成历史，不能用后者替换前者。

<!-- RESTORED_HISTORY_BEGIN -->
### Session Handoff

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

更新时间：2026-10-20 20:09:57 +09:00。LoRA-300八例81帧评估全部完成，32项成果有效，两个批次退出0，GPU已空闲。本轮停止，不自动启动新训练或其他实验。

#### 当前接手：八例完成，直接查看成果

- 实际结果根目录 `outputs/vace/lora300_eval81/run_20261020_194300_145372/`，01–08各四文件，共32项。原始视频512×512、比较视频2048×544，均81帧/16FPS/H.264 High/yuv420p/BT.709并完整解码通过；PNG可读，临时查看图已清理。
- 唯一权重 `outputs/vace/lora_roof_smoke/run_20261020_165237_150325_2048720/training/lora_update0300.safetensors`，vace分支、scale1。固定81帧512/16FPS/30步/CFG5/seed20261018及原正负文本；Damaged填灰127+原二值ModelMask，合法全黑帧保留，GT推理后才读，不回贴或调色。
- 先P04→P06，查看两例全部81帧后在终端明确确认改善成立，再按原授权完成P01/P02/P03/P05/P07/P08；八个worker与两个批次全部exit0。批次369.2+1129.4=1498.6秒，各例峰值allocated17.141/reserved25.832GiB。
- P04屋顶凹槽持续填平；P06黑洞在全81帧保持闭合，没有后半圈重开，侧向棱线仍轻微起伏。这是训练题扩展。六例迁移中P05/P07/P08明显改善，P01/P02有限，P03整体基本持平且部分视角变差；P05前半圈还有小凹点/首尾差异。已查看八例全81帧局部对照、总览和Mask图；详细帧号与统一解码口径指标在EXPERIMENTS.md。
- 真实终端为 `vace_p01_17f:4.0`，窗口名 `lora300_eval81`，pane `%4`，已经回shell；NVML无计算/图形进程。可只读重连查看历史，不要再次运行推理入口。八例Base全部复用，Base补跑0、新训练0。
- 原test/composite_check/小样本run及源包69项大小mtime未变。新媒体只在本轮独立目录；模型/视频/图片/临时文件不入Git。后续方向建议保持骨干、扩大建筑补全LoRA训练覆盖后再研究几何/Depth，但没有开启下一轮的授权。

#### 历史：首次制图失败及获授权重跑

- 首次P04完成30/30步与解码，175.2秒、显存峰值17.141/25.832GiB；CPU四栏制图因PIL未转NumPy而TypeError，worker及批次退出1，未启动P06。临时目录清理导致该次原始预测丢失，不能用它评估效果。
- 修复统一像素类型并先保存最终01原始预测，增加 `--render-only` CPU补图模式；298项CPU测试通过（53.124秒），修复已提交推送 `ea51376`。用户回复“直接修复，然后再重跑”后才开始上述成功批次，无未授权自动重试。
- 本轮实际LoRA推理总计9次，包含最初失败制图后的P04一次及获授权重跑；最终成功交付8例。旧失败根目录未覆盖，成功结果使用独立时间戳子目录。相关GPU过程与异常均已保留在文档中。

#### 持续约定：GPU运行后更新文档并Git记录

用户明确要求：每次用户启动GPU训练/推理之后，接手时主动核实运行事实，更新四份根入口文档及必要的专项说明，然后审查、提交并推送相关代码/配置/文档，不需要用户再次提醒。运行中只记带时刻的进度，成功/失败/中断均如实记录；不因记录工作自动另起GPU任务或续训。

GitHub身份已实测为woshuaime，origin为 `git@github-scj:woshuaime/building_wan.git`。模型/数据/结果媒体/日志不入库；其他历史未提交改动保留，不混入本轮提交。持续规则已写入AGENTS.md第7节。

#### 最新接手：LoRA首轮完成，查看成果

- 现有run：`outputs/vace/lora_roof_smoke/run_20261020_165237_150325_2048720/`。重连 `tmux attach-session -t vace_p01_17f`，选择窗口3；实际pane为 `%3`。本轮复用已有会话，不能按通用示例误找 `vace_roof_smoke` 或另开同一实验。
- 最终 `runtime.status=complete, stage=complete, actual_updates=300`；loss.csv连续300条，P04/P06各150条；推理started/completed均6。Base/train/lora100/lora300均complete、exit_code0，两份LoRA各43,780,800 bytes，04/06各四项有效成果。总耗时749.247秒。
- 终端前5步已确认有限loss、有效梯度和LoRA参数变化；training_result也记录gradient_check_passed/parameters_changed为true。训练耗时550.933秒、峰值15.139/15.393GiB allocated/reserved；全流程峰值15.867/17.385GiB。用户截图16.7%是显存占比，GPU-Util为100%，单帧8GiB不能当作训练峰值。
- 两例窗口都固定B000–B016，P04/source1227、P06/source1848；按B000–B079内17连续帧Exact总白区最大选定，排除B080。正负文本逐字继承成功VACE配置，见 `configs/vace_roof_smoke_v1.json`；Damaged/Exact原样、填灰127和二值RGB Mask沿用原适配，GT只供训练target和后验比较。
- 程序顺序Base两例17帧→共享vace LoRA训练300真实更新→100/300各两例17帧→CPU制图；fresh进程重载原始模型避免融合累加，LoRA只加载vace、倍率1。训练rank=alpha16、目标q/k/v/o/ffn.0/ffn.2、恒定5e-5 AdamW、wd0、clip1、batch1、accum1、checkpointing、seed20261018。FP32 LoRA参数/BF16骨干和autocast，冻结DiT仍回传，T5/VAE编码后移CPU。
- 只保存两份LoRA、experiment.json和loss.csv；两样本各4成果。真实进度继承终端，不写run.log/worker.log；失败停止且保留权重，CUDA OOM不自动降规格，训练worker非0退出不能算完整成功。Loss下降或Mask内RGB误差降低不能替代结构闭合视觉检查。
- CPU预检和294项回归通过，150目标层/300张量/10,936,320参数匹配；本次文档维护又以空CUDA_VISIBLE_DEVICES执行294项CPU测试通过，45.607秒。只更新文档、只读核查现有任务，没有新增GPU调用或改训练程序。
- 已抽看04/06的 `03_训练进展对比.png`：五个视角中100/300步P04屋顶和P06开口均明显更接近完整GT。完整17帧运动/闪烁和用户人工验收尚未完成，runtime仍为 `visual_assessment=pending_user_review`，不要改写成全面三维成功。先看两例的02视频，必要时结合04 Mask图定位。
- 自有临时目录已清理，成功输出共12文件，原test/composite_check未动。入口没有完整训练状态resume；再次运行启动器会创建新实验，不能用这两份增量冒充恢复点。
- 此任务是训练题过拟合验证，不是独立测试；后续不得用学过P04/P06的LoRA冒充无泄漏初始化。完成后停，不自动做81帧、Mask扩张、Depth或扩大训练。

#### 已完成记录：八例缺损区域合成

- `outputs/vace/composite_check/01–08/` 各恰好三文件，八例SUCCESS、退出0、GPU推理0次；tmux `vace_p01_17f:vace_composite` 保留实际终端进度。使用 `scripts/composite_vace_results.py`，数据从只读Pilot8 ZIP按真实身份/帧号读取，ModelMask复用原推理 `adapt_images`。
- Composite只取白区原预测、黑区Damaged，未调色、羽化或修改Mask，GT仅对照与诊断选图。全黑Mask直接保留Damaged；两个视频81帧/16FPS完整解码通过，采用High/yuv420p/BT.709。原 `test/` 32文件SHA/大小/mtime全部不变，未改源数据，临时文件已清理，272项CPU测试通过。
- P01未损区域灰度和主体保持改善，但出现可见拼接细缝；P04屋顶仍有凹槽/台阶，重点看 `04/03_关键帧对比.png` 的B003/B066；P06黑洞仍在，重点看 `06/03_关键帧对比.png` 的B006/B020。其他样本也可见补丁边界。优先研究缺口内部结构生成，边界问题次之；当前结果不能证明三维一致性或所有运动形变已解决。
- 本次已停止，不自动开展Mask扩张、GPU推理、LoRA或新下载；不要因为原test和composite_check同存就删除/替换原预测。再次执行CPU入口会新建时间戳根目录，不应无故重复生成。

#### 已完成记录：八例离线三方对比

- 八例离线重排和RGB播放偏色修复均已完成，P01–P08全部SUCCESS、退出0，GPU推理次数0；当前八个三栏视频已变为High/yuv420p/BT.709，各目录仍严格四文件。独立32文件比对证实只有八个02改变，01与两张PNG全SHA不变、GT/Mask无缺失、自有临时目录清理通过。完整266项CPU回归通过。下一步关闭旧视频预览后重新打开，避免旧媒体缓存，不再执行推理。
- 当前入口为 `scripts/reorganize_vace_results.py`；默认只读，`--apply`对旧布局进行CPU重排，已经升级的目录如果还是RGB 4:4:4则只修复02三栏视频；已为兼容格式则只验收。原始预测缺失即失败，绝不触发VACE。
- `test/01–08`的固定源对应465/763/871/1227/1259/1848/2297/939不变。原始视频保留；新版三栏视频、三行五列总览和重命名四栏图见PROJECT_CONTEXT。不得将GT或其他样本代替预测。
- CPU任务运行在已有 `vace_p01_17f` 的 `vace_layout` 窗口，真实进度和退出码在终端，不写运行日志或JSON。使用空CUDA_VISIBLE_DEVICES，入口还拒绝Torch/DiffSynth导入。
- 用户报告原RGB三栏播放紫绿偏色：旧文件实际为High 4:4:4 Predictive/gbrp，不适合当前播放器。原260项测试只证实FFmpeg解码像素，遗漏播放器兼容性。修复为libx264/High/yuv420p/BT.709有限范围，保护01与两个PNG字节及文件身份；新检查包括编码元数据、白色背景、三栏颜色/帧序和单视频替换失败回滚，不加载模型。

#### 历史接手：保留01–03，仅恢复P04–P08（后续已成功）

- 用户下一条：`bash /mnt/windowsE/chuanjun/building_wan/scripts/run_vace_building_test.sh --resume --tmux`；在现有 `vace_p01_17f` tmux中会复用该会话并打印实际重连命令，不嵌套；新会话名仍 `vace_building_test`。只读复查加 `--resume --dry-run`，不能去掉resume直接覆盖重跑。
- 原因证据在tmux历史：P04 sample_preflight，`inspect_models(...verify=True)` 报 `Reused component SHA256 mismatch: text_encoder`，未进入该例模型加载。不是OOM，P02/P03各真实81帧成功，峰值17.14GiB allocated /25.73GiB reserved。当前没有仍运行的batch/worker。
- T5原件连续三次独立全SHA256均匹配批准 `d92de679881d38af9c89eff7bb1b6d6c9d96cb2b69831e4027e9ecabdd38eb23`，11,361,845,432bytes及inode/mtime/ctime未变。原失败未记录actual，故底层原因未确定，不能宣称磁盘/RAM/读取故障已修复。仍保留严格hash门禁，任何再失败立即停，不重试“碰巧通过”、不跳过验证或更改权重。
- 新 `verify_file_sha256` 打印expected/actual/path/bytes及前后stat，单次全读取并检测替换/修改。新 `vace_building_reuse.validate_completed_sample` 全解码四文件并逐像素查源身份、前后SHA不变；显式resume只接受连续成功前缀。parent/gate比对既有文件hash和待跑队列，之后重新复核才进入新worker。
- test/01–03各恰四文件，P01四SHA等于原成功目录，P02/source763和P03/source871的五视角Damaged、四栏Damaged/Mask/GT均对应。P01–P03不重新调用模型；队列仅P04→P08。04–08当前不存在。所有CPU测试与临时编码只在自有/tmp，不能冒充新预测。
- 本轮实际执行 `--resume --dry-run` 通过32.1s，输出 `verified completed prefix=['P02','P03']`、唯一队列P04–P08；全权重SHA、CUDA环境和七例CPU loader均通过。完整250项测试通过35.630s（新增16项既有结果验收、8项严格hash、20项恢复/终端路由），规定及新脚本语法/编译/diff通过。模拟resume验证不重算01–03、gate/parent hash一致、失败即停及native139、拒非连续/缺失/错号/软链接、清理自有/tmp、parent无Torch和终端参数传递。匿名gate事件UTF8编码最大七例四hash实测2928bytes，小于4096原子写上限。未启动GPU、修改权重/原始数据/历史结果或提交Git；自有临时目录无残留。

#### 此前接手：P01复用，P02–P08批量准备历史

- 最终启动：`bash /mnt/windowsE/chuanjun/building_wan/scripts/run_vace_building_test.sh --tmux`。新建/重连可见 `vace_building_test`；已在 tmux 则复用并显示实际重连命令。断线重连用 `tmux attach-session -t vace_building_test`，不要另起七例。
- 新 ZIP 位于 `data/buildingfiller_import/P02_P08_20261020/BuildingFiller_Pilot8_AllRes_v1.zip`，SHA256 `7f8eff9ddb3c05e43fe5a8623258f9dceb6fa61d547b244c4f2d441099b4fcf4`。CRC/6077载荷哈希/5832PNG解码/相机帧号/几何/有效人工 accepted 均通过，未解压原包或修改数据。包含 P01，但只核查身份；`training_ready/generation_verified=false` 不是训练发布许可，`generation_evidence_verified=true` 不等于 VACE 补全成功。
- 固定输出顺序：`02=P02/763`、`03=P03/871`、`04=P04/1227`、`05=P05/1259`、`06=P06/1848`、`07=P07/2297`、`08=P08/939`。512 输入每角色81帧；P02黑 Exact023–049，P03为000–016和071–080，后五例无黑帧，各自保留。
- P01 原结果 `outputs/vace/P01_465_81f_20261019_171510_1691517/` 仍保留；两视频81帧/16FPS及两PNG有效，源465图像面板身份通过。已实际执行新入口 `--prepare`，复制到 `test/01` 后再次检查四文件哈希与原件一致。`test/02–08` 还不存在；本轮不生成这些预测。
- 历史 P01 无 manifest，无法从视频反推历史 seed/权重/prompt。保留执行代码和冻结配置与本轮固定参数一致，用户确认原始81帧成功；不能声称媒体独立证明了全部历史参数。
- 原始正式 VACE、本地 T5/VAE/Tokenizer 完整哈希、CUDA/BF16/高效SDPA、无其他GPU进程、空间权限、全部七例实际CPU loader 合同已通过。启动时完整门禁再做一次；parent 不初始化 CUDA，七个 fresh worker 逐个调用同一81帧核心，GT020仅预测后读取；无 LoRA、offload回退、分段或参数更改。
- `scripts/buildingfiller_pilot8.py` 负责严格包验收和内存适配；`scripts/vace_p01_reuse.py` 验证/安全复制旧结果；`scripts/vace_building_test.py` 只调度 P02–P08。原始17帧JSON SHA仍为 `7e82161e270d8a24e231feb2ca95d08ae6e02e861ce5460a241730bfbcc07080`，没有修改。
- 每个成功样本严格两个视频+两PNG，名称沿用原四文件；CPU测试假数据只在隔离/tmp。只清理本轮自有系统临时目录，失败即停止并保留此前成功输出，绝不伪成功。若启动后部分成功，入口会拒绝再次覆盖已有02–08；需要另行确认恢复策略，不能直接自动续跑。
- 本轮最终完整 `scripts/tests` 206项通过（35.474s），新增14项交接包、13项P01复用、29项批量/共享核心/终端路由CPU测试；规定及新脚本语法、编译、`git diff --check`通过。正式入口实际执行 `--help`、`--prepare`、复制后的 `--dry-run`，均成功；未执行GPU分支。首轮有一个既有GT隔离用例的MP4文件字节哈希断言波动，未复现根因；测试改为更直接的全部81帧解码像素一致、总览hash一致、四栏前三栏不变/GT栏变化后，目标连续3次及完整套件通过；没有改编码器或推理逻辑。最终仅test/01四文件，无本轮系统临时目录残留，两个原ZIP及冻结JSON哈希未变；未提交Git。

#### 历史接手：P01 81 帧、只留四文件（现已完成）

- 用户命令：`bash /mnt/windowsE/chuanjun/building_wan/scripts/run_vace_p01_465_81f.sh --tmux`。已有 tmux 会直接复用当前会话并打印实际重连命令；否则新建/重连 `vace_p01_81f`，避免重复创建实验；未安装 tmux 时前台运行、不安装。
- 81 帧预检已实际只读通过：官方模型/共享组件完整哈希、原 ZIP/81 组相机与 Damaged/Exact、原 27 黑 Mask、当前 DiffSynth CPU loader、CUDA/BF16/高效 SDPA、无其他 GPU 进程、输出空间/权限。只输出 PASS/FAIL，没有保存新的审计或 CPU 派生文件。
- 代码复用旧适配器/模型检查/本地模型加载/视频验收；旧 17 帧配置不改，只在内存派生 81 帧。一次 GPU worker、一次全序列 pipe 调用；GT B020 在预测完成后才读，B080 不复制预测 B000。
- 新 ConsoleState 仅内存/终端，真实 scheduler tqdm + VAE 阶段。匿名 pipe 给父进程传真实阶段和峰值，不落盘。父进程不创建 CUDA 上下文，避免被子进程 NVML 误认其他任务；所有预检在 worker 或显式 dry-run 内执行。
- 必要四个编码文件位于独占 `/tmp/building_wan_vace81_*`，父进程监督 native/中断并在正常失败清理；发布期 TERM/HUP 也清理。只复制四个已验收文件到全新最终目录，未用危险通配符删除其他结果。若发布遇磁盘写入失败，可能留下本次部分最终文件，必须 FAILED，不谎称四文件成功。
- 成功后只有两个 81 帧/16FPS MP4 和两张 PNG：总览000/020/040/060/080、四栏020。无 GT 回贴/美化/三维质量推断。显存峰值仅正式运行后才能报告，发生 OOM 必须停下，不自动重试或更改规格。
- 本轮验证：新脚本 `--help`/`--dry-run` 实际通过；`git diff --check`、规定及新增脚本 `bash -n`/`py_compile` 通过，完整 `scripts/tests` 150 项通过（新增46项81帧CPU测试）。真实合成81帧双视频编码/解码、GT隔离、B080、四文件名单、tmux路由、native/中断/发布期信号清理均覆盖。`outputs/vace` 仍无新子目录，系统本次临时目录无残留，原ZIP与17帧冻结JSON哈希未变；未运行GPU模型或提交Git。

#### 2026-10-20 17 帧准备历史（旧输出不再可用）

- 官方正式文件现已存在，7,146,067,848 bytes，完整 SHA256 `c46a6f5f7d32c453c3983bbc59761ea41cd02ad584fb55d1a7ee2b76145847a2`；T5/VAE/4 个 Tokenizer 同样完整校验。不要再次下载，也不要误用下方 10-19 的缺权重历史状态。
- 新审计 `outputs/vace_model_audit/P01_465_20261020_20261019T161614Z/` 包含完整模型预检、实际环境与官方依据；新 CPU 准备 `outputs/vace/P01_465_17f_baseline_cpu_prepare_20261020_20261019T162331/` 已通过 CPU loader。报告时间采用 UTC，所以时间戳可能为 10-19；会话日期为 10-20。
- `scripts/run_vace_p01_465_17f.sh` 默认前台 `--run`，只有用户亲自执行才授权一次真实实验；`--dry-run` 只完整哈希 + CPU loader，不推理。tmux 已安装、未自动创建会话。终端启动/重连/分离命令见 [执行说明](docs/VACE_P01_EXECUTION.md)。
- 真实去噪进度由 `progress_bar_cmd` 按实际 30 步计数，VAE encode/decode 包装只记录真实阶段，vendor 自带 tile 进度不改。字节流实时转发同时落 `run.log` 和 `worker.log`；中断只停止自己的子进程组。
- 输入别名为 `input_damaged/`、`input_modelmask/`、`input_condition/`、`gt_reference/`，指向本次独立副本；真实输出 `raw_prediction/` 和 MP4，兼容旧 `prediction_raw` 相对别名。GT 不进 worker，评估在真实 worker 成功之后才运行。
- 独立结果模块验证 17 PNG、视频实际解码、FPS16/512，再生成三张指定图、可选同步 MP4、metrics/validation。只有全流程保存并验收完成才打印 SUCCESS；失败保存实际退出码/阶段/日志，报告写入失败也必须 FAILED。
- 原始模型真实加载、峰值显存和补全质量尚未实测；没有预测图或质量达标结论。未改冻结 JSON、旧训练/权重/缓存、第三方核心，未提交本轮或其他既有未提交工作。
- 阶段 A 验证：`git diff --check`、规定训练/续训与新启动/下载脚本 `bash -n`、规定及全部新增 Python 文件 `py_compile` 通过，`scripts/tests` 104 项全部通过。CPU 合成 fixture 测试覆盖实时无换行/中文输出、中断只终止自己的子进程、GT 隔离、真实 MP4 编解码与错误帧数/FPS、报告写入失败不误报成功。正式启动脚本只执行了 `--help` 与 `--dry-run`，未执行默认 GPU 分支。

#### 2026-10-19 P01 / VACE 准备历史

- 先读 [VACE 执行说明](docs/VACE_P01_EXECUTION.md) 与 [P01 交接方案](docs/BUILDINGFILLER_P01_VACE_HANDOFF.md)。实际执行端是 SSH Linux `vccip`，用户 `scj`，不能把 Windows 主机的 D 盘或 C 盘 SSH 配置当成服务器文件。
- 服务器 `data/buildingfiller_import/P01_465/` 已有 ZIP、SHA256 和 `Stage1_Closeout_Report.md`。本轮仅读取原件，未执行上传；Windows 端源路径/SSH 客户端/别名检查命令已提供，尚未在 Windows 实测。
- ZIP SHA256 `5a966a269866a1423c1efa38937fcce6ec6984f8fda78c35395abccab83d5bb8`；262 项哈希、ZIP CRC、243 PNG 完整解码、81 帧对齐/相机绑定、三对首尾闭合及随包校验均 passed。Exact 046–072 共 27 张全黑，不能删除。
- 审计报告、联系图和独立解压副本在 `outputs/buildingfiller_handoff/P01_465_20261018/`；原数据不改。只检查了 P01 512 子集，不把来源记录的全部八例当成本机逐例检查。
- DiffSynth 2.1.5 可导入，A6000 总显存 47.4 GiB。官方正式文件为 7,146,067,848 bytes、SHA256 `c46a6f5f7d32c453c3983bbc59761ea41cd02ad584fb55d1a7ee2b76145847a2`；官方文件头确认 1264/439 总/VACE 张量，结构可被本地双分支加载。
- 扩展搜索找到其他目录 VACE 候选，但文件 SHA256 为 `fcd12e2a8fab331ba0ab28dca371d90036a868287767f35677ff3f8e74db0969`，即便消除文件头 metadata 差异也不匹配正式载荷，禁止用于原始基线。详细路径与证据见 `outputs/vace_model_audit/P01_465_20261019/`，不能按文件名冒充原始模型。
- `configs/vace_p01_465_17f_v1.json` 保持原字节不变：005–021、17 帧、512×512、16 fps、seed 20261018、30 步、CFG 5。新增 `scripts/vace_p01.py` 已实现只读/CPU 准备/显式 GPU 三模式，真实准备目录 `outputs/vace/P01_465_17f_baseline_cpu_prepare_20261019/` 包含独立 Mask、填灰条件帧和映射，GT 单独供评估；落盘后 CPU 加载合同检查通过，没有生成预测。
- T5/VAE 完整 SHA256 已匹配官方转换组件，Tokenizer 可复用。缺正式 VACE 单文件；官方 HF/ModelScope 元数据和 HF CDN 可访问，项目盘空闲约 366 GiB。`configs/vace_p01_model_sources_v1.json` 固定来源/哈希；下载脚本只做 dry-run，下一步须先获得下载授权，再完整预检，再另获 GPU 授权。
- `--run` 始终核验模型哈希，GPU 子进程持有继承的项目锁，外层记录真实退出码，原始 PNG 与显式可选合成分开。禁止自动安装/升级、改第三方核心、自动降帧降分辨率或自动 offload 回退。实际 GPU 路径未测，不宣称补全成功。
- Git 账号已确认为 woshuaime；此前 P01 交接提交 `a2e8b4c` 已推 main。本次新增执行器/来源配置/检查与文档尚未提交，既有 T2V 未提交工作保留。未改原数据、权重或历史输出。
- 本轮检查：git diff --check、训练/续训/下载脚本 bash -n、训练/验证/VACE 入口和新测试 py_compile 通过，scripts/tests 51 项全部通过（含新增 15 项 VACE CPU 测试）。真实包只读复验、已有输出目录拒绝且内容不变、落盘输入哈希、冻结配置与 17 帧映射、默认预检不导入 Torch 检查通过；原模型目录仍为 9 个文件，旧缓存仍为 1992 项。PowerShell 仅审阅，未在 Windows 执行；下载与真实 GPU 路径未执行。

以下为 10-15 及更早 T2V 诊断交接，不能当作启动当前 VACE 或历史训练的授权。

#### 当前事实

- 工作副本 `/mnt/windowsE/chuanjun/building_wan`，分支 main；审计前 HEAD 为 `8a3720e`。后续以 `git status` / `git log` 的实际结果为准，不把旧提交号当成已同步状态。
- scj Python `/home/shi/miniconda3/envs/scj/bin/python` 已确认 PyTorch 2.11.0+cu128、CUDA 12.8、CUDA 可用；历史硬件为单张 RTX A6000。
- 单轨视频 2344；train/val/test 为 1992/234/118，统一 prompt。1992 缓存和共享 context 存在。
- 平铺单轨权重 `checkpoints/building_wan_a6000_single_orbit_all/` 共 28 份，400–11200；A100 历史 building_wan 39 份独立保留。
- 全部单轨对比视频已经生成，29 个完成元数据及文件位于 `outputs/validation/validation_all_single_orbit/`。不用默认重新生成。
- “8 epochs 正常完成”是待核实的历史报告：现存 loss 末步 11562、最高权重 11200、按保存参数推算预算末步 13536，日志缺少完整终态。不可自动补训或补造结束标记。
- GUI 采集 `src/` 和两份数据集工作流文档缺失；不能声称扫描器完整可运行。

#### 本次修复

- `scripts/wan_a6000_state.py`：从 checkpoint 段参数计算累计样本，换算不同 batch，识别本项目进程；支持可追溯的旧记录路径迁移、v2 暂停记录、所选进程停止和续跑预检。
- `resume_wan81_a6000.sh`：修复平铺 step-2400 默认路径，加入 `--dry-run`、参数/缓存校验、新顶层输出和 launcher 锁。
- `pause_wan81_a6000.sh`、`resume_from_pause.sh`：使用上述公共工具，正确传递 WAN_PYTHON；不再无条件报告训练成功。
- `train_wan81_a6000.sh`：默认独立输出，序列化启动器，拒绝覆盖未验证缓存。
- `wan_train_entry.py`：正常返回并最终保存后写 `training_completion.json`；logger step 仍保持 batch 口径。
- Python 验证入口：只读预检、固定划分与 prompt 检查、参数/来源一致时复用完成视频。
- `analyze_validation_videos.py`：v2 全图前景占比与二阶像素变化，写独立新目录，旧结果原样保留。
- 冻结划分生成脚本拒绝静默覆盖；增加 `scripts/tests/test_a6000_tools.py`。

#### 接手顺序

先读 AGENTS.md、PROJECT_CONTEXT.md、TRAINING.md、EXPERIMENTS.md 和本文件；检查 Git 状态、实际环境、进程及产物。详细证据和验证见 `docs/PROJECT_AUDIT_20261014.md`。

优先核实训练终态、源 OBJ 防泄漏及已有视频效果；逐栋 prompt 或补全使用独立实验。不要直接运行历史 A100/Slurm 或 Windows 命令。续跑是权重与样本预算续跑，不恢复 optimizer/RNG、梯度累积或 shuffle 顺序。

#### 保护与交接

data/models/cache/已有 checkpoints/outputs 默认只读；历史数据和权重未改。只有本轮新建串行测试产物按用户要求删除，见下方清单。原有未跟踪日志、验证产物和 diffsynth.egg-info 保留。未调用 Claude worker，没有自动提交、推送或 pull；需要同步时遵循 AGENTS.md 的非强制 main 流程。

#### 复审补修与验证

- 先解析 args.run 再加锁，验证 --ru/--r 与 --run 相同，预检不获取锁。
- 短 batch 会随预分组 shuffle；来源与目标 batch 存在短组时，只在完整 epoch 边界允许推断游标，其他情况明确拒绝。不要恢复旧的“短尾总在最后”公式。
- 暂停兼容等号、分隔参数、空格和相对路径。
- scj 缺 pidfd API；通过系统 Python 控制 pidfd，核对项目命令及启动时间，避免向复用 PID 发信号。真实 CPU 测试已验证记录、身份拒绝和停止；未停止任何正式训练。
- 早期审计的新工具 23 项与既有训练工具 12 项均通过，无跳过；新增测试覆盖真实 CLI 的锁冲突与真实 CPU 进程生命周期。随后获授权的 GPU 诊断见下一节。

- 最后预检曾在原 PyTorch 权重头部读取路径退出时出现 native 内存释放错误；当前头部检查改用 NumPy 后端，并验证预检不导入 torch，错误参数必须正常以退出码 1 拒绝。此改动不证明正式训练的原生崩溃根因已修复。

#### 2026-10-15：GPU 诊断已结束，禁止自动继续

- 普通反向 GDB 基线在新增 166 batch 后（loss step 11366）触发 SIGSEGV，
  启动器退出 255；现场为 UnsafeViewBackward0 析构/计算图释放。首次非法写入
  未定位，根因未确认。logs/native_stability_20261014/baseline.log 和
  baseline_result.json 保留；旧 PID 不可复用。
- Valgrind 覆盖 196 batch，报告 0 错误后主动停止，退出 143；GPU memcheck
  覆盖 4 batch / 一次累积更新，报告 0 错误后主动停止，原计划 8 batch 未完成。
- 8 GiB memtester 一轮与 CPU 运算校验 120 秒均退出 0，不能排除所有硬件问题。
- 固定种子普通/串行短对照各 8 batch、各复测一次，均正常退出。更新前 loss
  相同，更新后同模式也有波动，最大权重差 3.0517578125e-05，未逐位一致。
  普通反向 256-batch 对照也正常退出，原生故障是间歇性的。
- 串行完整测试：10-15 03:52–06:07，seed 20261015，batch 1 / 累积 4 /
  worker 0，从历史 step-11200 权重续跑；新增 2336 batch，step 11201–13536，
  loss 连续且全部有限，末值 0.00538101838901639。6 份新权重各 600 个 BF16
  张量全有限、键名/形状匹配，Python 正常退出，无原生崩溃。这次独立
  weights-only 预算测试不能替代历史正式训练终态证据，不能证明根因修复。
- 旧 GDB 在正常退出后执行不可用的 py-bt，原始 launcher 码为 1，已与
  exited normally 证据分开核对。scripts/wan_gdb.py 已修复误判，并增加正常
  exit 0、Python exit 9、SIGABRT、SIGSEGV 的真实 CPU GDB 回归；该 GPU 长测
  启动早于修复，仍使用旧命令，不冒称新 helper 已完成 GPU 长测。
- scripts/check_wan_lora.py 通过 CPU 完整读取 BF16 payload 并检查有限值、
  可选参考键名/形状。WAN_SERIAL_BACKWARD 默认仍为 0，串行选项只是候选绕过。

#### 用户要求的串行产物清理

清理前复核 loss、完成标记、退出证据以及 6 份权重哈希和完整读取报告。
随后删除以下 3 个新建目录及对应串行日志、混合对照报告、临时监督脚本和 pyc：

- checkpoints/native_stability_20261015_serial_full
- checkpoints/native_stability_20261015_parity_serial
- checkpoints/native_stability_20261015_parity_serial_repeat

共删除 8 份权重、25 个日志/临时脚本文件，合计 350824306 bytes。
结果只保留文档摘要，原始串行报告已删除。普通反向对照、基线崩溃和其他
内存诊断证据保留。历史平铺权重仍为 28 份，step-11200 SHA256 仍为
4a085810854b550cdd912e3edebfbe74f4d9229dc67abd623fe84dc002743161，未变。
1992 个缓存和既有验证视频保留。核对时训练与监督进程均已退出，tmux 无会话；
未向旧 PID 发信号，没有重新启动 GPU 作业。后续遵守用户最新停止要求。

详细诊断见 docs/NATIVE_STABILITY_20261014.md；首次非法写入仍未定位，
不可把 GDB 误报修复、一次串行通过或 CPU/RAM 阴性结果写成原生崩溃已根治。

#### 清理后的代码检查

git diff --check、5 个项目 shell 入口 bash -n、训练/验证入口和诊断工具
py_compile 均通过。scripts/tests 的 36 项测试与既有训练工具的 12 项测试
全部通过，无跳过；只使用 CPU 和临时测试进程，没有启动 GPU 训练或推理。
<!-- RESTORED_HISTORY_END -->

<a id="update-20261023"></a>

## 二、2026-10-23：阶段更新与当前资料补全

下面继续保留357b09f阶段补充的结果、参数和操作说明。该阶段曾把历史移到归档、部分原文页改成导航；这一文档组织做法已由第三节的用户更正取代，实验事实和既有检查结果保留。

<!-- RETAINED_UPDATE_BEGIN -->
### 会话交接

核对日期：2026-10-23（UTC+09:00）。本次任务为“全部项目Markdown细致更新”，没有启动训练、推理、外部worker或新实验。

#### 1. 接手顺序

1. 阅读[AGENTS.md](AGENTS.md)、[当前状态](PROJECT_CONTEXT.md)与[操作手册](TRAINING.md)。
2. 从[实验目录](experiments/README.md)确认目标是Pilot8、Complex12还是历史T2V。
3. 核对git status/log及对应run的真实状态，不能从历史快照的PID或“下一步”直接行动。
4. 查看[完整文档索引](docs/DOCUMENTATION_INDEX.md)区分当前说明、专题历史和冻结档案。

#### 2. 最新成果已经完成

Complex12的C/U/S均300更新，B/L/C/U/S各12条81帧；60轨迹、4860PNG、12视频、12总览、指标及中文报告齐全。progress.json为complete，无待自动续跑任务。

[结果入口](runs/ComplexSingleOrbit_Rev1_Pilot_20261022/00_看结果/README_从这里开始.md)提供12栋身份、媒体链接与训练/验证表。S的平均数略领先U，不代表结构全面改善；细部弯折、保留区变化、闭环代价均已写入[报告](runs/ComplexSingleOrbit_Rev1_Pilot_20261022/00_看结果/最终实验结论.md)。

#### 3. 重要路径与兼容关系

| 内容 | 位置 |
| --- | --- |
| Complex12唯一专用源码 | experiments/vace/complex12_rev1/scripts/ |
| 固定run | outputs/ComplexSingleOrbit_Rev1_Pilot_20261022/ |
| 新浏览入口 | experiments/vace/complex12_rev1/runs/20261022/，目录链接 |
| 原scripts兼容路径 | 固定run/scripts，指向新源码 |
| 当前冻结配置 | 固定run/resolved_config.json，配置ID以真实JSON为准 |
| 三组正式权重 | 固定run/checkpoints/C、U、S/step300.safetensors |
| 恢复入口 | 固定run/resume.sh；已完成时直接返回 |
| 历史L权重 | outputs/vace/lora_roof_smoke/run_20261020_165237_150325_2048720/training/lora_update0300.safetensors |

旧resume.sh和结果路径不因源码迁移失效。新想法必须新建实验目录和run，不能改写当前完成标记或冻结配置。历史LoRA和原始数据不复制进新源码目录。

#### 4. 必须延续的事实

- C在挂载恢复后从40次更新继续到300，完整恢复optimizer/RNG；新U/S各自从共同新初始化开始。
- B/CS04在保存完整预测后退出−6，经独立验证后复用；不能称全部60个worker都正常退出。
- 旧P04/P06 LoRA学过这两栋，不能当无泄漏初始化；CS06/source1251不是P06/source1848。
- 60条Complex12轨迹有连续逐帧图复核，不声称实时高频闪烁已被量化或三维恢复已验证。
- 原生崩溃根因尚未定位；历史T2V完整预算结束仍缺独立证据。
- 现有1992个T2V缓存为.pth；共享文本context可复用的前提是同一prompt。
- 扫描器GUI源码缺失；Windows命令和旧Slurm流程不能当当前A6000操作。

#### 5. 本次文档更新与原有工作区

接手时已有历史T2V代码、诊断工具和若干Markdown的未提交改动。用户此次授权更新所有项目Markdown，因此相关文档纳入本次维护；已有非Markdown代码保持原样，不混入文档提交。

旧迁移页、扫描器README及早期VACE操作原文保留在[本次归档](docs/history/20261023_before_md_refresh/README.md)；上一轮四份根文档的字节级快照继续保留。冻结run报告、原始数据包说明、第三方文档和工具档案不改写为“当前状态”。

目录整理提交为ccfe24d。文档更新后的提交以实际git log为准；不把Git工作区HEAD当作既有run的唯一源码证明。

#### 6. 验证与下一步

CPU检查按TRAINING执行；原6466个成果文件和历史权重保护，不为更新文档重新计算大权重哈希或跑GPU。文档核对范围与本次实际检查结果记录在[文档索引](docs/DOCUMENTATION_INDEX.md)。

下一轮实验尚未授权。当前只交付已有结果与完整文档；报告中的配对多种子建议不能自动转为执行任务。
<!-- RETAINED_UPDATE_END -->

<a id="history-repair"></a>

## 三、2026-10-23：恢复原文件内的持续历史

用户明确要求长期MD保留“从以前到现在”的更新。先前仅保留当前摘要、让读者另找归档的处理不符合要求；本次将上述旧正文直接恢复到原文件，同时保留后续更新，没有回退实验结果或把完成状态改回执行中。

以后在本文件按日期追加阶段进展、失败与修复、参数变更、结论和核查范围。需要纠正旧结论时，说明原判断、后来的证据及新结论；原记录继续保留。可以在顶部维护简短状态和阅读索引，不能用摘要或归档链接替换历史正文。

本次修复依据原文件备份及Git记录恢复，没有补造新的运行经历；原数据、权重、视频、指标、冻结报告和现有非Markdown工作保持原样。此次检查与恢复范围见[文档索引](docs/DOCUMENTATION_INDEX.md)中的后续补记。

## 四、2026-10-24：upload报告已建立，后续会话继续遵守

本次补记采用UTC+09:00。用户要把每组实验的详细文字报告带回家分析。现已创建根目录 [upload/README.md](docs/reports/README.md)，并完成 [Complex12 Rev1完整实验报告](docs/reports/20261022_Complex12_Rev1_十二栋单轨实验报告.md)；该文件可独立阅读，关键参数、训练/验证表、逐栋观察和下一步建议都在正文。

Complex12实验本身仍是已完成状态：C/U/S各300更新、五方法60轨迹、4860 PNG、12视频与12总览。此次仅编写报告，没有启动GPU、复制大成果或向外部机器传输。原冻结结果位于outputs/ComplexSingleOrbit_Rev1_Pilot_20261022，报告不替代其证据。

接手应保留两个判断：普通LoRA的改善已经较大；结构加权S只有小幅平均收益，部分几何问题未解决、保留区和闭环有代价。下一项建议是多训练种子下的配对C/U/S复核，不是已经执行的新实验。B/CS04异常退出与C从update40恢复的原记录不能删。

以后每完成一组实验，在upload增加对应报告并更新索引，正文包括实际方案、执行、错误恢复、结果、局限与建议；同步四份根长期MD和实验README，继续按日期累积。未完成或失败也诚实记状态；不凭目录名自动上传，不凭建议自动开GPU。持续规则见AGENTS第10节；本次检查与Git记录见文档索引及实际提交。


## 2026-10-26：OriginalHard 已有权重评测启动快照

核查时间：2026-10-26T01:27:12+09:00。用户已授权对上传的 OriginalHard 使用已有 B/L/C/U/S 跑完整 81 帧，并要求“旧的相同的就不用跑了”。本轮新增训练更新为 **0**，C/U/S 沿用已完成的 Rev1 step300，L 为旧 P04/P06 参考。

新实验入口：[OriginalHard](experiments/vace/complex12_originalhard_eval/README.md)。真实 run：`/mnt/windowsE/chuanjun/building_wan/outputs/vace/complex12_originalhard_eval/run_20261026_012033`。源码位于 experiments/vace/complex12_originalhard_eval/scripts，旧大结果保持原位。

逐帧核对后，CS01–CS08 的 GT/Damaged/Exact/结构图及相机记录与旧版一致，五方法共40条预测已解码后链接复用；CS09–CS12 的缺损不同，新增20条推理。最终展示60条，其中40条复用、20条新推理。新缺损中的CS09/10/11来自旧训练身份，CS12来自旧验证身份；应单独汇总四栋及3/1子组，不能称为十二栋新建筑泛化。

此刻 runner PID 1678408 实际存活，tmux 为 complex12_rev1:originalhard81；状态 running，当前 infer_L_CS09，有效轨迹 41/60（复用40，新推理1）。这是一条运行中快照，不代表全部推理、媒体或视觉结论已经完成。

接手先查看该run的progress、tmux及实际PID，继续已有队列；不把终端读取超时当作失败，不重启活进程。40条旧预测是指向旧run的链接。GPU结束后仍需12栋媒体验证、新困难四栋完整轨迹复核、中文结论、upload详细报告、长期MD追加和相关Git提交。当前不要提前写complete或效果最好。


### 2026-10-26 后续交接：用户要求启动后即可结束对话

用户进一步明确“跑起来就行，就可以结束这轮对话了，不需要实时监控，我在vscode的tmux能看到过程即可”。01:31:02（UTC+09:00）核查时，runner与C/CS09 worker实际存活，C去噪17/30，40条复用、2条新增已完成；VS Code所连tmux客户端位于complex12_rev1的originalhard81窗口。

按此要求结束本轮主动跟踪，保留既有队列继续运行。队列包含剩余推理、统一指标、12栋视频/总览和复核图；计算结束状态为awaiting_visual_review。详细视觉分析、最终中文结论、upload实验报告和完成文档需下次接手核对真实产物后补齐，不能将本轮“已启动”写成“实验已全部完成”。长期文档的历史正文和旧实验产物继续保留。


## 2026-10-26：OriginalHard 完整轨迹复核与结果收尾

复核记录：2026-10-26T02:41:09+09:00（UTC+09:00）。本次接手已核对20个新worker退出0、40条复用，共60条81帧/4860 PNG，12视频/12总览和统一指标均完成；用户要求审查困难结构效果后，逐段查看CS09–CS12全部81帧联系图及六个原尺寸问题帧。新增训练更新0，本次没有启动新GPU任务。此前启动/待复核快照按原文保留。

run：`/mnt/windowsE/chuanjun/building_wan/outputs/vace/complex12_originalhard_eval/run_20261026_012033`。直接观看入口：[00_看结果](runs/vace/complex12_originalhard_eval/run_20261026_012033/00_看结果/README_从这里开始.md)；完整可携带报告：[OriginalHard已有权重评测](docs/reports/20261026_Complex12_OriginalHard_已有权重评测报告.md)。最终结论在run的00_看结果/最终实验结论.md，核查后progress更新为complete。完成指执行和报告完整，不表示补全质量全部合格。

CS09、CS11明显改善；CS10连接面/折线仍错，C的MAE最低；CS12错误折面及首尾形状差异明显，旧L反而最好。新缺损四栋B/L/C/U/S的MAE为0.069922/0.036078/0.036619/0.036443/0.035899。S比B降低48.66%，但比C/U只低1.97%/1.49%；S相对C保留区变化增加4.17%、全图闭环误差增加13.78%，不能称S稳定胜出。CS12的S首尾缺损区误差0.126121，L为0.029390。

身份不能混淆：CS01–CS08输入不变且五方法复用；CS09/10/11是旧训练建筑新缺损，仅CS12为旧验证建筑新缺损。不是12栋全新建筑泛化，不能用完整8/4均值掩盖困难4栋。视觉结论来自连续静态帧与原尺寸图，视频有程序全帧解码证据，本次未做实时播放或量化高频闪烁。

接手先看最终中文结论和upload完整报告。此前“补齐报告”的待办本次已处理；不要再次启动队列或重算已成功的推理。下一步尚未获GPU执行授权，最有信息量的是普通C的困难缺损覆盖对照，保持独立验证。最终检查及Git结果见文档索引和实际提交。

收尾实测：2026-10-26T02:42:50+09:00，progress=complete；60轨迹/4860 PNG与12总览可读，12视频完整解码证据齐全。298项CPU回归（57.214秒）及9项专用检查通过；详细检查见文档索引和run/logs/final_review.done.json。


## 2026-10-26：C_mix 固定配比实验启动与后续交接

核查时间：2026-10-26T22:26:41+08:00。用户授权一组普通C_mix的300更新、16条81帧推理及配对指标/视频，随后要求确认训练启动即可结束对话，视觉复核和最终报告等待另行通知。当前running，已记录33/300次真实优化器更新、推理0/16；这不是完成或效果确认。

实际run：`/mnt/windowsE/chuanjun/building_wan/outputs/vace/complex12_cmix_pilot/run_20261026_222008`。研究入口：[C_mix](experiments/vace/complex12_cmix_pilot/README.md)，观看入口：[00_看结果](runs/vace/complex12_cmix_pilot/run_20261026_222008/00_看结果/README_从这里开始.md)。tmux为`complex12_rev1:cmix_pilot`（%2），runner PID 2179781，GDB worker PID 2179822。

从旧Rev1 shared_initialization及原始VACE开始，新AdamW，普通C损失与参数不变。旧300行顺序/窗口/随机字段保留；局部Random(20261026)按CS09/10/11抽20/14/16行Hard，合计Rev1 250/Hard 50。验证CS02/04/08/12任何版本不入训练。条件缓存按版本、建筑、窗口隔离；合法零scheduler权重计数、不重抽不补步。两版改变了缺损位置与连接线索，不是同一缺口单纯扩大。

队列依次完成300更新、Hard CS09–12和Rev1 CS01–12共16条/1296原始PNG、原指标与分组/逐栋新旧变化、Rev1退步项、32视频和六张固定问题帧。旧C结果复用；Hard CS01–08展示复用新Rev1；不重跑B/L/U/S。计算结束标记awaiting_visual_review，用户通知后再进行完整视觉复核、run中文报告和同内容upload报告。当前不提前写效果结论。

本轮9项专用CPU检查通过（0.658秒），298项项目CPU回归通过（50.410秒），规定shell语法/Python编译与差异检查通过；没有额外GPU试跑。旧run、数据、第三方引擎及19项无关工作区修改保持原样。冻结配置ID：`386098b4cc71d7a446b5d2dcba635e8a8a3142dcaa3e6bd8629299406fb0c545`。

下一次接手先核对真实progress、训练完成标记/版本计数、16个推理标记和评测退出，再做视觉复核。重点Hard CS10/B024、B058及CS12/B000、B080，同时检查Rev1逐栋退步。按用户要求本轮不持续监控到结束，最终报告等待通知；若失败则按真实原因修复，保留状态并接续，避免重复成功任务。


## 2026-10-27：C_mix 完整评测、视觉复核与收尾

接手先读[本轮完整报告](docs/reports/20261027_Complex12_C_mix_混合训练与配对评测报告.md)及[结果入口](runs/vace/complex12_cmix_pilot/run_20261026_222008/00_看结果/README_从这里开始.md)。真实run：`/mnt/windowsE/chuanjun/building_wan/outputs/vace/complex12_cmix_pilot/run_20261026_222008`。此前33/300与等待用户通知为历史快照；本次用户已经通知收尾，训练、评测与视觉/报告均已完成。

已完成一个C_mix的300更新（250/50）、16条81帧/1296PNG、32视频；Hard六张固定问题帧未替换，新增Rev1 CS10/B020。训练及16推理/CPU评估全部EXIT 0，无本run实际恢复/重试。全16条000–080静态连续帧复核完成；没有实时播放或三维/定量闪烁验证声明。

主要结论：CS10连接仍错（Hard MAE−4.07%、Sobel+12.06%）；CS12折面和首尾未解决（缺口首尾0.115625→0.117000）。Rev1有10/12栋MAE退步，CS10从0.009775升至0.127054并产生明显条纹。当前保留旧C参考，不能将像素均值小降写成结构恢复成功。

后续仅建议同入口纯Rev1复现对照，先确认CS10异常退步来源；本轮任务已停止，不自动执行建议、扩训练、增加预算或启动Depth。Hard只有50次样本更新且CS12是唯一未训练建筑，结论限于本次开发对照。

结果目录不搬动，旧run/数据/权重/原PNG不改；新run报告与upload报告同内容，长期MD追加保留全部历史。提交仅收尾相关Markdown，已有19项非Markdown工作区修改继续保留且不打包。最终CPU检查与Git记录见本节后续实测补记和实际Git历史。

### 本轮收尾检查实测（2026-10-27T01:46:25+09:00）

298项项目CPU回归通过（49.876秒），9项C_mix专项通过（0.706秒）；规定shell语法、Python编译、git diff --check通过。1296原PNG本次全部解码，32视频元数据核对，完整视频解码/同帧验证沿用实际生成记录；16条全81帧静态复核和七张原尺寸问题图核对已完成。无新GPU任务。

run与upload报告内容一致，新增链接有效；11份既有MD完整历史前缀保留。progress更新为complete，原评估日志的待复核快照保留；最终依据见当前run的logs/final_review.done.json。19项已有非Markdown工作不纳入本次提交。


## 2026-10-27：Orbit17线性/循环配对实验已启动

核查时间：2026-10-27T20:16:32+09:00（UTC+09:00）。用户已授权线性组和循环组都执行，并要求确认实际开始训练后结束本轮对话。当前status=running，C_lin17已完成22/600次真实AdamW更新，C_ring17为0/600（待串行执行），推理0/40；日志已有有限loss及参数实际变化。这是启动快照，不是两组完成或效果验证。

固定run：`/mnt/windowsE/chuanjun/building_wan/outputs/vace/complex12_orbit17_pair/run_20261027_200842`。专用源码与说明：[Orbit17实验](experiments/vace/complex12_orbit17_pair/README.md)；[结果导航](runs/vace/complex12_orbit17_pair/run_20261027_200842/00_看结果/README_从这里开始.md)。tmux=`complex12_rev1:orbit17_pair`（%3），runner PID 2469437，GDB worker PID 2469491；源码提交`1a82bd5`。

已启动的同一队列包含：线性0→300、四条81帧复现探针与CPU提前核对、完整状态恢复线性301→600、循环0→600、循环300四条探针、两组600各16条正式预测，最后统一CPU评测和视频。提前核对保留复现证据，不因主观效果选择性取消循环组。总预算两组各600、40条81帧、3240原PNG；计划48视频、7固定问题图和4张七行探针总览。旧C两版原预测直接复用，无新增B/L/U/S/C_mix推理。

两组均只用Rev1训练8栋CS01/03/05/06/07/09/10/11，验证CS02/04/08/12不变；Hard只评测。普通C、原VACE骨干、共享初始LoRA与各自新AdamW，rank/alpha16、lr5e-5、17帧、BF16骨干/FP32 LoRA等原设置保持。线性窗起点0–63，循环窗起点0–79按模80取17帧，080不入训练；跨界先同步取完整17帧再编码。原线性前300行保留；后300行用局部Random(20261027)，循环起点另用Random(20261028)，其他随机字段逐行配对。合法零scheduler权重照常计数，不重抽补步。

本次实测14项Orbit17专项CPU检查通过（1.466秒），298项项目CPU回归通过（50.203秒），规定shell语法/Python编译及git diff --check通过；没有额外GPU试跑。准备时覆盖图首次因服务器缺少matplotlib失败，随后改用现有Pillow生成并通过；没有安装依赖，未重复GPU任务，prepare.log保留实际错误与后续成功。旧run、原始数据、模型、第三方源码及19项既有无关工作区修改保持原样且不纳入本轮提交。

每10更新保存完整恢复状态，300/600保存LoRA，300另保留恢复点；两组状态独立。缓存按版本/建筑/完整有序frame_ids/编码设置区分，放在新run。自动队列完成后标记awaiting_visual_review；之后按用户通知进行完整轨迹视觉复核、run最终中文报告及upload同内容便携报告。此时不能预先宣称循环优于线性，也不能把视频解码当人工播放或三维验证。新预算、配比或模块不自动展开。


## 2026-10-29：Orbit17配对实验复核与最终报告完成

接手从本节和[详细便携报告](docs/reports/20261029_Complex12_Orbit17_线性与循环窗口配对实验报告.md)；[直接看结果](runs/vace/complex12_orbit17_pair/run_20261027_200842/00_看结果/README_从这里开始.md)开始，之前启动时刻和C_mix结论保留。

计算于2026-10-27T23:41:29+09:00结束，用户随后通知复核/报告收尾；10月28日至29日完成本次复核。实际run为`outputs/vace/complex12_orbit17_pair/run_20261027_200842`。两组各600真实AdamW更新、40条81帧/3240原PNG、48视频、7固定问题图和4张最终七行探针总览齐全；另保留4张早期探针图与1张覆盖图。45个队列worker均单次启动、EXIT 0；线性300→600为计划内完整optimizer/RNG恢复，循环连续0→600，没有失败后回放或新增GPU任务。

同为600更新，ring对lin在16输入中MAE 13个改善、Sobel 10个改善，但known MAE 12个退步、全图首尾MAE 15个退步，Hard四栋缺口首尾全部退步。四组MAE变化分别为Rev1训练−7.73%、验证−2.68%、Hard训练身份三栋−11.98%、Hard验证CS12−12.56%；不能写成循环普遍解决闭环。

Hard CS12旧C/lin600/ring600缺口MAE为0.056055/0.023890/0.020890，主要错误折面明显缓解；缺口首尾为0.115625/0.017480/0.018376。两组600均改善，预算贡献不可归于循环独有。Hard CS10/B024连接仍错，B058局部有改善；ring相对lin MAE−17.07%仍不代表结构修复。Rev1整体均值改善，ring相对旧C仍有CS01/06/08/10四栋MAE退步；未见前轮C_mix CS10大面积条纹。lin300四探针对旧C的MAE差在±0.72%内，为近似复现，不是逐bit复现。

本轮方法保持原VACE普通C，仅比较纯Rev1线性/循环17帧，不能与C_mix的250/50训练身份混淆。最终权重在本run checkpoints/C_lin17/step600.safetensors和checkpoints/C_ring17/step600.safetensors；原预测、逐帧/逐栋、端点和分段CSV均在run。00_看结果优先Hard CS10/12、Rev1 CS10。

本次CPU完整解码3240原PNG、48条视频及16张展示PNG；全部40条000–080通过连续静态联系图复核（缩略内容），7张固定问题图按完整512内容检查。没有实时视频播放、定量闪烁或三维验证，不能把文件可读写成模型效果全达标。原evaluate.done的待复核状态与既有启动正文保留为历史，当前交付状态以progress和logs/final_review.done.json为准。

下一步仅建议第二训练随机序列的600更新线性/循环配对复验，检验像素收益与首尾代价是否可重复；尚未执行或排队。Hard未训练建筑仅CS12，是开发验证，不能夸大泛化。旧run、权重、原始数据/预测和已有报告保持不变；本次收尾不自动开启任何训练、推理或新模块。

本轮只追加相关Markdown并完成Git记录，19项此前无关代码/脚本修改继续留在工作区，不得在下次维护中顺带提交或重置。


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


## 2026-11-09：0号建筑点云原版VACE报告交接

用户已要求这次详细报告及以后每组实验统一归档。使用已有根目录upload，不另建目录；[本次报告](docs/reports/20261109_0号建筑点云_Wan21_VACE原版基线_实验报告.md)与[总索引](docs/reports/README.md)已补齐。此要求持续有效，完成/失败/部分完成均如实记录并主动同步长期MD，不再等用户提醒。

唯一run：`outputs/pointcloud_vace/0_v2_base/run_20261109_021750`。一次原版VACE推理、无LoRA/训练，81×832×480/16FPS、30步、CFG5、seed20261018，worker退出0。结束东京02:27:48（服务器01:27:48），339.223秒；81原PNG/2视频/5比较PNG齐全。前一次派发记录不删，不能把GPU空闲误认为没运行，更不能重跑。

本次静态检查全部81帧建筑区域及六个原像素局部：密集规则暗底点阵替代灰墙，尚未达成自然稀疏点云外观；原观测点重绘，输入首尾相同但预测白区首尾MAE75.957650/255。未实时播放、未做量化闪烁/三维点跟踪或GT恢复。仅完成报告和CPU复核，没有新GPU任务。最终依据新增在`outputs/pointcloud_vace/0_v2_base/run_20261109_021750/report_review_20261109_024727/final_review.json`，原status/log/config等冻结证据不倒改。

已有19项无关代码/未跟踪文件保持原样且不纳入此次文档提交。下一次如继续研究，先看已有对比视频，GPU对照仍需新授权。


## 2026-11-09：0号建筑点云V3三墙对照启动准备

快照时间：2026-11-09T17:52:02.437838+09:00。用户已明确授权本组仅一次原版VACE视频补全，并要求确认本run第1/30步完成或sampling_started.json生成后立即结束会话。实际输入与V2是不同文件，V3保留A/B选区、只增加C墙约5.72米空区（米制尺寸为用户描述，未独立测量）。无新增训练/LoRA/参数搜索授权。

研究入口：[V3三墙实验](experiments/pointcloud_vace/0_v3_base/README.md)；本run：`outputs/pointcloud_vace/0_v3_base/run_20261109_175027`。已有解压输入与data/pointcloud_upload/0_v3_input.zip的三个成员逐字节一致；视频SHA256前16位16eb946b679a056a，mask前16位db445e937f7f0e9a。两视频均81帧832×480/16FPS、逐帧时间戳对齐；mask严格0/255、白区对应RGB127，提示词为包内原文且与V2字节相同。V2白像素移除0，新增C白像素跨81帧合计487026，新增区域外RGB变化0；000/080输入和mask相同。

代码只在experiments/pointcloud_vace/0_v3_base/scripts/run.py做prepare适配，worker/采样/保存/supervise与V2相同；正式model与inference字段已与V2 run_20261109_021750/config.json逐项相等：原版Wan2.1-VACE-1.3B、无LoRA，seed20261018、30步、CFG5、shift5、VACE scale1、BF16、tiled VAE、full memory，negative为空、无扩写。实际传vace_video和vace_video_mask，080保留真实预测，不分段/抽帧/缩放；无旧训练缓存。

本快照为prepare完成、正式GPU尚未派发；原版权重/T5/VAE/tokenizer完整校验与现有scj/A6000环境检查通过，无其他GPU作业。实际派发身份看本run launch.json、run.pid/worker.pid；第1步完成证据为sampling_started.json或日志completed_steps=1，加载完成不算。后台按V2自动保存raw_vace.mp4、81 raw_frames、三栏input_mask_raw.mp4、日志、配置和真实exit.json。

效果留待输出后复核，不预写C墙补全、A/B点阵或闭环结论；后续完成或明确失败收尾时报告写`upload/20261109_0号建筑点云_V3三墙对照_Wan21_VACE原版_实验报告.md`并登记upload索引。旧V2/mesh实验和原长期历史保留，不重复已成功推理。


### 2026-11-09：V3三墙对照后台派发快照

2026-11-09T17:58:21.608660+09:00：已派发独立session 4037385，父PID 4037385、GPU worker PID 4037389，stdin=/dev/null，日志为`/mnt/windowsE/chuanjun/building_wan/outputs/pointcloud_vace/0_v3_base/run_20261109_175027/run.log`，身份另存本run launch.json/run.pid/worker.pid。本快照记录后台派发，正式采样验收以本run sampling_started.json或completed_steps=1日志为准。实际配置逐项等同V2，V3输入指纹及包内prompt已核验；298项CPU检查通过（51.218秒），规定语法/编译/diff检查通过。用户要求首步完成即结束会话，不等待完整媒体或效果；后台将自动保存本次产物及真实退出，后续再补upload详细报告，不重跑成功任务。


## 2026-11-09：V3三墙对照报告交接

用户通知本组结束并要求按项目MD写报告，现[upload详细报告](docs/reports/20261109_0号建筑点云_V3三墙对照_Wan21_VACE原版_实验报告.md)及索引已补齐，原文件历史只追加。run：`outputs/pointcloud_vace/0_v3_base/run_20261109_175027`，一次原版VACE、无LoRA/训练，81帧832×480/16FPS、30步、CFG5、seed20261018，worker返回0，334.8306秒，东京18:03:56结束。81PNG/两视频/五关键帧齐全，不能再次启动成功任务。

本次全81建筑区域静态复核与9帧V2/V3原像素对比：C生成黑底规则点阵、回程更碎，旧A/B点阵仍在且纹理改变。V3白区首尾MAE46.411138/255，C48.216107，A/B41.056499；局部A/B比V2低45.95%不代表全局闭环修复。共同已知区MAE略升3.77%，无完整GT，不把输出差当质量改善。

本次完整解码两版162PNG和V3两视频，未实时播放/量化闪烁/三维跟踪；报告阶段GPU调用0。新复核记录在`outputs/pointcloud_vace/0_v3_base/run_20261109_175027/report_review_20261109_185922/final_review.json`，原status/log/config保留。启动时f427ea0已本地提交、推送超时，收尾同步main并保留原超时事实。19项无关工作保持原样且不纳入提交。后续实验需新授权。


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

启动更正：此前--hold/start.ready等待说明未实际生效（shell条件右括号前缺空格，start.ready不存在）；真实首步为05:12:03+09:00。正式训练单次执行并正常完成，本次不修改冻结源码；后续如依赖等待功能，需先修正和测试。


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


## 2026-11-11：三栋固定三维补点实验完成交接

本轮用户要求完成三栋交付，已实现并计算完毕，新run `outputs/pointcloud_vace/fixed_points_three/run_20261110_234704`，[完整便携报告](docs/reports/20261110_三栋固定三维补点_与D3000对照_实验报告.md)已归档。01=eave_3230、04=strip_5016、07=wall_10416（严格按用户本轮编号）。三条四栏视频均在对应cases/<name>/input_D_fixed_reference.mp4；00_看结果有导航。新Wan推理/训练0，D-3000旧视频只读复用，后续500步微调没有执行。

三栋同一算法，只用剔除hidden IDs后的实测P/RGB及粗框，墙/屋面独立拟合，框轴不当法向。全部三栋候选99/20/0、保留43/6/0冻结后，单独进程才读取参考RGB、tracks及隐藏坐标；mesh未读。数据和源码哈希保存在generation_all_frozen，评分后没有修改候选。观测XYZ/RGB原样保留，243帧P重建与damaged逐RGB相等；独立000/080不同像素0，无尾帧替换。

效果：01新增屋面32/墙11但漏补70.370%；04误填0.239%而漏补100%，未达两项同时降低；07无新增、不出现D的悬空黑块，但0人工遮点，不宣称天然缺口恢复。04全20候选到42隐藏点0.1/0.2/0.3m覆盖4/10/10，中位/P90=0.746171/2.217914m；保留6点2/6/9、中位/P90=1.942997/3.910702m。原阈值下6个浅色点均非前景。主要问题是候选位置与条带覆盖，筛选/疏密/颜色其次，不能指望选择模块生成池里没有的点。

9视频/508PNG全解码、243帧联系图及12个原像素局部静态复核、01表面归属和04覆盖诊断已完成；没有实时播放。新run status=complete_with_documented_limitations，exit0表示交付完成，效果未全通过。旧D八栋其余五栋仍未人工复核，原冻结记录和历史正文不改。2专项+298项目CPU检查通过，19项原无关工作区修改保护。本轮到交付即止，下一步等用户看完安排，不自动开始候选改版或500步训练。


## 2026-11-11：用户更正交付习惯

用户不需要成批中间文件，只要视频和报告。已整理`outputs/pointcloud_vace/fixed_points_three/交付_20261110_234704`，恰好01_檐口_四栏对比.mp4、04_长墙_四栏对比.mp4、07_墙面_四栏对比.mp4、实验报告.md四个文件。原run归入同级.archive，旧路径保留符号链接，历史引用仍有效；没有重新编码或重跑。以后交付也按此精简，不再将PNG/调试图/CSV/日志列为用户交付物；必要运行证据放内部。


## 2026-11-11：用户要求的实际删除已完成，替代上一条“内部归档”方案

用户已明确要清理全部列出的旧点云组，仅删中间文件、保留视频和报告。V2/V3、D训练、D八栋、本轮三栋均已处理：不再有逐帧/调试图、候选NPZ/PLY、CSV、日志/配置/状态、缓存或过程恢复权重。本轮.archive及run_20261110_234704旧链接已实际删除。保留23条视频、五组报告及D最终Adapter/LoRA两份权重，哈希验证未变；upload报告开头已标明清理，原实验正文保留。

当前三栋仍从outputs/pointcloud_vace/fixed_points_three/交付_20261110_234704看3视频＋1报告。旧状态/日志/恢复命令和run证据链接属于清理前历史，现在不可用；缺文件不等于未完成，不自动补跑。D完整optimizer/RNG恢复点和初始增量已经删，今后不可据旧交接承诺完整恢复。原data、预训练models、源码、其他实验和19项无关工作区文件保持原样。后续仍等待用户看视频后另行安排。


## 2026-11-11：本次五栏版式已交付

用户要求Origin和上二下三布局，已完成现有三栋的CPU拼版。上排居中为Origin原始点云、未填灰的残缺点云；下排为灰填VACE输入、D-3000输出、固定三维补点。原四栏中的实测参考就是原始点云，已改标Origin；新增的独立画面来自reference/damaged.mp4，用于呈现剔点后未填灰的输入。在outputs/pointcloud_vace/fixed_points_three/交付_20261110_234704只保留01_檐口_五栏对比.mp4、04_长墙_五栏对比.mp4、07_墙面_五栏对比.mp4、实验报告.md。三条成片2496×1136、81帧/16 FPS均完整解码通过，中文标题及帧号静态检查完成；临时预览已删。

正式报告沿用upload/20261110_三栋固定三维补点_与D3000对照_实验报告.md，复制到交付目录；原四栏与旧run路径属于历史。没有新GPU、候选生成或指标重算，后续训练等用户安排。Origin仍有天然缺损，并非mesh完整真值；07本就没人工遮点，因此上排两栏应相同。固定点画面仅从旧成片裁取再编码，不能据新展示视频宣称无损000/080相等。


## 2026-11-12：五栏视频点数与mesh使用说明

三条五栏成片已在原交付目录同名替换为点数标注版（2496×1248、81帧/16 FPS），目录仍仅3 MP4＋实验报告.md。01固定739＝696＋43，04固定4603＝4597＋6，07固定823＝823＋0；Origin739/4639/823。各栏标总点数而非当前可见点数；D输入条件点数可报，输出三维点数不适用。灰色立方轮廓来自编辑粗框填灰，不是建筑mesh渲染；D训练使用mesh弱监督、推理只用残缺P/条件视频/mask；固定点生成不读mesh。源代码核对和报告解释已补齐，无新GPU、候选生成或指标重算。当前视频哈希以报告11月12日记录为准；旧版已替换且无中间归档。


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


## 2026-11-15 交给其他AI的综合分析底稿

用户要求详细说明正在做什么、整个实验进展、代码结构和遇到的困难。已生成[完整可携带报告](docs/reports/20261115_建筑与点云补全_项目全景代码结构与当前困难报告.md)；包含实验总账、D实现/损失/监督覆盖、八栋数值、固定3D反例、参考图限制、新GT坐标、代码地图、复现缺口及给接收AI的问题。没有调用外部worker或向其他AI发送内容。

接手重点：完整GT已有15,890份，实测输入15,881份，全量配对历史成立；当前旧微调任务/划分/case/evaluate.py路径不可用，新GT未接入训练。最终目标需先明确XYZ补全与RGB视频的分工，不能仅凭视频和loss判断三维成功。原19项无关代码修改保持，不进入本轮文档提交；历史正文保留，不重跑成功任务。

2026-11-15本次检查：规定shell语法、Python编译与git diff --check通过；CUDA_VISIBLE_DEVICES为空时298项CPU回归全部通过，53.461秒。11份已有Markdown历史正文逐字节保留，综合报告15个本地链接有效；接手的19项无关代码内容哈希不变。当前检查通过不代表历史原生故障或临时目录错误根因已解决。GitHub插件账号和SSH身份均确认为woshuaime，本次SSH认证已恢复；后续提交同步按main流程执行。

2026-11-15 Git同步结果：综合报告主提交fa2a4b2已推送origin/main，服务器git pull --ff-only origin main成功并显示已是最新，分支差异0/0。11月14日因网络超时待同步的df9ca4a、f6b7a7e也已随此次推送正常同步；保留旧失败记录，不重跑数据审查或GPU任务。


## 2026-11-18　全量 GT 视频 V2 从分块缓存切换为整帧缓存

固定 run 为 `outputs/pointcloud_vace/adapter_gt_v2/run_20261117_225803`。东京 04:14 的整帧 supervisor 为 PID 330533，会话 `adapter_gt_v2_20261117_225803`，窗口 `fullframe`。它已获取 `logs/.wan_a6000_gpu.lock`；此前的分块程序按请求退出 130。切换时正式 optimizer 更新为 0，旧格式已有 2,893 个窗口，新版从零重建 32,241 个窗口。

先读 `progress.json` 和 `cache_fullframe/`。新旧缓存有各自的配置身份，训练读取窗口时核验身份、形状、精度和有限值。完整路径、基座、窗口规则和 tmux 操作见[本组说明](experiments/pointcloud_vace/adapter_gt_v2/README.md)。缓存后程序会自行进入正式训练；效果验证等用户另行发起。

东京 04:16 补记。25 个真实整帧缓存文件读回通过，20 次稳定耗时 2.116 秒/窗口，全量约 19.0 小时。正式更新以 loss.jsonl 与完整检查点的样本游标为准。


## 2026-11-18　GT 视频 V2 已清理旧分块窗口

东京 04:26:14 核查。旧分块的 2,893 个窗口已实际删除，约 6.06 GiB。整帧 supervisor PID 330533、worker PID 335014 继续写新目录，当时已落盘 231/32,241。保留旧目录的 `shared.pt` 供重新校验取文本条件。进度在 tmux 的 `fullframe` 窗口顶部，整帧恢复入口在 run 的 `resume.sh`。


## 2026-11-19　GT 视频 V2 正式训练速度复核

GT 视频 V2 的 32,241 个整帧窗口已完成，正式训练开始。用户授权在本机单卡测试训练提速。连续正式游标分别在第 1,221、1,262、1,271 次更新保存后进行核对。临时对照写在 run 的 training_speed/，正式恢复点在 checkpoints/。实验数据、权重和测速记录留在原 run。

实际选择为 telemetry，恢复第 1,271 步后从第 1,272 步继续正式更新。实验入口说明含正常与严格两种测速口径；严格数值核对通过。位置编码候选未投入正式运行。效果验证仍等用户另行发起。

正式任务已启用四窗口只读预取。开关对照用的是连续正式更新，开启时 2.089 秒/窗口，关闭时 2.837 秒/窗口。run 内的 resume.sh 已接入该辅助进程。


## 2026-11-19　GT 视频 V2 训练计算候选通过配对核对

固定 run 为 outputs/pointcloud_vace/adapter_gt_v2/run_20261117_225803。用户授权只在原标准通过时切换训练计算；已从第 3,072 步完整状态完成对照，采用显存更低且两轮均更快的候选。正式计数自 3,073 延续，临时测量未计入 32,241 窗预算。 [阶段报告](docs/reports/20261119_GT视频V2_A6000训练计算提速对照_阶段报告.md)。


## 2026-11-19　GT 视频 V2 三轮训练完成

北京时间 21:46:36 正常退出，最终两增量和原 run 的恢复点已在 CPU 读回。run 内的本地交付目录引用最终两份权重和 upload 中的正式报告。原 run 继续保留全部正式记录和整帧缓存索引，tmux 第 2 个窗口显示 100%。验证集和测试集推理等待用户另行发起。 [交付目录](runs/pointcloud_vace/adapter_gt_v2/run_20261117_225803/交付_训练完成/) · [训练完成报告](docs/reports/20261119_GT视频V2_三轮全量微调_训练完成报告.md)


## 2026-11-19　GT 视频 V2 八栋留出验证启动

三轮权重的八栋留出验证于东京 23:40 启动。用户选择每栋仅一条三栏成片，左栏残缺输入、中栏模型原始输出、右栏完整 GT。运行位于原 tmux 会话 `adapter_gt_v2_20261117_225803` 的第 5 个窗口，首栋 358 已进入采样。 [实验说明](experiments/pointcloud_vace/adapter_gt_v2/README.md)。


## 2026-11-20　GT 视频 V2 验证进度与采样提速

原队列和成片目录沿用 11 月 19 日的记录。东京 00:09 已出片 5/8，建筑 2016 通过等值核对并切到加速路径。以后在 tmux 通过本实验验证队列启动时会自动添加双进度条，已完成的同源成片先核验再跳过。进程退出和已验证的成片数共同决定最终状态。 [实验说明](experiments/pointcloud_vace/adapter_gt_v2/README.md)。


## 2026-11-20　GT 视频 V2 八栋验证成片

东京 00:23:58 完成全部八栋留出验证，原队列退出 0。用户只需在成品目录查看 8 条视频。生成时 30 步、CFG 5，6 号案例做过资格核对，末两栋耗时 317.8 和 318.8 秒。单次八栋抽样的结论见内部报告。 [验证视频](runs/pointcloud_vace/adapter_gt_v2/run_20261117_225803/验证视频_八栋_20261119/) · [验证报告](docs/reports/20261120_GT视频V2_八栋留出验证视频_实验报告.md)。


## 2026-11-20　GT 视频 V2 开源推理内核实测

八栋正式成片已经交付。随后对外部开源内核和本项目的 Triton 归一化做了独立对照；建筑 6485 完整 81 帧与旧成片中央预测区逐像素相同。后续 GT V2 验证可从已有队列入口自动选速。当前八条视频保留原文件。 [开源内核对照报告](docs/reports/20261120_GT视频V2_A6000开源推理内核对照_实验报告.md)。


## 2026-11-20　GT 视频 V2 播放偏色修复与交付清理

本组收尾已经完成。已实际清除训练缓存、测速、阶段检查点、恢复状态、日志和旧 RGB 4:4:4 成片，保留两份最终 safetensors、8 条可播放的三栏视频和一份实验报告。清理 run 过程文件和独占缓存时，数据盘可用空间增加 74,706,612,224 字节。不要因为旧日志、缓存索引或 marker 缺失而重跑。截图所示 2825 的浅灰背景已经核对，粗檐属于模型结果。 [2825 对照视频](runs/pointcloud_vace/adapter_gt_v2/run_20261117_225803/验证视频_八栋_20261119/02_ID2825.mp4) · [交付报告](runs/pointcloud_vace/adapter_gt_v2/run_20261117_225803/实验报告.md)


## 2026-11-20　GT 视频 V2 独立预测视频

本组最终交付包括 8 条单独预测视频、8 条三栏视频、两份最终权重和一份报告。独立视频沿用三栏文件的建筑编号。 [独立 Prediction 视频](runs/pointcloud_vace/adapter_gt_v2/run_20261117_225803/Prediction_八栋/)


## 2026-11-20　GT V2 屋顶增量与 LoRA 短对照启动

屋顶增量队列 PID 2743066 在原 tmux 的「屋顶增量」窗口已进入真实缓存。首窗 GPU 反传通过。用户要求启动后交接，完成状态以后以正式报告、输出及进度文件为准。 [实验说明](experiments/pointcloud_vace/adapter_gt_v2_roof/README.md)

## 2026-11-20　GT V2 屋顶结果及三维框架交接

旧屋顶增量的原采样队列已于东京 04:52:49 正常退出 0，交付八栋最终成片和报告，自动效果门槛未通过。新方案使用独立 run `outputs/pointcloud_vace/adapter_gt_v2_structure/run_20261120_044354`。用户要先交付脚本和可复制命令，由用户自行占卡。默认三轮，保留手动续到五轮能力。训练状态读新 run 的 progress 和检查点，不继承旧屋顶增量的 1,152 次更新。 [实验入口](experiments/pointcloud_vace/adapter_gt_v2_structure/README.md)

CPU 就绪证据是新 run 的 `prepared.json`，东京 05:01:56 发布，数据库通过 SQLite quick_check。项目 298 项、原 V2 36 项及新方案 13 项 CPU 测试通过。真实冻结 VAE 权重的 17 帧小窗解码反向亦通过。用户手动启动后，从 `first_update.json` 确认首次更新的参数变化与实际显存。GPU 步速、长跑稳定性及最终效果等待实测。

## 2026-11-20　V2 RGB 正式续训交接

用户授权启动并在首个正式更新后交接。新 run 为 `outputs/pointcloud_vace/adapter_gt_v2_rgb/run_20261120_041625`，启动时 supervisor PID 2866682、训练 PID 2866703。原 V2 三轮增量在 `outputs/pointcloud_vace/adapter_gt_v2/run_20261117_225803/交付_训练完成`。首步 1163 的 B019–035；实际 sigma 0.44041、总损失 0.059381、五帧 RGB 辅助到 LoRA 的梯度范数 5.41e-5、峰值分配 34.30 GiB。北京时间 04:17:59 已到 4/32,241、验证 0/8。进度优先读 run 中 `train_progress.json`、`validation_progress.json` 和 `progress.json`，日常查看不启动任务。八栋验证结束时按实际视频复核和历史要求维护文档。 [运行说明](experiments/pointcloud_vace/adapter_gt_v2/README.md)

11 月 20 日东京时间 14:47:46 核对，同一 supervisor 和训练 PID 仍在，第 2 轮已更新 14,121 次。tmux「训练」原上栏在第 5,805 步附近读取 `train_progress.json` 时遇到 FileNotFoundError 后退出，本次在该分栏恢复显示，下栏继续跟随原始日志。第 14,094 步完整恢复点已读回，含 24 个 Adapter 张量、240 个 LoRA 张量、264 组 AdamW 状态及各 RNG。训练无需人工续跑。 当前进度（原文件已清理，见[实验报告](docs/reports/20261120_GT视频V2_RGB辅助_041625_实验报告.md)）

## 2026-11-21　V2 RGB 复核结束

完成状态以本轮报告为准。训练 32,241/32,241、验证 8/8、视频 16 条，训练及验证输出已通过字节校验，原生预测及三栏分开按统一的建筑编号存放。旧案例子目录、运行脚本、日志、缓存与完整恢复点已依用户确认清理。若接续研究，主要问题是点芯对比和复杂屋脊丢失，优先考虑原像素尺度的等预算比较。本次未发起后续 GPU 作业。 [交付目录](runs/pointcloud_vace/adapter_gt_v2_rgb/run_20261120_041625/) · [归档报告](docs/reports/20261120_GT视频V2_RGB辅助_041625_实验报告.md)

## 2026-11-21　V2 点纹分布补充复核

本轮报告已追加屋面和墙面的等覆盖比较、局部明暗起伏和外观损失的反例。复核沿用原 16 条成片与旧 V2，后续训练建议尚未执行。 [点形与分布复核](docs/reports/20261120_GT视频V2_RGB辅助_041625_实验报告.md#point-texture-review)

## 2026-11-22　V2 原尺寸视差组准备完成

已准备 `run_20261122_035139`，0 更新，无 GPU 队列或训练进程由本次启动。接手先读该 run 的 `status.sh`。八栋点集复核时已用各栋 GT_PLY_local_to_world_offset 和 world_to_local_origin 对齐到同一坐标系；16,336 个显示实测点中有 0 个在显示 GT 的 1 毫米以内。[启动与恢复说明](experiments/pointcloud_vace/adapter_gt_v2_parallax/README.md)

## 2026-11-23　V2 原尺寸视差组暂停交接

用户手动启动后请求暂停。东京时间 19:33:57 核实队列 paused，supervisor 和训练进程已退出，正式更新、缓存窗口和验证均为 0。保留 `stop.request`、原配置、排程及已读回的 `checkpoints/shared.pt`。首步前暂停时恢复入口读取旧 V2 初始化和共享缓存，第一次更新以后才生成 `latest.pt`。当前等待用户续跑。[运行目录](runs/pointcloud_vace/adapter_gt_v2_parallax/run_20261122_035139/)

## 2026-11-24　V2 原尺寸视差组排队交接

用户授权当前作业全部结束后自动续跑。同一 run 于东京时间 00:12:19 入队，队列进程 2186156、等待作业根 PID 1998730。当时 GPU 仍由该作业的推理子进程占用，视差训练 worker 尚未启动。等待条件和进程启动时刻保存在 `launch.json`。排队与开始训练以 `status.sh` 的实际状态为准。[运行状态](runs/pointcloud_vace/adapter_gt_v2_parallax/run_20261122_035139/progress.json)

## 2026-11-24　V2 原尺寸视差组运行中

GPU 队列于东京时间 01:12:11 开始训练，训练进程 PID 2239889。01:53:24 快照为第 596 步、127 次 RGB 辅助、0/8 验证，已读回第 520 步完整 AdamW 与 RNG。控制台 3.7–4.0 秒近期均速包含原尺寸整帧编码和 RGB 步重算。此次只按现有进度做被动计时，训练按原配置继续。 [运行说明](experiments/pointcloud_vace/adapter_gt_v2_parallax/README.md)


## 2026-11-30　天然建筑深度 VACE 三栋验收与全量训练

独立 run 为 `outputs/pointcloud_vace/mesh_depth_full/run_20261130_020852`。三栋 358/3538/1796 的直接与 VAE 成网共六项全部通过且验收进程退出 0，队列才从原版 Wan2.1-VACE-1.3B 启动新 LoRA。正式两轮均全覆盖 10,747 栋，最多按冻结的 96 栋对照决定第三轮。 上海时间 2026-11-30 02:09:15，A6000 上的 Wan VAE 已完成建筑 358 的真实 17 帧 GT 编码。进程 PID 4133749，输入 [17, 512, 512, 3]，潜变量 [1, 16, 5, 64, 64]。 这是启动时快照。真实 VAE 三栋最终验收、正式更新及模型效果以 run 的后续记录为准。 后续先查看 `status.json` 和 `gate/result.json`。正式阶段由 `first_formal_update.json`、`train_progress.json` 以及各 worker 的退出码确认。用户本次要求启动即交接。完整逐栋效果报告在完成接手时写入 upload。 [启动证据](runs/pointcloud_vace/mesh_depth_full/run_20261130_020852/gate/first_vae.json) · [实验入口](experiments/pointcloud_vace/mesh_depth_full/README.md)


## 2026-11-30　三栋成网验收结束

同一 run 已于上海 02:09:23 按阈值停止。三栋 GT 深度直接成网全部通过，三栋 Wan VAE 往返未达标。358、3538、1796 的最差主要墙覆盖分别为 85.49%、77.99%、44.14%，门限 90%。1796 的超距预测竖墙占 14.67%，门限 5%；正式训练 0 次更新。 [阶段报告](docs/reports/20261130_天然建筑网格_VACE三栋成网验收_实验报告.md)


## 2026-11-30　天然网格 VACE 修复通过并启动全量训练

358、3538、1796 经两周期相位深度编码、原生 Wan VAE 和局部平面成网，在同一原门槛下的最差墙覆盖分别为 99.41%、98.70%、91.23%。1796 的假墙面积比例为 1.06%。正式 run 为 `outputs/pointcloud_vace/mesh_depth_repair/run_20261130_024021`。 上海时间 02:41:11，10,747 栋正式训练已完成第 1 次 AdamW 更新。建筑为 13295, 1443, 9499, 2744，FlowMatch loss 0.083558，裁剪前梯度范数 0.058875，本步 12.60 秒，PyTorch 峰值已分配显存 17.03 GiB。 [阶段报告](docs/reports/20261130_天然建筑网格_VAE深度与前景拆分_修复验收和全量训练启动.md)


## 2026-11-30　第一轮完整训练已结束，轮末验证在第七栋中断

上海 12:06:48 已完成第一轮第 2,687 次正式更新，10,747 个训练 ID 各访问一次。轮末固定 96 栋验证已有 6 栋保存网格并完成评分。第 7 栋（219 号）已保存采样潜变量和相机参数，尚无最终网格或评分。12:11:07 验证进程以 −11（SIGSEGV）退出，队列停止，第二轮尚未开始。 本组以天然残缺实测 XYZ 点云构造观测深度，完整 OBJ 提供配对监督，VACE 预测多视角深度与前景，TSDF 融合及平面调整后产出世界坐标三角网格。 [同一实验的阶段报告](docs/reports/20261130_天然建筑网格_VAE深度与前景拆分_修复验收和全量训练启动.md)


## 2026-11-30　第一轮验证从 219 号恢复

上海 16:37:24，原 run 重新进入第 2,687 步的 96 栋验证。219 号复用原采样并完成评分（204,848 个三角面）；恢复后首个新建筑 257 号也已生成有效结果。16:38:25 按指标文件核查已完成 8/96 栋正确条件。前一轮 10,747 栋训练和原有验证结果均已复用。 [同一实验的恢复记录](docs/reports/20261130_天然建筑网格_VAE深度与前景拆分_修复验收和全量训练启动.md)


## 2026-11-30　第一轮 96 栋验证完成，第二轮开始更新

上海时间 17:34:17，正确条件 96 栋和错配条件 8 次均已保存评分，验证进程 17:34:18 以退出码 0 结束。17:34:42 完成第二轮首个正式更新（累计第 2,688 步）。 截至上海 17:35:18，累计更新 2,693/5,374，第二轮已访问 24 栋。 远程终端可用 `tmux attach -t mesh_resume_1130_1637` 观察后续更新。 [第二轮训练日志](runs/pointcloud_vace/mesh_depth_repair/run_20261130_024021/logs/train_5374.log)


## 2026-12-07　20 栋 Mesh 配对推理交接

唯一 run `outputs/pointcloud_vace/dense_mesh_lora_pair/run_20261207_044010`，tmux `mesh_lora_pair_20261207_044010`。用户要求队列自行运行。日常先读 `实验报告.md` 和已有三栏成片，`start` 会新建 run。配套输入掩码独立放在数据目录，SHA-256 `25edc4ee46f41d81d9942013bd329925219169d6e0729d2e4127156c8f0143d4`。本组使用既有权重推理。队列退出时生成正式报告和 upload 副本，逐样本视觉结论以之后的实际复核为准。 [报告](runs/pointcloud_vace/dense_mesh_lora_pair/run_20261207_044010/实验报告.md) · [运行说明](experiments/pointcloud_vace/dense_mesh_lora_pair/README.md)

东京 04:43:31 已确认首栋 10830 的 C_lin17 完成第 1/30 步，CUDA 同步后已分配 15.18 GiB。此刻两版权重对照成片为 0/20，后台队列继续执行。


## 2026-12-07　20 栋 Mesh 配对推理与成片完成

`run_20261207_044010` 已结束，20 栋各有一条残缺输入、线性版、循环版三栏视频。交付报告和 upload 版本字节一致，20 条视频完整解码通过。视觉复核仍待进行。 [交付目录](runs/pointcloud_vace/dense_mesh_lora_pair/run_20261207_044010/) · [正式报告](docs/reports/20261207_044010_20栋Mesh_线性与循环LoRA_实验报告.md)


## 2026-12-14　MeasDiff3D-A 881 单栋训练与推理完成，成网失败

截至东京时间 15:31 的回访，tmux 会话已退出，GPU 已释放。固定目录 `MeasDiff3D/A_881_eebaf483fdd0/runs/A_881`。请先看 `raw/881/generated.mp4`、`raw/881/native_decode.mp4`、`recovery/881/raw_world.ply` 和 `fused_world.ply`。06 在第一项视频场表面提取时失败，实测约束版提面和独立 GT 评价未执行。不要因 ZIP 存在判定成功，或因缺 OBJ 重跑模型。 [详细报告](docs/reports/20261214_MeasDiff3D_A_881_单栋训练推理与成网失败_实验报告.md)

## 2026-12-14　881 墙面缺失复核

东京时间 15:46 已复核 16 个视角。查看[五栏视频](runs/pointcloud_vace/measdiff3d_a_881/review_20261214_1541/881_depth_comparison.mp4)的第 5 秒和第 13 秒，正式结果在最低屋檐以下的 GT 墙面位置均无有效深度。[原报告](docs/reports/20261214_MeasDiff3D_A_881_单栋训练推理与成网失败_实验报告.md)末节已补充定量诊断。此次未重跑 00–06，原始预测、点云及部分返回包均未改动。

## 2026-12-14　MeasDiff3D-A1 881 正式训练启动

东京时间 18:52:58，独立 tmux `md3d_A1_881_365b53a5ad` 已脱离，控制器 PID 1019950，首段训练 PID 1020376，正式进度 7/400。后续阶段会更换工作进程。100 步预览完成后自动从 101 步继续，无生成质量门槛。最终检查 `REPORT.md`、`SUMMARY.json`、`timing.json`、回传包及主分支提面记录。结束状态和完整报告留待回访。见[实验入口](experiments/pointcloud_vace/measdiff3d_a1_881/README.md)。

## 2026-12-14　A1 终端进度与显存核对

A1 从固定的第 100 步继续，到东京时间 19:14:15 已更新 332 步，控制器 PID 1019950，第二段训练 PID 1026150。查看进度运行 `python3 /mnt/windowsE/chuanjun/building_wan/experiments/pointcloud_vace/measdiff3d_a1_881/progress.py`。阶段切换时训练进度可保持 400/400，需读最终状态与返回包才能确认导出。

## 2026-12-14　MeasDiff3D-A1 881 归档与网格复核

东京时间 19:19:22 归档结束。两个训练段和两个快照都已完成，本任务会话与计算进程均已退出。回传包共 189,348,962 字节，SHA-256 为 `68c8af9caf45f4a14d324159c4fa32616086ad0888e96a801811f4cfda26fb0f`，清单中 193 个文件已逐项验证。检查 `snapshots/step_000400/scores/comparison.mp4` 与主引导网格时注意墙面缺口，EXTRACTED 不保证几何闭合。[报告与取回位置](docs/reports/20261214_MeasDiff3D_A1_881_单栋端到端补全_实验报告.md)

</details>

## 2026-12-14　目录整理与交接

迁移已分离结果、运行材料、上传原件和报告。操作记录位于 `logs/maintenance/reorg_20261214/`，原始下载包及实验记录继续保留。新接手无需重建已清理的旧缓存。

## 2026-12-15　研究入口与分支

从研究总览进入 A 分支。旧部署、共享解释器和检查点原位保留。实验室主机上传仍只查 [upload/](upload/)。
