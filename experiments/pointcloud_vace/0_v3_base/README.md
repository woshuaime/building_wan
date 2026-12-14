# 0 号建筑 · V3

**三墙缺损对照，仍有成片点纹。**

[成品](../../../outputs/点云补全/原版VACE基线/) · [报告](../../../docs/reports/20261109_0号建筑点云_V3三墙对照_Wan21_VACE原版_实验报告.md) · [材料](../../../runs/pointcloud_vace/0_v3_base/run_20261109_175027/) · [返回实验索引](../../README.md)

<details>
<summary>原实验方案、参数与阶段记录</summary>

以下命令保留用于追溯。运行状态、可用材料和收件位置按本页顶部及[当前目录](../../../docs/PROJECT_STRUCTURE.md)核对。

> 2026-11-11 当前入口：[保留的最终结果](../../../runs/pointcloud_vace/0_v3_base/run_20261109_175027)。该目录保留raw_vace.mp4、input_mask_raw.mp4和实验报告.md。 用户已要求删除中间文件；下文旧日志、状态、配置、帧目录、归档和恢复命令仅为清理前历史，不再使用，也不据缺失文件重跑。


2026-11-09（UTC+09:00）。用户授权仅一次正式原版Wan2.1-VACE-1.3B视频局部补全；本会话在第1/30采样步骤完成即结束，视觉和最终报告留待后续收尾。

## 输入与对照

输入固定在`data/pointcloud_vace/0_v3/`，与上传的`data/pointcloud_upload/0_v3_input.zip`逐文件字节一致。三个文件为src_video.mp4、src_mask.mp4、prompt.txt。视频SHA256为`16eb946b679a056a7227c2eb7c5217ba64cf56295393b67d88f3ee95ab56458f`，mask为`db445e937f7f0e9acbf665116f2510257af7631501066f4bb34dab21a3ef1d67`。

V3保留V2所有白区：逐帧检查移除0个白像素，81帧新增合计487026个白像素，新增区之外输入RGB变化0像素；新增区及原白区均为RGB127，mask只有0/255。提示词与V2逐字节一致。C墙约5.72米的空区来自用户描述，视频包无米制几何，本轮不独立测量。输入000/080及mask完全相同。

## 冻结配置与代码

`scripts/run.py`复制V2已跑通入口，只有prepare适配V3来源、强制V3指纹及继承V2正式config.json；worker、真实采样进度、原始保存和supervise的函数AST与V2一致。原V2入口与run不改。

配置基准：`runs/pointcloud_vace/0_v2_base/run_20261109_021750/config.json`，完整model/inference继承，唯一文本来源为V3原prompt。单次81帧、832×480、16FPS、30步、CFG5、seed20261018、sigma shift5、VACE scale1、BF16、CPU噪声、tiled VAE(30,52)/(15,26)、full memory；negative为空、无LoRA、无扩写、无GT/首尾帧初始化。真实080预测保存，不复制000。

本次run：`/mnt/windowsE/chuanjun/building_wan/runs/pointcloud_vace/0_v3_base/run_20261109_175027`。prepare只做输入/模型/环境检查；没有GPU试跑。supervise使用项目GPU锁、独立父进程及唯一worker，run.pid/worker.pid记录真实PID，launch.json记录独立session与命令。sampling_started.json只在真实第1步完成且CUDA同步后出现；只看到加载日志不算启动验收。

## 自动产物与后续收尾

后台自动按V2流程保存raw_frames/000–080.png、raw_vace.mp4、三栏input_mask_raw.mp4、五张关键帧PNG、config.json/prompt.txt、run.log、raw_result.json/comparison_result.json、status.json与真实exit.json；原始结果不回贴、不覆盖。可选展示失败单独记录，无自动重试或第二组预算。

只读查看：`tail -n 40 /mnt/windowsE/chuanjun/building_wan/runs/pointcloud_vace/0_v3_base/run_20261109_175027/run.log`、`cat /mnt/windowsE/chuanjun/building_wan/runs/pointcloud_vace/0_v3_base/run_20261109_175027/status.json`。完成或明确失败后，后续收尾报告写到`docs/reports/20261109_0号建筑点云_V3三墙对照_Wan21_VACE原版_实验报告.md`，登记报告索引并追加长期MD；当前不预写C墙效果、A/B点阵或闭环结果。


### 2026-11-09：V3三墙对照后台派发快照

2026-11-09T17:58:21.608660+09:00：已派发独立session 4037385，父PID 4037385、GPU worker PID 4037389，stdin=/dev/null，日志为`/mnt/windowsE/chuanjun/building_wan/runs/pointcloud_vace/0_v3_base/run_20261109_175027/run.log`，身份另存本run launch.json/run.pid/worker.pid。本快照记录后台派发，正式采样验收以本run sampling_started.json或completed_steps=1日志为准。实际配置逐项等同V2，V3输入指纹及包内prompt已核验；298项CPU检查通过（51.218秒），规定语法/编译/diff检查通过。用户要求首步完成即结束会话，不等待完整媒体或效果；后台将自动保存本次产物及真实退出，后续再补详细报告，不重跑成功任务。


## 2026-11-09：完整执行、静态复核与报告

本run单次81帧/30步推理正常退出0，东京18:03:56结束，334.8306秒；峰值allocated/reserved18.3960/31.0273GiB，81原PNG、两视频和五关键帧完整。[独立便携报告](../../../docs/reports/20261109_0号建筑点云_V3三墙对照_Wan21_VACE原版_实验报告.md)已归档。

全部81建筑区域静态复核及9帧同视角V2/V3原像素对比完成，两版162PNG和V3两视频重新解码。C的前段黑底规则点列、回程暗碎纹理与旧A/B暗底点阵均未匹配自然稀疏观测点。V3白区首尾MAE46.411138/255，其中C48.216107、旧A/B41.056499；A/B比旧版下降不代表三墙闭环成功。共同已知区MAE由2.380387变为2.470153/255。

新证据在run的report_review_20261109_185922/final_review.json，原运行时待复核status与启动文字保留。未实时播放/三维验证，未新跑GPU。报告包含本次完整身份、执行和局限，不将媒体交付成功写成模型效果成功。

</details>
