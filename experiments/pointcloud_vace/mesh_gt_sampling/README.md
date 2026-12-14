# 几何 GT 制备

**15,890 份局部坐标 PLY，按同名 ID 加回偏移恢复世界坐标。**

[报告](../../../docs/reports/20261113_全部OBJ完整几何GT点云_生成与清理报告.md) · [材料](../../../data/pointcloud_vace/mesh_gt_pointcloud_stable/) · [返回实验索引](../../README.md)

<details>
<summary>原实验方案、参数与阶段记录</summary>

以下命令保留用于追溯。运行状态、可用材料和收件位置按本页顶部及[当前目录](../../../docs/PROJECT_STRUCTURE.md)核对。

2026-11-13（UTC+09）。用户授权先下载作者代码、用临时构造网格调通程序，再后台启动全部OBJ转换；启动确认后交接，不等待全量结束，不自动验证或训练。

## 输入、输出与实现

- 数据项目：`/mnt/windowsE/chuanjun/building_wan/data/pointcloud_vace`。
- 输入：`sample-data-organized/mesh/`下全部OBJ，启动前实际计数15,890；不按pointcloud配对筛选，原数据只读。
- 输出：`mesh_gt_pointcloud/<原编号>.ply`；每栋16,384点，binary_little_endian，XYZ double、nx/ny/nz float。
- 作者代码克隆到数据项目的`third_party/APC2Mesh`，commit `6cb68e6dbf15e2aa69463440d1153f9abd1d7b8b`。阅读`dataset_pcc.py`的`__getitem__`及`point_ops`，没有导入或实例化会删除不配对mesh的CustomDataset。
- 沿用作者“50,000个均匀表面候选点→GPU FPS→同索引取点与法向”的方法；公开代码的16348在本项目统一为16,384。
- 作者旧构建包含sm_37等旧架构；当前CUDA12.4对该架构的兼容性编译调用报错。按本轮授权改用PyTorch3D `sample_farthest_points`官方CUDA后端。
- PyTorch3D源码位于数据项目的`third_party/pytorch3d`，commit `8698dfb41d95aae8bba89445bb34cedc7c2538f6`、版本0.7.9。仅编译官方FPS的CPU/CUDA源文件和所需Python接口，不安装其他算子；不改官方FPS算法。

`build_fps.py`把所需接口安装到数据盘的`mesh_gt_runtime/deps`，复用scj现有PyTorch2.11.0+cu128与CUDA12.4编译器，目标A6000 sm86。Ninja1.13.2和Trimesh5.2.0仅安装到该目录，不改现有Conda环境。依赖缓存、CUDA缓存、编译和临时文件、日志均在数据项目的`mesh_gt_runtime/`中。

## 采样和精度

Trimesh只读加载OBJ且关闭自动process；以精确顶点坐标和无序三角形顶点集合识别重复面，保留首次面绕序，去除零面积面。以剩余面的float64实际面积为权重，使用均匀重心坐标采50,000点；法向取对应三角面的单位法向。

数字建筑ID直接用其整数作为NumPy PCG64随机种子；非数字ID使用稳定BLAKE2b 64位种子。顶点与候选点均float64，先以float64包围盒中心平移，GPU仅接收局部float32坐标。FPS固定从候选索引0开始；其返回索引用于读取原float64世界坐标候选点及同批三角面法向，GPU坐标不作为输出来源。

`sample_mesh_gt.py`逐栋处理：先写同目录临时文件，关闭后原子替换正式PLY；恢复时跳过本程序已完整写出的同格式16,384点文件。单栋失败记录ID、错误和traceback，继续下一栋；日志和summary记录成功、跳过、失败数量。一次仅一个生成进程，复用项目GPU锁；没有VACE训练或推理。

## 已完成的程序调试

仅在程序内构造百万量级世界坐标上的简单立方体，附加一个重复面与一个零面积面，再临时写OBJ，完整执行一次50,000→16,384的CUDA FPS和二进制PLY读写。14面清理为12面，double XYZ和float法向读回与所选原数组一致。2026-11-13T02:23:32+09:00通过，耗时0.881秒，实际设备NVIDIA RTX A6000；调试网格/PLY随临时目录自动删除，记录在数据项目`mesh_gt_runtime/logs/self_test.json`。未从正式数据挑四栋，未做质量验收、预览或视频渲染。

## 后台启动与续跑

Python固定为`/home/shi/miniconda3/envs/scj/bin/python`。首次启动或任务明确结束/中断后的断点续跑入口：

```bash
/home/shi/miniconda3/envs/scj/bin/python -B experiments/pointcloud_vace/mesh_gt_sampling/scripts/launch.py
```

启动器创建独立tmux和数据盘日志，返回实际session、PID、日志、summary和输出路径。关闭Codex或SSH不影响生成；不要把启动入口当日常状态查询。批任务结束自动把summary更新为complete或complete_with_failures并写入真实计数；本次不持续监控、不等待结束、不自动执行后续验证或训练。完成/失败后的正式报告按项目规则留后续接手收尾。


## 本次实际启动

tmux `mesh_gt_20261113_022544`，PID1768992，启动时间2026-11-13T02:25:45+09。一次启动核查：02:26:30+09成功77/15,890、跳过0、失败0；进程正常。

- 日志：`/mnt/windowsE/chuanjun/building_wan/data/pointcloud_vace/mesh_gt_runtime/logs/generate_20261113_022544.log`
- 计数与终态：同目录`generate_20261113_022544.summary.json`
- 输出：`/mnt/windowsE/chuanjun/building_wan/data/pointcloud_vace/mesh_gt_pointcloud`

既有298项CPU回归实跑73.307秒，其中2项在临时目录清理时报DirectoryNotEmpty；错误原文在数据盘cpu_checks.log，遗留目录已清理。GT合成网格完整GPU调用、shell语法、Python编译和diff检查通过；没有把全局CPU回归写成全通过，没有GPU训练、正式数据抽样验收或视频渲染。后续以本批summary和日志读取状态，不重启已成功的输出。


## 2026-11-13：本批已完成，运行材料已删除

05:00:16.607566（UTC+09）结束，耗时9,271.255秒；清理前summary/日志记录complete、成功15,890、跳过0、失败0，原worker已结束。最终`/mnt/windowsE/chuanjun/building_wan/data/pointcloud_vace/mesh_gt_pointcloud/`只含15,890个PLY，每栋16,384点，共约8.73GiB，无其他文件或子目录。

按用户本次要求，mesh_gt_runtime整个目录已实际删除（含日志、状态、缓存、编译产物及运行依赖副本），没有隐藏归档；tmux日志查看窗口已关闭。源码与原始数据保留。上文日志/状态命令仅代表清理前历史，不再可用；不要因此重新启动完成任务。以后若明确需要重新运行，先按build_fps.py重建运行依赖，再使用入口，不能直接套用旧启动命令。[完成与清理报告](../../../docs/reports/20261113_全部OBJ完整几何GT点云_生成与清理报告.md)。本次没有新增GPU任务或质量验收。

本次文档收尾检查：diff、shell语法和Python编译通过；CUDA_VISIBLE_DEVICES为空时实跑298项CPU回归，66.111秒，仍有两项在TemporaryDirectory清理时报DirectoryNotEmpty（test_stage_lora_targets_only_vace_with_multiplier_one、test_actual_flow_loss_backpropagates_through_frozen_dit_and_saves_deltas），与启动阶段同类错误。未改无关测试或采样代码，检查临时目录和输出已实际删除，不保留日志副本。


## 2026-11-14：上传stable版GT配对审查与坐标说明

当前GT实际位于`/mnt/windowsE/chuanjun/building_wan/data/pointcloud_vace/mesh_gt_pointcloud_stable/`：15,890个PLY及coordinate_offsets.csv；旧mesh_gt_pointcloud目录/下载ZIP当前不存在。全部GT已完整读取，每栋16,384点，格式、长度、有限值、法向和偏移表检查问题0；GT与15,890个OBJ编号完全相同。15,881份残缺实测点云（13,841 PLY/2,040 XYZ）按编号全部有唯一GT，另外9个GT无残缺文件：15896/15901/15902/15903/15908/15914/15915/15987/16109，与原始数量相符。

该上传版GT已平移到局部坐标，原始残缺点云/OBJ仍是世界坐标。使用时GT_world=GT_local+offset，或Damaged_local=Damaged_world-offset，同栋用coordinate_offsets.csv同一偏移；该CSV是必要元数据，不能当中间文件删除。全部GT加回偏移后处于同编号OBJ边界；0/10416/13697三栋全部GT点贴合各自mesh，残缺到GT中位距离约0.0873/0.0505/0.0817米。建筑级配对成立，点数/点序不同，未逐栋检查所有表面质量；不能直接混用局部GT与世界坐标残缺。仅只读审查，无数据修改或新GPU任务；[原报告已追加本次审查](../../../docs/reports/20261113_全部OBJ完整几何GT点云_生成与清理报告.md)。

2026-11-14文档收尾：diff、shell语法与Python编译检查通过。CUDA关闭后实跑298项项目CPU回归，63.766秒，仍有既有两项TemporaryDirectory清理DirectoryNotEmpty错误；不写为全通过，不与本次GT全量数据检查问题0混淆。检查临时目录与日志均已删除，未修改无关测试或数据。


## 2026-11-15 综合报告与下一阶段接入边界

[项目全景报告](../../../docs/reports/20261115_建筑与点云补全_项目全景代码结构与当前困难报告.md)记录本GT与实测P的配对/坐标关系及当前代码缺口。目录实有15,890份stable PLY和15,890行offset，原实测15,881份；本次只核对数量及元数据，没有重做全量几何验收。当前训练尚未读取stable GT，旧D读取器不支持无RGB二进制PLY；采样器默认输出仍是旧mesh_gt_pointcloud，不负责stable转换。运行依赖已清理，不重跑已完成GT。

</details>
