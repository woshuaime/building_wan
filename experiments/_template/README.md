# 新实验记录模板

将本页的栏目用于 `experiments/<任务>/<实验>/README.md`。每项研究问题有自己的目录，同一问题的多次执行各自分配运行 ID。

## 研究问题与边界

写清要验证的假设、固定对照、样本与数据划分、可见观测、GT 用途和禁用信息。记录基座、增量来源、相机、分辨率、坐标单位、训练与评估预算、随机种子、失败停止条件。说明哪些结果代表训练样本拟合，哪些来自独立验证。

## 输入与运行

实验室主机上传的文件统一从 `upload/` 递归定位。可在项目根目录使用下列 Python 入口。使用前替换包名、哈希、任务和运行编号。它只检查来源并创建新的运行目录。

```python
import sys
sys.path.insert(0, "scripts")
from project_layout import create_run, uploaded_file

package = uploaded_file("实验包.zip", sha256="替换为完整的SHA256")
run = create_run("pointcloud_vace", "wall_depth", "run_01")
```

将冻结配置、身份、指标、原始预测和退出信息写到 `run`。日志写入 `run / "logs"`，权重写入 `run / "checkpoints"`，可重建数据写入 `run / "cache"`。三个目录已链接到同名项目根目录。恢复时复用已核实的运行身份，不能重新创建同名运行或重置预算。

## 报告与成品

记录实际更新、退出码、耗时、峰值显存、错误与恢复、逐栋结论、视觉复核方式和未验证事项。将正式报告写到 `docs/reports/` 并登记[索引](../../docs/reports/README.md)。用 `delivery.json` 显式选取成品。左侧为下载时的文件名，右侧为相对于项目根目录的源路径。`note` 可省略。

```json
{
  "category": "三维补全",
  "name": "墙面深度对照",
  "report": "docs/reports/墙面深度对照.md",
  "note": "先看同步对比，再检查原始点云。",
  "files": {
    "对比.mp4": "runs/pointcloud_vace/wall_depth/run_01/comparison.mp4",
    "未融合点云.ply": "runs/pointcloud_vace/wall_depth/run_01/raw_world.ply"
  }
}
```

```bash
manifest=runs/pointcloud_vace/wall_depth/run_01/delivery.json
python3 -B scripts/publish_results.py "$manifest"
python3 -B scripts/publish_results.py "$manifest" --publish
```

执行第一条 Python 命令只检查路径、类型及内容摘要。确认运行身份、媒体可解码、点云和网格可读后再执行第二条。发布脚本在 `runs/` 内准备下载副本，核对内容后整体移入 `outputs/三维补全/墙面深度对照/`。同名且内容相同会返回 `unchanged`，内容不同则拒绝覆盖。生成失败时只发布已核实的部分，报告标明缺失。没有可交付成品时仅登记报告。

## 收尾与下一步

写明运行目录、最终权重、关键指标和已知局限，登记[实验索引](../README.md)，按[文档分工](../../docs/DOCUMENTATION_INDEX.md)追加记录。清理前逐项确认归属、在用情况、跨实验依赖和恢复能力。用户直接从服务器下载所需结果，无需例行回传。
