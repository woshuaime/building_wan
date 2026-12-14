"""Run twenty paired 81-frame VACE edits in a detached tmux session."""

import argparse
from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory, TemporaryFile
import time
import traceback
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

from media import (
    FRAMES, FPS, HEIGHT, WIDTH, check_video_tools, endpoint_mae, estimate_masks, metrics, read_mask, read_video,
    write_comparison, write_mask,
)


ENTRY = Path(__file__).resolve()
ROOT = ENTRY.parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

import vace_p01 as baseline
from vace_p01_environment import EXPECTED_PYTHON, check_environment


INPUT = ROOT / "data/pointcloud_vace/20栋_密集墙面铺面_最终交付"
MASK_PACK = INPUT.with_name(INPUT.name + "_掩码.zip")
SOURCE_SHA = "6adee66745fa00016a5833815efb536cc43efc04e4a7dc3eb98081ca6eb2d14a"
PREVIOUS = ROOT / "runs/vace/complex12_orbit17_pair/run_20261027_200842"
OUTPUT_ROOT = ROOT / "runs/pointcloud_vace/dense_mesh_lora_pair"
METHODS = ("C_lin17", "C_ring17")
ARCHIVE_CONFIG_ID = "67c161780e5f164736e8de1e16cf43db2653081475e170d96007c25a4f5c8490"
REPORT_NAME = "实验报告.md"
TOKYO = ZoneInfo("Asia/Tokyo")


def inference_config():
    config = baseline.load_frozen_config()
    config["training"] = dict(lora_target_modules=["q", "k", "v", "o", "ffn.0", "ffn.2"], lora_rank=16)
    config["evaluation"] = dict(lora_multiplier=1.0)
    config["inference"] = dict(
        width=WIDTH, height=HEIGHT, num_frames=FRAMES, fps=FPS, torch_dtype="bfloat16",
        seed=20261018, num_inference_steps=30, cfg_scale=5.0, cfg_merge=False, sigma_shift=5.0,
        vace_scale=1.0, denoising_strength=1.0, tiled=True, tile_size=[30, 52], tile_stride=[15, 26],
        rand_device="cpu",
        prompt="A complete untextured gray building with continuous roof surfaces and walls, "
               "viewed during a smooth 360-degree orbit against a plain light-gray background.",
        negative_prompt="彩色纹理，窗户装饰，新增建筑，建筑形变，结构闪烁，背景变化，文字，水印",
    )
    return config


def check_inputs():
    archive = INPUT.with_suffix(".zip")
    baseline.require(baseline.sha256(archive) == SOURCE_SHA, "输入 ZIP 的身份已变化")
    with ZipFile(archive) as bundle:
        names = bundle.namelist()
        baseline.require(len(names) == len(set(names)) == 20 and all(re.fullmatch(r"[0-9]+\.mp4", name) for name in names),
                         "归档建筑清单不匹配")
        baseline.require(set(names) == {path.name for path in INPUT.glob("*.mp4")}, "解压视频清单不匹配")
        for name in names:
            baseline.require((INPUT / name).read_bytes() == bundle.read(name), f"{name} 与 ZIP 内容不同")
    names.sort(key=lambda name: (name not in ("10830.mp4", "6613.mp4"), name != "10830.mp4", int(Path(name).stem)))
    return [INPUT / name for name in names]


def check_mask_pack(sources):
    with ZipFile(MASK_PACK) as package:
        manifest = json.loads(package.read("manifest.json"))
        ids = {path.stem for path in sources}
        files = {f"{building}.mp4" for building in ids} | {"manifest.json"}
        baseline.require(manifest["source_zip_sha256"] == SOURCE_SHA and set(manifest["buildings"]) == ids
                         and len(package.namelist()) == len(files) and set(package.namelist()) == files,
                         "掩码包与原始 20 栋视频清单不一致")
        baseline.require(package.testzip() is None, "掩码 ZIP 完整性检查失败")
    return baseline.sha256(MASK_PACK)


def make_masks():
    check_video_tools()
    sources = check_inputs()
    if not MASK_PACK.exists():
        manifest = dict(source_zip_sha256=SOURCE_SHA, width=WIDTH, height=HEIGHT, frames=FRAMES, fps=FPS,
                        white_means="edit", method="visible_mesh_convex_envelope_v1", buildings={})
        with TemporaryDirectory(dir=MASK_PACK.parent, prefix=".mesh_masks_") as temporary:
            archive = Path(temporary) / MASK_PACK.name
            with ZipFile(archive, "w") as package:
                for index, path in enumerate(sources, 1):
                    mask, known = estimate_masks(read_video(path))
                    stage = Path(temporary) / path.name
                    write_mask(stage, mask)
                    package.write(stage, path.name)
                    stage.unlink()
                    manifest["buildings"][path.stem] = dict(edit_fraction=float(mask.mean()), known_overlap=int((mask & known).sum()))
                    print(f"掩码 {index}/20  {path.stem}  81 帧二值往返一致，编辑区占 {mask.mean():.2%}", flush=True)
                package.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
            os.link(archive, MASK_PACK)
    print(f"掩码包 {MASK_PACK}\nSHA-256 {check_mask_pack(sources)}", flush=True)


def load_paired_mask(package, path, frames):
    with TemporaryFile(dir="/dev/shm") as handle:
        handle.write(package.read(path.name))
        handle.flush()
        mask = read_mask(Path(f"/proc/{os.getpid()}/fd/{handle.fileno()}"))
    expected, known = estimate_masks(frames)
    baseline.require(np.array_equal(mask, expected), f"{path.name} 掩码与输入计算不一致")
    return mask, known


def checkpoint(method):
    return PREVIOUS / "checkpoints" / method / "step600.safetensors"


def check_weights(config, verify=False):
    from safetensors import safe_open

    original = baseline.inspect_models(config, verify=verify, notify=lambda line: print(line, flush=True))
    baseline.require(not original["missing"] and (not verify or original["ready_for_gpu"]), "官方基座文件校验失败")
    weights = {}
    for method in METHODS:
        path = checkpoint(method)
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata()
            baseline.require(len(handle.keys()) == 300 and metadata["method"] == method
                             and metadata["optimizer_updates"] == "600" and metadata["base_model"] == "vace"
                             and metadata["config_id"] == ARCHIVE_CONFIG_ID, f"历史 LoRA 标识不匹配 {path}")
        weights[method] = baseline.sha256(path)
    return original, weights


def check():
    check_video_tools()
    _, weights = check_weights(inference_config())
    sources = check_inputs()
    print(f"掩码包 SHA-256 {check_mask_pack(sources)}", flush=True)
    with ZipFile(MASK_PACK) as package:
        for path in sources:
            masks, _ = load_paired_mask(package, path, read_video(path))
            print(f"{path.stem} 81 帧输入和掩码全部解码，估计编辑区占全画面 {masks.mean():.2%}", flush=True)
    print(f"CPU 检查通过，20 栋，两个权重 SHA-256 {weights}")


def now():
    return datetime.now(TOKYO).isoformat(timespec="seconds")


def atomic_text(path, value):
    with NamedTemporaryFile(dir=path.parent, prefix=".report_", delete=False, mode="w", encoding="utf-8") as stream:
        temporary = Path(stream.name)
        try:
            stream.write(value)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def report(run, started, started_clock, state, rows, config, weights, mask_sha, issue=None, archive=False):
    inference = config["inference"]
    complete = sum(row.get("video", False) for row in rows)
    trajectory_count = sum(method in row.get("results", {}) for row in rows for method in METHODS)
    lines = [
        "# 20 栋密集墙面 Mesh 视频补全对照", "",
        f"当前状态 **{state}**。对照视频 {complete}/20，完成推理 {trajectory_count}/40。", "",
        f"启动 {started}，本记录更新 {now()}，已用 {time.monotonic() - started_clock:.1f} 秒（东京时间）。",
        f"交付路径 `{run}`。", "",
        "## 数据、权重与参数", "",
        f"- 输入为 `{INPUT}` 的 20 条原始残缺 Mesh 环绕视频，ZIP SHA-256 为 `{SOURCE_SHA}`。",
        f"- 逐帧掩码为 `{MASK_PACK}`，ZIP SHA-256 为 `{mask_sha or '待校验'}`。",
        "- 单卡 RTX A6000，官方 Wan2.1-VACE-1.3B 基座 revision `574e6a744642ce3bee319afc31496b88bde8aac4`。",
        "- 本组只有推理。两份 LoRA 在独立进程加载到 VACE 分支，rank/alpha 16/16，倍率均为 1。",
    ]
    for method in METHODS:
        lines.append(f"- {method} 权重 `{checkpoint(method)}`，SHA-256 `{weights.get(method, '待校验')}`。")
    lines += [
        "- 两组同为 832×480、81 帧、16 fps。BF16，分块 VAE 30×52，步幅 15×26。"
        "CPU 噪声 seed 20261018，30 步，CFG 5，sigma shift 5，VACE scale 1，denoising strength 1。",
        "- 掩码以每帧背景色、可见面片和面片投影凸包估计。保护可见面片及其边缘，编辑凸包内的背景像素。"
        "两组共用逐帧二值掩码，白区填 RGB127。条件来自当前 MP4，完整 OBJ 与历史相机未参与。",
        f"- 正向提示词 `{inference['prompt']}`",
        f"- 负向提示词 `{inference['negative_prompt']}`", "",
        "## 成片与自动检查", "",
        "每条三栏视频为原始输入、线性版原生输出、循环版原生输出。三栏保留原尺寸，整条视频 2496×520。"
        "成片发布前完整解码并核对 81 帧时间戳。",
        "已知面 MAE 对比输入可见面片，首尾 MAE 使用首尾的建筑与编辑区联合范围。两者以 8 位像素值为单位。"
        "自动掩码可能包含建筑凹部的背景或遗漏可见轮廓之外的缺墙。逐栋墙面效果与三维一致性待人工复核。", "",
        "| 建筑 | 编辑区 | 输入 首尾 MAE | 线性版 已知面/首尾 MAE | 循环版 已知面/首尾 MAE | 成片 |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        cells = " | ".join(f"{item['known_mae']:.2f} / {item['endpoint_mae']:.2f}"
                           if (item := row["results"].get(method)) else "待完成" for method in METHODS)
        area = row.get("area", 0.0)
        source_ends = f"{row['input_endpoint_mae']:.2f}" if "input_endpoint_mae" in row else "待检查"
        output = "解码通过" if row.get("video") else ("待完成" if not row["errors"] else "有异常")
        lines.append(f"| {row['id']} | {area:.2%} | {source_ends} | {cells} | {output} |")
    samples = [(row["id"], method, value) for row in rows for method, value in row["results"].items()]
    if samples:
        lines += ["", "## 执行与资源", ""]
        for name, method, value in samples:
            lines.append(f"- {name} {method} 解码完成，用时 {value['seconds']:.1f} 秒，"
                         f"峰值已分配显存 {value['peak_bytes'] / 2**30:.2f} GiB。")
    failures = [f"{row['id']} {message}" for row in rows for message in row.get("errors", [])]
    if issue or failures:
        lines += ["", "## 异常记录", ""]
        lines.extend(f"- {message}" for message in ([issue] if issue else []) + failures)
    text = "\n".join(lines) + "\n"
    atomic_text(run / REPORT_NAME, text)
    if archive:
        (ROOT / "docs/reports").mkdir(parents=True, exist_ok=True)
        atomic_text(ROOT / "docs/reports" / f"{run.name[4:]}_20栋Mesh_线性与循环LoRA_实验报告.md", text)


def worker(building, method, checksum, input_fd, output_fd):
    import torch
    from safetensors import safe_open
    from vace_p01_81f_console import ConsoleState
    from vace_roof_smoke import inference_arguments, load_stage_lora

    started = time.monotonic()
    torch.set_num_threads(4)
    config = inference_config()
    path = checkpoint(method)
    baseline.require(baseline.sha256(path) == checksum, f"运行中权重发生变化 {path}")
    with os.fdopen(input_fd, "rb") as stream, np.load(stream, allow_pickle=False) as data:
        condition = data["condition"]
        mask = np.repeat(data["mask"][..., None], 3, axis=-1).astype(np.uint8) * 255
        original = json.loads(data["original"].item())
    args = inference_arguments(config, {"conditioning": [Image.fromarray(frame) for frame in condition],
                                      "model_mask": [Image.fromarray(frame) for frame in mask]})
    for name, identity in original["file_identities"].items():
        stat = Path(original["paths"][name]).stat()
        baseline.require(identity == dict(device=stat.st_dev, inode=stat.st_ino, bytes=stat.st_size,
                                         mtime_ns=stat.st_mtime_ns), f"已校验的基座文件发生变化 {name}")
    torch.cuda.reset_peak_memory_stats()
    pipe = baseline.load_local_vace(original["paths"], memory_mode="full")
    baseline.require(pipe.check_resize_height_width(HEIGHT, WIDTH, FRAMES, verbose=0) == (HEIGHT, WIDTH, FRAMES),
                     "模型入口要求改变原视频尺寸")
    with safe_open(str(path), framework="pt", device="cpu") as adapter:
        key = next(name for name in adapter.keys() if ".lora_B." in name and adapter.get_tensor(name).any().item())
    layer = dict(pipe.vace.named_modules())[key.split(".lora_B.")[0]]
    original_weight = layer.weight.detach().cpu().clone()
    load_stage_lora(pipe, path, config)
    baseline.require(not torch.equal(original_weight, layer.weight.detach().cpu()), f"{method} 未改变抽查的 VACE 层")
    del original_weight

    def progress_event(event):
        if event["stage"] == "denoising" and event["completed_steps"] == 1:
            torch.cuda.synchronize()
            print(f"FIRST_STEP {building} {method} 1/30 {now()}  allocated={torch.cuda.memory_allocated() / 2**30:.2f} GiB",
                  flush=True)

    console = ConsoleState(total_steps=30, event_sink=progress_event)
    with torch.inference_mode(), console.vae_stages(pipe.vae):
        prediction = pipe(**args, progress_bar_cmd=console.progress)
    torch.cuda.synchronize()
    baseline.require(console.completed_steps == 30 and len(prediction) == FRAMES
                     and all(frame.mode == "RGB" and frame.size == (WIDTH, HEIGHT) for frame in prediction),
                     "推理输出规格不完整")
    with os.fdopen(output_fd, "wb") as stream:
        np.savez(stream, frames=np.stack(prediction), peak_bytes=torch.cuda.max_memory_allocated(),
                 seconds=time.monotonic() - started)


def run_variant(building, method, checksum, inputs, lock):
    with TemporaryFile(dir="/dev/shm") as result:
        inputs.seek(0)
        command = [sys.executable, "-u", "-B", str(ENTRY), "worker", building, method, checksum,
                   str(inputs.fileno()), str(result.fileno())]
        recent = deque(maxlen=6)
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              errors="replace", pass_fds=(inputs.fileno(), result.fileno(), lock.fileno())) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                if line.strip():
                    recent.append(line.strip())
            code = process.wait()
        if code:
            raise RuntimeError(f"{method} 退出码 {code}。" + " ".join(recent)[-1400:])
        result.seek(0)
        with np.load(result, allow_pickle=False) as data:
            return data["frames"], dict(seconds=float(data["seconds"]), peak_bytes=int(data["peak_bytes"]))


def queue(run):
    baseline.require(os.environ.get("TMUX") and not any(run.iterdir()), "需要 tmux 与全新的交付目录")
    config = inference_config()
    started, started_clock = now(), time.monotonic()
    rows, weights = [], {}
    mask_sha = None
    print(f"交付目录 {run}", flush=True)
    try:
        with baseline.gpu_lock() as lock, ZipFile(MASK_PACK) as package:
            baseline.check_old_training()
            check_environment()
            sources = check_inputs()
            mask_sha = check_mask_pack(sources)
            report(run, started, started_clock, "正在核对权重", rows, config, weights, mask_sha)
            original, weights = check_weights(config, verify=True)
            for index, path in enumerate(sources, 1):
                row = dict(id=path.stem, results={}, errors=[])
                rows.append(row)
                print(f"建筑 {index}/20  {path.stem}，已核验成片 {sum(r.get('video', False) for r in rows)}/20", flush=True)
                try:
                    source = read_video(path)
                    mask, known = load_paired_mask(package, path, source)
                    row["area"] = float(mask.mean())
                    row["input_endpoint_mae"] = endpoint_mae(source, mask, known)
                    condition = source.copy()
                    condition[mask] = 127
                    outputs = {}
                    with TemporaryFile(dir="/dev/shm") as inputs:
                        np.savez(inputs, condition=condition, mask=mask, original=json.dumps(original))
                        inputs.flush()
                        for method in METHODS:
                            try:
                                print(f"{path.stem}  {method}  准备 30 步去噪", flush=True)
                                frames, resources = run_variant(path.stem, method, weights[method], inputs, lock)
                                outputs[method] = frames
                                row["results"][method] = resources | metrics(source, frames, mask, known)
                            except Exception as exc:
                                row["errors"].append(str(exc))
                                traceback.print_exc()
                            report(run, started, started_clock, "推理进行中", rows, config, weights, mask_sha)
                    if len(outputs) == 2:
                        print(f"{path.stem}  编码并完整解码检查三栏成片", flush=True)
                        write_comparison(run / path.name, source, *(outputs[method] for method in METHODS))
                        row["video"] = True
                    del outputs
                except Exception as exc:
                    row["errors"].append(str(exc))
                    traceback.print_exc()
                report(run, started, started_clock, "推理进行中", rows, config, weights, mask_sha)
    except (Exception, KeyboardInterrupt) as exc:
        report(run, started, started_clock, "中断", rows, config, weights, mask_sha,
               str(exc) or type(exc).__name__, archive=True)
        raise
    completed = sum(row.get("video", False) for row in rows)
    report(run, started, started_clock, "成片生成完成，视觉待复核" if completed == 20 else "部分成片未完成",
           rows, config, weights, mask_sha, archive=True)
    print(f"已验收 {completed}/20 条成片。最终报告 {run / REPORT_NAME}", flush=True)
    return int(completed != 20)


def launch():
    check_video_tools()
    check_mask_pack(check_inputs())
    stamp = datetime.now(TOKYO).strftime("%Y%m%d_%H%M%S")
    run = OUTPUT_ROOT / f"run_{stamp}"
    run.mkdir(parents=True)
    session = f"mesh_lora_pair_{stamp}"
    command = shlex.join([sys.executable, "-u", "-B", str(ENTRY), "queue", str(run)])
    try:
        subprocess.run(["tmux", "new-session", "-d", "-s", session, "-c", str(ROOT), f"exec {command}"], check=True)
    except (OSError, subprocess.SubprocessError):
        run.rmdir()
        raise
    print(f"RUN={run}\nTMUX_SESSION={session}\n查看终端 tmux attach -t {session}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("check", help="CPU-only preflight")
    modes.add_parser("make-masks", help="Prepare and validate the input mask ZIP on CPU")
    modes.add_parser("start", help="Start a new detached tmux run")
    modes.add_parser("queue", help=argparse.SUPPRESS).add_argument("run", type=Path)
    process = modes.add_parser("worker", help=argparse.SUPPRESS)
    process.add_argument("building")
    process.add_argument("method", choices=METHODS)
    process.add_argument("checksum")
    process.add_argument("input_fd", type=int)
    process.add_argument("output_fd", type=int)
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.update(DIFFSYNTH_SKIP_DOWNLOAD="True", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false")
    if args.mode == "check":
        check()
    elif args.mode == "make-masks":
        make_masks()
    else:
        baseline.require(Path(sys.executable).resolve() == EXPECTED_PYTHON.resolve(), "请使用服务器 scj Python")
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        if args.mode == "start":
            launch()
        elif args.mode == "queue":
            run = args.run.resolve()
            baseline.require(run.parent == OUTPUT_ROOT and re.fullmatch(r"run_\d{8}_\d{6}", run.name), "运行路径非法")
            return queue(run)
        else:
            worker(args.building, args.method, args.checksum, args.input_fd, args.output_fd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
