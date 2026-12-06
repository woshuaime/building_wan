"""Read the native Mesh renders and make one three-column video per pair."""

from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.spatial import ConvexHull


WIDTH, HEIGHT, FRAMES, FPS = 832, 480, 81, 16
HEADER = 40
PANEL_SIZE = (3 * WIDTH, HEIGHT + HEADER)
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def read_video(path, size=(WIDTH, HEIGHT), count_only=False):
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
        "-show_packets", "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate,time_base:packet=pts",
        "-of", "json", str(path),
    ], timeout=60))
    stream, = probe["streams"]
    expected_pts = [Fraction(index, FPS) for index in range(FRAMES)]
    actual_pts = sorted(int(packet["pts"]) * Fraction(stream["time_base"]) for packet in probe["packets"])
    if ((stream["width"], stream["height"]) != size or actual_pts != expected_pts
            or any(Fraction(stream[key]) != FPS for key in ("avg_frame_rate", "r_frame_rate"))):
        raise ValueError(f"{path.name} 的尺寸、帧率或 81 个帧时间戳不匹配")
    command = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-err_detect", "explode",
               "-threads", "1", "-i", str(path), "-map", "0:v:0", "-an", "-vsync", "0", "-threads", "1"]
    if count_only:
        result = subprocess.check_output(command + ["-progress", "pipe:1", "-f", "null", "-"], timeout=120)
        fields = dict(line.split("=", 1) for line in result.decode().splitlines() if "=" in line)
        if fields.get("progress") != "end" or int(fields["frame"]) != FRAMES:
            raise ValueError(f"成片解码帧数错误 {path}")
        return
    raw = subprocess.check_output(command + ["-pix_fmt", "rgb24", "-f", "rawvideo", "-"], timeout=120)
    return np.frombuffer(raw, dtype=np.uint8).reshape(FRAMES, size[1], size[0], 3)


def read_mask(path):
    pixels = read_video(path)
    plane = pixels[..., 0]
    if not np.isin(plane, (0, 255)).all() or not (pixels == plane[..., None]).all():
        raise ValueError(f"{path.name} 没有严格解码为二值黑白掩码")
    return plane == 255


def write_mask(path, mask):
    result = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pixel_format", "gray",
        "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "pipe:0", "-an",
        "-c:v", "libx264", "-qp", "0", "-preset", "fast", "-pix_fmt", "yuv420p", "-threads", "2",
        "-movflags", "+faststart", str(path),
    ], input=(mask.astype(np.uint8) * 255).tobytes(), timeout=90)
    if result.returncode or not np.array_equal(read_mask(path), mask):
        raise ValueError(f"掩码无损往返失败 {path.name}")


def estimate_masks(source):
    """Use the visible Mesh envelope and mark its currently background-colored pixels."""
    masks, known = [], []
    for index, frame in enumerate(source):
        background = np.median(frame[:12], axis=(0, 1)).astype(np.int16)
        distance = np.abs(frame.astype(np.int16) - background).max(axis=2)
        labels, _ = ndimage.label(distance >= 12, structure=np.ones((3, 3), dtype=bool))
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        support = sizes[labels] >= 12
        rows = np.flatnonzero(support.any(axis=1))
        if len(rows) < 3:
            raise ValueError(f"第 {index} 帧缺少可见建筑轮廓")
        occupied = support[rows]
        left = occupied.argmax(axis=1)
        right = WIDTH - 1 - occupied[:, ::-1].argmax(axis=1)
        points = np.column_stack((np.r_[left, right], np.tile(rows, 2)))
        polygon = Image.new("L", (WIDTH, HEIGHT))
        ImageDraw.Draw(polygon).polygon([tuple(point) for point in points[ConvexHull(points).vertices]], fill=1)

        # Leave the observed Mesh and a one-pixel border as supplied context.
        protected = ndimage.binary_dilation(distance >= 8)
        masks.append(np.asarray(polygon, dtype=bool) & ~protected)
        known.append(support)
    masks, known = np.stack(masks), np.stack(known)
    if not masks.any() or (masks & known).any():
        raise ValueError("自动编辑区为空或覆盖已知面片")
    return masks, known


def metrics(source, prediction, masks, known):
    observed = np.abs(source[known].astype(np.int16) - prediction[known])
    return dict(known_mae=float(observed.mean()), endpoint_mae=endpoint_mae(prediction, masks, known))


def endpoint_mae(video, masks, known):
    front = known[0] | known[-1] | masks[0] | masks[-1]
    ends = np.abs(video[0, front].astype(np.int16) - video[-1, front])
    return float(ends.mean())


def write_comparison(path, source, linear, circular):
    font = ImageFont.truetype(str(FONT), 21, index=2)
    panel_width, panel_height = PANEL_SIZE
    header = Image.new("RGB", (panel_width, HEADER), (22, 28, 37))
    draw = ImageDraw.Draw(header)
    for index, title in enumerate((f"{path.stem}  残缺输入", "线性版  C_lin17 / 600", "循环版  C_ring17 / 600")):
        draw.text((index * WIDTH + 14, 4), title, font=font, fill="white")
    panel = Image.new("RGB", PANEL_SIZE)
    panel.paste(header, (0, 0))
    if path.exists():
        raise FileExistsError(path)
    with TemporaryDirectory(dir=path.parent.parent, prefix=".encode_") as temp:
        target = Path(temp) / path.name
        command = ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{panel_width}x{panel_height}", "-r", str(FPS), "-i", "pipe:0", "-an",
                   "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264",
                   "-preset", "fast", "-crf", "17", "-threads", "4", "-colorspace", "bt709",
                   "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                   "-movflags", "+faststart", str(target)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for row in zip(source, linear, circular, strict=True):
                for index, pixels in enumerate(row):
                    panel.paste(Image.fromarray(pixels), (index * WIDTH, HEADER))
                encoder.stdin.write(panel.tobytes())
            encoder.stdin.close()
            if encoder.wait(timeout=120):
                raise RuntimeError(f"{path.name} 编码失败")
        read_video(target, PANEL_SIZE, count_only=True)
        target.rename(path)


def check_video_tools():
    if any(shutil.which(name) is None for name in ("ffmpeg", "ffprobe")):
        raise RuntimeError("需要服务器现有的 ffmpeg 和 ffprobe")
    ImageFont.truetype(str(FONT), 21, index=2)
