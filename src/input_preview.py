"""Sample actual training pairs without drawing from any training random stream."""

import base64
import io
import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from .data.online import Observation


@dataclass
class Pair:
    pixels: Tensor
    info: dict


class PairSampler:
    """Sample uniformly within tasks, with balanced coverage when there is room."""

    def __init__(self, count: int, seed: int, epoch: int, dual_only: bool):
        self.count, self.epoch = count, epoch
        self.random = random.Random(f"sr-preview-{seed}-{epoch}")
        self.seen = 0
        self.buckets: dict[str, list[Pair]] = {}
        self.visits: dict[str, int] = {}
        self.quotas = {"all": count}
        if not dual_only and count >= 3:
            tasks = self.random.sample(["x", "y", "xy"], 3)
            self.quotas = {task: count // 3 + int(i < count % 3) for i, task in enumerate(tasks)}

    @property
    def pairs(self):
        return [pair for group in self.buckets.values() for pair in group]

    def capture(
        self,
        base: Tensor,
        target: Tensor,
        *,
        observation: Observation,
        indices: Tensor,
        window: tuple[slice, slice],
        source: int,
        offset: int,
        spacing: tuple[float, float],
        raw: bool,
        geometry: tuple[str, ...],
        step: int,
        scale_mode: str,
        random_cutoff: bool,
    ):
        op = observation.op
        task = "x" if op.sy == 1 else "y" if op.sx == 1 else "xy"
        key = task if task in self.quotas else "all"
        bucket = self.buckets.setdefault(key, [])
        size = self.quotas[key]
        y, x = window
        for row, index in enumerate(indices.tolist()):
            self.seen += 1
            self.visits[key] = self.visits.get(key, 0) + 1
            slot = len(bucket) if len(bucket) < size else self.random.randrange(self.visits[key])
            if slot >= size:
                continue
            # Stack only selected views, so no full volume or GPU graph is retained.
            pixels = torch.stack((base[row, 0], target[row, 0])).detach().float().cpu()
            level = sigma = 0.0
            if observation.noise is not None:
                level, sigma = (float(v[index]) for v in observation.noise)
            info = {
                "case_number": source,
                "slice": offset + index,
                "step": step,
                "task": task,
                "source": "kspace" if raw else "image",
                "geometry": list(geometry),
                "spacing_xy": list(spacing),
                "family": op.family,
                "scale_xy": [op.sx, op.sy],
                "scale_mode": scale_mode,
                "random_cutoff": random_cutoff,
                "cutoff": op.cutoff if op.family == "F" else None,
                "noise_relative": level,
                "noise_sigma": sigma,
                "normalization": float(observation.scale),
                "lr_hw": list(observation.low.shape[-2:]),
                "input_hw": list(pixels.shape[-2:]),
                "crop_xy": [x.start, y.start] if x.start is not None else None,
                "degradation_device": str(observation.low.device),
                "display_range": [min(0.0, float(pixels.min())), max(0.0, float(pixels.max()))],
            }
            pair = Pair(pixels, info)
            if slot == len(bucket):
                bucket.append(pair)
            else:
                bucket[slot] = pair


class InputPreview(PairSampler):
    def __init__(self, output: Path, count: int, seed: int, epoch: int, dual_only: bool):
        super().__init__(count, seed, epoch, dual_only)
        self.output = output
        self.published = 0

    def publish(self, *, final=False):
        # Provide an early view even for a long first epoch. Refresh once at capacity
        # and replace it with the uniform sample when the epoch completes.
        if not self.seen or (
            not final
            and self.published
            and (self.published >= self.count or self.seen < self.count)
        ):
            return
        metadata = {
            "epoch": self.epoch,
            "final": final,
            "seen": self.seen,
            "pairs": [p.info for p in self.pairs],
        }
        for name, body in (
            ("input_preview.json", json.dumps(metadata, indent=2, allow_nan=False)),
            ("input_preview.html", _page(self.pairs, self.epoch, self.seen, final)),
        ):
            target = self.output / name
            temp = target.with_suffix(target.suffix + ".tmp")
            temp.write_text(body, encoding="utf-8")
            temp.replace(target)
        if not self.published:
            print("Input preview: input_preview.html", flush=True)
        self.published = self.seen


def _image(pair: Pair, row: int):
    from PIL import Image

    lo, hi = pair.info["display_range"]
    if row == 2:
        values = (pair.pixels[0] - pair.pixels[1]).abs() * 4
    else:
        values = pair.pixels[row] - lo
    values = values / max(hi - lo, 1e-12)
    image = Image.fromarray((values.clamp(0, 1) * 255).round().byte().numpy())
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    alt = ("模型输入", "HR 真值", "绝对差 ×4")[row]
    return f'<td><img alt="{alt}" src="data:image/png;base64,{encoded}"></td>'


def _caption(info):
    transforms = {"flip_x": "左右翻转", "flip_y": "上下翻转", "rotate90": "逆时针 90°"}
    geometry = " · ".join(transforms[key] for key in info["geometry"]) or "无几何变换"
    scale_mode = {"random": "随机倍率", "swapped": "倍率换轴", "fixed": "固定倍率"}[
        info["scale_mode"]
    ]
    sx, sy = info["scale_xy"]
    kind = "复数 K → RSS" if info["source"] == "kspace" else info["family"]
    noise = f'加噪 σ {info["noise_relative"]:.3%} × LR 峰值' if info["noise_sigma"] else "未加噪"
    cutoff_mode = "随机截止" if info["random_cutoff"] else "截止"
    cutoff = "" if info["cutoff"] is None else f' · {cutoff_mode} {info["cutoff"]:.2%}'
    crop = info["crop_xy"]
    area = f"裁块 x={crop[0]}, y={crop[1]}" if crop else "整图"
    height, width = info["input_hw"]
    return f"""<th><strong>{info['task']} · ×{sx} / ×{sy} · {scale_mode}</strong>例 {info['case_number']} · 层 {info['slice']}
        <p>{geometry}<br>{kind}{cutoff}<br>{noise}<br>{area} · {height} × {width}</p>
        <small>归一化 s = {info['normalization']:.5g} · {info['degradation_device']}</small></th>"""


def _page(pairs: list[Pair], epoch: int, seen: int, final: bool):
    style = """
    *{box-sizing:border-box}body{margin:26px;background:#f2f5fa;color:#183146;font:14px/1.6 system-ui,'Microsoft YaHei',sans-serif}
    h1{font-size:22px;margin:0}p{margin:6px 0}small,footer{color:#506577}main{overflow:auto;margin:16px 0}
    table{border-spacing:5px;width:100%}td,th{border-radius:7px;background:white;padding:10px;text-align:left}
    thead th{min-width:195px;font-weight:400}strong{display:block;color:#106487;font-size:16px}
    th:first-child{min-width:82px;position:sticky;left:0;background:#e1eaf5;text-align:center}
    tbody tr:nth-child(2) th{background:#daf1e9;color:#195e4e}td{background:#070a0d;padding:0;overflow:hidden}
    img{display:block;object-fit:contain;width:100%;height:clamp(150px,16vw,300px)}
    #actual:checked~main img{width:auto;height:auto;margin:auto;image-rendering:pixelated}
    #delta:not(:checked)~main .delta{display:none}label{margin-right:18px;cursor:pointer}
    """
    status = "本轮抽样完成" if final else "训练中 · 刷新查看最新抽样"
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>训练输入核对</title>
    <style>{style}</style><body><h1>训练输入核对 · 第 {epoch} 轮</h1>
    <p>{status}　已看过 {seen} 对，展示 {len(pairs)} 对。每列共用灰度范围，倍率顺序为横 / 纵，层号与裁块坐标从 0 开始。</p>
    <input type="checkbox" id="actual"><label for="actual">原始像素大小</label>
    <input type="checkbox" id="delta"><label for="delta">显示输入与 HR 的绝对差 ×4</label>
    <main><table><thead><tr><th>实际处理</th>{''.join(_caption(p.info) for p in pairs)}</tr></thead>
    <tbody><tr><th>模型输入</th>{''.join(_image(p, 0) for p in pairs)}</tr>
    <tr><th>HR 真值</th>{''.join(_image(p, 1) for p in pairs)}</tr>
    <tr class="delta"><th>绝对差 ×4</th>{''.join(_image(p, 2) for p in pairs)}</tr></tbody></table></main>
    <footer>上排为升网格、归一化并按配置裁块后的图像通道。下排为同一窗口、同一尺度的重建目标。
    图像仅用于本地核对，请按原始影像的访问范围保管。</footer></body></html>"""
