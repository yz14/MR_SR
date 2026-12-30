"""Offline epoch contact sheets. Quantization is confined to the exported pictures."""

import base64
import io
import json
import math
from html import escape

from PIL import Image, ImageDraw, ImageFont, ImageOps


def _write(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def _json(path, data):
    _write(
        path,
        (
            json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        ).encode(),
    )


def _psnr(error):
    mse = float(error.double().square().mean())
    return -10 * math.log10(mse) if mse else "Infinity"


def _db(value):
    return f"{value:.2f}" if isinstance(value, float) else "inf"


def _stats(pair, pred):
    base, hr = pair.pixels
    return dict(
        input_psnr_db=_psnr(base - hr),
        prediction_psnr_db=_psnr(pred - hr),
        input_mae=float((base - hr).abs().mean()),
        prediction_mae=float((pred - hr).abs().mean()),
    )


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow 10.0
        return ImageFont.load_default()


def _tile(values, low, span, side, error):
    array = ((values - low) / span).clamp(0, 1).mul(255).round().byte().numpy()
    tile = Image.fromarray(array)
    if error:
        tile = ImageOps.colorize(tile, "#090e1d", "#fff4b2", mid="#e95d37")
    # Avoid distortion and use the same interpolation across the column.
    return ImageOps.contain(tile, (side, side), Image.Resampling.NEAREST)


def _sheet(split, epoch, items, metrics, options, overfit=False):
    labels = ["Input", "Prediction", "HR"]
    if options.show_error_maps:
        labels += ["Input error", "SR error"]
    side = min(384, max(196, max(max(pair.pixels.shape[-2:]) for pair, _ in items)))
    gap, left, top = 6, 136, 110
    width = left + (side + gap) * len(items)
    canvas = Image.new("RGB", (width, top + (side + gap) * len(labels) + 30), "#f1f5f9")
    draw = ImageDraw.Draw(canvas)
    ink, accent = "#1e3449", "#006e75"
    big, normal, small = _font(18), _font(15), _font(13)
    draw.rectangle((0, 0, width, 39), fill=ink)
    caption = "OVERFIT    /    STEP" if overfit else f"{split.upper()}    /    EPOCH"
    draw.text((14, 10), f"{caption} {epoch:04d}", fill="white", font=big)
    draw.text((14, 59), "Slice PSNR", font=normal, fill=ink)
    draw.text((14, 80), "Base / SR (dB)", font=small, fill=accent)
    for j, label in enumerate(labels):
        mid = top + j * (side + gap) + side // 2
        draw.text((14, mid - 14), label, fill=accent if j in (1, 4) else ink, font=big)
        note = (
            ["Lifted LR", "Fixed set" if overfit else "Epoch end", "Reference"][j]
            if j < 3
            else f"Absolute x{options.error_multiplier:g}"
        )
        draw.text((14, mid + 10), note, font=small, fill="#50657b")
    for i, ((pair, sr), stats) in enumerate(zip(items, metrics)):
        info = pair.info
        x = left + i * (side + gap)
        sx, sy = info["scale_xy"]
        kind = "K" if info["source"] == "kspace" else info["family"]
        draw.text(
            (x + 3, 49),
            f"{i+1:02d}    {kind} / {info['task']}    x{sx} / x{sy}",
            font=normal,
            fill=ink,
        )
        draw.text(
            (x + 3, 69),
            f"Case {info['case_number']}    Slice {info['slice']}",
            font=small,
            fill="#50657b",
        )
        draw.text(
            (x + 3, 87),
            f"{_db(stats['input_psnr_db'])}  /  {_db(stats['prediction_psnr_db'])} dB",
            font=normal,
            fill=accent,
        )
        base, hr = pair.pixels
        lo, hi = info["display_range"]
        span = max(1e-12, hi - lo)
        rows = [base, sr, hr]
        if options.show_error_maps:
            rows.extend(
                [
                    (base - hr).abs() * options.error_multiplier,
                    (sr - hr).abs() * options.error_multiplier,
                ]
            )
        for j, values in enumerate(rows):
            y = top + j * (side + gap)
            tile = _tile(values, lo if j < 3 else 0, span, side, j >= 3)
            draw.rectangle((x, y, x + side - 1, y + side - 1), fill="#050a10")
            canvas.paste(
                tile, (x + (side - tile.width) // 2, y + (side - tile.height) // 2)
            )
    draw.text(
        (14, canvas.height - 23),
        "Shared input / HR range per column",
        font=small,
        fill=ink,
    )
    data = io.BytesIO()
    canvas.save(data, format="PNG")
    return data.getvalue()


_STYLE = """
*{box-sizing:border-box}body{margin:0;color:#18354b;background:#f0f4f8;font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif}
main,header{max-width:1680px;margin:auto;padding:16px}header{display:flex;flex-wrap:wrap;align-items:center;gap:10px}
h1,h2{font-size:18px;margin:0 10px 0 0}button,select,a{background:white;color:#075d67;border:1px solid #c1d4dd;padding:7px 12px;border-radius:7px;cursor:pointer;font:inherit}
button:disabled{opacity:.4;cursor:default}section{background:white;padding:16px;border-radius:12px;margin-bottom:16px}
p{margin:8px 0;color:#49667c}summary{color:#006e75;cursor:pointer;padding:8px 0}img{width:auto;max-width:100%;display:block}
#native:checked~section img{max-width:none}div{overflow:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:6px 10px;text-align:left;border-bottom:1px solid #e2ebef}th{background:#eff5f7}
iframe{width:100%;border:0;height:calc(100vh - 84px)}
"""


def _page(title, body):
    return (
        f'<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{title}</title><style>{_STYLE}</style><body>{body}</body></html>"
    ).encode()


def _section(split, src, items, metrics, source_epoch, overfit=False):
    label = (
        f"训练样本 · 取自第 {source_epoch} 轮"
        if split == "train"
        else "验证样本 · 复用本轮正式验证预测"
    )
    if overfit:
        label = "固定训练样本 · 无随机增强"
    rows = []
    for i, ((pair, _), stats) in enumerate(zip(items, metrics), 1):
        p = pair.info
        cells = [
            i,
            p["task"],
            p["case_number"],
            p["slice"],
            p["input_hw"],
            p["scale_xy"],
            p["spacing_xy"],
            " → ".join(p["geometry"]) or "无",
            p["cutoff"] if p["cutoff"] is not None else "—",
            p["crop_xy"] or "整图",
            f'{p["noise_sigma"]:.5g}',
            f'{p["normalization"]:.5g}',
            _db(stats["input_psnr_db"]),
            _db(stats["prediction_psnr_db"]),
        ]
        rows.append(
            "<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in cells) + "</tr>"
        )
    heads = "列 任务 例 层 H×W 倍率(x,y) HR间距 变换 截止 窗口(x,y) σ归一化前 尺度s 输入PSNR 预测PSNR"
    return (
        f'<section><h2>{label}</h2><div><img alt="{label}" src="{src}"></div>'
        "<details><summary>查看逐列处理参数与指标</summary><div><table><tr>"
        + "".join(f"<th>{s}</th>" for s in heads.split())
        + "</tr>"
        + "".join(rows)
        + "</table></div></details></section>"
    )


def _index(root, prefix):
    title, unit = (
        ("固定小样本过拟合", "步") if prefix == "step" else ("轮末预测核对", "轮")
    )
    epochs = sorted(
        int(f.stem.split("_")[-1])
        for f in root.glob(prefix + "_*.html")
        if f.stem.split("_")[-1].isdigit()
    )
    options = "".join(
        f'<option value="{prefix}_{e:04d}.html">第 {e} {unit}</option>' for e in epochs
    )
    body = (
        f"""<header><h1>{title}</h1><button id="prev">上一{unit}</button>
    <select aria-label="选择{unit}数" id="epoch">"""
        + options
        + f'</select><button id="next">下一{unit}</button>'
        + """
    <a id="open" target="_blank" rel="noopener">单独打开</a></header>
    <iframe title="预测对照" id="sheet"></iframe><script>
    const q=id=>document.getElementById(id), menu=q('epoch');
    function show(i) {
      menu.selectedIndex=i;
      q('prev').disabled=i===0;
      q('next').disabled=i===menu.length-1;
      q('sheet').src=q('open').href=menu.value;
    }
    menu.onchange=()=>show(menu.selectedIndex);
    q('prev').onclick=()=>show(menu.selectedIndex-1);
    q('next').onclick=()=>show(menu.selectedIndex+1);
    show(menu.length-1);
    </script>"""
    )
    _write(root / "index.html", _page(title, body))


def write_gallery(root, epoch, source_epoch, groups, options, *, overfit=False):
    prefix = "step" if overfit else "epoch"
    name = f"{prefix}_{epoch:04d}"
    samples = {"fixed": options.fixed_samples}
    if not overfit:
        samples["train_source_epoch"] = source_epoch
    report = {
        prefix: epoch,
        "error_multiplier": options.error_multiplier
        if options.show_error_maps
        else None,
    }
    sections = []
    for split, items in groups.items():
        metrics = [_stats(p, sr) for p, sr in items]
        samples[split] = [p.info for p, _ in items]
        report[split] = metrics
        png = _sheet(split, epoch, items, metrics, options, overfit)
        if options.save_png:
            (root / split).mkdir(exist_ok=True)
            src = f"{split}/{name}.png"
            _write(root / src, png)
        else:
            src = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        if options.save_html:
            sections.append(_section(split, src, items, metrics, source_epoch, overfit))
    if options.fixed_samples:
        if not (root / "samples.json").exists():
            _json(root / "samples.json", samples)
        report["samples"] = "samples.json"
    else:
        report["samples"] = samples
    _json(root / (name + ".json"), report)
    if options.save_html:
        title = (
            f"第 {epoch} 步 · 过拟合测试 · FP32"
            if overfit
            else f"第 {epoch} 轮 · 轮末权重 · FP32"
        )
        scope = (
            "仅使用固定训练样本，不代表验证性能。"
            if overfit
            else "选模使用验证集患者平均前景 NRMSE。"
        )
        mode = "固定样本" if options.fixed_samples else "本轮重新抽样"
        errors = (
            f"两行绝对误差共用色阶，放大 {options.error_multiplier:g} 倍。"
            if options.show_error_maps
            else ""
        )
        body = (
            f"<main><h1>{title} · {mode}</h1><p>每列图像共用输入与 HR 的灰度范围。{errors}"
            f"PSNR 使用归一化单层图像和单位动态范围，仅供观察。{scope}</p>"
            '<input id="native" type="checkbox"><label for="native">按拼图原始像素显示</label>'
            + "".join(sections)
            + "</main>"
        )
        _write(root / (name + ".html"), _page(title, body))
        _index(root, prefix)
