#!/usr/bin/env python3
"""碧蹄馆素材管线：六角网格标定 + 棋子切片。

用法（用有 PIL 的解释器，如 /opt/homebrew/bin/python3.13）：
  python3.13 tools/asset_pipeline.py overlay   # 生成网格叠图供人工核对
  python3.13 tools/asset_pipeline.py counters  # 裁剪 15 单位正反面 + 2 标记
  python3.13 tools/asset_pipeline.py calib     # 生成候选格裁剪图（地形标定用）

几何模型：pointy-top even-r offset（偶数行右移半格，与印刷棋盘一致）。
参数集中在 HEX 常量，overlay 核对后如需微调只改这里。
"""
import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"

# ---- 六角网格参数（map.jpg 2520x1648，像素实测）----
HEX = {
    "size": 164.0,          # 边长 s（尖到中心）
    "row0_y": 184.0,        # 第0行格心 y
    "col0_x_even": 233.0,   # 偶数行(0基)第0列格心 x（even-r 右移）
    "col0_x_odd": 91.0,     # 奇数行第0列格心 x
    "rows": 6,
    "cols": 9,
}
W = math.sqrt(3) * HEX["size"]      # ≈284 横向间距
DY = 1.5 * HEX["size"]              # ≈246 行距


def center(row: int, col: int) -> tuple[float, float]:
    x0 = HEX["col0_x_odd"] if row % 2 else HEX["col0_x_even"]
    return x0 + col * W, HEX["row0_y"] + row * DY


def corners(cx: float, cy: float) -> list[tuple[float, float]]:
    s = HEX["size"]
    return [
        (cx + s * math.sin(math.radians(a)), cy - s * math.cos(math.radians(a)))
        for a in range(0, 360, 60)
    ]


def cmd_overlay() -> None:
    img = Image.open(ASSETS / "map.jpg").convert("RGB")
    d = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 34)
    except OSError:
        font = ImageFont.load_default()
    for r in range(HEX["rows"]):
        for c in range(HEX["cols"]):
            cx, cy = center(r, c)
            pts = corners(cx, cy)
            d.polygon(pts, outline=(255, 0, 255, 255), width=4)
            d.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(0, 255, 0, 255))
            d.text((cx - 40, cy - 20), f"{r},{c}", fill=(0, 0, 255, 255), font=font)
    out = ROOT / "tools" / "overlay_check.png"
    img.save(out)
    print(f"saved {out}")


# ---- 棋子表布局（1708x387，9列x2行）----
SHEET_COLS = 9
SHEET_ROWS = 2
CELL_W = 1708 / SHEET_COLS   # ≈189.8
CELL_H = 387 / SHEET_ROWS    # ≈193.5

FRONT_LAYOUT = [
    ["lirusong", "lirumei", "lirubai", "zhangshijue", "yangyuan",
     "zhadashou", "tachibana", "kuroda", "turn_marker"],
    ["hidekane", "inoue", "awaya", "takakage", "kikkawa",
     "ishida", None, "ukita", "morale_marker"],
]
# 反面表为水平镜像排版（DIY 打印后对贴剪裁对齐）：反面第 c 列 = 正面第 8-c 列。
# 逐格核对：反面上排 回合/黑田/立花/查大受/杨元/张世爵/李如柏/李如梅/李如松，
# 下排 战意/宇喜多/空/石田/吉川/隆景/粟屋/井上/秀包，与镜像映射一致。
BACK_LAYOUT = [list(reversed(row)) for row in FRONT_LAYOUT]


def cmd_counters() -> None:
    out_dir = ASSETS / "counters"
    out_dir.mkdir(exist_ok=True)
    for sheet_name, layout, suffix in (
        ("front_sheet.jpg", FRONT_LAYOUT, "front"),
        ("back_sheet.jpg", BACK_LAYOUT, "back"),
    ):
        sheet = Image.open(ASSETS / sheet_name).convert("RGBA")
        sw, sh = sheet.size
        cw, ch = sw / SHEET_COLS, sh / SHEET_ROWS
        for r, row in enumerate(layout):
            for c, name in enumerate(row):
                if name is None:
                    continue
                # 每格内缩 4px 去掉格线
                box = (int(c * cw) + 4, int(r * ch) + 4,
                       int((c + 1) * cw) - 4, int((r + 1) * ch) - 4)
                crop = sheet.crop(box)
                crop.save(out_dir / f"{name}_{suffix}.png")
    print(f"counters saved to {out_dir}")


# ---- 棋子质感：厚纸板 + 阴影 + 正反面边框配色 ----
COUNTER_PAD = 26          # 四周留白（容纳阴影）
FACE_BORDER = 9           # 边框宽
CORNER_R = 14             # 圆角
FRONT_FRAME = (243, 236, 220, 255)   # 正面：米白
BACK_FRAME = (122, 136, 152, 255)    # 背面：蓝灰
FRONT_EDGE = (150, 138, 112, 255)    # 正面纸板侧边（深米色）
BACK_EDGE = (70, 80, 94, 255)        # 背面纸板侧边（深蓝灰）
THICKNESS = 5             # 纸板厚度（向下露出的侧边）


def _rounded_mask(size: tuple[int, int], radius: int) -> Image.Image:
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, size[0] - 1, size[1] - 1],
                                        radius=radius, fill=255)
    return m


def _make_counter(crop: Image.Image, frame: tuple, edge: tuple) -> Image.Image:
    """裁剪图 → 带边框/厚度/阴影的棋子贴图（RGBA，四周留白）。"""
    from PIL import ImageFilter
    crop = crop.convert("RGB")
    cw, ch = crop.size
    # 内芯：原图缩到边框内
    inner_w, inner_h = cw - 2 * FACE_BORDER, ch - 2 * FACE_BORDER
    inner = crop.resize((inner_w, inner_h), Image.LANCZOS)
    inner_mask = _rounded_mask((inner_w, inner_h), max(2, CORNER_R - FACE_BORDER))

    face_size = (cw, ch)
    face_mask = _rounded_mask(face_size, CORNER_R)
    face = Image.new("RGBA", face_size, frame)
    face.paste(inner, (FACE_BORDER, FACE_BORDER), inner_mask)
    # 边框内侧细线，增强"印刷卡牌"感
    d = ImageDraw.Draw(face)
    line_col = tuple(max(0, c - 45) for c in frame[:3]) + (255,)
    d.rounded_rectangle([FACE_BORDER - 2, FACE_BORDER - 2,
                         cw - FACE_BORDER + 1, ch - FACE_BORDER + 1],
                        radius=max(2, CORNER_R - FACE_BORDER), outline=line_col, width=2)
    # 顶光：上缘微亮、下缘微暗的渐变叠加
    grad = Image.new("L", (1, ch))
    for y in range(ch):
        grad.putpixel((0, y), int(28 * (1 - y / ch)))
    highlight = Image.new("RGBA", face_size, (255, 255, 255, 0))
    highlight.putalpha(grad.resize(face_size))
    face = Image.alpha_composite(face, highlight)
    face.putalpha(face_mask)

    W2, H2 = cw + 2 * COUNTER_PAD, ch + 2 * COUNTER_PAD + THICKNESS
    out = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
    ox, oy = COUNTER_PAD, COUNTER_PAD
    # 阴影：右下偏移的模糊黑影
    sh = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
    sh.paste((0, 0, 0, 110), (ox + 5, oy + THICKNESS + 7), face_mask)
    sh = sh.filter(ImageFilter.GaussianBlur(5))
    out = Image.alpha_composite(out, sh)
    # 纸板侧边（厚度）：同形状下移，深色
    side = Image.new("RGBA", face_size, edge)
    side.putalpha(face_mask)
    out.paste(side, (ox, oy + THICKNESS), side)
    # 面
    out.paste(face, (ox, oy), face)
    return out


def cmd_texture() -> None:
    """把 assets/counters 的原始裁剪图加工成质感贴图，输出到 godot/assets/counters。"""
    src = ASSETS / "counters"
    dst = ROOT / "godot" / "assets" / "counters"
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(src.glob("*.png")):
        name = p.stem
        is_marker = "marker" in name
        if name.endswith("_front"):
            frame, edge = FRONT_FRAME, FRONT_EDGE
        elif name.endswith("_back"):
            frame, edge = BACK_FRAME, BACK_EDGE
        else:
            continue
        img = Image.open(p)
        if is_marker:
            # 标记算子只加阴影不加边框（保留菱形原样）
            from PIL import ImageFilter
            img = img.convert("RGBA")
            w, h = img.size
            out = Image.new("RGBA", (w + 2 * COUNTER_PAD, h + 2 * COUNTER_PAD), (0, 0, 0, 0))
            alpha = img.getchannel("A")
            sh = Image.new("RGBA", out.size, (0, 0, 0, 0))
            sh.paste((0, 0, 0, 100), (COUNTER_PAD + 4, COUNTER_PAD + 6), alpha)
            sh = sh.filter(ImageFilter.GaussianBlur(4))
            out = Image.alpha_composite(out, sh)
            out.paste(img, (COUNTER_PAD, COUNTER_PAD), img)
        else:
            out = _make_counter(img, frame, edge)
        out.save(dst / p.name)
        n += 1
    print(f"textured {n} counters -> {dst}")


def cmd_calib() -> None:
    """输出每行放大条带（带网格），供逐格判定地形归属。"""
    img = Image.open(ASSETS / "map.jpg").convert("RGB")
    d = ImageDraw.Draw(img, "RGBA")
    for r in range(HEX["rows"]):
        for c in range(HEX["cols"]):
            cx, cy = center(r, c)
            d.polygon(corners(cx, cy), outline=(255, 0, 255, 200), width=3)
    for r in range(HEX["rows"]):
        cy = HEX["row0_y"] + r * DY
        top = max(0, int(cy - HEX["size"] - 10))
        bot = min(img.height, int(cy + HEX["size"] + 10))
        img.crop((0, top, img.width, bot)).save(ROOT / "tools" / f"calib_row{r}.png")
    print("calib strips saved")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "overlay"
    {"overlay": cmd_overlay, "counters": cmd_counters, "calib": cmd_calib,
     "texture": cmd_texture}[cmd]()