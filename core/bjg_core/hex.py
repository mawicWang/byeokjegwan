"""pointy-top 六角格 even-r offset 几何。

坐标 (row, col)：row 0 起自上而下，col 0 起自左而右；偶数行右移半格
（与印刷棋盘像素实测一致：行0首列心 x=233，行1首列心 x=91）。
所有规则层逻辑只使用本模块的邻接/距离函数，不直接碰像素。
"""
from __future__ import annotations

import math

# 邻居偏移：(dr, dc)，顺序 W,E,NW,NE,SW,SE
# 偶数行右移半格（row0 首列心 x=233 > row1 的 91）。
# 2026-12-19 复核：本表与 UI _hex_neighbors、像素格心几何三方一致，正确。
# （当日曾误判"写反"并改表，致官方示例/侧翼测试失败，已撤销。）
_EVEN = [(0, -1), (0, 1), (-1, 0), (-1, 1), (1, 0), (1, 1)]
_ODD = [(0, -1), (0, 1), (-1, -1), (-1, 0), (1, -1), (1, 0)]


def _offsets(r: int) -> list[tuple[int, int]]:
    return _ODD if r % 2 else _EVEN

# 方向索引约定（供撤退限制使用）：
# 0=W 1=E 2=NW 3=NE 4=SW 5=SE
DIR_W, DIR_E, DIR_NW, DIR_NE, DIR_SW, DIR_SE = range(6)
# 日军（向左退）：W, NW, SW；明军（向右退）：E, NE, SE
RETREAT_DIRS = {"JP": (DIR_W, DIR_NW, DIR_SW), "MING": (DIR_E, DIR_NE, DIR_SE)}


def neighbors(cell: tuple[int, int], rows: int, cols: int) -> list[tuple[int, int]]:
    r, c = cell
    offs = _offsets(r)
    out = []
    for dr, dc in offs:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols:
            out.append((nr, nc))
    return out


# ---- 预计算邻接表（纯性能优化，与 neighbors() 逐项一致）----
_NB_CACHE: dict[tuple[int, int], dict] = {}
_NB_DIR_CACHE: dict[tuple[int, int], dict] = {}


def neighbors_cached(cell, rows: int, cols: int) -> list[tuple[int, int]]:
    """neighbors() 的查表版；返回列表只读使用，勿修改。"""
    key = (rows, cols)
    tbl = _NB_CACHE.get(key)
    if tbl is None:
        tbl = {c: neighbors(c, rows, cols)
               for c in ((r, x) for r in range(rows) for x in range(cols))}
        _NB_CACHE[key] = tbl
    return tbl[tuple(cell)]


def neighbors_with_dirs(cell, rows: int, cols: int) -> list[tuple]:
    """[(方向索引, 邻格), ...]，方向约定与 neighbor_dir 一致。"""
    key = (rows, cols)
    tbl = _NB_DIR_CACHE.get(key)
    if tbl is None:
        tbl = {}
        for r in range(rows):
            for c in range(cols):
                lst = []
                for i, (dr, dc) in enumerate(_offsets(r)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        lst.append((i, (nr, nc)))
                tbl[(r, c)] = lst
        _NB_DIR_CACHE[key] = tbl
    return tbl[tuple(cell)]


def neighbor_dir(cell: tuple[int, int], target: tuple[int, int]) -> int | None:
    """target 相对 cell 的方向索引；不相邻返回 None。"""
    r, c = cell
    offs = _offsets(r)
    for i, (dr, dc) in enumerate(offs):
        if (r + dr, c + dc) == target:
            return i
    return None


def to_axial(cell: tuple[int, int]) -> tuple[int, int]:
    r, c = cell
    q = c - (r + (r & 1)) // 2
    return q, r


def distance(a: tuple[int, int], b: tuple[int, int]) -> int:
    aq, ar = to_axial(a)
    bq, br = to_axial(b)
    dq, dr = aq - bq, ar - br
    return (abs(dq) + abs(dr) + abs(dq + dr)) // 2


def cells_within(center: tuple[int, int], radius: int, rows: int, cols: int) -> list[tuple[int, int]]:
    out = []
    for r in range(rows):
        for c in range(cols):
            if distance(center, (r, c)) <= radius:
                out.append((r, c))
    return out


def edge_key(a: tuple[int, int], b: tuple[int, int]) -> tuple:
    """无向格边规范化键。"""
    return (a, b) if a <= b else (b, a)


# ---- 像素换算（仅 UI/标定用）----
def make_pixel_fn(pixel: dict):
    s = pixel["size"]
    w = math.sqrt(3) * s
    dy = 1.5 * s

    def center(cell: tuple[int, int]) -> tuple[float, float]:
        r, c = cell
        x0 = pixel["col0_x_odd"] if r % 2 else pixel["col0_x_even"]
        return x0 + c * w, pixel["row0_y"] + r * dy

    return center