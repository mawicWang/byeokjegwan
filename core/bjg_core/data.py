"""静态数据加载：单位表 + 地形表（JSON，可配置）。"""
from __future__ import annotations

import json
from pathlib import Path

from .hex import edge_key as _edge_key

_DATA = Path(__file__).resolve().parent / "data"

with open(_DATA / "units.json", encoding="utf-8") as f:
    _UNITS_RAW = json.load(f)

UNITS: dict[str, dict] = {u["id"]: u for u in _UNITS_RAW["units"]}
UNIT_IDS: list[str] = [u["id"] for u in _UNITS_RAW["units"]]
INITIAL = {
    "morale": _UNITS_RAW["initial"]["morale"],
    "zhadashou": tuple(_UNITS_RAW["initial"]["zhadashou"]),
    "tachibana_options": [tuple(c) for c in _UNITS_RAW["initial"]["tachibana_options"]],
}

TERRAIN: dict = {}
ROWS: int = 0
COLS: int = 0
ALL_CELLS: list[tuple[int, int]] = []
CELL_INDEX: dict[tuple[int, int], int] = {}
HILLS: set[tuple[int, int]] = set()
STAR: tuple[int, int] = (2, 2)
STREAM_EDGES: set[tuple] = set()
BRIDGE_EDGES: set[tuple] = set()
ENTRY: dict[str, list[tuple[int, int]]] = {}


def reload_terrain() -> list[str]:
    """从 terrain.json 重新加载地形并规范化格边顺序，返回校验警告列表。"""
    global TERRAIN, ROWS, COLS, ALL_CELLS, CELL_INDEX
    global HILLS, STAR, STREAM_EDGES, BRIDGE_EDGES, ENTRY
    from .hex import distance as _hex_dist

    with open(_DATA / "terrain.json", encoding="utf-8") as f:
        TERRAIN = json.load(f)

    ROWS = TERRAIN["rows"]
    COLS = TERRAIN["cols"]
    ALL_CELLS = [(r, c) for r in range(ROWS) for c in range(COLS)]
    CELL_INDEX = {cell: i for i, cell in enumerate(ALL_CELLS)}

    HILLS = {tuple(h) for group in TERRAIN["hills"].values() for h in group}
    STAR = tuple(TERRAIN["star"])
    STREAM_EDGES = {_edge_key(tuple(a), tuple(b)) for a, b in TERRAIN["stream_edges"]}
    BRIDGE_EDGES = {_edge_key(tuple(a), tuple(b)) for a, b in TERRAIN["bridge_edges"]}
    ENTRY = {side: [tuple(c) for c in cells] for side, cells in TERRAIN["entry"].items()}

    warnings: list[str] = []
    for name, cells in TERRAIN["hills"].items():
        for c in cells:
            if not (0 <= c[0] < ROWS and 0 <= c[1] < COLS):
                warnings.append(f"山丘 {name} 越界: {c}")
    for kind, edges in (("溪流", TERRAIN["stream_edges"]), ("石桥", TERRAIN["bridge_edges"])):
        for a, b in edges:
            ta, tb = tuple(a), tuple(b)
            if not (0 <= ta[0] < ROWS and 0 <= ta[1] < COLS and 0 <= tb[0] < ROWS and 0 <= tb[1] < COLS):
                warnings.append(f"{kind}边越界: {a}-{b}")
            elif _hex_dist(ta, tb) != 1:
                warnings.append(f"{kind}边不相邻(dist={_hex_dist(ta, tb)}): {a}-{b}")
    return warnings


reload_terrain()


def is_hill(cell) -> bool:
    return tuple(cell) in HILLS


def is_stream_edge(a, b) -> bool:
    return _edge_key(tuple(a), tuple(b)) in STREAM_EDGES


def is_bridge_edge(a, b) -> bool:
    return _edge_key(tuple(a), tuple(b)) in BRIDGE_EDGES