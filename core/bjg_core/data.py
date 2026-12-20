"""静态数据加载：单位表 + 地形表（JSON，可配置）。"""
from __future__ import annotations

import json
from pathlib import Path

_DATA = Path(__file__).resolve().parent / "data"

with open(_DATA / "units.json", encoding="utf-8") as f:
    _UNITS_RAW = json.load(f)
with open(_DATA / "terrain.json", encoding="utf-8") as f:
    TERRAIN = json.load(f)

UNITS: dict[str, dict] = {u["id"]: u for u in _UNITS_RAW["units"]}
UNIT_IDS: list[str] = [u["id"] for u in _UNITS_RAW["units"]]
INITIAL = {
    "morale": _UNITS_RAW["initial"]["morale"],
    "zhadashou": tuple(_UNITS_RAW["initial"]["zhadashou"]),
    "tachibana_options": [tuple(c) for c in _UNITS_RAW["initial"]["tachibana_options"]],
}

ROWS: int = TERRAIN["rows"]
COLS: int = TERRAIN["cols"]
ALL_CELLS: list[tuple[int, int]] = [(r, c) for r in range(ROWS) for c in range(COLS)]
CELL_INDEX: dict[tuple[int, int], int] = {cell: i for i, cell in enumerate(ALL_CELLS)}

HILLS: set[tuple[int, int]] = {tuple(h) for group in TERRAIN["hills"].values() for h in group}
STAR: tuple[int, int] = tuple(TERRAIN["star"])
STREAM_EDGES: set[tuple] = {
    (tuple(a), tuple(b)) for a, b in TERRAIN["stream_edges"]
}
BRIDGE_EDGES: set[tuple] = {
    (tuple(a), tuple(b)) for a, b in TERRAIN["bridge_edges"]
}
ENTRY: dict[str, list[tuple[int, int]]] = {
    side: [tuple(c) for c in cells] for side, cells in TERRAIN["entry"].items()
}


def is_hill(cell) -> bool:
    return tuple(cell) in HILLS


def is_stream_edge(a, b) -> bool:
    from .hex import edge_key
    return edge_key(tuple(a), tuple(b)) in STREAM_EDGES


def is_bridge_edge(a, b) -> bool:
    from .hex import edge_key
    return edge_key(tuple(a), tuple(b)) in BRIDGE_EDGES