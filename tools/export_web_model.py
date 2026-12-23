"""Export the top-Elo AlphaZero model from the live league to ONNX for Web/GitHub Pages.

Also exports:
- static.json   (same payload as core/server.py hello response)
- init_data.json (exact arrays passed to bjg_fast.bjg_init in WASM)
- actions.json  (compact action table aligned with rl/bjg_env.ACTIONS)
- model_meta.json (model name, Elo, CI, games, winrate, source checkpoint, timestamp)

Usage:
    PYTHONPATH=core:. .venv/bin/python tools/export_web_model.py --out web/public/data
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core"))

from bjg_core import data as D  # noqa: E402
from bjg_core.state import JP, MING  # noqa: E402
from core.server import static_payload  # noqa: E402
from rl.bjg_env import ACTIONS, N_ACTIONS  # noqa: E402
from rl.bjg_net import BOARD_SHAPE, N_BOARD, N_GLOBAL, load_net_from_ckpt  # noqa: E402
from rl.bjg_spiel import N_PLANES  # noqa: E402

_KEY_TARGETS = {"lirusong", "takakage", "ukita"}
_SIDE_MAP = {JP: 0, MING: 1}
_UNIT_INDEX = {uid: i for i, uid in enumerate(D.UNIT_IDS)}
_KIND_CODE = {
    "setup": 1,
    "bombard": 2,
    "bombard_skip": 3,
    "wait": 4,
    "rally": 5,
    "attack": 6,
    "move": 7,
    "move_attack": 8,
    "advance": 12,
    "advance_skip": 13,
}


def _cell_to_idx(c) -> int:
    return c[0] * D.COLS + c[1]


def fetch_top_nn_from_league(api_url: str, min_games: int) -> dict:
    """Query the Elo league API and return the highest-Elo neural-network entry."""
    import re
    with urllib.request.urlopen(api_url, timeout=10) as resp:
        state = json.loads(resp.read().decode("utf-8"))

    rows = state.get("leaderboard") or state.get("standings") or []
    candidates = []
    relaxed = []
    for row in rows:
        kind = str(row.get("kind") or "")
        src = str(row.get("source") or "")
        if kind and kind != "nn":
            continue
        p = ROOT / src if src.endswith(".pt") else None
        if p is None or not p.exists():
            m = re.match(r"^(v\d+)_iter_(\d+)", str(row.get("name") or ""))
            if not m:
                continue
            cand = ROOT / "runs_az" / m.group(1) / "snapshots" / f"net_iter{int(m.group(2)):04d}.pt"
            if not cand.exists():
                continue
            p = cand
            src = str(cand.relative_to(ROOT))
        norm = dict(row)
        norm["source"] = src
        if "ci" not in norm and norm.get("ci95") is not None:
            norm["ci"] = float(norm["ci95"])
        if "wr" not in norm and norm.get("winrate") is not None:
            norm["wr"] = round(float(norm["winrate"]) * 100.0, 1)
        games = int(norm.get("games", 0))
        elo = float(norm.get("elo", 0.0))
        relaxed.append((elo, games, norm))
        if games >= min_games:
            candidates.append((elo, games, norm))

    pool = candidates if candidates else relaxed
    if not pool:
        raise RuntimeError(f"No valid neural network checkpoints found in league API {api_url}")

    pool.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return pool[0][2]


def build_init_data() -> dict:
    """Serialize all static arrays needed by C++/WASM bjg_init()."""
    unit_data = np.zeros((len(D.UNIT_IDS), 9), dtype=np.int8)
    for i, uid in enumerate(D.UNIT_IDS):
        u = D.UNITS[uid]
        unit_data[i] = [
            _SIDE_MAP[u["side"]],
            u["f_atk"],
            u["f_def"],
            u["d_atk"],
            u["d_def"],
            u["entry"],
            -1 if u["shake"] is None else int(u["shake"]),
            1 if u["cavalry"] else 0,
            1 if uid in _KEY_TARGETS else 0,
        ]

    special_uids = np.array([
        _UNIT_INDEX["zhadashou"],
        _UNIT_INDEX["tachibana"],
        _UNIT_INDEX["yangyuan"],
        _UNIT_INDEX["lirusong"],
        _UNIT_INDEX["takakage"],
        _UNIT_INDEX["ukita"],
    ], dtype=np.int8)

    hill_cells = np.array([_cell_to_idx(c) for c in sorted(D.HILLS)], dtype=np.int8)
    stream_edges = np.array(
        [[_cell_to_idx(a), _cell_to_idx(b)] for a, b in sorted(D.STREAM_EDGES)],
        dtype=np.int8,
    )
    bridge_edges = np.array(
        [[_cell_to_idx(a), _cell_to_idx(b)] for a, b in sorted(D.BRIDGE_EDGES)],
        dtype=np.int8,
    )
    jp_entries = np.array(D.ENTRY[JP], dtype=np.int8)
    ming_entries = np.array(D.ENTRY[MING], dtype=np.int8)
    tachibana_opts = np.array(
        [_cell_to_idx(c) for c in D.INITIAL["tachibana_options"]],
        dtype=np.int8,
    )

    actions_flat = np.full((N_ACTIONS, 7), -1, dtype=np.int8)
    actions_js = []
    for idx, a in enumerate(ACTIONS):
        if a.kind == "combat":
            if a.choice == "flip":
                k = 9
            elif a.choice == "eliminate":
                k = 10
            elif a.choice == "retreat":
                k = 11
            else:
                raise ValueError(f"Unknown combat choice: {a.choice}")
        else:
            k = _KIND_CODE[a.kind]
        u = _UNIT_INDEX[a.unit] if a.unit is not None else -1
        t = _UNIT_INDEX[a.target] if a.target is not None else -1
        c = _cell_to_idx(a.cell) if a.cell is not None else -1
        plen = len(a.path)
        p0 = _cell_to_idx(a.path[0]) if plen >= 1 else -1
        p1 = _cell_to_idx(a.path[1]) if plen >= 2 else -1
        actions_flat[idx] = [k, u, t, c, plen, p0, p1]
        actions_js.append([
            a.kind,
            a.unit,
            [[int(r), int(cc)] for r, cc in a.path],
            a.target,
            [int(a.cell[0]), int(a.cell[1])] if a.cell is not None else None,
            a.choice,
        ])

    def b64(arr: np.ndarray) -> str:
        return base64.b64encode(arr.tobytes()).decode("ascii")

    return {
        "n_actions": N_ACTIONS,
        "unit_ids": list(D.UNIT_IDS),
        "rows": int(D.ROWS),
        "cols": int(D.COLS),
        "init_morale": int(D.INITIAL["morale"]),
        "init_zhadashou_cell": _cell_to_idx(D.INITIAL["zhadashou"]),
        "star_cell": _cell_to_idx(D.STAR),
        "n_hills": int(len(hill_cells)),
        "n_streams": int(len(stream_edges)),
        "n_bridges": int(len(bridge_edges)),
        "n_jp_entries": int(len(jp_entries)),
        "n_ming_entries": int(len(ming_entries)),
        "n_tachibana_opts": int(len(tachibana_opts)),
        "unit_data_b64": b64(unit_data),
        "special_uids_b64": b64(special_uids),
        "hill_cells_b64": b64(hill_cells),
        "stream_edges_b64": b64(stream_edges),
        "bridge_edges_b64": b64(bridge_edges),
        "jp_entries_b64": b64(jp_entries),
        "ming_entries_b64": b64(ming_entries),
        "tachibana_opts_b64": b64(tachibana_opts),
        "actions_flat_b64": b64(actions_flat),
        "actions": actions_js,
    }


def export_onnx_and_verify(ckpt_path: Path, onnx_path: Path) -> dict:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    net = load_net_from_ckpt(ck)
    net.eval()

    board = torch.randn(1, *BOARD_SHAPE, dtype=torch.float32)
    glob = torch.randn(1, N_GLOBAL, dtype=torch.float32)

    with torch.no_grad():
        pt_logits, pt_val = net(board, glob)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    # Use legacy TorchScript ONNX exporter for broad onnxruntime-web compatibility
    torch.onnx.export(
        net,
        (board, glob),
        str(onnx_path),
        input_names=["board", "glob"],
        output_names=["logits", "value"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    max_logit_err = 0.0
    max_val_err = 0.0

    rng = np.random.default_rng(42)
    for _ in range(5):
        b_np = rng.standard_normal((1, *BOARD_SHAPE), dtype=np.float32)
        g_np = rng.standard_normal((1, N_GLOBAL), dtype=np.float32)
        with torch.no_grad():
            pl, pv = net(torch.from_numpy(b_np), torch.from_numpy(g_np))
        ol, ov = sess.run(None, {"board": b_np, "glob": g_np})
        max_logit_err = max(max_logit_err, float(np.max(np.abs(pl.numpy() - ol))))
        max_val_err = max(max_val_err, float(np.max(np.abs(pv.numpy() - ov))))

    if max_logit_err > 1e-3 or max_val_err > 1e-4:
        raise RuntimeError(
            f"ONNX verification failed: max_logit_err={max_logit_err:.3e}, max_val_err={max_val_err:.3e}"
        )

    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"[export] ONNX saved: {onnx_path} ({size_mb:.2f} MB)")
    print(f"[export] Verified vs PyTorch: max_logit_err={max_logit_err:.3e}, max_val_err={max_val_err:.3e}")
    return {
        "arch": getattr(net, "arch", "v1"),
        "ch": getattr(net, "ch", 0),
        "n_blocks": getattr(net, "n_blocks", 0),
        "n_planes": N_PLANES,
        "n_board": N_BOARD,
        "n_global": N_GLOBAL,
        "n_actions": N_ACTIONS,
        "onnx_size_mb": round(size_mb, 2),
        "max_logit_err": float(f"{max_logit_err:.3e}"),
        "max_val_err": float(f"{max_val_err:.3e}"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8050/api/state", help="League API URL")
    ap.add_argument("--min-games", type=int, default=30, help="Minimum league games for selection")
    ap.add_argument("--ckpt", default="", help="Optional explicit checkpoint path (overrides league lookup)")
    ap.add_argument("--out", default=str(ROOT / "web" / "data"), help="Output directory")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.ckpt:
        ckpt_path = Path(args.ckpt)
        if not ckpt_path.is_absolute():
            ckpt_path = ROOT / ckpt_path
        row = {
            "name": ckpt_path.stem,
            "elo": 0.0,
            "ci": 0.0,
            "games": 0,
            "wr": 0.0,
            "jp_wr": 0.0,
            "mg_wr": 0.0,
            "source": str(ckpt_path.relative_to(ROOT)) if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
        }
    else:
        row = fetch_top_nn_from_league(args.api, args.min_games)
        ckpt_path = ROOT / row["source"]

    print(
        f"[export] Selected Elo #1 NN: {row['name']} "
        f"(Elo={row.get('elo', 0):.1f} ±{row.get('ci', 0):.1f}, g={row.get('games', 0)}, wr={row.get('wr', 0):.1f}%)"
    )
    print(f"[export] Source: {ckpt_path}")

    onnx_info = export_onnx_and_verify(ckpt_path, out_dir / "model.onnx")

    static_obj = static_payload()
    (out_dir / "static.json").write_text(json.dumps(static_obj, ensure_ascii=False, separators=(",", ":")))

    init_obj = build_init_data()
    actions = init_obj.pop("actions")
    (out_dir / "init_data.json").write_text(json.dumps(init_obj, separators=(",", ":")))
    (out_dir / "actions.json").write_text(json.dumps(actions, ensure_ascii=False, separators=(",", ":")))

    meta = {
        "name": row["name"],
        "elo": row.get("elo", 0.0),
        "ci": row.get("ci", 0.0),
        "games": row.get("games", 0),
        "wr": row.get("wr", 0.0),
        "jp_wr": row.get("jp_wr", 0.0),
        "mg_wr": row.get("mg_wr", 0.0),
        "source": row.get("source", ""),
        "exported_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **onnx_info,
    }
    (out_dir / "model_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"[export] Wrote static.json, init_data.json, actions.json, model_meta.json to {out_dir}")


if __name__ == "__main__":
    main()
