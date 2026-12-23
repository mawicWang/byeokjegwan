"""One-click & hourly watch-mode deployer for publishing the highest-Elo NN model to GitHub Pages.

Polls the live league API (`http://127.0.0.1:8050/api/state`) periodically (default:
every 3600s / 1 hour). Supports both the new unified league schema (`kind=="nn"`,
`ci95`, `winrate`, `leaderboard`/`standings`) and the legacy schema (`source`, `ci`, `wr`).

Usage:
    # One-click deploy the current top-Elo NN immediately (fast model-only update)
    PYTHONPATH=core:. .venv/bin/python tools/deploy_season_champion.py

    # Force deploy even if the same model name was already deployed
    PYTHONPATH=core:. .venv/bin/python tools/deploy_season_champion.py --force

    # Watch continuously and deploy the current strongest NN every hour
    PYTHONPATH=core:. .venv/bin/python tools/deploy_season_champion.py --watch --interval 3600

    # Dry run check (no git push)
    PYTHONPATH=core:. .venv/bin/python tools/deploy_season_champion.py --dry-run
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core"))

STATE_FILE = ROOT / "web" / ".last_deployed_season.json"
LOCK_FILE = Path("/tmp/bjg_deploy_season.lock")
DEFAULT_API = "http://127.0.0.1:8050/api/state"
DEFAULT_REPO = "git@github.com:mawicWang/byeokjegwan.git"
DEFAULT_GH_REPO = "mawicWang/byeokjegwan"
DEFAULT_BRANCH = "gh-pages"
DEFAULT_PAGES_URL = "https://mawicwang.github.io/byeokjegwan/"


def log(msg: str) -> None:
    ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def fetch_league_state(api_url: str, timeout: int = 10) -> dict:
    with urllib.request.urlopen(api_url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_last_state() -> dict:
    if not STATE_FILE.exists():
        return {}
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_last_state(info: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATE_FILE)


def _infer_ckpt_path(row: dict) -> Path | None:
    src = str(row.get("source") or "")
    if src.endswith(".pt"):
        p = ROOT / src
        if p.exists():
            return p
    name = str(row.get("name") or "")
    m = re.match(r"^(v\d+)_iter_(\d+)", name)
    if m:
        run_name, iter_s = m.group(1), int(m.group(2))
        cand = ROOT / "runs_az" / run_name / "snapshots" / f"net_iter{iter_s:04d}.pt"
        if cand.exists():
            return cand
    return None


def resolve_top_nn_ckpt(state: dict, min_games: int = 50) -> tuple[str, Path, dict]:
    """Select the highest-Elo neural network checkpoint from the league state."""
    rows = state.get("leaderboard") or state.get("standings") or []
    candidates: list[tuple[float, int, dict, Path]] = []
    relaxed: list[tuple[float, int, dict, Path]] = []

    for row in rows:
        kind = str(row.get("kind") or "")
        src = str(row.get("source") or "")
        if kind and kind != "nn":
            continue
        if not kind and not src.endswith(".pt"):
            # Fallback heuristic if neither kind nor .pt source is present
            if not re.match(r"^v\d+_iter_\d+", str(row.get("name") or "")):
                continue
        p = _infer_ckpt_path(row)
        if p is None:
            continue
        elo = float(row.get("elo", 0.0))
        games = int(row.get("games", 0))
        relaxed.append((elo, games, row, p))
        if games >= min_games:
            candidates.append((elo, games, row, p))

    pool = candidates if candidates else relaxed
    if not pool:
        raise RuntimeError("No valid neural-network checkpoint found in league API")

    pool.sort(key=lambda x: (x[0], x[1]), reverse=True)
    elo, games, top, ckpt_path = pool[0]

    # Normalize winrate (new schema uses 0..1 'winrate'; legacy uses 0..100 'wr')
    if "winrate" in top and top["winrate"] is not None:
        wr = round(float(top["winrate"]) * 100.0, 1)
    else:
        wr = float(top.get("wr", 0.0))
    ci = float(top.get("ci95") if top.get("ci95") is not None else top.get("ci", 0.0))

    meta_base = {
        "name": str(top["name"]),
        "elo": round(elo, 1),
        "ci": round(ci, 1),
        "games": games,
        "wr": wr,
        "jp_wr": float(top.get("jp_wr", 0.0)),
        "mg_wr": float(top.get("mg_wr", 0.0)),
        "source": str(ckpt_path.relative_to(ROOT)) if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
        "train_iter": int(state.get("train_iter", 0)),
    }
    return str(top["name"]), ckpt_path, meta_base


def export_model_files(ckpt_path: Path, meta_base: dict, out_dir: Path) -> dict:
    """Export model.onnx + model_meta.json using tools/export_web_model.py helpers."""
    from tools.export_web_model import export_onnx_and_verify

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_info = export_onnx_and_verify(ckpt_path, out_dir / "model.onnx")
    meta = {
        **meta_base,
        "exported_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **onnx_info,
    }
    (out_dir / "model_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


def push_model_only_to_gh_pages(
    repo_url: str,
    branch: str,
    out_dir: Path,
    meta: dict,
    dry_run: bool = False,
) -> None:
    """Fast deploy: clone only gh-pages (depth 1), replace model.onnx + model_meta.json, push."""
    with tempfile.TemporaryDirectory(prefix="bjg_ghpages_") as tmp:
        wt = Path(tmp) / "site"
        log(f"Cloning {branch} (depth=1) for fast model-only update...")
        subprocess.check_call([
            "git", "clone", "--depth", "1", "--branch", branch, repo_url, str(wt)
        ])
        data_dir = wt / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_dir / "model.onnx", data_dir / "model.onnx")
        shutil.copy2(out_dir / "model_meta.json", data_dir / "model_meta.json")
        (wt / ".nojekyll").touch()

        msg = f"deploy: Elo #1 {meta['name']} (Elo {meta.get('elo', 0):.1f})"
        subprocess.check_call(["git", "-C", str(wt), "add", "data/model.onnx", "data/model_meta.json", ".nojekyll"])
        diff_rc = subprocess.call(["git", "-C", str(wt), "diff", "--cached", "--quiet"])
        if diff_rc == 0:
            log("No changes on gh-pages; skipping push.")
            return
        subprocess.check_call(["git", "-C", str(wt), "commit", "-m", msg])
        if dry_run:
            log(f"[dry-run] Would push commit '{msg}' to {branch}")
            return
        subprocess.check_call(["git", "-C", str(wt), "push", "origin", branch])
        log(f"Pushed '{msg}' to {branch}!")


def push_full_build_to_gh_pages(repo_url: str, branch: str, meta: dict, dry_run: bool = False) -> None:
    """Full rebuild via tools/publish_web.sh and force-push web/dist to gh-pages."""
    log("Running full rebuild via tools/publish_web.sh...")
    subprocess.check_call(["bash", str(ROOT / "tools" / "publish_web.sh")])
    dist = ROOT / "web" / "dist"
    with tempfile.TemporaryDirectory(prefix="bjg_ghpages_full_") as tmp:
        wt = Path(tmp) / "site"
        shutil.copytree(dist, wt)
        (wt / ".nojekyll").touch()
        subprocess.check_call(["git", "-C", str(wt), "init", "-b", branch], stdout=subprocess.DEVNULL)
        subprocess.check_call(["git", "-C", str(wt), "add", "-A"])
        msg = f"deploy(full): Elo #1 {meta['name']} (Elo {meta.get('elo', 0):.1f})"
        subprocess.check_call(["git", "-C", str(wt), "commit", "-m", msg], stdout=subprocess.DEVNULL)
        subprocess.check_call(["git", "-C", str(wt), "remote", "add", "origin", repo_url])
        if dry_run:
            log(f"[dry-run] Would force-push '{msg}' to {branch}")
            return
        subprocess.check_call(["git", "-C", str(wt), "push", "--force", "origin", branch])
        log(f"Force-pushed '{msg}' to {branch}!")


def wait_for_pages_built(gh_repo: str, timeout_s: int = 120) -> str:
    if not shutil.which("gh"):
        return "skipped (no gh cli)"
    deadline = time.time() + timeout_s
    last = "unknown"
    while time.time() < deadline:
        try:
            out = subprocess.check_output(
                ["gh", "api", f"repos/{gh_repo}/pages", "--jq", ".status"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            last = out
            if out == "built":
                return out
        except Exception:
            pass
        time.sleep(6)
    return last


def maybe_deploy_once(args: argparse.Namespace) -> bool:
    """Check league state and deploy the highest-Elo NN if changed (or forced)."""
    state = fetch_league_state(args.api)
    champ_name, ckpt_path, meta_base = resolve_top_nn_ckpt(state, min_games=args.min_games)

    last = load_last_state()
    last_champ = str(last.get("champion", ""))

    if not args.force and not args.always_push and champ_name == last_champ:
        log(
            f"Top NN unchanged ({champ_name}, Elo {meta_base['elo']:.1f}, "
            f"g={meta_base['games']}, wr={meta_base['wr']:.1f}%); skipping redundant push."
        )
        return False

    log(
        f"Deploying Elo #1 NN: {champ_name} "
        f"(Elo={meta_base['elo']:.1f} ±{meta_base['ci']:.1f}, g={meta_base['games']}, "
        f"wr={meta_base['wr']:.1f}%, source={meta_base['source']})"
    )

    if args.full:
        meta = export_model_files(ckpt_path, meta_base, ROOT / "web" / "data")
        push_full_build_to_gh_pages(args.repo, args.branch, meta, dry_run=args.dry_run)
    else:
        with tempfile.TemporaryDirectory(prefix="bjg_onnx_") as tmp:
            meta = export_model_files(ckpt_path, meta_base, Path(tmp))
            push_model_only_to_gh_pages(args.repo, args.branch, Path(tmp), meta, dry_run=args.dry_run)

    if not args.dry_run:
        status = wait_for_pages_built(args.gh_repo, timeout_s=120)
        log(f"GitHub Pages status: {status} -> {DEFAULT_PAGES_URL}")
        save_last_state({
            "champion": champ_name,
            "elo": meta["elo"],
            "ci": meta["ci"],
            "games": meta["games"],
            "wr": meta["wr"],
            "source": meta["source"],
            "train_iter": meta.get("train_iter", 0),
            "onnx_size_mb": meta.get("onnx_size_mb"),
            "max_logit_err": meta.get("max_logit_err"),
            "max_val_err": meta.get("max_val_err"),
            "pushed": True,
            "pages_status": status,
            "updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        })
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Auto-deploy highest-Elo NN model to GitHub Pages")
    ap.add_argument("--api", default=DEFAULT_API, help="League API URL")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="Git remote URL")
    ap.add_argument("--gh-repo", default=DEFAULT_GH_REPO, help="GitHub owner/repo for Pages status polling")
    ap.add_argument("--branch", default=DEFAULT_BRANCH, help="GitHub Pages branch")
    ap.add_argument("--watch", action="store_true", help="Continuously check and auto-deploy periodically")
    ap.add_argument("--interval", type=int, default=3600, help="Polling interval in seconds for --watch (default: 3600 = 1h)")
    ap.add_argument("--min-games", type=int, default=50, help="Minimum league games required for top NN selection")
    ap.add_argument("--full", action="store_true", help="Full rebuild (Godot + WASM + data) instead of fast model-only update")
    ap.add_argument("--always-push", action="store_true", help="Push every cycle even if the top NN name is unchanged")
    ap.add_argument("--force", action="store_true", help="Force deploy immediately ignoring last state")
    ap.add_argument("--dry-run", action="store_true", help="Run export and checks without pushing")
    args = ap.parse_args()

    # Single-instance lock to avoid overlapping deploys
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    lock_fp = open(LOCK_FILE, "w")
    try:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("Another deploy_season_champion instance is already running; exiting.")
        sys.exit(0)

    if not args.watch:
        maybe_deploy_once(args)
        return

    log(
        f"Watching {args.api} every {args.interval}s (min_games={args.min_games}) "
        f"to publish top-Elo NN (Ctrl+C to stop)..."
    )
    while True:
        try:
            maybe_deploy_once(args)
        except Exception as e:
            log(f"WARN: poll/deploy error: {e}")
        time.sleep(max(30, args.interval))


if __name__ == "__main__":
    main()
