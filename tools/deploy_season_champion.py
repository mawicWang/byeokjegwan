"""One-click & watch-mode deployer for publishing the Elo league season champion to GitHub Pages.

Monitors the live league API (`http://127.0.0.1:8050/api/state`). Whenever a
season ends and a new season starts (`seasons[-1].season` advances), it exports
the ended season's champion neural-network checkpoint to ONNX, verifies accuracy
against PyTorch, updates ONLY `data/model.onnx` and `data/model_meta.json` on
the `gh-pages` branch (fast ~15s deploy without rebuilding Godot Web unless
`--full` is passed), and records state so the same season/champion is not
re-deployed redundantly.

Usage:
    # One-click deploy the latest finished season champion (fast model-only)
    PYTHONPATH=core:. .venv/bin/python tools/deploy_season_champion.py

    # Force deploy even if this season or champion was already deployed
    PYTHONPATH=core:. .venv/bin/python tools/deploy_season_champion.py --force

    # Watch continuously and auto-deploy after each season rollover
    PYTHONPATH=core:. .venv/bin/python tools/deploy_season_champion.py --watch

    # Dry run check (no git push)
    PYTHONPATH=core:. .venv/bin/python tools/deploy_season_champion.py --dry-run
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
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


def resolve_champion_ckpt(state: dict, season_entry: dict | None) -> tuple[str, Path, dict]:
    """Find the checkpoint path and metadata for the season champion (with Elo #1 fallback)."""
    standings = state.get("standings", [])
    by_name = {r.get("name"): r for r in standings}

    if season_entry:
        champ_name = str(season_entry.get("champion") or "")
        row = by_name.get(champ_name)
        if row:
            src = str(row.get("source") or "")
            p = ROOT / src
            if src.endswith(".pt") and p.exists():
                return champ_name, p, {
                    "name": champ_name,
                    "elo": float(season_entry.get("champion_elo", row.get("elo", 0.0))),
                    "ci": float(row.get("ci", 0.0)),
                    "games": int(row.get("games", 0)),
                    "wr": float(row.get("wr", 0.0)),
                    "jp_wr": float(row.get("jp_wr", 0.0)),
                    "mg_wr": float(row.get("mg_wr", 0.0)),
                    "source": src,
                    "season": int(season_entry.get("season", 0)),
                }

        # Fallback: infer snapshot path from naming pattern like v3_iter_0129_s192
        import re
        m = re.match(r"^(v\d+)_iter_(\d+)", champ_name)
        if m:
            run_name, iter_s = m.group(1), int(m.group(2))
            cand = ROOT / "runs_az" / run_name / "snapshots" / f"net_iter{iter_s:04d}.pt"
            if cand.exists():
                return champ_name, cand, {
                    "name": champ_name,
                    "elo": float(season_entry.get("champion_elo", 0.0)),
                    "ci": float((row or {}).get("ci", 0.0)),
                    "games": int((row or {}).get("games", 0)),
                    "wr": float((row or {}).get("wr", 0.0)),
                    "jp_wr": float((row or {}).get("jp_wr", 0.0)),
                    "mg_wr": float((row or {}).get("mg_wr", 0.0)),
                    "source": str(cand.relative_to(ROOT)),
                    "season": int(season_entry.get("season", 0)),
                }

    # Ultimate fallback: current Elo #1 NN in standings
    nn_rows = [
        r for r in standings
        if str(r.get("source") or "").endswith(".pt") and (ROOT / str(r.get("source"))).exists()
    ]
    if not nn_rows:
        raise RuntimeError("No valid neural-network checkpoint found in league standings")
    nn_rows.sort(key=lambda r: (float(r.get("elo", 0.0)), int(r.get("games", 0))), reverse=True)
    top = nn_rows[0]
    src = str(top["source"])
    return str(top["name"]), ROOT / src, {
        "name": str(top["name"]),
        "elo": float(top.get("elo", 0.0)),
        "ci": float(top.get("ci", 0.0)),
        "games": int(top.get("games", 0)),
        "wr": float(top.get("wr", 0.0)),
        "jp_wr": float(top.get("jp_wr", 0.0)),
        "mg_wr": float(top.get("mg_wr", 0.0)),
        "source": src,
        "season": int(season_entry.get("season", 0)) if season_entry else int(state.get("season", 0)),
    }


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

        msg = (
            f"deploy: S{meta.get('season', '?')} champion {meta['name']} "
            f"(Elo {meta.get('elo', 0):.1f})"
        )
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
        msg = (
            f"deploy(full): S{meta.get('season', '?')} champion {meta['name']} "
            f"(Elo {meta.get('elo', 0):.1f})"
        )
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
    """Check league state and deploy if a new season champion should be published."""
    state = fetch_league_state(args.api)
    seasons = state.get("seasons", [])
    latest_season_entry = seasons[-1] if seasons else None
    latest_season_num = int(latest_season_entry["season"]) if latest_season_entry else int(state.get("season", 0))
    champ_name, ckpt_path, meta_base = resolve_champion_ckpt(state, latest_season_entry)

    last = load_last_state()
    last_season = int(last.get("season", -1))
    last_champ = str(last.get("champion", ""))

    if not args.force:
        if latest_season_num <= last_season:
            return False
        if not args.always_push and champ_name == last_champ:
            log(
                f"Season {latest_season_num} finished, champion unchanged ({champ_name}, "
                f"Elo {meta_base['elo']:.1f}); recording season without redundant push."
            )
            if not args.dry_run:
                save_last_state({
                    "season": latest_season_num,
                    "champion": champ_name,
                    "elo": meta_base["elo"],
                    "source": meta_base["source"],
                    "pushed": False,
                    "updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                })
            return False

    log(
        f"Deploying S{latest_season_num} champion: {champ_name} "
        f"(Elo={meta_base['elo']:.1f}, source={meta_base['source']})"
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
            "season": latest_season_num,
            "champion": champ_name,
            "elo": meta["elo"],
            "source": meta["source"],
            "onnx_size_mb": meta.get("onnx_size_mb"),
            "max_logit_err": meta.get("max_logit_err"),
            "max_val_err": meta.get("max_val_err"),
            "pushed": True,
            "pages_status": status,
            "updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        })
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Auto-deploy Elo league season champion to GitHub Pages")
    ap.add_argument("--api", default=DEFAULT_API, help="League API URL")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="Git remote URL")
    ap.add_argument("--gh-repo", default=DEFAULT_GH_REPO, help="GitHub owner/repo for Pages status polling")
    ap.add_argument("--branch", default=DEFAULT_BRANCH, help="GitHub Pages branch")
    ap.add_argument("--watch", action="store_true", help="Continuously watch for new seasons and auto-deploy")
    ap.add_argument("--interval", type=int, default=30, help="Polling interval in seconds for --watch")
    ap.add_argument("--full", action="store_true", help="Full rebuild (Godot + WASM + data) instead of fast model-only update")
    ap.add_argument("--always-push", action="store_true", help="Push even if the new season champion is identical to last deployed")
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
        deployed = maybe_deploy_once(args)
        if not deployed:
            last = load_last_state()
            log(f"Up to date (last season={last.get('season')}, champion={last.get('champion')}). Use --force to redeploy.")
        return

    log(f"Watching {args.api} every {args.interval}s for season rollover (Ctrl+C to stop)...")
    while True:
        try:
            maybe_deploy_once(args)
        except Exception as e:
            log(f"WARN: poll/deploy error: {e}")
        time.sleep(max(5, args.interval))


if __name__ == "__main__":
    main()
