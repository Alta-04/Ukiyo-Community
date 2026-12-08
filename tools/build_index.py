"""Build (or check) index.json, the list the Ukiyo launcher reads, from the scripts in scripts/.

Two kinds of script are listed: scripts/<name>.py (added by whoever keeps the list) and
scripts/<GitHub name>/<name>.py (shared by a player with the upload form: tools/robot.py files them there).

    python tools/build_index.py            # rewrite index.json after adding or changing a script
    python tools/build_index.py --check    # CI: fail if a script is broken or index.json is out of date
    python tools/build_index.py --check --play   # also run each script on made-up moves (ukiyo_core.py --check)

Needs a copy of ukiyo_core.py (tools/ukiyo_core.py, the repo root, or --core PATH) and numpy. Nothing else: no
camera, no tracking models. --play runs the scripts, so only use it somewhere that can't hurt (CI).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
INDEX = REPO / "index.json"
SCHEMA = 1
MAX_SCRIPT = 256 * 1024
ID = re.compile(r"[a-z][a-z0-9_]{0,39}")                   # a script's file name (without .py)
LOGIN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}")   # a GitHub user name
GITHUB = os.environ.get("GITHUB_ACTIONS") == "true"


def load_core(given):
    for p in ([Path(given)] if given else [REPO / "tools" / "ukiyo_core.py", REPO / "ukiyo_core.py"]):
        if p.is_file():
            spec = importlib.util.spec_from_file_location("ukiyo_core", p)
            core = importlib.util.module_from_spec(spec)
            sys.modules["ukiyo_core"] = core
            spec.loader.exec_module(core)
            return core, p
    sys.exit("Can't find ukiyo_core.py: put a copy in tools/ (from Ukiyo's AI kit) or pass --core PATH")


def say(kind, path, line, text):
    """Print a problem; on GitHub it also shows up on the pull request's changed lines."""
    rel = path.relative_to(REPO).as_posix()
    if GITHUB:
        print(f"::{kind} file={rel},line={line or 1}::{text}")
    print(f"{'PROBLEM' if kind == 'error' else 'look'}: {rel}{f' line {line}' if line else ''}: {text}")


def list_id(stem: str, owner: str) -> str:
    """The id Ukiyo knows a script by: its file name, plus "_by_<owner>" for a shared one (GitHub names have only
    letters, digits and single hyphens, so two players' ids can never clash)."""
    return f"{stem}_by_{owner.lower().replace('-', '_')}" if owner else stem


def listed():
    """(path, owner) for every script: owner is "" for the list keeper's own, else the sharer's GitHub name."""
    out = [(p, "") for p in sorted(SCRIPTS.glob("*.py"))]
    out += [(p, p.parent.name) for p in sorted(SCRIPTS.glob("*/*.py"))]
    return out


def build(core, old: dict):
    """Entries for every script, and how many problems were found."""
    previous = {e.get("id"): e for e in old.get("scripts", []) if isinstance(e, dict)}
    entries, problems = [], 0
    for path, owner in listed():
        data = path.read_bytes()
        if owner and not LOGIN.fullmatch(owner):
            say("error", path, 0, "the folder must be a GitHub user name")
            problems += 1
            continue
        if not ID.fullmatch(path.stem):
            say("error", path, 0, "file names are lowercase letters, digits and _ (starting with a letter), "
                                  "up to 40 characters, like elden_ring.py")
            problems += 1
            continue
        if len(data) > MAX_SCRIPT:
            say("error", path, 0, f"over {MAX_SCRIPT // 1024} KB: game scripts are short")
            problems += 1
            continue
        try:
            source = data.decode("utf-8")
        except UnicodeDecodeError:
            say("error", path, 0, "not UTF-8 text")
            problems += 1
            continue
        info = core.script_info(source, path.name)
        if info["error"]:
            say("error", path, 0, info["error"])
            problems += 1
            continue
        if not info["author"] and not owner:
            say("warning", path, 0, 'no __author__ = "your name" line: the list will say the author didn\'t say')
        if not info["about"]:
            say("warning", path, 0, "the docstring's first line (shown on the card) is empty")
        for f in core.scan_script(source):
            say("warning", path, f["line"], f"worth a look: {f['text']}")
        sha = hashlib.sha256(data).hexdigest()
        gid = list_id(path.stem, owner)
        prev = previous.get(gid, {})
        entries.append({
            "id": gid, "name": info["name"], "game": info["name"], "author": owner or info["author"],
            "about": info["about"], "version": info["version"] or "1", "output": info["output"],
            "requires": info["requires"], "needs_gestures": info["needs"],
            "file": path.relative_to(REPO).as_posix(), "sha256": sha,
            "updated": prev.get("updated") if prev.get("sha256") == sha and prev.get("updated")
            else time.strftime("%Y-%m-%d", time.gmtime()),
        })
    return entries, problems


def play(core_path: Path) -> int:
    bad = 0
    for path, _ in listed():
        r = subprocess.run([sys.executable, str(core_path), "--check", str(path)], capture_output=True, text=True,
                           timeout=120, cwd=str(REPO))
        if r.returncode != 0:
            last = (r.stdout.strip().splitlines() or r.stderr.strip().splitlines() or ["(no output)"])[-1]
            say("error", path, 0, f"fails ukiyo_core.py --check: {last}")
            bad += 1
        else:
            print(f"ok: {path.relative_to(SCRIPTS).as_posix()} plays made-up moves")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="don't write: fail if anything is broken or index.json is stale")
    ap.add_argument("--play", action="store_true", help="also run every script on made-up moves")
    ap.add_argument("--core", help="path to ukiyo_core.py")
    a = ap.parse_args(argv)
    core, core_path = load_core(a.core)
    try:
        old = json.loads(INDEX.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = {}
    entries, problems = build(core, old)
    index = {"schema": SCHEMA, "updated": max((e["updated"] for e in entries), default=""),
             "scripts": sorted(entries, key=lambda e: e["name"].lower())}
    if a.play:
        problems += play(core_path)
    text = json.dumps(index, indent=1, ensure_ascii=False) + "\n"
    if a.check:
        if old != index:
            print("PROBLEM: index.json is out of date: run  python tools/build_index.py  and commit the result")
            if GITHUB:
                print("::error file=index.json::out of date: run python tools/build_index.py and commit it")
            problems += 1
        print(f"{len(entries)} scripts, {problems} problem(s)")
        return 1 if problems else 0
    if problems:
        print(f"{problems} script(s) left out of the list because of the problems above")
    INDEX.write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote index.json: {len(entries)} scripts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
