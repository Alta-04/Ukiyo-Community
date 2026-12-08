"""The community list's robot. GitHub Actions runs it (.github/workflows/share.yml and report.yml), so the list
looks after itself: nobody has to review or approve anything.

Sharing: a player opens an issue with the "Share a game script" form (Ukiyo's Share button opens it, with the
script copied, ready to paste). The robot files the script as scripts/<their GitHub name>/<file name>.py,
rebuilds index.json, answers and closes the issue. Sharing again with the same file name replaces it.
Reporting: the "Report a script" form. Reports from three different people hide a script (it moves to hidden/
and leaves the list). The script's own author, or the owner of this repository, removes it with one report.
A player with two hidden scripts can't share any more, and nor can anyone listed in tools/blocked.txt.

    python tools/robot.py take EVENT.json FOLDER      read a share issue into FOLDER/script.py (the check job)
    python tools/robot.py share EVENT.json            file it and rebuild index.json (the publish job)
    python tools/robot.py report EVENT.json           count a report, hide the script if it's time

share and report write reply.md (the answer posted on the issue) and, when the list changed, commit.txt (the
commit message). The robot never runs a shared script: only the check job does (ukiyo_core.py --check), and that
job can't write anything. Who shared or reported, and what, is read only from GitHub's own event file.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_index as bi                                    # noqa: E402  (same folder)

REPO = bi.REPO
HIDDEN = REPO / "hidden"
REPORTS = REPO / "reports.json"
BLOCKED = REPO / "tools" / "blocked.txt"
MAX_SHARE = 60 * 1024           # a GitHub issue holds about 64 KB of text
MAX_PER_PLAYER = 30
REPORTS_TO_HIDE = 3
STRIKES = 2                     # hidden scripts before a player can't share any more


# ---- reading the issue -----------------------------------------------------------------------------

def load_event(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sections(body: str) -> dict:
    """An issue form's answers: {"Heading": "text"}. A "### " line inside a ``` code block is part of the code."""
    out, key, fenced = {}, None, False
    for line in (body or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced:
            m = re.match(r"^###\s+(.+?)\s*$", line)
            if m:
                key = m.group(1)
                out[key] = []
                continue
        if key:
            out[key].append(line)
    return {k: "\n".join(v).strip() for k, v in out.items()}


def unfence(text: str) -> str:
    """The code from inside a ```python ... ``` block (the form adds one), or the text as it is."""
    lines = text.split("\n")
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
    code = "\n".join(lines)
    return "" if code.strip() == "_No response_" else code.rstrip() + "\n"


def answer(form: dict, *names) -> str:
    for n in names:
        v = form.get(n, "").strip()
        if v and v != "_No response_":
            return v
    return ""


class Refused(Exception):
    """A reason, in words for the player, not to list a script."""


def read_share(event: dict, core) -> tuple:
    """(login, file name, source) from a share issue, checked without running anything."""
    issue = event["issue"]
    login = issue["user"]["login"]
    if issue["user"].get("type") != "User" or not bi.LOGIN.fullmatch(login):
        raise Refused("only people can share scripts here")
    form = sections(issue.get("body") or "")
    name = answer(form, "File name").strip("`'\" ").lower()
    name = re.sub(r"\.py$", "", name).replace("-", "_").replace(" ", "_")
    if not bi.ID.fullmatch(name):
        raise Refused("the file name must be lowercase letters, digits and _ (starting with a letter), up to 40 "
                      "characters, like `elden_ring`")
    source = unfence(answer(form, "The script"))
    if not source.strip():
        raise Refused("the script box is empty: paste the whole script into it (Ukiyo's Share button copies it)")
    if len(source.encode("utf-8")) > MAX_SHARE:
        raise Refused(f"the script is over {MAX_SHARE // 1024} KB: game scripts are short")
    info = core.script_info(source, f"{name}.py")
    if info["error"]:
        raise Refused(f"Ukiyo can't read it: {info['error']}")
    if not re.search(r"^\s*(from\s+ukiyo_core\s+import|import\s+ukiyo_core)\b", source, re.M):
        raise Refused("that isn't a Ukiyo game script: it never imports `ukiyo_core`")
    return login, name, source


# ---- the list's records --------------------------------------------------------------------------------

def strikes(login: str) -> int:
    folder = HIDDEN / login
    return len(list(folder.glob("*.py"))) if folder.is_dir() else 0


def blocked(login: str) -> bool:
    if not BLOCKED.is_file():
        return False
    names = {l.split("#")[0].strip().lower() for l in BLOCKED.read_text(encoding="utf-8").splitlines()}
    return login.lower() in names


def load_reports() -> dict:
    try:
        data = json.loads(REPORTS.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_reports(data: dict):
    REPORTS.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def rebuild():
    bi.main([])


def write_out(reply: str, commit: str = ""):
    (REPO / "reply.md").write_text(reply.strip() + "\n", encoding="utf-8")
    if commit:
        (REPO / "commit.txt").write_text(commit + "\n", encoding="utf-8")


FOOTER = ("\n\n---\n*I'm the community list's robot. Nobody checks shared scripts: players read them before "
          "installing (Ukiyo shows the code and points out anything worth a look).*")


# ---- the three jobs -------------------------------------------------------------------------------------

def take(event_path, folder) -> int:
    """The check job: put the shared script in FOLDER/script.py for ukiyo_core.py --check to try."""
    core, _ = bi.load_core(None)
    try:
        _, name, source = read_share(load_event(event_path), core)
    except Refused as e:
        print(f"NOT SHARED: {e}")
        return 1
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    (out / "script.py").write_text(source, encoding="utf-8", newline="\n")
    print(f"read {name}.py ({len(source)} characters): trying it on made-up moves next")
    return 0


def share(event_path) -> int:
    core, _ = bi.load_core(None)
    event = load_event(event_path)
    try:
        login, name, source = read_share(event, core)
        if blocked(login) or strikes(login) >= STRIKES:
            raise Refused("you can't share scripts on this list any more (scripts of yours were hidden after "
                          "reports)")
        if (HIDDEN / login / f"{name}.py").exists():
            raise Refused(f"your script `{name}` was hidden after reports, so that name can't be shared again")
        dest = bi.SCRIPTS / login / f"{name}.py"
        mine = list((bi.SCRIPTS / login).glob("*.py")) if (bi.SCRIPTS / login).is_dir() else []
        if not dest.exists() and len(mine) >= MAX_PER_PLAYER:
            raise Refused(f"you already share {MAX_PER_PLAYER} scripts: share a new version under an existing "
                          "name, or remove one first (report it yourself)")
    except Refused as e:
        write_out(f"Sorry, your script isn't on the list: {e}.\n\nFix it and edit this issue (the robot tries "
                  f"again), or open a new one.{FOOTER}")
        print(f"NOT SHARED: {e}")
        return 0
    data = source.encode("utf-8")
    gid = bi.list_id(name, login)
    if dest.is_file() and dest.read_bytes() == data:
        write_out(f"Your script is already on the list exactly like this (id `{gid}`).{FOOTER}")
        return 0
    updating = dest.exists()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    rebuild()
    flags = core.scan_script(source)
    look = ""
    if flags:
        look = ("\n\nBefore installing it, Ukiyo will point these out to players (fine if your game needs them, "
                "but say why in the script's docstring):\n" +
                "\n".join(f"- line {f['line']}: {f['text']}" for f in flags))
    info = core.script_info(source, f"{name}.py")
    write_out(f"Thanks! **{info['name']}** is {'updated' if updating else 'on the list'}, as `{gid}`. It shows on "
              f"Ukiyo's Community page in a few minutes (press *Refresh the list*).\n\n"
              f"- To update it: share it again with the file name `{name}`, or edit this issue.\n"
              f"- To remove it: report it yourself (*Report a script*, id `{gid}`): your own report removes it at "
              f"once.{look}{FOOTER}",
              commit=f"{'Update' if updating else 'Share'} {gid} (shared by {login})")
    print(f"shared {dest.relative_to(REPO).as_posix()}")
    return 0


def report(event_path) -> int:
    event = load_event(event_path)
    issue = event["issue"]
    who = issue["user"]["login"]
    owner = (event.get("repository") or {}).get("owner", {}).get("login", "")
    form = sections(issue.get("body") or "")
    gid = answer(form, "Script ID").strip("`'\" ").lower()
    reason = answer(form, "Reason") or "no reason given"
    try:
        index = json.loads(bi.INDEX.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        index = {}
    entry = next((e for e in index.get("scripts", []) if e.get("id") == gid), None)
    if entry is None:
        write_out(f"There's no script `{gid}` on the list (it may be hidden or removed already). The id is shown "
                  f"on Ukiyo's Community page, and the Report button there fills it in.{FOOTER}")
        return 0
    path = REPO / entry["file"]
    rel = path.relative_to(bi.SCRIPTS)
    author = rel.parts[0] if len(rel.parts) == 2 else ""
    reports = load_reports()
    if author and who.lower() == author.lower():
        path.unlink()
        reports.pop(gid, None)
        save_reports(reports)
        rebuild()
        write_out(f"Done: `{gid}` is off the list, as you asked. You can share it again any time.{FOOTER}",
                  commit=f"Remove {gid} (its author asked)")
        return 0
    by = reports.setdefault(gid, {"by": [], "reasons": []})
    if who.lower() in (b.lower() for b in by["by"]) and who.lower() != owner.lower():
        write_out(f"You've already reported `{gid}`: thanks, it counts once. It's hidden after "
                  f"{REPORTS_TO_HIDE} reports from different people.{FOOTER}")
        return 0
    by["by"].append(who)
    by["reasons"].append(reason[:200])
    if who.lower() == owner.lower() or len(by["by"]) >= REPORTS_TO_HIDE:
        target = HIDDEN / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(target))
        save_reports(reports)
        rebuild()
        write_out(f"Thanks. `{gid}` is now hidden: it's off the list and nobody new can install it. Players who "
                  f"already installed it keep their copy, so if it's harmful, say so in a new issue.{FOOTER}",
                  commit=f"Hide {gid} after reports")
        return 0
    save_reports(reports)
    left = REPORTS_TO_HIDE - len(by["by"])
    write_out(f"Thanks, your report on `{gid}` is counted. It's hidden after {left} more report"
              f"{'s' if left != 1 else ''} from other people.{FOOTER}",
              commit=f"Report on {gid} ({len(by['by'])} of {REPORTS_TO_HIDE})")
    return 0


def main(argv) -> int:
    if len(argv) == 3 and argv[0] == "take":
        return take(argv[1], argv[2])
    if len(argv) == 2 and argv[0] == "share":
        return share(argv[1])
    if len(argv) == 2 and argv[0] == "report":
        return report(argv[1])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
