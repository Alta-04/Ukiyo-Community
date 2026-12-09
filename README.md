# Ukiyo community scripts

Game scripts for [Project Ukiyo](https://github.com/Alta-04/project-ukiyo), the webcam full-body game controller,
shared by players. The Ukiyo app's **Community** page lists every script here and installs one in a click.

> **Read this first. Nobody checks these scripts.** Players upload them and a robot adds them automatically.
> Scripts are programs made by other people and can contain malicious code. Review them yourself or with an AI
> before you install one (Ukiyo shows the code and points out anything worth a look). Use at your own risk.
> Online games with anti-cheat may flag virtual input. Everything here is provided as is, with no warranty.

## Why Ukiyo

[Project Ukiyo](https://github.com/Alta-04/project-ukiyo) turns your whole body and your hands into game input
using just a webcam. Download it free from its
[Releases page](https://github.com/Alta-04/project-ukiyo/releases).

- **A virtual Xbox controller, not just keys.** Analogue sticks and triggers follow how far you lean or turn, so
  movement and camera feel smooth and natural, and controller-only games work. Keyboard and mouse too.
- **Body and hands together**, including hand poses you record yourself.
- **One short script per game**, so this list can grow to any game players write one for, with an AI's help if
  they like (Ukiyo's AI kit).
- **Built into the app.** Ukiyo's **Community** page shows this list: install a script in one click, get updates,
  share your own from its game card, and report one that's wrong. Every download is checked against this list's
  checksum before it's saved.
- **Credit to authors.** Each script is listed under the GitHub name that shared it.

## How this list works

There's no one reviewing or approving anything: the list runs itself. The maintainer only looks in occasionally
(sometimes months apart), so for anything wrong with a script, use **Report**: three reports hide it without
anyone's help.

- **Sharing**: a player opens the *Share a game script* form (Ukiyo fills it in for you, see below). A robot
  tries the script on made-up moves, files it under the player's GitHub name in `scripts/<github name>/`, and
  adds it to `index.json`. It's on the Community page a few minutes later.
- **Reporting**: anyone can report a script with the *Report a script* form (the **Report** button on its
  Community card). Reports from **three different people hide it**: it leaves the list and moves to `hidden/`.
- **Removing your own**: report your own script; your report removes it at once.
- **Repeat problems**: a player with two hidden scripts can't share any more.

The robot is `tools/robot.py`, run by the workflows in `.github/workflows/`.

## Share a script

**From Ukiyo (easiest):** on the game's card, **More**, **Share with the community**, **Copy and open GitHub**.
In the form that opens, click in **The script**, press **Ctrl+V**, tick the boxes and press **Create**. You need a
free GitHub account. The robot answers on that page when your script is on the list, or says what to fix.

**Without Ukiyo:** open a new issue here, choose *Share a game script*, paste your `.py` file and give it a file
name.

**Update it:** share it again with the same file name (or edit your issue). **Remove it:** report it yourself.

Before you share:
1. Make it work: play it in Ukiyo, and run `ukiyo_core.py --check your_game.py`.
2. The docstring's first line is the card's description. List every control and how to calibrate and quit:

   ```python
   """Elden Ring on a virtual Xbox controller: swing to attack, raise both arms to block.

   ...every control: the body move -> what it does...
   """
   __version__ = "1"          # raise it whenever you change the script
   ```

3. The robot refuses a script that isn't a Ukiyo game (it must use `ukiyo_core`), that Python can't read, that
   fails the made-up-moves test, or that is over 60 KB.

### Please share only

- One self-contained script per game, built on `ukiyo_core` (the rules in the AI kit's `PROMPT.md`).
- Only `ukiyo_core` and plain Python modules (`sys`, `pathlib`, `math`, `time`, `random`, `collections`...).
- **No** files, network (other than `output="network"` to the player's own game), programs, `eval`/`exec`, or
  hidden code. Ukiyo shows players every one of these before they install a script, and such scripts get reported.
- Recorded gestures declared with `game.needs_gestures(...)` so players are asked to record them.

## Terms of use

By sharing, installing or using a script from this list, you accept these terms:

- **No checking, no endorsement.** A script being on the list only means the robot's automatic test passed. Nobody
  has reviewed it, and nobody (including Roger E, who set up this list) recommends, checks or vouches for it.
- **Your own risk, no liability.** Scripts are provided as is, without any warranty. To the extent the law allows,
  neither Roger E nor anyone else involved in Project Ukiyo or this list is liable for any harm, loss or damage
  from a script or from using this list (to your PC, your data, your game accounts or anything else).
- **Authors are responsible for their scripts**: that they have the right to share them, and that they are
  honest and harmless.
- **Anything can be removed.** The maintainer may hide or delete any script, issue or comment and block any
  account, at any time, without notice or giving a reason. The list may change or stop at any time.
- **It's looked after occasionally** (sometimes months apart): don't expect replies. Use **Report**.
- **Public.** Shared scripts, the GitHub name that shared them, and reports (with the reporter's GitHub name, in
  `reports.json`) are public and stay in this repository's history. Don't put personal details in scripts,
  issues or reports.
- GitHub's [Terms of Service](https://docs.github.com/site-policy/github-terms/github-terms-of-service) and
  [Acceptable Use Policies](https://docs.github.com/site-policy/acceptable-use-policies/github-acceptable-use-policies)
  apply too. Behave as in Project Ukiyo's
  [Code of Conduct](https://github.com/Alta-04/Project-Ukiyo/blob/main/CODE_OF_CONDUCT.md); report security
  problems as its [SECURITY.md](https://github.com/Alta-04/Project-Ukiyo/blob/main/SECURITY.md) says.

## Licence of the scripts

Each script belongs to its author. Project Ukiyo's licence lets game scripts be under any licence (permission A in
Project Ukiyo's `NOTICE.md`), so authors choose:
- If a script says nothing, by sharing it here its author lets everyone **use, copy, change and share it, for
  free or not**, under the terms of the MIT licence, with the author (the GitHub account that shared it) as the
  copyright holder.
- An author who wants other terms writes them in the script, in a comment at the top (for example
  `# License: CC BY 4.0`). Only licences that let players use and share the script are allowed.

By sharing you confirm (the form's tick boxes) that the script is your own work or you have the right to share
it, that it has no harmful or hidden code, and that it becomes public with your GitHub name.

**Something here is yours and was shared without permission?** Report it (reason: *Copied without permission*),
or use the contact address in Project Ukiyo's
[SECURITY.md](https://github.com/Alta-04/Project-Ukiyo/blob/main/SECURITY.md). GitHub's own copyright process also applies to this repository.

The files of this repository itself (README, `index.json`, `tools/`, the workflows and forms) are under the MIT
licence ([LICENSE](LICENSE)), Copyright (c) 2026 Roger E. `tools/ukiyo_core.py` is part of Project Ukiyo, under its own licence.

## For whoever keeps the list

- `index.json` is what the app reads (schema 1). `tools/build_index.py` writes it from `scripts/`; every entry
  carries the script's sha256, and the app refuses a download that doesn't match. Never edit it by hand.
- The robot needs `tools/ukiyo_core.py`: copy it from a Ukiyo release and update it with each core release.
- The repository owner's own report hides a script at once. Block a GitHub name by adding it to
  `tools/blocked.txt` (one per line).
- Safety, keep it this way: the job that runs a shared script (`check`) has read-only access and no token; the
  job that writes (`publish`) never runs it; issue text is never pasted into a command. Pull requests are
  checked with a read-only token too (`check.yml`); never switch that to `pull_request_target`.
- `.gitattributes` keeps every file byte for byte (the checksums depend on it).

## Not affiliated

Game names, "Xbox" and other names belong to their respective owners. Neither this list nor Project Ukiyo is affiliated with, sponsored or
endorsed by any game maker or by Microsoft. Using scripts in online games may break those games' rules: that's each player's
responsibility. This list holds scripts only: no game artwork, ever.
