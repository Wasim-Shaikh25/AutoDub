#!/usr/bin/env python3
"""Write RunPod-style SSH environment files with shell-safe quoting.

Docker/RunPod injects env vars into PID 1, but SSH sessions do not inherit
them. Official RunPod images write /etc/rp_environment and source it from
login profiles. Non-interactive `ssh host command` also needs BASH_ENV.
"""

from __future__ import annotations

import os
import re
import shlex
import sys
from pathlib import Path

_NAME = re.compile(r"^[A-Z_][A-Z0-9_]*$")
_SKIP = {"PUBLIC_KEY"}


def collect_exports(environ: dict[str, str] | None = None) -> list[tuple[str, str]]:
    source = environ if environ is not None else dict(os.environ)
    pairs: list[tuple[str, str]] = []
    for name, value in sorted(source.items()):
        if name in _SKIP or not _NAME.match(name):
            continue
        pairs.append((name, value))
    return pairs


def write_rp_environment(path: Path, pairs: list[tuple[str, str]]) -> None:
    lines = [f"export {name}={shlex.quote(value)}" for name, value in pairs]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    path.chmod(0o644)


def ensure_sourced(path: Path, rp_environment: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    needle = f"source {rp_environment}"
    alt = f". {rp_environment}"
    if needle in existing or alt in existing:
        return
    snippet = (
        f"\n# AutoDub / RunPod: inherit container env in SSH sessions\n"
        f"if [ -f {rp_environment} ]; then . {rp_environment}; fi\n"
    )
    path.write_text(existing + snippet, encoding="utf-8")


def pam_quote(value: str) -> str:
    if value == "" or re.search(r'[\s#"\'\\$`]', value):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return value


def upsert_etc_environment(path: Path, key: str, value: str) -> None:
    lines: list[str] = []
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
    prefix = f"{key}="
    replaced = False
    out: list[str] = []
    rendered = f"{key}={pam_quote(value)}"
    for line in lines:
        if line.startswith(prefix):
            out.append(rendered)
            replaced = True
        else:
            out.append(line)
    if not replaced:
        out.append(rendered)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    rp_environment = Path(argv[1] if len(argv) > 1 else "/etc/rp_environment")
    bashrc = Path(argv[2] if len(argv) > 2 else "/root/.bashrc")
    profile = Path(argv[3] if len(argv) > 3 else "/etc/profile")
    profile_d = Path(argv[4] if len(argv) > 4 else "/etc/profile.d/autodub-rp-environment.sh")
    etc_environment = Path(argv[5] if len(argv) > 5 else "/etc/environment")

    pairs = collect_exports()
    write_rp_environment(rp_environment, pairs)
    ensure_sourced(bashrc, rp_environment)
    ensure_sourced(profile, rp_environment)
    ensure_sourced(profile_d, rp_environment)
    # Non-interactive `ssh host command` runs bash -c and skips profile/bashrc.
    # pam_env reads /etc/environment for every SSH session, including commands.
    if etc_environment.parent.exists():
        for name, value in pairs:
            upsert_etc_environment(etc_environment, name, value)
        upsert_etc_environment(etc_environment, "BASH_ENV", str(rp_environment))
    print(f"EXPORTED {len(pairs)} vars to {rp_environment}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
