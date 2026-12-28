#!/usr/bin/env python3
"""Write RunPod-style SSH environment files with shell-safe quoting.

Docker/RunPod injects env vars into PID 1, but SSH sessions do not inherit
them. Login and interactive shells source /etc/rp_environment. Non-interactive
`ssh host command` gets the same values from PAM /etc/environment.
"""

from __future__ import annotations

import os
import re
import shlex
import sys
from pathlib import Path

_NAME = re.compile(r"^[A-Z_][A-Z0-9_]*$")
_SKIP = {
    "PUBLIC_KEY",
    "PWD",
    "OLDPWD",
    "SHLVL",
    "_",
    "PPID",
    "BASH_ENV",
    "ENV",
    "HOME",
    "HOSTNAME",
    "TERM",
    "SSH_CLIENT",
    "SSH_CONNECTION",
    "SSH_TTY",
}
_MANAGED_MARK = "# autodub-managed"


def collect_exports(environ: dict[str, str] | None = None) -> list[tuple[str, str]]:
    source = environ if environ is not None else dict(os.environ)
    pairs: list[tuple[str, str]] = []
    for name, value in sorted(source.items()):
        if name in _SKIP or not _NAME.match(name):
            continue
        pairs.append((name, value))
    return pairs


def _shell_default_export(name: str, value: str) -> str:
    """Set NAME only when it is unset, so per-command overrides survive sourcing."""
    return f'[ -n "${{{name}+x}}" ] || export {name}={shlex.quote(value)}'


def write_rp_environment(path: Path, pairs: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [_shell_default_export(name, value) for name, value in pairs]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    path.chmod(0o600)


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


def _is_multiline(value: str) -> bool:
    return "\n" in value or "\r" in value


def rewrite_etc_environment(path: Path, pairs: list[tuple[str, str]]) -> None:
    existing = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    kept: list[str] = []
    skip_managed = False
    exported = {name for name, _ in pairs}
    for line in existing:
        if line.strip() == _MANAGED_MARK:
            skip_managed = True
            continue
        if skip_managed:
            continue
        key = line.split("=", 1)[0] if "=" in line else ""
        if key == "BASH_ENV" or key in exported or key in _SKIP:
            continue
        kept.append(line)
    kept.append(_MANAGED_MARK)
    for name, value in pairs:
        if _is_multiline(value):
            continue
        kept.append(f"{name}={pam_quote(value)}")
    path.write_text("\n".join(kept) + "\n", encoding="utf-8")


def _managed_pairs(path: Path) -> list[tuple[str, str]]:
    if not path.exists():
        return []
    pairs: list[tuple[str, str]] = []
    in_managed = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() == _MANAGED_MARK:
            in_managed = True
            continue
        if not in_managed or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
            value = value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        pairs.append((key, value))
    return pairs


def upsert_etc_environment(path: Path, key: str, value: str) -> None:
    """Update one managed key without dropping the other managed entries."""
    if _is_multiline(value) or key in _SKIP or key == "BASH_ENV":
        return
    pairs = [(name, current) for name, current in _managed_pairs(path) if name != key]
    pairs.append((key, value))
    rewrite_etc_environment(path, pairs)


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
    # pam_env reads /etc/environment for every SSH session, including commands.
    # Do not set BASH_ENV: that would re-apply the snapshot in every child bash
    # and clobber per-invocation overrides.
    if etc_environment.parent.exists():
        rewrite_etc_environment(etc_environment, pairs)
    print(f"EXPORTED {len(pairs)} vars to {rp_environment}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
