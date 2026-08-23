"""Generate an exact installed dependency closure for a declared runtime surface."""

from __future__ import annotations

import argparse
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def dependency_closure(roots: list[str]) -> list[tuple[str, str]]:
    pending = [canonicalize_name(value) for value in roots]
    visited: set[str] = set()
    resolved: dict[str, tuple[str, str]] = {}
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        try:
            distribution = metadata.distribution(name)
        except metadata.PackageNotFoundError as exc:
            raise RuntimeError(f"Required installed distribution is missing: {name}") from exc
        canonical = canonicalize_name(distribution.metadata["Name"])
        resolved[canonical] = (distribution.metadata["Name"], distribution.version)
        for raw_requirement in distribution.requires or []:
            requirement = Requirement(raw_requirement)
            if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
                continue
            pending.append(canonicalize_name(requirement.name))
    return [resolved[key] for key in sorted(resolved)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    packages = dependency_closure(args.root)
    lines = [
        "# Exact serving dependency closure generated from the verified environment.",
        "# Regenerate intentionally with scripts/lock_environment.py after dependency review.",
        *[f"{name}=={version}" for name, version in packages],
        "",
    ]
    Path(args.output).write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.output}: {len(packages)} distributions")


if __name__ == "__main__":
    main()
