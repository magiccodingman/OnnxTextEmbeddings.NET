#!/usr/bin/env python3
"""Build exact companion PR commits into unique local NuGet packages; never publish them."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ALLOWED_REPOSITORIES = {"magiccodingman/ModelArtifacts.NET", "magiccodingman/OnnxModelRuntime.NET"}


def run(*arguments: str, cwd: Path | None = None, capture: bool = False) -> str:
    result = subprocess.run(arguments, cwd=cwd, check=True, text=True, capture_output=capture)
    return result.stdout.strip() if capture else ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dotnet", default="dotnet", help=".NET 10 SDK executable")
    parser.add_argument("--existing-root", type=Path, help="Use clean adjacent checkouts already at the exact manifest SHAs")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "eng/review-stack.json").read_text())
    output = ROOT / ".artifacts/review-dependencies"
    feed = output / "feed"
    feed.mkdir(parents=True, exist_ok=True)
    props = ET.Element("Project")
    properties = ET.SubElement(props, "PropertyGroup")
    provenance = []
    for item in manifest["dependencies"]:
        repository, commit, release = item["repository"], item["commit"], item["releaseVersion"]
        if repository not in ALLOWED_REPOSITORIES or not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("Review dependencies require an allowed repository and full commit SHA")
        if not re.fullmatch(r"\d+\.\d+\.\d+", release):
            raise ValueError("Invalid dependency release version")
        name = repository.split("/")[1]
        source = (args.existing_root.resolve() / name) if args.existing_root else output / "sources" / name
        if args.existing_root:
            if run("git", "rev-parse", "HEAD", cwd=source, capture=True) != commit:
                raise ValueError(f"{source} is not at the pinned commit {commit}")
        else:
            if not source.exists():
                source.mkdir(parents=True)
                run("git", "init", str(source))
                run("git", "remote", "add", "origin", f"https://github.com/{repository}.git", cwd=source)
            origin = run("git", "remote", "get-url", "origin", cwd=source, capture=True)
            if origin != f"https://github.com/{repository}.git":
                raise ValueError(f"Unexpected repository at {source}")
            if run("git", "status", "--porcelain", cwd=source, capture=True):
                raise ValueError(f"Refusing to replace modified checkout {source}")
            run("git", "fetch", "--depth", "1", "origin", commit, cwd=source)
            run("git", "checkout", "--detach", commit, cwd=source)
        if run("git", "status", "--porcelain", cwd=source, capture=True):
            raise ValueError(f"Review dependency must be clean: {source}")
        # Unique versions prevent a cached/public package with the intended release number from masking this code.
        version = f"{release}-review.{commit[:12]}"
        project = source / item["project"]
        run(args.dotnet, "pack", str(project), "--configuration", "Release", "--output", str(feed),
            f"-p:Version={version}", "-p:ContinuousIntegrationBuild=true", "-m:1",
            "-p:BuildInParallel=false", "-p:UseSharedCompilation=false", "-nodeReuse:false", cwd=source)
        package = feed / f"{item['package']}.{version}.nupkg"
        if not package.is_file():
            raise RuntimeError(f"Expected package was not produced: {package}")
        ET.SubElement(properties, item["versionProperty"]).text = version
        provenance.append({"repository": repository, "commit": commit, "version": version,
                           "package": package.name, "sha256": hashlib.sha256(package.read_bytes()).hexdigest()})
    ET.indent(props)
    ET.ElementTree(props).write(output / "Versions.props", encoding="utf-8", xml_declaration=True)
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print("Prepared pinned review packages. Build/test with -p:UseReviewStackPackages=true.")


if __name__ == "__main__":
    main()
