"""Check the published patches against pinned llama.cpp trees using a temporary Git index."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile

STUDIO = "ca717f3052fc52acb9c0849df901ced6dab34150"
EXPERIMENTS = "56354d960f6da37d0de1d52f3cc5254b24298423"
PATCHES = Path(__file__).resolve().parent / "patches"
PROFILES = {
    "studio": (STUDIO, ["studio"]),
    "projection": (EXPERIMENTS, ["soft-accept", "cvec-project"]),
    "arc": (EXPERIMENTS, ["arc-qwen4-combo"]),
}


def check(source, profile):
    revision, patches = PROFILES[profile]
    with tempfile.TemporaryDirectory() as tmp:
        objects = subprocess.check_output(
            ["git", "rev-parse", "--path-format=absolute", "--git-path", "objects"],
            cwd=source, text=True,
        ).strip()
        env = dict(
            os.environ,
            GIT_INDEX_FILE=str(Path(tmp) / "index"),
            GIT_OBJECT_DIRECTORY=tmp,
            GIT_ALTERNATE_OBJECT_DIRECTORIES=objects,
        )

        def git(*args):
            subprocess.run(["git", *args], cwd=source, env=env, check=True)

        git("read-tree", revision)
        for name in patches:
            git("apply", "--cached", str(PATCHES / (name + ".patch")))
        print(profile, revision, "OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local llama.cpp Git checkout")
    parser.add_argument("--profile", choices=PROFILES)
    args = parser.parse_args()
    for profile in ([args.profile] if args.profile else PROFILES):
        check(args.source, profile)
