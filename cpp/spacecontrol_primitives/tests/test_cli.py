#!/usr/bin/env python3
"""Smoke tests for scpr_demo argument handling and CPU output files."""

from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
EXE = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "scpr_demo.exe"


def run(*args):
    return subprocess.run(
        [str(EXE), *map(str, args)],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def require(condition, message, result=None):
    if condition:
        return
    if result is not None:
        message += f"\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    raise AssertionError(message)


def main():
    result = run("--help")
    require(result.returncode == 0 and "Usage:" in result.stdout, "--help failed", result)

    for args, fragment in [
        (("--res", "0"), "--res must be positive"),
        (("--sq-res", "1"), "--sq-res must be at least 2"),
        (("--gpu", "not-a-number"), "expects an integer"),
        (("--unknown",), "unknown option"),
    ]:
        result = run(*args)
        require(result.returncode != 0 and fragment in result.stderr, f"invalid args accepted: {args}", result)

    with tempfile.TemporaryDirectory(prefix="scpr_cli_") as temporary:
        temp = Path(temporary)
        output = temp / "output"
        result = run(
            "templates/plane.csv",
            output,
            "--cpu",
            "--res",
            "8",
            "--sq-res",
            "4",
        )
        require(result.returncode == 0, "valid CPU demo failed", result)
        expected = {
            "spatial_control_mesh.ply",
            "spatial_control_mesh.obj",
            "spatial_control_voxlized.ply",
            "spatial_control_grid.u8",
            "spatial_control_meta.txt",
            "preview.ppm",
        }
        require(expected.issubset({p.name for p in output.iterdir()}), "missing demo outputs")
        require((output / "spatial_control_grid.u8").stat().st_size == 8**3, "wrong raw grid size")
        require((output / "preview.ppm").read_bytes().startswith(b"P6\n"), "invalid preview header")

        malformed = temp / "malformed.csv"
        malformed.write_text("0,1,2\n", encoding="utf-8")
        result = run(malformed, temp / "bad", "--cpu", "--res", "4", "--sq-res", "4")
        require(result.returncode != 0 and "expected id" in result.stderr, "malformed CSV accepted", result)

        not_a_directory = temp / "file"
        not_a_directory.write_text("not a directory", encoding="utf-8")
        result = run("templates/plane.csv", not_a_directory, "--cpu", "--res", "4", "--sq-res", "4")
        require(result.returncode != 0, "file used as output directory was accepted", result)

    print("CLI TESTS PASSED")


if __name__ == "__main__":
    main()
