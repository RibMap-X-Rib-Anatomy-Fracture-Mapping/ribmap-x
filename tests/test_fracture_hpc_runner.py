"""Exercise the Slurm launcher's Python selection without a GPU or network."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def shell_stub(path: Path, script: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n" + script, encoding="utf-8"
    )
    path.chmod(0o755)


@pytest.mark.parametrize("installed", [True, False])
@pytest.mark.parametrize(
    "mode,projected_exists",
    [("prepare", False), ("prepare-drr", False), ("full-f1", False), ("full-f1", True)],
)
def test_prepare_runner_selects_complete_environment(
    tmp_path: Path, installed: bool, mode: str, projected_exists: bool
) -> None:
    git_bash = Path("C:/Program Files/Git/bin/bash.exe")
    bash = (
        str(git_bash)
        if os.name == "nt" and git_bash.is_file()
        else shutil.which("bash")
    )
    if not bash or (os.name == "nt" and not git_bash.is_file()):
        pytest.skip("Requires Bash")

    repo = tmp_path / "ribmap-x-frac"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True)
    shutil.copyfile(
        ROOT / "scripts/run_hpc_fracture.sh", scripts / "run_hpc_fracture.sh"
    )
    (scripts / "train_fracture.py").touch()
    (repo / "requirements_frac03.txt").touch()

    files = tmp_path / "data" / "fracture"
    for item in (
        files / "frac02_raw" / "RibFrac1-image.nii.gz",
        tmp_path / "data" / "drr_pa_v1" / "drr_manifest.json",
    ):
        item.parent.mkdir(parents=True, exist_ok=True)
        item.touch()
    (tmp_path / "data" / "drr_pa_v1" / "images").mkdir()
    (tmp_path / "data" / "drr_pa_v1" / "masks").mkdir()
    projected = files / "releases" / "drr_projected" / "detector_projected.json"
    if projected_exists:
        projected.parent.mkdir(parents=True)
        projected.touch()

    commands = tmp_path / "bin"
    bad_python = commands / "incomplete-python"
    shell_stub(bad_python, "exit 1\n")
    template = commands / "managed-template"
    shell_stub(
        template,
        """
if [[ "$1" == "-m" ]]; then
  printf '%s\n' "$*" >> "$FRAC_TEST_LOG"
  if [[ "$*" == "-m pip --version" ]]; then exit 1; fi
  if [[ "$*" == *requirements_frac03.txt ]]; then touch "$FRAC_TEST_READY"; fi
elif [[ "$1" == "-" ]]; then
  test -f "$FRAC_TEST_READY"
else
  printf 'run %s\n' "$*" >> "$FRAC_TEST_LOG"
  if [[ "$1" == scripts/generate_fracture_drr.py ]]; then
    output="${!#}"
    mkdir -p "$output"
    touch "$output/detector_projected.json"
  fi
fi
""",
    )
    bootstrap = commands / "bootstrap-python"
    shell_stub(
        bootstrap,
        """
if [[ "$1" == "-c" ]]; then exit 0; fi
[[ "$1" == "-m" && "$2" == venv ]]
mkdir -p "$3/bin"
cp "$FRAC_TEST_TEMPLATE" "$3/bin/python"
chmod +x "$3/bin/python"
""",
    )
    shell_stub(commands / "flock", "test \"$*\" = '-x 9'\n")
    shell_stub(
        commands / "sbatch",
        """
[[ -d logs && "$1" == scripts/run_hpc_fracture.sh ]]
printf 'submit %s\n' "$PYTHON_BIN" >> "$FRAC_TEST_LOG"
exec env SLURM_JOB_ID=42 SLURM_SUBMIT_DIR="$PWD" bash "$1"
""",
    )
    ready = tmp_path / "environment-ready"
    managed = tmp_path / "envs" / "frac03" / "bin" / "python"
    if installed:
        managed.parent.mkdir(parents=True)
        shutil.copyfile(template, managed)
        managed.chmod(0o755)
        ready.touch()
    log = tmp_path / "events"
    defaults = {
        "SLURM_JOB_ID",
        "SLURM_SUBMIT_DIR",
        "CONDITION",
        "FRAC_DATA",
        "XRAYDAR_RELEASE",
        "XRAYDAR_ROOT",
        "DRR_ROOT",
        "DRR_RELEASE",
        "PROJECTED_DRR",
        "PROJECTED_RELEASE_DIR",
        "RIBFRAC_ROOT",
    }
    env = {key: value for key, value in os.environ.items() if key not in defaults}
    env.update(
        PATH=str(commands) + os.pathsep + env["PATH"],
        MODE=mode,
        PYTHON_BIN=bad_python.as_posix(),
        FRAC03_BOOTSTRAP_PYTHON=bootstrap.as_posix(),
        FRAC_TEST_TEMPLATE=template.as_posix(),
        FRAC_TEST_READY=ready.as_posix(),
        FRAC_TEST_LOG=log.as_posix(),
    )
    completed = subprocess.run(
        [bash, "scripts/run_hpc_fracture.sh"],
        cwd=repo,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    events = log.read_text(encoding="utf-8").splitlines()
    assert sum(line.startswith("submit ") for line in events) == 1
    assert any(
        line.startswith("submit ") and line.endswith("envs/frac03/bin/python")
        for line in events
    )
    if mode == "prepare":
        assert events[-1].startswith("run scripts/finalize_fracture_release.py ")
        assert events[-1].endswith("releases/xraydar_v1.json")
    elif mode == "prepare-drr":
        assert events[-1].startswith("run scripts/generate_fracture_drr.py --raw-root ")
        assert "--projected-labels --threshold-mm 0" in events[-1]
        assert events[-1].endswith("releases/drr_projected")
    else:
        assert projected.is_file()
        assert events[-1].startswith(
            "run scripts/train_fracture.py --device cuda --condition F1 "
        )
        assert "--stage-xraydar" in events[-1]
        assert events[-1].endswith("detector_projected.json --projected-drr")
        builds = [
            i
            for i, line in enumerate(events)
            if line.startswith("run scripts/generate_fracture_drr.py ")
        ]
        assert len(builds) == (0 if projected_exists else 1)
        if builds:
            assert builds[0] < len(events) - 1
            assert "--fetch-ribfrac --s1-manifest" in events[builds[0]]
    assert sum(
        line.startswith("-m pip --require-virtualenv install") for line in events
    ) == (0 if installed else 2)
    assert ("-m ensurepip --upgrade" in events) == (not installed)
