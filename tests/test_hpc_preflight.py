from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "hpc_preflight.sh"


def test_hpc_preflight_records_required_read_only_state():
    text = SCRIPT.read_text(encoding="ascii")

    required_fragments = (
        "df -h .",
        "module --default avail",
        "command -v sbatch",
        "sinfo -p gpu-2c-l4-1g",
        "squeue -u",
        "sacct -u",
        "conda --version",
        "python --version",
    )
    for fragment in required_fragments:
        assert fragment in text


def test_hpc_preflight_has_valid_bash_syntax_when_bash_is_available():
    bash = shutil.which("bash")
    if bash is None:
        return

    probe = subprocess.run(
        [bash, "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        return

    result = subprocess.run(
        [bash, "-n", str(SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
