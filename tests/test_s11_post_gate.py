import os
import subprocess
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
SCRIPT = CODE / "scripts" / "run_s11_u_post_gate.sh"


def setup_commands(tmp_path):
    commands = tmp_path / "commands"
    commands.mkdir()
    ps = commands / "ps"
    ps.write_text('#!/bin/bash\nif [[ -e "$PS_SEEN" ]]; then exit 1; fi\n: > "$PS_SEEN"\necho fixed-start\n')
    ps.chmod(0o755)
    python = commands / "python"
    python.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$CALLS"\n')
    python.chmod(0o755)
    return {**os.environ, "PATH": f"{commands}:{os.environ['PATH']}",
            "PS_SEEN": str(tmp_path / "ps_seen"), "CALLS": str(tmp_path / "calls")}


def run(tmp_path, markers):
    env = setup_commands(tmp_path)
    log = tmp_path / "u.log"
    log.write_text(markers)
    output = tmp_path / "analysis"
    result = subprocess.run(["bash", str(SCRIPT), str(CODE), str(tmp_path / "run"),
                             str(tmp_path / "questions"), str(tmp_path / "summary"),
                             "12345", str(log), str(output)], capture_output=True, text=True, env=env, check=False)
    return result, tmp_path / "calls"


def test_post_gate_requires_both_finish_markers(tmp_path):
    result, calls = run(tmp_path, "[s10] finished\n")
    assert result.returncode != 0
    assert "wrapper completion marker missing" in result.stderr
    assert not calls.exists()


def test_post_gate_runs_validator_before_analysis(tmp_path):
    markers = "[s10] finished\n[s11-u] scoring finished; independent post-run checks still required\n"
    result, calls = run(tmp_path, markers)
    assert result.returncode == 0, result.stderr
    actions = calls.read_text().splitlines()
    assert len(actions) == 2
    assert actions[0].startswith("-m scripts.s11_rules_gate ")
    assert actions[1].startswith("scripts/s10_analyze_u.py ")
