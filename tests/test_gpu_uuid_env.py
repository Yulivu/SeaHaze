from __future__ import annotations

import os
import subprocess
import sys


def test_gpu_uuid_can_be_overridden_for_new_machine():
    env = {**os.environ, "ACL_GPU1_UUID": "GPU-test-new-machine"}
    code = (
        "from scripts import s16_attention as s16, s17_target_interventions as s17;"
        "print(s16.GPU1_UUID, s17.EXPECTED_GPU1)"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.stdout.strip() == "GPU-test-new-machine GPU-test-new-machine"
