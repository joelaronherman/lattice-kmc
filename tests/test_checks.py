r"""
Runs each check script of tests/ in its own process (numba compiles per process, and the scripts set module-level
state), and fails with the end of its output if it reports a failure.
"""
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CHECKS = ['check_api.py', 'check_params.py', 'check_switching.py', 'check_binary_rejection.py',
          'check_acceptance_sample.py']

@pytest.mark.parametrize('script', CHECKS)
def test_check(script):
    r = subprocess.run([sys.executable, os.path.join(HERE, script)], capture_output=True, text=True, cwd=HERE)
    assert r.returncode == 0, f'{script} failed:\n{r.stdout[-6000:]}\n{r.stderr[-6000:]}'
