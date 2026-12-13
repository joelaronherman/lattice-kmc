r"""
Runs the long validations (each in its own process) and summarizes; several minutes in all.

	check_oracle.py				the brute-force multiple-occupancy oracle (tests/kmc_oracle.py) against exact master
								equations and known physics
	check_occupancy_engine.py	the occupancy engines (Python and numba): stencils, degree check, the oracle's checks
	check_4d.py					4-dimensional lattices: every binary algorithm vs the master equation, occupancy bookkeeping

Usage: python validation/run_all.py [name ...]
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CHECKS = ['check_oracle.py', 'check_occupancy_engine.py', 'check_4d.py']

if __name__ == '__main__':
	names = sys.argv[1:] or CHECKS
	failed = []
	for name in names:
		t0 = time.time()
		r = subprocess.run([sys.executable, os.path.join(HERE, name)], cwd=HERE)
		print(f'== {name}: {"ok" if r.returncode == 0 else "FAILED"} ({time.time() - t0:.0f} s)\n', flush=True)
		if r.returncode:
			failed.append(name)
	print('ALL PASS' if not failed else 'FAILED: ' + ', '.join(failed))
	sys.exit(1 if failed else 0)
