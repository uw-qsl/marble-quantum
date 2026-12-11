"""Determinism: the printed expansion and the typed core term are byte-identical across runs and
PYTHONHASHSEED values."""
import os
import subprocess
import sys

from helpers import CORPUS, ROOT

SCRIPT = r'''
import sys
sys.path.insert(0, sys.argv[1])
import marble_quantum as marble
from marble_quantum.syntax import core_text, printer
from marble_quantum.types.program import matrix_type_text
for pid in [f"L{k:02d}" for k in range(1, 42)] + [f"W{k:02d}" for k in range(1, 12)]:
    path = f"{sys.argv[2]}/{pid}.mb"
    sys.stdout.write(printer.program(marble.expand_file(path).program))
    prog = marble.check_file(path)
    sys.stdout.write(matrix_type_text(prog.result_type) + " | " + prog.domain().describe() + "\n")
    sys.stdout.write(core_text.text(prog.result) + "\n")
'''


def test_expansion_is_byte_identical_across_hash_seeds():
    outputs = []
    for seed in ('0', '1', '4242'):
        env = {**os.environ, 'PYTHONHASHSEED': seed}
        res = subprocess.run([sys.executable, '-c', SCRIPT, str(ROOT), str(CORPUS)], env=env, capture_output=True)
        assert res.returncode == 0, res.stderr.decode()
        outputs.append(res.stdout)
    assert outputs[0] == outputs[1] == outputs[2]
    assert len(outputs[0]) > 1000
