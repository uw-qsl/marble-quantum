"""Write programs/transforms-bases/base.json from the tree this runs on: run it once on the BASE tree (the commit
before the construction headers were rewritten in the vocabulary's verbs), then the tests compare every later tree to it.

    MARBLE_NATIVE=<the base build's native module> python tests/capture_transforms_bases.py
"""
import json
import pathlib

import transforms_bases_cases

if __name__ == '__main__':
    target = pathlib.Path(__file__).parent / 'programs' / 'transforms-bases' / 'base.json'
    target.write_text(json.dumps(transforms_bases_cases.snapshot(), indent=0, sort_keys=True) + '\n')
    print(f'{target}: {len(json.loads(target.read_text()))} programs')
