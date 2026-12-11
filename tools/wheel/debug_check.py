"""A wheel and the debug data kept beside it (tools/build_wheel.sh), checked as a pair:

    python tools/wheel/debug_check.py WHEEL DEBUG-FOLDER LLVM-PREFIX SOURCE-FOLDER

- The extension in the wheel and the debug data are one build: the same UUID (macOS) or build ID (Linux).
- The debug data reads an address back to its source line: the entry point's address names bindings/Module.cpp.
- The extension holds no path of the machine that built it: neither the source folder's nor the home folder's.
"""
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

wheel, debug, llvm, source = (Path(argument) for argument in sys.argv[1:5])
ENTRY = 'PyInit__native'
PATH_BYTES = {bytes([c]) for c in b'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-/~+'}


def tool(name, *arguments):
    return subprocess.run([str(llvm / 'bin' / name), *map(str, arguments)], capture_output=True, text=True,
                          check=True).stdout


def identifier(file):
    """The UUID of a Mach-O file, or the build ID of an ELF file."""
    if sys.platform == 'darwin':
        found = re.search(r'UUID: ([0-9A-Fa-f-]+)', tool('llvm-dwarfdump', '--uuid', file))
    else:
        found = re.search(r'Build ID: ([0-9a-f]+)', tool('llvm-readelf', '--notes', file))
    assert found, f'{file} has no identifier'
    return found.group(1).lower()


with tempfile.TemporaryDirectory() as folder:
    with zipfile.ZipFile(wheel) as archive:
        member = next(name for name in archive.namelist() if re.fullmatch(r'marble_quantum/_native[^/]*\.so', name))
        extension = Path(archive.extract(member, folder))
    if sys.platform == 'darwin':
        data = debug / f'{extension.name}.dSYM' / 'Contents' / 'Resources' / 'DWARF' / extension.name
    else:
        data = debug / f'{extension.name}.debug'
    assert data.is_file(), f'no debug data at {data}'
    assert identifier(extension) == identifier(data), (identifier(extension), identifier(data))

    symbols = tool('llvm-nm', '--defined-only', data).splitlines()
    address = next(line.split()[0] for line in symbols if line.split()[-1].lstrip('_') == ENTRY)
    line = tool('llvm-symbolizer', f'--obj={data}', f'0x{address}')
    assert 'bindings/Module.cpp' in line, line

    held = extension.read_bytes()
    for place in (source.resolve(), Path.home()):
        # a path that starts with the folder: not one that holds its name inside, as .../nanobind/src/ holds /src
        found = [m.start() for m in re.finditer(re.escape(str(place).encode() + b'/'), held)
                 if m.start() == 0 or held[m.start() - 1:m.start()] not in PATH_BYTES]
        shown = [held[max(0, at - 40):at + 80].decode('latin-1') for at in found[:3]]
        assert not found, f'the extension holds {len(found)} paths under {place}: {shown}'
print(f'debug_check: ok ({identifier(data)}; {ENTRY} is at {line.splitlines()[1].strip()})')
