"""The extension marble_quantum._native imports with the front end, from one distribution."""
import importlib

import marble_quantum as marble
import marble_quantum._native as native


def test_both_submodules_have_a_version():
    assert native.math.version().startswith('0.1.0 (FLINT 3.')
    assert native.compiler.version().startswith('0.1.0 (MLIR 23.')


def test_submodules_import_as_modules():
    assert importlib.import_module('marble_quantum._native.math') is native.math
    assert importlib.import_module('marble_quantum._native.compiler') is native.compiler


def test_front_end_and_extension_are_one_package():
    assert marble.__name__ == native.__name__.split('.')[0]
