"""The bytes this process holds from malloc: the C and C++ code's heap (and Python's larger objects), read from the C
library. macOS: malloc_zone_statistics over every zone, its size_in_use. Linux (glibc 2.33 or later): mallinfo2 over
every arena, the bytes in use in its chunks and in its mapped blocks (uordblks + hblkhd)."""
from __future__ import annotations

import ctypes
import ctypes.util
import sys


class _MallocStatistics(ctypes.Structure):  # malloc/malloc.h: malloc_statistics_t
    _fields_ = [('blocks_in_use', ctypes.c_uint), ('size_in_use', ctypes.c_size_t),
                ('max_size_in_use', ctypes.c_size_t), ('size_allocated', ctypes.c_size_t)]


class _MallInfo2(ctypes.Structure):  # malloc.h: struct mallinfo2
    _fields_ = [(name, ctypes.c_size_t) for name in ('arena', 'ordblks', 'smblks', 'hblks', 'hblkhd', 'usmblks',
                                                     'fsmblks', 'uordblks', 'fordblks', 'keepcost')]


def _reader():
    libc = ctypes.CDLL(ctypes.util.find_library('c'))
    if sys.platform == 'darwin':
        libc.malloc_zone_statistics.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MallocStatistics)]
        libc.malloc_zone_statistics.restype = None

        def read() -> int:
            statistics = _MallocStatistics()
            libc.malloc_zone_statistics(None, ctypes.byref(statistics))  # None: every zone
            return statistics.size_in_use
        return read
    libc.mallinfo2.restype = _MallInfo2  # glibc 2.33 or later: an AttributeError names the missing function

    def read() -> int:
        info = libc.mallinfo2()
        return info.uordblks + info.hblkhd
    return read


in_use = _reader()
