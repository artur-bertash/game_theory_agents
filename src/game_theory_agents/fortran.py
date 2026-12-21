"""The original Fortran strategies of Axelrod's second tournament.

Source: third_party/TourExec (git submodule, Axelrod's published code), compiled by
`make fortran` and called through the axelrod_fortran wrapper.
"""

import ctypes.util
import multiprocessing
from ctypes import POINTER, c_int
from functools import cache
from pathlib import Path

import axelrod as axl

LIBRARY = Path(__file__).resolve().parents[2] / "third_party/TourExec/bin/libstrategies.so"


@cache
def load_fortran():
    """Import axelrod_fortran, working around two macOS issues. Call from the main process.

    1. `import axelrod` forces the 'spawn' start method; axelrod_fortran starts a
       multiprocessing manager at import time, which under 'spawn' re-imports
       itself in a loop. We switch to 'fork' before importing it.
    2. On macOS ctypes.util.find_library looks for .dylib, not .so, so we point
       it at the compiled library explicitly.

    On Linux the wrapper asks ldconfig instead, so the library must be registered
    there (see infra/runner/boot.sh).
    """
    if not LIBRARY.exists():
        raise FileNotFoundError(f"{LIBRARY} not found: run `make setup`")
    multiprocessing.set_start_method("fork", force=True)
    original_find = ctypes.util.find_library
    ctypes.util.find_library = lambda name: str(LIBRARY) if name == "strategies" else original_find(name)
    import axelrod_fortran

    _declare_all_six_arguments(axelrod_fortran.Player)
    return axelrod_fortran


def _declare_all_six_arguments(player_class) -> None:
    """Fix axelrod_fortran passing the strategy's own last move (JA) as garbage on arm64.

    The wrapper declares 5 argument types but passes 6 (J, M, K, L, R, JA). ctypes
    passes the undeclared 6th as a variadic argument, which Apple Silicon puts on the
    stack while Fortran reads a register. Every strategy that uses JA then misplays
    on a Mac (k74r vs TFT: 150 instead of 1980's 376 points per game); x86 works.
    """
    original = player_class.original_function

    def setter(self, value):
        original.fset(self, value)
        function = self._Player__original_function
        function.argtypes = (*function.argtypes[:5], POINTER(c_int))

    player_class.original_function = property(original.fget, setter)


def original_players() -> list[axl.Player]:
    axlf = load_fortran()
    return [axlf.Player(name) for name in axlf.second_tournament_strategies]


def original_rank(name: str) -> int | None:
    return load_fortran().characteristics.get(name, {}).get("original_rank")
