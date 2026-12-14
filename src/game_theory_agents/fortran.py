"""The original Fortran strategies of Axelrod's second tournament.

Source: third_party/TourExec (git submodule, Axelrod's published code), compiled by
`make fortran` and called through the axelrod_fortran wrapper.
"""

import ctypes.util
import multiprocessing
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

    return axelrod_fortran


def original_players() -> list[axl.Player]:
    axlf = load_fortran()
    return [axlf.Player(name) for name in axlf.second_tournament_strategies]


def original_rank(name: str) -> int | None:
    return load_fortran().characteristics.get(name, {}).get("original_rank")
