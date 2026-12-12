"""Regenerate the simulation results of the ECPP paper.

    figure1          Fig. 1, PP and ECPP
    test1            Tables 1 and 2, Fig. 4, response and stability coverage
    test2            Table 3, Fig. 5, preview and response
    test3            Table 4, Fig. 6, settling and speed regulation
    test4            Table 5, Figs. 7-9, representative starts
    supp-gate        Gate parameters, linearization error and heading gate
    supp-curvature   Arc response and curvature changes
    supp-coverage    Stability conditions for Test 1 (S2, S3, S5, S6)
    supp-delay       Sampling period, dead time and lag
    supp-inside-arc  Test 4 starts inside the arc
    all              All of the above

Outputs go to generated_preview/ under --out-root DIR (default: current
directory), or to generated/ with --apply. Use COMMAND -h for options.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

TESTS = ("figure1", "test1", "test2", "test3", "test4")
SUPPLEMENT = ("supp-gate", "supp-curvature", "supp-coverage", "supp-delay", "supp-inside-arc")
COMMANDS = TESTS + SUPPLEMENT + ("all",)


def _run(command: str, remainder: list[str]) -> None:
    if command == "figure1":
        from .figure1 import main as run
    elif command == "test1":
        from .ieee_access import main_test1 as run
    elif command == "test2":
        from .test2_preview import main as run
    elif command == "test3":
        from .test3_phase_plane import main as run
    elif command == "test4":
        from .ieee_access import main_test4 as run
    else:
        from . import supplement

        args = _shared_args(command, remainder)
        root = (args.out_root or Path.cwd()) / ("generated" if args.apply else "generated_preview")
        tables, figures = root / "tables", root / "figures"
        tables.mkdir(parents=True, exist_ok=True)
        figures.mkdir(parents=True, exist_ok=True)
        if command == "supp-coverage":
            from .coverage import generate
            generate(tables)
        else:
            generate = {"supp-gate": supplement.gate_sweep, "supp-curvature": supplement.curvature,
                        "supp-delay": supplement.delay, "supp-inside-arc": supplement.inside_arc}[command]
            generate(tables, figures, args.threads)
        return
    run(remainder)


def _shared_args(command, argv):
    parser = argparse.ArgumentParser(prog=f"ecpp-paper {command}")
    parser.add_argument("--out-root", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 1,
                        help="workers for parallel sweeps")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="ecpp-paper", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", nargs="?", choices=COMMANDS)
    command = parser.parse_args(argv[:1]).command
    if command is None:
        parser.print_help()
    elif command == "all":
        args = _shared_args(command, argv[1:])
        common = ["--out-root", str(args.out_root)] if args.out_root else []
        if args.apply:
            common.append("--apply")
        for name in TESTS + tuple(s for s in SUPPLEMENT if s != "supp-coverage"):
            print(f"\n===== ecpp-paper {name} =====", flush=True)
            start = time.monotonic()
            extra = ["--threads", str(args.threads)] if name == "test3" or name in SUPPLEMENT else []
            _run(name, common + extra)
            print(f"{name} completed in {time.monotonic() - start:.1f} s", flush=True)
    else:
        _run(command, argv[1:])


if __name__ == "__main__":
    main()
