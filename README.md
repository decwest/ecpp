# ECPP: Error-Compensated Pure Pursuit

Simulation code of the paper

> F. Ohnishi and M. Takahashi, "Error-Compensated Pure Pursuit for Transient
> Response Shaping and Convergence from Large Tracking Errors," 2026.

The `ecpp` package implements the PP, DPP, ungated ECPP, and ECPP curvature
laws, a unicycle simulator, and the metrics used in the paper. The gains
use the nominal speed even when the controller slows down. `ecpp-paper`
regenerates the simulation tables and figures in Tests 1–4 and the supplement.
The ROS 2 / Nav2 plugin is in a separate repository,
[nav2_error_compensated_pure_pursuit_controller](https://github.com/decwest/nav2_error_compensated_pure_pursuit_controller).

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/decwest/ecpp.git
cd ecpp
python -m pip install -e .          # or: uv sync
```

Test 3 and `supp-gate` compile a small kernel and need a C++17 compiler,
preferably with OpenMP. On Ubuntu use `sudo apt install g++`. On macOS use
`brew install gcc` and set `CXX` to the installed GNU C++ compiler. Without
OpenMP the sweeps run single-threaded.

## Reproducing the simulation tests

```bash
ecpp-paper all                  # all tests and supplementary simulations
ecpp-paper test3 --threads 8    # use -h for command options
```

Outputs go to `generated_preview/` below the current directory or the directory
specified by `--out-root DIR`. Use `--apply` to write to `generated/`.

| Command | Test or section | Tables and figures | Time (12 threads) |
|---|---|---|---|
| `ecpp-paper figure1` | PP and ECPP overview | Fig. 1 | 1 s |
| `ecpp-paper test1` | Test 1, response and stability coverage | Tables 1, 2, S6.1 and Fig. 4 | 1 s |
| `ecpp-paper test2` | Test 2, preview and local response | Table 3 and Fig. 5 | 1 s |
| `ecpp-paper test3` | Test 3, convergence and speed regulation | Table 4 and Fig. 6 | 25 s |
| `ecpp-paper test4` | Test 4, straight and circular paths | Table 5 and Figs. 7–9 | 7 s |
| `ecpp-paper supp-gate` | S1 and S8, input and parameters of the gate | Tables S1.1, S8.1 and Figs. S1.1, S8.1 | 38 s |
| `ecpp-paper supp-curvature` | S4, arc response and curvature changes | Tables S4.1–S4.2 | <1 s |
| `ecpp-paper supp-coverage` | S2, S3, S5, S6, stability checks from Test 1 | Tables 2 and S6.1 | <1 s |
| `ecpp-paper supp-delay` | S7, sampling period, dead time and lag | Table S7.1 | 12 s |
| `ecpp-paper supp-inside-arc` | S9, starts inside the arc | Table S9.1 | 2 s |
| `ecpp-paper all` | All of the above | All simulation tables and figures | About 1.5 min |

The numbers of settled initial conditions of Test 3 can differ by a few grid
points between machines.

## Development

```bash
python -m pip install -e .[dev]     # or: uv sync --dev
pytest -q
```

## Layout

```text
src/ecpp/            controllers/, simulation/, evaluation/, visualization/, config
src/ecpp/paper/      the test generators behind ecpp-paper (Test 3 kernel: phase_plane_kernel.cpp)
tests/               pytest suite
```

## License

MIT, see `LICENSE`.
