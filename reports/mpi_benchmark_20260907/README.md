# 3D WDM MPI benchmark, 2026-09-07

Same original top-12x12 structure (SHA256
27bce6bd2928f9e63604088c377542818e7c413481579665cf658ca47e664bc6),
1310 nm, resolution 20, production adjoint forward DFT monitors, single-threaded
BLAS/OpenMP. Each rank count ran sequentially, with 50 warm-up steps followed by
three 100-step timing windows. The existing 8-rank optimization was not stopped.

| MPI ranks | Initialization + 50-step warm-up (s) | Median seconds/step | Stepping speedup vs 8 ranks |
|---:|---:|---:|---:|
| 8 | 294.52 | 0.235325 | 1.00 |
| 16 | 290.08 | 0.172078 | 1.37 |
| 32 | 254.47 | 0.140028 | 1.68 |
| 64 | 469.82 | 0.127861 | 1.84 |

64 ranks has the fastest measured stepping. 32 ranks is the better provisional
choice for the current repeated-initialization workflow: 64 ranks saves only
about 9% per step but has about 215 seconds more initialization overhead.
At 5,456 steps, initialization/warm-up plus remaining stepping is estimated at
about 26.1, 20.3, 16.9, and 19.4 minutes respectively (not full-run measurements).

Caveats: concurrent production workload and uncontrolled CPU placement make
these loaded-machine measurements, not isolated scaling results. Only forward
stepping was benchmarked; adjoint execution, gradient extraction, final mode
decomposition, and full optimization wall time were not benchmarked. The
production job's rank count has not been changed. See np*.json and np*.log for
raw evidence and scripts/wdm/benchmark_3d_mpi.py for the benchmark.

Lumerical: discovered Windows installation at
D:\Program Files\Lumerical\v202 (executable product/file version 8.24.2387).
No equivalent Lumerical run or license checkout was performed. Other discovered
download directories do not establish an installed, licensed GPU-capable solver.
Two NVIDIA RTX 4090 GPUs are visible. Official documentation states that FDTD
GPU support starts with 2023 R2 and requires suitable licensing and supported
simulation objects:
https://optics.ansys.com/hc/en-us/articles/17518942465811-Getting-started-with-running-FDTD-on-GPU
