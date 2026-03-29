"""
Generate all benchmark data and plots for the paper's complexity comparison figure.
Compares: Chen (serial), Chen (parallel-in-time, fused), Kernels (PDE, optimised).

Usage:
    python generate_paper_benchmarks.py

Outputs:
    ../plots/paper_depth_complexity.pdf   — main figure for the paper
    ../plots/paper_depth_complexity.png
    ../data/benchmark_results.npz         — raw timing data (for reproducibility)

Parameters: M=1, dyadic_order=0 (first-order PDE scheme).
Fused PT Chen limited to L <= 1024 (single-block syncthreads constraint).
"""
import numpy as np
from numba import cuda
import numba
import time
import torch
import math
import gc
import os
import warnings
from numba import NumbaPerformanceWarning
warnings.filterwarnings('ignore', category=NumbaPerformanceWarning)

from sigcoeff.cuda_backend import prepare_coeff_cuda, get_coeff_cuda_4
import sigcoeff

# ── GPU info ──────────────────────────────────────────────────────
def print_gpu_info():
    dev = cuda.get_current_device()
    print(f"GPU: {dev.name}")
    attrs = dev.attributes
    print(f"  SMs: {attrs.get('MULTIPROCESSOR_COUNT', '?')}")
    print(f"  Max threads/SM: {attrs.get('MAX_THREADS_PER_MULTIPROCESSOR', '?')}")
    print(f"  Max threads/block: {attrs.get('MAX_THREADS_PER_BLOCK', '?')}")
    print(f"  Max shared mem/block: {attrs.get('MAX_SHARED_MEMORY_PER_BLOCK', '?')} bytes")
    cc = dev.compute_capability
    print(f"  Compute capability: {cc[0]}.{cc[1]}")
    print()

# ── Fused single-kernel PT Chen ──────────────────────────────────
@cuda.jit('void(float64[:,:], float64[:,:,:], float64[:,:,:], float64[:], int64, int64, int64)', fastmath=True)
def chen_fused_kernel(path, buf_a, buf_b, result_buf, n, num_segments, num_levels):
    tid = int(cuda.threadIdx.x)
    if tid < num_segments:
        for j in range(n):
            for k in range(0, j):
                buf_a[tid, j, k] = 0.0
            for k in range(j, n):
                prod = 1.0
                for l in range(j, k + 1):
                    prod *= (path[tid + 1, l] - path[tid, l]) / (l - j + 1)
                buf_a[tid, j, k] = prod
    cuda.syncthreads()
    current = num_segments
    for level in range(num_levels):
        pairs = current >> 1
        has_leftover = current & 1
        new_segs = pairs + has_leftover
        if level & 1 == 0:
            if tid < pairs:
                left = 2 * tid; right = 2 * tid + 1
                for j in range(n):
                    for k in range(j, n):
                        val = buf_a[left, j, k] + buf_a[right, j, k]
                        for m in range(j, k):
                            val += buf_a[left, j, m] * buf_a[right, m + 1, k]
                        buf_b[tid, j, k] = val
            if has_leftover and tid == pairs:
                for j in range(n):
                    for k in range(n):
                        buf_b[tid, j, k] = buf_a[current - 1, j, k]
        else:
            if tid < pairs:
                left = 2 * tid; right = 2 * tid + 1
                for j in range(n):
                    for k in range(j, n):
                        val = buf_b[left, j, k] + buf_b[right, j, k]
                        for m in range(j, k):
                            val += buf_b[left, j, m] * buf_b[right, m + 1, k]
                        buf_a[tid, j, k] = val
            if has_leftover and tid == pairs:
                for j in range(n):
                    for k in range(n):
                        buf_a[tid, j, k] = buf_b[current - 1, j, k]
        cuda.syncthreads()
        current = new_segs
    if tid == 0:
        if num_levels & 1 == 0:
            result_buf[0] = buf_a[0, 0, n - 1]
        else:
            result_buf[0] = buf_b[0, 0, n - 1]

# ── Helpers ───────────────────────────────────────────────────────
def reorder_path(path, multi_index):
    new_path = torch.empty((path.shape[0], len(multi_index)), dtype=torch.double, device=path.device)
    for i, mi in enumerate(multi_index):
        new_path[:, i] = path[:, mi]
    return new_path


def bench(method, X, mi, M, dyadic_order, numRuns, numTrials, _cache={}):
    """
    Benchmark a single (method, X, mi) configuration.
    Returns best-of-trials wall-clock time in seconds.
    """
    k = len(mi)
    L = X.shape[0]
    num_seg = L - 1

    if method == 'kernel':
        prep = prepare_coeff_cuda(X, mi, M, dyadic_order, dyadic_order)
        best = float('inf')
        for trial in range(numTrials):
            start = time.time()
            for _ in range(numRuns):
                get_coeff_cuda_4(prep)
                cuda.synchronize()
            end = time.time()
            best = min(best, (end - start) / numRuns)
        return best

    elif method == 'fused_pt':
        path_r = reorder_path(X, mi)
        buf_a = torch.zeros((num_seg, k, k), dtype=torch.float64, device='cuda')
        buf_b = torch.zeros((num_seg, k, k), dtype=torch.float64, device='cuda')
        result_buf = torch.zeros(1, dtype=torch.float64, device='cuda')
        num_levels = int(math.ceil(math.log2(num_seg)))
        best = float('inf')
        for trial in range(numTrials):
            start = time.time()
            for _ in range(numRuns):
                buf_a.zero_(); buf_b.zero_()
                chen_fused_kernel[1, num_seg](path_r, buf_a, buf_b, result_buf, k, num_seg, num_levels)
                cuda.synchronize()
            end = time.time()
            best = min(best, (end - start) / numRuns)
        return best

    elif method == 'chen_serial':
        best = float('inf')
        for trial in range(numTrials):
            start = time.time()
            for _ in range(numRuns):
                sigcoeff.coeff_chen_cuda(X, mi)
                cuda.synchronize()
            end = time.time()
            best = min(best, (end - start) / numRuns)
        return best


def warmup(d, M, dyadic_order):
    """Warm up JIT for all three methods."""
    X = torch.rand((500, d), dtype=torch.float64, device='cuda')
    mi = np.array([0, 1, 2, 3])

    # Kernel method
    prep = prepare_coeff_cuda(X, mi, M, dyadic_order, dyadic_order)
    for _ in range(10):
        get_coeff_cuda_4(prep); cuda.synchronize()

    # Chen serial
    sigcoeff.coeff_chen_cuda(X, mi); cuda.synchronize()

    # Fused PT Chen
    path_r = reorder_path(X, mi)
    ba = torch.zeros((499, 4, 4), dtype=torch.float64, device='cuda')
    bb = torch.zeros((499, 4, 4), dtype=torch.float64, device='cuda')
    rb = torch.zeros(1, dtype=torch.float64, device='cuda')
    chen_fused_kernel[1, 499](path_r, ba, bb, rb, 4, 499, 9)
    cuda.synchronize()

    # Also warm up at small L for fused PT
    X2 = torch.rand((50, d), dtype=torch.float64, device='cuda')
    path_r2 = reorder_path(X2, mi)
    ba2 = torch.zeros((49, 4, 4), dtype=torch.float64, device='cuda')
    bb2 = torch.zeros((49, 4, 4), dtype=torch.float64, device='cuda')
    chen_fused_kernel[1, 49](path_r2, ba2, bb2, rb, 4, 49, 6)
    cuda.synchronize()
    print("Warmup complete.\n")


# ── Main ──────────────────────────────────────────────────────────
if __name__ == '__main__':
    import matplotlib.pyplot as plt
    import plotting_params
    plotting_params.set_plotting_params(9, 10, 12)

    np.random.seed(42)
    d = 20
    M = 1
    dyadic_order = 0

    print_gpu_info()

    # ── Configuration ─────────────────────────────────────────────
    # Panel configs: (L, k_vals, numRuns, numTrials, scale)
    #
    # Panel 1 (left):  Sweet spot — short path where kernel method wins
    # Panel 2 (centre): Moderate path — shows crossover
    # Panel 3 (right): Long path — PT Chen O(n) clearly visible, log scale
    #
    # Adjust L values based on your GPU:
    #   - More SMs → kernel method stays competitive at longer L and higher n
    #   - Suggested: try L = 50, 200, 1000 first; if kernel wins higher,
    #     shift to L = 100, 500, 2000

    panels = [
        {'L': 50,   'k_vals': list(range(1, 13)), 'numRuns': 300, 'numTrials': 30, 'scale': 'linear', 'title': r'$L = 50$'},
        {'L': 200,  'k_vals': list(range(1, 13)), 'numRuns': 200, 'numTrials': 25, 'scale': 'linear', 'title': r'$L = 200$'},
        {'L': 1000, 'k_vals': list(range(1, 16)), 'numRuns': 200, 'numTrials': 25, 'scale': 'log',    'title': r'$L = 1000$'},
    ]

    # ── Warmup ────────────────────────────────────────────────────
    warmup(d, M, dyadic_order)

    # ── Run benchmarks ────────────────────────────────────────────
    all_results = {}

    for panel in panels:
        L = panel['L']
        k_vals = panel['k_vals']
        numRuns = panel['numRuns']
        numTrials = panel['numTrials']

        X = torch.rand((L, d), dtype=torch.float64, device='cuda')

        t_ker, t_pt, t_chen = [], [], []

        print(f"{'='*55}")
        print(f"L={L}, numRuns={numRuns}, numTrials={numTrials}")
        print(f"{'='*55}")
        print(f"{'n':>3} | {'Kern':>8} | {'FusedPT':>8} | {'ChenSer':>8} | {'best':>6}")
        print("-" * 52)

        for k in k_vals:
            mi = np.array([i for i in range(k)])

            tk = bench('kernel', X, mi, M, dyadic_order, numRuns, numTrials)
            tp = bench('fused_pt', X, mi, M, dyadic_order, numRuns, numTrials)
            tc = bench('chen_serial', X, mi, M, dyadic_order, numRuns, numTrials)

            t_ker.append(tk)
            t_pt.append(tp)
            t_chen.append(tc)

            best = min(tk, tp, tc)
            w = "KER" if best == tk else ("PT" if best == tp else "CHEN")
            print(f"{k:>3} | {tk*1000:>6.3f}ms | {tp*1000:>6.3f}ms | {tc*1000:>6.3f}ms | {w:>6}")

            gc.collect(); torch.cuda.empty_cache()

        all_results[L] = {
            'k_vals': np.array(k_vals),
            't_ker': np.array(t_ker),
            't_pt': np.array(t_pt),
            't_chen': np.array(t_chen),
        }

    # ── Save raw data ─────────────────────────────────────────────
    os.makedirs('../data', exist_ok=True)
    save_dict = {}
    for L, res in all_results.items():
        for key, val in res.items():
            save_dict[f'L{L}_{key}'] = val
    save_dict['M'] = M
    save_dict['dyadic_order'] = dyadic_order
    save_dict['d'] = d
    np.savez('../data/benchmark_results.npz', **save_dict)
    print(f"\nRaw data saved to ../data/benchmark_results.npz")

    # ── Plot ──────────────────────────────────────────────────────
    n_panels = len(panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(4 * n_panels, 3.2))
    if n_panels == 1:
        axes = [axes]

    for ax, panel in zip(axes, panels):
        L = panel['L']
        res = all_results[L]
        k_vals = res['k_vals']
        t_chen_ms = res['t_chen'] * 1000
        t_pt_ms   = res['t_pt'] * 1000
        t_ker_ms  = res['t_ker'] * 1000

        ax.plot(k_vals, t_chen_ms, color='firebrick', marker='o', markersize=4, linewidth=1.2)
        ax.plot(k_vals, t_pt_ms,   color='darkorange', marker='s', markersize=4, linewidth=1.2)
        ax.plot(k_vals, t_ker_ms,  color='darkgreen', marker='o', markersize=4, linewidth=1.2)

        ax.set_title(panel['title'])
        ax.grid(True, linestyle='--')
        ax.set_xlabel(r'Coefficient depth $n$')

        if panel['scale'] == 'log':
            ax.set_yscale('log')

        # Set x-ticks to integers
        if max(k_vals) <= 12:
            ax.set_xticks(k_vals)
        else:
            ax.set_xticks(range(1, max(k_vals) + 1, 2))

    axes[0].set_ylabel(r'Elapsed Time (ms)')
    axes[-1].legend(
        [r'Chen (Serial)', r'Chen (Parallel-in-time)', r'Kernels (Parallel)'],
        fontsize=7, loc='upper left'
    )

    plt.tight_layout()
    plt.savefig("..\\plots\\paper_depth_complexity.png", dpi=300)
    plt.savefig("..\\plots\\paper_depth_complexity.pdf", dpi=300)
    print("Plots saved to ../plots/paper_depth_complexity.{png,pdf}")
    plt.show()
