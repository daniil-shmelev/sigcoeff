"""
Standalone benchmark script (no sigcoeff install required).
Compares: Chen (serial), Chen (parallel-in-time, fused), Kernels (PDE, optimised).

All CUDA kernels are inlined so this can run in any environment with torch + numba.

NOTE: PyTorch 2.6+ dropped P100 (sm_60) support. If using a P100, install:
    pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121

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

# ═══════════════════════════════════════════════════════════════════
# Plotting setup (inlined from plotting_params.py)
# ═══════════════════════════════════════════════════════════════════
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for headless environments
import matplotlib.pyplot as plt

def set_plotting_params(SMALL_SIZE, MEDIUM_SIZE, BIGGER_SIZE):
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['font.family'] = 'STIXGeneral'
    plt.rc('font', size=SMALL_SIZE)
    plt.rc('axes', titlesize=BIGGER_SIZE)
    plt.rc('axes', labelsize=MEDIUM_SIZE)
    plt.rc('xtick', labelsize=SMALL_SIZE)
    plt.rc('ytick', labelsize=SMALL_SIZE)
    plt.rc('legend', fontsize=SMALL_SIZE)
    plt.rc('figure', titlesize=BIGGER_SIZE)

set_plotting_params(9, 10, 12)

# ═══════════════════════════════════════════════════════════════════
# GPU info
# ═══════════════════════════════════════════════════════════════════
def print_gpu_info():
    dev = cuda.get_current_device()
    print(f"GPU: {dev.name}")
    cc = dev.compute_capability
    print(f"  Compute capability: {cc[0]}.{cc[1]}")
    try:
        print(f"  SMs: {dev.MULTIPROCESSOR_COUNT}")
        print(f"  Max threads/block: {dev.MAX_THREADS_PER_BLOCK}")
        print(f"  Max shared mem/block: {dev.MAX_SHARED_MEMORY_PER_BLOCK} bytes")
    except Exception:
        print("  (Could not read detailed attributes)")
    print()

# ═══════════════════════════════════════════════════════════════════
# Kernel method (inlined from cuda_backend.py)
# ═══════════════════════════════════════════════════════════════════

@cuda.jit('int64(int64,int64)', fastmath=True, device=True)
def lambda_sign(lambda_, dim):
    ones_count = 0
    while lambda_:
        ones_count += lambda_ & 1
        lambda_ >>= 1
    return 1 if (dim - ones_count) % 2 == 0 else -1


def get_alpha(beta, scaling_depth, dim, device):
    alpha_array = torch.empty(scaling_depth + 1, dtype=torch.float64, device=device)
    sign = -1 if scaling_depth & 1 else 1
    for i in range(scaling_depth + 1):
        alph = sign
        alph /= beta[i] ** dim
        for j in range(scaling_depth + 1):
            if j == i:
                continue
            alph *= beta[j] / (beta[i] - beta[j])
        alpha_array[i] = alph
    return alpha_array


def prepare_coeff_cuda(path, multi_index, scaling_depth, dyadic_order_1, dyadic_order_2):
    """Pre-compute all parameters for repeated coeff_cuda_4 calls."""
    dim = len(multi_index)
    path_length = path.shape[0]
    max_lambda = 1 << dim

    dyadic_len = ((path_length - 1) << dyadic_order_1) + 1
    dyadic_dim = (dim << dyadic_order_2)
    num_anti_diag = dyadic_len + dyadic_dim

    lpb = max(1, min(32 // max(dyadic_dim, 1), max_lambda))
    num_lambda_groups = (max_lambda + lpb - 1) // lpb

    antidiag_size = lpb * 3 * (dyadic_dim + 1)
    delta_cache_size = (path_length - 1) * dim
    if (delta_cache_size + antidiag_size) * 8 > 47000:
        delta_cache_size = 0
    sharedmem = (delta_cache_size + antidiag_size) * 8

    beta = torch.linspace(0.1, 1, scaling_depth + 1, dtype=torch.float64, device='cuda') if scaling_depth > 0 else torch.ones(1, dtype=torch.float64, device='cuda')
    alpha = get_alpha(beta, scaling_depth, dim, 'cuda')

    scaling = float(torch.max(torch.abs(path)))
    inv_scaling = 1.0 / scaling if scaling > 0 else 1.0
    scale_factor = (scaling * 0.5) ** dim

    mi_device = torch.tensor(multi_index, dtype=torch.int64, device='cuda')
    result_buf = torch.zeros(1, dtype=torch.float64, device='cuda')

    grid = (scaling_depth + 1, num_lambda_groups)
    block = (dyadic_dim, lpb)

    return (result_buf, path, mi_device, alpha, beta,
            dim, max_lambda, dyadic_len, dyadic_dim,
            num_anti_diag, dyadic_order_1, dyadic_order_2,
            lpb, inv_scaling, scale_factor,
            grid, block, sharedmem, delta_cache_size)


def get_coeff_cuda_4(prepared):
    """Single kernel launch using pre-computed parameters."""
    (result_buf, path, mi_device, alpha, beta,
     dim, max_lambda, dyadic_len, dyadic_dim,
     num_anti_diag, dyadic_order_1, dyadic_order_2,
     lpb, inv_scaling, scale_factor,
     grid, block, sharedmem, delta_cache_size) = prepared
    result_buf.zero_()
    get_kernel_cuda_4[grid, block, 0, sharedmem](
        result_buf, path, mi_device, alpha, beta,
        dim, max_lambda, dyadic_len, dyadic_dim,
        num_anti_diag, dyadic_order_1, dyadic_order_2,
        lpb, inv_scaling, scale_factor, delta_cache_size
    )
    return result_buf


@cuda.jit('void(float64[:],float64[:,:],int64[:],float64[:],float64[:],int64,int64,int64,int64,int64,int64,int64,int64,float64,float64,int64)', fastmath=True)
def get_kernel_cuda_4(result_buf, path, multi_index, alpha_arr, beta_arr,
                       dim, max_lambda, dyadic_len, dyadic_dim, n_anti_diag,
                       dyadic_order_1, dyadic_order_2, lpb, inv_scaling, scale_factor,
                       delta_cache_size):
    M_idx = int(cuda.blockIdx.x)
    lambda_group = int(cuda.blockIdx.y)
    tj = int(cuda.threadIdx.x)
    tl = int(cuda.threadIdx.y)
    tid = tl * dyadic_dim + tj

    lambda_ = lambda_group * lpb + tl
    valid = lambda_ < max_lambda

    beta_frac = beta_arr[M_idx] * inv_scaling / (1 << (dyadic_order_1 + dyadic_order_2))
    twelth = 1. / 12

    shared_memory = cuda.shared.array(shape=0, dtype=numba.float64)

    # Cooperatively load path increments into shared memory cache
    path_len_minus_1 = path.shape[0] - 1
    total_threads = dyadic_dim * lpb
    for idx in range(tid, delta_cache_size, total_threads):
        seg = idx // dim
        ch = idx % dim
        d_channel = multi_index[ch]
        shared_memory[idx] = path[seg + 1, d_channel] - path[seg, d_channel]

    cuda.syncthreads()

    # Anti-diagonal buffers start after delta cache
    stride = 3 * (dyadic_dim + 1)
    base = delta_cache_size + tl * stride

    if valid:
        for i in range(3):
            shared_memory[base + i * (dyadic_dim + 1) + tj] = 1.
        if tj == 0:
            for i in range(3):
                shared_memory[base + i * (dyadic_dim + 1) + dyadic_dim] = 1.

    cuda.syncthreads()

    pp = base
    prev = base + (dyadic_dim + 1)
    nxt = base + 2 * (dyadic_dim + 1)

    for p in range(2, n_anti_diag):
        if valid:
            start = max(1, p - dyadic_len + 1)
            end = min(p, dyadic_dim + 1)
            j = start + tj

            if j < end:
                d = (j - 1) >> dyadic_order_2
                i = p - j
                ii = (i - 1) >> dyadic_order_1

                if delta_cache_size > 0:
                    delta = shared_memory[ii * dim + d]
                else:
                    d_channel = multi_index[d]
                    delta = path[ii + 1, d_channel] - path[ii, d_channel]
                if lambda_ & (1 << d):
                    deriv = beta_frac * delta
                else:
                    deriv = -beta_frac * delta

                deriv_2 = deriv * deriv * twelth

                shared_memory[nxt + j] = (
                    shared_memory[prev + j] + shared_memory[prev + j - 1]
                ) * (1. + 0.5 * deriv + deriv_2) - shared_memory[pp + j - 1] * (1. - deriv_2)

        cuda.syncthreads()
        pp, prev, nxt = prev, nxt, pp

    if valid and tj == 0:
        val = lambda_sign(lambda_, dim) * alpha_arr[M_idx] * (shared_memory[prev + dyadic_dim] - 1) * scale_factor
        cuda.atomic.add(result_buf, 0, val)


# ═══════════════════════════════════════════════════════════════════
# Chen serial (inlined from cuda_backend.py)
# ═══════════════════════════════════════════════════════════════════

def chen_cuda_(path):
    """Launch serial Chen kernel on reordered path."""
    dim = path.shape[1]
    sharedmem = 16 * (dim + 1)
    result = torch.empty(1, dtype=torch.float64, device="cuda")
    run_chen_cuda[1, dim, 0, sharedmem](path, result)
    return result


@cuda.jit('void(double[:,:], double[:])', fastmath=True)
def run_chen_cuda(path, result):
    thread_id = int(cuda.threadIdx.x)
    dim = path.shape[1]
    path_length = path.shape[0]

    shared_memory = cuda.shared.array(shape=0, dtype=numba.float64)

    last_coeffs_idx = 0
    new_coeffs_idx = dim + 1

    if thread_id == 0:
        shared_memory[last_coeffs_idx] = 1
        shared_memory[new_coeffs_idx] = 1

    fact_prod = 1.
    for i in range(1, dim + 1):
        fact_prod *= (path[1, i - 1] - path[0, i - 1]) / i
        shared_memory[last_coeffs_idx + i] = fact_prod

    for LL in range(1, path_length - 1):
        for ii in range(dim):
            i = ii + 1
            shared_memory[new_coeffs_idx + i] = shared_memory[last_coeffs_idx + i]

            fact_prod = 1.
            for k in range(i - 1, -1, -1):
                fact_prod *= (path[LL + 1, k] - path[LL, k]) / (i - k)
                shared_memory[new_coeffs_idx + i] += shared_memory[last_coeffs_idx + k] * fact_prod

        new_coeffs_idx, last_coeffs_idx = last_coeffs_idx, new_coeffs_idx

    result[0] = shared_memory[last_coeffs_idx + dim]


def coeff_chen_cuda(path, multi_index):
    """Compute signature coefficient via Chen's relation (serial, CUDA)."""
    _mi = list(multi_index)
    path_r = reorder_path(path, _mi)
    result = chen_cuda_(path_r).cpu()
    return float(result)


# ═══════════════════════════════════════════════════════════════════
# Fused single-kernel PT Chen (parallel-in-time, all rounds in one kernel)
# ═══════════════════════════════════════════════════════════════════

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


# ═══════════════════════════════════════════════════════════════════
# Multi-launch PT Chen (for L > 512 where fused kernel hits register limit)
# ═══════════════════════════════════════════════════════════════════

@cuda.jit('void(float64[:,:], float64[:,:,:], int64, int64)', fastmath=True)
def init_chen_base_segments(path, coeffs, num_segments, n):
    seg_idx = int(cuda.blockIdx.x)
    if seg_idx >= num_segments:
        return
    j = int(cuda.threadIdx.x)
    k = int(cuda.threadIdx.y)
    if j >= n or k >= n:
        return
    if j > k:
        coeffs[seg_idx, j, k] = 0.0
        return
    result = 1.0
    for l in range(j, k + 1):
        result *= (path[seg_idx + 1, l] - path[seg_idx, l]) / (l - j + 1)
    coeffs[seg_idx, j, k] = result


@cuda.jit('void(float64[:,:,:], float64[:,:,:], int64, int64)', fastmath=True)
def combine_chen_segments(coeffs_in, coeffs_out, num_pairs, n):
    pair_idx = int(cuda.blockIdx.x)
    if pair_idx >= num_pairs:
        return
    j = int(cuda.threadIdx.x)
    k = int(cuda.threadIdx.y)
    if j >= n or k >= n:
        return
    if j > k:
        coeffs_out[pair_idx, j, k] = 0.0
        return
    left_idx = 2 * pair_idx
    right_idx = 2 * pair_idx + 1
    val = coeffs_in[left_idx, j, k] + coeffs_in[right_idx, j, k]
    for m in range(j, k):
        val += coeffs_in[left_idx, j, m] * coeffs_in[right_idx, m + 1, k]
    coeffs_out[pair_idx, j, k] = val


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

def reorder_path(path, multi_index):
    new_path = torch.empty((path.shape[0], len(multi_index)), dtype=torch.double, device=path.device)
    for i, mi in enumerate(multi_index):
        new_path[:, i] = path[:, mi]
    return new_path


def bench(method, X, mi, M, dyadic_order, numRuns, numTrials):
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

        if num_seg <= 512:
            # Fused single-kernel version (low register pressure)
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
        else:
            # Multi-launch version (avoids register overflow at high thread counts)
            threads = (k, k)
            best = float('inf')
            for trial in range(numTrials):
                start = time.time()
                for _ in range(numRuns):
                    buf_a.zero_(); buf_b.zero_()
                    init_chen_base_segments[num_seg, threads](path_r, buf_a, num_seg, k)
                    src, dst = buf_a, buf_b
                    current = num_seg
                    while current > 1:
                        num_pairs = current // 2
                        has_left = current & 1
                        new_segs = num_pairs + has_left
                        if num_pairs > 0:
                            combine_chen_segments[num_pairs, threads](src, dst, num_pairs, k)
                        if has_left:
                            dst[new_segs - 1] = src[current - 1]
                        src, dst = dst, src
                        current = new_segs
                    cuda.synchronize()
                end = time.time()
                best = min(best, (end - start) / numRuns)
            return best

    elif method == 'chen_serial':
        path_r = reorder_path(X, mi)
        best = float('inf')
        for trial in range(numTrials):
            start = time.time()
            for _ in range(numRuns):
                chen_cuda_(path_r)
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
    path_r = reorder_path(X, mi)
    chen_cuda_(path_r); cuda.synchronize()

    # Fused PT Chen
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

    # Warm up multi-launch PT Chen kernels
    init_chen_base_segments[499, (4, 4)](path_r, ba, 499, 4)
    combine_chen_segments[249, (4, 4)](ba, bb, 249, 4)
    cuda.synchronize()
    print("Warmup complete.\n")


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════
if __name__ == '__main__':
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
        {'L': 50,   'k_vals': list(range(1, 9)), 'numRuns': 300, 'numTrials': 30, 'scale': 'linear', 'title': r'$L = 50$'},
        {'L': 200,  'k_vals': list(range(1, 9)), 'numRuns': 200, 'numTrials': 25, 'scale': 'linear', 'title': r'$L = 200$'},
        {'L': 1000, 'k_vals': list(range(1, 9)), 'numRuns': 200, 'numTrials': 25, 'scale': 'linear', 'title': r'$L = 1000$'},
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
    save_dict = {}
    for L, res in all_results.items():
        for key, val in res.items():
            save_dict[f'L{L}_{key}'] = val
    save_dict['M'] = M
    save_dict['dyadic_order'] = dyadic_order
    save_dict['d'] = d
    np.savez('benchmark_results.npz', **save_dict)
    print(f"\nRaw data saved to benchmark_results.npz")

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
    plt.savefig("paper_depth_complexity.png", dpi=300)
    plt.savefig("paper_depth_complexity.pdf", dpi=300)
    print("Plots saved to paper_depth_complexity.{png,pdf}")
    plt.show()
