import numpy as np
from numba import cuda
import time
import torch
import matplotlib.pyplot as plt
import sigcoeff
import plotting_params
plotting_params.set_plotting_params(9, 10, 12)

if __name__ == '__main__':
    np.random.seed(42)

    # Set path — dimension 20 to support larger depth values
    # Large L to make compute-bound regime dominate over kernel launch overhead
    X = np.random.uniform(size=(100000, 20))
    X = torch.Tensor(X, device = "cpu")

    # Algorithm parameters
    M = 1
    dyadic_order = 1

    k_vals = [k for k in range(1, 7)]
    k_time_chen = []
    k_time_chen_pt = []
    k_time_kernels = []

    numRuns = 10

    #############################################
    # Chen (GPU)
    #############################################
    X = X.to(device = "cuda")
    for k in k_vals:
        multi_index = np.array([i for i in range(k)])
        start = time.time()
        for i in range(numRuns):
            res = sigcoeff.coeff_chen_cuda(X, multi_index)
            cuda.synchronize()  # Wait for cuda to finish. For timing purposes only
        end = time.time()
        print("Result: ", np.array(res))
        time_avg = (end - start) / numRuns
        print("Time: ", time_avg, "\n")
        k_time_chen.append(time_avg)

    print("#"*30)

    #############################################
    # Chen Parallel-in-time (GPU)
    #############################################
    # Warm up
    res = sigcoeff.coeff_chen_parallel_time_cuda(X, np.array([i for i in range(4)]))
    cuda.synchronize()

    for k in k_vals:
        multi_index = np.array([i for i in range(k)])
        start = time.time()
        for i in range(numRuns):
            res = sigcoeff.coeff_chen_parallel_time_cuda(X, multi_index)
            cuda.synchronize()
        end = time.time()
        print("Result: ", np.array(res))
        time_avg = (end - start) / numRuns
        print("Time: ", time_avg, "\n")
        k_time_chen_pt.append(time_avg)

    print("#"*30)

    #############################################
    # Kernels (GPU)
    #############################################
    import gc; gc.collect(); torch.cuda.empty_cache()
    X = X.to(device='cuda')

    # First call to warm up the cache
    res = sigcoeff.coeff(X, np.array([i for i in range(7)]), scaling_depth=M, dyadic_order=dyadic_order)
    cuda.synchronize() # Wait for cuda to finish. For timing purposes only

    for k in k_vals:
        multi_index = np.array([i for i in range(k)])
        start = time.time()
        for i in range(numRuns):
            res = sigcoeff.coeff(X, multi_index, scaling_depth= M, dyadic_order = dyadic_order)
            cuda.synchronize() # Wait for cuda to finish. For timing purposes only
        end = time.time()
        print("Result: ", np.array(res.cpu()))
        time_avg = (end - start) / numRuns
        print("Time: ", time_avg, "\n")
        k_time_kernels.append(time_avg)

    #############################################
    # Plot
    #############################################
    plt.figure(figsize=(4, 3))
    plt.semilogy(k_vals, np.array(k_time_chen) , color = 'firebrick', marker = 'o')
    plt.semilogy(k_vals, np.array(k_time_chen_pt), color='darkorange', marker='s')
    plt.semilogy(k_vals, np.array(k_time_kernels) , color='darkgreen', marker = 'o')
    plt.title(r"Dependence of time complexity on coefficient depth")
    plt.grid(True, linestyle='--')
    plt.legend([r'Chen (Serial)', r'Chen (Parallel-in-time)', r'Kernels (Parallel)'])
    plt.xlabel(r'Coefficient depth $n$')
    plt.ylabel(r'Elapsed Time (s)')
    plt.tight_layout()
    plt.subplots_adjust(right = 0.95)
    plt.savefig("..\\plots\\depth_dependence_chen.png", dpi=300)
    plt.savefig("..\\plots\\depth_dependence_chen.pdf", dpi=300)
    plt.show()
