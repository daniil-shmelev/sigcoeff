import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import plotting_params
import sigcoeff

plotting_params.set_plotting_params(8, 10, 12)
from sigcoeff import coeff
from tqdm import tqdm

def compute_errors(len_x, device='cuda', dim=9, maxdepth=3, sample_size=1000):
    """
    Compute absolute errors and true value magnitudes for varying level and scaling depth M.
    Returns (errmat_mean, trumat_mean) where:
        errmat_mean: shape (dim-1, maxdepth) — mean absolute error per (level, M)
        trumat_mean: shape (dim-1,) — mean |true value| per level
    """
    torch.manual_seed(42)

    errmat = np.empty((dim - 1, maxdepth, sample_size))
    trumat = np.empty((dim - 1, sample_size))

    idx = [0, 1] * int(dim / 2)

    for ss in tqdm(range(sample_size)):
        X = torch.rand((len_x, 2), dtype=torch.float64, device=device)

        for i in range(1, dim):
            multi_index = idx[:i]

            # Get true value from Chen's relation
            true_ = sigcoeff.coeff_chen_cython(X.cpu(), multi_index)
            trumat[i - 1, ss] = abs(true_)

            # Compute estimates for different choices of M
            for depth in range(maxdepth):
                estimate = float(coeff(X, np.array(multi_index), dyadic_order=3, scaling_depth=depth))
                errmat[i - 1, depth, ss] = abs(true_ - estimate)

    return np.mean(errmat, axis=2), np.mean(trumat, axis=1)

def plot_heatmap(data, ax, dim=9, maxdepth=3, show_xlabel=False, ylabel=None, title=None):
    """Plot a single error heatmap on the given axis."""
    im = ax.imshow(data.T)
    ax.set_yticks(ticks=np.arange(maxdepth), labels=np.arange(0, maxdepth))
    ax.xaxis.set_ticks_position('bottom')

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="2%", pad=0.1)
    plt.colorbar(im, cax=cax)

    if show_xlabel:
        ax.set_xlabel(r'Level $(n)$')
        ax.set_xticks(ticks=np.arange(dim - 1), labels=np.arange(1, dim))
    else:
        ax.set_xticks(ticks=[], labels=[])
        ax.tick_params(axis='x', which='both', size=0, labelsize=0)

    if ylabel is not None:
        ax.set_ylabel(ylabel)

    if title is not None:
        ax.set_title(title)

if __name__ == '__main__':
    L_values = [50, 200, 1000]
    dim = 9       # n=1..8
    maxdepth = 3

    # Compute errors for all L values
    results = {}
    for L in L_values:
        print(f"Computing errors for L = {L}...")
        errmat_mean, trumat_mean = compute_errors(L, dim=dim, maxdepth=maxdepth)
        scaled_errmat = errmat_mean / trumat_mean[:, None]
        results[L] = (errmat_mean, scaled_errmat)

    # Save raw data
    import os
    os.makedirs('../data', exist_ok=True)
    save_dict = {}
    for L, (err, scaled) in results.items():
        save_dict[f'L{L}_errmat'] = err
        save_dict[f'L{L}_scaled'] = scaled
    save_dict['dim'] = dim
    save_dict['maxdepth'] = maxdepth
    save_dict['L_values'] = np.array(L_values)
    np.savez('../data/M_error_results.npz', **save_dict)
    print("Raw data saved to ../data/M_error_results.npz")

    # Plot: 2 rows x 3 columns
    # Top row: absolute errors, Bottom row: scaled errors
    fig, axes = plt.subplots(2, 3, figsize=(9, 3))

    for col, L in enumerate(L_values):
        errmat_mean, scaled_errmat = results[L]

        # Top row: absolute error
        plot_heatmap(
            errmat_mean, axes[0, col], dim=dim, maxdepth=maxdepth,
            show_xlabel=False,
            ylabel=r'$M$ (Abs. Error)' if col == 0 else None,
            title=f'$L = {L:,}$'.replace(',', '{,}')
        )

        # Bottom row: scaled error
        plot_heatmap(
            scaled_errmat, axes[1, col], dim=dim, maxdepth=maxdepth,
            show_xlabel=True,
            ylabel=r'$M$ (Scaled Error)' if col == 0 else None,
        )

    plt.tight_layout(pad=0.3, h_pad=0.5, w_pad=0.5)
    plt.savefig("..\\plots\\M_error.png", dpi=300, bbox_inches='tight')
    plt.savefig("..\\plots\\M_error.pdf", dpi=300, bbox_inches='tight')
    plt.show()
