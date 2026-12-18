import numpy as np


def process_nm(hologram):
    """
    O(N*M) — linear in the total number of pixels.
    Element-wise operations.
    """
    img = hologram.astype(np.float64)
    result = np.sin(img) + np.cos(img)
    result += img * 2.5 - np.mean(img)
    result = np.sqrt(np.abs(result) + 1.0)
    result = np.log1p(np.abs(result))
    return result


def process_nm_logn(hologram):
    """
    O(N*M * log(N*M)) — 2D FFT + autocorrelation + cepstrum.
    """
    img = hologram.astype(np.float64)
    F = np.fft.fft2(img)
    power = F * np.conj(F)
    autocorr = np.fft.ifft2(power).real
    log_spectrum = np.log1p(np.abs(F))
    cepstrum = np.fft.ifft2(log_spectrum).real
    return autocorr + cepstrum


def process_nm2(hologram):
    """
    O(N * M^2) — Gram matrix (M x M) via the product img.T @ img.
    For square images (N=M), equivalent to O(N^3) = O(P^1.5).
    """
    img = hologram.astype(np.float64)
    gram = img.T @ img
    eigenvalues = np.linalg.eigvalsh(gram)
    return np.sum(eigenvalues)


def process_nm3(hologram):
    """
    O(N * M^3) — For each row, multiplies the Gram matrix (M x M)
    by the outer product of the row. N iterations of M x M matmul.
    For square images (N=M), equivalent to O(N^4) = O(P^2).
    """
    img = hologram.astype(np.float64)
    N, M = img.shape
    gram = img.T @ img
    total = 0.0
    for i in range(N):
        row_outer = np.outer(img[i], img[i])
        product = gram @ row_outer
        total += np.trace(product)
    return total
