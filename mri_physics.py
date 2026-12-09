import numpy as np
import torch

def fft2c(img):
    x=torch.from_numpy(np.ascontiguousarray(img))
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(x,dim=(-2,-1)),norm="ortho"),dim=(-2,-1)).numpy()

def ifft2c(kspace):
    x=torch.from_numpy(np.ascontiguousarray(kspace))
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(x,dim=(-2,-1)),norm="ortho"),dim=(-2,-1)).numpy()

class MultiCoilOperator:
    """Multi-coil MRI forward and adjoint operator A, A^H, and CG solver."""

    def __init__(self, coils, mask):
        self.coils = coils.astype(np.complex64)       # (C, H, W)
        self.coils_conj = np.conj(self.coils)
        self.mask = mask.astype(np.float32)          # (H, W)

    def fwd(self, x):
        # x: (H, W) or (B, H, W)
        if x.ndim == 2:
            coil_imgs = self.coils * x[None, :, :]
            return self.mask[None, :, :] * fft2c(coil_imgs)
        else:
            coil_imgs = self.coils[None, :, :, :] * x[:, None, :, :]
            return self.mask[None, None, :, :] * fft2c(coil_imgs)

    def adj(self, y):
        # y: (C, H, W) or (B, C, H, W)
        if y.ndim == 3:
            imgs = ifft2c(self.mask[None, :, :] * y)
            return np.sum(self.coils_conj * imgs, axis=0)
        else:
            imgs = ifft2c(self.mask[None, None, :, :] * y)
            return np.sum(self.coils_conj[None, :, :, :] * imgs, axis=1)

    def normal(self, x):
        return self.adj(self.fwd(x))

    def cg_solve(self, rhs, lam, x0=None, n_iter=6):
        """Solve (A^H A + lam * I) x = rhs via Conjugate Gradient."""
        x = np.zeros_like(rhs) if x0 is None else x0.copy()
        r = rhs - (self.normal(x) + lam * x)
        p = r.copy()
        rsold = np.real(np.sum(np.conj(r) * r, axis=(-2, -1), keepdims=True))
        for _ in range(n_iter):
            Ap = self.normal(p) + lam * p
            denom = np.real(np.sum(np.conj(p) * Ap, axis=(-2, -1), keepdims=True)) + 1e-12
            alpha = rsold / denom
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = np.real(np.sum(np.conj(r) * r, axis=(-2, -1), keepdims=True))
            if np.max(rsnew) < 1e-12:
                break
            p = r + (rsnew / (rsold + 1e-12)) * p
            rsold = rsnew
        return x


def compute_psnr(rec, gt):
    rec_m = np.abs(rec)
    gt_m = np.abs(gt)
    data_range = np.max(gt_m) - np.min(gt_m)
    if data_range < 1e-8:
        data_range = 1.0
    mse = np.mean((rec_m - gt_m) ** 2)
    if mse < 1e-14:
        return 100.0
    return float(20.0 * np.log10(data_range / np.sqrt(mse)))


def compute_nmse(rec, gt):
    num = np.sum(np.abs(rec - gt) ** 2)
    den = np.sum(np.abs(gt) ** 2) + 1e-12
    return float(num / den)


def _gaussian_window(size=11, sigma=1.5):
    coords = np.arange(size) - size // 2
    g = np.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g /= g.sum()
    return np.outer(g, g).astype(np.float32)


def _convolve2d_same(img, kernel):
    k = kernel.shape[0]
    pad = k // 2
    p = np.pad(img, ((pad, pad), (pad, pad)), mode="reflect")
    H, W = img.shape
    out = np.zeros_like(img, dtype=np.float32)
    for dy in range(k):
        for dx in range(k):
            out += kernel[dy, dx] * p[dy:dy+H, dx:dx+W]
    return out


def ssim_map(rec, gt):
    x = np.abs(rec).astype(np.float32)
    y = np.abs(gt).astype(np.float32)
    data_range = float(np.max(y) - np.min(y))
    if data_range < 1e-8:
        data_range = 1.0
    win = _gaussian_window(11, 1.5)
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    mu_x = _convolve2d_same(x, win)
    mu_y = _convolve2d_same(y, win)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sig_x2 = np.maximum(_convolve2d_same(x * x, win) - mu_x2, 0.0)
    sig_y2 = np.maximum(_convolve2d_same(y * y, win) - mu_y2, 0.0)
    sig_xy = _convolve2d_same(x * y, win) - mu_xy
    num = (2.0 * mu_xy + C1) * (2.0 * sig_xy + C2)
    den = (mu_x2 + mu_y2 + C1) * (sig_x2 + sig_y2 + C2)
    ssim_map = num / (den + 1e-12)
    return ssim_map


def compute_ssim(rec, gt):
    return float(np.mean(ssim_map(rec, gt)))


def compute_hfen(rec, gt):
    """High-Frequency Error Norm (LoG edge error norm)."""
    x = np.abs(rec).astype(np.float32)
    y = np.abs(gt).astype(np.float32)
    # 5x5 LoG-like Laplacian kernel
    lap = np.array([
        [0, 0, -1, 0, 0],
        [0, -1, -2, -1, 0],
        [-1, -2, 16, -2, -1],
        [0, -1, -2, -1, 0],
        [0, 0, -1, 0, 0],
    ], dtype=np.float32)
    lx = _convolve2d_same(x, lap)
    ly = _convolve2d_same(y, lap)
    return float(np.linalg.norm(lx - ly) / (np.linalg.norm(ly) + 1e-12))
