"""FFT filters used to restrict WLS to a low-frequency residual."""

from __future__ import annotations

import torch


def _radial_mask(x: torch.Tensor, radius: float, *, lowpass: bool) -> torch.Tensor:
    if x.ndim < 2:
        raise ValueError("FFT filtering requires at least two spatial dimensions")
    if not 0.0 <= radius <= 1.0:
        raise ValueError(f"radius must be normalized to [0, 1], got {radius}")

    height, width = x.shape[-2:]
    fy = torch.fft.fftfreq(height, device=x.device).abs() / 0.5
    fx = torch.fft.fftfreq(width, device=x.device).abs() / 0.5
    distance = torch.sqrt(fy[:, None].square() + fx[None, :].square())
    mask = distance <= radius
    if not lowpass:
        mask = ~mask
    return mask


def lowpass_fft(x: torch.Tensor, radius: float) -> torch.Tensor:
    """Apply an ideal radial FFT low-pass mask with Nyquist-normalized radius."""
    spectrum = torch.fft.fft2(x.float(), dim=(-2, -1))
    mask = _radial_mask(x, radius, lowpass=True)
    filtered = torch.fft.ifft2(spectrum * mask, dim=(-2, -1)).real
    return filtered.to(x.dtype)


def highpass_fft(x: torch.Tensor, radius: float) -> torch.Tensor:
    """Apply the exact complementary ideal high-pass mask."""
    spectrum = torch.fft.fft2(x.float(), dim=(-2, -1))
    mask = _radial_mask(x, radius, lowpass=False)
    filtered = torch.fft.ifft2(spectrum * mask, dim=(-2, -1)).real
    return filtered.to(x.dtype)


def phase_project_velocity(
    velocity: torch.Tensor,
    latent: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Keep the editing velocity's latent-aligned component per Fourier mode; drop quadrature.

    For each spatial frequency ``f`` write ``V(f) = alpha(f) Z(f)`` with
    ``alpha = V conj(Z) / |Z|^2``.  ``Re(alpha) Z`` is the in-phase / anti-phase component
    (rescale or substitute existing structure -> appearance editing); ``i Im(alpha) Z`` is the
    +/-90 degrees component (translate / rotate existing structure -> geometry/pose drift).
    We return the real (phase-aligned) part only, which locks structure position while letting
    appearance change.  Parameter-free -- ``eps`` only guards the division.  ``Re(alpha)`` is an
    even function of ``f`` for real ``latent``/``velocity``, so the result is exactly real.
    """
    if velocity.shape != latent.shape:
        raise ValueError(f"field shapes differ: {tuple(velocity.shape)} != {tuple(latent.shape)}")
    Z = torch.fft.fft2(latent.float(), dim=(-2, -1))
    V = torch.fft.fft2(velocity.float(), dim=(-2, -1))
    alpha_real = ((V * Z.conj()).real) / (Z.real.square() + Z.imag.square() + eps)
    V_parallel = alpha_real.to(Z.dtype) * Z
    out = torch.fft.ifft2(V_parallel, dim=(-2, -1)).real
    return out.to(velocity.dtype)


def apply_lowfreq_residual(
    c: torch.Tensor,
    u_wls: torch.Tensor,
    alpha: float,
    radius: float,
) -> torch.Tensor:
    """Return ``c + alpha * lowpass_fft(u_wls - c, radius)``."""
    if c.shape != u_wls.shape:
        raise ValueError(f"field shapes differ: {tuple(c.shape)} != {tuple(u_wls.shape)}")
    return c + float(alpha) * lowpass_fft(u_wls - c, radius)
