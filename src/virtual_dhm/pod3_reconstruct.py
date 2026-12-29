import numpy as np
from scipy.optimize import minimize_scalar
from skimage.restoration import unwrap_phase
from schema import HologramPacket


def _angular_spectrum_propagate(field: np.ndarray, z: float, lam: float, dx: float) -> np.ndarray:
    N = field.shape[0]
    k = 2 * np.pi / lam
    fx = np.fft.fftfreq(N, d=dx)
    FX, FY = np.meshgrid(fx, fx)
    H = np.exp(1j * k * z * np.sqrt(np.maximum(0, 1 - (lam * FX)**2 - (lam * FY)**2)))
    return np.fft.ifft2(np.fft.fft2(field) * H)


def _tamura_sharpness(field: np.ndarray) -> float:
    """Tamura coefficient on amplitude gradient (higher = sharper focus for phase objects)."""
    amp = np.abs(field)
    gx, gy = np.gradient(amp)
    grad_mag = np.sqrt(gx**2 + gy**2)
    return float(np.std(grad_mag) / (np.mean(grad_mag) + 1e-12))


def reconstruct_phase(
    pkt: HologramPacket, autofocus: bool = True, filter_radius: int = 45
) -> tuple[np.ndarray, float]:
    """Recovers unwrapped, aberration-flattened 2D phase map from a raw hologram."""
    N = pkt.hologram.shape[0]
    F_holo = np.fft.fftshift(np.fft.fft2(pkt.hologram.astype(np.float64)))
    # 1. Auto-locate +1 diffraction order in left half-plane (excluding DC center)
    search_zone = np.abs(F_holo.copy())
    search_zone[:, N // 2 - 25:] = 0
    cy, cx = np.unravel_index(np.argmax(search_zone), search_zone.shape)
    # 2. Apply circular bandpass filter & center the +1 order
    yy, xx = np.ogrid[:N, :N]
    mask = ((yy - cy)**2 + (xx - cx)**2) <= filter_radius**2
    F_centered = np.roll(F_holo * mask, shift=(N // 2 - cy, N // 2 - cx), axis=(0, 1))
    U_sensor = np.fft.ifft2(np.fft.ifftshift(F_centered))
    # 3. Digital Autofocus (1D search around nominal z)
    if autofocus:
        res = minimize_scalar(
            lambda z_try: -_tamura_sharpness(
                _angular_spectrum_propagate(
                    U_sensor, -z_try, pkt.wavelength, pkt.pixel_pitch
                )
            ),
            bounds=(pkt.z_nominal - 0.01, pkt.z_nominal + 0.01),
            method="bounded"
        )
        z_best = float(res.x)
    else:
        z_best = pkt.z_nominal
    U_focused = _angular_spectrum_propagate(
        U_sensor, -z_best, pkt.wavelength, pkt.pixel_pitch
    )
    # 4. Unwrap phase & subtract quadratic background lens aberration
    phase_unwrapped = unwrap_phase(np.angle(U_focused))
    y_norm, x_norm = np.meshgrid(
        np.linspace(-1, 1, N), np.linspace(-1, 1, N), indexing="ij"
    )
    border = (np.abs(x_norm) > 0.75) | (np.abs(y_norm) > 0.75)
    # Fit 2nd-order polynomial surface (tilt + spherical defocus) to background border
    A_bg = np.column_stack([
        np.ones(border.sum()),
        x_norm[border],
        y_norm[border],
        x_norm[border]**2,
        y_norm[border]**2,
        x_norm[border] * y_norm[border]
    ])
    coeffs, _, _, _ = np.linalg.lstsq(A_bg, phase_unwrapped[border], rcond=None)
    bg_fit = (
        coeffs[0]
        + coeffs[1] * x_norm
        + coeffs[2] * y_norm
        + coeffs[3] * x_norm**2
        + coeffs[4] * y_norm**2
        + coeffs[5] * x_norm * y_norm
    )
    phase_clean = phase_unwrapped - bg_fit
    phase_clean -= np.median(phase_clean[border])
    return phase_clean, z_best