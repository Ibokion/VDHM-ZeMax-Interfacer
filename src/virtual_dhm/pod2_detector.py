import numpy as np
from schema import ZemaxWavefrontPacket, HologramPacket


def simulate_detector(
    wf: ZemaxWavefrontPacket,
    tilt_deg: tuple[float, float] = (1.4, 1.4),
    photon_budget: float = 180.0,
    read_noise_std: float = 2.5,
    bit_depth: int = 8,
    seed: int = 42
) -> HologramPacket:
    """Combines object + reference waves and applies realistic CMOS sensor noise."""
    rng = np.random.default_rng(seed)
    N = wf.obj_field.shape[0]
    dx = wf.grid_spacing
    k = 2 * np.pi / wf.wavelength
    x = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(x, x)
    # Off-axis plane-wave reference beam
    tx, ty = np.deg2rad(tilt_deg[0]), np.deg2rad(tilt_deg[1])
    U_ref = wf.ref_field if wf.ref_field is not None else np.exp(1j * k * (np.sin(tx) * X + np.sin(ty) * Y))
    # Ideal irradiance I = |U_obj + U_ref|^2
    irradiance = np.abs(wf.obj_field + U_ref) ** 2
    irradiance = irradiance / np.max(irradiance) * photon_budget
    # EMVA-1288 Sensor Noise Model: Shot noise (Poisson) + Read noise (Gaussian)
    noisy_electrons = rng.poisson(np.maximum(irradiance, 0)).astype(np.float64)
    noisy_electrons += rng.normal(0.0, read_noise_std, size=irradiance.shape)
    # Quantize to camera bit depth (e.g., 8-bit 0..255)
    max_dn = (2 ** bit_depth) - 1
    digital_hologram = np.clip(np.round(noisy_electrons), 0, max_dn).astype(np.uint16)
    return HologramPacket(
        hologram=digital_hologram,
        wavelength=wf.wavelength,
        pixel_pitch=dx,
        z_nominal=wf.perturbation_meta.get("defocus_m", 0.015),
        ground_truth_phase=wf.ground_truth_phase
    )
