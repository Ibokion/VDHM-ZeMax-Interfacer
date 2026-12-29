import numpy as np
import zospy as zp

from schema import ZemaxWavefrontPacket


def generate_synthetic_cell(
    N: int = 512, dx: float = 3.45e-6
) -> tuple[np.ndarray, np.ndarray]:
    """Creates a biconcave red blood cell phase phantom (in radians)."""
    x = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(x, x)
    R = np.sqrt(X**2 + Y**2)
    r0 = 120e-6  # Cell radius
    cell = np.zeros_like(R)
    mask = R < r0
    rho = R[mask] / r0

    # Biconcave profile + mild spherical aberration from optics
    cell[mask] = 3.2 * np.sqrt(1 - rho**2) * (0.4 + 0.8 * rho**2)
    aberration = 0.8 * (
        (X / (N * dx / 2)) ** 2 + (Y / (N * dx / 2)) ** 2
    )
    return cell, aberration


def export_zemax_wavefront(
    zmx_path: str | None = None, defocus_m: float = 0.015
) -> ZemaxWavefrontPacket:
    # .3Extracts POP wavefront via ZOSPy if zmx_path is provided, else simulates POP.
    N, dx, lam = 512, 3.45e-6, 632.8e-9
    k = 2 * np.pi / lam
    cell_phase, lens_aberration = generate_synthetic_cell(N, dx)

    if zmx_path:
        # Requires Windows + Ansys Zemax OpticStudio + `pip install zospy`
        zos = zp.ZOS()
        oss = zos.connect(mode="standalone")
        oss.load(zmx_path)
        pop = zp.analyses.physicaloptics.PhysicalOpticsPropagation(
            wavelength=1,
            field=1,
            surface_to_beam=1,
            use_polarization=False,
        )
        res = pop.run(oss)

        # Extract complex irradiance/phase grid from ZOSPy DataGrid
        raw_intensity = np.array(res.DataGrids[0].Values)
        U_obj = np.sqrt(np.maximum(raw_intensity, 0)) * np.exp(
            1j * (cell_phase + lens_aberration)
        )
        zos.disconnect()
    else:
        # Angular Spectrum fallback mimicking Zemax POP propagation
        U0 = np.exp(1j * (cell_phase + lens_aberration))
        fx = np.fft.fftfreq(N, d=dx)
        FX, FY = np.meshgrid(fx, fx)
        H = np.exp(
            1j
            * k
            * defocus_m
            * np.sqrt(
                np.maximum(
                    0,
                    1 - (lam * FX) ** 2 - (lam * FY) ** 2,
                )
            )
        )
        U_obj = np.fft.ifft2(np.fft.fft2(U0) * H)

    return ZemaxWavefrontPacket(
        obj_field=U_obj,
        wavelength=lam,
        grid_spacing=dx,
        ground_truth_phase=cell_phase,
        perturbation_meta={
            "defocus_m": defocus_m,
            "source": zmx_path or "fallback_pop",
        },
    )


if __name__ == "__main__":
    pkt = export_zemax_wavefront(zmx_path=None)
    np.savez(
        "baseline_wavefront.npz",
        obj_field=pkt.obj_field,
        ground_truth_phase=pkt.ground_truth_phase,
        wavelength=pkt.wavelength,
        grid_spacing=pkt.grid_spacing,
    )
    print("Pod 1 exported baseline_wavefront.npz successfully.")