from dataclasses import dataclass, field
import numpy as np

@dataclass
class ZemaxWavefrontPacket:
    """Output from Pod 1 (Zemax POP export) -> Input to Pod 2."""

    obj_field: np.ndarray # 2D complex array (amplitude * exp(i*phase))
    wavelength: float # Meters (e.g., 632.8e-9)
    grid_spacing: float # Physical sample spacing in meters
    ground_truth_phase: np.ndarray # Known input phase map in radians
    ref_field: np.ndarray | None = None
    perturbation_meta: dict = field(default_factory=dict)


@dataclass
class HologramPacket:
    """Output from Pod 2 (Virtual Camera) -> Input to Pod 3."""

    hologram: np.ndarray # 2D noisy/quantized detector intensity
    wavelength: float # Meters
    pixel_pitch: float # Detector pixel pitch in meters
    z_nominal: float # Nominal defocus/propagation distance in meters
    ground_truth_phase: np.ndarray # Passed through for Pod 4 benchmarking
