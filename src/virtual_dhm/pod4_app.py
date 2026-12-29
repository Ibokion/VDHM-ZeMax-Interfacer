import numpy as np
import streamlit as st
import plotly.graph_objects as go
from skimage.metrics import structural_similarity as ssim
from pod1_zemax import export_zemax_wavefront
from pod2_detector import simulate_detector
from pod3_reconstruct import reconstruct_phase


st.set_page_config(page_title="Virtual DHM Suite", layout="wide")
st.title("Hybrid Zemax + Python Virtual Digital Holographic Microscope")

# Sidebar Controls
st.sidebar.header("Virtual Optical & Camera Controls")
defocus_mm = st.sidebar.slider("Sample Defocus z (mm)", 5.0, 30.0, 15.0, step=1.0)
tilt_deg = st.sidebar.slider("Off-Axis Reference Tilt (deg)", 0.8, 2.2, 1.4, step=0.1)
photon_budget = st.sidebar.slider("Laser Intensity (Photons/px)", 20, 220, 180, step=10)
read_noise = st.sidebar.slider("Camera Read Noise (e-)", 0.0, 15.0, 2.5, step=0.5)
use_autofocus = st.sidebar.checkbox("Enable Digital Autofocus", value=True)

# Run End-to-End Pipeline (Pod 1 -> Pod 2 -> Pod 3)
wf_pkt = export_zemax_wavefront(zmx_path=None, defocus_m=defocus_mm * 1e-3)
holo_pkt = simulate_detector(
    wf_pkt,
    tilt_deg=(tilt_deg, tilt_deg),
    photon_budget=photon_budget,
    read_noise_std=read_noise
)
rec_phase, z_found = reconstruct_phase(holo_pkt, autofocus=use_autofocus)

# Quantitative Benchmarks (Pod 4)
gt = holo_pkt.ground_truth_phase
rmse_pct = 100.0 * np.sqrt(np.mean((rec_phase - gt)**2)) / (np.max(gt) - np.min(gt))
ssim_val = ssim(gt, rec_phase, data_range=gt.max() - gt.min())
m1, m2, m3 = st.columns(3)
m1.metric("Phase RMSE (%)", f"{rmse_pct:.2f}%", delta="Target < 5.0%", delta_color="inverse")
m2.metric("Structural Similarity (SSIM)", f"{ssim_val:.3f}")
m3.metric("Autofocus Depth Found", f"{z_found * 1e3:.2f} mm", delta=f"True: {defocus_mm:.2f} mm")

# Interactive Visuals
c1, c2 = st.columns(2)
with c1:
    st.subheader("Raw Detector Hologram (Pod 2 Output)")
    st.image(
        holo_pkt.hologram / holo_pkt.hologram.max(),
        clamp=True,
        use_container_width=True
    )
with c2:
    st.subheader("Reconstructed 3D Cell Phase Map (Pod 3 Output)")
    step = 4 # Downsample for smooth browser rendering
    fig = go.Figure(data=[go.Surface(z=rec_phase[::step, ::step], colorscale="Viridis")])
    fig.update_layout(height=450, margin=dict(l=0, r=0, b=0, t=10))
    st.plotly_chart(fig, use_container_width=True)