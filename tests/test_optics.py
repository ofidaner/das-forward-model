"""Tests for the phi-OTDR optical forward model (das.physics.optics).

Sanity / limit / sign tests precede reference-value and end-to-end tests. There
is no published worked-example reference for the simulated DAS image, so correctness comes from physical limits, internal
consistency (the f-k slope must recover the speeds that went in), and the
fig-3b coating-curve port.
"""

import numpy as np
import pytest

from das.physics import acoustics, optics, wellbore as wb
from das.io.wellcase import load_named_case


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def test_cumtrapz_linear():
    x = np.linspace(0.0, 4.0, 9)
    out = optics._cumtrapz(np.ones_like(x), x)
    assert out[0] == 0.0
    assert out[-1] == pytest.approx(4.0)            # integral of 1 over [0,4]


def test_propagation_delay_constant_speed():
    md = np.linspace(0.0, 2000.0, 50)
    tau = optics.propagation_delay(md, speed=2000.0)
    assert tau[0] == 0.0
    assert np.all(np.diff(tau) > 0)                 # monotone increasing
    assert tau[-1] == pytest.approx(1.0)            # 2000 ft / 2000 ft/s


def test_propagation_delay_floors_zero_speed():
    md = np.linspace(0.0, 100.0, 10)
    tau = optics.propagation_delay(md, speed=0.0)   # must not divide by zero
    assert np.all(np.isfinite(tau))


# ---------------------------------------------------------------------------
# Fibre coupling: coating sensitivity (fig 3b), gauge factor, attenuation
# ---------------------------------------------------------------------------

def test_coating_sensitivity_monotone_and_endpoints():
    thin = optics.coating_sensitivity(optics._FIG3B_THICKNESS_UM[0])
    thick = optics.coating_sensitivity(optics._FIG3B_THICKNESS_UM[-1])
    assert thick > thin                             # thicker coating -> more sensitive
    # endpoints reproduce 10**(tabulated log10)
    assert thin == pytest.approx(10.0 ** optics._FIG3B_LOG10_SENS[0])
    assert thick == pytest.approx(10.0 ** optics._FIG3B_LOG10_SENS[-1])
    # ~3 decades of span across the curve
    assert thick / thin > 100.0


def test_coating_sensitivity_increasing_array():
    t = np.array([1.0, 10.0, 50.0, 120.0])
    s = optics.coating_sensitivity(t)
    assert np.all(np.diff(s) > 0)


def test_gauge_factor_positive_and_scales_with_length():
    g1 = optics.gauge_factor(10.0)
    g2 = optics.gauge_factor(20.0)
    assert g1 > 0
    assert g2 == pytest.approx(2.0 * g1)            # linear in L_G


def test_attenuation_two_way_decay():
    a = optics.attenuation_from_db_km(0.2)
    assert a > 0
    # 0.2 dB/km one-way -> round trip to ~4600 ft (~1.4 km) is a modest loss
    z = 4600.0
    twoway = np.exp(-2.0 * a * z)
    assert 0.7 < twoway < 0.95


# ---------------------------------------------------------------------------
# Source models (emission layer)
# ---------------------------------------------------------------------------

def test_background_source_uniform_in_depth():
    md = np.linspace(0.0, 3000.0, 60)
    src = optics.flow_noise_source(md, n_freqs=32)
    assert src.pathway == 1
    assert src.amplitude.shape == (60, 32)
    # depth-uniform: every row identical
    assert np.allclose(src.amplitude, src.amplitude[0][None, :])
    # red tilt: low frequencies carry more amplitude than high
    assert src.amplitude[0, 0] > src.amplitude[0, -1]


def test_perforation_source_peaks_at_clusters():
    md = np.linspace(0.0, 4000.0, 200)
    clusters = [1000.0, 3000.0]
    src = optics.perforation_cluster_source(md, clusters, width=30.0, n_freqs=16)
    assert src.pathway == 2
    depth_gain = src.amplitude.sum(axis=1)
    # emission near a cluster greatly exceeds emission far from any cluster
    near = depth_gain[np.argmin(np.abs(md - 1000.0))]
    far = depth_gain[np.argmin(np.abs(md - 2000.0))]
    assert near > 5.0 * far


def test_gas_onset_source_high_band_above_onset():
    md = np.linspace(0.0, 4000.0, 200)
    onset = 2000.0
    src = optics.gas_onset_source(md, onset_md=onset, n_freqs=40)
    assert src.pathway == 2
    high = src.freqs >= 120.0
    shallow = md < onset - 300.0                     # gas present (above onset)
    deep = md > onset + 300.0                        # single phase
    e_high_shallow = src.amplitude[np.ix_(shallow, high)].mean()
    e_high_deep = src.amplitude[np.ix_(deep, high)].mean()
    assert e_high_shallow > 3.0 * (e_high_deep + 1e-9)


def test_phase_transition_centroid_migrates_with_depth():
    md = np.linspace(0.0, 4000.0, 120)
    src = optics.phase_transition_source(md, transition_md=2000.0, n_freqs=40)
    centroid = (src.amplitude * src.freqs[None, :]).sum(axis=1) / src.amplitude.sum(axis=1)
    # shallow (small md) should have a higher spectral centroid than deep
    assert centroid[0] > centroid[-1]


# ---------------------------------------------------------------------------
# Acoustic field + f-k recovery (the V signature)
# ---------------------------------------------------------------------------

def _plane_wave(md, times, f0, v, direction):
    """cos(2 pi f0 (t -/+ z/v)): down (+ -> -z/v) or up (+z/v)."""
    sign = -1.0 if direction == "down" else +1.0
    z = md[:, None]
    t = times[None, :]
    return np.cos(2.0 * np.pi * f0 * (t + sign * z / v))


def test_fk_ridge_peaks_recovers_plane_wave_speeds():
    md = np.linspace(0.0, 2000.0, 200)
    times = np.linspace(0.0, 1.0, 512)
    dz, dt = md[1] - md[0], times[1] - times[0]
    down = _plane_wave(md, times, f0=50.0, v=2000.0, direction="down")
    up = _plane_wave(md, times, f0=50.0, v=1500.0, direction="up")
    pk_d = optics.fk_ridge_peaks(down, dz, dt)
    pk_u = optics.fk_ridge_peaks(up, dz, dt)
    assert pk_d["c_hat_down"] == pytest.approx(2000.0, rel=0.1)
    assert pk_u["c_hat_up"] == pytest.approx(-1500.0, rel=0.1)


def _top_tone_source(md, f0):
    """Single-frequency emitter at the top node only -> a clean down-going plane
    wave at c_plus (well-resolved k, no broadband low-k leakage)."""
    amp = np.zeros((md.size, 1))
    amp[0, 0] = 1.0
    phase = np.zeros((md.size, 1))
    return optics.SourceModel(md, np.array([f0]), amp, phase, "top tone", 1)


def test_acoustic_field_top_source_recovers_v_plus():
    md = np.linspace(0.0, 2000.0, 200)
    times = np.linspace(0.0, 1.0, 512)
    dz, dt = md[1] - md[0], times[1] - times[0]
    src = _top_tone_source(md, f0=50.0)
    field = optics.acoustic_strain_field(md, np.full_like(md, 2200.0),
                                         np.full_like(md, -2000.0), src, times)
    pk = optics.fk_ridge_peaks(field, dz, dt)
    assert pk["c_hat_down"] == pytest.approx(2200.0, rel=0.1)


def test_background_field_has_no_periodic_recurrence():
    # Jittered (non-comb) frequency grid keeps the synthetic noise aperiodic over
    # the window -> no spurious t0-referenced zero (white) strip in the image.
    md = np.linspace(0.0, 5000.0, 150)
    times = np.linspace(0.0, 1.0, 512)
    src = optics.flow_noise_source(md, f_max=60.0, n_freqs=40, seed=1)
    field = optics.acoustic_strain_field(md, np.full_like(md, 2000.0),
                                         np.full_like(md, -1800.0), src, times)
    rms = np.sqrt((field ** 2).mean())
    gap = np.sqrt(((field[:, 1:] - field[:, [0]]) ** 2).mean(axis=0))
    # Exclude the columns adjacent to t0 (trivially close by time continuity);
    # the old harmonic-comb recurrence sat at t = n_freqs/f_max = 0.667 s.
    interior = times[1:] >= 0.15
    assert gap[interior].min() > 0.5 * rms   # no interior column snaps back to t0


def test_default_freqs_not_a_harmonic_comb_when_seeded():
    f = optics._default_freqs(60.0, 40, seed=0)
    ratios = f / f[0]
    assert not np.allclose(ratios, np.round(ratios))   # broken off the comb


def test_fk_spectrum_axes_units():
    img = np.zeros((16, 32))
    k, f, mag = optics.fk_spectrum(img, dz=10.0, dt=0.01)
    assert k.shape == (16,)
    assert f.shape == (32,)
    assert mag.shape == (16, 32)
    # Nyquist wavenumber = 1/(2 dz) (on the negative side for even length).
    assert np.max(np.abs(k)) == pytest.approx(1.0 / (2.0 * 10.0), rel=1e-6)


# ---------------------------------------------------------------------------
# Rayleigh scatterers
# ---------------------------------------------------------------------------

def test_rayleigh_scatterers_in_range_sorted_reproducible():
    pos, refl = optics.rayleigh_scatterers(100.0, 900.0, 2000, seed=3)
    assert pos.shape == (2000,) and refl.shape == (2000,)
    assert np.all((pos >= 100.0) & (pos <= 900.0))
    assert np.all(np.diff(pos) >= 0)                 # sorted
    assert np.iscomplexobj(refl)
    pos2, _ = optics.rayleigh_scatterers(100.0, 900.0, 2000, seed=3)
    assert np.allclose(pos, pos2)                    # seed-reproducible


# ---------------------------------------------------------------------------
# Band energy (FBE)
# ---------------------------------------------------------------------------

def test_band_energy_tone_lands_in_its_band():
    times = np.linspace(0.0, 1.0, 1024)
    dt = times[1] - times[0]
    img = np.broadcast_to(np.sin(2.0 * np.pi * 30.0 * times), (5, times.size))
    e = optics.band_energy(img, dt, bands=[(0.0, 20.0), (20.0, 40.0), (40.0, 100.0)])
    assert e.shape == (5, 3)
    # 30 Hz tone -> middle band dominates
    assert np.all(e[:, 1] > e[:, 0]) and np.all(e[:, 1] > e[:, 2])


# ---------------------------------------------------------------------------
# End-to-end: simulate_das_image
# ---------------------------------------------------------------------------

def test_simulate_shapes_and_finite():
    md = np.linspace(0.0, 3000.0, 41)
    vp = np.full_like(md, 2400.0)
    vm = np.full_like(md, -2100.0)
    img = optics.simulate_das_image(md, vp, vm, n_depth=120, n_times=256,
                                    n_scatterers=3000)
    assert img.phase.shape == (120, 256)
    assert img.amplitude.shape == (120, 256)
    assert img.strain.shape == (120, 256)
    assert img.md.shape == (120,) and img.time.shape == (256,)
    for arr in (img.phase, img.amplitude, img.strain):
        assert np.all(np.isfinite(arr))


def test_simulate_zero_source_gives_static_phase():
    md = np.linspace(0.0, 2000.0, 40)
    grid = np.linspace(md.min(), md.max(), 100)
    quiet = optics.flow_noise_source(grid, n_freqs=16)
    quiet.amplitude[:] = 0.0                          # no emission -> no strain
    img = optics.simulate_das_image(md, np.full_like(md, 2000.0),
                                    np.full_like(md, -1800.0), source=quiet,
                                    n_depth=100, n_times=128, n_scatterers=3000)
    # static fibre speckle only: recovered phase (referenced to t0) ~ 0.
    assert np.max(np.abs(img.phase)) < 1e-6


def test_simulate_source_drives_phase_variation():
    md = np.linspace(0.0, 2000.0, 40)
    img = optics.simulate_das_image(md, np.full_like(md, 2000.0),
                                    np.full_like(md, -1800.0), n_depth=120,
                                    n_times=256, n_scatterers=4000)
    assert img.phase.std() > 1e-3                     # background noise modulates phase


def test_simulate_strain_fk_has_downgoing_energy():
    md = np.linspace(0.0, 2500.0, 40)
    grid = np.linspace(md.min(), md.max(), 300)
    # Single down-going tone from the top -> the strain image f-k recovers c_plus.
    src = _top_tone_source(grid, f0=50.0)
    img = optics.simulate_das_image(md, np.full_like(md, 2500.0),
                                    np.full_like(md, -1200.0), source=src,
                                    n_depth=300, n_times=512, n_scatterers=5000)
    dz = img.md[1] - img.md[0]
    dt = img.time[1] - img.time[0]
    pk = optics.fk_ridge_peaks(img.strain, dz, dt)
    assert pk["c_hat_down"] == pytest.approx(2500.0, rel=0.15)


def test_simulate_rejects_mismatched_source_grid():
    md = np.linspace(0.0, 2000.0, 40)
    bad = optics.flow_noise_source(np.linspace(0.0, 2000.0, 17))   # wrong size
    with pytest.raises(ValueError):
        optics.simulate_das_image(md, np.full_like(md, 2000.0),
                                  np.full_like(md, -1800.0), source=bad,
                                  n_depth=100)


def test_gas_onset_type_curve_high_band_front():
    """Pathway-2 type curve: gas onset -> high-band FBE energy above the onset."""
    md = np.linspace(0.0, 4000.0, 40)
    grid = np.linspace(md.min(), md.max(), 200)
    onset = 2000.0
    src = optics.gas_onset_source(grid, onset_md=onset, n_freqs=40)
    img = optics.simulate_das_image(md, np.full_like(md, 2200.0),
                                    np.full_like(md, -2000.0), source=src,
                                    n_depth=200, n_times=512, n_scatterers=5000)
    dt = img.time[1] - img.time[0]
    e = optics.band_energy(img.strain, dt, bands=[(120.0, 200.0)])[:, 0]
    shallow = img.md < onset - 300.0
    deep = img.md > onset + 300.0
    assert e[shallow].mean() > e[deep].mean()         # high-band front above onset


# ---------------------------------------------------------------------------
# Integration: flow model -> acoustic model -> optical/readout model
# ---------------------------------------------------------------------------

def test_end_to_end_from_solved_wellbore():
    case = load_named_case("sagar1991")
    sol = wb.solve(case)
    prof = acoustics.sound_speed_profile(sol, case.fluids, case.completion)
    img = optics.simulate_das_image(prof.md, prof.c_plus, prof.c_minus,
                                    n_depth=150, n_times=256, n_scatterers=4000)
    assert img.phase.shape == (150, 256)
    assert np.all(np.isfinite(img.phase))
    assert img.source_label == "background flow noise"


# ---------------------------------------------------------------------------
# Slant-stack velocity spectrum + phase-noise V-slope recovery
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def constant_v_image():
    """Simulated DAS image for a known constant v+/- (slight advection asymmetry).
    f_max kept under the spatial Nyquist c_t/(2 dz) for the grid."""
    md = np.linspace(0.0, 5000.0, 300)
    vp, vm = 2008.0, -1992.0          # advection = +8 ft/s
    src = optics.flow_noise_source(md, f_max=40.0, n_freqs=40,
                                   slope_db_per_decade=-4.0, seed=1)
    img = optics.simulate_das_image(md, np.full_like(md, vp), np.full_like(md, vm),
                                    source=src, n_depth=300, n_times=512,
                                    t_max=1.0, seed=1)
    return img, vp, vm


def test_slant_stack_recovers_constant_velocity(constant_v_image):
    img, vp, vm = constant_v_image
    dz, dt = img.md[1] - img.md[0], img.time[1] - img.time[0]
    rec = optics.estimate_ridge_speeds(img.phase, dz, dt, c_max=4000.0)
    assert rec["c_hat_down"] == pytest.approx(vp, rel=0.03)
    assert rec["c_hat_up"] == pytest.approx(vm, rel=0.03)


def test_slant_stack_less_biased_than_single_bin(constant_v_image):
    # The slant-stack integrates the whole ridge -> beats the single-bin argmax,
    # which carries a ~15% (k,f) discretisation bias even with no noise.
    img, vp, _ = constant_v_image
    dz, dt = img.md[1] - img.md[0], img.time[1] - img.time[0]
    slant = optics.estimate_ridge_speeds(img.phase, dz, dt, c_max=4000.0)["c_hat_down"]
    single = optics.fk_ridge_peaks(img.phase, dz, dt)["c_hat_down"]
    assert abs(slant - vp) < abs(single - vp)


def test_phase_and_strain_share_fk_velocity(constant_v_image):
    # The optical readout is a depth-domain linear map of the strain, so it
    # preserves the f = v k ridge: the V recovers from the measured PHASE, not
    # only the clean strain.
    img, vp, _ = constant_v_image
    dz, dt = img.md[1] - img.md[0], img.time[1] - img.time[0]
    v_phase = optics.estimate_ridge_speeds(img.phase, dz, dt, c_max=4000.0)["c_hat_down"]
    v_strain = optics.estimate_ridge_speeds(img.strain, dz, dt, c_max=4000.0)["c_hat_down"]
    assert v_phase == pytest.approx(v_strain, rel=0.02)


def test_add_phase_noise_hits_target_snr(constant_v_image):
    img, _, _ = constant_v_image
    noisy = optics.add_phase_noise(img.phase, snr_db=6.0, seed=3)
    resid = noisy - img.phase
    snr_meas = 20.0 * np.log10(np.std(img.phase) / np.std(resid))
    assert snr_meas == pytest.approx(6.0, abs=0.5)


def test_recovery_robust_to_white_noise_at_moderate_snr(constant_v_image):
    # f-k slant-stack is matched-filter-like: white phase noise spreads over all
    # (k,f) bins, so the V survives well into negative SNR.
    img, vp, _ = constant_v_image
    dz, dt = img.md[1] - img.md[0], img.time[1] - img.time[0]
    noisy = optics.add_phase_noise(img.phase, snr_db=0.0, seed=7)
    rec = optics.estimate_ridge_speeds(noisy, dz, dt, c_max=4000.0)
    assert rec["c_hat_down"] == pytest.approx(vp, rel=0.03)


def test_estimate_ridge_speeds_on_solved_profile():
    case = load_named_case("sagar1991")
    sol = wb.solve(case)
    prof = acoustics.sound_speed_profile(sol, case.fluids, case.completion)
    n_depth = 600
    grid = np.linspace(prof.md.min(), prof.md.max(), n_depth)
    src = optics.flow_noise_source(grid, f_max=30.0, n_freqs=40, seed=1)
    img = optics.simulate_das_image(prof.md, prof.c_plus, prof.c_minus,
                                    source=src, n_depth=n_depth, n_times=512, seed=1)
    dz, dt = img.md[1] - img.md[0], img.time[1] - img.time[0]
    rec = optics.estimate_ridge_speeds(img.phase, dz, dt, c_max=6000.0)
    # Depth-varying v+/- -> the recovered slope sits within the profile's range.
    assert prof.c_plus.min() <= rec["c_hat_down"] <= prof.c_plus.max() * 1.2
    assert rec["c_hat_up"] < 0.0 and np.isfinite(rec["c_hat_up"])


# ---------------------------------------------------------------------------
# Convected (pseudo-sound) strain field
# ---------------------------------------------------------------------------
# Sampling per the docstring fence: u_c = 10 ft/s, f_max = 0.5 Hz needs
# dz < 10 ft; the grids below use dz ~ 2 ft and a record long enough for
# several transport crossings.

def _convected_case(corcos_alpha, seed=5):
    md = np.linspace(0.0, 400.0, 200)
    u_c = np.full(md.size, 10.0)
    src = optics.flow_noise_source(md, f_max=0.5, n_freqs=16, seed=seed)
    times = np.linspace(0.0, 60.0, 240)
    field = optics.convected_strain_field(md, u_c, src, times,
                                          corcos_alpha=corcos_alpha)
    dz, dt = md[1] - md[0], times[1] - times[0]
    return field, dz, dt


def test_convected_field_ridge_at_convection_speed():
    field, dz, dt = _convected_case(corcos_alpha=0.05)
    v = np.linspace(2.0, 30.0, 120)
    E = optics.slant_stack(field, dz, dt, v)
    assert v[np.argmax(E)] == pytest.approx(10.0, rel=0.2)


def test_convected_field_is_one_directional():
    field, dz, dt = _convected_case(corcos_alpha=0.05)
    v = np.linspace(2.0, 30.0, 60)
    E_down = optics.slant_stack(field, dz, dt, v)       # flow_sign=+1
    E_up = optics.slant_stack(field, dz, dt, -v)
    assert E_down.max() > 5.0 * E_up.max()


def test_convected_field_coherence_decay_blurs_ridge():
    v = np.linspace(2.0, 30.0, 60)
    sharp, dz, dt = _convected_case(corcos_alpha=0.0)
    blurred, _, _ = _convected_case(corcos_alpha=0.6)
    E_sharp = optics.slant_stack(sharp, dz, dt, v)
    E_blur = optics.slant_stack(blurred, dz, dt, v)
    contrast_sharp = E_sharp.max() / np.median(E_sharp)
    contrast_blur = E_blur.max() / np.median(E_blur)
    assert contrast_sharp > contrast_blur


def test_convected_field_finite_and_nonzero():
    field, _, _ = _convected_case(corcos_alpha=0.12)
    assert np.all(np.isfinite(field)) and np.any(field != 0.0)
