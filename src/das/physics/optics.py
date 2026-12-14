r"""Optics: the phi-OTDR forward model that turns the acoustic state
(``acoustics``) into a *simulated DAS image*.

The acoustic model (``acoustics``) gives, at every depth, the advected wave speeds
``c_plus``/``c_minus`` and the mixture sound speed. This optical/readout model
does two things with that:

  1. **Emission + propagation** (the acoustic field). A flow-noise *source* emits
     a broadband disturbance that propagates up at ``|c_minus|`` and down at
     ``c_plus``. Because those speeds vary with depth (via holdup -> Wood ->
     Korteweg), the disturbance arrives at the fibre with depth-dependent delay;
     in the (k, f) image this is the V-shaped signature whose two slopes are
     exactly ``c_plus`` and ``c_minus`` -- the quantity an inverse would fit.

  2. **phi-OTDR readout** (the optical chain). The strain the fibre feels is
     converted to optical phase, and the phase is read out the way a real
     distributed-acoustic interrogator does it: coherent Rayleigh backscatter
     from discrete scatterers, two-way optical attenuation ``e^{-2 a z}``, and a
     gauge-length differential. This reproduces gauge-length averaging and the
     speckle/fading that give real DAS images their texture.

Two source pathways:

  * **Pathway 1 -- regime -> propagation** (used in the paper). Regime enters
    only through the propagation speeds ``c_plus(z)``/``c_minus(z)``; the source
    is a generic broadband background (``flow_noise_source`` -- the modernised
    "river noise"). The f-k slopes carry the flow information.
  * **Pathway 2 -- regime -> emission** (illustrative, for future inverse work). Different
    flow phenomena *emit* different spectra at different depths: gas breakout =
    high-band bursts, per-cluster inflow = localised broadband apexes, a phase
    transition = a band shift across a depth. The scenario source constructors
    (``gas_onset_source``, ``perforation_cluster_source``,
    ``phase_transition_source``) are crude **DAS "type curves"** -- an
    if-this-happens-then-DAS-shows-that lookup the forward model makes legible.
    These are flagged illustrative throughout; the paper uses the background.

Units: MD, gauge length, wall thickness in ft (consistent with ``das.physics``);
velocities ft/s; optical wavelength in m and attenuation in dB/km (optics is
natively SI) -- conversions are done at the one place they are needed. The
absolute optical-phase scale is a **lumped coupling scalar** (the right modelling
choice here: fluid -> tubing -> annulus -> cement
-> fibre strain transfer has no clean closed form downhole). ``gauge_factor`` and
``coating_sensitivity`` expose the physical pieces for those who want to calibrate
it, but only their *relative* variation is load-bearing here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# --- optical constants (SI where natural) ---------------------------------
REFRACTIVE_INDEX_FIBER = 1.468       # silica core index n
LASER_WAVELENGTH_M = 1550.0e-9       # standard DAS interrogator wavelength, m
PHOTOELASTIC_FACTOR = 0.78           # xi = (1 - p_e) for silica (strain-optic)
FIBER_ATTENUATION_DB_KM = 0.20       # single-mode fibre loss at 1550 nm, dB/km
FT_PER_M = 3.280839895

# Defaults for the optical readout geometry.
DEFAULT_COATING_THICKNESS_UM = 100.0  # compliant-coating thickness (fig 3b)
DEFAULT_GAUGE_LENGTH_FT = 32.8        # ~10 m, a typical DAS gauge length

# Wellbore-relevant acoustic band: default source upper edge, 200 Hz.
DEFAULT_FMAX_HZ = 200.0

# fig 3b of SPE-187415 (digitised): compliant-coating thickness [um] vs
# log10 of the pressure-to-fractional-phase sensitivity d(phi)/(phi dP)
# [(dyn/cm^2)^-1]. Thicker coating -> more pressure strain reaches the fibre, so
# the sensitivity climbs ~3 decades. The absolute units of that figure are
# ambiguous (the lumped strain-transfer scalar carries the calibration), so only
# the *shape* / relative coating dependence is used downstream.
_FIG3B_THICKNESS_UM = np.array([
    0.224950072, 1.702568278, 3.777644919, 6.603742384, 8.683703713,
    11.92072558, 14.39939959, 17.45721446, 21.86228741, 25.51023368,
    30.51032272, 36.48215944, 45.36313332, 60.44277664, 70.5052345,
    80.18363375, 91.02764174, 102.6483152, 115.6272372, 126.28349, 139.8501011,
])
_FIG3B_LOG10_SENS = np.array([
    -2.736220472, -2.452755906, -2.230708661, -1.914173228, -1.711023622,
    -1.484251969, -1.323622047, -1.153543307, -0.945669291, -0.808661417,
    -0.652755906, -0.506299213, -0.364566929, -0.203937008, -0.133070866,
    -0.076377953, -0.029133858, 0.013385827, 0.051181102, 0.07480315,
    0.088976378,
])


def _cumtrapz(y, x):
    """Cumulative trapezoidal integral of ``y`` over ``x``; returns an array the
    same length as ``x`` with a leading 0 (no scipy dependency)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    dcum = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])
    return dcum


# ===========================================================================
# Acoustic source models (emission layer)
# ===========================================================================

@dataclass
class SourceModel:
    """A flow-noise emission field on a depth grid.

    The disturbance is a sum of frequency components; ``amplitude[z, f]`` is how
    strongly depth ``z`` emits component ``freqs[f]``, and ``phase[z, f]`` is the
    (usually random) launch phase. A depth that emits a localised event (a
    perforation inflow, a gas-breakout point) has ``amplitude`` peaked there;
    uniform background noise is flat in ``z``.

    Attributes
    ----------
    md : ndarray [nz]      depth grid, ft (shared with the field it drives)
    freqs : ndarray [nf]   emitted frequencies, Hz
    amplitude : ndarray [nz, nf]   emission amplitude per (depth, frequency)
    phase : ndarray [nz, nf]       launch phase per (depth, frequency), rad
    label : str            human label (shown on type-curve figures)
    pathway : int          1 = generic background (the paper); 2 = regime-dependent
                           emission scenario (illustrative)
    """

    md: np.ndarray
    freqs: np.ndarray
    amplitude: np.ndarray
    phase: np.ndarray
    label: str = "source"
    pathway: int = 1


def _default_freqs(f_max=DEFAULT_FMAX_HZ, n_freqs=48, seed=None, jitter_frac=0.35):
    """Frequency grid for a source: ``n_freqs`` lines up to ``f_max`` (DC excluded).

    With a ``seed``, each line is randomly jittered by up to ``+/- jitter_frac``
    of the line spacing. A plain ``linspace`` is a **harmonic comb** -- every line
    an integer multiple of the fundamental ``f_max/n_freqs`` -- which makes the
    synthesized field *exactly periodic* with period ``n_freqs/f_max``; with the
    image referenced to t0 that periodicity shows up as a spurious zero-phase
    (white) recurrence strip. Real flow noise is a continuum, so non-commensurate
    lines (the jittered grid) keep the synthetic record aperiodic over the
    display window. Single-tone sources bypass this (they pass an explicit freq)."""
    spacing = f_max / n_freqs
    base = np.linspace(spacing, f_max, n_freqs)
    if seed is None:
        return base
    offs = np.random.default_rng(seed + 9973).uniform(-jitter_frac, jitter_frac, n_freqs)
    return np.sort(np.clip(base + offs * spacing, 0.25 * spacing, f_max))


def _random_phase(shape, seed):
    return np.random.default_rng(seed).uniform(0.0, 2.0 * np.pi, size=shape)


def _spectral_shape(freqs, slope_db_per_decade):
    """Power-law spectrum amplitude: ``A(f) ~ (f/f0)^(slope/20)`` (slope in dB per
    decade of *power*; negative = redder/low-frequency-weighted flow noise)."""
    freqs = np.asarray(freqs, dtype=float)
    f0 = freqs[0]
    return (freqs / f0) ** (slope_db_per_decade / 20.0)


def flow_noise_source(md, f_max=DEFAULT_FMAX_HZ, n_freqs=48,
                      slope_db_per_decade=-6.0, level=1.0, seed=0):
    """**Background flow noise** (the paper's default) -- the modernised "river noise".

    Broadband, depth-uniform emission with a gentle low-frequency-weighted roll
    off (``slope_db_per_decade < 0``, typical of turbulent flow noise). This is
    the generic Pathway-1 source: it carries no regime information of its own, so
    the flow signature in the image comes entirely from the depth-varying
    propagation speeds ``c_plus``/``c_minus``. The spectrum is parameterised and reproducible.

    Parameters
    ----------
    md : array_like        depth grid, ft.
    f_max : float          upper band edge, Hz.
    n_freqs : int          number of frequency lines.
    slope_db_per_decade : float   spectral tilt (negative = redder).
    level : float          overall amplitude scale.
    seed : int             RNG seed for the random launch phases.
    """
    md = np.asarray(md, dtype=float)
    freqs = _default_freqs(f_max, n_freqs, seed=seed)
    spec = level * _spectral_shape(freqs, slope_db_per_decade)
    amplitude = np.broadcast_to(spec, (md.size, freqs.size)).astype(float).copy()
    phase = _random_phase((md.size, freqs.size), seed)
    return SourceModel(md, freqs, amplitude, phase, label="background flow noise",
                       pathway=1)


def _depth_window(md, center, width):
    """Gaussian depth window centred at ``center`` with std ``width`` (ft)."""
    md = np.asarray(md, dtype=float)
    return np.exp(-0.5 * ((md - center) / width) ** 2)


def perforation_cluster_source(md, cluster_mds, width=40.0, f_max=DEFAULT_FMAX_HZ,
                               n_freqs=48, slope_db_per_decade=-6.0, level=1.0,
                               seed=0, background=0.05):
    """**Multi-stage / multi-perforation inflow** (illustrative Pathway-2 type curve).

    Each cluster in ``cluster_mds`` is a localised broadband emitter (fluid
    entering the wellbore at a perforation): the emission amplitude is a sum of
    Gaussian depth windows, one per cluster, on top of a faint uniform
    background. In the image each cluster becomes a V-apex (a chevron) at its
    depth -- the type-curve answer to "what does a producing/injecting cluster
    look like on DAS, and which clusters are live?".

    Parameters
    ----------
    cluster_mds : array_like   depths of the active clusters, ft.
    width : float              cluster acoustic footprint (Gaussian std), ft.
    background : float         uniform floor as a fraction of ``level``.
    """
    md = np.asarray(md, dtype=float)
    freqs = _default_freqs(f_max, n_freqs, seed=seed)
    spec = level * _spectral_shape(freqs, slope_db_per_decade)
    depth_gain = np.full(md.size, background, dtype=float)
    for c in np.atleast_1d(cluster_mds):
        depth_gain = depth_gain + _depth_window(md, c, width)
    amplitude = depth_gain[:, None] * spec[None, :]
    phase = _random_phase((md.size, freqs.size), seed)
    return SourceModel(md, freqs, amplitude, phase,
                       label="per-cluster inflow", pathway=2)


def gas_onset_source(md, onset_md, width=120.0, low_band=(0.0, 60.0),
                     high_band=(120.0, DEFAULT_FMAX_HZ), f_max=DEFAULT_FMAX_HZ,
                     n_freqs=48, level=1.0, contrast=8.0, seed=0):
    """**Onset of free gas / bubble breakout** (illustrative Pathway-2 type curve).

    Working hypothesis: gas discharge / bubble formation
    radiates **high-band** energy. Above ``onset_md`` (gas present) the emission
    is shifted into ``high_band`` by a factor ``contrast``; below it (single
    phase) the spectrum is low-band only. The DAS signature is a high-band energy
    front that switches on at the bubble-point depth -- the type-curve answer to
    "where does gas break out, and how does it read in the frequency bands?".

    Parameters
    ----------
    onset_md : float    depth above which free gas is present, ft.
    width : float       transition softness (Gaussian std about onset), ft.
    low_band, high_band : (lo, hi) Hz   the two band edges.
    contrast : float    high-band boost factor where gas is present.
    """
    md = np.asarray(md, dtype=float)
    freqs = _default_freqs(f_max, n_freqs, seed=seed)
    # Smooth 0->1 ramp that is 1 above the onset (shallower = smaller MD).
    gas_fraction = 0.5 * (1.0 - np.tanh((md - onset_md) / width))  # ~1 above onset
    low_mask = ((freqs >= low_band[0]) & (freqs <= low_band[1])).astype(float)
    high_mask = ((freqs >= high_band[0]) & (freqs <= high_band[1])).astype(float)
    base = low_mask[None, :] * np.ones((md.size, 1))
    boost = contrast * gas_fraction[:, None] * high_mask[None, :]
    amplitude = level * (base + boost)
    phase = _random_phase((md.size, freqs.size), seed)
    return SourceModel(md, freqs, amplitude, phase,
                       label="gas onset (high-band burst)", pathway=2)


def phase_transition_source(md, transition_md, width=150.0,
                            f_max=DEFAULT_FMAX_HZ, n_freqs=48, level=1.0, seed=0):
    """**Phase transition across a depth** (illustrative Pathway-2 type curve).

    The emitted band glides from low (below the transition) to high (above it) as
    the fluid crosses a phase boundary (e.g. the bubble point). The signature is a
    spectral centroid that migrates with depth -- the type-curve answer to "what
    does a bubble-point crossing look like on a continuous DAS/SOS profile?".
    """
    md = np.asarray(md, dtype=float)
    freqs = _default_freqs(f_max, n_freqs, seed=seed)
    # centroid sweeps from ~0.2 f_max (deep) to ~0.9 f_max (shallow)
    frac = 0.5 * (1.0 - np.tanh((md - transition_md) / width))     # ~1 above
    centroid = (0.2 + 0.7 * frac) * f_max
    bw = 0.25 * f_max
    amplitude = level * np.exp(-0.5 * ((freqs[None, :] - centroid[:, None]) / bw) ** 2)
    phase = _random_phase((md.size, freqs.size), seed)
    return SourceModel(md, freqs, amplitude, phase,
                       label="phase transition (band glide)", pathway=2)


# ===========================================================================
# Acoustic field: distributed emission propagated at c_plus / c_minus
# ===========================================================================

def propagation_delay(md, speed):
    """Cumulative one-way travel time tau(z) = integral_0^z dz'/|speed| [s].

    ``md`` in ft, ``speed`` in ft/s; monotone increasing from 0 at the top node.
    A small floor on ``|speed|`` guards the gas-rich corner where ``c_minus`` ->
    0 (Mach -> 1, outside the homogeneous validity envelope -- see ``acoustics``)."""
    md = np.asarray(md, dtype=float)
    speed = np.broadcast_to(np.maximum(np.abs(np.asarray(speed, dtype=float)), 1e-6),
                            md.shape)
    return _cumtrapz(1.0 / speed, md)


def acoustic_strain_field(md, c_plus, c_minus, source, times):
    r"""Acoustic strain field eps(z, t) [nz, nt] from a distributed source.

    Every source depth ``z_s`` launches its spectrum in both directions; a
    component arriving at observation depth ``z`` is delayed by the travel time
    along the path, **down at ``c_plus`` for ``z`` below ``z_s`` and up at
    ``|c_minus|`` for ``z`` above ``z_s``**:

        eps(z, t) = Re sum_f [ sum_{z_s} A(z_s,f) e^{i psi(z_s,f)}
                               e^{-i 2 pi f T(z_s -> z)} ] e^{i 2 pi f t}

    with ``T`` built from cumulative travel times so it costs ``O(nz nf)`` per
    frequency (the sources are collapsed into a per-(depth,freq) phasor before
    the time loop). Down-going energy lands on the ``+c_plus`` slope of the (k,f)
    image, up-going on the ``-|c_minus|`` slope -- together the V signature.

    Parameters
    ----------
    md : array_like [nz]       depth grid, ft (must match ``source.md``).
    c_plus, c_minus : [nz]     advected wave speeds, ft/s (``acoustics``).
    source : SourceModel       emission field on the same grid.
    times : array_like [nt]    output time samples, s.
    """
    md = np.asarray(md, dtype=float)
    times = np.asarray(times, dtype=float)
    freqs = source.freqs
    A = source.amplitude            # [nz, nf]
    psi = source.phase              # [nz, nf]

    cd = propagation_delay(md, c_plus)    # cumulative down-time, [nz]
    cu = propagation_delay(md, c_minus)   # cumulative up-time,  [nz]

    # Travel time T[obs, src]: obs deeper than src -> down at c_plus; obs
    # shallower -> up at |c_minus|; equal -> 0. All non-negative.
    obs = np.arange(md.size)[:, None]
    src = np.arange(md.size)[None, :]
    down = cd[:, None] - cd[None, :]      # valid where obs > src
    up = cu[None, :] - cu[:, None]        # valid where obs < src
    T = np.where(obs > src, down, np.where(obs < src, up, 0.0))   # [obs, src]

    # Collapse sources into a per-(obs, freq) complex amplitude.
    src_phasor = A * np.exp(1j * psi)     # [src, nf]
    field = np.zeros((md.size, times.size), dtype=float)
    for fi, f in enumerate(freqs):
        # S[obs] = sum_src src_phasor[src,fi] * exp(-i 2 pi f T[obs,src])
        prop = np.exp(-1j * 2.0 * np.pi * f * T)          # [obs, src]
        S = prop @ src_phasor[:, fi]                       # [obs]
        field += np.real(S[:, None] * np.exp(1j * 2.0 * np.pi * f * times)[None, :])
    return field


def convected_strain_field(md, u_c, source, times, corcos_alpha=0.12,
                           flow_sign=1):
    r"""Convected (non-acoustic, pseudo-sound) strain field eps(z, t) [nz, nt].

    The turbulent wall-pressure pattern is not only radiated acoustically at
    v+/-; the pattern itself is *carried past the fibre* by the flow at the
    convection velocity ``u_c ~ 0.7 j``.
    In the (k, f) plane this puts energy on a **slow ridge at slope u_c** --
    steep in k, distinct from the acoustic V at +/-c_t -- and because
    u_c ~ ft/s it is a *direct* flow-rate observable, unlike the sub-resolution
    v+/- asymmetry.

    Transport is one-directional (downstream only, ``flow_sign`` = +1 toward
    increasing MD e.g. injection, -1 toward decreasing MD e.g. production) and
    loses coherence as eddies decorrelate. The Corcos (1963) longitudinal
    coherence ``exp(-alpha_1 w dz / U_c)`` = ``exp(-alpha_1 w dT)`` is applied
    per frequency over the transport delay dT (``corcos_alpha`` ~ 0.11-0.12).

    **Sampling fences (read before use):**

    * spatial Nyquist: the convected wavelength is ``u_c / f``, so the depth
      grid must satisfy ``dz < u_c / (2 f_max)`` -- at u_c ~ 10 ft/s and
      dz ~ 10 ft that means f_max well below 1 Hz. This is physical, not a
      code limit: on real DAS the gauge length filters convected wavelengths
      below L_G the same way, which is why the convective-ridge rate
      observable lives in the **sub-Hz band** (the mechanistic reason the 2018
      "low band tracks flow rate" hypothesis reads rate at low frequency).
      Build the driving ``source`` with an appropriately low ``f_max``.
    * the record must span several transport crossings for a sharp ridge:
      ``t_max >> span / u_c``.

    Parameters
    ----------
    md : array_like [nz]       depth grid, ft (must match ``source.md``).
    u_c : array_like [nz]      convection speed magnitude, ft/s.
    source : SourceModel       emission field on the same grid (band-limited per the fence above).
    times : array_like [nt]    output time samples, s.
    corcos_alpha : float       longitudinal coherence-decay coefficient.
    flow_sign : int            +1 = transport toward increasing MD, -1 = toward
                               decreasing MD.
    """
    md = np.asarray(md, dtype=float)
    times = np.asarray(times, dtype=float)
    freqs = source.freqs
    A = source.amplitude            # [nz, nf]
    psi = source.phase              # [nz, nf]

    tau = propagation_delay(md, u_c)          # cumulative transport time [nz]
    obs = np.arange(md.size)[:, None]
    src = np.arange(md.size)[None, :]
    if flow_sign >= 0:
        T = tau[:, None] - tau[None, :]       # valid where obs >= src
        valid = obs >= src
    else:
        T = tau[None, :] - tau[:, None]       # valid where obs <= src
        valid = obs <= src
    T = np.where(valid, T, 0.0)

    src_phasor = A * np.exp(1j * psi)         # [src, nf]
    field = np.zeros((md.size, times.size), dtype=float)
    for fi, f in enumerate(freqs):
        w = 2.0 * np.pi * f
        prop = np.where(valid, np.exp(-corcos_alpha * w * T) *
                        np.exp(-1j * w * T), 0.0)          # [obs, src]
        S = prop @ src_phasor[:, fi]                        # [obs]
        field += np.real(S[:, None] * np.exp(1j * w * times)[None, :])
    return field


# ===========================================================================
# Fibre coupling (strain -> optical phase)
# ===========================================================================

def coating_sensitivity(thickness_um):
    """Pressure-to-fractional-phase sensitivity d(phi)/(phi dP) from fig 3b.

    Log-linear interpolation of the digitised SPE-187415 Fig 3b curve, clamped to
    the tabulated range. Returns the sensitivity in ``(dyn/cm^2)^-1`` (the figure
    units); thicker compliant coatings transfer more pressure strain to the fibre,
    so the value rises ~3 decades from sub-um to ~140 um coatings. Only the
    *relative* coating dependence feeds the lumped coupling."""
    t = np.asarray(thickness_um, dtype=float)
    log_sens = np.interp(t, _FIG3B_THICKNESS_UM, _FIG3B_LOG10_SENS)
    return 10.0 ** log_sens


def gauge_factor(L_G_ft, n=REFRACTIVE_INDEX_FIBER,
                 wavelength_m=LASER_WAVELENGTH_M, photoelastic=PHOTOELASTIC_FACTOR):
    """DAS strain -> differential-phase gauge factor (4 pi n / lambda) xi L_G [rad]
    (the gauge factor of paper Eq. 11).

    The standard distributed-acoustic relation ``dphi = (4 pi n / lambda) xi L_G
    eps`` (Hartog 2017): the round-trip optical phase change a gauge of length
    ``L_G`` returns per unit axial fibre strain. Provided for physical
    calibration; the simulator lumps it (with the strain-transfer and coating
    factors) into one coupling scalar, since the downhole transfer has no clean
    closed form."""
    L_G_m = L_G_ft / FT_PER_M
    return 4.0 * np.pi * n * photoelastic * L_G_m / wavelength_m


def attenuation_from_db_km(db_per_km=FIBER_ATTENUATION_DB_KM):
    """Optical *amplitude* attenuation coefficient a [1/ft] from fibre loss in
    dB/km (power). Field amplitude ~ e^{-a z}; backscatter sees the round trip
    ``e^{-2 a z}``. Uses ``dB = (20/ln10) a L``."""
    a_per_m = db_per_km * np.log(10.0) / (20.0 * 1000.0)
    return a_per_m / FT_PER_M


# ===========================================================================
# phi-OTDR coherent Rayleigh backscatter
# ===========================================================================

def rayleigh_scatterers(md_min, md_max, n_scatterers, seed=0):
    """Frozen discrete Rayleigh scatterers along the fibre (the fixed complex
    reflectivities r_i e^{i phi_i} of paper Eq. 12).

    Returns ``(positions [ns], reflectivity [ns] complex)``. Positions are random
    uniform over ``[md_min, md_max]`` (sorted); the complex reflectivity is
    circular Gaussian -> Rayleigh-distributed amplitude, uniform phase. The
    uniform random phase is the (deterministic-but-effectively-random) round-trip
    optical phase ``2 beta z`` modulo 2 pi -- i.e. it *is* the coherent Rayleigh
    speckle that produces DAS fading. Frozen across slow time: the fibre
    fingerprint does not change, only the strain modulates it."""
    rng = np.random.default_rng(seed)
    pos = np.sort(rng.uniform(md_min, md_max, size=n_scatterers))
    refl = (rng.standard_normal(n_scatterers) + 1j * rng.standard_normal(n_scatterers))
    return pos, refl / np.sqrt(2.0)


@dataclass
class DASImage:
    """Simulated distributed-acoustic image (the optical/readout model output).

    Attributes
    ----------
    md : ndarray [nz]          gauge-centre depths, ft.
    time : ndarray [nt]        slow-time samples, s.
    phase : ndarray [nz, nt]   recovered DAS optical phase, rad, referenced to t0.
    amplitude : ndarray [nz, nt]   coherent backscatter magnitude |E| (fading /
        SNR map: where this is small the phase is unreliable -- real DAS fading).
    strain : ndarray [nz, nt]  the acoustic strain field before the optical chain
        (the clean Pathway-1 field; its f-k carries the V most sharply).
    source_label : str         label of the source that drove it.
    field_hi, field_lo : ndarray [nz, nt] complex or None
        backscatter fields E at the two gauge ends (Eq. 12), kept only when the
        readout is asked to (``keep_fields=True``); needed to add receiver noise
        at the field level, where Rayleigh fading turns it into channel-local
        phase dropouts (``das.physics.noise.fading_phase``).
    """

    md: np.ndarray
    time: np.ndarray
    phase: np.ndarray
    amplitude: np.ndarray
    strain: np.ndarray
    source_label: str = "source"
    field_hi: np.ndarray | None = None
    field_lo: np.ndarray | None = None


def simulate_das_image(md, c_plus, c_minus, source=None, *, t_max=1.0,
                       n_times=512, n_depth=300, L_G_ft=DEFAULT_GAUGE_LENGTH_FT,
                       pulse_length_ft=8.0,
                       coating_thickness_um=DEFAULT_COATING_THICKNESS_UM,
                       strain_transfer=1.0, gauge_phase_scale=0.5,
                       attenuation_db_km=FIBER_ATTENUATION_DB_KM,
                       n_scatterers=8000, seed=0, scatterer_seed=None,
                       keep_fields=False):
    """Full optical/readout forward model: flow state -> simulated DAS image.

    Pipeline: resample ``c_plus``/``c_minus`` onto a uniform depth grid -> build
    (or accept) a ``source`` -> ``acoustic_strain_field`` -> map strain to a
    cumulative optical phase (lumped coupling: ``gauge_phase_scale`` x coating x
    transfer) -> coherent Rayleigh backscatter with two-way attenuation -> gauge
    length differential -> recovered phase. Returns a ``DASImage``.

    Parameters
    ----------
    md, c_plus, c_minus : array_like   acoustic profile (any depth grid).
    source : SourceModel or None       emission model on the resampled grid;
        ``None`` -> ``flow_noise_source`` (the paper's background).
    t_max, n_times : float, int        slow-time window and sampling.
    n_depth : int                      depth samples of the simulation grid.
    L_G_ft : float            DAS gauge length L_G (end-to-end stagger).
    pulse_length_ft : float            interrogation pulse window at each gauge
        end (sets the coherent-Rayleigh speckle/fading granularity).
    coating_thickness_um : float       fibre coating thickness (fig 3b coupling).
    strain_transfer : float            lumped fluid->fibre strain-transfer (<=1).
    gauge_phase_scale : float          full-scale gauge phase for unit normalised
        strain, rad (the lumped coupling magnitude; keep <~1 for the linear
        readout regime).
    attenuation_db_km, n_scatterers, seed : phi-OTDR readout controls.
    scatterer_seed : int or None       seed of the frozen Rayleigh fingerprint
        (defaults to ``seed``); lets a study draw a new fibre independently of
        the source.
    keep_fields : bool                 keep the gauge-end backscatter fields.
    """
    md = np.asarray(md, dtype=float)
    c_plus = np.asarray(c_plus, dtype=float)
    c_minus = np.asarray(c_minus, dtype=float)

    # Uniform simulation grid + resampled speeds.
    grid = np.linspace(md.min(), md.max(), n_depth)
    vp = np.interp(grid, md, c_plus)
    vm = np.interp(grid, md, c_minus)
    times = np.linspace(0.0, t_max, n_times)

    if source is None:
        source = flow_noise_source(grid, seed=seed)
    elif source.md.shape != grid.shape or not np.allclose(source.md, grid):
        raise ValueError(
            "source.md must match the simulation grid; build the source with "
            "md = numpy.linspace(md.min(), md.max(), n_depth)"
        )

    strain = acoustic_strain_field(grid, vp, vm, source, times)   # [nz, nt]
    return phi_otdr_readout(grid, strain, times,
                            L_G_ft=L_G_ft,
                            pulse_length_ft=pulse_length_ft,
                            coating_thickness_um=coating_thickness_um,
                            strain_transfer=strain_transfer,
                            gauge_phase_scale=gauge_phase_scale,
                            attenuation_db_km=attenuation_db_km,
                            n_scatterers=n_scatterers,
                            seed=seed if scatterer_seed is None else scatterer_seed,
                            source_label=source.label, keep_fields=keep_fields)


def phi_otdr_readout(grid, strain, times, *,
                     L_G_ft=DEFAULT_GAUGE_LENGTH_FT,
                     pulse_length_ft=8.0,
                     coating_thickness_um=DEFAULT_COATING_THICKNESS_UM,
                     strain_transfer=1.0, gauge_phase_scale=0.5,
                     attenuation_db_km=FIBER_ATTENUATION_DB_KM,
                     n_scatterers=8000, seed=0, source_label="source",
                     keep_fields=False):
    """Optical readout chain for an ARBITRARY strain field -> ``DASImage``
    (paper Eq. 12: backscatter sum E(z, t) over the pulse window, then the
    gauge differential phase dphi(z, t) = arg[E(z+L_G/2) E*(z-L_G/2)]).

    The readout stage of ``simulate_das_image``, factored out so non-acoustic
    strain fields (``convected_strain_field``, mixtures with contamination)
    can be pushed through the same lumped coupling -> coherent Rayleigh
    speckle -> gauge differential chain -- e.g. a convected-channel study
    scored on the full readout instead of the raw strain field. ``grid`` must be uniform; ``strain`` is peak-normalised before the
    lumped coupling, exactly as in ``simulate_das_image``.
    """
    grid = np.asarray(grid, dtype=float)
    times = np.asarray(times, dtype=float)
    strain = np.asarray(strain, dtype=float)
    peak = np.max(np.abs(strain))
    if peak > 0:
        strain = strain / peak                                     # normalise

    # Lumped strain -> optical-phase coupling (per unit MD), then cumulate.
    dz = grid[1] - grid[0]
    coupling = (gauge_phase_scale / L_G_ft) * strain_transfer * (
        coating_sensitivity(coating_thickness_um)
        / coating_sensitivity(DEFAULT_COATING_THICKNESS_UM)
    )
    rho = coupling * strain                                         # [nz, nt], rad/ft
    psi_cum = np.concatenate(
        [np.zeros((1, times.size)), np.cumsum(0.5 * (rho[1:] + rho[:-1]) * dz, axis=0)]
    )                                                              # [nz, nt]

    # Coherent Rayleigh backscatter + two-way attenuation.
    pos, refl = rayleigh_scatterers(grid.min(), grid.max(), n_scatterers, seed=seed)
    alpha = attenuation_from_db_km(attenuation_db_km)
    weight = refl * np.exp(-2.0 * alpha * pos)                      # [ns] complex
    # Strain phase at each scatterer, per time (interp along depth).
    psi_s = np.empty((pos.size, times.size))
    for ti in range(times.size):
        psi_s[:, ti] = np.interp(pos, grid, psi_cum[:, ti])
    phasor = weight[:, None] * np.exp(1j * psi_s)                   # [ns, nt]
    ecum = np.concatenate([np.zeros((1, times.size)), np.cumsum(phasor, axis=0)])

    def _window_field(centers):
        """Backscatter returning from one pulse window centred at each ``center``."""
        lo = np.searchsorted(pos, centers - 0.5 * pulse_length_ft, side="right")
        hi = np.searchsorted(pos, centers + 0.5 * pulse_length_ft, side="right")
        return ecum[hi, :] - ecum[lo, :]                           # [len(centers), nt]

    # Standard phi-OTDR differential: phase between the two ends of the gauge ->
    # tracks the strain integrated over L_G (i.e. local strain), referenced to t0.
    e_hi = _window_field(grid + 0.5 * L_G_ft)             # upper end
    e_lo = _window_field(grid - 0.5 * L_G_ft)             # lower end
    gauge = e_hi * np.conj(e_lo)                                   # [nz, nt]

    phase = np.unwrap(np.angle(gauge), axis=1)
    phase = phase - phase[:, [0]]                                  # reference to t0
    amplitude = np.minimum(np.abs(e_hi), np.abs(e_lo))             # fading / SNR map

    return DASImage(md=grid, time=times, phase=phase, amplitude=amplitude,
                    strain=strain, source_label=source_label,
                    field_hi=e_hi if keep_fields else None,
                    field_lo=e_lo if keep_fields else None)


# ===========================================================================
# Image analysis: f-k spectrum + frequency-band energy (FBE)
# ===========================================================================

def fk_spectrum(image, dz, dt, pad_k=1, pad_f=1):
    """2-D frequency-wavenumber spectrum of a depth-time image (paper: P(f, k),
    the input to Eqs. 13 and 15).

    Returns ``(k, f, mag)`` with ``k`` in cycles/ft, ``f`` in Hz, ``mag`` the
    fftshifted ``|FFT2|``. A wave of speed ``v`` sits on the ridge ``f = v k`` --
    the slope in this (k, f) plane reads directly as a velocity (ft/s), so the
    V's two arms recover ``c_plus`` and ``-|c_minus|``.

    ``pad_k`` / ``pad_f`` zero-pad the image to ``pad_k * nz`` depth and
    ``pad_f * nt`` time samples before the FFT (integer factors, default 1 = no
    padding). Padding adds no information; it samples the same spectrum on a
    finer (k, f) grid, so a ridge read between native bins is not quantized to
    them."""
    image = np.asarray(image, dtype=float)
    nz, nt = image.shape
    pad_k, pad_f = int(pad_k), int(pad_f)
    if pad_k < 1 or pad_f < 1:
        raise ValueError("pad factors must be integers >= 1")
    NZ, NT = pad_k * nz, pad_f * nt
    mag = np.abs(np.fft.fftshift(np.fft.fft2(image, s=(NZ, NT))))
    k = np.fft.fftshift(np.fft.fftfreq(NZ, d=dz))    # cycles/ft
    f = np.fft.fftshift(np.fft.fftfreq(NT, d=dt))    # Hz
    return k, f, mag


def fk_ridge_peaks(image, dz, dt, k_min_frac=0.02):
    """Recover the two dominant phase velocities (ft/s) from the f-k ridges.

    The physical propagation velocity of an upper-half-plane (f > 0) component is
    ``v = -f/k`` in numpy's FFT sign convention: a down-going (+z, v > 0) wave's
    energy sits at **k < 0**, an up-going (v < 0) wave's at **k > 0**. This
    reports ``v`` at the peak magnitude on each side, ignoring a small band around
    ``k = 0``. Returns ``{"c_hat_down": .. (>0), "c_hat_up": .. (<0)}`` -- a diagnostic /
    sanity check on the V signature (a full ridge fit is an inverse problem)."""
    k, f, mag = fk_spectrum(image, dz, dt)
    kk, ff = np.meshgrid(k, f, indexing="ij")
    upper = ff > 0
    k_floor = k_min_frac * np.max(np.abs(k))
    out = {}
    for name, side in (("c_hat_down", kk < -k_floor), ("c_hat_up", kk > k_floor)):
        sel = upper & side
        m = np.where(sel, mag, 0.0)
        idx = np.unravel_index(np.argmax(m), m.shape)
        out[name] = -ff[idx] / kk[idx]
    return out


def slant_stack(image, dz, dt, velocities, f_min=0.0, f_max=None, pad_k=1, pad_f=1):
    """Slant-stack (f-k Radon) energy vs candidate velocity (paper Eq. 15,
    S(c) = sum_f |P(f, f/c)|^2) -- the robust V-slope estimator behind
    ``estimate_ridge_speeds``.

    For each candidate velocity ``v`` the f=v*k ridge is the line ``k = -f/v`` in
    the (k, f) plane (numpy's e^{-i2 pi} sign convention, ``v = -f/k``). This sums
    the squared f-k magnitude **along that whole line** over the positive-frequency
    half-plane, so a true propagation velocity lights up a sharp peak while the
    single-bin ``fk_ridge_peaks`` argmax suffers the (k, f) discretisation bias
    (a ~15% slope error even at infinite SNR). Integrating the ridge both removes
    that bias and averages down additive noise -- which is what makes the recovery
    a quantitative result rather than a diagnostic.

    Down-going energy (v > 0) lives at k < 0, up-going (v < 0) at k > 0; pass a
    one-signed ``velocities`` array to isolate one arm of the V.

    Parameters
    ----------
    image : ndarray [nz, nt]   depth-time image (the DAS phase or strain).
    dz, dt : float             depth (ft) and time (s) sample spacings.
    velocities : array_like    candidate velocities, ft/s (sign = direction).
    f_min : float              lowest frequency (Hz) included in the stack
        The default 0 keeps every f > 0. The
        lowest bins (the first two non-DC bins, f < 3/T, for a record of length T) carry the coarsest
        slope information: with 1/T-wide frequency bins, a source line read in
        the neighbouring bin mislocates the slope by ~(1/(2T))/f. A gauge taper
        (sinc(f L_G / c)) shifts the stack weight toward exactly those bins at
        slow speeds, so excluding them removes most of the slow-speed bias
        without needing to know c.
    f_max : float or None      highest frequency (Hz) included in the stack
        None (default) stacks every bin up to Nyquist. Setting it to the upper
        edge of the source band keeps out-of-band noise from the sum: with white
        noise to Nyquist and a source band B, the gain is about
        10 log10(f_nyq / B) dB.
    pad_k, pad_f : int         zero-padding factors in depth and time (see
        ``fk_spectrum``). Default 1 keeps the native grid, where the ridge is
        read by linear interpolation between 1/(nz dz)- and 1/T-wide bins and the
        estimate inherits that quantization. Padding by 4 removes most of it.

    Returns
    -------
    ndarray  summed ridge energy per candidate velocity (same length as
    ``velocities``); peak location is the recovered slope.
    """
    velocities = np.asarray(velocities, dtype=float)
    image = np.asarray(image, dtype=float)
    nz, nt = image.shape
    pad_k, pad_f = int(pad_k), int(pad_f)
    if pad_k < 1 or pad_f < 1:
        raise ValueError("pad factors must be integers >= 1")
    # Same numbers as fk_spectrum(image, dz, dt, pad_k, pad_f) restricted to the
    # stack band, computed band-first: FFT in time, keep the stacked columns,
    # then FFT in depth (the 2-D FFT is separable, so this is exact and avoids
    # transforming the whole padded plane).
    NT = pad_f * nt
    f_all = np.fft.fftfreq(NT, d=dt)
    cols = (f_all > 0) & (f_all >= f_min)
    if f_max is not None:
        cols &= f_all <= f_max
    spec_t = np.fft.fft(image, n=NT, axis=1)[:, cols]
    fpos = f_all[cols]
    NZ = pad_k * nz
    magU = np.abs(np.fft.fftshift(np.fft.fft(spec_t, n=NZ, axis=0), axes=0))   # [nk, nf_pos]
    k = np.fft.fftshift(np.fft.fftfreq(NZ, d=dz))
    nk = k.size
    dk = k[1] - k[0]
    col = np.arange(fpos.size)
    E = np.empty(velocities.size, dtype=float)
    for vi, v in enumerate(velocities):
        kline = -fpos / v                # k along the f = v k ridge, per f
        frac_idx = (kline - k[0]) / dk
        i0 = np.floor(frac_idx).astype(int)
        frac = frac_idx - i0
        valid = (i0 >= 0) & (i0 < nk - 1)
        i0c = np.clip(i0, 0, nk - 2)
        lo = magU[i0c, col]
        hi = magU[i0c + 1, col]
        val = np.where(valid, lo * (1.0 - frac) + hi * frac, 0.0)
        E[vi] = np.sum(val ** 2)
    return E


def estimate_ridge_speeds(image, dz, dt, c_max=None, n_c=240, c_floor_frac=0.05, f_min=0.0,
                       f_max=None, pad_k=1, pad_f=1):
    """Recover the two V slopes (``c_hat_down`` > 0, ``c_hat_up`` < 0) by slant-stack
    (paper Eq. 15: c_hat = argmax_c S(c), searched per arm; paper c_+ = c_hat_down,
    c_- = c_hat_up).

    Builds a ``slant_stack`` on each side of the V and returns the
    peak-energy velocity. Robust where the single-bin ``fk_ridge_peaks`` is
    biased; this is the estimator the noisy-synthetic V-recovery study reports
    against SNR. ``c_max`` bounds the search (defaults to the velocity at the
    coarsest resolvable wavenumber, ``f_nyq / k_min``); ``c_floor_frac`` sets the
    slowest searched velocity as a fraction of ``c_max`` (avoids the k->0 axis).
    ``f_min`` is the lower edge of the stacked frequency band (Hz), passed to
    ``slant_stack``. Default 0 keeps every non-DC bin. The recommended
    setting drops the first two non-DC bins: ``f_min = 2.5 / T`` with T the record
    length (first kept bin 3/T), which removes most of the low-frequency slope
    bias and fading damage. ``f_max``, ``pad_k`` and ``pad_f`` pass through to
    ``slant_stack`` (defaults reproduce the unpadded, full-band stack).

    Returns ``{"c_hat_down", "c_hat_up", "c_trial_down", "energy_down",
    "c_trial_up", "energy_up"}`` (the spectra are returned so the study/figure
    can show the peak sharpness).
    """
    nt = image.shape[1]
    f_nyq = 0.5 / dt
    nz = image.shape[0]
    k_min = 1.0 / (nz * dz)              # coarsest non-zero wavenumber
    if c_max is None:
        c_max = f_nyq / k_min
    c_lo = c_floor_frac * c_max
    c_hat_down = np.linspace(c_lo, c_max, n_c)
    c_hat_up = -c_hat_down[::-1]
    kw = dict(f_min=f_min, f_max=f_max, pad_k=pad_k, pad_f=pad_f)
    E_down = slant_stack(image, dz, dt, c_hat_down, **kw)
    E_up = slant_stack(image, dz, dt, c_hat_up, **kw)
    return {
        "c_hat_down": float(c_hat_down[np.argmax(E_down)]),
        "c_hat_up": float(c_hat_up[np.argmax(E_up)]),
        "c_trial_down": c_hat_down, "energy_down": E_down,
        "c_trial_up": c_hat_up, "energy_up": E_up,
    }


def add_phase_noise(phase, snr_db, seed=0):
    """Add white Gaussian phase noise at a target SNR [dB] to a DAS phase image.

    The minimal optical-noise term the clean optical readout lacks: real phi-OTDR
    phase has additive noise (laser phase noise, electronic noise, and -- where the
    coherent backscatter fades -- amplified phase error). Here it is a single
    controllable knob: the noise RMS is set so

        SNR_dB = 20 log10( RMS(phase) / RMS(noise) ).

    A clean simulated V says nothing about detectability; sweeping this knob and
    re-estimating the V slopes (``estimate_ridge_speeds``) turns the forward model
    into a quantitative statement about how much noise the f-k recovery tolerates.

    Parameters
    ----------
    phase : ndarray [nz, nt]   DAS phase image (``DASImage.phase``).
    snr_db : float             target signal-to-noise ratio, dB.
    seed : int                 RNG seed for the noise realisation.
    """
    phase = np.asarray(phase, dtype=float)
    sig_rms = np.std(phase)
    noise_rms = sig_rms / 10.0 ** (snr_db / 20.0)
    rng = np.random.default_rng(seed)
    return phase + rng.normal(0.0, noise_rms, size=phase.shape)


def band_energy(image, dt, bands):
    """Frequency-band energy (FBE) vs depth.

    For each depth row, the time series is FFT'd and its power summed over each
    ``(f_lo, f_hi)`` band. Returns an array ``[nz, n_bands]``. This is the
    forward-model analogue of measured vendor FBE products, and the read
    out for the illustrative Pathway-2 type curves (e.g. gas onset -> high-band energy front).
    """
    image = np.asarray(image, dtype=float)
    nz, nt = image.shape
    spec = np.fft.rfft(image, axis=1)
    freqs = np.fft.rfftfreq(nt, d=dt)
    power = np.abs(spec) ** 2
    out = np.empty((nz, len(bands)))
    for bi, (lo, hi) in enumerate(bands):
        mask = (freqs >= lo) & (freqs < hi)
        out[:, bi] = power[:, mask].sum(axis=1)
    return out
