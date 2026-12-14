"""Noise and interference models for the DAS speed-recoverability tests.

White phase noise, drawn independently at every (depth, time) sample, is the
easy case: a slant stack averages it down by the full aperture. This module
adds harder cases (processing gain, correlated pump/pause noise, fading
dropouts), with one shared SNR definition:

    SNR_dB = 10 log10( P_signal / P_noise ),

where P_signal is the mean-square of the clean DAS phase image over the whole
analysis aperture and P_noise is the mean-square of the added noise field over
the same aperture. Both are per-sample powers, so SNR is a pre-stack quantity.

Noise cases
-----------
* ``white_noise``                independent per sample (the baseline).
* ``spatially_correlated_noise`` Gaussian-correlated along depth over a length
  ``corr_length_ft``, white in time. Generic stand-in for interference that is
  common to neighbouring channels.
* ``surface_pump_noise``         one coherent surface source: pump harmonics
  plus broadband, strongest at the wellhead and decaying with depth, travelling
  down the steel at the bar speed. Matches the "bright shallow band" of the
  field FBE waterfall.
* ``pause_gate``                 a common-mode multiplicative gate in time: a
  pumping pause silences every channel at once.
* ``fading_phase``               receiver noise added to the complex
  backscatter fields at both gauge ends (paper Eq. 12). Where the coherent
  Rayleigh sum fades, the same receiver noise produces large phase errors and
  cycle slips on single channels. This is the multiplicative, channel-local
  dropout case, drawn from the scattering model itself.
"""

from __future__ import annotations

import numpy as np

STEEL_BAR_SPEED_FT_S = 16_700.0   # extensional wave in steel pipe, ~5.1 km/s


def _unit_rms(x):
    rms = np.sqrt(np.mean(x ** 2))
    return x / rms if rms > 0 else x


def scale_to_snr(signal, noise, snr_db):
    """Scale ``noise`` so that 10 log10(P_signal / P_noise) = ``snr_db``,
    with P the mean-square over the whole array (module SNR definition)."""
    p_sig = np.mean(np.asarray(signal) ** 2)
    p_noise = np.mean(np.asarray(noise) ** 2)
    return noise * np.sqrt(p_sig / (p_noise * 10.0 ** (snr_db / 10.0)))


def white_noise(shape, seed=0):
    """Unit-variance Gaussian noise, independent at every sample."""
    return np.random.default_rng(seed).standard_normal(shape)


def spatially_correlated_noise(nz, nt, dz, corr_length_ft, seed=0):
    """Unit-RMS noise with a Gaussian correlation along depth, white in time.

    The correlation function is exp(-dz^2 / (2 l^2)) with l = ``corr_length_ft``;
    it is built by filtering white noise in wavenumber with the matching
    Gaussian, so its power sits at |k| below about 1/(2 pi l). That is the
    low-wavenumber (high apparent velocity) part of the f-k plane, where an
    aperture stack gains nothing against it."""
    w = np.random.default_rng(seed).standard_normal((nz, nt))
    k = np.fft.fftfreq(nz, d=dz)                       # cycles/ft
    filt = np.exp(-((2.0 * np.pi * k * corr_length_ft) ** 2) / 4.0)
    out = np.real(np.fft.ifft(np.fft.fft(w, axis=0) * filt[:, None], axis=0))
    return _unit_rms(out)


def surface_pump_noise(md, times, *, f0=4.0, n_harmonics=7, f_max=30.0,
                       decay_length_ft=500.0, deep_floor=0.05,
                       speed_ft_s=STEEL_BAR_SPEED_FT_S, broadband_frac=0.3,
                       seed=0):
    """Unit-RMS interference from one coherent surface source.

    m(t) = pump fundamental ``f0`` and harmonics up to ``f_max`` (random
    phases, 1/h amplitudes) + a band-limited broadband part carrying
    ``broadband_frac`` of the power. The field is

        n(z, t) = g(z) m(t - z / speed),   g(z) = exp(-z / L) + floor,

    i.e. loud near the wellhead, decaying over ``decay_length_ft``, with a weak
    ``deep_floor`` along the whole fibre, and moving down the steel at
    ``speed_ft_s``. Every channel carries the same waveform, so it is fully
    correlated across depth."""
    md = np.asarray(md, dtype=float)
    times = np.asarray(times, dtype=float)
    rng = np.random.default_rng(seed)
    nt = times.size
    dt = times[1] - times[0]

    # Synthesize m(t) on a longer time base so the delayed copies stay defined.
    t_pad = md.max() / speed_ft_s
    n_long = nt + int(np.ceil(t_pad / dt)) + 2
    t_long = np.arange(n_long) * dt - t_pad
    tonal = np.zeros(n_long)
    for h in range(1, n_harmonics + 1):
        f = h * f0
        if f > f_max:
            break
        tonal += np.cos(2.0 * np.pi * f * t_long + rng.uniform(0, 2 * np.pi)) / h
    bb = rng.standard_normal(n_long)
    spec = np.fft.rfft(bb)
    spec[np.fft.rfftfreq(n_long, d=dt) > f_max] = 0.0
    bb = np.fft.irfft(spec, n=n_long)
    tonal, bb = _unit_rms(tonal), _unit_rms(bb)
    m = np.sqrt(1.0 - broadband_frac) * tonal + np.sqrt(broadband_frac) * bb

    g = np.exp(-(md - md.min()) / decay_length_ft) + deep_floor
    out = np.empty((md.size, nt))
    for i, z in enumerate(md):
        out[i] = g[i] * np.interp(times - (z - md.min()) / speed_ft_s, t_long, m)
    return _unit_rms(out)


def pause_gate(times, start_s=0.40, duration_s=0.25, floor=0.05, taper_s=0.02):
    """Common-mode time gate [nt]: 1 outside the pause, ``floor`` inside, with
    raised-cosine tapers of ``taper_s``. Multiplies every channel at once."""
    t = np.asarray(times, dtype=float)
    g = np.ones_like(t)
    t0, t1 = start_s, start_s + duration_s
    inside = (t >= t0 + taper_s) & (t <= t1 - taper_s)
    g[inside] = floor
    down = (t > t0) & (t < t0 + taper_s)
    up = (t > t1 - taper_s) & (t < t1)
    g[down] = floor + (1 - floor) * 0.5 * (1 + np.cos(np.pi * (t[down] - t0) / taper_s))
    g[up] = floor + (1 - floor) * 0.5 * (1 - np.cos(np.pi * (t[up] - (t1 - taper_s)) / taper_s))
    return g


def fading_phase(image, cnr_db, seed=0, rows=None):
    """DAS phase with receiver noise added at the backscatter-field level.

    ``image`` must come from a readout with ``keep_fields=True``. Complex
    circular Gaussian noise is added independently to the gauge-end fields
    E(z +/- L_G/2, t) of Eq. 12, at a carrier-to-noise ratio

        CNR_dB = 10 log10( <|E|^2> / sigma^2 ),

    with <|E|^2> the mean backscatter power over the image. The phase is then
    formed exactly as in the clean readout (gauge differential, unwrap along
    time, reference to t0). Channels whose Rayleigh sum is faded (small |E|)
    get large phase errors and cycle slips; strong channels stay clean.

    Returns ``(phase, faded_frac)`` where ``faded_frac`` is the fraction of
    (z, t) samples whose weaker gauge-end power is below the noise power,
    counted over ``rows`` (a boolean depth mask; all rows if None). Pass the
    analysed rows so channels dropped for edge effects do not count."""
    e_hi, e_lo = image.field_hi, image.field_lo
    if e_hi is None or e_lo is None:
        raise ValueError("fading_phase needs a readout run with keep_fields=True")
    p_mean = 0.5 * (np.mean(np.abs(e_hi) ** 2) + np.mean(np.abs(e_lo) ** 2))
    sigma = np.sqrt(p_mean / 10.0 ** (cnr_db / 10.0))
    rng = np.random.default_rng(seed)

    def _cn(shape):
        return sigma * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2.0)

    nh = e_hi + _cn(e_hi.shape)
    nl = e_lo + _cn(e_lo.shape)
    phase = np.unwrap(np.angle(nh * np.conj(nl)), axis=1)
    phase = phase - phase[:, [0]]
    weak = np.minimum(np.abs(e_hi), np.abs(e_lo)) ** 2
    if rows is not None:
        weak = weak[rows]
    return phase, float(np.mean(weak < sigma ** 2))
