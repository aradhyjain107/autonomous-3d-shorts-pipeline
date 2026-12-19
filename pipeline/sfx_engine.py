"""Physical modal-synthesis + CC0 sample-backed Foley SFX & warm documentary curiosity bed."""

from fractions import Fraction
import hashlib
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, iirpeak, lfilter, resample_poly, sosfilt

SR = 48000

_PITCHED_SFX = frozenset(
    {
        "abyss_ping",
        "deep_hull_creak",
        "pressure_groan",
        "aluminum_bulge_ping",
        "golf_driver_hit",
        "iron_clang",
        "steel_lock",
        "water_plip",
        "hot_brake_screech",
    }
)

_IMPACT_SFX = frozenset(
    {
        "camera_cut_punch",
        "glass_crack",
        "shatter",
        "iron_clang",
        "steel_lock",
        "golf_driver_hit",
        "turf_impact",
        "caliper_click",
        "can_pop_fizz",
        "aluminum_bulge_ping",
        "metal_lever_snap",
        "rock_compaction_thud",
        "hydraulic_press_stamp",
        "flesh_grip_thud",
        "sonic_boom",
        "thermal_crack",
        "water_plip",
    }
)

_CENTERED_IMPACT_SFX = frozenset(
    {
        "camera_cut_punch",
        "sonic_boom",
        "shatter",
        "hydraulic_press_stamp",
        "rock_compaction_thud",
        "flesh_grip_thud",
        "turf_impact",
    }
)

_DEFAULT_CUE_DURATIONS = {
    "whoosh": 0.30,
    "whoosh_up": 0.30,
    "whoosh_down": 0.32,
    "camera_cut_punch": 0.11,
    "hot_brake_screech": 0.85,
    "gravel_arrestor_plow": 1.25,
    "pebble_cascade": 0.68,
    "rock_compaction_thud": 0.52,
    "hydraulic_press_stamp": 0.65,
    "metal_lever_snap": 0.28,
    "flesh_grip_thud": 0.24,
    "abyss_ping": 1.80,
    "deep_hull_creak": 1.80,
    "sonic_boom": 0.68,
    "water_plip": 0.22,
    "thermal_crack": 0.85,
    "glass_crack": 0.75,
    "shatter": 1.15,
    "water_rush": 1.40,
    "pressure_groan": 1.50,
    "steel_lock": 0.58,
    "iron_clang": 0.48,
    "golf_driver_hit": 0.55,
    "turf_impact": 0.45,
    "caliper_click": 0.25,
    "can_pop_fizz": 0.62,
    "aluminum_bulge_ping": 0.52,
}


def _bandpass(x: np.ndarray, low: float, high: float, order: int = 3) -> np.ndarray:
    nyq = SR * 0.5
    lo = max(20.0, low)
    hi = min(nyq * 0.94, high)
    if hi <= lo + 5.0:
        hi = min(nyq * 0.94, lo + 25.0)
    sos = butter(order, [lo / nyq, hi / nyq], btype="band", output="sos")
    return sosfilt(sos, x, axis=0)


def _lowpass(x: np.ndarray, cutoff: float, order: int = 3) -> np.ndarray:
    sos = butter(order, min(SR * 0.47, max(25.0, cutoff)) / (SR * 0.5), btype="low", output="sos")
    return sosfilt(sos, x, axis=0)


def _highpass(x: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    sos = butter(order, max(20.0, min(SR * 0.45, cutoff)) / (SR * 0.5), btype="high", output="sos")
    return sosfilt(sos, x, axis=0)


def _peaking_eq(x: np.ndarray, f0: float, db_gain: float, q: float = 1.0) -> np.ndarray:
    """RBJ Audio EQ Cookbook peaking biquad filter."""
    a_amp = 10.0 ** (db_gain / 40.0)
    w0 = 2.0 * np.pi * min(SR * 0.45, max(20.0, f0)) / SR
    alpha = np.sin(w0) / (2.0 * max(0.1, q))
    b0 = 1.0 + alpha * a_amp
    b1 = -2.0 * np.cos(w0)
    b2 = 1.0 - alpha * a_amp
    a0 = 1.0 + alpha / a_amp
    a1 = -2.0 * np.cos(w0)
    a2 = 1.0 - alpha / a_amp
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    return sosfilt(sos, x, axis=0)


def _soft_knee_limit(x: np.ndarray, threshold: float = 0.708, ceiling: float = 0.841) -> np.ndarray:
    """C1-smooth tanh soft-knee saturation above threshold (-3 dBFS) capped below ceiling (-1.5 dBFS)."""
    abs_x = np.abs(x)
    headroom = max(1e-4, ceiling - threshold)
    over = abs_x > threshold
    if not np.any(over):
        return x
    out = x.copy()
    excess = (abs_x[over] - threshold) / headroom
    out[over] = np.sign(x[over]) * (threshold + headroom * np.tanh(excess))
    return out


def _apply_smooth_edges(x: np.ndarray, fade_in_s: float = 0.0015, fade_out_s: float = 0.025) -> np.ndarray:
    """Apply safe raised-cosine fade-in/fade-out edges without crashing on ultra-short arrays."""
    out = np.asarray(x, dtype=np.float64).copy()
    n = out.shape[0]
    if n <= 4:
        return out
    fi = min(int(fade_in_s * SR), max(1, n // 6))
    fo = min(int(fade_out_s * SR), max(1, n // 3))
    if fi + fo >= n:
        fi = max(1, n // 5)
        fo = max(1, n // 4)
    if fi > 1:
        w_in = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fi)))
        out[:fi] *= w_in[:, None] if out.ndim == 2 else w_in
    if fo > 1:
        w_out = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fo)))
        out[-fo:] *= w_out[:, None] if out.ndim == 2 else w_out
    return out


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate natural -3dB/octave pink noise via spectral shaping."""
    n_eff = max(8, n)
    white = rng.normal(0.0, 1.0, n_eff)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_eff, 1.0 / SR)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 25.0))
    shaped = np.fft.irfft(spec * scale, n=n_eff)[:n]
    std = float(np.std(shaped))
    return shaped / max(1e-6, std)


def _brown_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Deep -6dB/octave brownian sub-noise for ocean pressure and heavy thuds."""
    return _lowpass(rng.normal(0.0, 1.0, max(1, n)), 160.0, order=2)[:n]


def _damped_modal_cluster(
    n: int,
    modes_hz: list[float],
    decays_s: list[float],
    weights: list[float],
    rng: np.random.Generator,
    noise_excite_ms: float = 12.0,
) -> np.ndarray:
    """Excite an inharmonic physical modal bank with a real broadband transient impulse."""
    n = max(1, n)
    exc_n = min(n, max(1, int((noise_excite_ms / 1000.0) * SR)))
    exc = np.zeros(n, dtype=np.float64)
    burst = rng.normal(0.0, 1.0, exc_n) * np.linspace(1.0, 0.0, exc_n)
    exc[:exc_n] = burst

    t = np.arange(n, dtype=np.float64) / SR
    ir = np.zeros(n, dtype=np.float64)
    for f, dec, w in zip(modes_hz, decays_s, weights):
        jitter = 1.0 + rng.uniform(-0.008, 0.008)
        env = np.minimum(1.0, t / 0.0018) * np.exp(-t / max(0.004, dec))
        ir += w * env * np.cos(2.0 * np.pi * (f * jitter) * t + rng.uniform(0.0, 0.7))
    out = fftconvolve(exc, ir, mode="full")[:n]
    peak = float(np.max(np.abs(out)))
    return out / max(1e-6, peak)


def _stereo_pan(mono: np.ndarray, pan: float) -> np.ndarray:
    lg = np.sqrt(0.5 * (1.0 - np.clip(pan, -0.95, 0.95)))
    rg = np.sqrt(0.5 * (1.0 + np.clip(pan, -0.95, 0.95)))
    return np.stack([mono * lg, mono * rg], axis=1)


def sfx_whoosh(duration: float = 0.36, pitch_up: bool = True) -> np.ndarray:
    """Silky organic air/cloth whip rush (warm swept pink noise, zero harsh hiss)."""
    n = max(1, int(duration * SR))
    rng = np.random.default_rng(101 if pitch_up else 102)
    pink = _pink_noise(n, rng)
    t = np.linspace(0.0, 1.0, n)
    env = (np.sin(np.pi * t) ** 1.9) * np.exp(-np.abs(t - 0.45) * 1.4)
    n_blocks = min(18, max(1, n // 16))
    blocks = np.array_split(pink, n_blocks)
    freqs = np.linspace(180, 1450, n_blocks) if pitch_up else np.linspace(1500, 175, n_blocks)
    out = [_bandpass(b, f * 0.55, f * 1.35, order=2) for b, f in zip(blocks, freqs)]
    sig = _lowpass(np.concatenate(out)[:n], 3400.0) * env
    air_thump = _bandpass(_brown_noise(n, rng), 38, 125) * env * 0.45
    return _apply_smooth_edges(np.tanh((sig * 0.75 + air_thump) * 0.85) * 0.55, 0.004, 0.025)


def sfx_deep_hull_creak(duration: float = 1.9) -> np.ndarray:
    """Abyssal depth rumble + metallic submarine hull stress creaks (replaces sine ping)."""
    n = max(1, int(duration * SR))
    rng = np.random.default_rng(311)
    t = np.arange(n, dtype=np.float64) / SR
    rumble = _bandpass(_brown_noise(n, rng), 28.0, 115.0) * np.sin(np.pi * t / max(1e-4, duration)) ** 0.7
    muffled_thud = _damped_modal_cluster(
        n,
        [62.0, 97.5, 151.0, 241.0],
        [0.45, 0.32, 0.18, 0.09],
        [1.0, 0.72, 0.35, 0.14],
        rng,
        noise_excite_ms=26.0,
    ) * 0.55

    # Stick-slip hull plate creak micro-impulses
    creak = np.zeros(n, dtype=np.float64)
    if n > 600:
        for k in range(24):
            pos = int((0.18 + k * 0.032 + rng.uniform(-0.008, 0.008)) * SR)
            if pos >= n - 400 or pos < 0:
                continue
            pulse = np.zeros(min(1800, n - pos))
            pulse[: min(120, len(pulse))] = rng.normal(0.0, 1.0, min(120, len(pulse)))
            creak[pos : pos + len(pulse)] += _bandpass(pulse, 260, 880) * 0.35
    return _apply_smooth_edges(np.tanh((rumble * 0.85 + muffled_thud * 0.65 + creak * 0.45) * 0.9) * 0.62, 0.004, 0.030)


def sfx_abyss_ping(duration: float = 1.8) -> np.ndarray:
    """Backward alias routed cleanly to organic deep hull creak + hydrophone thud."""
    return sfx_deep_hull_creak(duration)


def sfx_iron_clang(duration: float = 0.48) -> np.ndarray:
    """Dry heavy cast-iron-on-concrete metallic impact clank + low concrete bunker thump."""
    n = max(1, int(duration * SR))
    rng = np.random.default_rng(519)
    # Layer 1: High metallic ring / cast iron strike modal cluster
    metal_strike = _damped_modal_cluster(
        n,
        [320.0, 585.0, 940.0, 1420.0, 2310.0, 3850.0],
        [0.12, 0.08, 0.05, 0.035, 0.02, 0.012],
        [0.8, 1.0, 0.75, 0.5, 0.3, 0.15],
        rng,
        noise_excite_ms=3.0,
    )
    # Layer 2: Heavy concrete bunker impact thump
    thump = _damped_modal_cluster(
        n,
        [48.0, 82.0, 135.0],
        [0.22, 0.14, 0.08],
        [1.0, 0.7, 0.4],
        rng,
        noise_excite_ms=15.0,
    )
    out = metal_strike * 0.7 + thump * 0.6
    return _apply_smooth_edges(np.tanh(out * 1.1) * 0.75, 0.0015, 0.025)


def sfx_glass_crack(duration: float = 0.75) -> np.ndarray:
    """Dry brittle thick acrylic fracture snap + hull recoil thud (zero FM chimes)."""
    n = max(1, int(duration * SR))
    rng = np.random.default_rng(42)

    # Layer 1: Primary brittle split crack (2ms impulse -> inharmonic glassy fracture modes)
    snap = _damped_modal_cluster(
        n,
        [435.0, 792.0, 1340.0, 2190.0, 3480.0, 5120.0],
        [0.08, 0.06, 0.045, 0.032, 0.022, 0.015],
        [0.65, 0.85, 1.0, 0.92, 0.68, 0.42],
        rng,
        noise_excite_ms=4.0,
    )
    # Layer 2: Broadband dry crackle impulse burst (leather/plastic split snap)
    burst_n = min(n, int(0.045 * SR))
    crackle = np.zeros(n, dtype=np.float64)
    if burst_n > 0:
        crackle[:burst_n] = (
            _bandpass(rng.normal(0.0, 1.0, burst_n), 900.0, 6200.0)
            * np.exp(-np.arange(burst_n) / (0.009 * SR))
            * 1.4
        )
    # Layer 3: Damped low structural thud
    thud = _damped_modal_cluster(
        n,
        [54.0, 89.0, 144.0],
        [0.14, 0.09, 0.05],
        [1.0, 0.6, 0.3],
        rng,
        noise_excite_ms=18.0,
    )
    # Layer 4: 5 staggered fast micro-spiderweb fractures
    tails = np.zeros(n, dtype=np.float64)
    for k, off_s in enumerate((0.028, 0.064, 0.11, 0.17, 0.24)):
        p = int(off_s * SR)
        if p < n - 800:
            seg_len = min(int(0.12 * SR), n - p)
            tick = _damped_modal_cluster(
                seg_len,
                [1650.0 + k * 210, 2890.0 + k * 140, 4410.0],
                [0.018, 0.012, 0.009],
                [0.9, 0.7, 0.45],
                rng,
                noise_excite_ms=2.5,
            )
            tails[p : p + seg_len] += tick * (0.42 / (1 + 0.3 * k))

    mix = snap * 0.95 + crackle * 0.85 + thud * 0.65 + tails
    return _apply_smooth_edges(np.tanh(mix * 1.15) * 0.88, 0.0015, 0.025)


def sfx_shatter_implosion(duration: float = 1.25) -> np.ndarray:
    """Violent implosion sub-boom + cascading granular acrylic shard debris + water spray."""
    n = max(1, int(duration * SR))
    rng = np.random.default_rng(77)

    # Heavy underwater pressure shock thud
    boom = _damped_modal_cluster(
        n,
        [38.0, 64.0, 108.0, 182.0],
        [0.34, 0.22, 0.14, 0.08],
        [1.0, 0.82, 0.55, 0.25],
        rng,
        noise_excite_ms=30.0,
    )
    crack_head = sfx_glass_crack(duration) * 0.9

    # Pressurized water + air blast jet
    spray_t = np.arange(n) / SR
    spray = _bandpass(_pink_noise(n, rng), 1100.0, 7200.0) * np.exp(-spray_t / 0.24) * 0.85

    # 65 fast dry granular fragment impacts scattering across the timeline
    debris = np.zeros(n, dtype=np.float64)
    max_off_s = min(0.85, max(0.02, duration - 0.12))
    if duration > 0.03 and n > 64:
        for k in range(65):
            off = int(rng.uniform(0.02, max_off_s) * SR)
            if off < 0 or off >= n:
                continue
            seg = min(int(0.08 * SR), n - off)
            if seg <= 16:
                continue
            f0 = rng.uniform(1400.0, 5600.0)
            chip = _damped_modal_cluster(
                seg,
                [f0, f0 * 1.63, f0 * 2.41],
                [0.014, 0.010, 0.006],
                [1.0, 0.65, 0.35],
                rng,
                noise_excite_ms=2.0,
            )
            debris[off : off + seg] += chip * rng.uniform(0.10, 0.24) * np.exp(-(off / SR) * 2.2)

    return _apply_smooth_edges(np.tanh((boom * 1.05 + crack_head * 0.85 + spray + debris) * 0.95) * 0.92, 0.0015, 0.030)


def sfx_water_rush(duration: float = 1.55) -> np.ndarray:
    """Turbulent flooded shaft water rush with stochastic bubble cavitation pops."""
    n = max(1, int(duration * SR))
    rng = np.random.default_rng(209)
    t = np.arange(n, dtype=np.float64) / SR
    env = np.minimum(1.0, t / 0.12) * np.exp(-np.maximum(0.0, t - 0.45) / 0.65)
    rush = (
        _bandpass(_pink_noise(n, rng), 220.0, 1800.0) * 0.72
        + _bandpass(_brown_noise(n, rng), 60.0, 260.0) * 0.55
    ) * env

    bubbles = np.zeros(n, dtype=np.float64)
    max_pos_s = max(0.05, duration - 0.1)
    if duration > 0.06 and n > 64:
        for _ in range(38):
            pos = int(rng.uniform(0.05, max_pos_s) * SR)
            if pos < 0 or pos >= n:
                continue
            seg = min(int(0.055 * SR), n - pos)
            if seg <= 16:
                continue
            bf = rng.uniform(280.0, 920.0)
            bloop = _damped_modal_cluster(
                seg, [bf, bf * 1.38], [0.016, 0.009], [1.0, 0.45], rng, noise_excite_ms=3.0
            )
            bubbles[pos : pos + seg] += bloop * rng.uniform(0.12, 0.28)
    return _apply_smooth_edges(np.tanh((rush + bubbles) * 0.9) * 0.68, 0.004, 0.030)


def sfx_pressure_groan(duration: float = 1.6) -> np.ndarray:
    """Slow heavy forged-steel hull compression strain under rising abyssal pressure."""
    n = max(1, int(duration * SR))
    rng = np.random.default_rng(9)
    t = np.arange(n, dtype=np.float64) / SR
    sub = _bandpass(_brown_noise(n, rng), 32.0, 120.0) * 0.85
    exc = _bandpass(_pink_noise(n, rng), 110.0, 480.0)
    mod_env = (np.sin(np.pi * t / max(1e-4, duration)) ** 0.9) * (0.7 + 0.3 * np.sin(2.0 * np.pi * 2.2 * t))
    groan = _damped_modal_cluster(
        n, [73.0, 118.0, 193.0, 311.0], [0.55, 0.38, 0.22, 0.12], [1.0, 0.75, 0.45, 0.2], rng, 45.0
    )
    return _apply_smooth_edges(np.tanh((sub + exc * 0.42 + groan * 0.55) * mod_env * 0.95) * 0.62, 0.004, 0.035)


def sfx_steel_lock(duration: float = 0.60) -> np.ndarray:
    """Heavy conical steel wedge seat + compressed rubber O-ring vacuum seal (zero coin chime!)."""
    n = max(1, int(duration * SR))
    rng = np.random.default_rng(512)

    # Layer 1: Massive dull steel-on-steel wedge seat impact
    thud = _damped_modal_cluster(
        n,
        [58.0, 94.0, 149.0, 236.0],
        [0.14, 0.095, 0.055, 0.032],
        [1.0, 0.78, 0.46, 0.22],
        rng,
        noise_excite_ms=14.0,
    )
    # Layer 2: Short dry mechanical latch clack (~45ms later)
    clack = np.zeros(n, dtype=np.float64)
    p1 = int(0.038 * SR)
    if p1 < n - 800:
        seg = n - p1
        clack[p1:] = _damped_modal_cluster(
            seg,
            [295.0, 478.0, 771.0],
            [0.032, 0.020, 0.011],
            [0.85, 0.65, 0.35],
            rng,
            noise_excite_ms=4.0,
        ) * 0.72
    # Layer 3: Vulcanized rubber O-ring squeeze hiss/compression seal
    seal_t = np.arange(n) / SR
    seal_air = (
        _bandpass(_pink_noise(n, rng), 650.0, 2400.0)
        * np.exp(-np.maximum(0.0, seal_t - 0.02) / 0.075)
        * 0.42
    )
    return _apply_smooth_edges(np.tanh((thud * 1.15 + clack + seal_air) * 0.95) * 0.85, 0.0015, 0.025)


def sfx_thermal_acrylic_crack(duration: float = 0.85) -> np.ndarray:
    """Damped underwater muffled rifle-crack + forged hull resonance inside flooded shaft (zero airborne glass shards!)."""
    n = max(1, int(duration * SR))
    rng = np.random.default_rng(1960)
    # 1. Sharp sub-surface acoustic transient damped rapidly by cold seawater on both faces
    crack = _damped_modal_cluster(
        n,
        [295.0, 580.0, 960.0, 1620.0],
        [0.055, 0.042, 0.028, 0.016],
        [1.0, 0.85, 0.55, 0.25],
        rng,
        noise_excite_ms=5.0,
    )
    # 2. Heavy forged steel sphere sympathetic boom felt inside cabin
    hull_thump = _damped_modal_cluster(
        n,
        [46.0, 79.0, 128.0],
        [0.32, 0.22, 0.14],
        [1.0, 0.65, 0.32],
        rng,
        noise_excite_ms=22.0,
    )
    # 3. Single crisp internal acrylic stress tick trailing at 95ms
    tick = np.zeros(n, dtype=np.float64)
    p = int(0.095 * SR)
    if p < n - 600:
        seg = n - p
        tick[p:] = _damped_modal_cluster(
            seg, [740.0, 1290.0], [0.025, 0.015], [0.8, 0.45], rng, noise_excite_ms=2.5
        ) * 0.45
    return _apply_smooth_edges(np.tanh((hull_thump * 1.15 + crack * 0.82 + tick) * 0.92) * 0.86, 0.0015, 0.025)


def sfx_ambient_curiosity_bed(
    duration: float,
    act_breaks: list[float] | None = None,
    pause_windows: list[dict] | None = None,
) -> np.ndarray:
    """Warm evolving documentary underscore: LPF 650Hz drone (0.15Hz LFO) + sparse felt-mallet plucks (no clock, no pause scoops)."""
    del pause_windows  # Kept for signature compatibility; sidechaincompress handles speech ducking cleanly without robotic scoops.
    n = max(1, int(duration * SR))
    rng = np.random.default_rng(707)
    t = np.arange(n, dtype=np.float64) / SR
    b1 = act_breaks[0] if act_breaks and len(act_breaks) >= 1 else duration * 0.25
    b2 = act_breaks[1] if act_breaks and len(act_breaks) >= 2 else duration * 0.62

    # Warm evolving analog pad drone (LPF 650 Hz, 0.15 Hz slow organic LFO, zero metronomic clock)
    lfo = 0.74 + 0.26 * np.sin(2.0 * np.pi * 0.15 * t + 0.35)
    lfo_harm = 0.78 + 0.22 * np.cos(2.0 * np.pi * 0.11 * t + 1.1)
    pad_air = _bandpass(_brown_noise(n, rng), 48.0, 150.0, order=2) * 0.16 + _lowpass(_pink_noise(n, rng), 460.0, order=2) * 0.07
    drone_waves = (
        0.42 * np.sin(2.0 * np.pi * 73.42 * t + 0.2)
        + 0.28 * np.sin(2.0 * np.pi * 110.00 * t + 0.9) * lfo_harm
        + 0.22 * np.sin(2.0 * np.pi * 146.83 * t + 1.7) * lfo
        + 0.12 * np.sin(2.0 * np.pi * 174.61 * t + 2.3) * np.clip((t - b1 * 0.5) / max(0.5, duration * 0.25), 0.15, 1.0)
    ) * lfo
    drone = _lowpass(pad_air + drone_waves * 0.22, 650.0, order=2)

    # Sparse felt-mallet plucks (LPF 720 Hz, +-14ms rubato, +-3.5 dB velocity, zero 110/220Hz clock, zero 3.98f)
    motif_open = [146.83, 174.61, 196.00, 146.83]
    motif_curiosity = [146.83, 174.61, 220.00, 196.00, 146.83, 220.00, 261.63, 220.00]
    motif_resolve = [196.00, 246.94, 293.66, 329.63, 293.66, 392.00]
    step_s = 0.48
    plucks = np.zeros(n, dtype=np.float64)
    idx_step = 0
    cur_t = 0.28
    while cur_t < duration - 0.55 and n > 64:
        rubato_t = cur_t + float(rng.uniform(-0.014, 0.014))
        pos = max(0, int(rubato_t * SR))
        if pos >= n - 32:
            break
        vel_gain = 10.0 ** (float(rng.uniform(-3.5, 3.5)) / 20.0)
        if cur_t < b1:
            if idx_step % 3 == 0:
                f = motif_open[(idx_step // 3) % len(motif_open)]
                seg = min(int(0.45 * SR), n - pos)
                if seg > 16:
                    note = _damped_modal_cluster(seg, [f, f * 2.0], [0.24, 0.08], [1.0, 0.18], rng, 9.0)
                    t_seg = np.arange(seg, dtype=np.float64) / SR
                    note *= np.minimum(1.0, t_seg / 0.008)
                    plucks[pos : pos + seg] += _lowpass(note, 720.0, order=2) * (0.24 * vel_gain)
        elif cur_t < b2:
            f = motif_curiosity[idx_step % len(motif_curiosity)]
            if idx_step % 4 in (0, 2):
                seg = min(int(0.48 * SR), n - pos)
                if seg > 16:
                    note = _damped_modal_cluster(seg, [f, f * 2.0], [0.26, 0.09], [1.0, 0.22], rng, 9.0)
                    t_seg = np.arange(seg, dtype=np.float64) / SR
                    note *= np.minimum(1.0, t_seg / 0.007)
                    plucks[pos : pos + seg] += _lowpass(note, 720.0, order=2) * (0.30 * vel_gain)
        else:
            f = motif_resolve[idx_step % len(motif_resolve)]
            if idx_step % 3 != 2:
                seg = min(int(0.58 * SR), n - pos)
                if seg > 16:
                    note = _damped_modal_cluster(seg, [f, f * 2.0], [0.32, 0.11], [1.0, 0.24], rng, 9.0)
                    t_seg = np.arange(seg, dtype=np.float64) / SR
                    note *= np.minimum(1.0, t_seg / 0.007)
                    plucks[pos : pos + seg] += _lowpass(note, 720.0, order=2) * (0.30 * vel_gain)
        cur_t += step_s
        idx_step += 1

    # Smooth act-transition breath only (no choppy pause scoops)
    act_env = np.ones(n, dtype=np.float64)
    for bt in (act_breaks or []):
        c = int(float(bt) * SR)
        w = int(0.45 * SR)
        s0, e0 = max(0, c - w), min(n, c + w)
        if e0 > s0 + 4:
            win = np.hanning(e0 - s0)
            act_env[s0:e0] *= 1.0 - 0.24 * win

    bed = _lowpass((drone + plucks) * act_env, 950.0, order=2)
    return _apply_smooth_edges(np.tanh(bed * 0.85) * 0.42, 0.20, 0.45)


def sfx_sonic_boom(duration: float = 0.68) -> np.ndarray:
    """Dry external rail-tunnel sonic boom (low concussive pressure thump + crisp air crack; NO submarine ping)."""
    n = max(1, int(SR * duration))
    t = np.linspace(0, duration, n, endpoint=False)
    rng = np.random.default_rng(707)
    crack_n = rng.standard_normal(n)
    air_crack = _bandpass(crack_n, 350.0, 3200.0, order=2) * np.exp(-t * 28.0) * 0.85
    sub_freq = 92.0 * np.exp(-t * 14.0) + 34.0
    sub_thump = np.sin(2 * np.pi * np.cumsum(sub_freq) / SR) * np.exp(-t * 6.8) * 1.10
    low_rumble = _lowpass(rng.standard_normal(n), 160.0, order=2) * np.exp(-t * 4.5) * 0.65
    return _apply_smooth_edges(np.tanh((air_crack + sub_thump + low_rumble) * 1.3) * 0.88, 0.0015, 0.025)


def sfx_water_plip(duration: float = 0.22) -> np.ndarray:
    """Sleek hydrodynamic needle-entry pink-noise swish + 3 damped bubble-cavity impulses (zero 1150Hz beep)."""
    n = max(1, int(SR * duration))
    t = np.linspace(0, duration, n, endpoint=False)
    rng = np.random.default_rng(808)

    # Warm water-silk pink-noise swish (450-2100 Hz, 6ms raised-cosine attack)
    swish_len = min(0.14, max(0.02, duration * 0.7))
    attack = min(0.006, swish_len * 0.25)
    atk_env = np.where(t < attack, 0.5 - 0.5 * np.cos(np.pi * np.clip(t / max(1e-6, attack), 0.0, 1.0)), 1.0)
    decay_env = np.exp(-np.maximum(t - attack, 0.0) * (4.2 / swish_len))
    silk = _bandpass(_pink_noise(n, rng), 450.0, 2100.0, order=3)
    silk /= max(1e-6, float(np.max(np.abs(silk))))
    swish = silk * atk_env * decay_env * 0.62

    # 3 short damped bubble-cavity impulses (390->510, 680->860, 510->650 Hz, 12ms decay, 0.5ms soft onset)
    bubbles = np.zeros(n, dtype=np.float64)
    specs = (
        (0.003, 390.0, 510.0, 0.36),
        (0.022, 680.0, 860.0, 0.28),
        (0.048, 510.0, 650.0, 0.20),
    )
    for off_s, f0, f1, amp in specs:
        p0 = int(off_s * SR)
        if p0 >= n - 12:
            continue
        seg_n = min(int(0.045 * SR), n - p0)
        ts = np.arange(seg_n, dtype=np.float64) / SR
        f_inst = f0 + (f1 - f0) * (1.0 - np.exp(-ts / 0.006))
        onset = np.minimum(1.0, ts / 0.0005)
        env = onset * np.exp(-ts / 0.012)
        bubbles[p0 : p0 + seg_n] += np.sin(2.0 * np.pi * np.cumsum(f_inst) / SR) * env * amp

    return _apply_smooth_edges(np.tanh((swish + bubbles) * 1.05) * 0.65, 0.0015, 0.020)


def sfx_golf_driver_hit(duration: float = 0.55) -> np.ndarray:
    """Crisp titanium driver hollow ping + compressed urethane ball pop + brief launch swoosh."""
    n = max(1, int(duration * SR))
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(601)

    # Layer 1: Hollow titanium driver head ping (~1.8kHz + 3.4kHz fast decay)
    ti_ping = _damped_modal_cluster(
        n,
        [1820.0, 2640.0, 3420.0, 4950.0],
        [0.065, 0.042, 0.032, 0.016],
        [1.0, 0.42, 0.85, 0.28],
        rng,
        noise_excite_ms=2.5,
    )
    ti_ping = _bandpass(ti_ping, 900.0, 6200.0, order=2)

    # Layer 2: Compressed urethane golf ball pop (punchy 280Hz -> 90Hz pitch-drop transient)
    f_pop = 90.0 + 190.0 * np.exp(-t / 0.014)
    pop_env = np.minimum(1.0, t / 0.0012) * np.exp(-t / 0.026)
    ball_pop = np.sin(2.0 * np.pi * np.cumsum(f_pop) / SR) * pop_env
    impact_snap = _bandpass(rng.normal(0.0, 1.0, n), 420.0, 2400.0, order=2) * np.exp(-t / 0.005) * 0.55

    # Layer 3: Tiny post-impact club/ball launch swoosh tail
    swoosh_env = np.minimum(1.0, np.maximum(0.0, t - 0.015) / 0.025) * np.exp(-np.maximum(0.0, t - 0.03) / 0.085)
    swoosh_tail = _bandpass(_pink_noise(n, rng), 320.0, 2100.0, order=2) * swoosh_env * 0.24

    mix = ti_ping * 0.78 + ball_pop * 0.92 + impact_snap + swoosh_tail
    return _apply_smooth_edges(np.tanh(mix * 1.05) * 0.85, 0.0015, 0.025)


def sfx_turf_impact(duration: float = 0.45) -> np.ndarray:
    """Muffled soft grass/soil thud (110Hz->45Hz thump + brief grass rustle, zero metallic clang)."""
    n = max(1, int(duration * SR))
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(602)

    # Layer 1: Low-passed 110Hz -> 45Hz soil/turf impact thump
    f_thump = 45.0 + 65.0 * np.exp(-t / 0.018)
    thump_env = np.minimum(1.0, t / 0.003) * np.exp(-t / 0.044)
    thump = _lowpass(np.sin(2.0 * np.pi * np.cumsum(f_thump) / SR) * thump_env, 240.0, order=3)
    soil_body = _lowpass(_brown_noise(n, rng), 150.0, order=3) * np.minimum(1.0, t / 0.004) * np.exp(-t / 0.055)

    # Layer 2: Brief filtered grass blade rustle (with subtle tiny turf skip)
    rustle_env = np.minimum(1.0, t / 0.006) * np.exp(-t / 0.065)
    if duration > 0.25:
        skip_t = t - 0.135
        rustle_env = rustle_env + 0.32 * np.where(skip_t >= 0.0, np.minimum(1.0, skip_t / 0.006) * np.exp(-skip_t / 0.045), 0.0)
    grass_rustle = _bandpass(_pink_noise(n, rng), 750.0, 3200.0, order=2) * rustle_env

    mix = thump * 0.95 + soil_body * 0.48 + grass_rustle * 0.34
    return _apply_smooth_edges(np.tanh(mix * 1.05) * 0.78, 0.0015, 0.025)


def sfx_caliper_click(duration: float = 0.25) -> np.ndarray:
    """Tactile stainless-steel caliper housing resonance + thumb-slide whisper + crisp detent click."""
    n = max(1, int(duration * SR))
    rng = np.random.default_rng(603)

    # 1. Caliper beam/jaw housing resonance (190 / 340 Hz, 18-28 ms)
    housing = _damped_modal_cluster(
        n,
        [190.0, 340.0],
        [0.028, 0.018],
        [1.0, 0.65],
        rng,
        noise_excite_ms=5.0,
    )

    # 2. 45 ms pink-noise precision jaw slide (900-2800 Hz)
    slide_n = min(n, int(0.045 * SR))
    slide = np.zeros(n, dtype=np.float64)
    if slide_n > 8:
        ts = np.arange(slide_n, dtype=np.float64) / SR
        slide_env = np.sin(np.pi * np.linspace(0.0, 1.0, slide_n)) ** 0.8 * np.exp(-ts / 0.025)
        slide[:slide_n] = _bandpass(_pink_noise(slide_n, rng), 900.0, 2800.0, order=2) * slide_env * 0.42

    # 3. Crisp detent click modes [1150, 1980, 3250] Hz + tiny settle click
    click = _damped_modal_cluster(
        n,
        [1150.0, 1980.0, 3250.0],
        [0.014, 0.009, 0.006],
        [0.85, 1.0, 0.62],
        rng,
        noise_excite_ms=1.8,
    )
    settle = np.zeros(n, dtype=np.float64)
    p1 = int(0.026 * SR)
    if p1 < n - 128:
        seg = n - p1
        settle[p1:] = _damped_modal_cluster(
            seg,
            [1280.0, 2240.0],
            [0.009, 0.006],
            [0.75, 0.55],
            rng,
            noise_excite_ms=1.2,
        ) * 0.28

    mix = _lowpass(housing * 0.46 + slide + click * 0.78 + settle, 5200.0, order=2)
    return _apply_smooth_edges(np.tanh(mix * 1.0) * 0.72, 0.0015, 0.020)


def sfx_can_pop_fizz(duration: float = 0.62) -> np.ndarray:
    """Aluminum can-body thump + pull-tab snap + effervescent pink-noise CO2 fizz (no 7200Hz ping)."""
    n = max(1, int(duration * SR))
    rng = np.random.default_rng(701)

    # 1. 140 Hz pressurized aluminum can-body thump
    can_body = _damped_modal_cluster(
        n,
        [140.0, 265.0],
        [0.036, 0.020],
        [1.0, 0.52],
        rng,
        noise_excite_ms=6.0,
    )

    # 2. Tab snap modes [520, 1080, 2150, 3400] Hz
    tab_crack = _damped_modal_cluster(
        n,
        [520.0, 1080.0, 2150.0, 3400.0],
        [0.022, 0.014, 0.009, 0.005],
        [0.72, 0.95, 1.0, 0.58],
        rng,
        noise_excite_ms=2.2,
    )

    # 3. Pink-noise CO2 fizz (1800-6500 Hz) modulated by stochastic micro-bubble pops
    fizz = np.zeros(n, dtype=np.float64)
    p0 = int(0.012 * SR)
    if p0 < n - 128:
        seg_n = n - p0
        seg_t = np.arange(seg_n, dtype=np.float64) / SR
        pink_fizz = _bandpass(_pink_noise(seg_n, rng), 1800.0, 6500.0, order=2)
        pop_mod = np.ones(seg_n, dtype=np.float64) * 0.62
        n_pops = max(8, int(45 * (seg_n / SR)))
        for _ in range(n_pops):
            pi = int(rng.integers(0, max(1, seg_n - 24)))
            plen = min(int(0.008 * SR), seg_n - pi)
            if plen > 2:
                pt = np.arange(plen, dtype=np.float64) / SR
                pop_mod[pi : pi + plen] += rng.uniform(0.35, 0.95) * np.exp(-pt / 0.0018)
        env = (1.0 - np.exp(-seg_t / 0.012)) * np.exp(-seg_t / 0.19)
        fizz[p0:] = pink_fizz * pop_mod * env * 0.52

    mix = can_body * 0.62 + tab_crack * 0.85 + fizz
    return _apply_smooth_edges(np.tanh(mix * 1.05) * 0.80, 0.0015, 0.025)


def sfx_aluminum_bulge_ping(duration: float = 0.52) -> np.ndarray:
    """Thin aluminum oil-canning buckle snap: 6ms asymmetrical buckle pulse exciting 5 fast-damped shell modes."""
    n = max(1, int(duration * SR))
    rng = np.random.default_rng(702)
    t = np.arange(n, dtype=np.float64) / SR

    # 1. 6 ms asymmetrical membrane buckle pulse (145 / 310 Hz oil-canning thump)
    pulse_env = np.minimum(1.0, t / 0.0008) * np.exp(-t / 0.006)
    buckle_pulse = (
        0.65 * np.sin(2.0 * np.pi * 145.0 * t + 0.25)
        + 0.45 * np.sin(2.0 * np.pi * 310.0 * t + 0.9)
        + 0.25 * _bandpass(_pink_noise(n, rng), 130.0, 520.0, order=2)
    ) * pulse_env

    # 2. 5 fast-damped thin-aluminum shell modes (410-2680 Hz)
    shell = _damped_modal_cluster(
        n,
        [410.0, 745.0, 1180.0, 1890.0, 2680.0],
        [0.048, 0.036, 0.024, 0.015, 0.009],
        [0.95, 1.0, 0.72, 0.45, 0.22],
        rng,
        noise_excite_ms=3.5,
    )

    mix = _highpass(buckle_pulse * 0.95 + shell * 0.74, 95.0, order=2)
    return _apply_smooth_edges(np.tanh(mix * 1.05) * 0.80, 0.0015, 0.025)


def sfx_camera_cut_punch(duration: float = 0.11, seed: int = 709) -> np.ndarray:
    """Ultra-subtle air-displacement breath on major act/environment shifts (never loud or repetitive)."""
    n = max(1, int(duration * SR))
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(int(seed))
    f_base = rng.uniform(44.0, 56.0)
    f_sub = f_base + 48.0 * np.exp(-t / 0.014)
    thump = np.sin(2.0 * np.pi * np.cumsum(f_sub) / SR) * np.minimum(1.0, t / 0.003) * np.exp(-t / 0.028)
    air = _bandpass(_pink_noise(n, rng), rng.uniform(220.0, 340.0), rng.uniform(1400.0, 1900.0), order=2) * np.minimum(1.0, t / 0.004) * np.exp(-t / 0.024)
    mix = thump * 0.36 + air * 0.18
    return _apply_smooth_edges(np.tanh(mix) * 0.22, 0.0015, 0.015)


def sfx_hot_brake_screech(duration: float = 0.85) -> np.ndarray:
    """Overheated semi-truck brake rotor squeal via high-Q friction noise (1450/2350 Hz) + chaotic stick-slip AM + tire roar."""
    n = max(1, int(duration * SR))
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(721)
    env = np.minimum(1.0, t / 0.04) * np.exp(-np.maximum(0.0, t - 0.18) / 0.42)

    # High-Q bandpassed friction noise (1450 / 2350 Hz) — organic rotor friction, zero raw sine oscillators
    src_noise = _pink_noise(n, rng)
    b1, a1 = iirpeak(1450.0 / (SR * 0.5), Q=18.0)
    b2, a2 = iirpeak(2350.0 / (SR * 0.5), Q=20.0)
    res1 = lfilter(b1, a1, src_noise)
    res2 = lfilter(b2, a2, _pink_noise(n, rng))
    res1 /= max(1e-6, float(np.std(res1)))
    res2 /= max(1e-6, float(np.std(res2)))

    # Chaotic stick-slip AM flutter (12-34 Hz)
    am_freq = 21.0 + 9.0 * np.sin(2.0 * np.pi * 3.7 * t) + 3.5 * np.cos(2.0 * np.pi * 7.1 * t)
    stick_slip = 0.42 + 0.58 * np.clip(
        0.5 + 0.45 * np.sin(2.0 * np.pi * np.cumsum(am_freq) / SR) + 0.25 * np.cos(2.0 * np.pi * 31.0 * t),
        0.0,
        1.0,
    )
    friction_body = _bandpass(_pink_noise(n, rng), 1150.0, 3800.0, order=2) * 0.35
    squeal = (res1 * 0.42 + res2 * 0.32 + friction_body) * stick_slip * env * 0.28

    road_roar = _bandpass(_brown_noise(n, rng), 55.0, 220.0, order=2) * env * 0.80
    air_hiss = _bandpass(_pink_noise(n, rng), 320.0, 1950.0, order=2) * env * 0.44
    mix = road_roar + air_hiss + squeal
    return _apply_smooth_edges(np.tanh(mix * 1.05) * 0.82, 0.004, 0.030)


def sfx_gravel_arrestor_plow(duration: float = 1.25) -> np.ndarray:
    """Heavy 40-ton rubber tires plunging axle-deep into loose river pea-gravel (dense stone crunch + bog-down drag)."""
    n = max(1, int(duration * SR))
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(722)

    entry_thud = _damped_modal_cluster(n, [46.0, 78.0, 132.0], [0.24, 0.16, 0.09], [1.0, 0.75, 0.42], rng, noise_excite_ms=22.0)
    drag_env = np.minimum(1.0, t / 0.03) * np.exp(-t / 0.62)
    trench_drag = _bandpass(_pink_noise(n, rng), 180.0, 1650.0, order=2) * drag_env * 0.62

    stones = np.zeros(n, dtype=np.float64)
    if duration > 0.04 and n > 256:
        for k in range(110):
            u = (k / 110.0) ** 1.35
            off = max(
                0,
                int(min(max(0.0, duration - 0.06), 0.01 + u * max(0.0, duration - 0.08) + rng.uniform(0.0, 0.018)) * SR),
            )
            if off < 0 or off >= n - 256:
                continue
            seg = min(int(0.045 * SR), n - off)
            if seg <= 16:
                continue
            f0 = rng.uniform(950.0, 3800.0)
            pebble = _damped_modal_cluster(
                seg,
                [f0, f0 * 1.54, f0 * 2.28],
                [0.011, 0.007, 0.004],
                [1.0, 0.68, 0.35],
                rng,
                noise_excite_ms=1.8,
            )
            stones[off : off + seg] += pebble * rng.uniform(0.11, 0.24) * np.exp(-(off / SR) * 1.35)

    mix = entry_thud * 0.78 + trench_drag + stones * 0.92
    return _apply_smooth_edges(np.tanh(mix * 1.05) * 0.86, 0.004, 0.035)


def sfx_pebble_cascade(duration: float = 0.68) -> np.ndarray:
    """Crisp macro stone-on-stone rolling shear as smooth round river pebbles flow around a sinking tire."""
    n = max(1, int(duration * SR))
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(723)
    bed_shh = _bandpass(_pink_noise(n, rng), 650.0, 4200.0, order=2) * np.sin(np.pi * np.clip(t / max(1e-6, duration), 0.0, 1.0)) * 0.32
    clicks = np.zeros(n, dtype=np.float64)
    max_off_s = max(0.01, duration - 0.05)
    if duration > 0.02 and n > 64:
        for _ in range(75):
            off = int(rng.uniform(0.01, max_off_s) * SR)
            if off < 0 or off >= n:
                continue
            seg = min(int(0.035 * SR), n - off)
            if seg <= 16:
                continue
            f0 = rng.uniform(1250.0, 4600.0)
            tick = _damped_modal_cluster(seg, [f0, f0 * 1.67], [0.009, 0.005], [1.0, 0.55], rng, noise_excite_ms=1.4)
            clicks[off : off + seg] += tick * rng.uniform(0.09, 0.20)
    mix = bed_shh + clicks
    return _apply_smooth_edges(np.tanh(mix * 1.05) * 0.74, 0.004, 0.025)


def sfx_rock_compaction_thud(duration: float = 0.52) -> np.ndarray:
    """Hard locked-rock impact + sharp tire bounce shock when jagged crushed stone compacts solid."""
    n = max(1, int(duration * SR))
    rng = np.random.default_rng(724)
    slab = _damped_modal_cluster(n, [58.0, 108.0, 215.0, 640.0], [0.15, 0.09, 0.05, 0.022], [1.0, 0.82, 0.50, 0.35], rng, noise_excite_ms=9.0)
    grit = _bandpass(_pink_noise(n, rng), 800.0, 4500.0, order=2) * np.exp(-np.arange(n) / (0.018 * SR)) * 0.48
    return _apply_smooth_edges(np.tanh((slab * 1.05 + grit) * 1.05) * 0.80, 0.0015, 0.025)


def sfx_hydraulic_press_stamp(duration: float = 0.65) -> np.ndarray:
    """Heavy industrial steel stamping die impact + pneumatic exhaust release."""
    n = max(1, int(duration * SR))
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(711)
    die_slam = _damped_modal_cluster(
        n,
        [52.0, 96.0, 184.0, 420.0, 1180.0],
        [0.18, 0.12, 0.07, 0.04, 0.02],
        [1.0, 0.85, 0.60, 0.45, 0.30],
        rng,
        noise_excite_ms=10.0,
    )
    hiss_env = np.where(t > 0.06, (1.0 - np.exp(-np.maximum(0.0, t - 0.06) / 0.015)) * np.exp(-np.maximum(0.0, t - 0.06) / 0.18), 0.0)
    pneum = _bandpass(_pink_noise(n, rng), 1200.0, 6200.0, order=2) * hiss_env * 0.42
    return _apply_smooth_edges(np.tanh((die_slam * 1.15 + pneum) * 1.05) * 0.88, 0.0015, 0.025)


def sfx_metal_lever_snap(duration: float = 0.28) -> np.ndarray:
    """Crisp tactile spring-steel latch / lever detent snap."""
    n = max(1, int(duration * SR))
    rng = np.random.default_rng(713)
    click = _damped_modal_cluster(
        n,
        [680.0, 1540.0, 3120.0, 5200.0],
        [0.024, 0.016, 0.010, 0.006],
        [0.65, 1.0, 0.82, 0.45],
        rng,
        noise_excite_ms=2.2,
    )
    body = _damped_modal_cluster(n, [115.0, 210.0], [0.045, 0.028], [0.8, 0.5], rng, noise_excite_ms=6.0)
    return _apply_smooth_edges(np.tanh((click * 0.95 + body * 0.55) * 1.1) * 0.82, 0.0015, 0.020)


def sfx_flesh_grip_thud(duration: float = 0.24) -> np.ndarray:
    """Warm organic hand grab / skin-on-housing tactile thud for Frame-0 hooks."""
    n = max(1, int(duration * SR))
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(715)
    palm_thud = _lowpass(np.sin(2.0 * np.pi * np.cumsum(68.0 + 95.0 * np.exp(-t / 0.015)) / SR), 320.0) * np.exp(-t / 0.038)
    friction = _bandpass(_pink_noise(n, rng), 380.0, 2600.0, order=2) * np.minimum(1.0, t / 0.005) * np.exp(-t / 0.045)
    return _apply_smooth_edges(np.tanh((palm_thud * 0.85 + friction * 0.38) * 1.05) * 0.76, 0.0015, 0.020)


SFX_GENERATORS = {
    "whoosh": lambda dur=0.30: sfx_whoosh(dur, True),
    "whoosh_up": lambda dur=0.30: sfx_whoosh(dur, True),
    "whoosh_down": lambda dur=0.32: sfx_whoosh(dur, False),
    "camera_cut_punch": lambda dur=0.11: sfx_camera_cut_punch(dur),
    "hot_brake_screech": lambda dur=0.85: sfx_hot_brake_screech(dur),
    "gravel_arrestor_plow": lambda dur=1.25: sfx_gravel_arrestor_plow(dur),
    "pebble_cascade": lambda dur=0.68: sfx_pebble_cascade(dur),
    "rock_compaction_thud": lambda dur=0.52: sfx_rock_compaction_thud(dur),
    "hydraulic_press_stamp": lambda dur=0.65: sfx_hydraulic_press_stamp(dur),
    "metal_lever_snap": lambda dur=0.28: sfx_metal_lever_snap(dur),
    "flesh_grip_thud": lambda dur=0.24: sfx_flesh_grip_thud(dur),
    "abyss_ping": lambda dur=1.8: sfx_deep_hull_creak(dur),
    "deep_hull_creak": lambda dur=1.8: sfx_deep_hull_creak(dur),
    "sonic_boom": lambda dur=0.68: sfx_sonic_boom(dur),
    "water_plip": lambda dur=0.22: sfx_water_plip(dur),
    "thermal_crack": lambda dur=0.85: sfx_thermal_acrylic_crack(dur),
    "glass_crack": lambda dur=0.75: sfx_glass_crack(dur),
    "shatter": lambda dur=1.15: sfx_shatter_implosion(dur),
    "water_rush": lambda dur=1.40: sfx_water_rush(dur),
    "pressure_groan": lambda dur=1.50: sfx_pressure_groan(dur),
    "steel_lock": lambda dur=0.58: sfx_steel_lock(dur),
    "iron_clang": lambda dur=0.48: sfx_iron_clang(dur),
    "golf_driver_hit": lambda dur=0.55: sfx_golf_driver_hit(dur),
    "turf_impact": lambda dur=0.45: sfx_turf_impact(dur),
    "caliper_click": lambda dur=0.25: sfx_caliper_click(dur),
    "can_pop_fizz": lambda dur=0.62: sfx_can_pop_fizz(dur),
    "aluminum_bulge_ping": lambda dur=0.52: sfx_aluminum_bulge_ping(dur),
}


def _resolve_cc0_sample_path(sfx_type: str) -> Path | None:
    try:
        from pipeline.audio_harvester import resolve_audio_sample
    except ImportError:
        return None
    try:
        p = resolve_audio_sample(sfx_type, allow_network=False)
        if p is not None:
            path = Path(p)
            if path.exists() and path.is_file():
                return path
    except Exception:
        return None
    return None


def _resolve_cc0_music_bed_path(mood: str = "curiosity_doc") -> Path | None:
    try:
        from pipeline.audio_harvester import resolve_music_bed
    except ImportError:
        return None
    try:
        p = resolve_music_bed(mood, allow_network=False)
        if p is not None:
            path = Path(p)
            if path.exists() and path.is_file():
                return path
    except Exception:
        return None
    return None


def _resample_to_sr(audio: np.ndarray, orig_sr: int, target_sr: int = SR) -> np.ndarray:
    if orig_sr == target_sr or orig_sr <= 0 or audio.shape[0] == 0:
        return audio
    frac = Fraction(int(target_sr), int(orig_sr)).limit_denominator(256)
    return resample_poly(audio, frac.numerator, frac.denominator, axis=0)


def _load_cc0_sfx_sample(path: Path, kind: str, target_dur: float | None = None) -> np.ndarray | None:
    try:
        data, orig_sr = sf.read(str(path), dtype="float64", always_2d=True)
    except Exception:
        return None
    if data.size == 0 or data.shape[0] < 8:
        return None
    if not np.all(np.isfinite(data)):
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    if data.shape[1] > 2:
        data = np.mean(data, axis=1, keepdims=True)
    data = _resample_to_sr(data, int(orig_sr), SR)
    peak = float(np.max(np.abs(data)))
    if peak < 1e-5:
        return None

    # Trim dead leading silence >15ms while retaining a 3ms natural onset pre-roll
    env = np.max(np.abs(data), axis=1)
    active = np.where(env > peak * 0.005)[0]
    if active.size > 0 and int(active[0]) > int(0.015 * SR):
        start_idx = max(0, int(active[0]) - int(0.003 * SR))
        data = data[start_idx:]

    max_dur = float(target_dur) if target_dur is not None else max(_DEFAULT_CUE_DURATIONS.get(kind, 0.75) * 1.35, 0.45)
    max_n = max(16, int(max_dur * SR))
    if data.shape[0] > max_n:
        data = data[:max_n]

    peak = float(np.max(np.abs(data)))
    if peak < 1e-5:
        return None
    if kind == "camera_cut_punch":
        target_peak = 0.28
    elif kind in ("whoosh", "whoosh_up", "whoosh_down"):
        target_peak = 0.58
    else:
        target_peak = 0.78
    return data * (target_peak / peak)


def _humanize_cue_audio(
    audio: np.ndarray,
    idx: int,
    kind: str,
    t_start: float,
    pan: float,
) -> np.ndarray:
    """Apply deterministic per-cue pitch/rate variation, micro-gain, smooth fades, and stereo pan spread."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.shape[1] > 2:
        arr = np.mean(arr, axis=1, keepdims=True)

    digest = hashlib.blake2b(f"{idx}:{kind}:{round(t_start, 3):.3f}".encode("utf-8"), digest_size=8).digest()
    rng = np.random.default_rng(int.from_bytes(digest, "little"))

    # Pitch/playback rate jitter via polyphase resampling
    rate = float(rng.uniform(0.975, 1.025) if kind in _PITCHED_SFX else rng.uniform(0.94, 1.06))
    if arr.shape[0] >= 32:
        frac = Fraction(1.0 / rate).limit_denominator(100)
        resampled = resample_poly(arr, frac.numerator, frac.denominator, axis=0)
        if resampled.shape[0] >= 8:
            arr = resampled

    # Micro gain +-1.2 dB (0.87-1.15x)
    arr = arr * float(rng.uniform(0.87, 1.15))

    # Raised-cosine fade-in (1.5 ms impacts / 4 ms textures) & fade-out (20-35 ms, clamped for short clips)
    fade_in_s = 0.0015 if kind in _IMPACT_SFX else 0.004
    fade_out_s = float(rng.uniform(0.020, 0.035))
    arr = _apply_smooth_edges(arr, fade_in_s=fade_in_s, fade_out_s=fade_out_s)

    # Subtle alternating stereo pan spread when caller leaves pan == 0.0
    if abs(pan) < 1e-6:
        sign = -1.0 if (idx % 2 == 1) else 1.0
        spread = float(rng.uniform(0.02, 0.10) if kind in _CENTERED_IMPACT_SFX else rng.uniform(0.08, 0.26))
        eff_pan = sign * spread
    else:
        eff_pan = float(pan)

    if arr.shape[1] == 1:
        return _stereo_pan(arr[:, 0], eff_pan)
    clipped_pan = float(np.clip(eff_pan, -0.95, 0.95))
    lg = float(np.sqrt(1.0 - clipped_pan))
    rg = float(np.sqrt(1.0 + clipped_pan))
    return np.stack([arr[:, 0] * lg, arr[:, 1] * rg], axis=1)


def _master_sfx_bus(sfx_track: np.ndarray) -> np.ndarray:
    """Apply SFX bus EQ (35Hz HPF, 8.5kHz LPF, -3.5dB@3kHz voice pocket), subtle room glue, and soft ceiling."""
    n_tot = sfx_track.shape[0]
    if n_tot < 8 or not np.any(sfx_track != 0.0):
        return sfx_track

    x = _highpass(sfx_track, 35.0, order=2)
    x = _lowpass(x, 8500.0, order=3)
    x = _peaking_eq(x, f0=3000.0, db_gain=-3.5, q=1.1)

    # Subtle room glue: parallel wet bus (HPF 180Hz, LPF 4200Hz, 4 stereo early-reflection taps) blended @ -16 dB
    wet_src = _highpass(x, 180.0, order=2)
    wet_src = _lowpass(wet_src, 4200.0, order=2)
    wet = np.zeros_like(x)
    taps = (
        (0.0110, 0.0145, 10.0 ** (-18.0 / 20.0)),
        (0.0230, 0.0285, -(10.0 ** (-22.0 / 20.0))),
        (0.0390, 0.0460, 10.0 ** (-26.0 / 20.0)),
        (0.0570, 0.0640, -(10.0 ** (-30.0 / 20.0))),
    )
    for dl_s, dr_s, g_tap in taps:
        dl = int(round(dl_s * SR))
        dr = int(round(dr_s * SR))
        if dl < n_tot:
            wet[dl:, 0] += g_tap * wet_src[: n_tot - dl, 0]
        if dr < n_tot:
            wet[dr:, 1] += g_tap * wet_src[: n_tot - dr, 1]

    glued = x + (10.0 ** (-16.0 / 20.0)) * wet
    limited = _soft_knee_limit(glued, threshold=0.708, ceiling=0.841)
    return _apply_smooth_edges(limited, fade_in_s=0.001, fade_out_s=0.012)


def _schroeder_allpass(x: np.ndarray, delay_samples: int, gain: float = 0.5) -> np.ndarray:
    if delay_samples <= 0 or x.size == 0:
        return x
    b = np.zeros(delay_samples + 1, dtype=np.float64)
    a = np.zeros(delay_samples + 1, dtype=np.float64)
    b[0] = -gain
    b[delay_samples] = 1.0
    a[0] = 1.0
    a[delay_samples] = -gain
    return lfilter(b, a, x)


def _ensure_bed_mono_compat(bed_stereo: np.ndarray, min_corr: float = 0.35) -> np.ndarray:
    """Narrow M/S side energy gently if needed so L/R correlation >= min_corr and mono sum stays solid."""
    if bed_stereo.shape[0] < 16:
        return bed_stereo
    std_l = float(np.std(bed_stereo[:, 0]))
    std_r = float(np.std(bed_stereo[:, 1]))
    if std_l < 1e-8 or std_r < 1e-8:
        return bed_stereo
    corr = float(np.corrcoef(bed_stereo[:, 0], bed_stereo[:, 1])[0, 1])
    if not np.isfinite(corr) or corr >= min_corr:
        return bed_stereo
    work = bed_stereo.copy()
    if corr < 0.0:
        work[:, 1] = -work[:, 1]
    mid = 0.5 * (work[:, 0] + work[:, 1])
    if float(np.std(mid)) < 0.15 * max(std_l, std_r):
        dom = work[:, 0] if std_l >= std_r else work[:, 1]
        return np.stack([dom, dom], axis=1)
    side = 0.5 * (work[:, 0] - work[:, 1])
    for scale in (0.7, 0.5, 0.35, 0.2, 0.0):
        cand_l = mid + scale * side
        cand_r = mid - scale * side
        c = float(np.corrcoef(cand_l, cand_r)[0, 1])
        if np.isfinite(c) and c >= min_corr:
            return np.stack([cand_l, cand_r], axis=1)
    return np.stack([mid, mid], axis=1)


def _decorrelate_bed_stereo(bed_mono: np.ndarray) -> np.ndarray:
    """Create comb-free M/S stereo width via complementary Schroeder all-pass side signal (corr >= +0.35)."""
    if bed_mono.size < 32:
        return np.stack([bed_mono, bed_mono], axis=1)
    side_bp = _bandpass(bed_mono, 180.0, 2600.0, order=2)
    ap1 = _schroeder_allpass(side_bp, int(0.0037 * SR), gain=0.55)
    ap2 = _schroeder_allpass(ap1, int(0.0079 * SR), gain=0.50)
    alpha = 0.38
    stereo = np.stack([bed_mono + alpha * ap2, bed_mono - alpha * ap2], axis=1)
    return _ensure_bed_mono_compat(stereo, min_corr=0.40)


def _loop_with_crossfade(segment: np.ndarray, n_total: int, xfade_s: float = 0.8) -> np.ndarray:
    m = segment.shape[0]
    if m >= n_total:
        return segment[:n_total].copy()
    xfade = min(int(xfade_s * SR), max(16, m // 3))
    hop = max(1, m - xfade)
    win_in = np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, xfade))[:, None]
    win_out = np.cos(0.5 * np.pi * np.linspace(0.0, 1.0, xfade))[:, None]

    out = np.zeros((n_total, segment.shape[1]), dtype=np.float64)
    pos = 0
    first = True
    while pos < n_total:
        avail = min(m, n_total - pos)
        chunk = segment[:avail].copy()
        if not first:
            ov = min(xfade, avail)
            out[pos : pos + ov] *= win_out[:ov]
            chunk[:ov] *= win_in[:ov]
        out[pos : pos + avail] += chunk
        if pos + m >= n_total:
            break
        pos += hop
        first = False
    return out


def _load_cc0_music_bed(
    path: Path,
    total_duration: float,
    act_breaks: list[float] | None = None,
) -> np.ndarray | None:
    try:
        data, orig_sr = sf.read(str(path), dtype="float64", always_2d=True)
    except Exception:
        return None
    if data.size == 0 or data.shape[0] < 32:
        return None
    if not np.all(np.isfinite(data)):
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        mono = np.mean(data, axis=1)
        data = np.stack([mono, mono], axis=1)

    data = _resample_to_sr(data, int(orig_sr), SR)
    rms = float(np.sqrt(np.mean(data**2)))
    if rms < 1e-6:
        return None

    # Normalize calibrated underscore level before looping so voice-to-bed SNR stays clean
    data = data * (0.11 / rms)
    peak = float(np.max(np.abs(data)))
    if peak > 0.48:
        data = data * (0.48 / peak)

    n_total = max(1, int(np.ceil(max(0.01, total_duration) * SR)))
    looped = _loop_with_crossfade(data, n_total, xfade_s=0.8)
    looped = _lowpass(looped, 4800.0, order=2)
    looped = _peaking_eq(looped, f0=2800.0, db_gain=-2.8, q=1.0)

    # Smooth act transitions only (no choppy pause scoops)
    if act_breaks:
        act_env = np.ones(n_total, dtype=np.float64)
        for bt in act_breaks:
            c = int(float(bt) * SR)
            w = int(0.45 * SR)
            s0, e0 = max(0, c - w), min(n_total, c + w)
            if e0 > s0 + 4:
                act_env[s0:e0] *= 1.0 - 0.22 * np.hanning(e0 - s0)
        looped *= act_env[:, None]

    looped = _ensure_bed_mono_compat(looped, min_corr=0.35)
    return _apply_smooth_edges(looped, fade_in_s=0.15, fade_out_s=0.45)


def render_sfx_and_bed_mix(
    total_duration: float,
    cues: list[dict],
    out_sfx_wav: Path,
    out_bed_wav: Path,
    act_breaks: list[float] | None = None,
    pause_windows: list[dict] | None = None,
    cut_times_s: list[float] | None = None,
) -> tuple[Path, Path]:
    """Mix timestamped tactile Foley cues, frame-locked cut punches, and continuous underscore to stereo 48kHz WAVs."""
    del cut_times_s  # Preserved in signature for 100% backward compatibility.
    n_total = max(1, int(np.ceil(max(0.01, total_duration) * SR)))
    sfx_track = np.zeros((n_total, 2), dtype=np.float64)

    all_cues = list(cues)
    # Guardrail 3: Keep cut transitions ultra-subtle — only add a soft varied air breath on major act shifts
    # that don't already have a physical material Foley cue within 0.35s (never hammering every cut!)
    transition_ts = list(act_breaks or [])
    if transition_ts:
        cue_ts = [float(c.get("time", 0.0)) for c in all_cues]
        for tidx, ct in enumerate(transition_ts):
            if 0.35 < float(ct) < (total_duration - 0.35):
                if not any(abs(float(ct) - existing_t) < 0.35 for existing_t in cue_ts):
                    all_cues.append(
                        {
                            "type": "camera_cut_punch",
                            "time": max(0.0, float(ct) - 0.012),
                            "gain": 0.14,
                            "pan": 0.0,
                            "_seed": 709 + tidx * 17,
                        }
                    )

    for idx, cue in enumerate(all_cues):
        kind = cue["type"]
        t_start = float(cue["time"])
        gain = float(cue.get("gain", 0.65))
        pan = float(cue.get("pan", 0.0))
        gen = SFX_GENERATORS.get(kind)
        if not gen:
            continue
        dur_val = cue.get("duration")

        # Prefer real CC0 audio sample when available locally, falling back seamlessly to upgraded modal DSP
        raw_audio: np.ndarray | None = None
        sample_path = _resolve_cc0_sample_path(kind)
        if sample_path is not None:
            raw_audio = _load_cc0_sfx_sample(sample_path, kind, target_dur=float(dur_val) if dur_val is not None else None)

        if raw_audio is None:
            if kind == "camera_cut_punch" and "_seed" in cue:
                raw_audio = sfx_camera_cut_punch(float(dur_val) if dur_val is not None else 0.11, seed=int(cue["_seed"]))
            else:
                raw_audio = gen() if dur_val is None else gen(float(dur_val))

        humanized = _humanize_cue_audio(raw_audio, idx=idx, kind=kind, t_start=t_start, pan=pan) * gain
        pos = max(0, int(t_start * SR))
        if pos >= n_total:
            continue
        end = min(n_total, pos + humanized.shape[0])
        sfx_track[pos:end] += humanized[: end - pos]

    sfx_track = _master_sfx_bus(sfx_track)

    bed_stereo: np.ndarray | None = None
    bed_path = _resolve_cc0_music_bed_path("curiosity_doc")
    if bed_path is not None:
        bed_stereo = _load_cc0_music_bed(bed_path, total_duration, act_breaks=act_breaks)
    if bed_stereo is None:
        bed_mono = sfx_ambient_curiosity_bed(total_duration, act_breaks=act_breaks, pause_windows=pause_windows)
        if len(bed_mono) < n_total:
            bed_mono = np.pad(bed_mono, (0, n_total - len(bed_mono)))
        else:
            bed_mono = bed_mono[:n_total]
        bed_stereo = _decorrelate_bed_stereo(bed_mono)

    bed_stereo = _soft_knee_limit(bed_stereo, threshold=0.708, ceiling=0.841)

    out_sfx_wav.parent.mkdir(parents=True, exist_ok=True)
    out_bed_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_sfx_wav), sfx_track, SR, subtype="PCM_16")
    sf.write(str(out_bed_wav), bed_stereo, SR, subtype="PCM_16")
    return out_sfx_wav, out_bed_wav
