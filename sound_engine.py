import asyncio
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from gtts import gTTS
from scipy.signal import butter, sosfilt

from audio_analyzer import analyze_single_audio, learn_from_all_refs, load_wav_mono, normalize_to_mono_wav, save_wav
from config import (
    ABSURD_POOL,
    ARTIST_PRESETS,
    ASSOCIATIONS,
    REF_PROFILE_FILE,
    REFS_DIR,
    SAMPLE_RATE,
    USER_LAST_TRACK,
    USER_SAMPLES_ROOT,
    USER_TAGS_ROOT,
    VOICETAG_FX_MAP,
    VOICE_STYLES,
    get_user_cfg,
    load_json_file,
)
from web_audio import auto_seed_style_references, download_url, scrape_web_audio

HYPNOTIC_PROGRESSIONS = [
    [[0, 3, 7, 10, 14], [5, 8, 12, 15, 19], [3, 7, 10, 14, 17], [8, 12, 15, 19, 22]],
    [[0, 4, 7, 11, 14], [-3, 0, 4, 7, 11], [-7, -3, 0, 4, 7], [-5, 0, 2, 7, 12]],
    [[0, 7, 10, 14, 17], [-2, 5, 8, 12, 15], [-4, 3, 7, 10, 14], [-5, 2, 5, 11, 14]],
    [[0, 3, 6, 10, 13], [1, 4, 7, 11, 14], [6, 9, 12, 16, 19], [5, 8, 11, 15, 18]],
]


def run_ff(args: list[str]) -> None:
    res = subprocess.run(["ffmpeg", "-y", *args], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr[-300:])


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def lp_filter(sig: np.ndarray, cutoff_hz: float) -> np.ndarray:
    if len(sig) < 32:
        return sig
    nyq = SAMPLE_RATE * 0.5
    c = max(30.0, min(cutoff_hz, nyq * 0.95))
    sos = butter(3, c / nyq, btype="lowpass", output="sos")
    return sosfilt(sos, sig)


def hp_filter(sig: np.ndarray, cutoff_hz: float) -> np.ndarray:
    if len(sig) < 32:
        return sig
    nyq = SAMPLE_RATE * 0.5
    c = max(20.0, min(cutoff_hz, nyq * 0.92))
    sos = butter(3, c / nyq, btype="highpass", output="sos")
    return sosfilt(sos, sig)


def list_user_samples(user_id: int) -> list[Path]:
    d = USER_SAMPLES_ROOT / str(user_id)
    d.mkdir(parents=True, exist_ok=True)
    return sorted([p for p in d.iterdir() if p.is_file()])


def list_other_users_samples(user_id: int) -> list[Path]:
    others: list[Path] = []
    if not USER_SAMPLES_ROOT.exists():
        return others
    for udir in USER_SAMPLES_ROOT.iterdir():
        if udir.is_dir() and udir.name != str(user_id):
            for p in udir.iterdir():
                if p.is_file():
                    others.append(p)
    return others


def list_user_voicetags(user_id: int) -> list[Path]:
    d = USER_TAGS_ROOT / str(user_id)
    d.mkdir(parents=True, exist_ok=True)
    return sorted([p for p in d.iterdir() if p.is_file()])


def list_ref_tracks() -> list[Path]:
    return sorted([p for p in REFS_DIR.iterdir() if p.is_file()])


def synth_aggressive_bass(
    duration: float,
    root_midi: int,
    prog: list[list[int]],
    bpm: int,
    bass_type: str,
    bass_gain: float,
    seed_salt: int,
) -> np.ndarray:
    """Жёсткие, рваные и плотные басы в духе Rory in early 20s & Devi McCallion (saw_rip, oct_grind, fm_shred, sub_slam)."""
    rng = np.random.default_rng(seed_salt)
    total = int(SAMPLE_RATE * duration)
    out = np.zeros(total, dtype=np.float64)
    bar_sec = (60.0 / bpm) * 4.0
    bar_samples = max(1, int(SAMPLE_RATE * bar_sec))
    num_bars = int(np.ceil(duration / bar_sec))

    for b in range(num_bars):
        s = b * bar_samples
        if s >= total:
            break
        e = min(total, s + bar_samples)
        n = e - s
        t = np.linspace(0, n / SAMPLE_RATE, n, endpoint=False)
        chord = prog[b % len(prog)]
        next_chord = prog[(b + 1) % len(prog)]

        f_start = midi_to_hz(root_midi - 12 + chord[0])
        f_end = midi_to_hz(root_midi - 12 + next_chord[0])

        if bass_type == "saw_rip":
            # Резкая пила с модуляцией отсечки и октавным рывком
            steps = 8
            step_n = max(1, n // steps)
            sig = np.zeros(n, dtype=np.float64)
            for st in range(steps):
                ss = st * step_n
                ee = min(n, ss + step_n)
                tn = np.linspace(0, (ee - ss) / SAMPLE_RATE, ee - ss, endpoint=False)
                semi = chord[st % len(chord)] + (12 if st % 3 == 2 else 0)
                fn = midi_to_hz(root_midi - 12 + semi)
                saw = 2.0 * (tn * fn - np.floor(0.5 + tn * fn))
                env = np.exp(-tn * float(rng.uniform(5.5, 13.0)))
                cut = float(rng.uniform(450, 2600))
                sig[ss:ee] = lp_filter(np.tanh(saw * 2.8) * env, cut)
        elif bass_type == "oct_grind":
            # Скользящий октавный бас с резким переходом на следующий аккорд
            glide = 1.0 / (1.0 + np.exp(-22.0 * (t / max(0.1, n / SAMPLE_RATE) - 0.7)))
            freq = f_start + (f_end - f_start) * glide
            phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
            raw = np.tanh(np.sin(phase) * 3.5) * 0.65 + np.tanh(np.sin(phase * 2.0) * 2.8) * 0.45
            sig = lp_filter(raw, 1800.0)
        elif bass_type == "fm_shred":
            # Агрессивный FM-синтез с жёстким клипом и чистым саб-слоем
            mod_r = float(rng.choice([1.0, 2.0, 3.0, 4.0]))
            mod_idx = float(rng.uniform(4.5, 9.0)) * (0.4 + 0.6 * np.abs(np.sin(2 * np.pi * float(rng.uniform(1.2, 3.5)) * t)))
            fm = np.sin(2 * np.pi * f_start * t + np.sin(2 * np.pi * f_start * mod_r * t) * mod_idx)
            sub = np.sin(2 * np.pi * (f_start * 0.5) * t) * 0.55
            sig = lp_filter(np.tanh(fm * 3.0), 2200.0) * 0.75 + sub
        else:  # sub_slam
            # Глубокий продавливающий саб с жёсткой атакой
            env = np.minimum(1.0, t / 0.008) * np.exp(-t * float(rng.uniform(1.4, 3.2)))
            body = np.sin(2 * np.pi * f_start * t) * 0.85 + np.tanh(np.sin(2 * np.pi * f_start * 2.0 * t) * 2.5) * 0.35
            sig = lp_filter(body * env, 1100.0)

        out[s:e] = np.tanh(sig * (bass_gain * 0.95))

    return out


def make_aggressive_kick(
    kick_type: str,
    length_samples: int,
    sub_hz: float,
    drive: float,
    bass_gain: float,
    seed_salt: int,
    custom_src: Path | None = None,
) -> np.ndarray:
    """Хлесткие и агрессивные бочки (slam_kick, hard_punch, ring_kick) с вплавлением семпла."""
    rng = np.random.default_rng(seed_salt)
    t = np.linspace(0, length_samples / SAMPLE_RATE, length_samples, endpoint=False)

    if kick_type == "slam_kick":
        f_hi = float(rng.uniform(220, 360))
        sweep = sub_hz + (f_hi - sub_hz) * np.exp(-t * 45.0)
        phase = 2 * np.pi * np.cumsum(sweep) / SAMPLE_RATE
        kick = lp_filter(np.tanh(np.sin(phase) * (drive * 0.7)) * np.exp(-t * 7.0), 1900.0)
    elif kick_type == "ring_kick":
        f_hi = float(rng.uniform(180, 310))
        sweep = sub_hz + (f_hi - sub_hz) * np.exp(-t * 36.0)
        phase = 2 * np.pi * np.cumsum(sweep) / SAMPLE_RATE
        ring = np.sin(2 * np.pi * float(rng.uniform(420, 880)) * t) * np.exp(-t * 28.0) * 0.35
        kick = lp_filter(np.tanh(np.sin(phase) * (drive * 0.65)) * np.exp(-t * 6.0) + ring, 2600.0)
    else:  # hard_punch
        f_hi = float(rng.uniform(160, 270))
        sweep = sub_hz + (f_hi - sub_hz) * np.exp(-t * 30.0)
        phase = 2 * np.pi * np.cumsum(sweep) / SAMPLE_RATE
        click = hp_filter(rng.uniform(-1.0, 1.0, size=length_samples), 1800.0) * np.exp(-t * 75.0) * 0.3
        kick = lp_filter(np.tanh(np.sin(phase) * (drive * 0.68)) * np.exp(-t * 5.5), 2200.0) + click

    if custom_src is not None and custom_src.exists() and rng.random() < 0.65:
        try:
            sig = load_wav_mono(custom_src)
            if len(sig) > 500:
                start_i = int(rng.integers(0, max(1, len(sig) - SAMPLE_RATE // 4)))
                piece = sig[start_i : start_i + SAMPLE_RATE // 4]
                interp = np.interp(np.linspace(0, 1, length_samples), np.linspace(0, 1, len(piece)), piece)
                kick = kick * 0.76 + lp_filter(interp, 2800.0) * np.exp(-t * 14.0) * 0.55
        except Exception:
            pass

    return np.tanh(kick * (bass_gain * 0.92))


def synth_hypnotic_rory_devi_lead(
    duration: float,
    root_midi: int,
    prog: list[list[int]],
    bpm: int,
    hypnosis: float,
    aggression: float,
    energy: float,
    seed_salt: int,
) -> np.ndarray:
    """Гипнотические переливы + острые/диссонансные лиды в духе Devi McCallion и Rory in early 20s."""
    rng = np.random.default_rng(seed_salt)
    total = int(SAMPLE_RATE * duration)
    out = np.zeros(total, dtype=np.float64)
    bar_sec = (60.0 / bpm) * 4.0
    bar_samples = max(1, int(SAMPLE_RATE * bar_sec))
    motif_steps = list(rng.choice([0, 1, 2, 3, 4], size=8))
    num_bars = int(np.ceil(duration / bar_sec))

    for b in range(num_bars):
        s = b * bar_samples
        if s >= total:
            break
        e = min(total, s + bar_samples)
        n = e - s
        t = np.linspace(0, n / SAMPLE_RATE, n, endpoint=False)
        chord = prog[b % len(prog)]

        # Гипнотический пульсирующий аккорд
        pad = np.zeros(n, dtype=np.float64)
        for idx, interval in enumerate(chord):
            f = midi_to_hz(root_midi + interval)
            lfo = 0.5 + 0.5 * np.sin(2 * np.pi * (0.25 + 0.12 * idx) * t + idx * 1.2)
            detune = 1.0 + (0.008 + 0.006 * aggression) * np.sin(2 * np.pi * 5.0 * t + idx)
            tone = np.sin(2 * np.pi * f * t) * 0.6 + np.tanh(np.sin(2 * np.pi * f * detune * t) * (1.5 + 1.8 * aggression)) * 0.45
            pad += tone * lfo
        pad = lp_filter(pad / max(1, len(chord)), 2400.0 + 1400.0 * energy)

        # Рваный гипнотический мотив
        sub_n = max(1, n // len(motif_steps))
        lead = np.zeros(n, dtype=np.float64)
        for st_idx, m_idx in enumerate(motif_steps):
            ms = st_idx * sub_n
            me = min(n, ms + sub_n)
            if ms >= n:
                break
            tm = np.linspace(0, (me - ms) / SAMPLE_RATE, me - ms, endpoint=False)
            semi = chord[int(m_idx) % len(chord)] + (12 if st_idx % 2 == 1 else 0)
            if aggression > 0.8 and st_idx in (3, 7) and rng.random() < 0.45:
                semi += 1  # резкий полутон в духе noise / hyper-aggr
            freq = midi_to_hz(root_midi + semi)
            vib = 1.0 + 0.007 * np.sin(2 * np.pi * 6.5 * tm)
            wave_l = np.sin(2 * np.pi * freq * vib * tm) * 0.55 + np.tanh(np.sin(2 * np.pi * freq * 2.0 * tm) * 2.6) * 0.45
            env = np.exp(-tm * float(rng.uniform(4.5, 11.0)))
            lead[ms:me] = wave_l * env

        lead = lp_filter(lead, 3400.0) * (0.45 + 0.55 * energy) * hypnosis
        out[s:e] = pad * 0.68 + lead * 0.82

    beat_sec = 60.0 / bpm
    t_all = np.linspace(0, duration, total, endpoint=False)
    phase = (t_all % beat_sec) / beat_sec
    pump = 0.25 + 0.75 * np.clip(phase * 2.2, 0.0, 1.0) ** 1.25
    return np.tanh(out * pump * 1.25)


def synth_aggressive_drums(
    duration: float,
    bpm: int,
    root_midi: int,
    prog: list[list[int]],
    kick_type: str,
    bass_type: str,
    drive: float,
    crush: int,
    stutter: float,
    energy: float,
    bass_gain: float,
    chaos: float,
    seed_salt: int,
    custom_kick_src: Path | None = None,
) -> np.ndarray:
    """Жёсткие ударные + перегруженный бас с резкими снейрами, металлическими ударами и сбивками."""
    rng = np.random.default_rng(seed_salt)
    total = int(SAMPLE_RATE * duration)
    bass_part = synth_aggressive_bass(duration, root_midi, prog, bpm, bass_type, bass_gain, seed_salt + 11)

    if energy <= 0.05:
        return bass_part * 0.45

    drums = np.zeros(total, dtype=np.float64)
    step_sec = (60.0 / bpm) / 4.0
    step_n = max(1, int(SAMPLE_RATE * step_sec))
    bar_steps = 16

    kick_grids = [
        [1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1],
        [1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1],
        [1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1],
        [1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0],
    ]
    snare_grids = [
        [0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1],
        [0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1],
        [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1],
    ]
    k_grid = kick_grids[int(rng.integers(0, len(kick_grids)))]
    s_grid = snare_grids[int(rng.integers(0, len(snare_grids)))]

    num_steps = int(np.ceil(duration / step_sec))
    for i in range(num_steps):
        s = i * step_n
        if s >= total:
            break
        step_in_bar = i % bar_steps
        bar_idx = i // bar_steps
        chord = prog[bar_idx % len(prog)]

        hit_k = bool(k_grid[step_in_bar])
        if rng.random() < min(0.42, 0.14 * chaos * energy):
            hit_k = not hit_k

        if hit_k:
            k_len = min(total - s, step_n * int(rng.choice([1, 2, 3])))
            f_sub = midi_to_hz(root_midi - 12 + chord[0])
            khit = make_aggressive_kick(
                kick_type, k_len, f_sub, drive, bass_gain, seed_salt + i, custom_src=custom_kick_src
            )
            drums[s : s + k_len] += khit * (0.8 + 0.35 * energy)

        if energy > 0.3 and (s_grid[step_in_bar] or (chaos > 1.2 and rng.random() < 0.22 * energy)):
            s_len = min(total - s, step_n * int(rng.choice([1, 2])))
            ts = np.linspace(0, s_len / SAMPLE_RATE, s_len, endpoint=False)
            body = np.sin(2 * np.pi * float(rng.uniform(180, 340)) * ts) * np.exp(-ts * 18.0)
            noise = hp_filter(rng.uniform(-1.0, 1.0, size=s_len), 900.0) * np.exp(-ts * 12.0)
            snare = np.tanh((body * 0.6 + noise * 1.15) * (drive * 0.45))
            drums[s : s + s_len] += snare * (0.68 + 0.28 * energy)

        if energy > 0.45 and rng.random() < 0.8:
            h_len = min(total - s, max(1, step_n // int(rng.choice([1, 2]))))
            th = np.linspace(0, h_len / SAMPLE_RATE, h_len, endpoint=False)
            hat = hp_filter(rng.uniform(-1.0, 1.0, size=h_len), 3200.0) * np.exp(-th * 45.0)
            drums[s : s + h_len] += hat * 0.24 * energy

        # Резкие сбивки и микро-реверсы на концовках тактов
        if energy > 0.55 and i > 3 and (step_in_bar >= 10 or rng.random() < 0.3 * chaos) and rng.random() < min(0.98, stutter * chaos):
            prev = drums[max(0, s - step_n * 2) : s]
            if len(prev) > 12:
                div = int(rng.choice([2, 3, 4, 6]))
                grain = prev[: max(4, len(prev) // div)]
                if rng.random() < 0.55:
                    grain = grain[::-1]
                fill = np.tile(grain, div + 1)[: min(total - s, step_n * int(rng.choice([1, 2])))]
                drums[s : s + len(fill)] = np.tanh(fill * 1.55)

    mix_sec = drums * (0.95 if energy > 0.3 else 0.48) + bass_part * (0.72 + 0.38 * energy)
    return np.tanh(mix_sec * (1.15 + 0.25 * energy))


def make_explosion_burst(duration: float, seed_salt: int) -> np.ndarray:
    """Жёсткий взрыв на стыке дропов: саб-удар, шум и металлический звон."""
    rng = np.random.default_rng(seed_salt)
    total = max(1, int(SAMPLE_RATE * duration))
    t = np.linspace(0, duration, total, endpoint=False)
    noise = hp_filter(rng.uniform(-1.0, 1.0, size=total), 250.0)
    metal = np.sin(2 * np.pi * (460.0 * np.exp(-t * 5.0) + 75.0) * t + np.sin(2 * np.pi * 210.0 * t) * 7.0)
    sub_boom = np.sin(2 * np.pi * (145.0 * np.exp(-t * 7.0) + 40.0) * t)
    env = np.exp(-t * 3.9)
    return np.tanh((noise * 0.75 + metal * 0.65 + sub_boom * 0.95) * env * 2.8)


def apply_rhythmic_samples(
    mix_arr: np.ndarray,
    sources: list[Path],
    bpm: int,
    energy: float,
    chaos: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Встраивает семплы по сетке долей/шагов с огибающей, питчем и реверсом — без хаотичной каши."""
    if not sources or energy <= 0.12 or len(mix_arr) < SAMPLE_RATE:
        return mix_arr

    beat_sec = 60.0 / max(70, bpm)
    beat_samples = max(1, int(SAMPLE_RATE * beat_sec))
    total_beats = max(1, len(mix_arr) // beat_samples)
    slots = int(rng.integers(4, 11 if energy > 0.7 else 7))

    for _ in range(slots):
        src_path = sources[int(rng.integers(0, len(sources)))]
        src_arr = load_wav_mono(src_path)
        if len(src_arr) < 400:
            continue

        # Длина привязана к долям бита (0.25, 0.5 или 1.0 доля)
        mult = float(rng.choice([0.25, 0.5, 1.0]))
        c_len = max(200, min(len(src_arr), int(beat_samples * mult)))
        start_s = int(rng.integers(0, max(1, len(src_arr) - c_len)))
        chop = src_arr[start_s : start_s + c_len].copy()

        # Плавная короткая атака/спад, чтобы не щёлкало
        fade_n = min(len(chop) // 4, int(SAMPLE_RATE * 0.015))
        if fade_n > 1:
            chop[:fade_n] *= np.linspace(0.0, 1.0, fade_n)
            chop[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

        pitch = float(rng.choice([0.75, 0.88, 1.0, 1.18, 1.35]))
        t_old = np.linspace(0, 1, len(chop))
        t_new = np.linspace(0, 1, max(60, int(len(chop) / pitch)))
        chop_p = np.interp(t_new, t_old, chop)

        if energy > 0.65 and rng.random() < min(0.55, 0.25 * chaos):
            chop_p = chop_p[::-1]

        beat_pos = int(rng.integers(0, total_beats))
        pos = min(max(0, len(mix_arr) - len(chop_p)), beat_pos * beat_samples)
        end_p = min(len(mix_arr), pos + len(chop_p))
        if end_p > pos:
            gain = float(rng.uniform(0.45, 0.85)) * (0.7 + 0.3 * energy)
            mix_arr[pos:end_p] = np.tanh(mix_arr[pos:end_p] + chop_p[: end_p - pos] * gain)

    return mix_arr


def safe_concat_wavs(section_wavs: list[Path], out_wav: Path) -> None:
    if not section_wavs:
        raise RuntimeError("Нет секций для сборки")
    arrays: list[np.ndarray] = []
    xf_samples = int(SAMPLE_RATE * 0.22)

    for idx, wpath in enumerate(section_wavs):
        arr = load_wav_mono(wpath)
        if len(arr) == 0:
            continue
        if idx > 0 and len(arrays) > 0 and len(arrays[-1]) > xf_samples and len(arr) > xf_samples:
            prev = arrays[-1]
            fade_out = np.linspace(1.0, 0.0, xf_samples)
            fade_in = np.linspace(0.0, 1.0, xf_samples)
            blended = prev[-xf_samples:] * fade_out + arr[:xf_samples] * fade_in
            arrays[-1] = np.concatenate([prev[:-xf_samples], blended, arr[xf_samples:]])
        else:
            arrays.append(arr)

    full = np.concatenate(arrays) if arrays else np.zeros(SAMPLE_RATE * 75, dtype=np.float64)
    save_wav(out_wav, full)


def synth_tts_voicetag_mp3(text: str, voice_style: str, out_mp3: Path) -> None:
    st = VOICE_STYLES.get(voice_style, VOICE_STYLES["cold"])
    tts = gTTS(text=text, lang=st["lang"], slow=st["slow"])
    tts.save(str(out_mp3))


def build_voicetag_filter_chain(fx_list: list[str]) -> str:
    chain: list[str] = []
    for fx in fx_list:
        key = fx.lower().strip()
        if key in VOICETAG_FX_MAP:
            chain.append(VOICETAG_FX_MAP[key])
    if not chain:
        chain = [VOICETAG_FX_MAP["radio"], VOICETAG_FX_MAP["echo"]]
    chain.append("acompressor=threshold=-12dB:ratio=6:attack=4:release=60,dynaudnorm")
    return ",".join(chain)


def process_voicetag_file(raw_path: Path, fx_list: list[str], out_wav: Path) -> None:
    chain = build_voicetag_filter_chain(fx_list)
    run_ff(["-i", str(raw_path), "-af", chain, str(out_wav)])


def parse_prompt_directives(raw_text: str) -> tuple[list[str], list[str], list[str], dict]:
    words = raw_text.strip().split()
    net_queries: list[str] = []
    urls: list[str] = []
    tags: list[str] = []
    overrides: dict = {}

    for w in words:
        if w.startswith(("http://", "https://")):
            urls.append(w)
            continue
        low = w.lower().strip(",;")
        if low.startswith("net:") and len(low) > 4:
            net_queries.append(low[4:].replace("_", " "))
            continue
        if low.startswith("/"):
            continue

        m_bass = re.fullmatch(r"(?:bass|бас|саб)([+-]\d+(?:\.\d+)?)", low)
        if m_bass:
            overrides["bass_db"] = float(m_bass.group(1))
            continue
        m_chaos = re.fullmatch(r"(?:chaos|хаос)([+-]\d+(?:\.\d+)?)", low)
        if m_chaos:
            overrides["chaos_delta"] = float(m_chaos.group(1))
            continue
        m_bpm = re.fullmatch(r"bpm=?(\d{2,3})", low)
        if m_bpm:
            overrides["bpm"] = int(m_bpm.group(1))
            continue

        tags.append(low)

    return tags, net_queries, urls, overrides


def expand_presets_and_queries(tags: list[str]) -> tuple[list[str], list[str]]:
    presets: list[str] = []
    web_q: list[str] = []
    for t in tags:
        if t in ARTIST_PRESETS:
            presets.append(t)
        elif t in ASSOCIATIONS:
            presets.append(ASSOCIATIONS[t]["preset"])
            web_q.extend(ASSOCIATIONS[t]["tags"])
        else:
            hit = False
            for k, v in ASSOCIATIONS.items():
                if k in t or t in k:
                    presets.append(v["preset"])
                    web_q.extend(v["tags"])
                    hit = True
            if not hit:
                web_q.append(t)
    return presets, web_q


async def collect_sources_and_analyze(
    user_id: int,
    matched_presets: list[str],
    assoc_queries: list[str],
    explicit_net: list[str],
    urls: list[str],
    tdir: Path,
    rng: np.random.Generator,
) -> tuple[list[Path], list[str], dict]:
    cfg = get_user_cfg(user_id)
    user_files = list_user_samples(user_id)
    selected_idx = cfg["selected"]
    chosen_user: list[Path] = []
    if selected_idx:
        for idx in selected_idx:
            if 1 <= idx <= len(user_files):
                chosen_user.append(user_files[idx - 1])
    elif user_files:
        k_pick = min(len(user_files), int(rng.integers(1, min(5, len(user_files) + 1))))
        chosen_user = [user_files[i] for i in rng.choice(len(user_files), size=k_pick, replace=False)]

    other_files = list_other_users_samples(user_id)
    chosen_other: list[Path] = []
    if other_files:
        k_other = min(len(other_files), int(rng.integers(1, min(4, len(other_files) + 1))))
        chosen_other = [other_files[i] for i in rng.choice(len(other_files), size=k_other, replace=False)]

    assoc_saved: list[Path] = []
    for item in cfg.get("assoc_library", []):
        fp = Path(item.get("file", ""))
        if fp.exists():
            assoc_saved.append(fp)

    raw_sources: list[Path] = list(chosen_user) + list(chosen_other) + list(assoc_saved)
    for i, u in enumerate(urls[:2]):
        up = tdir / f"url_{i}.bin"
        if await download_url(u, up):
            raw_sources.append(up)

    net_queries_all = list(dict.fromkeys(explicit_net + cfg["studio_net_queries"]))
    preset_tags: list[str] = []
    for m in matched_presets:
        preset_tags.extend(ARTIST_PRESETS[m]["web_tags"])

    base_pool = net_queries_all if net_queries_all else (assoc_queries + preset_tags + ["mans orgasm", "male groan"] + ABSURD_POOL)
    queries_used: list[str] = []
    for w_idx in range(3):
        q_pick = "mans orgasm" if w_idx == 0 else str(rng.choice(base_pool))
        wf = tdir / f"web_{w_idx}.bin"
        if await scrape_web_audio(q_pick, wf):
            raw_sources.append(wf)
            queries_used.append(q_pick)

    normalized: list[Path] = []
    sample_metrics: list[dict] = []
    for s_i, raw_s in enumerate(raw_sources[:12]):
        norm_s = tdir / f"norm_src_{s_i}.wav"
        if await asyncio.to_thread(normalize_to_mono_wav, raw_s, norm_s, 6.0):
            normalized.append(norm_s)
            m_info = await asyncio.to_thread(analyze_single_audio, norm_s)
            if m_info.get("ok"):
                sample_metrics.append(m_info)

    summary_metrics = {
        "sample_aggression": float(np.mean([x["aggression"] for x in sample_metrics])) if sample_metrics else 0.88,
        "sample_brightness": float(np.mean([x["brightness"] for x in sample_metrics])) if sample_metrics else 1.2,
    }
    return normalized, queries_used, summary_metrics


async def build_composition(
    user_id: int,
    raw_prompt: str,
    out_path: Path,
    as_voice: bool,
    full_song_mode: bool = True,
    meta_title: str | None = None,
    meta_artist: str | None = None,
    cover_path: Path | None = None,
    snippet_mode: bool = False,
) -> str:
    cfg = get_user_cfg(user_id)
    combined_text = raw_prompt
    if cfg["studio_notes"]:
        combined_text = combined_text + " " + " ".join(cfg["studio_notes"])

    tags, explicit_net, urls, ov = parse_prompt_directives(combined_text)
    matched_presets, assoc_queries = expand_presets_and_queries(tags)
    if not matched_presets:
        matched_presets = ["rory", "devi", "hybrid"]

    track_seed = random.randint(100_000, 999_999_999)
    rng = np.random.default_rng(track_seed)

    ref_profile = load_json_file(REF_PROFILE_FILE, {})
    if not ref_profile:
        ref_profile = await auto_seed_style_references()

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        all_sources, queries_used, src_metrics = await collect_sources_and_analyze(
            user_id, matched_presets, assoc_queries, explicit_net, urls, tdir, rng
        )

        bpm_vals = [int(rng.integers(ARTIST_PRESETS[m]["bpm"][0], ARTIST_PRESETS[m]["bpm"][1] + 1)) for m in matched_presets]
        base_bpm = int(np.mean(bpm_vals))
        if ref_profile.get("avg_bpm"):
            base_bpm = int(0.65 * base_bpm + 0.35 * int(ref_profile["avg_bpm"]))
        if "bpm" in ov:
            base_bpm = int(np.clip(ov["bpm"], 95, 185))

        bass_db = float(ov.get("bass_db", cfg["bass_db"]))
        bass_gain = float(np.clip(10.0 ** (bass_db / 20.0), 0.35, 2.8))
        chaos = float(np.clip(cfg["chaos"] + float(ov.get("chaos_delta", 0.0)), 0.5, 2.6))

        ref_aggr = float(ref_profile.get("aggression", 0.9))
        aggression = float(np.clip(0.5 * cfg["aggression"] + 0.5 * max(ref_aggr, src_metrics["sample_aggression"]), 0.5, 1.0))

        drive = float(np.mean([ARTIST_PRESETS[m]["drive"] for m in matched_presets])) * (0.85 + 0.25 * aggression)
        crush = int(np.mean([ARTIST_PRESETS[m]["crush"] for m in matched_presets]))
        stutter = float(np.mean([ARTIST_PRESETS[m]["stutter"] for m in matched_presets]))
        hypnosis = float(np.mean([ARTIST_PRESETS[m]["hypnosis"] for m in matched_presets]))

        bass_pool: list[str] = []
        kick_pool: list[str] = []
        for m in matched_presets:
            bass_pool.extend(ARTIST_PRESETS[m]["bass_types"])
            kick_pool.extend(ARTIST_PRESETS[m]["kick_types"])

        bass_type_1 = str(rng.choice(bass_pool))
        bass_type_2 = str(rng.choice([b for b in bass_pool if b != bass_type_1] or bass_pool))
        kick_type_1 = str(rng.choice(kick_pool))
        kick_type_2 = str(rng.choice([k for k in kick_pool if k != kick_type_1] or kick_pool))

        root_midi = int(rng.choice([48, 50, 52, 53, 55, 57]))
        prog_main = HYPNOTIC_PROGRESSIONS[int(rng.integers(0, len(HYPNOTIC_PROGRESSIONS)))]
        prog_alt = HYPNOTIC_PROGRESSIONS[int(rng.integers(0, len(HYPNOTIC_PROGRESSIONS)))]
        custom_kick_src: Path | None = all_sources[0] if all_sources else None

        if snippet_mode:
            snip_dur = float(rng.uniform(4.5, 7.5))
            s_salt = track_seed + 42
            harm = synth_hypnotic_rory_devi_lead(snip_dur, root_midi + 12, prog_main, base_bpm, hypnosis, aggression, 0.9, s_salt)
            drums = synth_aggressive_drums(
                snip_dur, base_bpm, root_midi, prog_main, kick_type_1, bass_type_1, drive, crush, stutter, 0.9, bass_gain, chaos, s_salt, custom_kick_src
            )
            mix_arr = apply_rhythmic_samples(harm * 0.72 + drums * 0.95, all_sources, base_bpm, 0.9, chaos, rng)
            master_wav = tdir / "snip.wav"
            save_wav(master_wav, np.tanh(mix_arr * 1.15))
        else:
            target_total = float(rng.uniform(65.0, 170.0))
            weights = [0.14, 0.14, 0.25, 0.15, 0.22, 0.10]
            sections = [
                ("intro", max(9.0, target_total * weights[0]), 0.25, prog_main, bass_type_1, kick_type_1),
                ("build", max(9.0, target_total * weights[1]), 0.60, prog_main, bass_type_1, kick_type_1),
                ("drop1", max(15.0, target_total * weights[2]), 1.00, prog_main, bass_type_1, kick_type_1),
                ("breakdown", max(9.0, target_total * weights[3]), 0.30, prog_alt, bass_type_2, kick_type_2),
                ("drop2", max(15.0, target_total * weights[4]), 1.00, prog_alt, bass_type_2, kick_type_2),
                ("outro", max(7.0, target_total * weights[5]), 0.15, prog_main, bass_type_2, kick_type_1),
            ]

            section_wavs: list[Path] = []
            for sec_idx, (sec_name, sec_dur, energy, sec_prog, b_t, k_t) in enumerate(sections):
                s_salt = track_seed + (sec_idx + 1) * 97
                harm = synth_hypnotic_rory_devi_lead(sec_dur, root_midi + 12, sec_prog, base_bpm, hypnosis, aggression, energy, s_salt)
                drums = synth_aggressive_drums(
                    sec_dur, base_bpm, root_midi, sec_prog, k_t, b_t, drive, crush, stutter, energy, bass_gain, chaos, s_salt, custom_kick_src
                )
                mix_arr = harm * 0.72 + drums * (0.98 if energy > 0.3 else 0.48)

                if sec_name in ("drop1", "drop2"):
                    boom_len = min(len(mix_arr), int(SAMPLE_RATE * 0.85))
                    boom = make_explosion_burst(boom_len / SAMPLE_RATE, s_salt + 777)
                    mix_arr[:boom_len] = np.tanh(mix_arr[:boom_len] * 0.65 + boom * 0.85)

                if sec_name in ("build", "breakdown") and sec_dur > 1.5:
                    r_dur = min(2.0, sec_dur * 0.35)
                    r_samples = int(SAMPLE_RATE * r_dur)
                    rt = np.linspace(0, r_dur, r_samples, endpoint=False)
                    rfreq = 120.0 * (2.8 ** (rt / max(0.1, r_dur)))
                    r_sig = lp_filter(np.sin(2 * np.pi * np.cumsum(rfreq) / SAMPLE_RATE) * 0.5, 2200.0) * ((rt / r_dur) ** 2.2)
                    mix_arr[-r_samples:] += r_sig * 0.7

                mix_arr = apply_rhythmic_samples(mix_arr, all_sources, base_bpm, energy, chaos, rng)

                if sec_name == "outro":
                    fade_len = min(len(mix_arr), int(SAMPLE_RATE * min(4.5, sec_dur * 0.65)))
                    if fade_len > 0:
                        mix_arr[-fade_len:] *= np.linspace(1.0, 0.02, fade_len)

                sec_wav = tdir / f"sec_{sec_idx}.wav"
                save_wav(sec_wav, mix_arr)
                section_wavs.append(sec_wav)

            full_raw = tdir / "full_raw.wav"
            safe_concat_wavs(section_wavs, full_raw)

            # Войстег в самом начале (0.12с) — громко и читаемо
            tags_list = list_user_voicetags(user_id)
            active_tag = cfg["active_tag"]
            if tags_list and active_tag is not None and 1 <= active_tag <= len(tags_list):
                tag_src = tags_list[active_tag - 1]
                tag_wav = tdir / "voicetag_start.wav"
                tagged_full = tdir / "tagged_full.wav"
                try:
                    fx_chain = cfg["tag_fx"] or ["radio", "echo", "pitchup"]
                    await asyncio.to_thread(process_voicetag_file, tag_src, fx_chain, tag_wav)
                    await asyncio.to_thread(
                        run_ff,
                        [
                            "-i", str(full_raw),
                            "-i", str(tag_wav),
                            "-filter_complex",
                            "[1:a]adelay=120|120,volume=2.2[vt];[0:a][vt]amix=inputs=2:duration=first:normalize=0",
                            str(tagged_full),
                        ],
                    )
                    if tagged_full.exists() and tagged_full.stat().st_size > 10000:
                        full_raw = tagged_full
                except Exception:
                    pass

            master_wav = tdir / "master.wav"
            try:
                await asyncio.to_thread(
                    run_ff,
                    ["-i", str(full_raw), "-af", "alimiter=limit=0.95", str(master_wav)],
                )
            except Exception:
                shutil.copy2(full_raw, master_wav)

            raw_arr = load_wav_mono(master_wav)
            min_samples = SAMPLE_RATE * 65
            if len(raw_arr) < min_samples and len(raw_arr) > 0:
                reps = int(np.ceil(min_samples / len(raw_arr)))
                raw_arr = np.tile(raw_arr, reps)[: int(SAMPLE_RATE * target_total)]
                save_wav(master_wav, raw_arr)

            last_master = USER_LAST_TRACK / f"{user_id}_last.wav"
            shutil.copy2(master_wav, last_master)

        meta_args: list[str] = []
        if meta_title:
            meta_args.extend(["-metadata", f"title={meta_title}"])
        if meta_artist:
            meta_args.extend(["-metadata", f"artist={meta_artist}"])

        cover_args: list[str] = []
        map_args: list[str] = []
        if not as_voice and cover_path and cover_path.exists():
            cover_args = ["-i", str(cover_path)]
            map_args = [
                "-map", "0:a",
                "-map", "1:v",
                "-c:v", "mjpeg",
                "-id3v2_version", "3",
                "-metadata:s:v", "title=Album cover",
                "-metadata:s:v", "comment=Cover (front)",
                "-disposition:v:0", "attached_pic",
            ]

        if as_voice:
            await asyncio.to_thread(run_ff, ["-i", str(master_wav), *meta_args, "-c:a", "libopus", "-b:a", "128k", str(out_path)])
        else:
            await asyncio.to_thread(
                run_ff,
                ["-i", str(master_wav), *cover_args, *map_args, *meta_args, "-c:a", "libmp3lame", "-q:a", "2", str(out_path)],
            )

        actual_arr = load_wav_mono(master_wav)
        actual_sec = len(actual_arr) / SAMPLE_RATE
        out_kb = out_path.stat().st_size // 1024 if out_path.exists() else 0

    notes = [
        f"bpm {base_bpm}",
        ", ".join(matched_presets),
        f"бас:{bass_type_1}",
        f"бочка:{kick_type_1}",
        f"агр:{aggression:.2f}",
        f"{int(actual_sec // 60)}:{int(actual_sec % 60):02d} ({out_kb}KB)",
    ]
    if queries_used:
        notes.append(f"сеть:{', '.join(queries_used[:2])}")
    return " | ".join(notes)
