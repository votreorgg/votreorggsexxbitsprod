import asyncio
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from urllib.parse import quote

import aiohttp
import numpy as np
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import CallbackQuery, FSInputFile, InlineKeyboardButton, InlineKeyboardMarkup, Message

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()

BASE_DATA = Path("bot_data")
USER_SAMPLES_ROOT = BASE_DATA / "user_samples"
USER_TAGS_ROOT = BASE_DATA / "user_voicetags"
USER_LAST_TRACK = BASE_DATA / "last_tracks"
REFS_DIR = BASE_DATA / "refs"
STATE_FILE = BASE_DATA / "user_state.json"
REF_PROFILE_FILE = BASE_DATA / "ref_profile.json"

for d in (BASE_DATA, USER_SAMPLES_ROOT, USER_TAGS_ROOT, USER_LAST_TRACK, REFS_DIR):
    d.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 44100
USER_AGENT = "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15"

# Доступные эффекты для войстегов (можно комбинировать через + или пробел)
VOICETAG_FX_MAP = {
    "pitchup": "asetrate=52000,aresample=44100",
    "chipmunk": "asetrate=58500,aresample=44100",
    "pitchdown": "asetrate=36500,aresample=44100",
    "demon": "asetrate=31500,aresample=44100,lowpass=f=1900",
    "radio": "highpass=f=350,lowpass=f=3200,acompressor=threshold=-14dB:ratio=8",
    "telephone": "bandpass=f=1100:width_type=h:w=900,acrusher=bits=8:mode=log:aa=1",
    "megaphone": "highpass=f=500,lowpass=f=2800,asoftclip=type=tanh:param=4",
    "robot": "afftfilt=real='hypot(re,im)*sin(0)':imag='hypot(re,im)*cos(0)':win_size=512:overlap=0.75",
    "chorus": "chorus=0.6:0.7:55:0.4:0.25:2",
    "flanger": "flanger=delay=3:depth=4:regen=45:width=75:speed=1.2",
    "phaser": "aphaser=in_gain=0.8:out_gain=0.8:delay=4:decay=0.5:speed=0.8",
    "echo": "aecho=0.8:0.7:180|360:0.45|0.3",
    "slapback": "aecho=0.8:0.6:85:0.5",
    "reverb": "aecho=0.8:0.8:60|120|210|340:0.4|0.32|0.25|0.18",
    "distort": "asoftclip=type=hard:param=5",
    "bitcrush": "acrusher=bits=6:mode=lin:aa=0.5",
    "reverse": "areverse",
    "stutter": "asetrate=48000,aresample=44100,aecho=0.75:0.65:95:0.5",
}

VOICETAG_PRESETS = [
    ["radio", "echo", "pitchup"],
    ["megaphone", "distort", "slapback"],
    ["demon", "reverb", "pitchdown"],
    ["chipmunk", "chorus", "echo"],
    ["telephone", "phaser", "stutter"],
]

ASSOCIATIONS = {
    "гипноз": {"preset": "hypnotic", "tags": ["hypnotic drone", "whisper", "throat singing", "deep sigh"]},
    "сон": {"preset": "hypnotic", "tags": ["heavy breathing", "night ambience", "whisper", "binaural"]},
    "ужас": {"preset": "blackdresses", "tags": ["scream", "gasp", "metal scrape", "groan"]},
    "истерика": {"preset": "devi", "tags": ["manic laugh", "scream", "crying", "glitch noise"]},
    "эйфория": {"preset": "jane", "tags": ["shoegaze guitar", "vocal chop", "moan", "ethereal pad"]},
    "клуб": {"preset": "ayesha", "tags": ["moan", "groan", "club gasp", "sub drop", "laughter"]},
    "секс": {"preset": "ayesha", "tags": ["moan", "groan", "heavy breathing", "gasp", "sigh"]},
    "грязь": {"preset": "blackdresses", "tags": ["distortion", "industrial clang", "groan", "static"]},
    "абсурд": {"preset": "unhinged", "tags": ["weird laugh", "male groan", "moan", "scream", "burp"]},
    "конченный": {"preset": "unhinged", "tags": ["male groan", "manic laugh", "heavy breathing", "scream", "noise"]},
    "космос": {"preset": "hypnotic", "tags": ["space drone", "radio static", "whisper", "resonance"]},
    "ночь": {"preset": "jane", "tags": ["rain", "distant train", "sigh", "tape hiss"]},
}

ARTIST_PRESETS = {
    "devi": {
        "bpm": (118, 142),
        "half_time": True,
        "drive": 8.0,
        "crush": 7,
        "stutter": 0.52,
        "harmony_depth": 0.90,
        "web_tags": ["male groan", "industrial noise", "scream", "weird laugh", "hypnotic drone"],
    },
    "blackdresses": {
        "bpm": (108, 132),
        "half_time": True,
        "drive": 9.0,
        "crush": 6,
        "stutter": 0.45,
        "harmony_depth": 0.92,
        "web_tags": ["scream", "metal clang", "dark drone", "gasp", "groan"],
    },
    "jane": {
        "bpm": (132, 156),
        "half_time": True,
        "drive": 7.5,
        "crush": 7,
        "stutter": 0.55,
        "harmony_depth": 0.96,
        "web_tags": ["shoegaze", "vocal chop", "moan", "tape hiss", "bitcrush"],
    },
    "ayesha": {
        "bpm": (122, 138),
        "half_time": False,
        "drive": 6.5,
        "crush": 8,
        "stutter": 0.42,
        "harmony_depth": 0.80,
        "web_tags": ["moan", "male groan", "heavy breathing", "gasp", "laughter"],
    },
    "hypnotic": {
        "bpm": (88, 114),
        "half_time": True,
        "drive": 4.8,
        "crush": 10,
        "stutter": 0.28,
        "harmony_depth": 1.0,
        "web_tags": ["hypnotic", "male groan", "whisper", "binaural drone", "sigh"],
    },
    "unhinged": {
        "bpm": (126, 174),
        "half_time": False,
        "drive": 10.0,
        "crush": 5,
        "stutter": 0.75,
        "harmony_depth": 0.85,
        "web_tags": ["male groan", "moan", "manic laugh", "scream", "heavy breathing"],
    },
}

HARMONY_PROGRESSIONS = [
    [[0, 4, 7, 11, 14], [-3, 0, 4, 7, 11], [-7, -3, 0, 4, 7], [-5, 0, 2, 7, 12]],
    [[0, 3, 7, 10, 14], [8, 12, 15, 19, 22], [5, 8, 12, 15, 19], [7, 11, 15, 17, 22]],
    [[0, 3, 7, 12, 15], [-4, 0, 3, 8, 12], [3, 7, 10, 15, 19], [-2, 2, 5, 10, 14]],
    [[0, 7, 10, 14, 17], [-2, 5, 8, 12, 15], [-4, 3, 7, 10, 14], [-5, 2, 5, 11, 14]],
    # Более напряжённые/абсурдные хроматические и тритоновые сдвиги для нетипичных битов
    [[0, 3, 6, 10, 13], [1, 4, 7, 11, 14], [6, 9, 12, 16, 19], [5, 8, 11, 15, 18]],
]

ABSURD_POOL = [
    "male groan",
    "moan",
    "heavy breathing",
    "weird laugh",
    "gasp",
    "scream",
    "hypnotic drone",
    "whispering",
    "throat singing",
]


def load_json_file(path: Path, default: dict) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return dict(default)
    return dict(default)


def save_json_file(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_state() -> dict:
    return load_json_file(STATE_FILE, {})


def save_state(state: dict) -> None:
    save_json_file(STATE_FILE, state)


def get_user_cfg(user_id: int) -> dict:
    st = load_state()
    cfg = st.get(str(user_id), {})
    return {
        "selected": cfg.get("selected", []),
        "active_tag": cfg.get("active_tag", 1),
        "tag_fx": cfg.get("tag_fx", ["radio", "echo", "pitchup"]),
        "bass_db": float(cfg.get("bass_db", 2.0)),
        "chaos": float(cfg.get("chaos", 1.0)),
        "awaiting_meta": bool(cfg.get("awaiting_meta", False)),
    }


def update_user_cfg(user_id: int, **kwargs) -> dict:
    st = load_state()
    uid = str(user_id)
    cur = get_user_cfg(user_id)
    cur.update(kwargs)
    st[uid] = cur
    save_state(st)
    return cur


def get_user_dir(user_id: int) -> Path:
    d = USER_SAMPLES_ROOT / str(user_id)
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_user_tags_dir(user_id: int) -> Path:
    d = USER_TAGS_ROOT / str(user_id)
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_user_samples(user_id: int) -> list[Path]:
    return sorted([p for p in get_user_dir(user_id).iterdir() if p.is_file()])


def list_user_voicetags(user_id: int) -> list[Path]:
    return sorted([p for p in get_user_tags_dir(user_id).iterdir() if p.is_file()])


def list_ref_tracks() -> list[Path]:
    return sorted([p for p in REFS_DIR.iterdir() if p.is_file()])


def lowpass(sig: np.ndarray, win: int) -> np.ndarray:
    w = max(1, min(int(win), len(sig)))
    if w <= 1:
        return sig
    return np.convolve(sig, np.ones(w, dtype=np.float64) / w, mode="same")


def highpass(sig: np.ndarray, win: int) -> np.ndarray:
    return sig - lowpass(sig, win)


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def save_wav(path: Path, data: np.ndarray) -> None:
    peak = np.max(np.abs(data))
    norm = (data / peak * 0.9) if peak > 0 else data
    pcm = (np.clip(norm, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def load_wav_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float64) / 32768.0
        if wf.getnchannels() > 1:
            arr = arr.reshape(-1, wf.getnchannels()).mean(axis=1)
        return arr


def run_ff(args: list[str]) -> None:
    res = subprocess.run(["ffmpeg", "-y", *args], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr[-300:])


def learn_from_all_refs() -> dict:
    """Анализирует все треки в папке refs/ и сохраняет обобщённый музыкальный профиль."""
    refs = list_ref_tracks()
    if not refs:
        return {"count": 0}

    bpms: list[int] = []
    sub_scores: list[float] = []
    aggr_scores: list[float] = []

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        for idx, rpath in enumerate(refs[:12]):
            wav = tdir / f"ref_{idx}.wav"
            try:
                run_ff(["-ss", "12.0", "-t", "10.0", "-i", str(rpath), "-ac", "1", "-ar", str(SAMPLE_RATE), str(wav)])
                sig = load_wav_mono(wav)
                if len(sig) < SAMPLE_RATE:
                    continue
                low_e = float(np.mean(lowpass(sig, 80) ** 2))
                high_e = float(np.mean(highpass(sig, 8) ** 2))
                rms = float(np.sqrt(np.mean(sig ** 2)) + 1e-6)
                crest = float(np.max(np.abs(sig)) / rms)

                env = np.abs(lowpass(sig, 40))
                hop = SAMPLE_RATE // 20
                frames = [np.mean(env[i : i + hop]) for i in range(0, len(env) - hop, hop)]
                peaks = sum(1 for i in range(1, len(frames) - 1) if frames[i] > frames[i - 1] and frames[i] > frames[i + 1] and frames[i] > np.mean(frames) * 1.25)
                est_bpm = int(np.clip((peaks / 10.0) * 60.0, 95, 170))

                bpms.append(est_bpm)
                sub_scores.append(low_e / (high_e + 1e-7))
                aggr_scores.append(crest)
            except Exception:
                continue

    profile = {
        "count": len(refs),
        "avg_bpm": int(np.mean(bpms)) if bpms else 132,
        "sub_heavy": bool(np.mean(sub_scores) > 2.2) if sub_scores else True,
        "aggressive": bool(np.mean(aggr_scores) > 4.8) if aggr_scores else True,
    }
    save_json_file(REF_PROFILE_FILE, profile)
    return profile


def make_kick_from_sample(sample_wav: Path, length_samples: int, sub_hz: float, drive: float, bass_gain: float) -> np.ndarray:
    """Превращает кусок любого семпла или звука из сети в жирный 808-кик с питч-дропом."""
    sig = load_wav_mono(sample_wav)
    if len(sig) < 400:
        return np.zeros(length_samples, dtype=np.float64)

    win = min(len(sig), SAMPLE_RATE // 3)
    best_start = 0
    best_e = -1.0
    for i in range(0, max(1, len(sig) - win), win // 4):
        e = float(np.sum(sig[i : i + win] ** 2))
        if e > best_e:
            best_e = e
            best_start = i

    chunk = sig[best_start : best_start + win]
    t_orig = np.linspace(0, 1, len(chunk))
    t_new = np.linspace(0, 1, length_samples)
    stretched = np.interp(t_new, t_orig, chunk)

    t = np.linspace(0, length_samples / SAMPLE_RATE, length_samples, endpoint=False)
    sweep = sub_hz + (140.0 - sub_hz) * np.exp(-t * 24.0)
    sub_body = np.sin(2 * np.pi * np.cumsum(sweep) / SAMPLE_RATE) * np.exp(-t * 3.4) * bass_gain
    transient = lowpass(stretched, 12) * np.exp(-t * 14.0)
    return np.tanh((sub_body * 0.85 + transient * 0.65) * (drive * 0.68))


def synth_warm_harmony(
    duration: float, root_midi: int, prog: list[list[int]], bpm: int, depth: float, intensity: float, bass_gain: float
) -> np.ndarray:
    """Тёплая, глубокая, незвонкая гармония с саб-басом и плавным кроссфейдом аккордов."""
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

        fade = np.minimum(1.0, t / 0.25) * np.minimum(1.0, (n / SAMPLE_RATE - t) / 0.25 + 0.05)
        chord_sig = np.zeros(n, dtype=np.float64)

        for idx, interval in enumerate(chord):
            freq = midi_to_hz(root_midi + interval - 12)
            for det in (-0.006, 0.0, 0.006):
                f = freq * (1.0 + det)
                lfo = 0.6 + 0.4 * np.sin(2 * np.pi * (0.18 + 0.05 * idx) * t + idx)
                tri = 2.0 * np.abs(2.0 * (t * f - np.floor(t * f + 0.5))) - 1.0
                sin_w = np.sin(2 * np.pi * f * t)
                chord_sig += (sin_w * 0.72 + tri * 0.28) * lfo

        chord_sig /= max(1, len(chord) * 3)
        chord_sig = lowpass(chord_sig, random.randint(18, 34)) * fade

        bass_freq = midi_to_hz(root_midi - 24 + chord[0])
        bass_line = np.tanh(np.sin(2 * np.pi * bass_freq * t) * (1.5 + intensity * 1.6)) * fade * bass_gain

        out[s:e] = chord_sig * (0.65 + 0.35 * intensity) + lowpass(bass_line, 20) * (0.38 * intensity)

    beat_sec = (60.0 / bpm) * 2.0
    t_all = np.linspace(0, duration, total, endpoint=False)
    phase = (t_all % beat_sec) / beat_sec
    sidechain = 0.3 + 0.7 * np.clip(phase * 2.0, 0.0, 1.0) ** 1.5
    return out * sidechain * (0.55 + 0.4 * depth)


def synth_section_drums(
    duration: float,
    bpm: int,
    half_time: bool,
    root_midi: int,
    prog: list[list[int]],
    drive: float,
    crush: int,
    stutter: float,
    energy: float,
    bass_gain: float,
    chaos: float,
    custom_kick_wav: Path | None = None,
) -> np.ndarray:
    """Генерирует ударные под секцию: от медленного кача до конченных полиритмий и взрывных дропов."""
    total = int(SAMPLE_RATE * duration)
    out = np.zeros(total, dtype=np.float64)
    if energy <= 0.05:
        return out

    step_sec = (60.0 / bpm) / 4.0
    step_n = max(1, int(SAMPLE_RATE * step_sec))
    bar_steps = 16

    if half_time:
        kick_patterns = [
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
            # Нетипичный ломаный грув
            [1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0],
        ]
        snare_patterns = [
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 1],
        ]
    else:
        kick_patterns = [
            [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
            [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0],
            [1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1],
        ]
        snare_patterns = [
            [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1],
        ]

    k_pat = random.choice(kick_patterns)
    s_pat = random.choice(snare_patterns)

    num_steps = int(np.ceil(duration / step_sec))
    for i in range(num_steps):
        s = i * step_n
        if s >= total:
            break
        step_in_bar = i % bar_steps
        bar_idx = i // bar_steps
        chord = prog[bar_idx % len(prog)]

        # При высоком chaos паттерн местами мутирует
        hit_kick = bool(k_pat[step_in_bar])
        if chaos > 1.3 and random.random() < (0.08 * chaos * energy):
            hit_kick = not hit_kick

        if hit_kick:
            k_len = min(total - s, step_n * 4)
            f_sub = midi_to_hz(root_midi - 24 + chord[0])
            if custom_kick_wav is not None and custom_kick_wav.exists() and random.random() < 0.78:
                kick = make_kick_from_sample(custom_kick_wav, k_len, f_sub, drive, bass_gain)
            else:
                tk = np.linspace(0, k_len / SAMPLE_RATE, k_len, endpoint=False)
                f_start = random.uniform(110, 155)
                sweep = f_sub + (f_start - f_sub) * np.exp(-tk * 22.0)
                phase = 2 * np.pi * np.cumsum(sweep) / SAMPLE_RATE
                kick = np.tanh(np.sin(phase) * (drive * 0.75)) * np.exp(-tk * 3.4) * bass_gain
            out[s : s + k_len] += kick * (0.68 + 0.35 * energy)

        if energy > 0.35 and s_pat[step_in_bar]:
            s_len = min(total - s, step_n * 2)
            ts = np.linspace(0, s_len / SAMPLE_RATE, s_len, endpoint=False)
            body = np.sin(2 * np.pi * random.uniform(145, 215) * ts) * np.exp(-ts * 15.0)
            crackle = lowpass(highpass(np.random.uniform(-1, 1, size=s_len), 5), 3) * np.exp(-ts * 10.0)
            snare = np.tanh((body * 0.65 + crackle * 0.9) * (drive * 0.85))
            out[s : s + s_len] += snare * (0.6 + 0.28 * energy)

        if energy > 0.5 and i % 2 == 0 and random.random() < 0.65:
            h_len = min(total - s, step_n)
            th = np.linspace(0, h_len / SAMPLE_RATE, h_len, endpoint=False)
            hat = lowpass(highpass(np.random.uniform(-1, 1, size=h_len), 4), 5) * np.exp(-th * 35.0)
            out[s : s + h_len] += hat * 0.16 * energy

        # Взрывной stutter / реверс-переброс на пиковых секциях
        if energy > 0.72 and i > 4 and step_in_bar in (14, 15) and random.random() < min(0.95, stutter * chaos):
            prev = out[max(0, s - step_n * 2) : s]
            if len(prev) > 16:
                half = prev[: len(prev) // 2]
                if random.random() < 0.45:
                    half = half[::-1]
                fill = np.tile(half, 3)[: min(total - s, step_n)]
                out[s : s + len(fill)] = np.tanh(fill * 1.35)

    out = np.tanh(out * (drive * (0.38 + 0.25 * energy)))
    levels = max(2, 2 ** crush)
    return np.round(out * levels) / levels


def make_riser_and_drop_hit(duration: float, out_wav: Path) -> None:
    """Создаёт нарастающий райзер перед дропом + резкий саб-удар в момент дропа."""
    total = int(SAMPLE_RATE * duration)
    t = np.linspace(0, duration, total, endpoint=False)
    # Нарастающий фильтр-шум и подъём тона
    freq = 90.0 * (2.5 ** (t / max(0.1, duration)))
    phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    riser = lowpass(np.sin(phase) * 0.5 + np.random.uniform(-0.3, 0.3, size=total), 12)
    env = (t / max(0.01, duration)) ** 2.2
    # Короткая тишина перед самим ударом (0.08с) для ощущения взрыва
    gap_start = int(total * 0.92)
    sig = riser * env
    sig[gap_start:] *= 0.05
    save_wav(out_wav, sig * 0.85)


async def search_web_audio_links(query: str, limit: int = 8) -> list[str]:
    """Ищет реальные аудиоссылки по запросу в открытых аудиоархивах."""
    q = quote(query)
    pages = [
        f"https://freesound.org/search/?q={q}",
        f"https://commons.wikimedia.org/w/index.php?search={q}+filetype:audio&title=Special:MediaSearch&type=audio",
    ]
    links: list[str] = []
    try:
        async with aiohttp.ClientSession(headers={"User-Agent": USER_AGENT}) as session:
            for url in pages:
                try:
                    async with session.get(url, timeout=10) as resp:
                        if resp.status != 200:
                            continue
                        html = await resp.text()
                        found = re.findall(
                            r'https?://[^\s"\'<>]+?\.(?:mp3|ogg|wav)(?:\?[^\s"\'<>]*)?',
                            html,
                            flags=re.IGNORECASE,
                        )
                        for item in found:
                            low = item.lower()
                            if not any(bad in low for bad in ("icon", "logo", "sprite", "beep")):
                                if item not in links:
                                    links.append(item)
                except Exception:
                    continue
    except Exception:
        return []
    random.shuffle(links)
    return links[:limit]


async def scrape_web_audio(query: str, dest_path: Path) -> bool:
    links = await search_web_audio_links(query, limit=7)
    if not links:
        return False
    try:
        async with aiohttp.ClientSession(headers={"User-Agent": USER_AGENT}) as session:
            for candidate in links:
                try:
                    async with session.get(candidate, timeout=12) as resp:
                        if resp.status == 200:
                            raw = await resp.read()
                            if len(raw) > 5000:
                                dest_path.write_bytes(raw)
                                return True
                except Exception:
                    continue
    except Exception:
        return False
    return False


async def download_url(url: str, dest_path: Path) -> bool:
    try:
        async with aiohttp.ClientSession(headers={"User-Agent": USER_AGENT}) as session:
            async with session.get(url, timeout=15) as resp:
                if resp.status == 200:
                    raw = await resp.read()
                    if len(raw) > 3000:
                        dest_path.write_bytes(raw)
                        return True
    except Exception:
        return False
    return False


def build_voicetag_filter_chain(fx_list: list[str]) -> str:
    """Собирает цепочку эффектов из списка названий (например ['radio', 'echo', 'pitchup'])."""
    chain: list[str] = []
    for fx in fx_list:
        key = fx.lower().strip()
        if key in VOICETAG_FX_MAP:
            chain.append(VOICETAG_FX_MAP[key])
    if not chain:
        chain = [VOICETAG_FX_MAP["radio"], VOICETAG_FX_MAP["echo"]]
    # Делаем войстег плотным и хорошо читаемым поверх микса
    chain.append("acompressor=threshold=-14dB:ratio=6:attack=5:release=60,dynaudnorm")
    return ",".join(chain)


def process_voicetag_file(raw_path: Path, fx_list: list[str], out_wav: Path) -> None:
    chain = build_voicetag_filter_chain(fx_list)
    run_ff(["-i", str(raw_path), "-af", chain, str(out_wav)])


def expand_associative_tags(raw_tags: list[str]) -> tuple[list[str], list[str], float | None, float | None, float | None]:
    """Раскрывает ассоциации, пресеты и ручные крутилки (bass+4, chaos+2, bpm=140)."""
    presets: list[str] = []
    web_queries: list[str] = []
    bass_override: float | None = None
    chaos_override: float | None = None
    bpm_override: float | None = None

    for t in raw_tags:
        m_bass = re.fullmatch(r"(?:bass|бас|саб)([+-]\d+(?:\.\d+)?)", t)
        if m_bass:
            bass_override = float(m_bass.group(1))
            continue
        m_chaos = re.fullmatch(r"(?:chaos|хаос)([+-]\d+(?:\.\d+)?)", t)
        if m_chaos:
            chaos_override = float(m_chaos.group(1))
            continue
        m_bpm = re.fullmatch(r"bpm=?(\d{2,3})", t)
        if m_bpm:
            bpm_override = float(m_bpm.group(1))
            continue

        if t in ARTIST_PRESETS:
            presets.append(t)
        elif t in ASSOCIATIONS:
            presets.append(ASSOCIATIONS[t]["preset"])
            web_queries.extend(ASSOCIATIONS[t]["tags"])
        else:
            matched_assoc = False
            for k, val in ASSOCIATIONS.items():
                if k in t or t in k:
                    presets.append(val["preset"])
                    web_queries.extend(val["tags"])
                    matched_assoc = True
            if not matched_assoc:
                web_queries.append(t)

    return presets, web_queries, bass_override, chaos_override, bpm_override


def crossfade_concat(section_wavs: list[Path], out_wav: Path, xf_dur: float = 0.35) -> None:
    """Плавно соединяет секции через кроссфейды, чтобы не было резких склеек."""
    if not section_wavs:
        raise RuntimeError("Нет секций для сборки")
    if len(section_wavs) == 1:
        shutil.copy2(section_wavs[0], out_wav)
        return

    cur = section_wavs[0]
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        for idx in range(1, len(section_wavs)):
            nxt = section_wavs[idx]
            merged = tdir / f"xf_{idx}.wav"
            try:
                run_ff([
                    "-i", str(cur),
                    "-i", str(nxt),
                    "-filter_complex",
                    f"[0:a][1:a]acrossfade=d={xf_dur}:c1=tri:c2=tri",
                    str(merged),
                ])
                cur = merged
            except Exception:
                # Фоллбек на обычный конкат, если секция короче кроссфейда
                lst = tdir / f"lst_{idx}.txt"
                lst.write_text(f"file '{cur.as_posix()}'\nfile '{nxt.as_posix()}'\n", encoding="utf-8")
                run_ff(["-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(merged)])
                cur = merged
        shutil.copy2(cur, out_wav)


async def build_composition(
    user_id: int,
    tags: list[str],
    direct_urls: list[str],
    out_path: Path,
    as_voice: bool,
    full_song_mode: bool = False,
    meta_title: str | None = None,
    meta_artist: str | None = None,
) -> str:
    cfg = get_user_cfg(user_id)
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)

        matched_presets, assoc_queries, bass_ov, chaos_ov, bpm_ov = expand_associative_tags(tags)
        if not matched_presets:
            matched_presets = random.sample(["devi", "blackdresses", "jane", "ayesha", "hypnotic", "unhinged"], k=2)

        bass_db = bass_ov if bass_ov is not None else cfg["bass_db"]
        bass_gain = float(np.clip(10.0 ** (bass_db / 20.0), 0.25, 3.2))
        chaos = float(np.clip(cfg["chaos"] + (chaos_ov or 0.0), 0.3, 2.5))

        ref_profile = load_json_file(REF_PROFILE_FILE, {})
        refs = list_ref_tracks()
        chosen_ref = random.choice(refs) if refs else None

        base_bpm = int(np.mean([random.randint(*ARTIST_PRESETS[m]["bpm"]) for m in matched_presets]))
        if ref_profile.get("avg_bpm"):
            base_bpm = int(0.65 * base_bpm + 0.35 * int(ref_profile["avg_bpm"]))
        if bpm_ov is not None:
            base_bpm = int(np.clip(bpm_ov, 65, 210))

        half_time = any(ARTIST_PRESETS[m]["half_time"] for m in matched_presets)
        drive = float(np.mean([ARTIST_PRESETS[m]["drive"] for m in matched_presets]))
        if ref_profile.get("aggressive"):
            drive = min(10.5, drive + 0.8)
        crush = int(np.mean([ARTIST_PRESETS[m]["crush"] for m in matched_presets]))
        stutter = float(np.mean([ARTIST_PRESETS[m]["stutter"] for m in matched_presets]))
        harm_depth = float(np.mean([ARTIST_PRESETS[m]["harmony_depth"] for m in matched_presets]))

        root_midi = random.choice([45, 47, 48, 50, 52, 53])
        prog_main = random.choice(HARMONY_PROGRESSIONS)
        prog_alt = random.choice(HARMONY_PROGRESSIONS)

        user_files = list_user_samples(user_id)
        selected_idx = cfg["selected"]
        chosen_user_samples: list[Path] = []
        if selected_idx:
            for idx in selected_idx:
                if 1 <= idx <= len(user_files):
                    chosen_user_samples.append(user_files[idx - 1])
        elif user_files:
            chosen_user_samples = random.sample(user_files, k=min(3, len(user_files)))

        web_sources: list[Path] = []
        for i, u in enumerate(direct_urls[:2]):
            up = tdir / f"url_{i}.bin"
            if await download_url(u, up):
                web_sources.append(up)

        preset_web_tags = []
        for m in matched_presets:
            preset_web_tags.extend(ARTIST_PRESETS[m]["web_tags"])
        search_pool = assoc_queries if assoc_queries else (preset_web_tags + ABSURD_POOL)

        queries_used: list[str] = []
        for w_idx in range(2):
            q_pick = random.choice(search_pool)
            wf = tdir / f"web_{w_idx}.bin"
            if await scrape_web_audio(q_pick, wf):
                web_sources.append(wf)
                queries_used.append(q_pick)

        all_sources = chosen_user_samples + web_sources

        custom_kick_wav: Path | None = None
        if all_sources:
            try:
                ck = tdir / "kick_src.wav"
                run_ff(["-t", "2.0", "-i", str(random.choice(all_sources)), "-ac", "1", "-ar", str(SAMPLE_RATE), str(ck)])
                custom_kick_wav = ck
            except Exception:
                custom_kick_wav = None

        bar_sec = (60.0 / base_bpm) * 4.0
        if full_song_mode:
            target_total = random.uniform(112.0, 168.0)  # 1:52 - 2:48
            weights = [0.12, 0.12, 0.26, 0.16, 0.24, 0.10]
            sections = [
                ("intro", target_total * weights[0], 0.15, prog_main),
                ("build", target_total * weights[1], 0.48, prog_main),
                ("drop1", target_total * weights[2], 1.00, prog_main),
                ("bridge", target_total * weights[3], 0.22, prog_alt),
                ("drop2", target_total * weights[4], 1.00, prog_main),
                ("outro", target_total * weights[5], 0.10, prog_alt),
            ]
        else:
            short_dur = random.uniform(13.5, 18.5)
            sections = [
                ("intro_mini", short_dur * 0.26, 0.25, prog_main),
                ("drop_main", short_dur * 0.74, 1.00, prog_main),
            ]

        section_wavs: list[Path] = []
        drop_start_sec = 0.0
        elapsed = 0.0

        for sec_idx, (sec_name, sec_dur, energy, sec_prog) in enumerate(sections):
            if "drop" in sec_name and drop_start_sec == 0.0:
                drop_start_sec = elapsed

            harm = synth_warm_harmony(sec_dur, root_midi + 12, sec_prog, base_bpm, harm_depth, energy, bass_gain)
            drums = synth_section_drums(
                sec_dur, base_bpm, half_time, root_midi, sec_prog, drive, crush, stutter, energy, bass_gain, chaos, custom_kick_wav
            )
            sec_raw = tdir / f"sec_{sec_idx}_raw.wav"
            save_wav(sec_raw, harm * 0.75 + drums * (0.88 if energy > 0.3 else 0.42))
            cur_sec_wav = sec_raw

            # Взрывной райзер в конце разгона перед дропом
            if sec_name in ("build", "intro_mini") and sec_dur > 1.2:
                try:
                    riser_wav = tdir / f"riser_{sec_idx}.wav"
                    riser_dur = min(2.2, sec_dur * 0.45)
                    make_riser_and_drop_hit(riser_dur, riser_wav)
                    r_delay = int((sec_dur - riser_dur) * 1000)
                    r_out = tdir / f"sec_{sec_idx}_rise.wav"
                    run_ff([
                        "-i", str(cur_sec_wav),
                        "-i", str(riser_wav),
                        "-filter_complex",
                        f"[1:a]adelay={r_delay}|{r_delay},volume=0.85[r];[0:a][r]amix=inputs=2:duration=first:normalize=0",
                        str(r_out),
                    ])
                    cur_sec_wav = r_out
                except Exception:
                    pass

            # Инструментальный/гармонический срез из референс-трека
            if chosen_ref is not None and energy > 0.3:
                try:
                    ref_chop = tdir / f"ref_chop_{sec_idx}.wav"
                    ref_out = tdir / f"sec_{sec_idx}_ref.wav"
                    loop_d = min(sec_dur, bar_sec * 2.0)
                    pitch_r = random.choice([0.89, 1.0, 1.12])
                    run_ff([
                        "-ss", f"{random.uniform(5.0, 50.0):.2f}",
                        "-t", f"{loop_d:.2f}",
                        "-i", str(chosen_ref),
                        "-af",
                        f"asetrate={int(SAMPLE_RATE * pitch_r)},aresample={SAMPLE_RATE},"
                        "bandpass=f=650:width_type=h:w=1100,dynaudnorm",
                        str(ref_chop),
                    ])
                    run_ff([
                        "-i", str(cur_sec_wav),
                        "-stream_loop", "-1",
                        "-i", str(ref_chop),
                        "-filter_complex",
                        f"[1:a]volume={0.32 + 0.22 * energy:.2f},aecho=0.5:0.4:130:0.25[bg];"
                        "[0:a][bg]amix=inputs=2:duration=first:normalize=0",
                        str(ref_out),
                    ])
                    cur_sec_wav = ref_out
                except Exception:
                    pass

            # Врезаем звуки из сети и библиотеки пользователя в ритм секции
            beat_sec = 60.0 / base_bpm
            num_events = max(1, int((sec_dur / 5.5) * (1 + energy * 2.2 * chaos)))
            for ev in range(min(18, num_events)):
                if not all_sources:
                    break
                src = random.choice(all_sources)
                try:
                    chop_w = tdir / f"ev_{sec_idx}_{ev}.wav"
                    mix_w = tdir / f"ev_mix_{sec_idx}_{ev}.wav"
                    c_len = beat_sec * random.choice([0.5, 1.0, 2.0, 3.0])
                    pitch = random.choice([0.75, 0.89, 1.0, 1.25, 1.5])
                    rev = ",areverse" if (energy > 0.65 and random.random() < 0.3 * chaos) else ""

                    run_ff([
                        "-ss", f"{random.uniform(0.0, 1.5):.2f}",
                        "-t", f"{c_len:.2f}",
                        "-i", str(src),
                        "-af", f"asetrate={int(SAMPLE_RATE * pitch)},aresample={SAMPLE_RATE}{rev},dynaudnorm",
                        str(chop_w),
                    ])

                    pos_beat = random.randint(0, max(1, int(sec_dur / beat_sec) - 2))
                    delay_ms = int(pos_beat * beat_sec * 1000)
                    run_ff([
                        "-i", str(cur_sec_wav),
                        "-i", str(chop_w),
                        "-filter_complex",
                        f"[1:a]adelay={delay_ms}|{delay_ms},volume={random.uniform(0.8, 1.25):.2f}[c];"
                        "[0:a][c]amix=inputs=2:duration=first:normalize=0",
                        str(mix_w),
                    ])
                    cur_sec_wav = mix_w
                except Exception:
                    continue

            section_wavs.append(cur_sec_wav)
            elapsed += sec_dur

        # Плавная склейка секций кроссфейдом
        full_raw = tdir / "full_raw.wav"
        crossfade_concat(section_wavs, full_raw, xf_dur=0.35)

        # Громкое и выразительное наложение войстега с эффектами и лёгким приседанием фона
        tags_list = list_user_voicetags(user_id)
        active_tag = cfg["active_tag"]
        if tags_list and active_tag is not None and 1 <= active_tag <= len(tags_list):
            tag_src = tags_list[active_tag - 1]
            tag_wav = tdir / "voicetag.wav"
            tagged_full = tdir / "tagged_full.wav"
            try:
                fx_chain = cfg["tag_fx"] or random.choice(VOICETAG_PRESETS)
                process_voicetag_file(tag_src, fx_chain, tag_wav)
                tag_delay_ms = int(max(0.2, drop_start_sec - 1.1) * 1000)
                run_ff([
                    "-i", str(full_raw),
                    "-i", str(tag_wav),
                    "-filter_complex",
                    f"[1:a]adelay={tag_delay_ms}|{tag_delay_ms},volume=1.65[vt];"
                    f"[0:a][vt]sidechaincompress=threshold=0.08:ratio=5:attack=10:release=180[ducked];"
                    "[ducked][vt]amix=inputs=2:duration=first:normalize=0",
                    str(tagged_full),
                ])
                full_raw = tagged_full
            except Exception:
                pass

        master_wav = tdir / "master.wav"
        run_ff([
            "-i", str(full_raw),
            "-af", "aecho=0.55:0.45:105:0.2,acompressor=threshold=-11dB:ratio=5:attack=8:release=90,alimiter=limit=0.95",
            str(master_wav),
        ])

        last_master = USER_LAST_TRACK / f"{user_id}_last.wav"
        shutil.copy2(master_wav, last_master)

        meta_args: list[str] = []
        if meta_title:
            meta_args.extend(["-metadata", f"title={meta_title}"])
        if meta_artist:
            meta_args.extend(["-metadata", f"artist={meta_artist}"])

        if as_voice:
            run_ff(["-i", str(master_wav), *meta_args, "-c:a", "libopus", "-b:a", "128k", str(out_path)])
        else:
            run_ff(["-i", str(master_wav), *meta_args, "-c:a", "libmp3lame", "-q:a", "2", str(out_path)])

    notes = [
        f"bpm {base_bpm}",
        ", ".join(matched_presets),
        f"бас {bass_db:+.1f}dB",
        f"{int(elapsed // 60)}:{int(elapsed % 60):02d}",
    ]
    if chosen_ref:
        notes.append(f"реф: {chosen_ref.stem[:14]}")
    if queries_used:
        notes.append(f"сеть: {', '.join(queries_used[:2])}")
    return " | ".join(notes)


def build_library_keyboard(user_id: int) -> InlineKeyboardMarkup:
    files = list_user_samples(user_id)
    cfg = get_user_cfg(user_id)
    selected = set(cfg["selected"])
    rows: list[list[InlineKeyboardButton]] = []

    for idx, f in enumerate(files, start=1):
        mark = "✅" if idx in selected else "⬜️"
        rows.append([
            InlineKeyboardButton(text=f"{mark} #{idx} {f.stem[:22]}", callback_data=f"tog:{idx}"),
            InlineKeyboardButton(text="🗑", callback_data=f"del:{idx}"),
        ])

    if files:
        rows.append([
            InlineKeyboardButton(text="🎲 Случайные из моих", callback_data="sel_rand"),
            InlineKeyboardButton(text="▶️ Сделать бит", callback_data="gen_now"),
        ])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def build_voicetags_keyboard(user_id: int) -> InlineKeyboardMarkup:
    files = list_user_voicetags(user_id)
    cfg = get_user_cfg(user_id)
    active = cfg["active_tag"]
    fx_label = "+".join(cfg["tag_fx"]) if cfg["tag_fx"] else "auto"
    rows: list[list[InlineKeyboardButton]] = [
        [InlineKeyboardButton(text=f"🎛 Эффекты: {fx_label} (рандом сет)", callback_data="vfx_rand")]
    ]

    for idx, f in enumerate(files, start=1):
        mark = "🎙✅" if idx == active else "🎙"
        rows.append([
            InlineKeyboardButton(text=f"{mark} #{idx} {f.stem[:18]}", callback_data=f"vtag:{idx}"),
            InlineKeyboardButton(text="🗑", callback_data=f"vdel:{idx}"),
        ])
    if files:
        rows.append([InlineKeyboardButton(text="🔇 Без войстега", callback_data="vtag:0")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def extract_tags_and_urls(text: str) -> tuple[list[str], list[str]]:
    words = text.strip().split()
    urls = [w for w in words if w.startswith(("http://", "https://"))]
    tags = [w.lower().strip(",;") for w in words if not w.startswith(("http://", "https://", "/"))]
    return tags, urls


def sanitize_filename(name: str, fallback: str = "track") -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name).strip()
    return (cleaned[:60] if cleaned else fallback)


dp = Dispatcher()


@dp.message(Command("start", "help"))
async def cmd_start(msg: Message) -> None:
    uid = msg.from_user.id
    cfg = get_user_cfg(uid)
    prof = load_json_file(REF_PROFILE_FILE, {})
    await msg.answer(
        f"Семплов: {len(list_user_samples(uid))} | Войстегов: {len(list_user_voicetags(uid))} | Референсов: {prof.get('count', len(list_ref_tracks()))}\n"
        f"Бас: {cfg['bass_db']:+.1f} dB | Хаос: {cfg['chaos']:.1f} | Эффекты войстега: {', '.join(cfg['tag_fx'])}\n\n"
        "• Пиши стили/темы: `devi`, `jane`, `blackdresses`, `ayesha`, `hypnotic`, `unhinged`, `абсурд`, `истерика`, `гипноз`\n"
        "• Крутилки в тексте: `bass+5`, `bass-3`, `chaos+1`, `bpm=145`\n"
        "• `/track [теги]` — полноценный трек **1:50–2:50** с кроссфейдами, райзерами, 2 дропами и брейкдауном\n"
        "• `/find <запрос>` — найти и прислать реальный звук из интернета\n"
        "• `/learnrefs` — проанализировать все референсы и обновить профиль звучания\n"
        "• `/voicetag` и `/tagfx <эффекты>` — настройка громких войстегов и цепочек эффектов\n"
        "• `/tomp3` или `/mp3meta Название | Исполнитель` — скачать MP3 (с вшитым названием и группой)"
    )


@dp.message(Command("learnrefs"))
async def cmd_learnrefs(msg: Message) -> None:
    wait = await msg.answer("Анализирую библиотеку референсов...")
    try:
        prof = await asyncio.to_thread(learn_from_all_refs)
        if prof.get("count", 0) == 0:
            await msg.answer("В базе референсов пока пусто. Отправь аудио с подписью `ref`.")
        else:
            await msg.answer(
                f"Профиль обновлён по {prof['count']} референсам:\n"
                f"• Средний темп: ~{prof['avg_bpm']} BPM\n"
                f"• Плотный низ: {'да' if prof['sub_heavy'] else 'нет'}\n"
                f"• Высокая динамика/агрессия: {'да' if prof['aggressive'] else 'нет'}"
            )
    finally:
        await wait.delete()


@dp.message(Command("find", "searchsound"))
async def cmd_find_sound(msg: Message) -> None:
    parts = (msg.text or "").split(maxsplit=1)
    query = parts[1].strip() if len(parts) > 1 else random.choice(ABSURD_POOL)
    wait = await msg.answer(f"Ищу в сети звуки по запросу «{query}»...")

    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "found_audio.bin"
        ok = await scrape_web_audio(query, dest)
        await wait.delete()
        if not ok:
            await msg.answer(f"По запросу «{query}» ничего не нашлось, попробуй другой тег (например: `male groan`, `moan`, `laugh`, `drone`).")
            return

        mp3_out = Path(tmp) / f"{sanitize_filename(query, 'sound')}.mp3"
        try:
            await asyncio.to_thread(run_ff, ["-i", str(dest), "-c:a", "libmp3lame", "-q:a", "2", str(mp3_out)])
            await msg.answer_audio(FSInputFile(mp3_out), caption=f"Найдено по запросу: {query}")
        except Exception as e:
            await msg.answer(f"Не удалось сконвертировать найденный звук: {e}")


@dp.message(Command("tagfx"))
async def cmd_tagfx(msg: Message, bot: Bot) -> None:
    uid = msg.from_user.id
    raw = (msg.text or "").split(maxsplit=1)
    if len(raw) < 2 or not raw[1].strip():
        await msg.answer(
            "Доступные эффекты войстега:\n"
            + ", ".join(f"`{k}`" for k in VOICETAG_FX_MAP.keys())
            + "\n\nПример: `/tagfx radio echo pitchup` или `/tagfx demon reverb`"
        )
        return

    chosen = [w.lower().strip(",+") for w in re.split(r"[\s+]+", raw[1].strip()) if w.lower().strip(",+") in VOICETAG_FX_MAP]
    if not chosen:
        await msg.answer("Не распознал ни одного эффекта. Напиши `/tagfx` без параметров, чтобы увидеть список.")
        return

    update_user_cfg(uid, tag_fx=chosen)
    tags_list = list_user_voicetags(uid)
    cfg = get_user_cfg(uid)
    active = cfg["active_tag"]
    if tags_list and active and 1 <= active <= len(tags_list):
        with tempfile.TemporaryDirectory() as tmp:
            prev_wav = Path(tmp) / "prev_tag.wav"
            prev_ogg = Path(tmp) / "prev_tag.ogg"
            await asyncio.to_thread(process_voicetag_file, tags_list[active - 1], chosen, prev_wav)
            await asyncio.to_thread(run_ff, ["-i", str(prev_wav), "-c:a", "libopus", "-b:a", "128k", str(prev_ogg)])
            await msg.answer_voice(FSInputFile(prev_ogg), caption=f"Эффекты войстега: {' + '.join(chosen)}")
    else:
        await msg.answer(f"Сохранил цепочку эффектов для войстега: {' + '.join(chosen)}")


@dp.message(Command("lib"))
async def cmd_lib(msg: Message) -> None:
    uid = msg.from_user.id
    if not list_user_samples(uid):
        await msg.answer("Библиотека семплов пуста. Отправь любое голосовое, аудио или кружочек.")
        return
    await msg.answer("Твоя библиотека семплов:", reply_markup=build_library_keyboard(uid))


@dp.message(Command("voicetag"))
async def cmd_voicetag(msg: Message) -> None:
    uid = msg.from_user.id
    if not list_user_voicetags(uid):
        await msg.answer(
            "Библиотека войстегов пуста.\n"
            "Запиши голосовое или кинь аудио с подписью `tag` — сохраню в библиотеку войстегов и буду громко врезать в биты."
        )
        return
    await msg.answer("Твои войстеги и эффекты:", reply_markup=build_voicetags_keyboard(uid))


@dp.callback_query(F.data.startswith("tog:"))
async def cb_toggle_sample(cb: CallbackQuery) -> None:
    uid = cb.from_user.id
    idx = int(cb.data.split(":")[1])
    cfg = get_user_cfg(uid)
    sel = set(cfg["selected"])
    sel.remove(idx) if idx in sel else sel.add(idx)
    update_user_cfg(uid, selected=sorted(sel))
    await cb.message.edit_reply_markup(reply_markup=build_library_keyboard(uid))
    await cb.answer("Обновлено")


@dp.callback_query(F.data.startswith("del:"))
async def cb_delete_sample(cb: CallbackQuery) -> None:
    uid = cb.from_user.id
    idx = int(cb.data.split(":")[1])
    files = list_user_samples(uid)
    if 1 <= idx <= len(files):
        files[idx - 1].unlink(missing_ok=True)
        update_user_cfg(uid, selected=[])
    await cb.message.edit_reply_markup(reply_markup=build_library_keyboard(uid))
    await cb.answer("Удалено")


@dp.callback_query(F.data == "sel_rand")
async def cb_select_random(cb: CallbackQuery) -> None:
    update_user_cfg(cb.from_user.id, selected=[])
    await cb.message.edit_reply_markup(reply_markup=build_library_keyboard(cb.from_user.id))
    await cb.answer("Выбраны случайные семплы")


@dp.callback_query(F.data == "gen_now")
async def cb_gen_now(cb: CallbackQuery) -> None:
    await cb.answer("Генерирую...")
    await generate_and_reply(cb.message, "devi jane unhinged", as_voice=True, full_song=False, user_id=cb.from_user.id)


@dp.callback_query(F.data.startswith("vtag:"))
async def cb_pick_voicetag(cb: CallbackQuery) -> None:
    uid = cb.from_user.id
    idx = int(cb.data.split(":")[1])
    update_user_cfg(uid, active_tag=(None if idx == 0 else idx))
    await cb.message.edit_reply_markup(reply_markup=build_voicetags_keyboard(uid))
    await cb.answer("Войстег выбран" if idx > 0 else "Войстег отключён")


@dp.callback_query(F.data.startswith("vdel:"))
async def cb_del_voicetag(cb: CallbackQuery) -> None:
    uid = cb.from_user.id
    idx = int(cb.data.split(":")[1])
    files = list_user_voicetags(uid)
    if 1 <= idx <= len(files):
        files[idx - 1].unlink(missing_ok=True)
        update_user_cfg(uid, active_tag=1)
    await cb.message.edit_reply_markup(reply_markup=build_voicetags_keyboard(uid))
    await cb.answer("Войстег удалён")


@dp.callback_query(F.data == "vfx_rand")
async def cb_vfx_rand(cb: CallbackQuery) -> None:
    uid = cb.from_user.id
    preset = random.choice(VOICETAG_PRESETS)
    update_user_cfg(uid, tag_fx=preset)
    await cb.message.edit_reply_markup(reply_markup=build_voicetags_keyboard(uid))
    await cb.answer(f"Эффекты: {' + '.join(preset)}")


@dp.callback_query(F.data == "export_last_mp3")
async def cb_export_last_mp3(cb: CallbackQuery) -> None:
    await cb.answer("Конвертирую в MP3...")
    await send_cached_mp3(cb.message, cb.from_user.id)


@dp.callback_query(F.data == "ask_mp3_meta")
async def cb_ask_mp3_meta(cb: CallbackQuery) -> None:
    uid = cb.from_user.id
    update_user_cfg(uid, awaiting_meta=True)
    await cb.answer()
    await cb.message.answer(
        "Напиши одним сообщением название трека и группу/исполнителя через `|`\n"
        "Например: `похоть в 3 утра | devi x jane`"
    )


async def send_cached_mp3(
    msg: Message, user_id: int, title: str | None = None, artist: str | None = None
) -> None:
    last_wav = USER_LAST_TRACK / f"{user_id}_last.wav"
    if not last_wav.exists():
        await msg.answer("Сначала сгенерируй любой бит или трек, чтобы я мог отдать его в MP3.")
        return

    fname_base = sanitize_filename(f"{artist} - {title}" if (artist and title) else (title or artist or "generated_beat"))
    meta_args: list[str] = []
    if title:
        meta_args.extend(["-metadata", f"title={title}"])
    if artist:
        meta_args.extend(["-metadata", f"artist={artist}"])

    with tempfile.TemporaryDirectory() as tmp:
        mp3_out = Path(tmp) / f"{fname_base}.mp3"
        await asyncio.to_thread(
            run_ff, ["-i", str(last_wav), *meta_args, "-c:a", "libmp3lame", "-q:a", "2", str(mp3_out)]
        )
        cap_parts = ["Твой бит в MP3"]
        if title:
            cap_parts.append(f"название: {title}")
        if artist:
            cap_parts.append(f"исполнитель/группа: {artist}")
        await msg.answer_audio(FSInputFile(mp3_out), title=title, performer=artist, caption=" | ".join(cap_parts))


@dp.message(Command("tomp3"))
async def cmd_tomp3(msg: Message) -> None:
    await send_cached_mp3(msg, msg.from_user.id)


@dp.message(Command("mp3meta"))
async def cmd_mp3meta(msg: Message) -> None:
    raw = (msg.text or "").split(maxsplit=1)
    if len(raw) < 2 or not raw[1].strip():
        update_user_cfg(msg.from_user.id, awaiting_meta=True)
        await msg.answer("Напиши `Название трека | Исполнитель или группа` — я соберу MP3 с этими тегами.")
        return
    parts = [p.strip() for p in raw[1].split("|", maxsplit=1)]
    title = parts[0] if parts[0] else None
    artist = parts[1] if len(parts) > 1 and parts[1] else None
    await send_cached_mp3(msg, msg.from_user.id, title=title, artist=artist)


@dp.message(F.voice | F.audio | F.video_note | F.document)
async def handle_incoming_media(msg: Message, bot: Bot) -> None:
    caption = (msg.caption or "").lower()
    file_id = None
    orig_name = ""
    ext = ".ogg"

    if msg.voice:
        file_id = msg.voice.file_id
        orig_name = f"voice_{msg.message_id}"
        ext = ".ogg"
    elif msg.audio:
        file_id = msg.audio.file_id
        raw_title = msg.audio.title or Path(msg.audio.file_name or "audio").stem
        orig_name = re.sub(r"[^\w\-а-яА-ЯёЁ]+", "_", raw_title)[:28]
        ext = Path(msg.audio.file_name or "audio.mp3").suffix or ".mp3"
    elif msg.video_note:
        file_id = msg.video_note.file_id
        orig_name = f"circle_{msg.message_id}"
        ext = ".mp4"
    elif msg.document and (msg.document.mime_type or "").startswith(("audio/", "video/")):
        file_id = msg.document.file_id
        raw_title = Path(msg.document.file_name or "file").stem
        orig_name = re.sub(r"[^\w\-а-яА-ЯёЁ]+", "_", raw_title)[:28]
        ext = Path(msg.document.file_name or "file.wav").suffix or ".wav"

    if not file_id:
        return

    uid = msg.from_user.id

    if "ref" in caption or "реф" in caption:
        dest = REFS_DIR / f"{orig_name}_{random.randint(10, 99)}{ext}"
        await bot.download(file_id, destination=dest)
        prof = await asyncio.to_thread(learn_from_all_refs)
        await msg.answer(f"Добавил в референсы и обновил профиль (треков в базе: {prof.get('count', len(list_ref_tracks()))}).")
    elif "tag" in caption or "тег" in caption or "войстег" in caption:
        tdir = get_user_tags_dir(uid)
        dest = tdir / f"tag_{orig_name}_{random.randint(10, 99)}{ext}"
        await bot.download(file_id, destination=dest)
        total_tags = len(list_user_voicetags(uid))
        update_user_cfg(uid, active_tag=total_tags)
        await msg.answer(f"Сохранил войстег #{total_tags} и сделал активным! Эффекты: /voicetag или /tagfx")
    else:
        udir = get_user_dir(uid)
        dest = udir / f"{orig_name}_{random.randint(10, 99)}{ext}"
        await bot.download(file_id, destination=dest)
        total = len(list_user_samples(uid))
        cfg = get_user_cfg(uid)
        sel = list(cfg["selected"])
        sel.append(total)
        update_user_cfg(uid, selected=sel)
        await msg.answer(f"Сохранил семпл #{total} в твою библиотеку и отметил для бита. Библиотека: /lib")


async def generate_and_reply(
    msg: Message, text: str, as_voice: bool, full_song: bool = False, user_id: int | None = None
) -> None:
    uid = user_id or msg.from_user.id
    tags, urls = extract_tags_and_urls(text)
    wait_text = (
        "Собираю полноценный трек (1:50–2:50) с кроссфейдами, райзером, дропами и брейкдауном..."
        if full_song
        else "Собираю бит с кроссфейдами, плотным басом и семплами..."
    )
    wait = await msg.answer(wait_text)
    ext = ".ogg" if as_voice else ".mp3"

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / f"track{ext}"
        try:
            caption = await build_composition(uid, tags, urls, out, as_voice=as_voice, full_song_mode=full_song)
            file_obj = FSInputFile(out)
            if as_voice:
                kb = InlineKeyboardMarkup(
                    inline_keyboard=[
                        [
                            InlineKeyboardButton(text="⬇️ MP3", callback_data="export_last_mp3"),
                            InlineKeyboardButton(text="🏷 MP3 с названием и группой", callback_data="ask_mp3_meta"),
                        ]
                    ]
                )
                await msg.answer_voice(file_obj, caption=caption, reply_markup=kb)
            else:
                await msg.answer_audio(file_obj, caption=caption)
        except Exception as e:
            await msg.answer(f"Ошибка генерации: {e}")
        finally:
            await wait.delete()


@dp.message(Command("track"))
async def cmd_track(msg: Message) -> None:
    raw = msg.text or ""
    as_voice = "mp3" not in raw.lower().split()
    await generate_and_reply(msg, raw, as_voice=as_voice, full_song=True)


@dp.message(Command("mp3"))
async def cmd_mp3(msg: Message) -> None:
    await generate_and_reply(msg, msg.text or "", as_voice=False, full_song=False)


@dp.message(Command("sound"))
async def cmd_sound(msg: Message) -> None:
    await generate_and_reply(msg, msg.text or "", as_voice=True, full_song=False)


@dp.message(F.text & ~F.text.startswith("/"))
async def cmd_text(msg: Message) -> None:
    uid = msg.from_user.id
    cfg = get_user_cfg(uid)
    txt = (msg.text or "").strip()

    if cfg.get("awaiting_meta"):
        update_user_cfg(uid, awaiting_meta=False)
        parts = [p.strip() for p in txt.split("|", maxsplit=1)]
        title = parts[0] if parts[0] else None
        artist = parts[1] if len(parts) > 1 and parts[1] else None
        await send_cached_mp3(msg, uid, title=title, artist=artist)
        return

    await generate_and_reply(msg, txt, as_voice=True, full_song=False, user_id=uid)


async def main() -> None:
    if not BOT_TOKEN:
        raise RuntimeError("Не задан BOT_TOKEN")
    bot = Bot(token=BOT_TOKEN)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
