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
from gtts import gTTS

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()

BASE_DATA = Path("bot_data")
USER_SAMPLES_ROOT = BASE_DATA / "user_samples"
USER_TAGS_ROOT = BASE_DATA / "user_voicetags"
USER_LAST_TRACK = BASE_DATA / "last_tracks"
USER_COVERS = BASE_DATA / "covers"
REFS_DIR = BASE_DATA / "refs"
STATE_FILE = BASE_DATA / "user_state.json"
REF_PROFILE_FILE = BASE_DATA / "ref_profile.json"

for d in (BASE_DATA, USER_SAMPLES_ROOT, USER_TAGS_ROOT, USER_LAST_TRACK, USER_COVERS, REFS_DIR):
    d.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 44100
USER_AGENT = "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15"

VOICETAG_FX_MAP = {
    "pitchup": "asetrate=52500,aresample=44100",
    "chipmunk": "asetrate=59000,aresample=44100",
    "pitchdown": "asetrate=36000,aresample=44100",
    "demon": "asetrate=31000,aresample=44100,lowpass=f=1850",
    "radio": "highpass=f=320,lowpass=f=3400,acompressor=threshold=-14dB:ratio=8",
    "telephone": "bandpass=f=1100:width_type=h:w=950,acrusher=bits=8:mode=log:aa=1",
    "megaphone": "highpass=f=480,lowpass=f=2900,asoftclip=type=tanh:param=4.5",
    "robot": "afftfilt=real='hypot(re,im)*sin(0)':imag='hypot(re,im)*cos(0)':win_size=512:overlap=0.75",
    "chorus": "chorus=0.6:0.75:55:0.45:0.25:2",
    "flanger": "flanger=delay=3:depth=4:regen=45:width=75:speed=1.2",
    "phaser": "aphaser=in_gain=0.85:out_gain=0.85:delay=4:decay=0.55:speed=0.9",
    "echo": "aecho=0.8:0.7:170|340:0.45|0.3",
    "slapback": "aecho=0.8:0.6:80:0.5",
    "reverb": "aecho=0.85:0.85:55|115|210|350:0.42|0.34|0.26|0.18",
    "distort": "asoftclip=type=hard:param=5.5",
    "bitcrush": "acrusher=bits=6:mode=lin:aa=0.5",
    "reverse": "areverse",
    "stutter": "asetrate=48500,aresample=44100,aecho=0.75:0.65:90:0.5",
}

VOICE_STYLES = {
    "cold": {"lang": "ru", "slow": False, "fx": ["radio", "echo"]},
    "witch": {"lang": "en", "slow": False, "fx": ["pitchdown", "reverb", "chorus"]},
    "cyber": {"lang": "en", "slow": False, "fx": ["robot", "megaphone", "stutter"]},
    "deep": {"lang": "ru", "slow": True, "fx": ["demon", "reverb"]},
    "hyper": {"lang": "en", "slow": False, "fx": ["chipmunk", "pitchup", "flanger"]},
    "whisper": {"lang": "ru", "slow": True, "fx": ["telephone", "chorus", "echo"]},
}

# Стилистика без брейккора: упор на Devi McCallion (с максимально переданным характером),
# Jane Remover, Black Dresses, Aphex Twin и гипнотик с чистыми/музыкальными басами
ARTIST_PRESETS = {
    "devi": {
        "bpm": (118, 144),
        "drive": 5.2,
        "crush": 10,
        "stutter": 0.45,
        "hypnosis": 0.96,
        "bass_types": ["clean_sub", "velvet_glide", "plucked_bass", "warm_sine_sub"],
        "kick_types": ["soft_boom", "velvet_punch", "hypno_kick"],
        "web_tags": ["mans orgasm", "male groan", "moan", "gasp", "sigh", "hypnotic drone"],
    },
    "jane": {
        "bpm": (128, 158),
        "drive": 5.5,
        "crush": 9,
        "stutter": 0.52,
        "hypnosis": 0.95,
        "bass_types": ["velvet_glide", "clean_sub", "plucked_bass"],
        "kick_types": ["velvet_punch", "soft_boom"],
        "web_tags": ["mans orgasm", "vocal chop", "moan", "shoegaze", "tape hiss", "sigh"],
    },
    "blackdresses": {
        "bpm": (106, 134),
        "drive": 6.2,
        "crush": 9,
        "stutter": 0.40,
        "hypnosis": 0.92,
        "bass_types": ["clean_sub", "warm_sine_sub", "velvet_glide"],
        "kick_types": ["soft_boom", "hypno_kick"],
        "web_tags": ["mans orgasm", "male groan", "gasp", "dark drone", "whisper"],
    },
    "aphex": {
        "bpm": (120, 156),
        "drive": 5.0,
        "crush": 10,
        "stutter": 0.65,
        "hypnosis": 0.98,
        "bass_types": ["warm_sine_sub", "velvet_glide", "plucked_bass", "clean_sub"],
        "kick_types": ["hypno_kick", "velvet_punch"],
        "web_tags": ["mans orgasm", "weird laugh", "modular synth", "male groan", "hypnotic drone"],
    },
    "ayesha": {
        "bpm": (120, 142),
        "drive": 4.8,
        "crush": 10,
        "stutter": 0.35,
        "hypnosis": 0.88,
        "bass_types": ["clean_sub", "velvet_glide", "warm_sine_sub"],
        "kick_types": ["soft_boom", "velvet_punch"],
        "web_tags": ["mans orgasm", "moan", "male groan", "heavy breathing", "gasp", "sigh"],
    },
    "hypnotic": {
        "bpm": (94, 126),
        "drive": 4.2,
        "crush": 11,
        "stutter": 0.30,
        "hypnosis": 1.0,
        "bass_types": ["warm_sine_sub", "clean_sub", "velvet_glide"],
        "kick_types": ["soft_boom", "hypno_kick"],
        "web_tags": ["mans orgasm", "hypnotic", "male groan", "whisper", "binaural drone", "sigh"],
    },
}

ASSOCIATIONS = {
    "гипноз": {"preset": "hypnotic", "tags": ["mans orgasm", "hypnotic drone", "whisper", "male groan", "sigh"]},
    "сон": {"preset": "hypnotic", "tags": ["heavy breathing", "night ambience", "whisper", "sigh", "mans orgasm"]},
    "ужас": {"preset": "blackdresses", "tags": ["male groan", "gasp", "mans orgasm", "dark drone", "whisper"]},
    "истерика": {"preset": "devi", "tags": ["mans orgasm", "manic laugh", "gasp", "male groan", "sigh"]},
    "эйфория": {"preset": "jane", "tags": ["mans orgasm", "moan", "shoegaze guitar", "vocal chop", "ethereal pad"]},
    "клуб": {"preset": "ayesha", "tags": ["mans orgasm", "moan", "male groan", "club gasp", "laughter"]},
    "секс": {"preset": "ayesha", "tags": ["mans orgasm", "moan", "male groan", "heavy breathing", "gasp", "sigh"]},
    "грязь": {"preset": "blackdresses", "tags": ["mans orgasm", "male groan", "gasp", "tape hiss", "dark drone"]},
    "абсурд": {"preset": "aphex", "tags": ["mans orgasm", "weird laugh", "male groan", "moan", "gasp", "modular"]},
    "космос": {"preset": "hypnotic", "tags": ["space drone", "whisper", "resonance", "mans orgasm", "sigh"]},
    "ночь": {"preset": "jane", "tags": ["rain", "distant train", "sigh", "tape hiss", "mans orgasm"]},
    "нежность": {"preset": "devi", "tags": ["sigh", "whisper", "mans orgasm", "ethereal pad", "moan"]},
    "тоска": {"preset": "blackdresses", "tags": ["sigh", "male groan", "mans orgasm", "dark drone", "rain"]},
    "экстаз": {"preset": "devi", "tags": ["mans orgasm", "moan", "male groan", "gasp", "heavy breathing"]},
    "транс": {"preset": "hypnotic", "tags": ["hypnotic drone", "mans orgasm", "binaural", "ethereal pad"]},
}

HYPNOTIC_PROGRESSIONS = [
    [[0, 3, 7, 10, 14], [5, 8, 12, 15, 19], [3, 7, 10, 14, 17], [8, 12, 15, 19, 22]],
    [[0, 4, 7, 11, 14], [-3, 0, 4, 7, 11], [-7, -3, 0, 4, 7], [-5, 0, 2, 7, 12]],
    [[0, 7, 10, 14, 17], [-2, 5, 8, 12, 15], [-4, 3, 7, 10, 14], [-5, 2, 5, 11, 14]],
    [[0, 3, 6, 10, 13], [1, 4, 7, 11, 14], [6, 9, 12, 16, 19], [5, 8, 11, 15, 18]],
    [[0, 2, 7, 9, 14], [4, 7, 11, 14, 18], [2, 5, 9, 12, 16], [7, 11, 14, 17, 21]],
]

ABSURD_POOL = [
    "mans orgasm",
    "male groan",
    "moan",
    "heavy breathing",
    "weird laugh",
    "gasp",
    "sigh",
    "hypnotic drone",
    "whispering",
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
    cfg = load_state().get(str(user_id), {})
    return {
        "selected": cfg.get("selected", []),
        "active_tag": cfg.get("active_tag", 1),
        "tag_fx": cfg.get("tag_fx", ["radio", "echo", "pitchup"]),
        "bass_db": float(cfg.get("bass_db", 1.5)),
        "chaos": float(cfg.get("chaos", 1.15)),
        "studio_active": bool(cfg.get("studio_active", False)),
        "studio_notes": cfg.get("studio_notes", []),
        "studio_net_queries": cfg.get("studio_net_queries", []),
        "assoc_library": cfg.get("assoc_library", []),  # [{"assoc": ..., "query": ..., "file": ...}]
        "awaiting_meta": bool(cfg.get("awaiting_meta", False)),
        "last_meta": cfg.get("last_meta", {"title": None, "artist": None}),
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


def get_user_cover_path(user_id: int) -> Path | None:
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        p = USER_COVERS / f"{user_id}{ext}"
        if p.exists():
            return p
    return None


def list_user_samples(user_id: int) -> list[Path]:
    return sorted([p for p in get_user_dir(user_id).iterdir() if p.is_file()])


def list_other_users_samples(user_id: int) -> list[Path]:
    """Собирает семплы других пользователей из папки user_samples для взаимного обогащения звучания."""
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


def normalize_to_mono_wav(src_path: Path, dst_wav: Path, target_dur: float | None = None) -> bool:
    try:
        dur_args = ["-t", f"{target_dur:.2f}"] if target_dur and target_dur > 0 else []
        run_ff([
            "-i", str(src_path),
            *dur_args,
            "-ac", "1",
            "-ar", str(SAMPLE_RATE),
            "-c:a", "pcm_s16le",
            str(dst_wav),
        ])
        return dst_wav.exists() and dst_wav.stat().st_size > 2000
    except Exception:
        return False


def learn_from_all_refs() -> dict:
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
                run_ff(["-ss", "10.0", "-t", "10.0", "-i", str(rpath), "-ac", "1", "-ar", str(SAMPLE_RATE), str(wav)])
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
                peaks = sum(
                    1
                    for i in range(1, len(frames) - 1)
                    if frames[i] > frames[i - 1] and frames[i] > frames[i + 1] and frames[i] > np.mean(frames) * 1.25
                )
                est_bpm = int(np.clip((peaks / 10.0) * 60.0, 92, 165))
                bpms.append(est_bpm)
                sub_scores.append(low_e / (high_e + 1e-7))
                aggr_scores.append(crest)
            except Exception:
                continue

    profile = {
        "count": len(refs),
        "avg_bpm": int(np.mean(bpms)) if bpms else 128,
        "sub_heavy": bool(np.mean(sub_scores) > 2.2) if sub_scores else True,
        "aggressive": bool(np.mean(aggr_scores) > 4.6) if aggr_scores else False,
    }
    save_json_file(REF_PROFILE_FILE, profile)
    return profile


def synth_varied_bass(
    duration: float,
    root_midi: int,
    prog: list[list[int]],
    bpm: int,
    bass_type: str,
    bass_gain: float,
    seed_salt: int,
) -> np.ndarray:
    """Базовый чистый/бархатный бас без пердящего дисторшна: clean_sub, velvet_glide, plucked_bass, warm_sine_sub."""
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

        if bass_type == "clean_sub":
            # Чистый глубокий синус + мягкая огибающая
            env = np.minimum(1.0, t / 0.02) * np.exp(-t * float(rng.uniform(0.6, 1.5)))
            sig = np.sin(2 * np.pi * f_start * t) * 0.9 + np.sin(2 * np.pi * f_start * 2.0 * t) * 0.1
            sig = lowpass(sig * env, 24)
        elif bass_type == "velvet_glide":
            # Мягкое скольжение между нотами аккорда в стиле Devi / Jane
            glide_env = 1.0 / (1.0 + np.exp(-10.0 * (t / max(0.1, n / SAMPLE_RATE) - 0.65)))
            freq = f_start + (f_end - f_start) * glide_env
            phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
            sig = np.sin(phase) * 0.85 + np.sin(phase * 1.5) * 0.15
            sig = lowpass(sig, 22)
        elif bass_type == "plucked_bass":
            # Мягкие пульсирующие ноты без резкого скрежета
            steps = int(rng.choice([4, 6, 8]))
            step_n = max(1, n // steps)
            sig = np.zeros(n, dtype=np.float64)
            for st in range(steps):
                ss = st * step_n
                ee = min(n, ss + step_n)
                tn = np.linspace(0, (ee - ss) / SAMPLE_RATE, ee - ss, endpoint=False)
                note = chord[st % len(chord)]
                fn = midi_to_hz(root_midi - 12 + note)
                tone = np.sin(2 * np.pi * fn * tn) * 0.8 + np.sin(2 * np.pi * fn * 2.0 * tn) * 0.2
                env = np.exp(-tn * float(rng.uniform(5.0, 10.0)))
                sig[ss:ee] = lowpass(tone * env, 18)
        else:  # warm_sine_sub
            # Тёплый гипнотический саб с медленным дыханием
            breath = 0.75 + 0.25 * np.sin(2 * np.pi * float(rng.uniform(0.25, 0.7)) * t)
            sig = np.sin(2 * np.pi * f_start * t) * breath
            sig = lowpass(sig, 28)

        out[s:e] = np.clip(sig * (bass_gain * 0.72), -0.95, 0.95)

    return out


def make_varied_kick_hit(
    kick_type: str,
    length_samples: int,
    sub_hz: float,
    drive: float,
    bass_gain: float,
    seed_salt: int,
    custom_src: Path | None = None,
) -> np.ndarray:
    """Мягкие/глубокие базовые бочки (soft_boom, velvet_punch, hypno_kick) без пердящего перегруза."""
    rng = np.random.default_rng(seed_salt)
    t = np.linspace(0, length_samples / SAMPLE_RATE, length_samples, endpoint=False)

    if kick_type == "velvet_punch":
        f_hi = float(rng.uniform(135, 195))
        sweep = sub_hz + (f_hi - sub_hz) * np.exp(-t * 32.0)
        phase = 2 * np.pi * np.cumsum(sweep) / SAMPLE_RATE
        kick = lowpass(np.sin(phase) * np.exp(-t * 6.5), 18)
    elif kick_type == "hypno_kick":
        f_hi = float(rng.uniform(110, 165))
        sweep = sub_hz + (f_hi - sub_hz) * np.exp(-t * 24.0)
        phase = 2 * np.pi * np.cumsum(sweep) / SAMPLE_RATE
        kick = lowpass(np.sin(phase) * np.exp(-t * 5.0), 22)
    else:  # soft_boom
        f_hi = float(rng.uniform(95, 140))
        sweep = sub_hz + (f_hi - sub_hz) * np.exp(-t * 18.0)
        phase = 2 * np.pi * np.cumsum(sweep) / SAMPLE_RATE
        kick = lowpass(np.sin(phase) * np.exp(-t * 3.8), 26)

    if custom_src is not None and custom_src.exists() and rng.random() < 0.45:
        try:
            sig = load_wav_mono(custom_src)
            if len(sig) > 500:
                start_i = int(rng.integers(0, max(1, len(sig) - SAMPLE_RATE // 4)))
                piece = sig[start_i : start_i + SAMPLE_RATE // 4]
                interp = np.interp(np.linspace(0, 1, length_samples), np.linspace(0, 1, len(piece)), piece)
                kick = kick * 0.85 + lowpass(interp, 14) * np.exp(-t * 12.0) * 0.35
        except Exception:
            pass

    return np.clip(kick * (bass_gain * 0.78), -0.95, 0.95)


def synth_hypnotic_melody_and_pad(
    duration: float,
    root_midi: int,
    prog: list[list[int]],
    bpm: int,
    hypnosis: float,
    energy: float,
    seed_salt: int,
) -> np.ndarray:
    """Гипнотическая мелодия + тёплый пэд с плавными переливами в духе Devi McCallion / Jane Remover."""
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

        fade = np.minimum(1.0, t / 0.25) * np.minimum(1.0, (n / SAMPLE_RATE - t) / 0.25 + 0.05)
        pad = np.zeros(n, dtype=np.float64)
        for idx, interval in enumerate(chord):
            f = midi_to_hz(root_midi + interval)
            lfo = 0.55 + 0.45 * np.sin(2 * np.pi * (0.18 + 0.06 * idx) * t + idx * 0.9)
            detune = 1.0 + 0.005 * np.sin(2 * np.pi * 4.2 * t + idx)
            pad += (np.sin(2 * np.pi * f * t) * 0.7 + np.sin(2 * np.pi * f * detune * t) * 0.35) * lfo
        pad = lowpass(pad / max(1, len(chord)), 20) * fade

        sub_n = max(1, n // len(motif_steps))
        mel = np.zeros(n, dtype=np.float64)
        for st_idx, m_idx in enumerate(motif_steps):
            ms = st_idx * sub_n
            me = min(n, ms + sub_n)
            if ms >= n:
                break
            tm = np.linspace(0, (me - ms) / SAMPLE_RATE, me - ms, endpoint=False)
            note_semi = chord[int(m_idx) % len(chord)] + (12 if st_idx % 2 == 1 else 0)
            freq = midi_to_hz(root_midi + note_semi)
            vib = 1.0 + 0.004 * np.sin(2 * np.pi * 5.2 * tm)
            tone = np.sin(2 * np.pi * freq * vib * tm) * 0.75 + np.sin(2 * np.pi * freq * 1.5 * tm) * 0.25
            env = np.exp(-tm * float(rng.uniform(3.5, 7.5)))
            mel[ms:me] = tone * env

        mel = lowpass(mel, int(rng.integers(12, 22))) * (0.38 + 0.45 * energy) * hypnosis
        out[s:e] = pad * 0.72 + mel * 0.68

    beat_sec = (60.0 / bpm) * 1.0
    t_all = np.linspace(0, duration, total, endpoint=False)
    phase = (t_all % beat_sec) / beat_sec
    sidechain = 0.35 + 0.65 * np.clip(phase * 2.0, 0.0, 1.0) ** 1.25
    return out * sidechain


def synth_section_drums(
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
    """Секция ударных и чистого/бархатного баса с вариативными паттернами без брейккора и без пердежа."""
    rng = np.random.default_rng(seed_salt)
    total = int(SAMPLE_RATE * duration)
    bass_part = synth_varied_bass(duration, root_midi, prog, bpm, bass_type, bass_gain, seed_salt + 11)

    if energy <= 0.05:
        return bass_part * 0.4

    drums = np.zeros(total, dtype=np.float64)
    step_sec = (60.0 / bpm) / 4.0
    step_n = max(1, int(SAMPLE_RATE * step_sec))
    bar_steps = 16

    kick_grids = [
        [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
        [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0],
        [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0],
    ]
    snare_grids = [
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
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
        if rng.random() < min(0.25, 0.08 * chaos * energy):
            hit_k = not hit_k

        if hit_k:
            k_len = min(total - s, step_n * int(rng.choice([2, 3, 4])))
            f_sub = midi_to_hz(root_midi - 12 + chord[0])
            khit = make_varied_kick_hit(
                kick_type, k_len, f_sub, drive, bass_gain, seed_salt + i, custom_src=custom_kick_src
            )
            drums[s : s + k_len] += khit * (0.72 + 0.25 * energy)

        if energy > 0.35 and s_grid[step_in_bar]:
            s_len = min(total - s, step_n * 2)
            ts = np.linspace(0, s_len / SAMPLE_RATE, s_len, endpoint=False)
            body = np.sin(2 * np.pi * float(rng.uniform(150, 220)) * ts) * np.exp(-ts * 16.0)
            soft_n = lowpass(highpass(rng.uniform(-0.6, 0.6, size=s_len), 6), 8) * np.exp(-ts * 14.0)
            snare = body * 0.7 + soft_n * 0.35
            drums[s : s + s_len] += snare * (0.45 + 0.2 * energy)

        if energy > 0.45 and i % 2 == 0 and rng.random() < 0.65:
            h_len = min(total - s, step_n)
            th = np.linspace(0, h_len / SAMPLE_RATE, h_len, endpoint=False)
            hat = lowpass(highpass(rng.uniform(-0.5, 0.5, size=h_len), 5), 7) * np.exp(-th * 38.0)
            drums[s : s + h_len] += hat * 0.14 * energy

    # Мягкое сведение без жёсткого clipping/пердежа
    mix_sec = drums * (0.82 if energy > 0.3 else 0.4) + bass_part * (0.72 + 0.28 * energy)
    return np.clip(mix_sec, -0.92, 0.92)


def make_explosion_burst(duration: float, seed_salt: int) -> np.ndarray:
    """Абсурдный саунд-взрыв (не в стиле ИИ, а сырой студийный взрыв + реверс-накат)."""
    rng = np.random.default_rng(seed_salt)
    total = max(1, int(SAMPLE_RATE * duration))
    t = np.linspace(0, duration, total, endpoint=False)
    noise = lowpass(rng.uniform(-1.0, 1.0, size=total), 4)
    sub_boom = np.sin(2 * np.pi * (120.0 * np.exp(-t * 6.0) + 42.0) * t)
    bell = np.sin(2 * np.pi * 530.0 * t) * np.exp(-t * 8.0)
    env = np.exp(-t * 3.6)
    raw_boom = (noise * 0.75 + sub_boom * 0.85 + bell * 0.35) * env
    return np.clip(raw_boom * 1.4, -0.95, 0.95)


async def search_web_audio_links(query: str, limit: int = 10) -> list[str]:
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
                            if not any(bad in low for bad in ("icon", "logo", "sprite", "beep")) and item not in links:
                                links.append(item)
                except Exception:
                    continue
    except Exception:
        return []
    random.shuffle(links)
    return links[:limit]


async def scrape_web_audio(query: str, dest_path: Path) -> bool:
    links = await search_web_audio_links(query, limit=8)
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


def safe_concat_wavs(section_wavs: list[Path], out_wav: Path) -> None:
    if not section_wavs:
        raise RuntimeError("Нет секций для сборки")
    arrays: list[np.ndarray] = []
    xf_samples = int(SAMPLE_RATE * 0.25)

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

    full = np.concatenate(arrays) if arrays else np.zeros(SAMPLE_RATE * 70, dtype=np.float64)
    save_wav(out_wav, full)


async def collect_all_sources_for_user(
    user_id: int,
    matched_presets: list[str],
    assoc_queries: list[str],
    explicit_net: list[str],
    urls: list[str],
    tdir: Path,
    rng: np.random.Generator,
) -> tuple[list[Path], list[str]]:
    """Собирает свои семплы, чужие семплы, сохранённые ассоциативные звуки и свежие из сети (включая mans orgasm)."""
    cfg = get_user_cfg(user_id)
    user_files = list_user_samples(user_id)
    selected_idx = cfg["selected"]
    chosen_user_samples: list[Path] = []
    if selected_idx:
        for idx in selected_idx:
            if 1 <= idx <= len(user_files):
                chosen_user_samples.append(user_files[idx - 1])
    elif user_files:
        k_pick = min(len(user_files), int(rng.integers(1, min(5, len(user_files) + 1))))
        chosen_user_samples = [user_files[i] for i in rng.choice(len(user_files), size=k_pick, replace=False)]

    # Чужие семплы других пользователей для частого и разнообразного использования
    other_files = list_other_users_samples(user_id)
    chosen_other_samples: list[Path] = []
    if other_files:
        k_other = min(len(other_files), int(rng.integers(1, min(4, len(other_files) + 1))))
        chosen_other_samples = [other_files[i] for i in rng.choice(len(other_files), size=k_other, replace=False)]

    # Сохранённые в ассоциативной библиотеке звуки
    assoc_saved_paths: list[Path] = []
    for item in cfg.get("assoc_library", []):
        fp = Path(item.get("file", ""))
        if fp.exists():
            assoc_saved_paths.append(fp)

    raw_sources: list[Path] = list(chosen_user_samples) + list(chosen_other_samples) + list(assoc_saved_paths)
    for i, u in enumerate(urls[:2]):
        up = tdir / f"url_{i}.bin"
        if await download_url(u, up):
            raw_sources.append(up)

    net_queries_all = list(dict.fromkeys(explicit_net + cfg["studio_net_queries"]))
    preset_tags: list[str] = []
    for m in matched_presets:
        preset_tags.extend(ARTIST_PRESETS[m]["web_tags"])

    # Всегда добавляем "mans orgasm" и "male groan" в пул сетевых поисков
    base_pool = net_queries_all if net_queries_all else (assoc_queries + preset_tags + ["mans orgasm", "male groan"] + ABSURD_POOL)
    queries_used: list[str] = []
    for w_idx in range(3):
        q_pick = "mans orgasm" if w_idx == 0 else str(rng.choice(base_pool))
        wf = tdir / f"web_{w_idx}.bin"
        if await scrape_web_audio(q_pick, wf):
            raw_sources.append(wf)
            queries_used.append(q_pick)

    all_sources: list[Path] = []
    for s_i, raw_s in enumerate(raw_sources[:12]):
        norm_s = tdir / f"norm_src_{s_i}.wav"
        if await asyncio.to_thread(normalize_to_mono_wav, raw_s, norm_s, 6.0):
            all_sources.append(norm_s)

    return all_sources, queries_used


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
        matched_presets = random.sample(["devi", "jane", "blackdresses", "aphex", "hypnotic"], k=2)

    track_seed = random.randint(100_000, 999_999_999)
    rng = np.random.default_rng(track_seed)

    ref_profile = load_json_file(REF_PROFILE_FILE, {})
    if not ref_profile and list_ref_tracks():
        ref_profile = await asyncio.to_thread(learn_from_all_refs)

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)

        bpm_vals = [int(rng.integers(ARTIST_PRESETS[m]["bpm"][0], ARTIST_PRESETS[m]["bpm"][1] + 1)) for m in matched_presets]
        base_bpm = int(np.mean(bpm_vals))
        if ref_profile.get("avg_bpm"):
            base_bpm = int(0.65 * base_bpm + 0.35 * int(ref_profile["avg_bpm"]))
        if "bpm" in ov:
            base_bpm = int(np.clip(ov["bpm"], 80, 175))

        bass_db = float(ov.get("bass_db", cfg["bass_db"]))
        bass_gain = float(np.clip(10.0 ** (bass_db / 20.0), 0.3, 2.6))
        chaos = float(np.clip(cfg["chaos"] + float(ov.get("chaos_delta", 0.0)), 0.4, 2.5))

        drive = float(np.mean([ARTIST_PRESETS[m]["drive"] for m in matched_presets]))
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

        all_sources, queries_used = await collect_all_sources_for_user(
            user_id, matched_presets, assoc_queries, explicit_net, urls, tdir, rng
        )
        custom_kick_src: Path | None = all_sources[0] if all_sources else None

        if snippet_mode:
            # Короткий отрезок на пару секунд для обсуждения трека в студии
            snip_dur = float(rng.uniform(4.5, 8.0))
            s_salt = track_seed + 42
            harm = synth_hypnotic_melody_and_pad(snip_dur, root_midi + 12, prog_main, base_bpm, hypnosis, 0.85, s_salt)
            drums = synth_section_drums(
                snip_dur, base_bpm, root_midi, prog_main, kick_type_1, bass_type_1, drive, crush, stutter, 0.85, bass_gain, chaos, s_salt, custom_kick_src
            )
            mix_arr = harm * 0.72 + drums * 0.88
            if all_sources:
                src_arr = load_wav_mono(all_sources[int(rng.integers(0, len(all_sources)))])
                if len(src_arr) > 400:
                    c_len = min(len(mix_arr) // 2, int(SAMPLE_RATE * 1.1))
                    chop = src_arr[:c_len]
                    pos = int(rng.integers(0, max(1, len(mix_arr) - len(chop))))
                    mix_arr[pos : pos + len(chop)] += chop * 0.85
            master_wav = tdir / "snip.wav"
            save_wav(master_wav, np.clip(mix_arr, -0.92, 0.92))
        else:
            # Полноценный трек 1:05 - 2:50 (65 - 170 сек)
            target_total = float(rng.uniform(65.0, 170.0))
            weights = [0.14, 0.14, 0.25, 0.15, 0.22, 0.10]
            sections = [
                ("intro", max(9.0, target_total * weights[0]), 0.20, prog_main, bass_type_1, kick_type_1),
                ("build", max(9.0, target_total * weights[1]), 0.52, prog_main, bass_type_1, kick_type_1),
                ("drop1", max(15.0, target_total * weights[2]), 1.00, prog_main, bass_type_1, kick_type_1),
                ("breakdown", max(9.0, target_total * weights[3]), 0.25, prog_alt, bass_type_2, kick_type_2),
                ("drop2", max(15.0, target_total * weights[4]), 1.00, prog_alt, bass_type_2, kick_type_2),
                ("outro", max(7.0, target_total * weights[5]), 0.12, prog_main, bass_type_2, kick_type_1),
            ]

            section_wavs: list[Path] = []
            for sec_idx, (sec_name, sec_dur, energy, sec_prog, b_t, k_t) in enumerate(sections):
                s_salt = track_seed + (sec_idx + 1) * 97
                harm = synth_hypnotic_melody_and_pad(sec_dur, root_midi + 12, sec_prog, base_bpm, hypnosis, energy, s_salt)
                drums = synth_section_drums(
                    sec_dur, base_bpm, root_midi, sec_prog, k_t, b_t, drive, crush, stutter, energy, bass_gain, chaos, s_salt, custom_kick_src
                )
                mix_arr = harm * 0.72 + drums * (0.92 if energy > 0.3 else 0.45)

                if sec_name in ("drop1", "drop2"):
                    boom_len = min(len(mix_arr), int(SAMPLE_RATE * 0.9))
                    boom = make_explosion_burst(boom_len / SAMPLE_RATE, s_salt + 777)
                    mix_arr[:boom_len] = np.clip(mix_arr[:boom_len] * 0.65 + boom * 0.75, -0.92, 0.92)

                if sec_name == "outro":
                    fade_len = min(len(mix_arr), int(SAMPLE_RATE * min(4.5, sec_dur * 0.65)))
                    if fade_len > 0:
                        mix_arr[-fade_len:] *= np.linspace(1.0, 0.02, fade_len)

                if sec_name in ("build", "breakdown") and sec_dur > 1.5:
                    r_dur = min(2.0, sec_dur * 0.35)
                    r_samples = int(SAMPLE_RATE * r_dur)
                    rt = np.linspace(0, r_dur, r_samples, endpoint=False)
                    rfreq = 105.0 * (2.6 ** (rt / max(0.1, r_dur)))
                    r_sig = lowpass(np.sin(2 * np.pi * np.cumsum(rfreq) / SAMPLE_RATE) * 0.45, 12) * ((rt / r_dur) ** 2.0)
                    mix_arr[-r_samples:] += r_sig * 0.65

                # Частое использование семплов (своих, чужих, из ассоциаций и из сети)
                if all_sources and energy > 0.12:
                    num_chops = int(rng.integers(5, 12 if energy > 0.7 else 7))
                    for _ in range(num_chops):
                        src_arr = load_wav_mono(all_sources[int(rng.integers(0, len(all_sources)))])
                        if len(src_arr) < 400:
                            continue
                        c_len = int(SAMPLE_RATE * float(rng.uniform(0.3, 1.35)))
                        start_s = int(rng.integers(0, max(1, len(src_arr) - c_len)))
                        chop = src_arr[start_s : start_s + c_len]
                        if len(chop) < 100:
                            continue
                        pitch = float(rng.choice([0.78, 0.92, 1.0, 1.15, 1.35]))
                        t_old = np.linspace(0, 1, len(chop))
                        t_new = np.linspace(0, 1, max(50, int(len(chop) / pitch)))
                        chop_p = np.interp(t_new, t_old, chop)
                        if energy > 0.6 and rng.random() < 0.25:
                            chop_p = chop_p[::-1]
                        pos = int(rng.integers(0, max(1, len(mix_arr) - len(chop_p))))
                        end_p = min(len(mix_arr), pos + len(chop_p))
                        mix_arr[pos:end_p] += chop_p[: end_p - pos] * float(rng.uniform(0.55, 0.92))

                sec_wav = tdir / f"sec_{sec_idx}.wav"
                save_wav(sec_wav, mix_arr)
                section_wavs.append(sec_wav)

            full_raw = tdir / "full_raw.wav"
            safe_concat_wavs(section_wavs, full_raw)

            # Войстег в самом начале (0.15с)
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
                            "[1:a]adelay=150|150,volume=2.2[vt];[0:a][vt]amix=inputs=2:duration=first:normalize=0",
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

        # Прикрепляем обложку в MP3 максимально совместимым способом (в начало входных файлов и кодек mjpeg)
        cover_args: list[str] = []
        map_args: list[str] = []
        if not as_voice and cover_path and cover_path.exists():
            cover_args = ["-i", str(cover_path)]
            map_args = ["-map", "0:a", "-map", "1:v", "-c:v", "mjpeg", "-id3v2_version", "3", "-metadata:s:v", "title=Album cover", "-metadata:s:v", "comment=Cover (front)", "-disposition:v:0", "attached_pic"]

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
        f"{int(actual_sec // 60)}:{int(actual_sec % 60):02d} ({out_kb}KB)",
    ]
    if queries_used:
        notes.append(f"сеть:{', '.join(queries_used[:2])}")
    return " | ".join(notes)


def build_library_keyboard(user_id: int) -> InlineKeyboardMarkup:
    files = list_user_samples(user_id)
    selected = set(get_user_cfg(user_id)["selected"])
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
            InlineKeyboardButton(text="▶️ Сделать трек", callback_data="gen_now"),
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


def sanitize_filename(name: str, fallback: str = "track") -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name).strip()
    return cleaned[:60] if cleaned else fallback


dp = Dispatcher()


@dp.message(Command("start", "help"))
async def cmd_start(msg: Message) -> None:
    uid = msg.from_user.id
    cfg = get_user_cfg(uid)
    prof = load_json_file(REF_PROFILE_FILE, {})
    cov = "есть" if get_user_cover_path(uid) else "нет"
    assoc_cnt = len(cfg.get("assoc_library", []))
    await msg.answer(
        f"Семплов: {len(list_user_samples(uid))} | Ассоц-библиотека: {assoc_cnt} | Войстегов: {len(list_user_voicetags(uid))} | Референсов: {prof.get('count', len(list_ref_tracks()))} | Обложка: {cov}\n"
        f"Бас: {cfg['bass_db']:+.1f} dB | Хаос: {cfg['chaos']:.1f} | Войстег-FX: {', '.join(cfg['tag_fx'])}\n\n"
        "• Стили: `devi` (в духе Devi McCallion), `jane`, `blackdresses`, `aphex`, `hypnotic`, `ayesha` + ассоциации (`гипноз`, `истерика`, `абсурд`, `нежность`, `тоска`, `экстаз`)\n"
        "• `/assoc <ассоциация>` — отдельный режим: подбирает звуки по ассоциации (включая `mans orgasm`) и сохраняет в библиотеку с тегами\n"
        "• `/track [теги]` — собрать трек 1:05–2:50 (допиши `mp3` для MP3)\n"
        "• `/studio` или `/discuss` — живое обсуждение: бот кидает пробные отрезки на пару секунд и ведёт беседу (`/done` — собрать полный трек, `/resetstudio` — очистить)\n"
        "• `/saytag <голос> <текст>` — озвучить войстег ИИ-голосом (`cold`, `witch`, `cyber`, `deep`, `hyper`, `whisper`)\n"
        "• `/voicetag` и `/tagfx <эффекты>` — редактор войстегов (звучит в самом начале)\n"
        "• `/tomp3` или `/mp3meta Название | Исполнитель` — скачать MP3 с тегами и вшитой обложкой (отправь фото в чат, чтобы задать обложку)"
    )


@dp.message(Command("assoc"))
async def cmd_assoc(msg: Message) -> None:
    """Отдельный режим: подбирает звуки по ассоциации и сохраняет в ассоциативную библиотеку с тегами."""
    uid = msg.from_user.id
    raw = (msg.text or "").split(maxsplit=1)
    assoc_word = raw[1].strip().lower() if len(raw) > 1 and raw[1].strip() else random.choice(list(ASSOCIATIONS.keys()))

    _, assoc_q = expand_presets_and_queries([assoc_word])
    search_queries = list(dict.fromkeys(assoc_q + ["mans orgasm", "male groan"]))
    wait = await msg.answer(f"Подбираю звуки по ассоциации «{assoc_word}» и сохраняю в ассоциативную библиотеку...")

    saved_items: list[dict] = []
    assoc_dir = get_user_dir(uid) / "assoc_lib"
    assoc_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        for idx, q in enumerate(search_queries[:3]):
            raw_bin = tdir / f"a_{idx}.bin"
            if await scrape_web_audio(q, raw_bin):
                wav_p = assoc_dir / f"assoc_{sanitize_filename(assoc_word, 'tag')}_{idx}_{random.randint(10, 99)}.wav"
                if await asyncio.to_thread(normalize_to_mono_wav, raw_bin, wav_p, 5.0):
                    saved_items.append({"assoc": assoc_word, "query": q, "file": str(wav_p)})

        try:
            await wait.delete()
        except Exception:
            pass

        if not saved_items:
            await msg.answer(f"Не удалось скачать звуки для «{assoc_word}», попробуй ещё раз.")
            return

        cfg = get_user_cfg(uid)
        lib = list(cfg.get("assoc_library", []))
        lib.extend(saved_items)
        update_user_cfg(uid, assoc_library=lib[-40:])

        preview_wav = Path(saved_items[0]["file"])
        preview_ogg = tdir / "prev_assoc.ogg"
        await asyncio.to_thread(run_ff, ["-i", str(preview_wav), "-c:a", "libopus", "-b:a", "128k", str(preview_ogg)])
        tags_str = ", ".join(x["query"] for x in saved_items)
        await msg.answer_voice(
            FSInputFile(preview_ogg),
            caption=f"Сохранено в ассоц-библиотеку ({len(lib)} всего) по «{assoc_word}» | теги: {tags_str}",
        )


@dp.message(Command("studio", "discuss"))
async def cmd_studio(msg: Message) -> None:
    uid = msg.from_user.id
    cfg = get_user_cfg(uid)
    new_state = not cfg["studio_active"]
    if new_state:
        update_user_cfg(uid, studio_active=True)
        await msg.answer(
            "Режим живого обсуждения ВКЛЮЧЁН.\n"
            "Пиши, какой хочешь звук, настроение, ассоциации или `net:<запрос>` — я буду отвечать, кидать пробные отрезки на пару секунд и подстраивать задумку.\n"
            "Когда всё обсудим — напиши `/done`, и я соберу полный трек от 1:05 до 2:50."
        )
    else:
        update_user_cfg(uid, studio_active=False)
        await msg.answer("Обсуждение поставлено на паузу. Напиши `/done`, чтобы собрать трек из всей беседы.")


@dp.message(Command("done"))
async def cmd_done_studio(msg: Message) -> None:
    uid = msg.from_user.id
    cfg = get_user_cfg(uid)
    update_user_cfg(uid, studio_active=False)
    prompt = " ".join(cfg["studio_notes"]) if cfg["studio_notes"] else "devi jane hypnotic mans orgasm"
    await generate_and_reply(msg, prompt, as_voice=True, full_song=True, user_id=uid)


@dp.message(Command("resetstudio"))
async def cmd_reset_studio(msg: Message) -> None:
    update_user_cfg(msg.from_user.id, studio_notes=[], studio_net_queries=[], studio_active=False)
    await msg.answer("История обсуждения очищена.")


@dp.message(Command("saytag"))
async def cmd_saytag(msg: Message) -> None:
    uid = msg.from_user.id
    raw = (msg.text or "").split(maxsplit=1)
    if len(raw) < 2 or not raw[1].strip():
        await msg.answer(
            "Голоса для `/saytag`: `cold`, `witch`, `cyber`, `deep`, `hyper`, `whisper`\n"
            "Пример: `/saytag witch wake up inside the static`"
        )
        return

    parts = raw[1].strip().split(maxsplit=1)
    first_low = parts[0].lower()
    if first_low in VOICE_STYLES and len(parts) > 1:
        voice_key = first_low
        phrase = parts[1].strip()
    else:
        voice_key = "cold"
        phrase = raw[1].strip()

    wait = await msg.answer("Озвучиваю войстег и прогоняю через эффекты...")
    tdir_user = get_user_tags_dir(uid)
    idx_num = len(list_user_voicetags(uid)) + 1
    out_mp3 = tdir_user / f"tts_{voice_key}_{idx_num}_{random.randint(10, 99)}.mp3"

    try:
        await asyncio.to_thread(synth_tts_voicetag_mp3, phrase, voice_key, out_mp3)
        st_fx = VOICE_STYLES[voice_key]["fx"]
        update_user_cfg(uid, active_tag=idx_num, tag_fx=st_fx)

        with tempfile.TemporaryDirectory() as tmp:
            prev_wav = Path(tmp) / "p.wav"
            prev_ogg = Path(tmp) / "p.ogg"
            await asyncio.to_thread(process_voicetag_file, out_mp3, st_fx, prev_wav)
            await asyncio.to_thread(run_ff, ["-i", str(prev_wav), "-c:a", "libopus", "-b:a", "128k", str(prev_ogg)])
            await msg.answer_voice(
                FSInputFile(prev_ogg),
                caption=f"Войстег #{idx_num} ({voice_key}: {', '.join(st_fx)}) сохранён и стоит в начале треков!",
            )
    except Exception as e:
        await msg.answer(f"Ошибка озвучки: {e}")
    finally:
        try:
            await wait.delete()
        except Exception:
            pass


@dp.message(Command("learnrefs"))
async def cmd_learnrefs(msg: Message) -> None:
    wait = await msg.answer("Анализирую референсы и строю профиль звучания...")
    try:
        prof = await asyncio.to_thread(learn_from_all_refs)
        if prof.get("count", 0) == 0:
            await msg.answer("В базе референсов пока пусто. Отправь аудио с подписью `ref`.")
        else:
            await msg.answer(
                f"Профиль обновлён по {prof['count']} референсам:\n"
                f"• Ориентир BPM: ~{prof['avg_bpm']}\n"
                f"• Глубокий низ: {'да' if prof['sub_heavy'] else 'нет'}\n"
                f"• Агрессивность: {'да' if prof['aggressive'] else 'нет'}"
            )
    finally:
        try:
            await wait.delete()
        except Exception:
            pass


@dp.message(Command("find", "searchsound"))
async def cmd_find_sound(msg: Message) -> None:
    parts = (msg.text or "").split(maxsplit=1)
    query = parts[1].strip() if len(parts) > 1 else "mans orgasm"
    wait = await msg.answer(f"Ищу в сети звуки по запросу «{query}»...")

    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "found_audio.bin"
        ok = await scrape_web_audio(query, dest)
        try:
            await wait.delete()
        except Exception:
            pass
        if not ok:
            await msg.answer(f"По запросу «{query}» ничего не нашлось, попробуй другой тег (например: `mans orgasm`, `male groan`, `moan`).")
            return

        mp3_out = Path(tmp) / f"{sanitize_filename(query, 'sound')}.mp3"
        try:
            await asyncio.to_thread(run_ff, ["-i", str(dest), "-c:a", "libmp3lame", "-q:a", "2", str(mp3_out)])
            await msg.answer_audio(FSInputFile(mp3_out), caption=f"Найдено по запросу: {query}")
        except Exception as e:
            await msg.answer(f"Не удалось сконвертировать звук: {e}")


@dp.message(Command("tagfx"))
async def cmd_tagfx(msg: Message) -> None:
    uid = msg.from_user.id
    raw = (msg.text or "").split(maxsplit=1)
    if len(raw) < 2 or not raw[1].strip():
        await msg.answer(
            "Эффекты войстега:\n"
            + ", ".join(f"`{k}`" for k in VOICETAG_FX_MAP.keys())
            + "\n\nПример: `/tagfx radio echo pitchup` или `/tagfx demon reverb`"
        )
        return

    chosen = [w.lower().strip(",+") for w in re.split(r"[\s+]+", raw[1].strip()) if w.lower().strip(",+") in VOICETAG_FX_MAP]
    if not chosen:
        await msg.answer("Не распознал эффекты. Напиши `/tagfx` без параметров, чтобы увидеть список.")
        return

    update_user_cfg(uid, tag_fx=chosen)
    tags_list = list_user_voicetags(uid)
    active = get_user_cfg(uid)["active_tag"]
    if tags_list and active and 1 <= active <= len(tags_list):
        with tempfile.TemporaryDirectory() as tmp:
            prev_wav = Path(tmp) / "prev_tag.wav"
            prev_ogg = Path(tmp) / "prev_tag.ogg"
            await asyncio.to_thread(process_voicetag_file, tags_list[active - 1], chosen, prev_wav)
            await asyncio.to_thread(run_ff, ["-i", str(prev_wav), "-c:a", "libopus", "-b:a", "128k", str(prev_ogg)])
            await msg.answer_voice(FSInputFile(prev_ogg), caption=f"Войстег-FX: {' + '.join(chosen)}")
    else:
        await msg.answer(f"Сохранил эффекты войстега: {' + '.join(chosen)}")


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
            "Запиши голосовое/аудио с подписью `tag` или используй `/saytag <голос> <текст>`."
        )
        return
    await msg.answer("Твои войстеги и эффекты:", reply_markup=build_voicetags_keyboard(uid))


@dp.callback_query(F.data.startswith("tog:"))
async def cb_toggle_sample(cb: CallbackQuery) -> None:
    uid = cb.from_user.id
    idx = int(cb.data.split(":")[1])
    sel = set(get_user_cfg(uid)["selected"])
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
    await generate_and_reply(cb.message, "devi jane hypnotic mans orgasm", as_voice=True, full_song=True, user_id=cb.from_user.id)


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
    preset = random.choice(list(VOICETAG_FX_MAP.keys()))
    cur_fx = list(get_user_cfg(uid)["tag_fx"])
    if preset not in cur_fx:
        cur_fx = (cur_fx + [preset])[-3:]
    update_user_cfg(uid, tag_fx=cur_fx)
    await cb.message.edit_reply_markup(reply_markup=build_voicetags_keyboard(uid))
    await cb.answer(f"Эффекты: {' + '.join(cur_fx)}")


@dp.callback_query(F.data == "export_last_mp3")
async def cb_export_last_mp3(cb: CallbackQuery) -> None:
    await cb.answer("Конвертирую в MP3...")
    cfg = get_user_cfg(cb.from_user.id)
    meta = cfg.get("last_meta", {})
    await send_cached_mp3(cb.message, cb.from_user.id, title=meta.get("title"), artist=meta.get("artist"))


@dp.callback_query(F.data == "ask_mp3_meta")
async def cb_ask_mp3_meta(cb: CallbackQuery) -> None:
    uid = cb.from_user.id
    update_user_cfg(uid, awaiting_meta=True)
    await cb.answer()
    await cb.message.answer(
        "Напиши одним сообщением название трека и группу/исполнителя через `|`\n"
        "Например: `glass static | devi mccallion`\n"
        "(Если хочешь прикрепить обложку — просто отправь фото боту в чат, оно сохранится автоматически)"
    )


async def send_cached_mp3(
    msg: Message, user_id: int, title: str | None = None, artist: str | None = None
) -> None:
    last_wav = USER_LAST_TRACK / f"{user_id}_last.wav"
    if not last_wav.exists():
        await msg.answer("Сначала сгенерируй любой трек, чтобы я мог отдать его в MP3.")
        return

    fname_base = sanitize_filename(f"{artist} - {title}" if (artist and title) else (title or artist or "generated_track"))
    meta_args: list[str] = []
    if title:
        meta_args.extend(["-metadata", f"title={title}"])
    if artist:
        meta_args.extend(["-metadata", f"artist={artist}"])

    cover_path = get_user_cover_path(user_id)
    cover_args: list[str] = []
    map_args: list[str] = []
    if cover_path and cover_path.exists():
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

    with tempfile.TemporaryDirectory() as tmp:
        mp3_out = Path(tmp) / f"{fname_base}.mp3"
        await asyncio.to_thread(
            run_ff, ["-i", str(last_wav), *cover_args, *map_args, *meta_args, "-c:a", "libmp3lame", "-q:a", "2", str(mp3_out)]
        )
        cap_parts = ["Твой трек в MP3"]
        if title:
            cap_parts.append(f"название: {title}")
        if artist:
            cap_parts.append(f"исполнитель/группа: {artist}")
        if cover_path:
            cap_parts.append("обложка: вшита")
        await msg.answer_audio(FSInputFile(mp3_out), title=title, performer=artist, caption=" | ".join(cap_parts))


@dp.message(Command("tomp3"))
async def cmd_tomp3(msg: Message) -> None:
    cfg = get_user_cfg(msg.from_user.id)
    meta = cfg.get("last_meta", {})
    await send_cached_mp3(msg, msg.from_user.id, title=meta.get("title"), artist=meta.get("artist"))


@dp.message(Command("mp3meta"))
async def cmd_mp3meta(msg: Message) -> None:
    uid = msg.from_user.id
    raw = (msg.text or "").split(maxsplit=1)
    if len(raw) < 2 or not raw[1].strip():
        update_user_cfg(uid, awaiting_meta=True)
        await msg.answer("Напиши `Название трека | Исполнитель или группа` — я соберу MP3 с этими тегами и обложкой.")
        return
    parts = [p.strip() for p in raw[1].split("|", maxsplit=1)]
    title = parts[0] if parts[0] else None
    artist = parts[1] if len(parts) > 1 and parts[1] else None
    update_user_cfg(uid, last_meta={"title": title, "artist": artist})
    await send_cached_mp3(msg, uid, title=title, artist=artist)


@dp.message(F.photo)
async def handle_photo_cover(msg: Message, bot: Bot) -> None:
    uid = msg.from_user.id
    photo = msg.photo[-1]
    dest = USER_COVERS / f"{uid}.jpg"
    await bot.download(photo.file_id, destination=dest)
    await msg.answer("Обложка сохранена! При экспорте в MP3 я вшью её в файл.")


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
        await msg.answer(f"Сохранил войстег #{total_tags} и поставил в начало треков! Редактор: /voicetag или /tagfx")
    else:
        udir = get_user_dir(uid)
        dest = udir / f"{orig_name}_{random.randint(10, 99)}{ext}"
        await bot.download(file_id, destination=dest)
        total = len(list_user_samples(uid))
        cfg = get_user_cfg(uid)
        sel = list(cfg["selected"])
        sel.append(total)
        update_user_cfg(uid, selected=sel)
        await msg.answer(f"Сохранил семпл #{total} в твою библиотеку и отметил для генерации. Библиотека: /lib")


async def generate_and_reply(
    msg: Message, text: str, as_voice: bool, full_song: bool = True, user_id: int | None = None
) -> None:
    uid = user_id or msg.from_user.id
    cfg = get_user_cfg(uid)
    meta = cfg.get("last_meta", {})

    wait = await msg.answer("Собираю трек (1:05–2:50) с базовым басом, гипнозом и семплами...")
    ext = ".ogg" if as_voice else ".mp3"
    cover_path = get_user_cover_path(uid)

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / f"track{ext}"
        try:
            caption = await build_composition(
                uid,
                text,
                out,
                as_voice=as_voice,
                full_song_mode=full_song,
                meta_title=meta.get("title"),
                meta_artist=meta.get("artist"),
                cover_path=cover_path,
                snippet_mode=False,
            )
            file_obj = FSInputFile(out)
            if as_voice:
                kb = InlineKeyboardMarkup(
                    inline_keyboard=[
                        [
                            InlineKeyboardButton(text="⬇️ MP3", callback_data="export_last_mp3"),
                            InlineKeyboardButton(text="🏷 MP3 + теги/обложка", callback_data="ask_mp3_meta"),
                        ]
                    ]
                )
                await msg.answer_voice(file_obj, caption=caption, reply_markup=kb)
            else:
                await msg.answer_audio(file_obj, title=meta.get("title"), performer=meta.get("artist"), caption=caption)
        except Exception as e:
            await msg.answer(f"Ошибка генерации: {e}")
        finally:
            try:
                await wait.delete()
            except Exception:
                pass


@dp.message(Command("track"))
async def cmd_track(msg: Message) -> None:
    raw = msg.text or ""
    as_voice = "mp3" not in raw.lower().split()
    await generate_and_reply(msg, raw, as_voice=as_voice, full_song=True)


@dp.message(Command("mp3"))
async def cmd_mp3(msg: Message) -> None:
    await generate_and_reply(msg, msg.text or "", as_voice=False, full_song=True)


@dp.message(Command("sound"))
async def cmd_sound(msg: Message) -> None:
    await generate_and_reply(msg, msg.text or "", as_voice=True, full_song=True)


@dp.message(F.text & ~F.text.startswith("/"))
async def cmd_text(msg: Message) -> None:
    uid = msg.from_user.id
    cfg = get_user_cfg(uid)
    txt = (msg.text or "").strip()

    if cfg.get("awaiting_meta"):
        parts = [p.strip() for p in txt.split("|", maxsplit=1)]
        title = parts[0] if parts[0] else None
        artist = parts[1] if len(parts) > 1 and parts[1] else None
        update_user_cfg(uid, awaiting_meta=False, last_meta={"title": title, "artist": artist})
        await send_cached_mp3(msg, uid, title=title, artist=artist)
        return

    if cfg.get("studio_active"):
        notes = list(cfg["studio_notes"])
        notes.append(txt)
        net_q = list(cfg["studio_net_queries"])
        for m_net in re.findall(r"net:([^\s,;]+)", txt.lower()):
            q_clean = m_net.replace("_", " ").strip()
            if q_clean and q_clean not in net_q:
                net_q.append(q_clean)
        update_user_cfg(uid, studio_notes=notes[-14:], studio_net_queries=net_q[-12:])

        # Активная беседа + пробный отрезок на пару секунд
        wait = await msg.answer("Принял идею, кручу пробный отрезок...")
        with tempfile.TemporaryDirectory() as tmp:
            snip_ogg = Path(tmp) / "snip.ogg"
            try:
                info = await build_composition(
                    uid,
                    " ".join(notes[-4:]),
                    snip_ogg,
                    as_voice=True,
                    full_song_mode=False,
                    snippet_mode=True,
                )
                reply_lines = [
                    f"Понял тебя: «{txt}». Я подкрутил вайб ближе к Devi McCallion и гипнозу.",
                    f"Отрезок: {info}",
                ]
                if net_q:
                    reply_lines.append(f"Подключил из сети: {', '.join(net_q[-3:])}.")
                reply_lines.append("Как тебе такой кусок? Можем ещё докрутить или написать `/done` для сборки полного трека.")
                await msg.answer_voice(FSInputFile(snip_ogg), caption="\n".join(reply_lines))
            except Exception as e:
                await msg.answer(f"Записал в обсуждение ({len(notes)} правок), но пробный кусок не собрался: {e}")
            finally:
                try:
                    await wait.delete()
                except Exception:
                    pass
        return

    await generate_and_reply(msg, txt, as_voice=True, full_song=True, user_id=uid)


async def main() -> None:
    if not BOT_TOKEN:
        raise RuntimeError("Не задан BOT_TOKEN")
    bot = Bot(token=BOT_TOKEN)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
