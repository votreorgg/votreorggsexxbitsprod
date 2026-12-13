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

ARTIST_PRESETS = {
    "devi": {
        "bpm": (116, 146),
        "drive": 8.0,
        "crush": 7,
        "stutter": 0.55,
        "hypnosis": 0.9,
        "bass_types": ["fm_growl", "sub_glide", "doom_sub"],
        "kick_types": ["idm_punch", "doom_sub"],
        "web_tags": ["male groan", "industrial noise", "scream", "weird laugh", "hypnotic drone"],
    },
    "jane": {
        "bpm": (128, 162),
        "drive": 7.6,
        "crush": 7,
        "stutter": 0.60,
        "hypnosis": 0.95,
        "bass_types": ["sub_glide", "acid_pulse", "fm_growl"],
        "kick_types": ["idm_punch", "sub_glide"],
        "web_tags": ["shoegaze", "vocal chop", "moan", "tape hiss", "bitcrush"],
    },
    "blackdresses": {
        "bpm": (104, 134),
        "drive": 9.2,
        "crush": 6,
        "stutter": 0.45,
        "hypnosis": 0.92,
        "bass_types": ["doom_sub", "fm_growl"],
        "kick_types": ["doom_sub", "idm_punch"],
        "web_tags": ["scream", "metal clang", "dark drone", "gasp", "groan"],
    },
    "aphex": {
        "bpm": (124, 168),
        "drive": 7.2,
        "crush": 8,
        "stutter": 0.78,
        "hypnosis": 0.98,
        "bass_types": ["acid_pulse", "sub_glide", "fm_growl"],
        "kick_types": ["idm_punch", "acid_pulse"],
        "web_tags": ["modular synth", "weird laugh", "hypnotic drone", "metallic click", "groan"],
    },
    "ayesha": {
        "bpm": (120, 140),
        "drive": 6.5,
        "crush": 8,
        "stutter": 0.42,
        "hypnosis": 0.80,
        "bass_types": ["sub_glide", "acid_pulse"],
        "kick_types": ["doom_sub", "idm_punch"],
        "web_tags": ["moan", "male groan", "heavy breathing", "gasp", "laughter"],
    },
    "hypnotic": {
        "bpm": (86, 118),
        "drive": 4.8,
        "crush": 10,
        "stutter": 0.30,
        "hypnosis": 1.0,
        "bass_types": ["sub_glide", "doom_sub", "acid_pulse"],
        "kick_types": ["doom_sub"],
        "web_tags": ["hypnotic", "male groan", "whisper", "binaural drone", "sigh"],
    },
}

ASSOCIATIONS = {
    "гипноз": {"preset": "hypnotic", "tags": ["hypnotic drone", "whisper", "throat singing", "deep sigh"]},
    "сон": {"preset": "hypnotic", "tags": ["heavy breathing", "night ambience", "whisper", "binaural"]},
    "ужас": {"preset": "blackdresses", "tags": ["scream", "gasp", "metal scrape", "groan"]},
    "истерика": {"preset": "devi", "tags": ["manic laugh", "scream", "crying", "glitch noise"]},
    "эйфория": {"preset": "jane", "tags": ["shoegaze guitar", "vocal chop", "moan", "ethereal pad"]},
    "клуб": {"preset": "ayesha", "tags": ["moan", "groan", "club gasp", "sub drop", "laughter"]},
    "секс": {"preset": "ayesha", "tags": ["moan", "groan", "heavy breathing", "gasp", "sigh"]},
    "грязь": {"preset": "blackdresses", "tags": ["distortion", "industrial clang", "groan", "static"]},
    "абсурд": {"preset": "aphex", "tags": ["weird laugh", "male groan", "moan", "scream", "modular"]},
    "космос": {"preset": "hypnotic", "tags": ["space drone", "radio static", "whisper", "resonance"]},
    "ночь": {"preset": "jane", "tags": ["rain", "distant train", "sigh", "tape hiss"]},
}

# Гипнотические аккордовые прогрессии с плавным переходом
HYPNOTIC_PROGRESSIONS = [
    [[0, 3, 7, 10, 14], [5, 8, 12, 15, 19], [3, 7, 10, 14, 17], [8, 12, 15, 19, 22]],
    [[0, 4, 7, 11, 14], [-3, 0, 4, 7, 11], [-7, -3, 0, 4, 7], [-5, 0, 2, 7, 12]],
    [[0, 7, 10, 14, 17], [-2, 5, 8, 12, 15], [-4, 3, 7, 10, 14], [-5, 2, 5, 11, 14]],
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
    "modular synth",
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
        "bass_db": float(cfg.get("bass_db", 2.0)),
        "chaos": float(cfg.get("chaos", 1.1)),
        "studio_active": bool(cfg.get("studio_active", False)),
        "studio_notes": cfg.get("studio_notes", []),
        "studio_net_queries": cfg.get("studio_net_queries", []),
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
    """Анализирует библиотеку референсов и сохраняет стиль/темп/плотность для генерации ПОДОБНОГО."""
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
                est_bpm = int(np.clip((peaks / 10.0) * 60.0, 92, 172))
                bpms.append(est_bpm)
                sub_scores.append(low_e / (high_e + 1e-7))
                aggr_scores.append(crest)
            except Exception:
                continue

    profile = {
        "count": len(refs),
        "avg_bpm": int(np.mean(bpms)) if bpms else 134,
        "sub_heavy": bool(np.mean(sub_scores) > 2.2) if sub_scores else True,
        "aggressive": bool(np.mean(aggr_scores) > 4.6) if aggr_scores else True,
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
    """Генерирует РАЗНЫЕ типы баса (sub_glide, fm_growl, acid_pulse, doom_sub) без однообразия."""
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

        f_start = midi_to_hz(root_midi - 24 + chord[0])
        f_end = midi_to_hz(root_midi - 24 + next_chord[0])

        if bass_type == "sub_glide":
            # Гипнотический плавный глайд между басовыми нотами + мягкий саб-обертон
            glide_env = 1.0 / (1.0 + np.exp(-12.0 * (t / max(0.1, n / SAMPLE_RATE) - 0.72)))
            freq = f_start + (f_end - f_start) * glide_env
            phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
            sig = np.sin(phase) * 0.8 + np.tanh(np.sin(phase) * 2.2) * 0.25
            sig = lowpass(sig, int(rng.integers(14, 28)))

        elif bass_type == "fm_growl":
            # Рычащий FM-бас в стиле Devi McCallion / Black Dresses с модуляцией индекса
            mod_ratio = float(rng.choice([1.0, 2.0, 0.5, 3.0]))
            mod_depth = float(rng.uniform(2.5, 6.5)) * (0.4 + 0.6 * np.sin(2 * np.pi * float(rng.uniform(0.4, 1.4)) * t))
            mod = np.sin(2 * np.pi * f_start * mod_ratio * t) * mod_depth
            carrier = np.sin(2 * np.pi * f_start * t + mod)
            sig = np.tanh(carrier * 2.6)
            sig = lowpass(highpass(sig, 2), int(rng.integers(10, 20)))

        elif bass_type == "acid_pulse":
            # Пульсирующий гипнотический кислотный бас на 8-х/16-х с движением фильтра
            steps = 8
            step_n = max(1, n // steps)
            sig = np.zeros(n, dtype=np.float64)
            for st in range(steps):
                ss = st * step_n
                ee = min(n, ss + step_n)
                tn = np.linspace(0, (ee - ss) / SAMPLE_RATE, ee - ss, endpoint=False)
                note = chord[st % len(chord)]
                fn = midi_to_hz(root_midi - 24 + note)
                saw = 2.0 * (tn * fn - np.floor(0.5 + tn * fn))
                env = np.exp(-tn * float(rng.uniform(6.0, 14.0)))
                win_lp = max(4, int(24 - 16 * (st / max(1, steps - 1))))
                sig[ss:ee] = lowpass(saw * env, win_lp)
            sig = np.tanh(sig * 2.2)

        else:  # doom_sub
            # Сверх-плотный медленный саб-бас с долгим затуханием
            decay_rate = float(rng.uniform(1.1, 2.4))
            sub = np.sin(2 * np.pi * f_start * t) * np.exp(-t * decay_rate)
            sig = np.tanh(sub * 2.4)
            sig = lowpass(sig, int(rng.integers(20, 36)))

        out[s:e] = sig * bass_gain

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
    """Создаёт РАЗНЫЕ виды бочек (idm_punch, doom_sub, acid_pulse, sub_glide) + опционально из семпла."""
    rng = np.random.default_rng(seed_salt)
    t = np.linspace(0, length_samples / SAMPLE_RATE, length_samples, endpoint=False)

    if kick_type == "idm_punch":
        f_hi = float(rng.uniform(170, 260))
        sweep = sub_hz + (f_hi - sub_hz) * np.exp(-t * float(rng.uniform(35, 55)))
        phase = 2 * np.pi * np.cumsum(sweep) / SAMPLE_RATE
        body = np.tanh(np.sin(phase) * (drive * 0.7)) * np.exp(-t * float(rng.uniform(6.5, 11.0)))
        click = highpass(rng.uniform(-1, 1, size=length_samples), 4) * np.exp(-t * 85.0) * 0.25
        kick = body + click
    elif kick_type == "acid_pulse":
        f_hi = float(rng.uniform(120, 190))
        sweep = sub_hz + (f_hi - sub_hz) * np.exp(-t * 28.0)
        phase = 2 * np.pi * np.cumsum(sweep) / SAMPLE_RATE
        kick = lowpass(np.tanh(np.sin(phase) * (drive * 0.85)) * np.exp(-t * 5.2), 14)
    else:  # doom_sub
        f_hi = float(rng.uniform(100, 145))
        sweep = sub_hz + (f_hi - sub_hz) * np.exp(-t * 19.0)
        phase = 2 * np.pi * np.cumsum(sweep) / SAMPLE_RATE
        kick = lowpass(np.tanh(np.sin(phase) * (drive * 0.78)) * np.exp(-t * 2.8), 22)

    if custom_src is not None and custom_src.exists() and rng.random() < 0.45:
        try:
            sig = load_wav_mono(custom_src)
            if len(sig) > 500:
                start_i = int(rng.integers(0, max(1, len(sig) - SAMPLE_RATE // 4)))
                piece = sig[start_i : start_i + SAMPLE_RATE // 4]
                interp = np.interp(np.linspace(0, 1, length_samples), np.linspace(0, 1, len(piece)), piece)
                kick = kick * 0.82 + lowpass(interp, 10) * np.exp(-t * 14.0) * 0.45
        except Exception:
            pass

    return np.tanh(kick * bass_gain)


def synth_hypnotic_melody_and_pad(
    duration: float,
    root_midi: int,
    prog: list[list[int]],
    bpm: int,
    hypnosis: float,
    energy: float,
    seed_salt: int,
) -> np.ndarray:
    """Гипнотическая мелодия (повторяющийся паттерн с микро-модуляцией) + тёплый пэд."""
    rng = np.random.default_rng(seed_salt)
    total = int(SAMPLE_RATE * duration)
    out = np.zeros(total, dtype=np.float64)
    bar_sec = (60.0 / bpm) * 4.0
    bar_samples = max(1, int(SAMPLE_RATE * bar_sec))

    # Фиксированный на трек гипнотический мотив (индексы нот в аккорде + огибающая)
    motif_steps = [0, 2, 1, 3, 2, 4, 1, 2]
    num_bars = int(np.ceil(duration / bar_sec))

    for b in range(num_bars):
        s = b * bar_samples
        if s >= total:
            break
        e = min(total, s + bar_samples)
        n = e - s
        t = np.linspace(0, n / SAMPLE_RATE, n, endpoint=False)
        chord = prog[b % len(prog)]

        # Тёплый гипнотический пэд
        fade = np.minimum(1.0, t / 0.25) * np.minimum(1.0, (n / SAMPLE_RATE - t) / 0.25 + 0.05)
        pad = np.zeros(n, dtype=np.float64)
        for idx, interval in enumerate(chord):
            f = midi_to_hz(root_midi + interval - 12)
            lfo = 0.6 + 0.4 * np.sin(2 * np.pi * (0.14 + 0.04 * idx) * t + idx)
            pad += (np.sin(2 * np.pi * f * t) * 0.75 + np.sin(2 * np.pi * f * 1.004 * t) * 0.25) * lfo
        pad = lowpass(pad / max(1, len(chord)), 22) * fade

        # Гипнотическая остинато-мелодия (незвонкая, с плавным спадом)
        sub_n = max(1, n // len(motif_steps))
        mel = np.zeros(n, dtype=np.float64)
        for st_idx, m_idx in enumerate(motif_steps):
            ms = st_idx * sub_n
            me = min(n, ms + sub_n)
            if ms >= n:
                break
            tm = np.linspace(0, (me - ms) / SAMPLE_RATE, me - ms, endpoint=False)
            note_semi = chord[m_idx % len(chord)] + (12 if st_idx % 3 == 0 else 0)
            freq = midi_to_hz(root_midi + note_semi)
            # Медленный гипнотический пульс
            vib = 1.0 + 0.003 * np.sin(2 * np.pi * 4.5 * tm)
            tone = np.sin(2 * np.pi * freq * vib * tm) * 0.7 + np.sin(2 * np.pi * freq * 0.5 * tm) * 0.3
            env = np.exp(-tm * float(rng.uniform(3.2, 6.5)))
            mel[ms:me] = tone * env

        mel = lowpass(mel, int(rng.integers(12, 24))) * (0.35 + 0.45 * energy) * hypnosis
        out[s:e] = pad * 0.7 + mel * 0.65

    beat_sec = (60.0 / bpm) * 2.0
    t_all = np.linspace(0, duration, total, endpoint=False)
    phase = (t_all % beat_sec) / beat_sec
    sidechain = 0.35 + 0.65 * np.clip(phase * 2.0, 0.0, 1.0) ** 1.4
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
    """Секция ударных + баса с вариативностью паттернов, Aphex-сбивками и перегрузом."""
    rng = np.random.default_rng(seed_salt)
    total = int(SAMPLE_RATE * duration)
    bass_part = synth_varied_bass(duration, root_midi, prog, bpm, bass_type, bass_gain, seed_salt + 11)

    if energy <= 0.05:
        return bass_part * 0.35

    drums = np.zeros(total, dtype=np.float64)
    step_sec = (60.0 / bpm) / 4.0
    step_n = max(1, int(SAMPLE_RATE * step_sec))
    bar_steps = 16

    # Разные сетки бочки и снейра (от медленного кача до Aphex/IDM сбивок)
    kick_grids = [
        [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
        [1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0],
        [1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1],
    ]
    snare_grids = [
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1],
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
        if chaos > 1.2 and rng.random() < min(0.35, 0.09 * chaos * energy):
            hit_k = not hit_k

        if hit_k:
            k_len = min(total - s, step_n * int(rng.choice([2, 3, 4])))
            f_sub = midi_to_hz(root_midi - 24 + chord[0])
            khit = make_varied_kick_hit(
                kick_type, k_len, f_sub, drive, bass_gain, seed_salt + i, custom_src=custom_kick_src
            )
            drums[s : s + k_len] += khit * (0.68 + 0.35 * energy)

        if energy > 0.35 and s_grid[step_in_bar]:
            s_len = min(total - s, step_n * 2)
            ts = np.linspace(0, s_len / SAMPLE_RATE, s_len, endpoint=False)
            body = np.sin(2 * np.pi * float(rng.uniform(140, 220)) * ts) * np.exp(-ts * 15.0)
            crackle = lowpass(highpass(rng.uniform(-1, 1, size=s_len), 5), 3) * np.exp(-ts * 10.0)
            snare = np.tanh((body * 0.65 + crackle * 0.9) * (drive * 0.85))
            drums[s : s + s_len] += snare * (0.58 + 0.28 * energy)

        if energy > 0.5 and i % 2 == 0 and rng.random() < 0.65:
            h_len = min(total - s, step_n)
            th = np.linspace(0, h_len / SAMPLE_RATE, h_len, endpoint=False)
            hat = lowpass(highpass(rng.uniform(-1, 1, size=h_len), 4), 5) * np.exp(-th * 35.0)
            drums[s : s + h_len] += hat * 0.16 * energy

        # Сбивки и глитч-повторы (особенно выраженные в aphex / jane / devi)
        if energy > 0.65 and i > 4 and step_in_bar in (12, 14, 15) and rng.random() < min(0.95, stutter * chaos):
            prev = drums[max(0, s - step_n * 2) : s]
            if len(prev) > 16:
                div = int(rng.choice([2, 3, 4]))
                grain = prev[: max(4, len(prev) // div)]
                if rng.random() < 0.5:
                    grain = grain[::-1]
                fill = np.tile(grain, div + 1)[: min(total - s, step_n)]
                drums[s : s + len(fill)] = np.tanh(fill * 1.3)

    mix_sec = drums * (0.88 if energy > 0.3 else 0.4) + bass_part * (0.55 + 0.45 * energy)
    mix_sec = np.tanh(mix_sec * (drive * (0.35 + 0.22 * energy)))
    levels = max(2, 2 ** crush)
    return np.round(mix_sec * levels) / levels


def make_riser(duration: float, out_wav: Path, seed_salt: int) -> None:
    rng = np.random.default_rng(seed_salt)
    total = int(SAMPLE_RATE * duration)
    t = np.linspace(0, duration, total, endpoint=False)
    freq = 85.0 * (2.6 ** (t / max(0.1, duration)))
    phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    riser = lowpass(np.sin(phase) * 0.5 + rng.uniform(-0.3, 0.3, size=total), 12)
    env = (t / max(0.01, duration)) ** 2.2
    gap_start = int(total * 0.92)
    sig = riser * env
    sig[gap_start:] *= 0.05
    save_wav(out_wav, sig * 0.85)


async def search_web_audio_links(query: str, limit: int = 8) -> list[str]:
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
    """Извлекает стили/ассоциации, net:<запрос> для звуков из сети, прямые ссылки и крутилки."""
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


def crossfade_concat(section_wavs: list[Path], out_wav: Path, xf_dur: float = 0.45) -> None:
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
                lst = tdir / f"lst_{idx}.txt"
                lst.write_text(f"file '{cur.as_posix()}'\nfile '{nxt.as_posix()}'\n", encoding="utf-8")
                run_ff(["-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(merged)])
                cur = merged
        shutil.copy2(cur, out_wav)


async def build_composition(
    user_id: int,
    raw_prompt: str,
    out_path: Path,
    as_voice: bool,
    full_song_mode: bool = False,
    meta_title: str | None = None,
    meta_artist: str | None = None,
    cover_path: Path | None = None,
) -> str:
    cfg = get_user_cfg(user_id)
    combined_text = raw_prompt
    if cfg["studio_notes"]:
        combined_text = combined_text + " " + " ".join(cfg["studio_notes"])

    tags, explicit_net, urls, ov = parse_prompt_directives(combined_text)
    matched_presets, assoc_queries = expand_presets_and_queries(tags)
    if not matched_presets:
        matched_presets = random.sample(["devi", "jane", "blackdresses", "aphex", "hypnotic"], k=2)

    # Уникальный сид на каждый трек, чтобы басы, бочки и мелодии реально менялись, сохраняя стиль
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
            base_bpm = int(np.clip(ov["bpm"], 70, 200))

        bass_db = float(ov.get("bass_db", cfg["bass_db"]))
        bass_gain = float(np.clip(10.0 ** (bass_db / 20.0), 0.25, 3.2))
        chaos = float(np.clip(cfg["chaos"] + float(ov.get("chaos_delta", 0.0)), 0.3, 2.5))

        drive = float(np.mean([ARTIST_PRESETS[m]["drive"] for m in matched_presets]))
        if ref_profile.get("aggressive"):
            drive = min(10.5, drive + 0.7)
        crush = int(np.mean([ARTIST_PRESETS[m]["crush"] for m in matched_presets]))
        stutter = float(np.mean([ARTIST_PRESETS[m]["stutter"] for m in matched_presets]))
        hypnosis = float(np.mean([ARTIST_PRESETS[m]["hypnosis"] for m in matched_presets]))

        # Выбираем РАЗНЫЕ типы баса и бочки для этого трека
        bass_pool: list[str] = []
        kick_pool: list[str] = []
        for m in matched_presets:
            bass_pool.extend(ARTIST_PRESETS[m]["bass_types"])
            kick_pool.extend(ARTIST_PRESETS[m]["kick_types"])

        bass_type_1 = str(rng.choice(bass_pool))
        bass_type_2 = str(rng.choice([b for b in bass_pool if b != bass_type_1] or bass_pool))
        kick_type_1 = str(rng.choice(kick_pool))
        kick_type_2 = str(rng.choice([k for k in kick_pool if k != kick_type_1] or kick_pool))

        root_midi = int(rng.choice([45, 47, 48, 50, 52, 53, 55]))
        prog_main = HYPNOTIC_PROGRESSIONS[int(rng.integers(0, len(HYPNOTIC_PROGRESSIONS)))]
        prog_alt = HYPNOTIC_PROGRESSIONS[int(rng.integers(0, len(HYPNOTIC_PROGRESSIONS)))]

        # Пул семплов: выбранные в /lib + прямые ссылки + звуки из сети (включая net:<запрос> из обсуждения)
        user_files = list_user_samples(user_id)
        selected_idx = cfg["selected"]
        chosen_user_samples: list[Path] = []
        if selected_idx:
            for idx in selected_idx:
                if 1 <= idx <= len(user_files):
                    chosen_user_samples.append(user_files[idx - 1])
        elif user_files:
            k_pick = min(len(user_files), int(rng.integers(1, 4)))
            chosen_user_samples = [user_files[i] for i in rng.choice(len(user_files), size=k_pick, replace=False)]

        web_sources: list[Path] = []
        for i, u in enumerate(urls[:2]):
            up = tdir / f"url_{i}.bin"
            if await download_url(u, up):
                web_sources.append(up)

        net_queries_all = list(dict.fromkeys(explicit_net + cfg["studio_net_queries"]))
        preset_tags: list[str] = []
        for m in matched_presets:
            preset_tags.extend(ARTIST_PRESETS[m]["web_tags"])
        search_pool = net_queries_all if net_queries_all else (assoc_queries if assoc_queries else (preset_tags + ABSURD_POOL))

        queries_used: list[str] = []
        for w_idx in range(2):
            q_pick = str(rng.choice(search_pool))
            wf = tdir / f"web_{w_idx}.bin"
            if await scrape_web_audio(q_pick, wf):
                web_sources.append(wf)
                queries_used.append(q_pick)

        all_sources = chosen_user_samples + web_sources
        custom_kick_src: Path | None = None
        if all_sources:
            try:
                ck = tdir / "kick_src.wav"
                src_k = all_sources[int(rng.integers(0, len(all_sources)))]
                run_ff(["-t", "2.0", "-i", str(src_k), "-ac", "1", "-ar", str(SAMPLE_RATE), str(ck)])
                custom_kick_src = ck
            except Exception:
                custom_kick_src = None

        # Секции композиции: 1:50 - 2:50 для /track или динамичный бит для обычного режима
        if full_song_mode:
            target_total = float(rng.uniform(112.0, 168.0))  # 1:52 - 2:48
            weights = [0.12, 0.12, 0.26, 0.16, 0.24, 0.10]
            sections = [
                ("intro", target_total * weights[0], 0.16, prog_main, bass_type_1, kick_type_1),
                ("build", target_total * weights[1], 0.50, prog_main, bass_type_1, kick_type_1),
                ("drop1", target_total * weights[2], 1.00, prog_main, bass_type_1, kick_type_1),
                ("bridge", target_total * weights[3], 0.24, prog_alt, bass_type_2, kick_type_2),
                ("drop2", target_total * weights[4], 1.00, prog_alt, bass_type_2, kick_type_2),
                ("outro", target_total * weights[5], 0.10, prog_main, bass_type_2, kick_type_1),
            ]
        else:
            short_dur = float(rng.uniform(14.0, 19.0))
            sections = [
                ("intro_mini", short_dur * 0.25, 0.25, prog_main, bass_type_1, kick_type_1),
                ("drop_main", short_dur * 0.75, 1.00, prog_main, bass_type_1, kick_type_1),
            ]

        section_wavs: list[Path] = []
        elapsed = 0.0

        for sec_idx, (sec_name, sec_dur, energy, sec_prog, b_t, k_t) in enumerate(sections):
            s_salt = track_seed + (sec_idx + 1) * 97
            harm = synth_hypnotic_melody_and_pad(sec_dur, root_midi + 12, sec_prog, base_bpm, hypnosis, energy, s_salt)
            drums = synth_section_drums(
                sec_dur, base_bpm, root_midi, sec_prog, k_t, b_t, drive, crush, stutter, energy, bass_gain, chaos, s_salt, custom_kick_src
            )
            sec_raw = tdir / f"sec_{sec_idx}_raw.wav"
            save_wav(sec_raw, harm * 0.75 + drums * (0.9 if energy > 0.3 else 0.42))
            cur_sec_wav = sec_raw

            if sec_name in ("build", "intro_mini") and sec_dur > 1.2:
                try:
                    riser_wav = tdir / f"riser_{sec_idx}.wav"
                    r_dur = min(2.2, sec_dur * 0.45)
                    make_riser(r_dur, riser_wav, s_salt + 500)
                    r_delay = int((sec_dur - r_dur) * 1000)
                    r_out = tdir / f"sec_{sec_idx}_rise.wav"
                    run_ff([
                        "-i", str(cur_sec_wav),
                        "-i", str(riser_wav),
                        "-filter_complex",
                        f"[1:a]adelay={r_delay}|{r_delay},volume=0.82[r];[0:a][r]amix=inputs=2:duration=first:normalize=0",
                        str(r_out),
                    ])
                    cur_sec_wav = r_out
                except Exception:
                    pass

            beat_sec = 60.0 / base_bpm
            num_events = max(1, int((sec_dur / 5.5) * (1 + energy * 2.0 * chaos)))
            for ev in range(min(18, num_events)):
                if not all_sources:
                    break
                src = all_sources[int(rng.integers(0, len(all_sources)))]
                try:
                    chop_w = tdir / f"ev_{sec_idx}_{ev}.wav"
                    mix_w = tdir / f"ev_mix_{sec_idx}_{ev}.wav"
                    c_len = beat_sec * float(rng.choice([0.5, 1.0, 2.0, 3.0]))
                    pitch = float(rng.choice([0.75, 0.89, 1.0, 1.25, 1.5]))
                    rev = ",areverse" if (energy > 0.65 and rng.random() < 0.3 * chaos) else ""

                    run_ff([
                        "-ss", f"{float(rng.uniform(0.0, 1.5)):.2f}",
                        "-t", f"{c_len:.2f}",
                        "-i", str(src),
                        "-af", f"asetrate={int(SAMPLE_RATE * pitch)},aresample={SAMPLE_RATE}{rev},dynaudnorm",
                        str(chop_w),
                    ])

                    pos_beat = int(rng.integers(0, max(1, int(sec_dur / beat_sec) - 1)))
                    delay_ms = int(pos_beat * beat_sec * 1000)
                    run_ff([
                        "-i", str(cur_sec_wav),
                        "-i", str(chop_w),
                        "-filter_complex",
                        f"[1:a]adelay={delay_ms}|{delay_ms},volume={float(rng.uniform(0.8, 1.25)):.2f}[c];"
                        "[0:a][c]amix=inputs=2:duration=first:normalize=0",
                        str(mix_w),
                    ])
                    cur_sec_wav = mix_w
                except Exception:
                    continue

            section_wavs.append(cur_sec_wav)
            elapsed += sec_dur

        full_raw = tdir / "full_raw.wav"
        crossfade_concat(section_wavs, full_raw, xf_dur=0.45)

        # ВОЙСТЕГ В САМОМ НАЧАЛЕ (0.15с) — громко и чётко слышно!
        tags_list = list_user_voicetags(user_id)
        active_tag = cfg["active_tag"]
        if tags_list and active_tag is not None and 1 <= active_tag <= len(tags_list):
            tag_src = tags_list[active_tag - 1]
            tag_wav = tdir / "voicetag_start.wav"
            tagged_full = tdir / "tagged_full.wav"
            try:
                fx_chain = cfg["tag_fx"] or ["radio", "echo", "pitchup"]
                process_voicetag_file(tag_src, fx_chain, tag_wav)
                run_ff([
                    "-i", str(full_raw),
                    "-i", str(tag_wav),
                    "-filter_complex",
                    "[1:a]adelay=150|150,volume=2.1[vt];"
                    "[0:a][vt]sidechaincompress=threshold=0.04:ratio=7:attack=5:release=220[ducked];"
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

        cover_args: list[str] = []
        map_args: list[str] = []
        if not as_voice and cover_path and cover_path.exists():
            cover_args = ["-i", str(cover_path), "-map", "0:a", "-map", "1:v", "-c:v", "mjpeg", "-disposition:v:0", "attached_pic"]

        if as_voice:
            run_ff(["-i", str(master_wav), *meta_args, "-c:a", "libopus", "-b:a", "128k", str(out_path)])
        else:
            run_ff(["-i", str(master_wav), *cover_args, *map_args, *meta_args, "-c:a", "libmp3lame", "-q:a", "2", str(out_path)])

    notes = [
        f"bpm {base_bpm}",
        ", ".join(matched_presets),
        f"бас:{bass_type_1}",
        f"бочка:{kick_type_1}",
        f"{int(elapsed // 60)}:{int(elapsed % 60):02d}",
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
    await msg.answer(
        f"Семплов: {len(list_user_samples(uid))} | Войстегов: {len(list_user_voicetags(uid))} | Референсов: {prof.get('count', len(list_ref_tracks()))} | Обложка: {cov}\n"
        f"Бас: {cfg['bass_db']:+.1f} dB | Хаос: {cfg['chaos']:.1f} | Войстег-FX: {', '.join(cfg['tag_fx'])}\n\n"
        "• Стили: `devi`, `jane`, `blackdresses`, `aphex`, `ayesha`, `hypnotic` + ассоциации (`гипноз`, `истерика`, `абсурд`, `клуб`)\n"
        "• Звук из сети по приписке: `net:male groan`, `net:weird laugh`, `net:modular synth` (в бочки, басы и текстуры)\n"
        "• `/track [теги]` — полноценный минус **1:50–2:50** от интро до аутро с гармоничными переходами и дропами\n"
        "• `/studio` или `/discuss` — обсудить и доработать трек как с нейросетью (`/done` — выйти и собрать)\n"
        "• `/saytag <голос> <текст>` — озвучить войстег ИИ-голосом (`cold`, `witch`, `cyber`, `deep`, `hyper`, `whisper`) и сохранить\n"
        "• `/voicetag` и `/tagfx <эффекты>` — редактор войстегов (звучит громко в самом начале)\n"
        "• `/tomp3` или `/mp3meta Название | Исполнитель` — скачать MP3 (с тегами и обложкой; фото с подписью `cover` ставит обложку)"
    )


@dp.message(Command("studio", "discuss"))
async def cmd_studio(msg: Message) -> None:
    uid = msg.from_user.id
    cfg = get_user_cfg(uid)
    new_state = not cfg["studio_active"]
    if new_state:
        update_user_cfg(uid, studio_active=True)
        await msg.answer(
            "Режим обсуждения/студии ВКЛЮЧЁН.\n"
            "Опиши, что хочешь услышать, какие басы/бочки/мелодии или стили добавить, и используй `net:<запрос>` для подгрузки звуков из интернета (например: `хочу aphex сбивки, гипноз и бочку из net:industrial clang`).\n"
            "Когда закончишь правки — напиши `/done` или `/track` (либо просто отправь команду генерации)."
        )
    else:
        update_user_cfg(uid, studio_active=False)
        await msg.answer("Режим обсуждения выключен. Правки сохранены в контексте следующей генерации.")


@dp.message(Command("done"))
async def cmd_done_studio(msg: Message) -> None:
    uid = msg.from_user.id
    cfg = get_user_cfg(uid)
    update_user_cfg(uid, studio_active=False)
    prompt = " ".join(cfg["studio_notes"]) if cfg["studio_notes"] else "devi jane aphex hypnotic"
    await generate_and_reply(msg, prompt, as_voice=True, full_song=True, user_id=uid)


@dp.message(Command("resetstudio"))
async def cmd_reset_studio(msg: Message) -> None:
    update_user_cfg(msg.from_user.id, studio_notes=[], studio_net_queries=[], studio_active=False)
    await msg.answer("История обсуждения трека очищена.")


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
        await wait.delete()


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
                f"• Динамика/агрессия: {'да' if prof['aggressive'] else 'нет'}"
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
            await msg.answer(f"По запросу «{query}» ничего не нашлось, попробуй другой тег (например: `male groan`, `moan`, `modular synth`).")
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
    await generate_and_reply(cb.message, "devi jane aphex", as_voice=True, full_song=False, user_id=cb.from_user.id)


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
        "Например: `glass static | jane x devi`\n"
        "(Если хочешь прикрепить обложку — просто отправь фото боту в чат, оно сохранится автоматически)"
    )


async def send_cached_mp3(
    msg: Message, user_id: int, title: str | None = None, artist: str | None = None
) -> None:
    last_wav = USER_LAST_TRACK / f"{user_id}_last.wav"
    if not last_wav.exists():
        await msg.answer("Сначала сгенерируй любой бит или трек, чтобы я мог отдать его в MP3.")
        return

    fname_base = sanitize_filename(f"{artist} - {title}" if (artist and title) else (title or artist or "generated_track"))
    meta_args: list[str] = []
    if title:
        meta_args.extend(["-metadata", f"title={title}"])
    if artist:
        meta_args.extend(["-metadata", f"artist={artist}"])

    cover_path = get_user_cover_path(user_id)
    cover_args: list[str] = []
    if cover_path and cover_path.exists():
        cover_args = ["-i", str(cover_path), "-map", "0:a", "-map", "1:v", "-c:v", "mjpeg", "-disposition:v:0", "attached_pic"]

    with tempfile.TemporaryDirectory() as tmp:
        mp3_out = Path(tmp) / f"{fname_base}.mp3"
        await asyncio.to_thread(
            run_ff, ["-i", str(last_wav), *cover_args, *meta_args, "-c:a", "libmp3lame", "-q:a", "2", str(mp3_out)]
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
    msg: Message, text: str, as_voice: bool, full_song: bool = False, user_id: int | None = None
) -> None:
    uid = user_id or msg.from_user.id
    cfg = get_user_cfg(uid)
    meta = cfg.get("last_meta", {})

    wait_text = (
        "Собираю полноценный минус (1:50–2:50) с кроссфейдами, дропами и гипнотической гармонией..."
        if full_song
        else "Генерирую новый трек с войстегом на старте и свежей бас/бочка-партией..."
    )
    wait = await msg.answer(wait_text)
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
        update_user_cfg(uid, studio_notes=notes[-12:], studio_net_queries=net_q[-10:])
        await msg.answer(
            f"Записал в обсуждение трека ({len(notes)} правок). "
            f"Активные сетевые звуки: {', '.join(net_q) if net_q else 'по стилю'}.\n"
            "Можешь продолжить описание или написать `/done` / `/track` для сборки."
        )
        return

    await generate_and_reply(msg, txt, as_voice=True, full_song=False, user_id=uid)


async def main() -> None:
    if not BOT_TOKEN:
        raise RuntimeError("Не задан BOT_TOKEN")
    bot = Bot(token=BOT_TOKEN)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
