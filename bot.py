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
        "bpm": (122, 152),
        "drive": 8.5,
        "crush": 6,
        "stutter": 0.72,
        "hypnosis": 0.94,
        "bass_types": ["fm_growl", "sub_glide", "acid_pulse"],
        "kick_types": ["idm_punch", "acid_pulse"],
        "web_tags": ["male groan", "industrial noise", "scream", "weird laugh", "hypnotic drone"],
    },
    "jane": {
        "bpm": (134, 168),
        "drive": 8.2,
        "crush": 6,
        "stutter": 0.78,
        "hypnosis": 0.96,
        "bass_types": ["sub_glide", "acid_pulse", "fm_growl"],
        "kick_types": ["idm_punch", "acid_pulse"],
        "web_tags": ["shoegaze", "vocal chop", "moan", "tape hiss", "bitcrush"],
    },
    "blackdresses": {
        "bpm": (112, 144),
        "drive": 9.5,
        "crush": 5,
        "stutter": 0.65,
        "hypnosis": 0.92,
        "bass_types": ["fm_growl", "acid_pulse", "sub_glide"],
        "kick_types": ["idm_punch", "acid_pulse"],
        "web_tags": ["scream", "metal clang", "dark drone", "gasp", "groan"],
    },
    "aphex": {
        "bpm": (132, 174),
        "drive": 8.0,
        "crush": 7,
        "stutter": 0.88,
        "hypnosis": 0.98,
        "bass_types": ["acid_pulse", "sub_glide", "fm_growl"],
        "kick_types": ["idm_punch", "acid_pulse"],
        "web_tags": ["modular synth", "weird laugh", "hypnotic drone", "metallic click", "groan"],
    },
    "ayesha": {
        "bpm": (126, 150),
        "drive": 7.4,
        "crush": 7,
        "stutter": 0.60,
        "hypnosis": 0.85,
        "bass_types": ["sub_glide", "acid_pulse"],
        "kick_types": ["idm_punch", "acid_pulse"],
        "web_tags": ["moan", "male groan", "heavy breathing", "gasp", "laughter"],
    },
    "hypnotic": {
        "bpm": (104, 138),
        "drive": 6.4,
        "crush": 8,
        "stutter": 0.55,
        "hypnosis": 1.0,
        "bass_types": ["sub_glide", "acid_pulse", "fm_growl"],
        "kick_types": ["idm_punch", "acid_pulse"],
        "web_tags": ["hypnotic", "male groan", "whisper", "binaural drone", "sigh"],
    },
    "breakcore": {
        "bpm": (152, 186),
        "drive": 9.4,
        "crush": 5,
        "stutter": 0.95,
        "hypnosis": 0.92,
        "bass_types": ["acid_pulse", "fm_growl", "sub_glide"],
        "kick_types": ["idm_punch", "acid_pulse"],
        "web_tags": ["amen break", "glitch noise", "metallic click", "scream", "modular synth"],
    },
    "hyperpop": {
        "bpm": (136, 172),
        "drive": 8.6,
        "crush": 6,
        "stutter": 0.76,
        "hypnosis": 0.95,
        "bass_types": ["sub_glide", "acid_pulse", "fm_growl"],
        "kick_types": ["idm_punch", "acid_pulse"],
        "web_tags": ["hyperpop synth", "vocal chop", "glitch", "bell synth", "moan"],
    },
}

ASSOCIATIONS = {
    "гипноз": {"preset": "hypnotic", "tags": ["hypnotic drone", "whisper", "binaural drone", "deep sigh"]},
    "сон": {"preset": "hypnotic", "tags": ["heavy breathing", "night ambience", "whisper", "binaural"]},
    "ужас": {"preset": "breakcore", "tags": ["scream", "gasp", "metal scrape", "groan"]},
    "истерика": {"preset": "hyperpop", "tags": ["manic laugh", "scream", "crying", "glitch noise"]},
    "эйфория": {"preset": "hyperpop", "tags": ["shoegaze guitar", "vocal chop", "moan", "ethereal pad"]},
    "клуб": {"preset": "hyperpop", "tags": ["moan", "groan", "club gasp", "sub drop", "laughter"]},
    "секс": {"preset": "ayesha", "tags": ["moan", "groan", "heavy breathing", "gasp", "sigh"]},
    "грязь": {"preset": "breakcore", "tags": ["distortion", "industrial clang", "groan", "static"]},
    "абсурд": {"preset": "breakcore", "tags": ["weird laugh", "male groan", "moan", "scream", "modular"]},
    "космос": {"preset": "hypnotic", "tags": ["space drone", "radio static", "whisper", "resonance"]},
    "ночь": {"preset": "jane", "tags": ["rain", "distant train", "sigh", "tape hiss"]},
    "брейккор": {"preset": "breakcore", "tags": ["amen break", "glitch noise", "metallic click", "scream"]},
    "гиперпоп": {"preset": "hyperpop", "tags": ["hyperpop synth", "vocal chop", "glitch", "bell synth"]},
    "транс": {"preset": "hypnotic", "tags": ["hypnotic drone", "trance arp", "binaural", "ethereal pad"]},
    "ломка": {"preset": "breakcore", "tags": ["glitch noise", "scream", "industrial clang", "heavy breathing"]},
    "стекло": {"preset": "hyperpop", "tags": ["metallic click", "bell synth", "glitch", "high pitch"]},
    "кровь": {"preset": "breakcore", "tags": ["scream", "groan", "distortion", "gasp"]},
    "осколки": {"preset": "breakcore", "tags": ["metallic click", "glitch noise", "cymbal", "static"]},
    "кислота": {"preset": "hypnotic", "tags": ["acid synth", "hypnotic drone", "modular synth", "weird laugh"]},
    "паника": {"preset": "hyperpop", "tags": ["glitch noise", "scream", "gasp", "manic laugh"]},
}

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
        "chaos": float(cfg.get("chaos", 1.25)),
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
                est_bpm = int(np.clip((peaks / 10.0) * 60.0, 92, 180))
                bpms.append(est_bpm)
                sub_scores.append(low_e / (high_e + 1e-7))
                aggr_scores.append(crest)
            except Exception:
                continue

    profile = {
        "count": len(refs),
        "avg_bpm": int(np.mean(bpms)) if bpms else 142,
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
    """Агрессивный брейккор/гиперпоп бас: резкие глиссы, FM-рык, пульсирующий эсид и саб-пробитие."""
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

        if bass_type == "sub_glide":
            glide_env = 1.0 / (1.0 + np.exp(-18.0 * (t / max(0.1, n / SAMPLE_RATE) - 0.65)))
            freq = f_start + (f_end - f_start) * glide_env
            phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
            sig = np.sin(phase) * 0.65 + np.tanh(np.sin(phase * 2.0) * 3.2) * 0.45
            sig = lowpass(sig, int(rng.integers(10, 22)))
        elif bass_type == "fm_growl":
            mod_ratio = float(rng.choice([1.5, 2.0, 3.0, 4.0]))
            mod_depth = float(rng.uniform(4.0, 9.5)) * (0.35 + 0.65 * np.abs(np.sin(2 * np.pi * float(rng.uniform(0.8, 2.5)) * t)))
            mod = np.sin(2 * np.pi * f_start * mod_ratio * t) * mod_depth
            carrier = np.sin(2 * np.pi * f_start * t + mod)
            sig = np.tanh(carrier * 3.4)
            sig = lowpass(highpass(sig, 2), int(rng.integers(8, 18)))
        else:  # acid_pulse
            steps = 16
            step_n = max(1, n // steps)
            sig = np.zeros(n, dtype=np.float64)
            for st in range(steps):
                ss = st * step_n
                ee = min(n, ss + step_n)
                tn = np.linspace(0, (ee - ss) / SAMPLE_RATE, ee - ss, endpoint=False)
                note = chord[st % len(chord)]
                fn = midi_to_hz(root_midi - 12 + note + (12 if st % 4 == 3 else 0))
                saw = 2.0 * (tn * fn - np.floor(0.5 + tn * fn))
                env = np.exp(-tn * float(rng.uniform(8.0, 18.0)))
                win_lp = max(3, int(22 - 15 * abs(np.sin(st * 0.7))))
                sig[ss:ee] = lowpass(saw * env, win_lp)
            sig = np.tanh(sig * 3.0)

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
    """Резкие брейккор/IDM-бочки с хлестким панчем, перегрузом и опциональным семплом."""
    rng = np.random.default_rng(seed_salt)
    t = np.linspace(0, length_samples / SAMPLE_RATE, length_samples, endpoint=False)

    if kick_type == "idm_punch":
        f_hi = float(rng.uniform(210, 340))
        sweep = sub_hz + (f_hi - sub_hz) * np.exp(-t * float(rng.uniform(42, 68)))
        phase = 2 * np.pi * np.cumsum(sweep) / SAMPLE_RATE
        body = np.tanh(np.sin(phase) * (drive * 0.85)) * np.exp(-t * float(rng.uniform(7.5, 13.0)))
        click = highpass(rng.uniform(-1, 1, size=length_samples), 3) * np.exp(-t * 95.0) * 0.35
        kick = body + click
    else:  # acid_pulse
        f_hi = float(rng.uniform(160, 260))
        sweep = sub_hz + (f_hi - sub_hz) * np.exp(-t * 34.0)
        phase = 2 * np.pi * np.cumsum(sweep) / SAMPLE_RATE
        kick = lowpass(np.tanh(np.sin(phase) * (drive * 0.95)) * np.exp(-t * 6.5), 12)

    if custom_src is not None and custom_src.exists() and rng.random() < 0.55:
        try:
            sig = load_wav_mono(custom_src)
            if len(sig) > 500:
                start_i = int(rng.integers(0, max(1, len(sig) - SAMPLE_RATE // 4)))
                piece = sig[start_i : start_i + SAMPLE_RATE // 4]
                interp = np.interp(np.linspace(0, 1, length_samples), np.linspace(0, 1, len(piece)), piece)
                kick = kick * 0.78 + lowpass(interp, 8) * np.exp(-t * 16.0) * 0.55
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
    """Гипнотический гиперпоп/транс арпеджио-мотив + пульсирующий пэд с модуляцией."""
    rng = np.random.default_rng(seed_salt)
    total = int(SAMPLE_RATE * duration)
    out = np.zeros(total, dtype=np.float64)
    bar_sec = (60.0 / bpm) * 4.0
    bar_samples = max(1, int(SAMPLE_RATE * bar_sec))
    motif_steps = [0, 3, 2, 4, 1, 4, 2, 3]
    num_bars = int(np.ceil(duration / bar_sec))

    for b in range(num_bars):
        s = b * bar_samples
        if s >= total:
            break
        e = min(total, s + bar_samples)
        n = e - s
        t = np.linspace(0, n / SAMPLE_RATE, n, endpoint=False)
        chord = prog[b % len(prog)]

        fade = np.minimum(1.0, t / 0.15) * np.minimum(1.0, (n / SAMPLE_RATE - t) / 0.15 + 0.05)
        pad = np.zeros(n, dtype=np.float64)
        for idx, interval in enumerate(chord):
            f = midi_to_hz(root_midi + interval)
            lfo = 0.5 + 0.5 * np.sin(2 * np.pi * (0.28 + 0.09 * idx) * t + idx * 1.1)
            detune = 1.0 + 0.008 * np.sin(2 * np.pi * 3.2 * t + idx)
            pad += (np.sin(2 * np.pi * f * t) * 0.65 + np.sin(2 * np.pi * f * detune * t) * 0.45) * lfo
        pad = lowpass(pad / max(1, len(chord)), 16) * fade

        sub_n = max(1, n // len(motif_steps))
        mel = np.zeros(n, dtype=np.float64)
        for st_idx, m_idx in enumerate(motif_steps):
            ms = st_idx * sub_n
            me = min(n, ms + sub_n)
            if ms >= n:
                break
            tm = np.linspace(0, (me - ms) / SAMPLE_RATE, me - ms, endpoint=False)
            note_semi = chord[m_idx % len(chord)] + (12 if st_idx % 2 == 1 else 0)
            freq = midi_to_hz(root_midi + note_semi)
            vib = 1.0 + 0.006 * np.sin(2 * np.pi * 6.0 * tm)
            lead = np.sin(2 * np.pi * freq * vib * tm) * 0.65 + np.tanh(np.sin(2 * np.pi * freq * 2.0 * tm) * 2.4) * 0.35
            env = np.exp(-tm * float(rng.uniform(4.5, 9.5)))
            mel[ms:me] = lead * env

        mel = lowpass(mel, int(rng.integers(9, 18))) * (0.42 + 0.55 * energy) * hypnosis
        out[s:e] = pad * 0.65 + mel * 0.8

    beat_sec = (60.0 / bpm) * 1.0
    t_all = np.linspace(0, duration, total, endpoint=False)
    phase = (t_all % beat_sec) / beat_sec
    sidechain = 0.25 + 0.75 * np.clip(phase * 2.2, 0.0, 1.0) ** 1.3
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
    """Рваный брейккор / гиперпоп драм-движок с резкими снейрами, полиритмами и взрывными сбивками."""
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
        if rng.random() < min(0.45, 0.14 * chaos * energy):
            hit_k = not hit_k

        if hit_k:
            k_len = min(total - s, step_n * int(rng.choice([1, 2, 3])))
            f_sub = midi_to_hz(root_midi - 12 + chord[0])
            khit = make_varied_kick_hit(
                kick_type, k_len, f_sub, drive, bass_gain, seed_salt + i, custom_src=custom_kick_src
            )
            drums[s : s + k_len] += khit * (0.78 + 0.35 * energy)

        if energy > 0.3 and (s_grid[step_in_bar] or (chaos > 1.2 and rng.random() < 0.22 * energy)):
            s_len = min(total - s, step_n * int(rng.choice([1, 2])))
            ts = np.linspace(0, s_len / SAMPLE_RATE, s_len, endpoint=False)
            body = np.sin(2 * np.pi * float(rng.uniform(170, 320)) * ts) * np.exp(-ts * 18.0)
            crackle = lowpass(highpass(rng.uniform(-1, 1, size=s_len), 3), 2) * np.exp(-ts * 12.0)
            snare = np.tanh((body * 0.6 + crackle * 1.1) * (drive * 0.95))
            drums[s : s + s_len] += snare * (0.68 + 0.3 * energy)

        if energy > 0.45 and rng.random() < 0.78:
            h_len = min(total - s, max(1, step_n // int(rng.choice([1, 2]))))
            th = np.linspace(0, h_len / SAMPLE_RATE, h_len, endpoint=False)
            hat = lowpass(highpass(rng.uniform(-1, 1, size=h_len), 3), 4) * np.exp(-th * 42.0)
            drums[s : s + h_len] += hat * 0.22 * energy

        # Агрессивные брейккор/афекс сбивки и реверс-глитчи
        if energy > 0.55 and i > 3 and (step_in_bar >= 10 or rng.random() < 0.28 * chaos) and rng.random() < min(0.98, stutter * chaos):
            prev = drums[max(0, s - step_n * 2) : s]
            if len(prev) > 12:
                div = int(rng.choice([2, 3, 4, 6]))
                grain = prev[: max(4, len(prev) // div)]
                if rng.random() < 0.55:
                    grain = grain[::-1]
                fill = np.tile(grain, div + 1)[: min(total - s, step_n * int(rng.choice([1, 2])))]
                drums[s : s + len(fill)] = np.tanh(fill * 1.65)

    mix_sec = drums * (0.95 if energy > 0.3 else 0.45) + bass_part * (0.65 + 0.45 * energy)
    mix_sec = np.tanh(mix_sec * (drive * (0.42 + 0.25 * energy)))
    levels = max(2, 2 ** crush)
    return np.round(mix_sec * levels) / levels


def make_explosion_burst(duration: float, seed_salt: int) -> np.ndarray:
    """Абсурдный саунд-взрыв: сверхплотный шум, питч-дроп, металлический звон и перегруз."""
    rng = np.random.default_rng(seed_salt)
    total = max(1, int(SAMPLE_RATE * duration))
    t = np.linspace(0, duration, total, endpoint=False)
    noise = rng.uniform(-1.0, 1.0, size=total)
    metal = np.sin(2 * np.pi * (420.0 * np.exp(-t * 5.0) + 60.0) * t + np.sin(2 * np.pi * 190.0 * t) * 8.0)
    sub_boom = np.sin(2 * np.pi * (140.0 * np.exp(-t * 7.5) + 38.0) * t)
    env = np.exp(-t * 4.2)
    raw_boom = (noise * 0.75 + metal * 0.65 + sub_boom * 0.9) * env
    return np.tanh(raw_boom * 3.8)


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
    """Ассоциативно подбирает стили (брейккор, гиперпоп, гипнотик, деви, джейн, блэкдресс, афекс) и звуки."""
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

    full = np.concatenate(arrays) if arrays else np.zeros(SAMPLE_RATE * 65, dtype=np.float64)
    save_wav(out_wav, full)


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
        matched_presets = ["breakcore", "hyperpop", "hypnotic"]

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
            base_bpm = int(np.clip(ov["bpm"], 80, 210))

        bass_db = float(ov.get("bass_db", cfg["bass_db"]))
        bass_gain = float(np.clip(10.0 ** (bass_db / 20.0), 0.3, 3.5))
        chaos = float(np.clip(cfg["chaos"] + float(ov.get("chaos_delta", 0.0)), 0.5, 2.8))

        drive = float(np.mean([ARTIST_PRESETS[m]["drive"] for m in matched_presets])) + 0.8
        if ref_profile.get("aggressive"):
            drive = min(11.0, drive + 0.6)
        crush = int(np.mean([ARTIST_PRESETS[m]["crush"] for m in matched_presets]))
        stutter = min(1.0, float(np.mean([ARTIST_PRESETS[m]["stutter"] for m in matched_presets])) + 0.15)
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

        raw_sources: list[Path] = []
        for i, u in enumerate(urls[:2]):
            up = tdir / f"url_{i}.bin"
            if await download_url(u, up):
                raw_sources.append(up)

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
                raw_sources.append(wf)
                queries_used.append(q_pick)

        all_sources: list[Path] = []
        for s_i, raw_s in enumerate(chosen_user_samples + raw_sources):
            norm_s = tdir / f"norm_src_{s_i}.wav"
            if await asyncio.to_thread(normalize_to_mono_wav, raw_s, norm_s, 6.0):
                all_sources.append(norm_s)

        custom_kick_src: Path | None = all_sources[0] if all_sources else None

        target_total = float(rng.uniform(65.0, 115.0))
        weights = [0.14, 0.14, 0.25, 0.15, 0.22, 0.10]
        sections = [
            ("intro", max(9.0, target_total * weights[0]), 0.22, prog_main, bass_type_1, kick_type_1),
            ("build", max(9.0, target_total * weights[1]), 0.58, prog_main, bass_type_1, kick_type_1),
            ("drop1", max(15.0, target_total * weights[2]), 1.00, prog_main, bass_type_1, kick_type_1),
            ("breakdown", max(9.0, target_total * weights[3]), 0.28, prog_alt, bass_type_2, kick_type_2),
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
            mix_arr = harm * 0.72 + drums * (1.05 if energy > 0.3 else 0.48)

            # Взрывы на входе в дропы и в кульминации
            if sec_name in ("drop1", "drop2"):
                boom_len = min(len(mix_arr), int(SAMPLE_RATE * 1.1))
                boom = make_explosion_burst(boom_len / SAMPLE_RATE, s_salt + 777)
                mix_arr[:boom_len] = np.tanh(mix_arr[:boom_len] * 0.6 + boom * 0.95)
                mid_pos = len(mix_arr) // 2
                mid_len = min(len(mix_arr) - mid_pos, int(SAMPLE_RATE * 0.75))
                if mid_len > 0:
                    boom2 = make_explosion_burst(mid_len / SAMPLE_RATE, s_salt + 888)
                    mix_arr[mid_pos : mid_pos + mid_len] = np.tanh(
                        mix_arr[mid_pos : mid_pos + mid_len] * 0.7 + boom2 * 0.8
                    )

            if sec_name == "outro":
                fade_len = min(len(mix_arr), int(SAMPLE_RATE * min(4.0, sec_dur * 0.6)))
                if fade_len > 0:
                    mix_arr[-fade_len:] *= np.linspace(1.0, 0.02, fade_len)

            if sec_name in ("build", "breakdown") and sec_dur > 1.5:
                r_dur = min(2.0, sec_dur * 0.35)
                r_samples = int(SAMPLE_RATE * r_dur)
                rt = np.linspace(0, r_dur, r_samples, endpoint=False)
                rfreq = 110.0 * (2.8 ** (rt / max(0.1, r_dur)))
                r_sig = lowpass(np.sin(2 * np.pi * np.cumsum(rfreq) / SAMPLE_RATE) * 0.55, 10) * ((rt / r_dur) ** 2.2)
                mix_arr[-r_samples:] += r_sig * 0.75

            if all_sources and energy > 0.15:
                src_arr = load_wav_mono(all_sources[int(rng.integers(0, len(all_sources)))])
                if len(src_arr) > 400:
                    num_chops = int(rng.integers(3, 8 if energy > 0.7 else 5))
                    for _ in range(num_chops):
                        c_len = int(SAMPLE_RATE * float(rng.uniform(0.25, 1.0)))
                        start_s = int(rng.integers(0, max(1, len(src_arr) - c_len)))
                        chop = src_arr[start_s : start_s + c_len]
                        if len(chop) < 100:
                            continue
                        pitch = float(rng.choice([0.75, 0.88, 1.0, 1.22, 1.45]))
                        t_old = np.linspace(0, 1, len(chop))
                        t_new = np.linspace(0, 1, max(50, int(len(chop) / pitch)))
                        chop_p = np.interp(t_new, t_old, chop)
                        if energy > 0.6 and rng.random() < 0.38:
                            chop_p = chop_p[::-1]
                        pos = int(rng.integers(0, max(1, len(mix_arr) - len(chop_p))))
                        end_p = min(len(mix_arr), pos + len(chop_p))
                        mix_arr[pos:end_p] += chop_p[: end_p - pos] * float(rng.uniform(0.55, 0.95))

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
                [
                    "-i", str(full_raw),
                    "-af", "alimiter=limit=0.95",
                    str(master_wav),
                ],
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
        if not as_voice and cover_path and cover_path.exists():
            cover_args = ["-i", str(cover_path), "-map", "0:a", "-map", "1:v", "-c:v", "mjpeg", "-disposition:v:0", "attached_pic"]

        if as_voice:
            await asyncio.to_thread(run_ff, ["-i", str(master_wav), *meta_args, "-c:a", "libopus", "-b:a", "128k", str(out_path)])
        else:
            await asyncio.to_thread(run_ff, ["-i", str(master_wav), *cover_args, *meta_args, "-c:a", "libmp3lame", "-q:a", "2", str(out_path)])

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
    await msg.answer(
        f"Семплов: {len(list_user_samples(uid))} | Войстегов: {len(list_user_voicetags(uid))} | Референсов: {prof.get('count', len(list_ref_tracks()))} | Обложка: {cov}\n"
        f"Бас: {cfg['bass_db']:+.1f} dB | Хаос: {cfg['chaos']:.1f} | Войстег-FX: {', '.join(cfg['tag_fx'])}\n\n"
        "• Брейккор / гиперпоп / гипнотик с взрывами, сбивками и ассоциациями (1:05–1:55)\n"
        "• Стили и ассоциации: `breakcore`, `hyperpop`, `hypnotic`, `devi`, `jane`, `blackdresses`, `aphex`, `гипноз`, `истерика`, `абсурд`, `ломка`, `стекло`, `кислота`, `паника`\n"
        "• Звук из сети по приписке: `net:male groan`, `net:weird laugh`, `net:modular synth`\n"
        "• `/track [теги]` — собрать трек (допиши `mp3` для отправки файлом MP3)\n"
        "• `/studio` или `/discuss` — обсудить и доработать трек (`/done` — выйти и собрать, `/resetstudio` — очистить)\n"
        "• `/saytag <голос> <текст>` — озвучить войстег ИИ-голосом (`cold`, `witch`, `cyber`, `deep`, `hyper`, `whisper`)\n"
        "• `/voicetag` и `/tagfx <эффекты>` — редактор войстегов (звучит громко в самом начале)\n"
        "• `/tomp3` или `/mp3meta Название | Исполнитель` — скачать MP3 (с тегами и обложкой; фото в чат ставит обложку)"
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
            "Опиши, что хочешь услышать, какие басы/бочки/мелодии или стили добавить, и используй `net:<запрос>` для подгрузки звуков из интернета.\n"
            "Когда закончишь — напиши `/done` или отправь команду генерации."
        )
    else:
        update_user_cfg(uid, studio_active=False)
        await msg.answer("Режим обсуждения выключен. Правки сохранены для следующей генерации.")


@dp.message(Command("done"))
async def cmd_done_studio(msg: Message) -> None:
    uid = msg.from_user.id
    cfg = get_user_cfg(uid)
    update_user_cfg(uid, studio_active=False)
    prompt = " ".join(cfg["studio_notes"]) if cfg["studio_notes"] else "breakcore hyperpop hypnotic"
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
                f"• Динамика/агрессия: {'да' if prof['aggressive'] else 'нет'}"
            )
    finally:
        try:
            await wait.delete()
        except Exception:
            pass


@dp.message(Command("find", "searchsound"))
async def cmd_find_sound(msg: Message) -> None:
    parts = (msg.text or "").split(maxsplit=1)
    query = parts[1].strip() if len(parts) > 1 else random.choice(ABSURD_POOL)
    wait = await msg.answer(f"Ищу в сети звуки по запросу «{query}»...")

    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "found_audio.bin"
        ok = await scrape_web_audio(query, dest)
        try:
            await wait.delete()
        except Exception:
            pass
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
    await generate_and_reply(cb.message, "breakcore hyperpop hypnotic", as_voice=True, full_song=True, user_id=cb.from_user.id)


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
        "Например: `glass static | breakcore x hyperpop`\n"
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
    msg: Message, text: str, as_voice: bool, full_song: bool = True, user_id: int | None = None
) -> None:
    uid = user_id or msg.from_user.id
    cfg = get_user_cfg(uid)
    meta = cfg.get("last_meta", {})

    wait = await msg.answer("Собираю брейккор / гиперпоп / гипнотик трек (1:05–1:55) с взрывами...")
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
        update_user_cfg(uid, studio_notes=notes[-12:], studio_net_queries=net_q[-10:])
        await msg.answer(
            f"Записал в обсуждение трека ({len(notes)} правок). "
            f"Активные сетевые звуки: {', '.join(net_q) if net_q else 'по стилю'}.\n"
            "Можешь продолжить описание или написать `/done` / `/track` для сборки."
        )
        return

    await generate_and_reply(msg, txt, as_voice=True, full_song=True, user_id=uid)


async def main() -> None:
    if not BOT_TOKEN:
        raise RuntimeError("Не задан BOT_TOKEN")
    bot = Bot(token=BOT_TOKEN)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
