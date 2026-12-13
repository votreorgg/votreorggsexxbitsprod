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

for d in (BASE_DATA, USER_SAMPLES_ROOT, USER_TAGS_ROOT, USER_LAST_TRACK, REFS_DIR):
    d.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 44100
USER_AGENT = "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15"

# Ассоциативные словари для подбора настроения, гармонии и звуков из сети
ASSOCIATIONS = {
    "гипноз": {"preset": "hypnotic", "tags": ["hypnotic drone", "whisper", "throat singing", "deep sigh"]},
    "сон": {"preset": "hypnotic", "tags": ["heavy breathing", "night ambience", "whisper", "binaural"]},
    "ужас": {"preset": "blackdresses", "tags": ["scream", "gasp", "metal scrape", "groan"]},
    "истерика": {"preset": "devi", "tags": ["manic laugh", "scream", "crying", "glitch noise"]},
    "эйфория": {"preset": "jane", "tags": ["shoegaze guitar", "vocal chop", "moan", "ethereal pad"]},
    "клуб": {"preset": "ayesha", "tags": ["moan", "groan", "club gasp", "sub drop", "laughter"]},
    "секс": {"preset": "ayesha", "tags": ["moan", "groan", "heavy breathing", "gasp", "sigh"]},
    "грязь": {"preset": "blackdresses", "tags": ["distortion", "industrial clang", "groan", "static"]},
    "абсурд": {"preset": "devi", "tags": ["weird laugh", "male groan", "cartoon boing", "scream", "burp"]},
    "космос": {"preset": "hypnotic", "tags": ["space drone", "radio static", "whisper", "resonance"]},
    "ночь": {"preset": "jane", "tags": ["rain", "distant train", "sigh", "tape hiss"]},
}

ARTIST_PRESETS = {
    "devi": {
        "bpm": (118, 140),
        "half_time": True,
        "drive": 7.8,
        "crush": 7,
        "stutter": 0.48,
        "harmony_depth": 0.88,
        "web_tags": ["male groan", "industrial noise", "scream", "weird laugh", "hypnotic drone"],
    },
    "blackdresses": {
        "bpm": (108, 130),
        "half_time": True,
        "drive": 8.8,
        "crush": 6,
        "stutter": 0.42,
        "harmony_depth": 0.92,
        "web_tags": ["scream", "metal clang", "dark drone", "gasp", "groan"],
    },
    "jane": {
        "bpm": (132, 154),
        "half_time": True,
        "drive": 7.0,
        "crush": 7,
        "stutter": 0.52,
        "harmony_depth": 0.96,
        "web_tags": ["shoegaze", "vocal chop", "moan", "tape hiss", "bitcrush"],
    },
    "ayesha": {
        "bpm": (122, 136),
        "half_time": False,
        "drive": 6.0,
        "crush": 8,
        "stutter": 0.38,
        "harmony_depth": 0.78,
        "web_tags": ["moan", "male groan", "heavy breathing", "gasp", "laughter"],
    },
    "hypnotic": {
        "bpm": (90, 114),
        "half_time": True,
        "drive": 4.5,
        "crush": 10,
        "stutter": 0.25,
        "harmony_depth": 1.0,
        "web_tags": ["hypnotic", "male groan", "whisper", "binaural drone", "sigh"],
    },
}

# Глубокие аккордовые прогрессии без примитивных трезвучий (maj9, min11, sus2, add9)
HARMONY_PROGRESSIONS = [
    [[0, 4, 7, 11, 14], [-3, 0, 4, 7, 11], [-7, -3, 0, 4, 7], [-5, 0, 2, 7, 12]],
    [[0, 3, 7, 10, 14], [8, 12, 15, 19, 22], [5, 8, 12, 15, 19], [7, 11, 15, 17, 22]],
    [[0, 3, 7, 12, 15], [-4, 0, 3, 8, 12], [3, 7, 10, 15, 19], [-2, 2, 5, 10, 14]],
    [[0, 7, 10, 14, 17], [-2, 5, 8, 12, 15], [-4, 3, 7, 10, 14], [-5, 2, 5, 11, 14]],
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


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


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


def get_selected_indices(user_id: int) -> list[int]:
    return load_state().get(str(user_id), {}).get("selected", [])


def set_selected_indices(user_id: int, indices: list[int]) -> None:
    st = load_state()
    st.setdefault(str(user_id), {})["selected"] = sorted(set(indices))
    save_state(st)


def get_active_tag_index(user_id: int) -> int | None:
    return load_state().get(str(user_id), {}).get("active_tag", 1)


def set_active_tag_index(user_id: int, idx: int | None) -> None:
    st = load_state()
    st.setdefault(str(user_id), {})["active_tag"] = idx
    save_state(st)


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


def analyze_reference_track(ref_path: Path, tdir: Path) -> dict:
    """Анализирует референс-трек: оценивает плотность низов, характер транзиентов и извлекает материал для семплирования."""
    excerpt_wav = tdir / "ref_analysis.wav"
    try:
        run_ff([
            "-ss", f"{random.uniform(10.0, 40.0):.2f}",
            "-t", "12.0",
            "-i", str(ref_path),
            "-ac", "1",
            "-ar", str(SAMPLE_RATE),
            str(excerpt_wav),
        ])
        sig = load_wav_mono(excerpt_wav)
        if len(sig) < SAMPLE_RATE:
            return {"valid": False}

        low_energy = float(np.mean(lowpass(sig, 80) ** 2))
        high_energy = float(np.mean(highpass(sig, 8) ** 2))
        crest = float(np.max(np.abs(sig)) / (np.sqrt(np.mean(sig ** 2)) + 1e-6))

        # Оцениваем примерный темп по огибающей энергии
        env = np.abs(lowpass(sig, 40))
        hop = SAMPLE_RATE // 20
        frames = [np.mean(env[i : i + hop]) for i in range(0, len(env) - hop, hop)]
        peaks = sum(1 for i in range(1, len(frames) - 1) if frames[i] > frames[i - 1] and frames[i] > frames[i + 1] and frames[i] > np.mean(frames) * 1.25)
        est_bpm = int(np.clip((peaks / 12.0) * 60.0, 105, 165))

        return {
            "valid": True,
            "wav": excerpt_wav,
            "est_bpm": est_bpm,
            "sub_heavy": low_energy > high_energy * 2.5,
            "aggressive": crest > 5.0,
        }
    except Exception:
        return {"valid": False}


def make_kick_from_sample(sample_wav: Path, length_samples: int, sub_hz: float, drive: float) -> np.ndarray:
    """Превращает кусок любого семпла или звука из сети в жирный 808-кик с питч-дропом."""
    sig = load_wav_mono(sample_wav)
    if len(sig) < 400:
        return np.zeros(length_samples, dtype=np.float64)

    # Берём самый громкий транзиент из семпла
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
    # Смешиваем атаку семпла с глубоким саб-свипом
    sweep = sub_hz + (135.0 - sub_hz) * np.exp(-t * 25.0)
    sub_body = np.sin(2 * np.pi * np.cumsum(sweep) / SAMPLE_RATE) * np.exp(-t * 3.4)
    transient = lowpass(stretched, 12) * np.exp(-t * 14.0)

    kick = np.tanh((sub_body * 0.8 + transient * 0.65) * (drive * 0.65))
    return kick


def synth_warm_harmony(duration: float, root_midi: int, prog: list[list[int]], bpm: int, depth: float, intensity: float) -> np.ndarray:
    """Тёплая, глубокая, незвонкая гармония (аналоговый хор, низкие обертоны, плавный морфинг аккордов)."""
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
            # Сдвигаем аккорд ниже, чтобы не было «пищащего» верха
            freq = midi_to_hz(root_midi + interval - 12)
            for det in (-0.006, 0.0, 0.006):
                f = freq * (1.0 + det)
                # Тёплая смесь синуса и мягкого треугольника с медленной фазовой модуляцией
                lfo = 0.6 + 0.4 * np.sin(2 * np.pi * (0.18 + 0.05 * idx) * t + idx)
                tri = 2.0 * np.abs(2.0 * (t * f - np.floor(t * f + 0.5))) - 1.0
                sin_w = np.sin(2 * np.pi * f * t)
                chord_sig += (sin_w * 0.72 + tri * 0.28) * lfo

        chord_sig /= max(1, len(chord) * 3)
        # Сильный lowpass убирает всю синтетическую звонкость
        chord_sig = lowpass(chord_sig, random.randint(18, 34)) * fade

        # Медленная гипнотическая басовая пульсация по тонике аккорда
        bass_freq = midi_to_hz(root_midi - 24 + chord[0])
        bass_line = np.tanh(np.sin(2 * np.pi * bass_freq * t) * (1.5 + intensity * 1.5)) * fade

        out[s:e] = chord_sig * (0.65 + 0.35 * intensity) + lowpass(bass_line, 20) * (0.35 * intensity)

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
    custom_kick_wav: Path | None = None,
) -> np.ndarray:
    """Генерирует ударные под конкретную секцию трека (от разреженного интро до взрывного дропа)."""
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
        ]
        snare_patterns = [
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
        ]
    else:
        kick_patterns = [
            [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
            [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0],
        ]
        snare_patterns = [
            [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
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

        # Медленная жирная бочка (или бочка, собранная из случайного семпла!)
        if k_pat[step_in_bar]:
            k_len = min(total - s, step_n * 4)
            f_sub = midi_to_hz(root_midi - 24 + chord[0])
            if custom_kick_wav is not None and custom_kick_wav.exists() and random.random() < 0.75:
                kick = make_kick_from_sample(custom_kick_wav, k_len, f_sub, drive)
            else:
                tk = np.linspace(0, k_len / SAMPLE_RATE, k_len, endpoint=False)
                f_start = random.uniform(110, 145)
                sweep = f_sub + (f_start - f_sub) * np.exp(-tk * 22.0)
                phase = 2 * np.pi * np.cumsum(sweep) / SAMPLE_RATE
                kick = np.tanh(np.sin(phase) * (drive * 0.72)) * np.exp(-tk * 3.5)
            out[s : s + k_len] += kick * (0.65 + 0.35 * energy)

        # Индустриальный снейр только при достаточной энергии секции
        if energy > 0.35 and s_pat[step_in_bar]:
            s_len = min(total - s, step_n * 2)
            ts = np.linspace(0, s_len / SAMPLE_RATE, s_len, endpoint=False)
            body = np.sin(2 * np.pi * random.uniform(150, 200) * ts) * np.exp(-ts * 15.0)
            crackle = lowpass(highpass(np.random.uniform(-1, 1, size=s_len), 5), 3) * np.exp(-ts * 10.0)
            snare = np.tanh((body * 0.65 + crackle * 0.85) * (drive * 0.8))
            out[s : s + s_len] += snare * (0.55 + 0.25 * energy)

        # Глухие перкуссионные клики вместо звонких хэтов
        if energy > 0.5 and i % 2 == 0 and random.random() < 0.6:
            h_len = min(total - s, step_n)
            th = np.linspace(0, h_len / SAMPLE_RATE, h_len, endpoint=False)
            hat = lowpass(highpass(np.random.uniform(-1, 1, size=h_len), 4), 5) * np.exp(-th * 35.0)
            out[s : s + h_len] += hat * 0.16 * energy

        # Взрывной stutter-глитч в конце квадрата на дропах
        if energy > 0.75 and i > 4 and step_in_bar == 15 and random.random() < stutter:
            prev = out[max(0, s - step_n * 2) : s]
            if len(prev) > 16:
                half = prev[: len(prev) // 2]
                fill = np.tile(half, 3)[: min(total - s, step_n)]
                out[s : s + len(fill)] = fill * 1.15

    out = np.tanh(out * (drive * (0.35 + 0.2 * energy)))
    levels = max(2, 2 ** crush)
    return np.round(out * levels) / levels


async def scrape_web_audio(query: str, dest_path: Path) -> bool:
    """Ищет реальные звуки в открытых архивах (Freesound, Wikimedia) без API-ключей."""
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
                                links.append(item)
                except Exception:
                    continue

            if not links:
                return False

            random.shuffle(links)
            for candidate in links[:7]:
                try:
                    async with session.get(candidate, timeout=12) as a_resp:
                        if a_resp.status == 200:
                            raw = await a_resp.read()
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


def process_voicetag_file(raw_path: Path, out_wav: Path) -> None:
    """Делает из голосового фирменный войстег (телефонный/радио фильтр + питч + стерео-дилей)."""
    pitch = random.choice([0.92, 1.0, 1.08, 1.15])
    run_ff([
        "-i", str(raw_path),
        "-af",
        f"asetrate={int(SAMPLE_RATE * pitch)},aresample={SAMPLE_RATE},"
        "highpass=f=280,lowpass=f=3800,acompressor=threshold=-16dB:ratio=6,"
        "aecho=0.7:0.6:160|320:0.35|0.2,dynaudnorm",
        str(out_wav),
    ])


def expand_associative_tags(raw_tags: list[str]) -> tuple[list[str], list[str]]:
    """Раскрывает ассоциативные русские/английские темы в пресеты и поисковые запросы."""
    presets: list[str] = []
    web_queries: list[str] = []

    for t in raw_tags:
        if t in ARTIST_PRESETS:
            presets.append(t)
        elif t in ASSOCIATIONS:
            presets.append(ASSOCIATIONS[t]["preset"])
            web_queries.extend(ASSOCIATIONS[t]["tags"])
        else:
            # Проверяем частичное совпадение по ассоциациям
            matched_assoc = False
            for k, val in ASSOCIATIONS.items():
                if k in t or t in k:
                    presets.append(val["preset"])
                    web_queries.extend(val["tags"])
                    matched_assoc = True
            if not matched_assoc:
                web_queries.append(t)

    return presets, web_queries


async def build_composition(
    user_id: int,
    tags: list[str],
    direct_urls: list[str],
    out_path: Path,
    as_voice: bool,
    full_song_mode: bool = False,
) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)

        matched_presets, assoc_queries = expand_associative_tags(tags)
        if not matched_presets:
            matched_presets = random.sample(["devi", "blackdresses", "jane", "ayesha", "hypnotic"], k=2)

        # 1. Анализ референса (если загружены треки Devi / Jane / Black Dresses / Ayesha)
        refs = list_ref_tracks()
        ref_info = {"valid": False}
        chosen_ref: Path | None = None
        if refs:
            chosen_ref = random.choice(refs)
            ref_info = analyze_reference_track(chosen_ref, tdir)

        base_bpm = int(np.mean([random.randint(*ARTIST_PRESETS[m]["bpm"]) for m in matched_presets]))
        if ref_info.get("valid"):
            # Подстраиваем темп под характер референса
            base_bpm = int(0.6 * base_bpm + 0.4 * ref_info["est_bpm"])

        half_time = any(ARTIST_PRESETS[m]["half_time"] for m in matched_presets)
        drive = float(np.mean([ARTIST_PRESETS[m]["drive"] for m in matched_presets]))
        crush = int(np.mean([ARTIST_PRESETS[m]["crush"] for m in matched_presets]))
        stutter = float(np.mean([ARTIST_PRESETS[m]["stutter"] for m in matched_presets]))
        harm_depth = float(np.mean([ARTIST_PRESETS[m]["harmony_depth"] for m in matched_presets]))

        if ref_info.get("sub_heavy"):
            drive = min(9.5, drive + 1.0)

        root_midi = random.choice([45, 47, 48, 50, 52, 53])
        prog_main = random.choice(HARMONY_PROGRESSIONS)
        prog_alt = random.choice(HARMONY_PROGRESSIONS)

        # 2. Собираем пул семплов: библиотека пользователя + прямые ссылки + реальные абсурдные звуки из сети
        user_files = list_user_samples(user_id)
        selected_idx = get_selected_indices(user_id)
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

        # Подтягиваем 2 разных реальных звука из интернета (стоны, смех, гипнотические дроны и т.д.)
        queries_used: list[str] = []
        for w_idx in range(2):
            q_pick = random.choice(search_pool)
            wf = tdir / f"web_{w_idx}.bin"
            if await scrape_web_audio(q_pick, wf):
                web_sources.append(wf)
                queries_used.append(q_pick)

        all_sources = chosen_user_samples + web_sources

        # Готовим кастомный семпл для генерации бочки из случайного звука
        custom_kick_wav: Path | None = None
        if all_sources:
            try:
                ck = tdir / "kick_src.wav"
                run_ff(["-t", "2.0", "-i", str(random.choice(all_sources)), "-ac", "1", "-ar", str(SAMPLE_RATE), str(ck)])
                custom_kick_wav = ck
            except Exception:
                custom_kick_wav = None

        # 3. Определяем структуру композиции: короткий бит (14-18с) или полноценный трек на 1:50 - 2:50 (110-170с)
        bar_sec = (60.0 / base_bpm) * 4.0
        if full_song_mode:
            target_total = random.uniform(112.0, 168.0)  # 1:52 - 2:48
            # Секции: Intro -> Build -> Drop 1 -> Hypnotic Breakdown -> Drop 2 -> Outro
            weights = [0.12, 0.12, 0.26, 0.16, 0.24, 0.10]
            sections = [
                ("intro", target_total * weights[0], 0.15, prog_main),
                ("build", target_total * weights[1], 0.45, prog_main),
                ("drop1", target_total * weights[2], 0.95, prog_main),
                ("bridge", target_total * weights[3], 0.20, prog_alt),
                ("drop2", target_total * weights[4], 1.00, prog_main),
                ("outro", target_total * weights[5], 0.10, prog_alt),
            ]
        else:
            short_dur = random.uniform(13.0, 18.0)
            sections = [
                ("intro_mini", short_dur * 0.28, 0.25, prog_main),
                ("drop_main", short_dur * 0.72, 0.95, prog_main),
            ]

        section_wavs: list[Path] = []
        drop_start_sec = 0.0
        elapsed = 0.0

        for sec_idx, (sec_name, sec_dur, energy, sec_prog) in enumerate(sections):
            if "drop" in sec_name and drop_start_sec == 0.0:
                drop_start_sec = elapsed

            harm = synth_warm_harmony(sec_dur, root_midi + 12, sec_prog, base_bpm, harm_depth, energy)
            drums = synth_section_drums(
                sec_dur, base_bpm, half_time, root_midi, sec_prog, drive, crush, stutter, energy, custom_kick_wav
            )
            sec_raw = tdir / f"sec_{sec_idx}_raw.wav"
            save_wav(sec_raw, harm * 0.75 + drums * (0.85 if energy > 0.3 else 0.4))
            cur_sec_wav = sec_raw

            # Если есть референс — делаем из него семплированную "минусовку"/подложку (center-cut / фильтр + ритмическая нарезка)
            if ref_info.get("valid") and energy > 0.3:
                try:
                    ref_chop = tdir / f"ref_chop_{sec_idx}.wav"
                    ref_out = tdir / f"sec_{sec_idx}_ref.wav"
                    loop_d = min(sec_dur, bar_sec * 2.0)
                    pitch_r = random.choice([0.89, 1.0, 1.12])
                    # Вырезаем середину/гармонию референса (pan=mono|c0=0.5*c0-0.5*c1 убирает центральный вокал, оставляя инструментал)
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
                        f"[1:a]volume={0.35 + 0.25 * energy:.2f},aecho=0.5:0.4:130:0.25[bg];"
                        "[0:a][bg]amix=inputs=2:duration=first:normalize=0",
                        str(ref_out),
                    ])
                    cur_sec_wav = ref_out
                except Exception:
                    pass

            # Врезаем звуки из сети и библиотеки пользователя в ритм секции
            beat_sec = 60.0 / base_bpm
            num_events = max(1, int((sec_dur / 6.0) * (1 + energy * 2)))
            for ev in range(num_events):
                if not all_sources:
                    break
                src = random.choice(all_sources)
                try:
                    chop_w = tdir / f"ev_{sec_idx}_{ev}.wav"
                    mix_w = tdir / f"ev_mix_{sec_idx}_{ev}.wav"
                    c_len = beat_sec * random.choice([1.0, 2.0, 3.0])
                    pitch = random.choice([0.75, 1.0, 1.0, 1.25, 1.5])
                    rev = ",areverse" if (energy > 0.7 and random.random() < 0.25) else ""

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
                        f"[1:a]adelay={delay_ms}|{delay_ms},volume={random.uniform(0.75, 1.15):.2f}[c];"
                        "[0:a][c]amix=inputs=2:duration=first:normalize=0",
                        str(mix_w),
                    ])
                    cur_sec_wav = mix_w
                except Exception:
                    continue

            section_wavs.append(cur_sec_wav)
            elapsed += sec_dur

        # Склеиваем все секции композиции
        concat_list = tdir / "concat.txt"
        concat_list.write_text("\n".join(f"file '{w.as_posix()}'" for w in section_wavs), encoding="utf-8")
        full_raw = tdir / "full_raw.wav"
        run_ff(["-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(full_raw)])

        # Накладываем войстег пользователя (в начало или прямо перед первым дропом!)
        tags_list = list_user_voicetags(user_id)
        active_tag = get_active_tag_index(user_id)
        if tags_list and active_tag is not None and 1 <= active_tag <= len(tags_list):
            tag_src = tags_list[active_tag - 1]
            tag_wav = tdir / "voicetag.wav"
            tagged_full = tdir / "tagged_full.wav"
            try:
                process_voicetag_file(tag_src, tag_wav)
                tag_delay_ms = int(max(0.2, drop_start_sec - 1.2) * 1000)
                run_ff([
                    "-i", str(full_raw),
                    "-i", str(tag_wav),
                    "-filter_complex",
                    f"[1:a]adelay={tag_delay_ms}|{tag_delay_ms},volume=1.15[vt];"
                    "[0:a][vt]amix=inputs=2:duration=first:normalize=0",
                    str(tagged_full),
                ])
                full_raw = tagged_full
            except Exception:
                pass

        # Финальный мастеринг: насыщение, объём и лимитер
        master_wav = tdir / "master.wav"
        run_ff([
            "-i", str(full_raw),
            "-af", "aecho=0.55:0.45:105:0.2,acompressor=threshold=-11dB:ratio=5:attack=8:release=90,alimiter=limit=0.95",
            str(master_wav),
        ])

        # Сохраняем мастер в кэш пользователя для мгновенной конвертации /tomp3
        last_master = USER_LAST_TRACK / f"{user_id}_last.wav"
        shutil.copy2(master_wav, last_master)

        if as_voice:
            run_ff(["-i", str(master_wav), "-c:a", "libopus", "-b:a", "128k", str(out_path)])
        else:
            run_ff(["-i", str(master_wav), "-c:a", "libmp3lame", "-q:a", "2", str(out_path)])

    notes = [f"bpm {base_bpm}", ", ".join(matched_presets), f"{int(elapsed // 60)}:{int(elapsed % 60):02d}"]
    if chosen_ref:
        notes.append(f"реф: {chosen_ref.stem[:14]}")
    if queries_used:
        notes.append(f"сеть: {', '.join(queries_used[:2])}")
    return " | ".join(notes)


def build_library_keyboard(user_id: int) -> InlineKeyboardMarkup:
    files = list_user_samples(user_id)
    selected = set(get_selected_indices(user_id))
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
    active = get_active_tag_index(user_id)
    rows: list[list[InlineKeyboardButton]] = []

    for idx, f in enumerate(files, start=1):
        mark = "🎙✅" if idx == active else "🎙"
        rows.append([
            InlineKeyboardButton(text=f"{mark} #{idx} {f.stem[:20]}", callback_data=f"vtag:{idx}"),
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


dp = Dispatcher()


@dp.message(Command("start", "help"))
async def cmd_start(msg: Message) -> None:
    uid = msg.from_user.id
    await msg.answer(
        f"Семплов: {len(list_user_samples(uid))} | Войстегов: {len(list_user_voicetags(uid))} | Референсов: {len(list_ref_tracks())}\n\n"
        "• Пиши стили или ассоциации: `devi`, `jane`, `blackdresses`, `ayesha`, `hypnotic`, `эйфория`, `истерика`, `абсурд`\n"
        "• `/track [теги]` — сгенерировать **полноценный трек на 1:50–2:50** с интро, двумя дропами, брейкдауном и аутро\n"
        "• `/mp3 [теги]` — сразу прислать файлом MP3\n"
        "• `/tomp3` — прислать **последний сгенерированный бит/трек** в MP3 (работает и по кнопке под голосовым)\n"
        "• `/lib` — библиотека твоих семплов с выбором галочками\n"
        "• `/voicetag` — библиотека твоих войстегов (чтобы сохранить войстег, отправь голосовое/аудио с подписью `tag`)\n"
        "• Чтобы закинуть трек Devi / Jane / Black Dresses / Ayesha в базу референсов — отправь аудио с подписью `ref`"
    )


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
            "Запиши голосовое или кинь аудио с подписью `tag` — я обработаю его в фирменный войстег и буду вставлять перед дропом."
        )
        return
    await msg.answer("Твои войстеги (выбери активный для вставки в треки):", reply_markup=build_voicetags_keyboard(uid))


@dp.callback_query(F.data.startswith("tog:"))
async def cb_toggle_sample(cb: CallbackQuery) -> None:
    uid = cb.from_user.id
    idx = int(cb.data.split(":")[1])
    sel = set(get_selected_indices(uid))
    sel.remove(idx) if idx in sel else sel.add(idx)
    set_selected_indices(uid, list(sel))
    await cb.message.edit_reply_markup(reply_markup=build_library_keyboard(uid))
    await cb.answer("Обновлено")


@dp.callback_query(F.data.startswith("del:"))
async def cb_delete_sample(cb: CallbackQuery) -> None:
    uid = cb.from_user.id
    idx = int(cb.data.split(":")[1])
    files = list_user_samples(uid)
    if 1 <= idx <= len(files):
        files[idx - 1].unlink(missing_ok=True)
        set_selected_indices(uid, [])
    await cb.message.edit_reply_markup(reply_markup=build_library_keyboard(uid))
    await cb.answer("Удалено")


@dp.callback_query(F.data == "sel_rand")
async def cb_select_random(cb: CallbackQuery) -> None:
    set_selected_indices(cb.from_user.id, [])
    await cb.message.edit_reply_markup(reply_markup=build_library_keyboard(cb.from_user.id))
    await cb.answer("Выбраны случайные семплы")


@dp.callback_query(F.data == "gen_now")
async def cb_gen_now(cb: CallbackQuery) -> None:
    await cb.answer("Генерирую...")
    await generate_and_reply(cb.message, "devi jane", as_voice=True, full_song=False, user_id=cb.from_user.id)


@dp.callback_query(F.data.startswith("vtag:"))
async def cb_pick_voicetag(cb: CallbackQuery) -> None:
    uid = cb.from_user.id
    idx = int(cb.data.split(":")[1])
    set_active_tag_index(uid, None if idx == 0 else idx)
    await cb.message.edit_reply_markup(reply_markup=build_voicetags_keyboard(uid))
    await cb.answer("Войстег выбран" if idx > 0 else "Войстег отключён")


@dp.callback_query(F.data.startswith("vdel:"))
async def cb_del_voicetag(cb: CallbackQuery) -> None:
    uid = cb.from_user.id
    idx = int(cb.data.split(":")[1])
    files = list_user_voicetags(uid)
    if 1 <= idx <= len(files):
        files[idx - 1].unlink(missing_ok=True)
        set_active_tag_index(uid, 1)
    await cb.message.edit_reply_markup(reply_markup=build_voicetags_keyboard(uid))
    await cb.answer("Войстег удалён")


@dp.callback_query(F.data == "export_last_mp3")
async def cb_export_last_mp3(cb: CallbackQuery) -> None:
    await cb.answer("Конвертирую в MP3...")
    await send_cached_mp3(cb.message, cb.from_user.id)


async def send_cached_mp3(msg: Message, user_id: int) -> None:
    last_wav = USER_LAST_TRACK / f"{user_id}_last.wav"
    if not last_wav.exists():
        await msg.answer("Сначала сгенерируй любой бит или трек, чтобы я мог отдать его в MP3.")
        return

    with tempfile.TemporaryDirectory() as tmp:
        mp3_out = Path(tmp) / "track_export.mp3"
        run_ff(["-i", str(last_wav), "-c:a", "libmp3lame", "-q:a", "2", str(mp3_out)])
        await msg.answer_audio(FSInputFile(mp3_out), caption="Твой последний бит в MP3")


@dp.message(Command("tomp3"))
async def cmd_tomp3(msg: Message) -> None:
    await send_cached_mp3(msg, msg.from_user.id)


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
        await msg.answer(f"Сохранил в базу референсов: `{dest.name}` (всего: {len(list_ref_tracks())}). Буду анализировать его ритм и гармонию!")
    elif "tag" in caption or "тег" in caption or "войстег" in caption:
        tdir = get_user_tags_dir(uid)
        dest = tdir / f"tag_{orig_name}_{random.randint(10, 99)}{ext}"
        await bot.download(file_id, destination=dest)
        total_tags = len(list_user_voicetags(uid))
        set_active_tag_index(uid, total_tags)
        await msg.answer(f"Сохранил в библиотеку войстегов (#{total_tags}) и сделал активным! Управление: /voicetag")
    else:
        udir = get_user_dir(uid)
        dest = udir / f"{orig_name}_{random.randint(10, 99)}{ext}"
        await bot.download(file_id, destination=dest)
        total = len(list_user_samples(uid))
        sel = get_selected_indices(uid)
        sel.append(total)
        set_selected_indices(uid, sel)
        await msg.answer(f"Добавил в твою библиотеку семплов (#{total}) и отметил для следующего бита. Вся библиотека: /lib")


async def generate_and_reply(
    msg: Message, text: str, as_voice: bool, full_song: bool = False, user_id: int | None = None
) -> None:
    uid = user_id or msg.from_user.id
    tags, urls = extract_tags_and_urls(text)
    wait_text = (
        "Собираю полноценный трек на ~2 минуты (интро, 2 дропа, брейкдаун, аутро)..."
        if full_song
        else "Анализирую референсы, собираю бочку и гармонию..."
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
                    inline_keyboard=[[InlineKeyboardButton(text="⬇️ Скачать этот бит в MP3", callback_data="export_last_mp3")]]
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
    # Полноценная композиция на 1:50 - 2:50 (отправляется голосовым + кнопка MP3, либо /track mp3)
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
    await generate_and_reply(msg, msg.text or "", as_voice=True, full_song=False)


async def main() -> None:
    if not BOT_TOKEN:
        raise RuntimeError("Не задан BOT_TOKEN")
    bot = Bot(token=BOT_TOKEN)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
