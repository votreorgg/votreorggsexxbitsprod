import asyncio
import json
import os
import random
import re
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
REFS_DIR = BASE_DATA / "refs"
STATE_FILE = BASE_DATA / "user_state.json"

for d in (BASE_DATA, USER_SAMPLES_ROOT, REFS_DIR):
    d.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 44100
USER_AGENT = "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15"

# Стилистика под конкретных артистов (медленная/качающая бочка, плотная гармония, перегруз)
ARTIST_PRESETS = {
    "devi": {
        "bpm": (118, 138),
        "half_time": True,
        "drive": 7.5,
        "crush": 7,
        "stutter": 0.45,
        "harmony_depth": 0.85,
        "web_tags": ["industrial noise", "scream vocal", "hypnotic drone", "distorted synth"],
    },
    "blackdresses": {
        "bpm": (110, 132),
        "half_time": True,
        "drive": 8.5,
        "crush": 6,
        "stutter": 0.40,
        "harmony_depth": 0.90,
        "web_tags": ["scream", "metal clang", "dark ambient drone", "vocal gasp"],
    },
    "jane": {
        "bpm": (132, 152),
        "half_time": True,
        "drive": 6.8,
        "crush": 7,
        "stutter": 0.50,
        "harmony_depth": 0.95,
        "web_tags": ["shoegaze guitar", "vocal chop", "bitcrush", "tape hiss"],
    },
    "ayesha": {
        "bpm": (124, 136),
        "half_time": False,
        "drive": 5.5,
        "crush": 9,
        "stutter": 0.35,
        "harmony_depth": 0.75,
        "web_tags": ["male groan", "moan", "club bass", "pop vocal", "breath"],
    },
    "hypnotic": {
        "bpm": (92, 116),
        "half_time": True,
        "drive": 4.2,
        "crush": 10,
        "stutter": 0.25,
        "harmony_depth": 1.0,
        "web_tags": ["hypnotic", "binaural drone", "male groan", "whisper", "singing bowl"],
    },
}

# Красивые, эмоциональные и гипнотизирующие аккордовые цепочки (maj9, min9, add9, sus2)
HARMONY_PROGRESSIONS = [
    # Эмоциональный шугейз / Jane Remover вайб (Imaj9 -> vi9 -> IVmaj7 -> Vsus4)
    [[0, 4, 7, 11, 14], [-3, 0, 4, 7, 11], [-7, -3, 0, 4, 7], [-5, 0, 2, 7]],
    # Мрачная, гипнотизирующая гармония Black Dresses / Devi (i9 -> bVImaj7 -> iv9 -> V7alt)
    [[0, 3, 7, 10, 14], [8, 12, 15, 19, 22], [5, 8, 12, 15, 19], [7, 11, 15, 17]],
    # Ностальгический электроклэш / Ayesha Erotica (vi -> IV -> I -> V с октавными подголосками)
    [[0, 3, 7, 12, 15], [-4, 0, 3, 8, 12], [3, 7, 10, 15, 19], [-2, 2, 5, 10, 14]],
]

ABSURD_HYPNOTIC_POOL = [
    "male groan",
    "male moan",
    "heavy breathing",
    "hypnotic drone",
    "weird laugh",
    "throat singing",
    "sigh",
    "metallic resonance",
    "whispering",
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


def list_user_samples(user_id: int) -> list[Path]:
    d = get_user_dir(user_id)
    return sorted([p for p in d.iterdir() if p.is_file()])


def list_ref_tracks() -> list[Path]:
    return sorted([p for p in REFS_DIR.iterdir() if p.is_file()])


def get_selected_indices(user_id: int) -> list[int]:
    st = load_state()
    return st.get(str(user_id), {}).get("selected", [])


def set_selected_indices(user_id: int, indices: list[int]) -> None:
    st = load_state()
    uid = str(user_id)
    if uid not in st:
        st[uid] = {}
    st[uid]["selected"] = sorted(set(indices))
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


def synth_rich_harmony(duration: float, root_midi: int, prog: list[list[int]], bpm: int, depth: float) -> np.ndarray:
    """Тёплая, плотная и гипнотизирующая гармония (хорус-пэд + плавная мелодическая арфа/подголосок)."""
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

        # Плавная огибающая кроссфейда аккорда
        fade = np.minimum(1.0, t / 0.18) * np.minimum(1.0, (n / SAMPLE_RATE - t) / 0.18 + 0.05)
        chord_sig = np.zeros(n, dtype=np.float64)

        for idx, interval in enumerate(chord):
            freq = midi_to_hz(root_midi + interval)
            # Смесь мягкого треугольника/синуса и расстроенной пилы для аналогового тепла без писка
            for det in (-0.005, 0.0, 0.005):
                f = freq * (1.0 + det)
                sine_warm = np.sin(2 * np.pi * f * t)
                tri = 2.0 * np.abs(2.0 * (t * f - np.floor(t * f + 0.5))) - 1.0
                lfo = 0.65 + 0.35 * np.sin(2 * np.pi * (0.25 + 0.07 * idx) * t + idx)
                chord_sig += (sine_warm * 0.65 + tri * 0.35) * lfo

        chord_sig /= max(1, len(chord) * 3)
        chord_sig = lowpass(chord_sig, random.randint(10, 22)) * fade

        # Гармонический перебор (плавные ноты аккорда на восьмых долях, без хаотичного рандома)
        eighth_sec = (60.0 / bpm) / 2.0
        eighth_n = max(1, int(SAMPLE_RATE * eighth_sec))
        arp_sig = np.zeros(n, dtype=np.float64)
        for step in range(8):
            st_s = step * eighth_n
            if st_s >= n:
                break
            st_e = min(n, st_s + eighth_n)
            tn = np.linspace(0, (st_e - st_s) / SAMPLE_RATE, st_e - st_s, endpoint=False)
            note_int = chord[step % len(chord)] + 12
            f_note = midi_to_hz(root_midi + note_int)
            pluck = (np.sin(2 * np.pi * f_note * tn) * 0.7 + np.sin(4 * np.pi * f_note * tn) * 0.2) * np.exp(-tn * 4.5)
            arp_sig[st_s:st_e] += pluck * 0.28

        out[s:e] = chord_sig * 0.85 + lowpass(arp_sig, 8) * depth

    # Мягкий сайдчейн под медленную бочку
    beat_sec = (60.0 / bpm) * 2.0
    t_all = np.linspace(0, duration, total, endpoint=False)
    phase = (t_all % beat_sec) / beat_sec
    sidechain = 0.35 + 0.65 * np.clip(phase * 2.2, 0.0, 1.0) ** 1.4
    return out * sidechain * (0.55 + 0.35 * depth)


def synth_heavy_slow_drums(
    duration: float, bpm: int, half_time: bool, root_midi: int, prog: list[list[int]], drive: float, crush: int, stutter: float
) -> np.ndarray:
    """Замедленная, жирная бочка с длинным 808-хвостом + индустриальный снейр."""
    total = int(SAMPLE_RATE * duration)
    out = np.zeros(total, dtype=np.float64)
    step_sec = (60.0 / bpm) / 4.0  # 16-я сетка
    step_n = max(1, int(SAMPLE_RATE * step_sec))
    bar_steps = 16

    # Медленные, качающие рисунки кика (никакой суеты)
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

        # 1. Медленная жирная бочка с длинным 808-телом (растягивается на 3-4 шага)
        if k_pat[step_in_bar]:
            k_len = min(total - s, step_n * 4)
            tk = np.linspace(0, k_len / SAMPLE_RATE, k_len, endpoint=False)
            f_start = random.uniform(115, 155)
            f_sub = midi_to_hz(root_midi - 24 + chord[0])
            sweep = f_sub + (f_start - f_sub) * np.exp(-tk * 22.0)
            phase = 2 * np.pi * np.cumsum(sweep) / SAMPLE_RATE
            # Медленное затухание для плотного низа
            kick = np.tanh(np.sin(phase) * (drive * 0.7)) * np.exp(-tk * 3.6)
            out[s : s + k_len] += kick * 0.9

        # 2. Тяжёлый индустриальный снейр / клэп
        if s_pat[step_in_bar]:
            s_len = min(total - s, step_n * 2)
            ts = np.linspace(0, s_len / SAMPLE_RATE, s_len, endpoint=False)
            body = np.sin(2 * np.pi * random.uniform(155, 210) * ts) * np.exp(-ts * 16.0)
            crackle = highpass(np.random.uniform(-1, 1, size=s_len), 5) * np.exp(-ts * 11.0)
            snare = np.tanh((body * 0.65 + crackle * 0.85) * (drive * 0.8))
            out[s : s + s_len] += snare * 0.72

        # 3. Ненавязчивые тёмные хэты (без резкого песка)
        if i % 2 == 0 and random.random() < 0.65:
            h_len = min(total - s, step_n)
            th = np.linspace(0, h_len / SAMPLE_RATE, h_len, endpoint=False)
            hat = lowpass(highpass(np.random.uniform(-1, 1, size=h_len), 3), 3) * np.exp(-th * 38.0)
            out[s : s + h_len] += hat * 0.18

        # 4. Редкий stutter / реверс-глитч в конце такта
        if i > 4 and step_in_bar == 15 and random.random() < stutter:
            prev = out[max(0, s - step_n * 2) : s]
            if len(prev) > 16:
                half = prev[: len(prev) // 2]
                fill = np.tile(half, 3)[: min(total - s, step_n)]
                out[s : s + len(fill)] = fill

    out = np.tanh(out * (drive * 0.45))
    levels = max(2, 2 ** crush)
    return np.round(out * levels) / levels


def save_wav(path: Path, data: np.ndarray) -> None:
    peak = np.max(np.abs(data))
    norm = (data / peak * 0.9) if peak > 0 else data
    pcm = (np.clip(norm, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def run_ff(args: list[str]) -> None:
    res = subprocess.run(["ffmpeg", "-y", *args], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr[-300:])


async def scrape_web_audio(query: str, dest_path: Path) -> bool:
    """Поиск реальных звуков в открытых архивах (Freesound, Wikimedia, Internet Archive)."""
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
            for candidate in links[:6]:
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


async def build_track(
    user_id: int, tags: list[str], direct_urls: list[str], out_path: Path, as_voice: bool
) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        dur = random.uniform(11.0, 16.0)

        matched = [t for t in tags if t in ARTIST_PRESETS]
        if not matched:
            matched = random.sample(["devi", "blackdresses", "jane", "ayesha", "hypnotic"], k=2)
        custom_words = [t for t in tags if t not in ARTIST_PRESETS]

        bpm = int(np.mean([random.randint(*ARTIST_PRESETS[m]["bpm"]) for m in matched]))
        half_time = any(ARTIST_PRESETS[m]["half_time"] for m in matched)
        drive = float(np.mean([ARTIST_PRESETS[m]["drive"] for m in matched]))
        crush = int(np.mean([ARTIST_PRESETS[m]["crush"] for m in matched]))
        stutter = float(np.mean([ARTIST_PRESETS[m]["stutter"] for m in matched]))
        harm_depth = float(np.mean([ARTIST_PRESETS[m]["harmony_depth"] for m in matched]))

        root_midi = random.choice([45, 47, 48, 50, 52, 53, 55])
        prog = random.choice(HARMONY_PROGRESSIONS)

        harmony = synth_rich_harmony(dur, root_midi + 12, prog, bpm, harm_depth)
        drums = synth_heavy_slow_drums(dur, bpm, half_time, root_midi, prog, drive, crush, stutter)
        base_wav = tdir / "base.wav"
        save_wav(base_wav, harmony * 0.72 + drums * 0.85)

        current_wav = base_wav
        info_notes: list[str] = []

        # 1. Референсная подложка: если в базе есть треки Devi / Jane / Black Dresses / Ayesha — берём луп на фон!
        refs = list_ref_tracks()
        if refs:
            ref_track = random.choice(refs)
            ref_loop = tdir / "ref_loop.wav"
            ref_mixed = tdir / "ref_mixed.wav"
            bar_sec = (60.0 / bpm) * 4.0
            loop_len = bar_sec * 2.0
            try:
                # Берём кусок из середины референса, фильтруем и зацикливаем под трек
                run_ff([
                    "-ss", f"{random.uniform(8.0, 45.0):.2f}",
                    "-t", f"{loop_len:.2f}",
                    "-i", str(ref_track),
                    "-af", "bandpass=f=900:width_type=h:w=1600,acompressor=threshold=-14dB:ratio=4,dynaudnorm",
                    str(ref_loop),
                ])
                run_ff([
                    "-i", str(current_wav),
                    "-stream_loop", "-1",
                    "-i", str(ref_loop),
                    "-filter_complex",
                    "[1:a]volume=0.52,aecho=0.5:0.4:140:0.25[bg];[0:a][bg]amix=inputs=2:duration=first:normalize=0",
                    str(ref_mixed),
                ])
                current_wav = ref_mixed
                info_notes.append(f"фон: {ref_track.stem[:14]}")
            except Exception:
                pass

        # 2. Персональные семплы пользователя из библиотеки
        user_files = list_user_samples(user_id)
        selected_idx = get_selected_indices(user_id)
        chosen_user_samples: list[Path] = []

        if selected_idx:
            for idx in selected_idx:
                if 1 <= idx <= len(user_files):
                    chosen_user_samples.append(user_files[idx - 1])
        elif user_files:
            chosen_user_samples = random.sample(user_files, k=min(2, len(user_files)))

        # 3. Прямые ссылки из сообщения + абсурдные/гипнотические звуки из интернета
        web_sources: list[Path] = []
        for i, u in enumerate(direct_urls[:2]):
            up = tdir / f"url_{i}.bin"
            if await download_url(u, up):
                web_sources.append(up)

        preset_tags = []
        for m in matched:
            preset_tags.extend(ARTIST_PRESETS[m]["web_tags"])
        search_pool = custom_words if custom_words else (preset_tags + ABSURD_HYPNOTIC_POOL)

        query_chosen = random.choice(search_pool)
        web_file = tdir / "web.bin"
        if await scrape_web_audio(query_chosen, web_file):
            web_sources.append(web_file)
            info_notes.append(f"сеть: {query_chosen}")

        all_chops_sources = chosen_user_samples + web_sources
        beat_sec = 60.0 / bpm

        # Врезаем выбранные семплы и звуки из сети строго в ритм (гармонический питч, без хаотичного мусора)
        for s_idx, src in enumerate(all_chops_sources[:4]):
            try:
                # Ставим 2-3 осмысленных вхождения вместо хаотичного спама
                for c_idx in range(random.randint(2, 3)):
                    chop_wav = tdir / f"chop_{s_idx}_{c_idx}.wav"
                    next_wav = tdir / f"step_{s_idx}_{c_idx}.wav"

                    chop_len = beat_sec * random.choice([1.0, 2.0, 3.0])
                    # Питч кратный октаве/квинте, чтобы не фальшивило с гармонией
                    pitch = random.choice([0.75, 1.0, 1.0, 1.5])
                    rev = ",areverse" if random.random() < 0.25 else ""

                    run_ff([
                        "-ss", f"{random.uniform(0.0, 1.5):.2f}",
                        "-t", f"{chop_len:.2f}",
                        "-i", str(src),
                        "-af", f"asetrate={int(SAMPLE_RATE * pitch)},aresample={SAMPLE_RATE}{rev},dynaudnorm",
                        str(chop_wav),
                    ])

                    bar_pos = random.randint(0, max(1, int(dur / (beat_sec * 2)) - 1))
                    delay_ms = int(bar_pos * beat_sec * 2 * 1000)

                    run_ff([
                        "-i", str(current_wav),
                        "-i", str(chop_wav),
                        "-filter_complex",
                        f"[1:a]adelay={delay_ms}|{delay_ms},volume={random.uniform(0.75, 1.15):.2f}[c];"
                        f"[0:a][c]amix=inputs=2:duration=first:normalize=0",
                        str(next_wav),
                    ])
                    current_wav = next_wav
            except Exception:
                continue

        # Финальный тёплый мастеринг (насыщение, лёгкий холл и лимитер)
        master_wav = tdir / "master.wav"
        run_ff([
            "-i", str(current_wav),
            "-af", "aecho=0.6:0.45:110:0.22,acompressor=threshold=-11dB:ratio=5:attack=8:release=90,alimiter=limit=0.94",
            str(master_wav),
        ])

        if as_voice:
            run_ff(["-i", str(master_wav), "-c:a", "libopus", "-b:a", "128k", str(out_path)])
        else:
            run_ff(["-i", str(master_wav), "-c:a", "libmp3lame", "-q:a", "2", str(out_path)])

    if chosen_user_samples:
        info_notes.append(f"твоих семплов: {len(chosen_user_samples)}")
    extra_str = (" | " + " | ".join(info_notes)) if info_notes else ""
    return f"bpm {bpm} | {', '.join(matched)}{extra_str}"


def build_library_keyboard(user_id: int) -> InlineKeyboardMarkup:
    files = list_user_samples(user_id)
    selected = set(get_selected_indices(user_id))
    rows: list[list[InlineKeyboardButton]] = []

    for idx, f in enumerate(files, start=1):
        mark = "✅" if idx in selected else "⬜️"
        short_name = f.stem[:22]
        rows.append([
            InlineKeyboardButton(text=f"{mark} #{idx} {short_name}", callback_data=f"tog:{idx}"),
            InlineKeyboardButton(text="🗑", callback_data=f"del:{idx}"),
        ])

    if files:
        rows.append([
            InlineKeyboardButton(text="🎲 Случайные из моих", callback_data="sel_rand"),
            InlineKeyboardButton(text="▶️ Сгенерировать бит", callback_data="gen_now"),
        ])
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
    u_cnt = len(list_user_samples(uid))
    r_cnt = len(list_ref_tracks())
    await msg.answer(
        f"Библиотека твоих семплов: {u_cnt} | База референс-треков: {r_cnt}\n\n"
        "• Кидай в чат любые голосовые, аудио или кружочки — они сохранятся в твою личную библиотеку\n"
        "• `/lib` — открыть твою библиотеку семплов и выбрать галочками, какие вставлять в биты\n"
        "• Чтобы закинуть трек Devi McCallion / Jane Remover / Black Dresses / Ayesha в базу для фона, отправь аудио с подписью `ref` (или ответь на него `/ref`)\n"
        "• Пиши стили и запросы: `devi`, `blackdresses`, `jane`, `ayesha`, `hypnotic`, `male groan`\n"
        "• `/mp3 [теги]` — получить трек файлом MP3"
    )


@dp.message(Command("lib"))
async def cmd_lib(msg: Message) -> None:
    uid = msg.from_user.id
    files = list_user_samples(uid)
    if not files:
        await msg.answer("Твоя библиотека пока пуста. Просто отправь сюда голосовое, кружок или аудиофайл!")
        return
    await msg.answer(
        "Твоя библиотека семплов (нажми на нужные, чтобы включить их в следующие биты):",
        reply_markup=build_library_keyboard(uid),
    )


@dp.callback_query(F.data.startswith("tog:"))
async def cb_toggle_sample(cb: CallbackQuery) -> None:
    uid = cb.from_user.id
    idx = int(cb.data.split(":")[1])
    sel = set(get_selected_indices(uid))
    if idx in sel:
        sel.remove(idx)
    else:
        sel.add(idx)
    set_selected_indices(uid, list(sel))
    await cb.message.edit_reply_markup(reply_markup=build_library_keyboard(uid))
    await cb.answer("Выбор обновлён")


@dp.callback_query(F.data.startswith("del:"))
async def cb_delete_sample(cb: CallbackQuery) -> None:
    uid = cb.from_user.id
    idx = int(cb.data.split(":")[1])
    files = list_user_samples(uid)
    if 1 <= idx <= len(files):
        files[idx - 1].unlink(missing_ok=True)
        set_selected_indices(uid, [])
    await cb.message.edit_reply_markup(reply_markup=build_library_keyboard(uid))
    await cb.answer("Семпл удалён")


@dp.callback_query(F.data == "sel_rand")
async def cb_select_random(cb: CallbackQuery) -> None:
    uid = cb.from_user.id
    set_selected_indices(uid, [])
    await cb.message.edit_reply_markup(reply_markup=build_library_keyboard(uid))
    await cb.answer("Режим: случайные из твоей библиотеки")


@dp.callback_query(F.data == "gen_now")
async def cb_gen_now(cb: CallbackQuery) -> None:
    await cb.answer("Генерирую...")
    await generate_and_reply(cb.message, "devi jane", as_voice=True, user_id=cb.from_user.id)


@dp.message(Command("ref"))
async def cmd_ref_reply(msg: Message, bot: Bot) -> None:
    target = msg.reply_to_message
    if not target:
        refs = list_ref_tracks()
        names = "\n".join(f"• {r.name}" for r in refs) or "пока пусто"
        await msg.answer(f"Треки в базе референсов ({len(refs)}):\n{names}\n\nЧтобы добавить трек, отправь аудио с подписью `ref` или ответь `/ref` на аудио.")
        return
    await save_incoming_media(target, bot, as_ref=True, reply_to=msg)


async def save_incoming_media(media_msg: Message, bot: Bot, as_ref: bool, reply_to: Message) -> None:
    file_id = None
    orig_name = ""
    ext = ".ogg"

    if media_msg.voice:
        file_id = media_msg.voice.file_id
        orig_name = f"voice_{media_msg.message_id}"
        ext = ".ogg"
    elif media_msg.audio:
        file_id = media_msg.audio.file_id
        raw_title = media_msg.audio.title or Path(media_msg.audio.file_name or "audio").stem
        orig_name = re.sub(r"[^\w\-а-яА-ЯёЁ]+", "_", raw_title)[:28]
        ext = Path(media_msg.audio.file_name or "audio.mp3").suffix or ".mp3"
    elif media_msg.video_note:
        file_id = media_msg.video_note.file_id
        orig_name = f"circle_{media_msg.message_id}"
        ext = ".mp4"
    elif media_msg.document and (media_msg.document.mime_type or "").startswith(("audio/", "video/")):
        file_id = media_msg.document.file_id
        raw_title = Path(media_msg.document.file_name or "file").stem
        orig_name = re.sub(r"[^\w\-а-яА-ЯёЁ]+", "_", raw_title)[:28]
        ext = Path(media_msg.document.file_name or "file.wav").suffix or ".wav"

    if not file_id:
        return

    if as_ref:
        dest = REFS_DIR / f"{orig_name}_{random.randint(10, 99)}{ext}"
        await bot.download(file_id, destination=dest)
        await reply_to.answer(f"Добавил в базу референс-треков: `{dest.name}` (всего в базе: {len(list_ref_tracks())}). Теперь буду брать его куски под фон!")
    else:
        uid = reply_to.from_user.id
        udir = get_user_dir(uid)
        dest = udir / f"{orig_name}_{random.randint(10, 99)}{ext}"
        await bot.download(file_id, destination=dest)
        total = len(list_user_samples(uid))
        # Автоматически выделяем свежезагруженный семпл
        sel = get_selected_indices(uid)
        sel.append(total)
        set_selected_indices(uid, sel)
        await reply_to.answer(
            f"Сохранил в твою библиотеку под номером #{total} и выбрал для следующего бита.\n"
            "Открыть всю библиотеку: /lib"
        )


@dp.message(F.voice | F.audio | F.video_note | F.document)
async def handle_media(msg: Message, bot: Bot) -> None:
    caption = (msg.caption or "").lower()
    as_ref = "ref" in caption or "реф" in caption
    await save_incoming_media(msg, bot, as_ref=as_ref, reply_to=msg)


async def generate_and_reply(msg: Message, text: str, as_voice: bool, user_id: int | None = None) -> None:
    uid = user_id or msg.from_user.id
    tags, urls = extract_tags_and_urls(text)
    wait = await msg.answer("Замедляю бочку, строю гармонию и подбираю звуки...")
    ext = ".ogg" if as_voice else ".mp3"

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / f"track{ext}"
        try:
            caption = await build_track(uid, tags, urls, out, as_voice=as_voice)
            file_obj = FSInputFile(out)
            if as_voice:
                await msg.answer_voice(file_obj, caption=caption)
            else:
                await msg.answer_audio(file_obj, caption=caption)
        except Exception as e:
            await msg.answer(f"Ошибка: {e}")
        finally:
            await wait.delete()


@dp.message(Command("mp3"))
async def cmd_mp3(msg: Message) -> None:
    await generate_and_reply(msg, msg.text or "", as_voice=False)


@dp.message(Command("sound"))
async def cmd_sound(msg: Message) -> None:
    await generate_and_reply(msg, msg.text or "", as_voice=True)


@dp.message(F.text & ~F.text.startswith("/"))
async def cmd_text(msg: Message) -> None:
    await generate_and_reply(msg, msg.text or "", as_voice=True)


async def main() -> None:
    if not BOT_TOKEN:
        raise RuntimeError("Не задан BOT_TOKEN")
    bot = Bot(token=BOT_TOKEN)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
