import asyncio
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
from aiogram.types import FSInputFile, Message

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
SAMPLES_DIR = Path("samples")
SAMPLES_DIR.mkdir(exist_ok=True)

SAMPLE_RATE = 44100

# Пресеты в духе Jane Remover / Devi McCallion (dariacore, digicore, noisy shoegaze-pop)
STYLES = {
    "jane": {"bpm": (155, 182), "crush": 6, "drive": 7.5, "stutter": 0.45, "wall": 0.85},
    "devi": {"bpm": (162, 192), "crush": 5, "drive": 8.5, "stutter": 0.60, "wall": 0.70},
    "dariacore": {"bpm": (165, 195), "crush": 5, "drive": 9.0, "stutter": 0.65, "wall": 0.75},
    "shoegaze": {"bpm": (115, 145), "crush": 9, "drive": 6.0, "stutter": 0.25, "wall": 1.00},
    "ambient": {"bpm": (72, 105), "crush": 14, "drive": 1.8, "stutter": 0.15, "wall": 0.55},
    "hyperpop": {"bpm": (148, 178), "crush": 6, "drive": 6.5, "stutter": 0.40, "wall": 0.80},
}

# Эмоциональные минорно-девятые / шугейз аккордовые прогрессии (в полутонах от тоники)
CHORD_PROGRESSIONS = [
    [[0, 3, 7, 10, 14], [8, 12, 15, 19], [3, 7, 10, 14], [10, 14, 17, 22]],
    [[0, 7, 12, 15, 19], [5, 12, 17, 20], [8, 15, 20, 24], [7, 14, 19, 23]],
    [[0, 3, 10, 14], [-2, 5, 10, 14], [-4, 3, 8, 12], [-5, 2, 7, 11]],
]

USER_AGENT = "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15"


def lowpass(sig: np.ndarray, win: int) -> np.ndarray:
    w = max(1, min(int(win), len(sig)))
    if w <= 1:
        return sig
    return np.convolve(sig, np.ones(w, dtype=np.float64) / w, mode="same")


def highpass(sig: np.ndarray, win: int) -> np.ndarray:
    return sig - lowpass(sig, win)


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def synth_shoegaze_wall(duration: float, root_midi: int, prog: list[list[int]], bpm: int, wall_amt: float) -> np.ndarray:
    """Жирная расстроенная суперпила + стена звука с сайдчейном от бочки."""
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

        bar_sig = np.zeros(n, dtype=np.float64)
        for interval in chord:
            freq = midi_to_hz(root_midi + interval)
            # 5 расстроенных голосов на каждую ноту для эффекта стены звука
            for detune in (-0.014, -0.006, 0.0, 0.007, 0.015):
                f = freq * (1.0 + detune)
                saw = 2.0 * (t * f - np.floor(0.5 + t * f))
                bar_sig += saw

        bar_sig /= max(1, len(chord) * 5)
        bar_sig = np.tanh(bar_sig * (1.8 + wall_amt * 3.2))
        bar_sig = lowpass(bar_sig, random.randint(4, 14))
        out[s:e] = bar_sig

    # Сайдчейн-пампинг под четвертные/синкопированные удары
    beat_sec = 60.0 / bpm
    t_all = np.linspace(0, duration, total, endpoint=False)
    beat_phase = (t_all % beat_sec) / beat_sec
    sidechain = 0.25 + 0.75 * np.clip(beat_phase * 2.4, 0.0, 1.0) ** 1.5
    return out * sidechain * (0.45 + 0.35 * wall_amt)


def synth_dariacore_drums_and_bass(
    duration: float, bpm: int, root_midi: int, prog: list[list[int]], drive: float, crush: int, stutter_prob: float
) -> np.ndarray:
    """Ритм-секция с перегруженным 808, снейрами, брейк-хэтами и beat-repeat глитчами."""
    total = int(SAMPLE_RATE * duration)
    out = np.zeros(total, dtype=np.float64)
    step_sec = (60.0 / bpm) / 4.0  # 16-е доли
    step_n = max(1, int(SAMPLE_RATE * step_sec))
    bar_steps = 16

    # Несколько узнаваемых рисунков кика и снейра (16 шагов)
    kick_patterns = [
        [1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0],
        [1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1],
        [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0],
    ]
    snare_patterns = [
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1],
        [0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0],
    ]
    k_pat = random.choice(kick_patterns)
    s_pat = random.choice(snare_patterns)

    num_steps = int(np.ceil(duration / step_sec))
    for i in range(num_steps):
        s = i * step_n
        if s >= total:
            break
        e = min(total, s + step_n)
        n = e - s
        t = np.linspace(0, n / SAMPLE_RATE, n, endpoint=False)
        step_in_bar = i % bar_steps
        bar_idx = i // bar_steps
        chord = prog[bar_idx % len(prog)]

        # 1. Панчевый перегруженный кик + 808 саб
        if k_pat[step_in_bar] or (step_in_bar in (14, 15) and random.random() < 0.35):
            f_hi = random.uniform(160, 240)
            f_lo = midi_to_hz(root_midi - 24 + chord[0])
            sweep = f_lo + (f_hi - f_lo) * np.exp(-t * 38.0)
            phase = 2 * np.pi * np.cumsum(sweep) / SAMPLE_RATE
            kick = np.tanh(np.sin(phase) * (drive * 0.85)) * np.exp(-t * 6.5)
            out[s:e] += kick * 0.85

        # 2. Металлический гиперпоп-снейр / клэп
        if s_pat[step_in_bar]:
            tone = np.sin(2 * np.pi * random.uniform(190, 260) * t) * np.exp(-t * 24.0)
            noise = highpass(np.random.uniform(-1, 1, size=n), 6) * np.exp(-t * 14.0)
            snare = np.tanh((tone * 0.6 + noise * 0.9) * drive)
            out[s:e] += snare * 0.75

        # 3. Быстрые хэты и роллы (32-е/64-е)
        if i % 2 == 1 or random.random() < 0.45:
            hat_noise = highpass(np.random.uniform(-1, 1, size=n), 3)
            if random.random() < 0.25:
                # Дробь (hi-hat roll)
                sub_env = (np.sin(2 * np.pi * (4.0 / step_sec) * t) ** 2) * np.exp(-t * 12.0)
            else:
                sub_env = np.exp(-t * random.uniform(45, 95))
            out[s:e] += hat_noise * sub_env * 0.32

        # 4. Мелодический лид / арпеджио поверх аккорда
        if random.random() < 0.65:
            note_semi = random.choice(chord) + random.choice([12, 24])
            freq = midi_to_hz(root_midi + note_semi)
            sq = np.sign(np.sin(2 * np.pi * freq * t))
            saw = 2.0 * (t * freq * 1.003 - np.floor(0.5 + t * freq * 1.003))
            lead = (sq * 0.5 + saw * 0.5) * np.exp(-t * random.uniform(7, 18))
            out[s:e] += lead * 0.28

        # 5. Stutter / Beat-repeat эффект на стыках тактов
        if i > 2 and random.random() < stutter_prob and step_in_bar in (7, 11, 14, 15):
            prev_chunk = out[max(0, s - step_n) : s]
            if len(prev_chunk) > 8:
                repeats = random.choice([2, 3, 4])
                grain = prev_chunk[: max(1, len(prev_chunk) // repeats)]
                tiled = np.tile(grain, repeats + 1)[:n]
                out[s:e] = tiled * 1.1

    out = np.tanh(out * (drive * 0.55))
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
    """Ищет реальные превью звуков в публичных страницах Freesound и Wikimedia без API-ключей."""
    q = quote(query)
    urls_to_try = [
        f"https://freesound.org/search/?q={q}",
        f"https://commons.wikimedia.org/w/index.php?search={q}+filetype:audio&title=Special:MediaSearch&type=audio",
    ]
    audio_links: list[str] = []

    try:
        async with aiohttp.ClientSession(headers={"User-Agent": USER_AGENT}) as session:
            for page_url in urls_to_try:
                try:
                    async with session.get(page_url, timeout=10) as resp:
                        if resp.status != 200:
                            continue
                        html = await resp.text()
                        # Ищем прямые ссылки на mp3/ogg/wav превью в HTML
                        found = re.findall(
                            r'https?://[^\s"\'<>]+?\.(?:mp3|ogg|wav)(?:\?[^\s"\'<>]*)?',
                            html,
                            flags=re.IGNORECASE,
                        )
                        for link in found:
                            if "icon" not in link.lower() and "logo" not in link.lower():
                                audio_links.append(link)
                except Exception:
                    continue

            if not audio_links:
                return False

            random.shuffle(audio_links)
            for candidate in audio_links[:5]:
                try:
                    async with session.get(candidate, timeout=12) as a_resp:
                        if a_resp.status == 200:
                            data = await a_resp.read()
                            if len(data) > 4000:
                                dest_path.write_bytes(data)
                                return True
                except Exception:
                    continue
    except Exception:
        return False
    return False


async def download_direct_url(url: str, dest_path: Path) -> bool:
    try:
        async with aiohttp.ClientSession(headers={"User-Agent": USER_AGENT}) as session:
            async with session.get(url, timeout=15) as resp:
                if resp.status == 200:
                    data = await resp.read()
                    if len(data) > 2000:
                        dest_path.write_bytes(data)
                        return True
    except Exception:
        return False
    return False


def get_local_samples(limit: int = 3) -> list[Path]:
    files = [
        p for p in SAMPLES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".wav", ".mp3", ".ogg", ".m4a", ".opus", ".mp4"}
    ]
    if not files:
        return []
    random.shuffle(files)
    return files[:limit]


async def build_track(tags: list[str], direct_urls: list[str], out_path: Path, as_voice: bool) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        dur = random.uniform(9.0, 15.0)

        matched_styles = [t for t in tags if t in STYLES]
        if not matched_styles:
            matched_styles = random.sample(["jane", "devi", "dariacore", "shoegaze", "hyperpop"], k=2)
        search_words = [t for t in tags if t not in STYLES]

        bpm = int(np.mean([random.randint(*STYLES[s]["bpm"]) for s in matched_styles]))
        crush = int(np.mean([STYLES[s]["crush"] for s in matched_styles]))
        drive = float(np.mean([STYLES[s]["drive"] for s in matched_styles]))
        stutter = float(np.mean([STYLES[s]["stutter"] for s in matched_styles]))
        wall = float(np.mean([STYLES[s]["wall"] for s in matched_styles]))

        root_midi = random.choice([48, 50, 51, 53, 55, 56, 58])
        prog = random.choice(CHORD_PROGRESSIONS)

        pad = synth_shoegaze_wall(dur, root_midi + 12, prog, bpm, wall)
        drums = synth_dariacore_drums_and_bass(dur, bpm, root_midi, prog, drive, crush, stutter)
        base_mix = pad * 0.6 + drums * 0.85

        base_wav = tdir / "base.wav"
        save_wav(base_wav, base_mix)

        # Собираем пул семплов: прямые ссылки + локальные из ТГ + парсинг из браузера
        sources: list[Path] = []
        for idx, u in enumerate(direct_urls[:2]):
            u_path = tdir / f"url_{idx}.bin"
            if await download_direct_url(u, u_path):
                sources.append(u_path)

        sources.extend(get_local_samples(limit=2))

        web_queries = search_words if search_words else ["vocal chop", "scream", "amen break", "rain", "glitch", "anime"]
        web_path = tdir / "web_sample.bin"
        if await scrape_web_audio(random.choice(web_queries), web_path):
            sources.append(web_path)

        current_wav = base_wav
        beat_sec = 60.0 / bpm

        # Нарезаем каждый найденный семпл в ритм (chop & pitch-shift & reverse)
        for s_idx, src in enumerate(sources[:3]):
            try:
                num_chops = random.randint(2, 5)
                for c_idx in range(num_chops):
                    chop_wav = tdir / f"chop_{s_idx}_{c_idx}.wav"
                    next_wav = tdir / f"mix_{s_idx}_{c_idx}.wav"

                    chop_len = beat_sec * random.choice([0.5, 1.0, 1.5, 2.0])
                    pitch = random.choice([0.75, 0.89, 1.0, 1.12, 1.25, 1.5])
                    rev = ",areverse" if random.random() < 0.35 else ""

                    run_ff([
                        "-ss", f"{random.uniform(0.0, 2.0):.2f}",
                        "-t", f"{chop_len:.2f}",
                        "-i", str(src),
                        "-af", f"asetrate={int(SAMPLE_RATE * pitch)},aresample={SAMPLE_RATE}{rev},dynaudnorm",
                        str(chop_wav),
                    ])

                    # Ставим чоп ровно на долю сетки!
                    grid_step = random.randint(0, max(1, int(dur / beat_sec) - 2))
                    delay_ms = int(grid_step * beat_sec * 1000)

                    run_ff([
                        "-i", str(current_wav),
                        "-i", str(chop_wav),
                        "-filter_complex",
                        f"[1:a]adelay={delay_ms}|{delay_ms},volume={random.uniform(0.65, 1.15):.2f}[c];"
                        f"[0:a][c]amix=inputs=2:duration=first:normalize=0",
                        str(next_wav),
                    ])
                    current_wav = next_wav
            except Exception:
                continue

        # Финальный мастеринг: стерео-расширение, легкий дилей и жесткий лимитер
        master_wav = tdir / "master.wav"
        run_ff([
            "-i", str(current_wav),
            "-af", "aecho=0.5:0.4:90:0.2,acompressor=threshold=-10dB:ratio=6:attack=5:release=60,alimiter=limit=0.95",
            str(master_wav),
        ])

        if as_voice:
            run_ff(["-i", str(master_wav), "-c:a", "libopus", "-b:a", "112k", str(out_path)])
        else:
            run_ff(["-i", str(master_wav), "-c:a", "libmp3lame", "-q:a", "2", str(out_path)])

    used_count = len(sources)
    label = ", ".join(matched_styles + search_words)
    return f"bpm {bpm} | {label} | семплов: {used_count} | {dur:.1f}с"


def extract_tags_and_urls(text: str) -> tuple[list[str], list[str]]:
    words = text.strip().split()
    urls = [w for w in words if w.startswith(("http://", "https://"))]
    tags = [w.lower().strip(",;") for w in words if not w.startswith(("http://", "https://", "/"))]
    return tags, urls


dp = Dispatcher()


@dp.message(Command("start", "help"))
async def cmd_start(msg: Message) -> None:
    count = len(list(SAMPLES_DIR.iterdir()))
    await msg.answer(
        f"Готов месить звук (в базе сейчас {count} твоих семплов).\n\n"
        "• Просто напиши стили/теги: `jane scream rain` или `devi amen break`\n"
        "• Стили: `jane`, `devi`, `dariacore`, `shoegaze`, `hyperpop`, `ambient`\n"
        "• Кинь в чат любое голосовое, аудио, кружок или прямую ссылку на mp3/wav — я сохраню и нарежу в треки\n"
        "• `/mp3 [теги]` — отдать файлом MP3\n"
        "• `/clear` — очистить загруженные тобой семплы"
    )


@dp.message(Command("clear"))
async def cmd_clear(msg: Message) -> None:
    removed = 0
    for p in SAMPLES_DIR.iterdir():
        if p.is_file():
            p.unlink(missing_ok=True)
            removed += 1
    await msg.answer(f"Удалил {removed} сохранённых семплов.")


@dp.message(F.voice | F.audio | F.video_note | F.document)
async def handle_user_audio(msg: Message, bot: Bot) -> None:
    file_id = None
    ext = ".ogg"

    if msg.voice:
        file_id = msg.voice.file_id
        ext = ".ogg"
    elif msg.audio:
        file_id = msg.audio.file_id
        ext = Path(msg.audio.file_name or "audio.mp3").suffix or ".mp3"
    elif msg.video_note:
        file_id = msg.video_note.file_id
        ext = ".mp4"
    elif msg.document and (msg.document.mime_type or "").startswith(("audio/", "video/")):
        file_id = msg.document.file_id
        ext = Path(msg.document.file_name or "file.wav").suffix or ".wav"

    if not file_id:
        return

    dest = SAMPLES_DIR / f"user_{msg.message_id}_{random.randint(100, 999)}{ext}"
    await bot.download(file_id, destination=dest)
    total = len(list(SAMPLES_DIR.iterdir()))
    await msg.answer(f"Семпл сохранён ({total} в базе). Теперь напиши любые теги или `jane` / `devi` — замешаю его в бит.")


async def generate_and_reply(msg: Message, text: str, as_voice: bool) -> None:
    tags, urls = extract_tags_and_urls(text)
    wait = await msg.answer("Режу чопы, ищу звуки в сети и перегружаю микс...")
    ext = ".ogg" if as_voice else ".mp3"

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / f"track{ext}"
        try:
            caption = await build_track(tags, urls, out, as_voice=as_voice)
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
