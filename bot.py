import asyncio
import os
import random
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import FSInputFile, Message

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
SAMPLES_DIR = Path("samples")
SAMPLES_DIR.mkdir(exist_ok=True)

SAMPLE_RATE = 44100

GENRES = {
    "ambient": {"bpm": (60, 85), "arp": 0.25, "dist": 1.2, "crush": 16},
    "hyperpop": {"bpm": (145, 185), "arp": 0.95, "dist": 6.5, "crush": 6},
    "noise": {"bpm": (90, 160), "arp": 0.5, "dist": 9.0, "crush": 4},
    "glitch": {"bpm": (120, 175), "arp": 0.85, "dist": 4.5, "crush": 7},
    "nature": {"bpm": (65, 95), "arp": 0.15, "dist": 1.0, "crush": 16},
}


def smooth_lowpass(signal: np.ndarray, window_size: int) -> np.ndarray:
    w = max(1, min(window_size, len(signal)))
    if w == 1:
        return signal
    kernel = np.ones(w, dtype=np.float64) / w
    return np.convolve(signal, kernel, mode="same")


def synth_pad(duration: float, base_freq: float) -> np.ndarray:
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    ratios = [1.0, 1.5, 1.8, 2.0]
    pad = np.zeros_like(t)
    for idx, r in enumerate(ratios):
        lfo = 0.5 + 0.5 * np.sin(2 * np.pi * random.uniform(0.08, 0.25) * t + idx)
        pad += np.sin(2 * np.pi * base_freq * r * t) * (0.15 + 0.25 * lfo)
    env = np.sin(np.pi * np.clip(t / duration, 0, 1)) ** 0.7
    return smooth_lowpass(pad * env, random.randint(25, 90))


def synth_beat(duration: float, bpm: int, arp_prob: float, dist: float, crush: int) -> np.ndarray:
    total = int(SAMPLE_RATE * duration)
    out = np.zeros(total, dtype=np.float64)
    step_sec = (60.0 / bpm) / 4.0
    step_n = max(1, int(SAMPLE_RATE * step_sec))
    notes = [48, 51, 55, 58, 60, 63, 67, 70, 72]

    steps = int(np.ceil(duration / step_sec))
    for i in range(steps):
        s = i * step_n
        if s >= total:
            break
        e = min(total, s + step_n)
        n = e - s
        t = np.linspace(0, n / SAMPLE_RATE, n, endpoint=False)

        if i % 4 == 0 or random.random() < 0.2:
            f_start = random.uniform(130, 210)
            f_end = random.uniform(38, 56)
            sweep = f_end + (f_start - f_end) * np.exp(-t * 28.0)
            phase = 2 * np.pi * np.cumsum(sweep) / SAMPLE_RATE
            out[s:e] += np.tanh(np.sin(phase) * 3.5) * np.exp(-t * 9.0) * 0.55

        if i % 2 == 1 and random.random() < 0.7:
            noise = np.random.uniform(-1, 1, size=n)
            out[s:e] += smooth_lowpass(noise, random.randint(2, 8)) * np.exp(-t * 50.0) * 0.25

        if random.random() < arp_prob:
            midi = random.choice(notes) + random.choice([0, 0, 12])
            freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
            saw = 2.0 * (t * freq - np.floor(0.5 + t * freq))
            out[s:e] += saw * np.exp(-t * random.uniform(8, 20)) * 0.3

    out = np.tanh(out * dist)
    levels = max(2, 2 ** crush)
    return np.round(out * levels) / levels


def save_wav(path: Path, data: np.ndarray) -> None:
    peak = np.max(np.abs(data))
    norm = (data / peak * 0.85) if peak > 0 else data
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


def pick_sample() -> Path | None:
    files = [
        p for p in SAMPLES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".wav", ".mp3", ".ogg", ".m4a"}
    ]
    return random.choice(files) if files else None


def render_track(tags: list[str], out_path: Path, as_voice: bool) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        dur = random.uniform(6.0, 12.0)
        chosen = [g for g in tags if g in GENRES] or random.sample(list(GENRES.keys()), k=2)
        extra = [t for t in tags if t not in GENRES]

        bpm = int(np.mean([random.randint(*GENRES[g]["bpm"]) for g in chosen]))
        arp = float(np.mean([GENRES[g]["arp"] for g in chosen]))
        dist = float(np.mean([GENRES[g]["dist"] for g in chosen]))
        crush = int(np.mean([GENRES[g]["crush"] for g in chosen]))

        base_freq = random.choice([110.0, 130.81, 146.83, 164.81])
        mix = synth_pad(dur, base_freq) * 0.65 + synth_beat(dur, bpm, arp, dist, crush) * 0.75

        raw_wav = tdir / "raw.wav"
        save_wav(raw_wav, mix)

        proc_wav = tdir / "proc.wav"
        sample = pick_sample()

        if sample is not None:
            cut_wav = tdir / "cut.wav"
            pitch = random.uniform(0.65, 1.5)
            run_ff([
                "-ss", f"{random.uniform(0, 1.0):.2f}",
                "-t", f"{random.uniform(0.3, 1.4):.2f}",
                "-i", str(sample),
                "-af", f"asetrate={int(SAMPLE_RATE * pitch)},aresample={SAMPLE_RATE}",
                str(cut_wav),
            ])
            delay_ms = int(random.uniform(0.4, max(0.8, dur - 1.5)) * 1000)
            run_ff([
                "-i", str(raw_wav),
                "-i", str(cut_wav),
                "-filter_complex",
                f"[1:a]adelay={delay_ms}|{delay_ms},volume=0.9[s];[0:a][s]amix=inputs=2:duration=first,aecho=0.5:0.5:130:0.25",
                str(proc_wav),
            ])
        else:
            run_ff([
                "-i", str(raw_wav),
                "-af", "aecho=0.55:0.6:140:0.3,flanger",
                str(proc_wav),
            ])

        if as_voice:
            run_ff(["-i", str(proc_wav), "-c:a", "libopus", "-b:a", "96k", str(out_path)])
        else:
            run_ff(["-i", str(proc_wav), "-c:a", "libmp3lame", "-q:a", "2", str(out_path)])

    label = ", ".join(chosen + extra)
    return f"bpm ~{bpm} | {label} | {dur:.1f}с"


dp = Dispatcher()


@dp.message(Command("start", "help"))
async def start_cmd(msg: Message) -> None:
    await msg.answer(
        "Кидай слова через пробел (например: гиперпоп эмбиент дождь)\n"
        "Команды:\n"
        "/sound [теги] — голосовое\n"
        "/mp3 [теги] — файл MP3"
    )


async def send_gen(msg: Message, tags: list[str], as_voice: bool) -> None:
    wait = await msg.answer("Генерю рандомный звук...")
    ext = ".ogg" if as_voice else ".mp3"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / f"out{ext}"
        try:
            caption = await asyncio.to_thread(render_track, tags, out, as_voice)
            file_obj = FSInputFile(out)
            if as_voice:
                await msg.answer_voice(file_obj, caption=caption)
            else:
                await msg.answer_audio(file_obj, caption=caption)
        except Exception as e:
            await msg.answer(f"Ошибка: {e}")
        finally:
            await wait.delete()


@dp.message(Command("sound"))
async def sound_cmd(msg: Message) -> None:
    tags = [w.lower() for w in (msg.text or "").split()[1:]]
    await send_gen(msg, tags, as_voice=True)


@dp.message(Command("mp3"))
async def mp3_cmd(msg: Message) -> None:
    tags = [w.lower() for w in (msg.text or "").split()[1:]]
    await send_gen(msg, tags, as_voice=False)


@dp.message(F.text & ~F.text.startswith("/"))
async def free_cmd(msg: Message) -> None:
    tags = [w.lower() for w in (msg.text or "").split()[:5]]
    await send_gen(msg, tags, as_voice=True)


async def main() -> None:
    if not BOT_TOKEN:
        raise RuntimeError("Не задан BOT_TOKEN")
    bot = Bot(token=BOT_TOKEN)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
