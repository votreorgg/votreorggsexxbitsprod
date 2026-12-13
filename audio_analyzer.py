import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from config import REF_PROFILE_FILE, REFS_DIR, SAMPLE_RATE, save_json_file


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


def load_wav_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float64) / 32768.0
        if wf.getnchannels() > 1:
            arr = arr.reshape(-1, wf.getnchannels()).mean(axis=1)
        return arr


def save_wav(path: Path, data: np.ndarray) -> None:
    peak = float(np.max(np.abs(data))) if len(data) > 0 else 0.0
    norm = (data / peak * 0.92) if peak > 0 else data
    pcm = (np.clip(norm, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def band_energy(sig: np.ndarray, low_hz: float, high_hz: float | None) -> float:
    if len(sig) < 64:
        return 0.0
    nyq = SAMPLE_RATE * 0.5
    lo = max(20.0, min(low_hz, nyq * 0.95))
    if high_hz is not None:
        hi = max(lo + 50.0, min(high_hz, nyq * 0.98))
        sos = butter(3, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    else:
        sos = butter(3, lo / nyq, btype="highpass", output="sos")
    filtered = sosfilt(sos, sig)
    return float(np.mean(filtered ** 2))


def analyze_single_audio(path: Path) -> dict:
    """Анализирует темп, низ, агрессию, яркость и плотность атак трека или семпла."""
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "probe.wav"
        if not normalize_to_mono_wav(path, wav, target_dur=14.0):
            return {"ok": False}
        sig = load_wav_mono(wav)
        if len(sig) < SAMPLE_RATE:
            return {"ok": False}

        low_e = band_energy(sig, 25.0, 180.0)
        mid_e = band_energy(sig, 250.0, 2800.0)
        high_e = band_energy(sig, 3200.0, None)

        rms = float(np.sqrt(np.mean(sig ** 2)) + 1e-6)
        peak = float(np.max(np.abs(sig)))
        crest = peak / rms

        # Плотность атак / сбивок через разность огибающей
        env = np.abs(sosfilt(butter(2, 35.0 / (SAMPLE_RATE * 0.5), btype="lowpass", output="sos"), sig))
        diff_env = np.maximum(0.0, np.diff(env))
        transient_density = float(np.mean(diff_env > (np.mean(diff_env) + 1.4 * np.std(diff_env))) * SAMPLE_RATE)

        hop = SAMPLE_RATE // 20
        frames = [float(np.mean(env[i : i + hop])) for i in range(0, len(env) - hop, hop)]
        thr = float(np.mean(frames) * 1.25) if frames else 0.0
        peaks = sum(
            1
            for i in range(1, len(frames) - 1)
            if frames[i] > frames[i - 1] and frames[i] > frames[i + 1] and frames[i] > thr
        )
        dur_sec = max(1.0, len(sig) / SAMPLE_RATE)
        est_bpm = int(np.clip((peaks / dur_sec) * 60.0, 105, 182))

        brightness = float(np.clip((high_e + mid_e * 0.5) / (low_e + 1e-7), 0.1, 4.0))
        aggression_score = float(np.clip(0.35 * (crest / 5.0) + 0.35 * (brightness / 1.8) + 0.30 * min(1.0, transient_density / 18.0), 0.25, 1.0))

        return {
            "ok": True,
            "bpm": est_bpm,
            "low_e": low_e,
            "mid_e": mid_e,
            "high_e": high_e,
            "brightness": round(brightness, 2),
            "transient_density": round(transient_density, 2),
            "aggression": round(aggression_score, 2),
            "sub_heavy": low_e > (mid_e * 0.75),
        }


def learn_from_all_refs() -> dict:
    """Анализирует все треки в папке референсов и сохраняет усреднённый профиль."""
    refs = sorted([p for p in REFS_DIR.iterdir() if p.is_file()])
    if not refs:
        return {"count": 0}

    metrics: list[dict] = []
    for rpath in refs[:16]:
        res = analyze_single_audio(rpath)
        if res.get("ok"):
            metrics.append(res)

    if not metrics:
        return {"count": len(refs), "avg_bpm": 146, "aggression": 0.92, "brightness": 1.3, "sub_heavy": True}

    profile = {
        "count": len(refs),
        "analyzed": len(metrics),
        "avg_bpm": int(np.mean([m["bpm"] for m in metrics])),
        "aggression": round(float(np.mean([m["aggression"] for m in metrics])), 2),
        "brightness": round(float(np.mean([m["brightness"] for m in metrics])), 2),
        "transient_density": round(float(np.mean([m["transient_density"] for m in metrics])), 2),
        "sub_heavy": bool(np.mean([1.0 if m["sub_heavy"] else 0.0 for m in metrics]) >= 0.5),
    }
    save_json_file(REF_PROFILE_FILE, profile)
    return profile
