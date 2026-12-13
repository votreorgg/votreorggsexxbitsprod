import json
import os
from pathlib import Path

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
SAMPLE_RATE = 44100
USER_AGENT = "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15"

BASE_DATA = Path("bot_data")
USER_SAMPLES_ROOT = BASE_DATA / "user_samples"
USER_TAGS_ROOT = BASE_DATA / "user_voicetags"
USER_LAST_TRACK = BASE_DATA / "last_tracks"
USER_COVERS = BASE_DATA / "covers"
REFS_DIR = BASE_DATA / "refs"
WEB_CACHE_DIR = BASE_DATA / "web_cache"
STATE_FILE = BASE_DATA / "user_state.json"
REF_PROFILE_FILE = BASE_DATA / "ref_profile.json"

for d in (
    BASE_DATA,
    USER_SAMPLES_ROOT,
    USER_TAGS_ROOT,
    USER_LAST_TRACK,
    USER_COVERS,
    REFS_DIR,
    WEB_CACHE_DIR,
):
    d.mkdir(parents=True, exist_ok=True)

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

# Агрессивные пресеты на стыке Rory in early 20s, Devi McCallion и смежных жёстких сцен
ARTIST_PRESETS = {
    "rory": {
        "bpm": (136, 174),
        "drive": 9.2,
        "crush": 6,
        "stutter": 0.85,
        "hypnosis": 0.92,
        "aggression": 0.95,
        "bass_types": ["saw_rip", "oct_grind", "fm_shred", "sub_slam"],
        "kick_types": ["slam_kick", "hard_punch", "ring_kick"],
        "web_tags": [
            "rory in early 20s",
            "noise rock",
            "distorted synth",
            "glitch percussion",
            "male groan",
            "mans orgasm",
        ],
    },
    "devi": {
        "bpm": (128, 164),
        "drive": 8.8,
        "crush": 6,
        "stutter": 0.78,
        "hypnosis": 0.96,
        "aggression": 0.90,
        "bass_types": ["fm_shred", "saw_rip", "sub_slam", "oct_grind"],
        "kick_types": ["hard_punch", "slam_kick", "ring_kick"],
        "web_tags": [
            "devi mccallion",
            "hyperpop synth",
            "distorted bass",
            "mans orgasm",
            "male groan",
            "hypnotic drone",
        ],
    },
    "hybrid": {
        "bpm": (134, 170),
        "drive": 9.4,
        "crush": 5,
        "stutter": 0.84,
        "hypnosis": 0.95,
        "aggression": 0.96,
        "bass_types": ["saw_rip", "fm_shred", "oct_grind", "sub_slam"],
        "kick_types": ["slam_kick", "hard_punch", "ring_kick"],
        "web_tags": [
            "rory in early 20s",
            "devi mccallion",
            "industrial noise",
            "mans orgasm",
            "male groan",
            "metallic hit",
        ],
    },
    "blackdresses": {
        "bpm": (118, 152),
        "drive": 9.6,
        "crush": 5,
        "stutter": 0.72,
        "hypnosis": 0.90,
        "aggression": 0.94,
        "bass_types": ["fm_shred", "sub_slam", "saw_rip"],
        "kick_types": ["slam_kick", "hard_punch"],
        "web_tags": ["scream", "metal clang", "distorted bass", "mans orgasm", "male groan"],
    },
    "jane": {
        "bpm": (132, 166),
        "drive": 8.6,
        "crush": 6,
        "stutter": 0.80,
        "hypnosis": 0.95,
        "aggression": 0.88,
        "bass_types": ["oct_grind", "saw_rip", "sub_slam"],
        "kick_types": ["hard_punch", "ring_kick"],
        "web_tags": ["shoegaze", "vocal chop", "distorted synth", "mans orgasm", "moan"],
    },
    "aphex": {
        "bpm": (135, 176),
        "drive": 8.9,
        "crush": 6,
        "stutter": 0.92,
        "hypnosis": 0.97,
        "aggression": 0.93,
        "bass_types": ["fm_shred", "oct_grind", "saw_rip"],
        "kick_types": ["ring_kick", "hard_punch", "slam_kick"],
        "web_tags": ["modular synth", "metallic click", "weird laugh", "mans orgasm", "male groan"],
    },
    "hypnotic": {
        "bpm": (116, 146),
        "drive": 7.6,
        "crush": 7,
        "stutter": 0.65,
        "hypnosis": 1.0,
        "aggression": 0.80,
        "bass_types": ["sub_slam", "oct_grind", "saw_rip"],
        "kick_types": ["slam_kick", "hard_punch"],
        "web_tags": ["hypnotic drone", "mans orgasm", "male groan", "whisper", "binaural"],
    },
}

ASSOCIATIONS = {
    "жесть": {"preset": "hybrid", "tags": ["industrial noise", "metal clang", "mans orgasm", "male groan", "scream"]},
    "агрессия": {"preset": "rory", "tags": ["noise rock", "distorted synth", "mans orgasm", "male groan", "glitch"]},
    "гипноз": {"preset": "hypnotic", "tags": ["hypnotic drone", "mans orgasm", "male groan", "whisper", "binaural"]},
    "истерика": {"preset": "devi", "tags": ["mans orgasm", "manic laugh", "scream", "male groan", "glitch"]},
    "абсурд": {"preset": "hybrid", "tags": ["mans orgasm", "weird laugh", "male groan", "moan", "gasp", "modular"]},
    "ломка": {"preset": "rory", "tags": ["glitch noise", "scream", "mans orgasm", "male groan", "industrial"]},
    "стекло": {"preset": "devi", "tags": ["metallic click", "bell synth", "mans orgasm", "high pitch"]},
    "кровь": {"preset": "blackdresses", "tags": ["scream", "mans orgasm", "male groan", "distortion", "gasp"]},
    "кислота": {"preset": "aphex", "tags": ["acid synth", "modular synth", "mans orgasm", "weird laugh"]},
    "паника": {"preset": "hybrid", "tags": ["glitch noise", "scream", "mans orgasm", "gasp", "manic laugh"]},
    "клуб": {"preset": "devi", "tags": ["mans orgasm", "moan", "male groan", "club gasp", "sub drop"]},
    "секс": {"preset": "devi", "tags": ["mans orgasm", "moan", "male groan", "heavy breathing", "gasp"]},
    "ночь": {"preset": "hypnotic", "tags": ["dark drone", "sigh", "mans orgasm", "male groan", "tape hiss"]},
}

HYPNOTIC_PROGRESSIONS = [
    [[0, 3, 7, 10, 14], [5, 8, 12, 15, 19], [3, 7, 10, 14, 17], [8, 12, 15, 19, 22]],
    [[0, 4, 7, 11, 14], [-3, 0, 4, 7, 11], [-7, -3, 0, 4, 7], [-5, 0, 2, 7, 12]],
    [[0, 7, 10, 14, 17], [-2, 5, 8, 12, 15], [-4, 3, 7, 10, 14], [-5, 2, 5, 11, 14]],
    [[0, 3, 6, 10, 13], [1, 4, 7, 11, 14], [6, 9, 12, 16, 19], [5, 8, 11, 15, 18]],
]

ABSURD_POOL = [
    "mans orgasm",
    "male groan",
    "moan",
    "heavy breathing",
    "weird laugh",
    "gasp",
    "scream",
    "hypnotic drone",
    "metallic click",
    "industrial noise",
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
        "bass_db": float(cfg.get("bass_db", 2.5)),
        "chaos": float(cfg.get("chaos", 1.45)),
        "aggression": float(cfg.get("aggression", 0.92)),
        "studio_active": bool(cfg.get("studio_active", False)),
        "studio_notes": cfg.get("studio_notes", []),
        "studio_net_queries": cfg.get("studio_net_queries", []),
        "assoc_library": cfg.get("assoc_library", []),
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
