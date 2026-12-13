import hashlib
import random
import re
from pathlib import Path
from urllib.parse import quote

import aiohttp

from audio_analyzer import learn_from_all_refs, normalize_to_mono_wav
from config import REFS_DIR, USER_AGENT, WEB_CACHE_DIR


async def search_web_audio_links(query: str, limit: int = 10) -> list[str]:
    q = quote(query)
    pages = [
        f"https://freesound.org/search/?q={q}",
        f"https://commons.wikimedia.org/w/index.php?search={q}+filetype:audio&title=Special:MediaSearch&type=audio",
        f"https://archive.org/search?query={q}+AND+mediatype:audio",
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
                            r'https?://[^\s"\'<>]+?\.(?:mp3|ogg|wav|flac)(?:\?[^\s"\'<>]*)?',
                            html,
                            flags=re.IGNORECASE,
                        )
                        for item in found:
                            low = item.lower()
                            if not any(bad in low for bad in ("icon", "logo", "sprite", "beep", "thumb")) and item not in links:
                                links.append(item)
                except Exception:
                    continue
    except Exception:
        return []
    random.shuffle(links)
    return links[:limit]


async def scrape_web_audio(query: str, dest_path: Path) -> bool:
    cache_key = hashlib.md5(query.lower().strip().encode("utf-8")).hexdigest()
    cached = WEB_CACHE_DIR / f"{cache_key}.bin"
    if cached.exists() and cached.stat().st_size > 5000:
        dest_path.write_bytes(cached.read_bytes())
        return True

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
                                cached.write_bytes(raw)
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


async def auto_seed_style_references() -> dict:
    """Подтягивает открытые аудиофрагменты под вайб Rory in early 20s / Devi McCallion в папку референсов и анализирует их."""
    existing = list(REFS_DIR.iterdir())
    if len(existing) >= 4:
        return learn_from_all_refs()

    seed_queries = [
        "rory in early 20s",
        "devi mccallion",
        "noise rock distorted synth",
        "glitch percussion industrial",
    ]
    added = 0
    for idx, q in enumerate(seed_queries):
        tmp_raw = WEB_CACHE_DIR / f"seed_{idx}.bin"
        wav_ref = REFS_DIR / f"auto_ref_{idx}_{random.randint(10, 99)}.wav"
        if await scrape_web_audio(q, tmp_raw):
            if normalize_to_mono_wav(tmp_raw, wav_ref, target_dur=12.0):
                added += 1
    return learn_from_all_refs() if (added > 0 or existing) else {"count": 0}
