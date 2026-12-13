import asyncio
import random
import re
import tempfile
from pathlib import Path

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import CallbackQuery, FSInputFile, InlineKeyboardButton, InlineKeyboardMarkup, Message

from audio_analyzer import learn_from_all_refs, normalize_to_mono_wav
from config import (
    ABSURD_POOL,
    ASSOCIATIONS,
    BOT_TOKEN,
    REF_PROFILE_FILE,
    REFS_DIR,
    USER_COVERS,
    USER_LAST_TRACK,
    VOICETAG_FX_MAP,
    VOICE_STYLES,
    get_user_cfg,
    load_json_file,
    update_user_cfg,
)
from sound_engine import (
    build_composition,
    expand_presets_and_queries,
    list_ref_tracks,
    list_user_samples,
    list_user_voicetags,
    process_voicetag_file,
    run_ff,
    synth_tts_voicetag_mp3,
)
from web_audio import auto_seed_style_references, scrape_web_audio


def get_user_cover_path(user_id: int) -> Path | None:
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        p = USER_COVERS / f"{user_id}{ext}"
        if p.exists():
            return p
    return None


def sanitize_filename(name: str, fallback: str = "track") -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name).strip()
    return cleaned[:60] if cleaned else fallback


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
        f"Бас: {cfg['bass_db']:+.1f} dB | Хаос: {cfg['chaos']:.1f} | Агрессия: {cfg['aggression']:.2f}\n\n"
        "• Стили: `rory` (Rory in early 20s), `devi` (Devi McCallion), `hybrid`, `blackdresses`, `jane`, `aphex`, `hypnotic`\n"
        "• Ассоциации: `жесть`, `агрессия`, `гипноз`, `истерика`, `абсурд`, `ломка`, `стекло`, `кровь`, `кислота`, `паника`\n"
        "• `/seedrefs` — авто-подтянуть и проанализировать звуки в стиле Rory x Devi в папку референсов\n"
        "• `/assoc <ассоциация>` — подобрать звуки по ассоциации (включая `mans orgasm`) и сохранить в ассоц-библиотеку\n"
        "• `/track [теги]` — собрать жёсткий трек 1:05–2:50 (допиши `mp3` для MP3)\n"
        "• `/studio` или `/discuss` — живое обсуждение с пробными отрезками (`/done` — собрать полный трек, `/resetstudio` — очистить)\n"
        "• `/saytag <голос> <текст>` — озвучить войстег (`cold`, `witch`, `cyber`, `deep`, `hyper`, `whisper`)\n"
        "• `/voicetag` и `/tagfx <эффекты>` — редактор войстегов (в самом начале трека)\n"
        "• `/tomp3` или `/mp3meta Название | Исполнитель` — MP3 с тегами и вшитой обложкой (фото в чат задаёт обложку)"
    )


@dp.message(Command("seedrefs"))
async def cmd_seedrefs(msg: Message) -> None:
    wait = await msg.answer("Подтягиваю и анализирую открытые звуки по вайбу Rory x Devi в референсы...")
    try:
        prof = await auto_seed_style_references()
        await msg.answer(
            f"Готово! Референсов в базе: {prof.get('count', 0)}, проанализировано: {prof.get('analyzed', 0)}\n"
            f"• Средний BPM: ~{prof.get('avg_bpm', 146)}\n"
            f"• Агрессия: {prof.get('aggression', 0.92)}\n"
            f"• Яркость спектра: {prof.get('brightness', 1.2)}"
        )
    finally:
        try:
            await wait.delete()
        except Exception:
            pass


@dp.message(Command("assoc"))
async def cmd_assoc(msg: Message) -> None:
    uid = msg.from_user.id
    raw = (msg.text or "").split(maxsplit=1)
    assoc_word = raw[1].strip().lower() if len(raw) > 1 and raw[1].strip() else random.choice(list(ASSOCIATIONS.keys()))

    _, assoc_q = expand_presets_and_queries([assoc_word])
    search_queries = list(dict.fromkeys(assoc_q + ["mans orgasm", "male groan"]))
    wait = await msg.answer(f"Подбираю звуки по ассоциации «{assoc_word}» и сохраняю в ассоц-библиотеку...")

    saved_items: list[dict] = []
    assoc_dir = Path("bot_data/user_samples") / str(uid) / "assoc_lib"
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

        preview_ogg = tdir / "prev_assoc.ogg"
        await asyncio.to_thread(run_ff, ["-i", saved_items[0]["file"], "-c:a", "libopus", "-b:a", "128k", str(preview_ogg)])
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
    prompt = " ".join(cfg["studio_notes"]) if cfg["studio_notes"] else "rory devi hybrid mans orgasm"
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
    tdir_user = Path("bot_data/user_voicetags") / str(uid)
    tdir_user.mkdir(parents=True, exist_ok=True)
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
            await msg.answer("В базе референсов пока пусто. Отправь аудио с подписью `ref` или вызови `/seedrefs`.")
        else:
            await msg.answer(
                f"Профиль обновлён по {prof['count']} референсам:\n"
                f"• Ориентир BPM: ~{prof.get('avg_bpm', 146)}\n"
                f"• Агрессия: {prof.get('aggression', 0.92)}\n"
                f"• Яркость спектра: {prof.get('brightness', 1.2)}"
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
            await msg.answer(f"По запросу «{query}» ничего не нашлось, попробуй другой тег (например: `mans orgasm`, `male groan`, `noise rock`).")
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
    await generate_and_reply(cb.message, "rory devi hybrid mans orgasm", as_voice=True, full_song=True, user_id=cb.from_user.id)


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
        "Например: `glass static | rory x devi`\n"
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
        tdir = Path("bot_data/user_voicetags") / str(uid)
        tdir.mkdir(parents=True, exist_ok=True)
        dest = tdir / f"tag_{orig_name}_{random.randint(10, 99)}{ext}"
        await bot.download(file_id, destination=dest)
        total_tags = len(list_user_voicetags(uid))
        update_user_cfg(uid, active_tag=total_tags)
        await msg.answer(f"Сохранил войстег #{total_tags} и поставил в начало треков! Редактор: /voicetag или /tagfx")
    else:
        udir = Path("bot_data/user_samples") / str(uid)
        udir.mkdir(parents=True, exist_ok=True)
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

    wait = await msg.answer("Собираю жёсткий трек (1:05–2:50) в стиле Rory x Devi с гипнозом, взрывами и семплами...")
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

        wait = await msg.answer("Принял правку, кручу пробный отрезок в стиле Rory x Devi...")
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
                    f"Записал: «{txt}». Подкрутил жёсткость, гипноз и семплы под Rory x Devi.",
                    f"Отрезок: {info}",
                ]
                if net_q:
                    reply_lines.append(f"Из сети подключено: {', '.join(net_q[-3:])}.")
                reply_lines.append("Кидай ещё правки или пиши `/done` для сборки полного трека (1:05–2:50).")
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
