"""Voice-call mode: the closest thing to a live ChatGPT-style call that a
Telegram bot can do.

Telegram bots cannot join a real voice call, so this is a continuous
voice conversation instead: the student taps «🎙️ مكالمة صوتية», the bot
greets him with a voice note, then every voice note he sends is understood
by Gemini (same GEMINI_API_KEY already used by the rest of the bot), answered
with a short Egyptian-Arabic reply, and spoken back as a voice note
(Gemini TTS natural female voice, edge-tts fallback) with the reply text
underneath. The conversation
keeps context until he ends the call or goes idle.

Outside call mode nothing changes: the message handler only acts while a
call is active in ``context.user_data`` and otherwise returns quietly, so
the existing voice handling keeps working exactly as before.

No secrets are stored here; the Gemini key comes from the environment only.
"""
import asyncio
import base64
import io
import json
import logging
import os
import time

from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Update,
    WebAppInfo,
)
from telegram.ext import (
    ApplicationHandlerStop,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from shared import esc, style_card, style_quote

log = logging.getLogger("voice-call")

# --- Limits (safety / cost) -------------------------------------------------
MAX_VOICE_SECONDS = 60          # longest single voice note we will process
MAX_VOICE_BYTES = 5 * 1024 * 1024
MAX_EXCHANGES = 20              # student turns per call
IDLE_TIMEOUT_SECONDS = 10 * 60  # call ends itself after this much silence
HISTORY_TURNS = 6               # exchanges kept as conversation context
MAX_REPLY_CHARS = 600           # spoken replies stay short

GREETING = (
    "أهلاً بيك! أنا معاك في مكالمة صوتية. "
    "ابعتلي فويس بسؤالك أو اللي واقف معاك في المذاكرة، وأنا أرد عليك بفويس على طول."
)
# Primary: Gemini TTS (natural, human-like). Leda is a youthful female
# prebuilt voice; the model speaks Egyptian Arabic (ar-EG).
GEMINI_TTS_MODEL = (os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts").strip()
                    or "gemini-3.8-flash-tts")
GEMINI_TTS_VOICE = (os.getenv("VOICE_CALL_GEMINI_VOICE", "Leda").strip()
                    or "Leda")
# Fallback: edge-tts with a lighter female voice, so the call never breaks
# if Gemini TTS is unavailable. VOICE_CALL_TTS_VOICE can override it.
TTS_VOICE = (os.getenv("VOICE_CALL_TTS_VOICE", "ar-LB-LaylaNeural").strip()
             or "ar-LB-LaylaNeural")

SYSTEM_PROMPT = (
    "أنت مساعد مذاكرة صوتي لطالب في الصف الأول الثانوي في مصر. "
    "بتتكلم معاه في مكالمة صوتية، فخلي ردك قصير وبسيط وبالعربي المصري، "
    "مناسب إنه يتقال بصوت عالي: جملتين أو تلاتة بالكتير، من غير قوائم "
    "ولا رموز ولا إيموجي ولا عناوين. اشرح الفكرة ببساطة، ولو السؤال "
    "محتاج خطوات قول أول خطوة واسأله يكمل معاك. لو الكلام مش واضح، "
    "اطلب منه يعيده بهدوء. خليك مشجع وودود."
)

# Mini App call situations (the chips on the Mini App page). Unknown values
# fall back to the plain prompt, so old clients keep working.
SCENARIOS = {
    "explain": "الطالب اختار موقف شرح درس: اشرح له خطوة خطوة واسأله بعد كل جزء إذا فهم.",
    "qa": "الطالب اختار موقف أسئلة وأجوبة: جاوب سؤاله مباشرة وباختصار، وبعدها اسأله سؤال صغير يختبر فهمه.",
    "revision": "الطالب اختار مراجعة قبل الامتحان: ركز على أهم النقاط اللي بتيجي في الامتحان واسأله أسئلة سريعة واحد واحد.",
    "free": "الطالب اختار محادثة حرة: اتكلم معاه بود عن مذاكرته ويومه، وشجعه من غير ما تفرض درس.",
}


def scenario_prompt(scenario=None, subject=None):
    """System prompt for a Mini App situation (+ optional subject)."""
    prompt = SYSTEM_PROMPT
    extra = SCENARIOS.get(str(scenario or "").strip())
    if extra:
        prompt += " " + extra
    subject = str(subject or "").strip()[:60]
    if subject:
        prompt += f" المادة اللي بيتكلم فيها دلوقتي هي {subject} في الصف الأول الثانوي."
    return prompt


def mini_app_url():
    """Public HTTPS URL of the voice-call Mini App, if configured.

    Set MINI_APP_URL in the hosting environment once miniapp_server.py is
    deployed behind HTTPS. Without it the bot keeps the voice-note call.
    """
    url = os.getenv("MINI_APP_URL", "").strip()
    return url if url.startswith("https://") else ""


# --- Call state --------------------------------------------------------------
def _call_state(context):
    return context.user_data.get("voice_call")


def _start_state(context):
    state = {
        "started_at": time.time(),
        "last_activity": time.time(),
        "exchanges": 0,
        "history": [],  # [{"user": str, "bot": str}, ...]
        "busy": False,
    }
    context.user_data["voice_call"] = state
    return state


def _end_state(context):
    context.user_data.pop("voice_call", None)


def _is_expired(state, now=None):
    now = time.time() if now is None else now
    return now - state.get("last_activity", 0) > IDLE_TIMEOUT_SECONDS


def end_keyboard():
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("📞 إنهاء المكالمة", callback_data="voicecall:end")]]
    )


# --- External services (injectable for tests) --------------------------------
async def gemini_understand(audio_bytes, mime_type, history, api_key=None,
                            model=None, client_factory=None,
                            scenario=None, subject=None):
    """Send the student's voice (+ context) to Gemini; return (transcript, reply).

    Raises RuntimeError with a short Arabic reason on any failure so callers
    can show a polite message instead of crashing.
    """
    api_key = (api_key if api_key is not None
               else os.getenv("GEMINI_API_KEY", "")).strip()
    if not api_key:
        raise RuntimeError("no_key")
    model = (model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")).strip()

    context_lines = []
    for turn in history[-HISTORY_TURNS:]:
        context_lines.append(f"الطالب قال: {turn['user']}")
        context_lines.append(f"أنت رديت: {turn['bot']}")
    prompt = scenario_prompt(scenario, subject)
    if context_lines:
        prompt += "\n\nسياق المكالمة لحد دلوقتي:\n" + "\n".join(context_lines)
    prompt += (
        "\n\nاسمع الفويس اللي جاي ورد عليه. "
        "ارجع JSON بس بالشكل ده: "
        '{"transcript": "اللي قاله الطالب بالنص", "reply": "ردك القصير"}'
    )

    payload = {
        "contents": [{
            "role": "user",
            "parts": [
                {"text": prompt},
                {"inline_data": {
                    "mime_type": mime_type or "audio/ogg",
                    "data": base64.b64encode(audio_bytes).decode("ascii"),
                }},
            ],
        }],
        "generationConfig": {
            "temperature": 0.6,
            "maxOutputTokens": 600,
            "responseMimeType": "application/json",
        },
    }
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{model}:generateContent")

    if client_factory is None:
        import httpx
        client_factory = lambda: httpx.AsyncClient(timeout=90)  # noqa: E731

    try:
        async with client_factory() as client:
            resp = await client.post(url, headers={"x-goog-api-key": api_key}, json=payload)
            if resp.status_code == 503:
                await asyncio.sleep(2)
                resp = await client.post(url, headers={"x-goog-api-key": api_key}, json=payload)
    except Exception as exc:
        log.warning("Voice-call Gemini request failed: %s", type(exc).__name__)
        raise RuntimeError("service_down") from exc

    if resp.status_code != 200:
        log.warning("Voice-call Gemini HTTP %s", resp.status_code)
        raise RuntimeError("service_down")

    try:
        data = resp.json()
        raw = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(raw.strip().removeprefix("```json")
                            .removesuffix("```").strip())
        transcript = str(parsed.get("transcript", "")).strip()
        reply = str(parsed.get("reply", "")).strip()
    except Exception as exc:
        log.warning("Voice-call Gemini parse failed: %s", type(exc).__name__)
        raise RuntimeError("service_down") from exc

    if not reply:
        raise RuntimeError("service_down")
    return transcript, reply[:MAX_REPLY_CHARS]


async def gemini_reply_text(text, history, api_key=None, model=None,
                            client_factory=None, scenario=None, subject=None):
    """Same as gemini_understand but for a typed message during the call."""
    api_key = (api_key if api_key is not None
               else os.getenv("GEMINI_API_KEY", "")).strip()
    if not api_key:
        raise RuntimeError("no_key")
    model = (model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")).strip()

    contents = []
    for turn in history[-HISTORY_TURNS:]:
        contents.append({"role": "user", "parts": [{"text": turn["user"]}]})
        contents.append({"role": "model", "parts": [{"text": turn["bot"]}]})
    contents.append({"role": "user", "parts": [{"text": text}]})

    payload = {
        "systemInstruction": {"parts": [{"text": scenario_prompt(scenario, subject)}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.6, "maxOutputTokens": 400},
    }
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{model}:generateContent")
    if client_factory is None:
        import httpx
        client_factory = lambda: httpx.AsyncClient(timeout=90)  # noqa: E731
    try:
        async with client_factory() as client:
            resp = await client.post(url, headers={"x-goog-api-key": api_key}, json=payload)
    except Exception as exc:
        log.warning("Voice-call Gemini text request failed: %s", type(exc).__name__)
        raise RuntimeError("service_down") from exc
    if resp.status_code != 200:
        log.warning("Voice-call Gemini text HTTP %s", resp.status_code)
        raise RuntimeError("service_down")
    try:
        data = resp.json()
        reply = data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception as exc:
        raise RuntimeError("service_down") from exc
    if not reply:
        raise RuntimeError("service_down")
    return reply[:MAX_REPLY_CHARS]


def _pcm_to_wav(pcm, sample_rate=24000):
    """Wrap raw 16-bit mono PCM in a WAV container."""
    import wave
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buffer.getvalue()


async def _gemini_tts(text, api_key=None, client_factory=None):
    """Synthesize with Gemini TTS; return WAV bytes or None on any failure."""
    api_key = (api_key if api_key is not None
               else os.getenv("GEMINI_API_KEY", "")).strip()
    if not api_key:
        return None
    payload = {
        "contents": [{
            "role": "user",
            "parts": [{
                "text": text,
                "speechMetadata": {
                    "style": ("natural and warm, like a real friendly phone "
                              "call, relaxed conversational pace"),
                },
            }],
        }],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": GEMINI_TTS_VOICE},
                },
                "languageCode": "ar-EG",
            },
        },
    }
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{GEMINI_TTS_MODEL}:generateContent")
    if client_factory is None:
        import httpx
        client_factory = lambda: httpx.AsyncClient(timeout=30)  # noqa: E731
    try:
        async with client_factory() as client:
            resp = await client.post(url, headers={"x-goog-api-key": api_key}, json=payload)
        if resp.status_code != 200:
            log.warning("Voice-call Gemini TTS HTTP %s", resp.status_code)
            return None
        parts = resp.json()["candidates"][0]["content"]["parts"]
        for part in parts:
            inline = part.get("inlineData") or part.get("inline_data") or {}
            data = inline.get("data")
            if not data:
                continue
            audio = base64.b64decode(data)
            mime = str(inline.get("mimeType")
                       or inline.get("mime_type") or "").lower()
            if audio[:4] == b"RIFF" or "wav" in mime:
                return audio
            if "pcm" in mime or "l16" in mime:
                rate = 24000
                for piece in mime.replace(";", " ").split():
                    if piece.startswith("rate="):
                        rate = int(piece.split("=", 1)[1]) or rate
                return _pcm_to_wav(audio, rate)
            return audio
    except Exception as exc:
        log.warning("Voice-call Gemini TTS failed: %s", type(exc).__name__)
    return None


async def _edge_tts(text, voice=None, communicate_factory=None):
    """Fallback synthesis with edge-tts; return MP3 bytes or None."""
    try:
        if communicate_factory is None:
            import edge_tts
            communicate_factory = edge_tts.Communicate
        communicate = communicate_factory(text, voice or TTS_VOICE)
        buffer = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                buffer.write(chunk["data"])
        return buffer.getvalue() or None
    except Exception as exc:
        log.warning("Voice-call edge TTS failed: %s", type(exc).__name__)
        return None


async def synthesize_speech(text, voice=None, communicate_factory=None,
                            api_key=None, client_factory=None):
    """Turn reply text into audio bytes: Gemini TTS first, edge-tts fallback.

    Gemini returns WAV (natural female voice); the edge-tts fallback returns
    MP3. Returns None only if both fail (caller then sends the text only,
    so the call never breaks because of TTS). ``voice`` overrides the
    edge-tts fallback voice; an injected ``communicate_factory`` (tests)
    forces the edge-tts path only.
    """
    if communicate_factory is None:
        audio = await _gemini_tts(text, api_key=api_key,
                                  client_factory=client_factory)
        if audio:
            return audio
    return await _edge_tts(text, voice=voice,
                           communicate_factory=communicate_factory)


# --- Handlers ------------------------------------------------------------------
async def _send_spoken_reply(message, reply_text, keyboard=None):
    """Send the reply as a voice note with its text underneath.

    Falls back to a plain text message if TTS fails.
    """
    audio = await synthesize_speech(reply_text)
    caption = f"🎙️ {reply_text}"[:1024]
    if audio:
        try:
            await message.reply_voice(
                voice=io.BytesIO(audio), caption=caption,
                reply_markup=keyboard, disable_notification=False,
            )
            return
        except Exception as exc:
            log.warning("Voice-call send_voice failed: %s", type(exc).__name__)
            # Gemini TTS returns WAV, which Telegram may refuse as a voice
            # note; send it as a playable audio file instead of losing it.
            try:
                name = "reply.wav" if audio[:4] == b"RIFF" else "reply.mp3"
                await message.reply_audio(
                    audio=io.BytesIO(audio), filename=name, caption=caption,
                    reply_markup=keyboard, disable_notification=False,
                )
                return
            except Exception as exc2:
                log.warning("Voice-call send_audio failed: %s",
                            type(exc2).__name__)
    await message.reply_text(
        f"🎙️ {esc(reply_text)}", parse_mode="HTML",
        reply_markup=keyboard, disable_notification=False,
    )


def mini_app_keyboard():
    """Live Mini App button + voice-note fallback, or None if not deployed."""
    url = mini_app_url()
    if not url:
        return None
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("🎙️ افتح المكالمة اللايف",
                              web_app=WebAppInfo(url=url))],
        [InlineKeyboardButton("🎧 أو كمل بالفويس نوت هنا",
                              callback_data="voicecall:fallback")],
    ])


async def start_voice_call(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.effective_message
    if update.callback_query:
        await update.callback_query.answer()
    if not message:
        return
    keyboard = mini_app_keyboard()
    if keyboard is not None:
        await message.reply_text(
            style_card(
                "مكالمة صوتية لايف",
                [
                    style_quote("📞 دوس الزر واتكلم بصوتك، وأنا أرد عليك بصوتي على طول."),
                    "🎚️ اختار الموقف والمادة جوه المكالمة: شرح درس، أسئلة، مراجعة قبل الامتحان، أو محادثة حرة.",
                    "🎧 ولو الميكروفون مش شغال عندك، كمل بالفويس نوت من الزر التاني.",
                ],
                theme="study", emoji="🎙️",
            ),
            parse_mode="HTML",
            reply_markup=keyboard,
        )
        return
    await _start_voice_note_call(update, context)


async def _start_voice_note_call(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.effective_message
    if update.callback_query:
        await update.callback_query.answer()
    if not message:
        return
    if not os.getenv("GEMINI_API_KEY", "").strip():
        await message.reply_text(
            style_card(
                "مكالمة صوتية",
                [style_quote(
                    "⚠️ المكالمة الصوتية مش مفعّلة لسه. "
                    "محتاجة ضبط GEMINI_API_KEY في إعدادات الاستضافة."
                )],
                theme="study", emoji="🎙️",
            ),
            parse_mode="HTML",
        )
        return
    _start_state(context)
    await message.reply_text(
        style_card(
            "مكالمة صوتية",
            [
                style_quote("📞 المكالمة بدأت! ابعت فويس وأنا أرد عليك بفويس."),
                "🎙️ اسألني في أي حاجة واقفة معاك في المذاكرة.",
                f"⏱️ كل فويس لحد {MAX_VOICE_SECONDS} ثانية، "
                f"والمكالمة لحد {MAX_EXCHANGES} تبادل.",
                "📞 دوس «إنهاء المكالمة» لما تخلص.",
            ],
            theme="study", emoji="🎙️",
        ),
        parse_mode="HTML",
        reply_markup=end_keyboard(),
    )
    await _send_spoken_reply(message, GREETING, keyboard=end_keyboard())


async def end_voice_call(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.effective_message
    if update.callback_query:
        await update.callback_query.answer()
    state = _call_state(context)
    _end_state(context)
    if not message:
        return
    exchanges = state.get("exchanges", 0) if state else 0
    text = "📞 المكالمة خلصت. بالتوفيق في مذاكرتك! 💪"
    if exchanges:
        text = f"📞 المكالمة خلصت بعد {exchanges} تبادل. بالتوفيق في مذاكرتك! 💪"
    await message.reply_text(
        style_card("مكالمة صوتية", [style_quote(text)],
                   theme="study", emoji="🎙️"),
        parse_mode="HTML",
    )


async def voice_call_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle a voice/text message while a call is active.

    Registered in an early handler group; when no call is active it returns
    quietly so every existing handler behaves exactly as before. When it
    does handle the message it stops further handling.
    """
    state = _call_state(context)
    if not state:
        return
    message = update.effective_message
    if not message:
        return

    if _is_expired(state):
        _end_state(context)
        await message.reply_text(
            "📞 المكالمة انتهت عشان عدّى وقت من غير كلام. "
            "دوس «🎙️ مكالمة صوتية» لو عايز تبدأ واحدة جديدة."
        )
        raise ApplicationHandlerStop

    if state.get("busy"):
        await message.reply_text("⏳ لحظة واحدة، لسه برد عليك في اللي فات.")
        raise ApplicationHandlerStop

    if state.get("exchanges", 0) >= MAX_EXCHANGES:
        _end_state(context)
        await message.reply_text(
            f"📞 وصلنا لحد المكالمة ({MAX_EXCHANGES} تبادل) فهنقفل هنا. "
            "دوس «🎙️ مكالمة صوتية» لو عايز مكالمة جديدة."
        )
        raise ApplicationHandlerStop

    voice = message.voice
    text = (message.text or "").strip()
    if not voice and not text:
        await message.reply_text(
            "🎙️ أنا في مكالمة صوتية معاك، ابعت فويس أو اكتب سؤالك، "
            "أو دوس «📞 إنهاء المكالمة».",
            reply_markup=end_keyboard(),
        )
        raise ApplicationHandlerStop

    if voice:
        if voice.duration and voice.duration > MAX_VOICE_SECONDS:
            await message.reply_text(
                f"⏱️ الفويس طويل شوية. خليه لحد {MAX_VOICE_SECONDS} ثانية "
                "وابعته تاني، وأنا معاك في المكالمة.",
                reply_markup=end_keyboard(),
            )
            raise ApplicationHandlerStop
        if voice.file_size and voice.file_size > MAX_VOICE_BYTES:
            await message.reply_text(
                "⏱️ الفويس كبير شوية. جرّب فويس أقصر، وأنا معاك في المكالمة.",
                reply_markup=end_keyboard(),
            )
            raise ApplicationHandlerStop

    state["busy"] = True
    state["last_activity"] = time.time()
    try:
        try:
            await context.bot.send_chat_action(
                chat_id=message.chat_id, action="record_voice")
        except Exception:
            pass

        if voice:
            tgfile = await context.bot.get_file(voice.file_id)
            audio = bytes(await tgfile.download_as_bytearray())
            if len(audio) > MAX_VOICE_BYTES:
                await message.reply_text(
                    "⏱️ الفويس كبير شوية. جرّب فويس أقصر، وأنا معاك في المكالمة.",
                    reply_markup=end_keyboard(),
                )
                raise ApplicationHandlerStop
            transcript, reply = await gemini_understand(
                audio, voice.mime_type or "audio/ogg", state["history"])
            heard = transcript or "(فويس)"
        else:
            heard = text[:1000]
            reply = await gemini_reply_text(heard, state["history"])
    except ApplicationHandlerStop:
        raise
    except RuntimeError as exc:
        reason = str(exc)
        if reason == "no_key":
            _end_state(context)
            await message.reply_text(
                "⚠️ المكالمة الصوتية مش مفعّلة لسه، فهنقفل المكالمة. "
                "محتاجة ضبط GEMINI_API_KEY في إعدادات الاستضافة."
            )
        else:
            await message.reply_text(
                "⚠️ معلش، الخدمة وقعت لحظة ومقدرتش أرد. "
                "جرّب تبعت الفويس تاني، وأنا لسه معاك في المكالمة.",
                reply_markup=end_keyboard(),
            )
        raise ApplicationHandlerStop
    except Exception as exc:
        log.warning("Voice-call turn failed: %s", type(exc).__name__)
        await message.reply_text(
            "⚠️ حصلت مشكلة لحظة ومقدرتش أرد. جرّب تاني، وأنا معاك في المكالمة.",
            reply_markup=end_keyboard(),
        )
        raise ApplicationHandlerStop
    finally:
        state["busy"] = False

    state["exchanges"] = state.get("exchanges", 0) + 1
    state["last_activity"] = time.time()
    state["history"].append({"user": heard, "bot": reply})
    state["history"] = state["history"][-HISTORY_TURNS:]

    remaining = MAX_EXCHANGES - state["exchanges"]
    keyboard = end_keyboard()
    await _send_spoken_reply(message, reply, keyboard=keyboard)
    if remaining <= 0:
        _end_state(context)
        await message.reply_text(
            f"📞 دي كانت آخر جولة في المكالمة ({MAX_EXCHANGES} تبادل). "
            "دوس «🎙️ مكالمة صوتية» لو عايز واحدة جديدة."
        )
    raise ApplicationHandlerStop


def register_voice_call_handlers(app):
    app.add_handler(CommandHandler("call", start_voice_call))
    app.add_handler(CommandHandler("endcall", end_voice_call))
    app.add_handler(
        CallbackQueryHandler(start_voice_call, pattern=r"^voicecall:start$"))
    app.add_handler(
        CallbackQueryHandler(_start_voice_note_call,
                             pattern=r"^voicecall:fallback$"))
    app.add_handler(
        CallbackQueryHandler(end_voice_call, pattern=r"^voicecall:end$"))
    # Early group: acts only while a call is active, otherwise stays out of
    # the way of every existing handler (voice transcription, study, ...).
    app.add_handler(
        MessageHandler(
            filters.ChatType.PRIVATE & ~filters.COMMAND,
            voice_call_message,
        ),
        group=-2,
    )
    log.info("Voice call system registered")
