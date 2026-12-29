#!/usr/bin/env python3
"""
Telegram Long-Video -> Viral 2-5 Min TikTok Reels Bot (Sinhala & English Auto-Detect)
====================================================================================
Workflow:
1. Listens / checks a Telegram chat or channel for newly uploaded/forwarded long videos
   (supports up to 2 GB via Telethon MTProto, with Bot API fallback for <= 20 MB).
2. Transcribes the video audio in chunks via Groq Whisper (whisper-large-v3-turbo)
   with exact timestamps and automatic Sinhala / English language detection.
3. Uses Gemini API (with key rotation + Groq fallback) to find the top 1-3 most viral
   2-5 minute story segments, snapped cleanly to sentence boundaries so voice clips
   never cut mid-word or mid-sentence.
4. Renders each clip into TikTok 9:16 vertical format (1080x1920, 30fps) with:
   - Blurred cinematic background + sharp centered foreground (or smart crop)
   - Language-matched Sinhala or English Top Hook & Bottom CTA overlay (Pillow + NotoSansSinhala)
   - Frame-accurate audio-video sync (`aresample=async=1`), voice clarity EQ, loudness
     normalization, and optional ducked background music — OR optional AI voiceover mode
     (`AUDIO_MODE=ai_voice` or `#ai_voice` in Telegram caption) synced cleanly to video speed.
5. Sends every ready-to-post TikTok reel back to Telegram with a ready-to-copy caption,
   hook title, timestamps, and hashtags in the exact language of the uploaded video.

Modes:
  python3 telegram_viral_reels_bot.py          # One-shot check (ideal for GitHub Actions cron)
  python3 telegram_viral_reels_bot.py --watch  # Continuous listener (ideal for Termux / VPS)
  python3 telegram_viral_reels_bot.py --test   # Offline self-test (verifies FFmpeg + Pillow)
"""

import os
import re
import sys
import glob
import json
import time
import math
import base64
import shutil
import asyncio
import tempfile
import subprocess
from datetime import datetime, timezone

import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Live unbuffered logs on GitHub Actions / Termux
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

# Optional third-party imports with safe fallbacks
try:
    from telethon import TelegramClient
    from telethon.sessions import StringSession
    from telethon.tl.types import DocumentAttributeVideo

    HAS_TELETHON = True
except ImportError:
    TelegramClient = None
    StringSession = None
    DocumentAttributeVideo = None
    HAS_TELETHON = False

try:
    import edge_tts

    HAS_EDGE_TTS = True
except ImportError:
    edge_tts = None
    HAS_EDGE_TTS = False

# ==================================================================
# Configuration (ALL Secrets Loaded Strictly from Environment / GitHub Secrets)
# NEVER hardcode API keys or tokens in this file!
# ==================================================================

# Telegram Input & Output Chats (If INPUT_CHAT_ID is empty, uses TELEGRAM_CHAT_ID)
TELEGRAM_API_ID = int(os.getenv("TELEGRAM_API_ID", "0") or "0")
TELEGRAM_API_HASH = os.getenv("TELEGRAM_API_HASH", "").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_SESSION_STRING = os.getenv("TELEGRAM_SESSION_STRING", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
TELEGRAM_INPUT_CHAT_ID = os.getenv("TELEGRAM_INPUT_CHAT_ID", "").strip() or TELEGRAM_CHAT_ID
TELEGRAM_OUTPUT_CHAT_ID = os.getenv("TELEGRAM_OUTPUT_CHAT_ID", "").strip() or TELEGRAM_CHAT_ID
TELEGRAM_SCAN_LIMIT = int(os.getenv("TELEGRAM_SCAN_LIMIT", "15"))
WATCH_POLL_SEC = max(5, int(os.getenv("WATCH_POLL_SEC", "15")))
DONE_FILE = os.getenv("DONE_FILE", "done_tg_reels.txt").strip() or "done_tg_reels.txt"

# Viral Reel Clipping Settings (2-5 Minutes Default)
MIN_CLIP_SEC = int(os.getenv("MIN_CLIP_SEC", "55"))           # 55s viral TikTok sweet spot
MAX_CLIP_SEC = int(os.getenv("MAX_CLIP_SEC", "95"))           # 95s (~1.5 min) high completion rate
MAX_CLIPS_PER_VIDEO = max(1, min(5, int(os.getenv("MAX_CLIPS_PER_VIDEO", "3"))))
MIN_SOURCE_DURATION_SEC = int(os.getenv("MIN_SOURCE_DURATION_SEC", "65"))

# Language Settings: "auto" (detects Sinhala or English from video audio), "si", or "en"
REEL_LANGUAGE = os.getenv("REEL_LANGUAGE", "auto").strip().lower()

# TikTok 9:16 Video Settings
TIKTOK_WIDTH = int(os.getenv("TIKTOK_WIDTH", "720"))
TIKTOK_HEIGHT = int(os.getenv("TIKTOK_HEIGHT", "1280"))
TIKTOK_FPS = int(os.getenv("TIKTOK_FPS", "30"))
# "blur_bg" = crisp 16:9 centered over cinematic blurred 9:16 background (best for 360p-1080p)
# "crop"    = full-screen center-cropped 9:16
TIKTOK_FIT_MODE = os.getenv("TIKTOK_FIT_MODE", "blur_bg").strip().lower()
ADD_HOOK_OVERLAY = os.getenv("ADD_HOOK_OVERLAY", "true").lower() == "true"
BRAND_WATERMARK = os.getenv("BRAND_WATERMARK", "").strip()

# Audio & Voice Sync Settings
# "original" = keeps original video voice/audio with exact sentence-boundary cuts, voice EQ & loudnorm
# "ai_voice" = generates clean AI voiceover in the detected language & speed-syncs the clip
AUDIO_MODE = os.getenv("AUDIO_MODE", "original").strip().lower()
MIX_BGM = os.getenv("MIX_BGM", "false").lower() == "true"
BGM_FILE = os.getenv("BGM_FILE", "").strip()
BGM_VOLUME = float(os.getenv("BGM_VOLUME", "0.14"))
BGM_DUCKING = os.getenv("BGM_DUCKING", "true").lower() == "true"

# AI Keys (Gemini Primary + Groq Whisper & LLM Fallback)
def _load_gemini_api_keys():
    """Load multiple Gemini API keys from GEMINI_API_KEYS (comma/newline/JSON list),
    GEMINI_API_KEY, GEMINI_API_KEY_1..10, or optional local .env / keys.json (gitignored)."""
    keys = []
    raw_multi = (os.getenv("GEMINI_API_KEYS") or "").strip()
    if raw_multi:
        if raw_multi.startswith("["):
            try:
                parsed = json.loads(raw_multi)
                if isinstance(parsed, list):
                    keys.extend(str(k).strip() for k in parsed if str(k).strip())
            except Exception:
                pass
        if not keys:
            for part in re.split(r"[,\n;\s]+", raw_multi):
                k = part.strip().strip('"\'[]')
                if k:
                    keys.append(k)
    single = (os.getenv("GEMINI_API_KEY") or "").strip()
    if single:
        keys.append(single)
    for i in range(1, 11):
        ki = (os.getenv(f"GEMINI_API_KEY_{i}") or "").strip()
        if ki:
            keys.append(ki)
    if not keys and os.path.isfile("keys.json"):
        try:
            with open("keys.json", "r", encoding="utf-8") as kf:
                kd = json.load(kf)
            for k in (kd.get("GEMINI_API_KEYS") or []):
                if str(k).strip():
                    keys.append(str(k).strip())
        except Exception:
            pass
    return list(dict.fromkeys(keys))


GEMINI_API_KEYS = _load_gemini_api_keys()
GEMINI_MODELS = [
    m.strip()
    for m in os.getenv(
        "GEMINI_MODELS",
        "gemini-2.5-flash,gemini-2.5-flash-lite,gemini-2.0-flash",
    ).split(",")
    if m.strip()
]
GEMINI_TTS_MODELS = [
    m.strip()
    for m in os.getenv(
        "GEMINI_TTS_MODELS",
        "gemini-3.8-flash-tts,gemini-3.8-flash-lite-tts",
    ).split(",")
    if m.strip()
]
GEMINI_TTS_VOICE = os.getenv("GEMINI_TTS_VOICE", "Charon").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

# Edge-TTS Fallback Voices (used only if AUDIO_MODE="ai_voice")
EDGE_VOICE_SI = os.getenv("EDGE_VOICE_SI", "si-LK-SameeraNeural").strip()
EDGE_VOICE_EN = os.getenv("EDGE_VOICE_EN", "en-US-AndrewNeural").strip()

_GEMINI_KEY_IDX = 0

# ==================================================================
# Subprocess & Media Helpers
# ==================================================================


def run(cmd, timeout=1800):
    try:
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
    except subprocess.CalledProcessError as e:
        err = (e.stderr or b"").decode("utf-8", "ignore")[-1200:]
        raise RuntimeError(f"Command failed: {cmd[0]} -> {err}")
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Command timed out after {timeout}s: {cmd[0]}")


def probe_media(path):
    """Return dict with duration, width, height, and has_audio."""
    info = {"duration": 0.0, "width": 0, "height": 0, "has_audio": False}
    try:
        out = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_type,width,height",
                "-of",
                "json",
                path,
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout
        data = json.loads(out)
        info["duration"] = float((data.get("format") or {}).get("duration") or 0.0)
        for st in data.get("streams") or []:
            if st.get("codec_type") == "video" and not info["width"]:
                info["width"] = int(st.get("width") or 0)
                info["height"] = int(st.get("height") or 0)
            elif st.get("codec_type") == "audio":
                info["has_audio"] = True
    except Exception:
        pass
    return info


def media_duration(path):
    return probe_media(path)["duration"]


def fmt_mmss(sec):
    s = max(0, int(round(float(sec))))
    return f"{s // 60:02d}:{s % 60:02d}"


def _has_sinhala(text):
    return bool(re.search(r"[\u0D80-\u0DFF]", text or ""))


# ==================================================================
# Font Helpers (Guarantees Crisp Sinhala & English Overlay Rendering)
# ==================================================================


def _ensure_sinhala_font():
    candidates = [
        "/usr/share/fonts/truetype/noto/NotoSansSinhala-Bold.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansSinhala-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansSinhala-ExtraBold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansSinhala-Regular.ttf",
        os.path.join(tempfile.gettempdir(), "bot_fonts", "NotoSansSinhala-Bold.ttf"),
    ]
    for p in candidates:
        if p and os.path.isfile(p) and os.path.getsize(p) > 20000:
            return p

    font_dir = os.path.join(tempfile.gettempdir(), "bot_fonts")
    os.makedirs(font_dir, exist_ok=True)
    dest = os.path.join(font_dir, "NotoSansSinhala-Bold.ttf")
    urls = [
        "https://github.com/notofonts/sinhala/raw/main/fonts/NotoSansSinhala/hinted/ttf/NotoSansSinhala-Bold.ttf",
        "https://github.com/googlefonts/noto-fonts/raw/main/hinted/ttf/NotoSansSinhala/NotoSansSinhala-Bold.ttf",
    ]
    for u in urls:
        try:
            r = requests.get(u, timeout=30)
            if r.status_code == 200 and len(r.content) > 25000:
                with open(dest, "wb") as f:
                    f.write(r.content)
                return dest
        except Exception:
            pass
    return _ensure_english_font()


def _ensure_english_font():
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        os.path.join(tempfile.gettempdir(), "bot_fonts", "Oswald-Bold.ttf"),
    ]
    for p in candidates:
        if p and os.path.isfile(p) and os.path.getsize(p) > 15000:
            return p
    return candidates[0]


def _load_font(font_path, size):
    try:
        from PIL import features

        if features.check("raqm"):
            return ImageFont.truetype(font_path, size, layout_engine=ImageFont.Layout.RAQM)
    except Exception:
        pass
    try:
        return ImageFont.truetype(font_path, size)
    except Exception:
        return ImageFont.load_default()


# ==================================================================
# AI Helpers: Gemini (Primary) + Groq (Fallback)
# ==================================================================


def _gemini_endpoints_for_key(model, key):
    """Return candidate endpoints for Vertex Express (AQ.) and AI Studio (AIza) keys."""
    if key.startswith("AQ."):
        return [
            (
                f"https://aiplatform.googleapis.com/v1/publishers/google/models/{model}:generateContent?key={key}",
                {"Content-Type": "application/json"},
            ),
            (
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                {"x-goog-api-key": key, "Content-Type": "application/json"},
            ),
        ]
    return [
        (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            {"x-goog-api-key": key, "Content-Type": "application/json"},
        )
    ]


def gemini_generate(system_prompt, user_prompt, max_tokens=4096, temperature=0.4, timeout=75, audio_b64=None):
    global _GEMINI_KEY_IDX
    if not GEMINI_API_KEYS:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    last_err = None
    num_keys = len(GEMINI_API_KEYS)
    user_parts = []
    if audio_b64:
        user_parts.append({"inlineData": {"mimeType": "audio/mp3", "data": audio_b64}})
    user_parts.append({"text": user_prompt})

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": user_parts}],
        "generationConfig": {
            "maxOutputTokens": max(int(max_tokens), 768),
            "temperature": float(temperature),
        },
    }

    for model in GEMINI_MODELS:
        for attempt in range(num_keys):
            key = GEMINI_API_KEYS[(_GEMINI_KEY_IDX + attempt) % num_keys]
            for endpoint, headers in _gemini_endpoints_for_key(model, key):
                try:
                    r = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)
                    if r.status_code == 429:
                        last_err = f"{model} rate-limited (429)"
                        _GEMINI_KEY_IDX = (_GEMINI_KEY_IDX + 1) % num_keys
                        time.sleep(2.0)
                        break
                    if r.status_code != 200:
                        last_err = f"{model} HTTP {r.status_code}: {r.text[:160]}"
                        continue
                    data = r.json()
                    cands = data.get("candidates") or []
                    if cands:
                        parts = (cands[0].get("content") or {}).get("parts") or []
                        non_thought = [p.get("text", "") for p in parts if not p.get("thought") and p.get("text")]
                        text = "".join(non_thought or [p.get("text", "") for p in parts]).strip()
                        if text:
                            _GEMINI_KEY_IDX = (_GEMINI_KEY_IDX + 1) % num_keys
                            mode_tag = "Audio+Text" if audio_b64 else "Text"
                            print(f"  [AI Engine: Gemini {model} ({mode_tag})]")
                            return text
                except Exception as e:
                    last_err = str(e)
    raise RuntimeError(f"All Gemini models/keys failed: {last_err}")


def generate_gemini_audio_caption(src_video, start_sec, end_sec, lang, wd, clip_idx=1, video_title=""):
    """
    Extract a compact 32kbps mono MP3 of THIS exact 55-95s clip and let Gemini LISTEN
    directly to the audio to generate 100% spelling-accurate Sinhala or English
    hook_top, hook_bottom, title, caption, and hashtags (bypasses garbled Whisper Sinhala!).
    """
    if not GEMINI_API_KEYS:
        return None
    clip_dur = max(5.0, min(110.0, float(end_sec) - float(start_sec)))
    audio_mp3 = os.path.join(wd, f"gem_cap_audio_{clip_idx}.mp3")
    try:
        run(
            [
                "ffmpeg", "-y",
                "-ss", f"{float(start_sec):.2f}", "-t", f"{clip_dur:.2f}",
                "-i", src_video, "-vn", "-map", "0:a:0",
                "-ac", "1", "-ar", "16000", "-b:a", "32k",
                audio_mp3,
            ],
            timeout=90,
        )
        if not os.path.exists(audio_mp3) or os.path.getsize(audio_mp3) < 1000:
            return None
        with open(audio_mp3, "rb") as af:
            b64_audio = base64.b64encode(af.read()).decode("ascii")
    except Exception as e:
        print(f"Clip audio extract note: {str(e)[:100]}")
        return None

    if lang == "si":
        sys_p = (
            "ඔබ ශ්‍රී ලංකාවේ අතිශය ජනප්‍රිය Horror/Mystery TikTok නාලිකාවක ප්‍රධාන සිංහල Copywriter කෙනෙකි.\n"
            "මෙම වීඩියෝ ක්ලිප් එකේ හඬපටය (audio) හොඳින් අහලා, 100% නිවැරදි සිංහල අක්ෂර වින්‍යාසයෙන් "
            "වැඩිම Views එන TikTok Caption පැකේජයක් හදන්න.\n"
            "දැඩි නීති:\n"
            "1. hook_top: තිරයේ උඩින් දාන වචන 4-6ක කෙටි, කුතුහලය අවුස්සන සිංහල වාක්‍යයක් "
            "(100% පිරිසිදු සිංහල අකුරු පමණයි — ඉංග්‍රීසි අකුරු හෝ වැරදි අකුරු එපා! "
            "උදා: 'ඇහැ ගැටුණොත් මරන අභිරහස් සතා!', 'මේ මිනිසාට එවරස්ට් කන්දේදී වුණ දේ!').\n"
            "2. hook_bottom: යටින් දාන වචන 3-5ක පිරිසිදු සිංහල පණිවිඩයක් "
            "(උදා: 'දෙවෙනි කොටස ඕන නම් කමෙන්ට් කරන්න!' — කිසිම ඉංග්‍රීසි අකුරක් දාන්න එපා!).\n"
            "3. title, caption, hashtags: TikTok description එකට දාන පිරිසිදු සිංහල title, caption සහ hashtags.\n"
            'Return ONLY valid JSON: {"title": "...", "hook_top": "...", "hook_bottom": "...", "caption": "...", "hashtags": "..."}'
        )
    else:
        sys_p = (
            "You are an elite viral TikTok Horror/Mystery Copywriter.\n"
            "Listen carefully to this clip's audio and create a high-retention English TikTok caption package.\n"
            "RULES:\n"
            "1. hook_top: 4-7 shocking, story-specific words about THIS exact clip.\n"
            "2. hook_bottom: 3-5 word cliffhanger CTA (e.g. 'Comment Part 2 for the twist!').\n"
            'Return ONLY valid JSON: {"title": "...", "hook_top": "...", "hook_bottom": "...", "caption": "...", "hashtags": "..."}'
        )

    user_p = f"Video title hint: {video_title or 'Story Clip'}\nListen to the audio and return ONLY valid JSON:"
    try:
        raw = gemini_generate(sys_p, user_p, max_tokens=1024, temperature=0.5, timeout=90, audio_b64=b64_audio)
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        d = json.loads(m.group(0) if m else raw)
        ht = str(d.get("hook_top") or "").strip()
        if ht:
            return {
                "title": str(d.get("title") or "").strip(),
                "hook_top": ht,
                "hook_bottom": str(d.get("hook_bottom") or ("දෙවෙනි කොටස ඕන නම් කමෙන්ට් කරන්න!" if lang == "si" else "Comment Part 2!")).strip(),
                "caption": str(d.get("caption") or "").strip(),
                "hashtags": str(d.get("hashtags") or "").strip(),
            }
    except Exception as e:
        print(f"Gemini audio caption warning: {str(e)[:180]}")
    return None

def groq_chat(system_prompt, user_prompt, max_tokens=3200, temperature=0.4, json_mode=False):
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set.")
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    last_err = None
    for model_name in ("llama-3.3-70b-versatile", "llama-3.1-8b-instant"):
        try:
            r = requests.post(
                url,
                headers=headers,
                json={
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": float(temperature),
                    "max_tokens": int(max_tokens),
                    **({"response_format": {"type": "json_object"}} if json_mode else {}),
                },
                timeout=90,
            )
            if r.status_code != 200:
                last_err = f"{model_name} HTTP {r.status_code}: {r.text[:160]}"
                continue
            content = (r.json()["choices"][0]["message"].get("content") or "").strip()
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            if content:
                print(f"  [AI Fallback: Groq {model_name}]")
                return content
        except Exception as e:
            last_err = str(e)
    raise RuntimeError(f"All Groq models failed: {last_err}")


def ai_generate(system_prompt, user_prompt, max_tokens=4096, temperature=0.4, json_mode=False):
    if GEMINI_API_KEYS:
        try:
            return gemini_generate(system_prompt, user_prompt, max_tokens=max_tokens, temperature=temperature)
        except Exception as e:
            print(f"Gemini warning ({str(e)[:140]}), falling back to Groq...")
    if GROQ_API_KEY:
        return groq_chat(system_prompt, user_prompt, max_tokens=min(max_tokens, 3200), temperature=temperature, json_mode=json_mode)
    raise RuntimeError("Neither GEMINI_API_KEY nor GROQ_API_KEY is configured.")


# ==================================================================
# Chunked Audio Transcription + Auto Language Detection (Sinhala / English)
# ==================================================================


def transcribe_video_with_lang(video_path, wd, lang_override="auto"):
    """
    Transcribe long video audio in 9-minute chunks via Groq Whisper (whisper-large-v3-turbo).
    Returns (segments_list, detected_lang_code) where detected_lang_code is 'si' or 'en'.
    """
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is required for timestamped audio transcription.")

    total_dur = media_duration(video_path)
    if total_dur <= 0:
        raise RuntimeError("Could not determine video duration.")

    chunk_sec = 540  # 9 min chunks stay well under Groq's 25 MB limit at 48kbps mono
    num_chunks = max(1, math.ceil(total_dur / chunk_sec))
    url = "https://api.groq.com/openai/v1/audio/transcriptions"
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}

    all_segments = []
    lang_votes = {"si": 0, "en": 0}

    print(f"Transcribing {total_dur:.1f}s video in {num_chunks} chunk(s) via Groq Whisper...")
    for idx in range(num_chunks):
        offset = idx * chunk_sec
        part_mp3 = os.path.join(wd, f"whisper_chunk_{idx:02d}.mp3")
        run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                f"{offset:.2f}",
                "-t",
                f"{chunk_sec:.2f}",
                "-i",
                video_path,
                "-vn",
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "48k",
                part_mp3,
            ],
            timeout=180,
        )
        if not os.path.exists(part_mp3) or os.path.getsize(part_mp3) < 500:
            continue

        form_data = {
            "model": "whisper-large-v3-turbo",
            "response_format": "verbose_json",
        }
        if lang_override in ("si", "en"):
            form_data["language"] = lang_override

        with open(part_mp3, "rb") as af:
            res = requests.post(url, headers=headers, files={"file": af}, data=form_data, timeout=240)
            res.raise_for_status()
            data = res.json()

        raw_lang = str(data.get("language") or "").strip().lower()
        if raw_lang in ("si", "sinhala", "sinhalese"):
            lang_votes["si"] += 2
        elif raw_lang in ("en", "english"):
            lang_votes["en"] += 2

        for seg in data.get("segments") or []:
            txt = (seg.get("text") or "").strip()
            if not txt:
                continue
            if _has_sinhala(txt):
                lang_votes["si"] += 1
            else:
                lang_votes["en"] += 1
            all_segments.append(
                {
                    "start": float(seg.get("start", 0.0)) + offset,
                    "end": float(seg.get("end", 0.0)) + offset,
                    "text": txt,
                }
            )

    if lang_override in ("si", "en"):
        detected_lang = lang_override
    else:
        detected_lang = "si" if lang_votes["si"] > lang_votes["en"] else "en"

    print(
        f"Transcription complete: {len(all_segments)} segments | "
        f"Detected language: {'Sinhala (si)' if detected_lang == 'si' else 'English (en)'}"
    )
    return all_segments, detected_lang


# ==================================================================
# AI Viral Moment Selector (2-5 Min Clips + Clean Sentence-Boundary Snapping)
# ==================================================================


def _format_transcript_for_ai(segments, max_chars=8500):
    """Compress timestamped transcript cleanly into [MM:SS] lines for the LLM."""
    lines = []
    cur_start = None
    buf = []
    for seg in segments:
        if cur_start is None:
            cur_start = seg["start"]
        buf.append(seg["text"])
        if len(" ".join(buf)) >= 140 or (seg["end"] - cur_start) >= 12.0:
            lines.append(f"[{int(cur_start)}s | {fmt_mmss(cur_start)}] {' '.join(buf)}")
            cur_start = None
            buf = []
    if buf and cur_start is not None:
        lines.append(f"[{int(cur_start)}s | {fmt_mmss(cur_start)}] {' '.join(buf)}")

    joined = "\n".join(lines)
    if len(joined) <= max_chars:
        return joined
    # Evenly sample lines if an ultra-long video exceeds context budget
    step = len(lines) / (max_chars / 150.0)
    picked = [lines[min(len(lines) - 1, int(i * step))] for i in range(int(max_chars / 150.0))]
    return "\n".join(picked)


def _snap_to_clean_sentence_bounds(start_sec, end_sec, segments, total_dur):
    """
    Snap AI-selected timestamps to exact Whisper segment boundaries with a tiny
    breathing pad (0.15s) so the voice clip NEVER starts or cuts off mid-word!
    """
    if not segments:
        s = max(0.0, min(start_sec, max(0.0, total_dur - MIN_CLIP_SEC)))
        e = min(total_dur, max(s + MIN_CLIP_SEC, min(end_sec, s + MAX_CLIP_SEC)))
        return round(s, 2), round(e, 2)

    # Nearest segment start to start_sec
    best_start_idx = min(range(len(segments)), key=lambda i: abs(segments[i]["start"] - start_sec))
    snapped_start = max(0.0, segments[best_start_idx]["start"] - 0.12)

    # Nearest segment end to end_sec that keeps duration within [MIN_CLIP_SEC, MAX_CLIP_SEC]
    valid_end_indices = [
        i
        for i in range(best_start_idx, len(segments))
        if MIN_CLIP_SEC <= (segments[i]["end"] - snapped_start) <= MAX_CLIP_SEC
    ]
    if valid_end_indices:
        best_end_idx = min(valid_end_indices, key=lambda i: abs(segments[i]["end"] - end_sec))
        # Prefer ending on sentence punctuation (., ?, !) if within 8s of target
        punct_near = [
            i
            for i in valid_end_indices
            if abs(segments[i]["end"] - segments[best_end_idx]["end"]) <= 8.0
            and segments[i]["text"].rstrip().endswith((".", "?", "!", "…"))
        ]
        if punct_near:
            best_end_idx = min(punct_near, key=lambda i: abs(segments[i]["end"] - end_sec))
        snapped_end = min(total_dur, segments[best_end_idx]["end"] + 0.20)
    else:
        snapped_end = min(total_dur, snapped_start + min(MAX_CLIP_SEC, max(MIN_CLIP_SEC, end_sec - snapped_start)))

    return round(snapped_start, 2), round(snapped_end, 2)


def _parse_sec(val, default=0.0):
    """Parse float/int seconds OR 'MM:SS' / 'HH:MM:SS' strings safely."""
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val or "").strip().lower().rstrip("s")
    if ":" in s:
        parts = [p for p in s.split(":") if p.strip().isdigit()]
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    try:
        return float(re.sub(r"[^0-9.]", "", s))
    except Exception:
        return float(default)


def _generate_story_specific_hook(clip_excerpt, lang, video_title="", part_num=1):
    """
    Tiny-prompt (~1500 chars, always under Groq & Gemini limits) hook generator so
    we NEVER output generic filler captions.
    """
    lang_label = "Sinhala (සිංහල)" if lang == "si" else "English"
    sys_p = (
        f"You are a viral TikTok copywriter writing in {lang_label}.\n"
        "Read the short story excerpt below and return ONLY valid JSON:\n"
        '{"title": "...", "hook_top": "...", "hook_bottom": "...", "caption": "...", "hashtags": "..."}\n'
        "RULES:\n"
        "- hook_top: 4-7 shocking, story-specific words about THIS EXACT story (e.g. a creepy question or reveal). "
        "NEVER write generic text like 'මේ සිදුවීම අවසානය වෙනකම් බලන්න' or 'Watch till the end'.\n"
        "- hook_bottom: 3-5 words cliffhanger CTA (e.g. 'දෙවෙනි කොටස ඕන නම් කමෙන්ට් කරන්න!' or 'Comment Part 2 for the twist!')."
    )
    user_p = f"Title: {video_title}\nPart: {part_num}\nExcerpt:\n{(clip_excerpt or '')[:1600]}"
    try:
        raw = ai_generate(sys_p, user_p, max_tokens=600, temperature=0.65, json_mode=True)
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        d = json.loads(m.group(0) if m else raw)
        ht = str(d.get("hook_top") or "").strip()
        if ht and "අවසානය වෙනකම් බලන්න" not in ht:
            return {
                "title": str(d.get("title") or video_title or f"Part {part_num}").strip(),
                "hook_top": ht,
                "hook_bottom": str(d.get("hook_bottom") or ("දෙවෙනි කොටස ඕන නම් කමෙන්ට් කරන්න!" if lang == "si" else "Comment Part 2!")).strip(),
                "caption": str(d.get("caption") or ht).strip(),
                "hashtags": str(d.get("hashtags") or ("#DarkFilesLK #SinhalaHorror #SinhalaTikTok #FYP" if lang == "si" else "#HorrorStory #TikTok #Viral #FYP")).strip(),
            }
    except Exception as e:
        print(f"Tiny-prompt hook generator warning: {str(e)[:140]}")

    # Last-resort dynamic extract directly from the clip's own words/title (never static filler!)
    words = [w for w in re.sub(r"[\r\n]+", " ", clip_excerpt or video_title or "").split() if len(w) > 1]
    snippet_hook = " ".join(words[:6]).rstrip(",.;:-") + "..." if words else (video_title[:45] or f"Part {part_num}")
    return {
        "title": video_title[:60] or f"Part {part_num}",
        "hook_top": snippet_hook,
        "hook_bottom": "දෙවෙනි කොටස ඕන නම් කමෙන්ට් කරන්න!" if lang == "si" else "Comment Part 2!",
        "caption": snippet_hook,
        "hashtags": "#DarkFilesLK #SinhalaHorror #SinhalaTikTok #FYP" if lang == "si" else "#HorrorStory #TikTok #Viral #FYP",
    }


def select_viral_clips(segments, total_dur, lang, video_title="", max_clips=None):
    """
    Ask Gemini/Groq to find the top 1..N most viral 55-95s clips in the video's
    exact language (Sinhala or English), with guaranteed story-specific hooks.
    """
    num_clips = max_clips or MAX_CLIPS_PER_VIDEO
    if total_dur <= MAX_CLIP_SEC + 15:
        num_clips = 1

    lang_name = "Sinhala (සිංහල)" if lang == "si" else "English"
    lang_rules = (
        "ALL text fields (title, hook_top, hook_bottom, caption, reason) MUST be written in natural, "
        "punchy Sri Lankan spoken Sinhala (සිංහල) with relevant Sinhala + English hashtags."
        if lang == "si"
        else "ALL text fields (title, hook_top, hook_bottom, caption, reason) MUST be written in punchy, "
        "high-retention viral TikTok English with trending English hashtags."
    )

    sys_prompt = (
        "You are an elite TikTok Viral Growth & Retention Editor specializing in 55-95 second high-completion Reels.\n"
        f"Analyze the timestamped transcript below and select the TOP {num_clips} most viral, "
        f"high-retention clips, each strictly between {MIN_CLIP_SEC}s and {MAX_CLIP_SEC}s long.\n\n"
        "SELECTION & VIRAL HOOK CRITERIA:\n"
        "1. Start each clip right inside a shocking reveal, creepy encounter, or dramatic question — "
        "NEVER start with channel intros or slow setup.\n"
        "2. End each clip on a chilling twist, emotional peak, or cliffhanger that makes viewers comment for Part 2.\n"
        "3. Avoid overlapping clips. Return numeric seconds for start_sec and end_sec.\n"
        f"4. Output language: {lang_name}. {lang_rules}\n"
        "5. hook_top (CRITICAL): Write a 100% STORY-SPECIFIC, shocking 4-7 word curiosity-gap question or fact "
        "about THIS EXACT clip. STRICTLY FORBIDDEN: generic text like 'මේ සිදුවීම අවසානය වෙනකම් බලන්න' or 'Watch till the end'.\n"
        "6. hook_bottom: Short 3-5 word cliffhanger CTA (e.g. 'දෙවෙනි කොටස ඕන නම් කමෙන්ට් කරන්න!' or 'Comment Part 2 for the twist!').\n\n"
        "Return ONLY valid JSON:\n"
        '{"clips": [{"start_sec": 45, "end_sec": 120, "title": "...", "hook_top": "...", '
        '"hook_bottom": "...", "caption": "...", "hashtags": "#tag1 #tag2 ...", "reason": "..."}]}'
    )

    transcript_text = _format_transcript_for_ai(segments, max_chars=8500)
    user_prompt = (
        f"Video Title / Filename: {video_title or 'Uploaded Video'}\n"
        f"Total Video Duration: {int(total_dur)} seconds ({fmt_mmss(total_dur)})\n"
        f"Required Clip Length: {MIN_CLIP_SEC}s to {MAX_CLIP_SEC}s each\n"
        f"Target Language: {lang_name}\n\n"
        f"Timestamped Transcript:\n{transcript_text}\n\n"
        "Return ONLY the JSON object:"
    )

    clips = []
    try:
        raw = ai_generate(sys_prompt, user_prompt, max_tokens=2200, temperature=0.45, json_mode=True)
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        parsed = json.loads(m.group(0) if m else raw)
        for idx_i, item in enumerate((parsed.get("clips") or [])[:num_clips], start=1):
            raw_s = _parse_sec(item.get("start_sec"), 0.0)
            raw_e = _parse_sec(item.get("end_sec"), raw_s + MIN_CLIP_SEC)
            if raw_e <= raw_s:
                raw_e = raw_s + MIN_CLIP_SEC
            s_sec, e_sec = _snap_to_clean_sentence_bounds(raw_s, raw_e, segments, total_dur)
            if (e_sec - s_sec) < min(30.0, total_dur * 0.5):
                continue
            ht = str(item.get("hook_top") or "").strip()
            hb = str(item.get("hook_bottom") or "").strip()
            if not ht or "අවසානය වෙනකම් බලන්න" in ht or "watch till the end" in ht.lower():
                clip_txt = " ".join(seg["text"] for seg in segments if seg["end"] >= s_sec and seg["start"] <= e_sec)
                gen = _generate_story_specific_hook(clip_txt, lang, video_title=video_title, part_num=idx_i)
                ht = gen["hook_top"]
                hb = hb or gen["hook_bottom"]
            clips.append(
                {
                    "start_sec": s_sec,
                    "end_sec": e_sec,
                    "title": str(item.get("title") or f"Part {idx_i}").strip(),
                    "hook_top": ht,
                    "hook_bottom": hb or ("දෙවෙනි කොටස ඕන නම් කමෙන්ට් කරන්න!" if lang == "si" else "Comment Part 2!"),
                    "caption": str(item.get("caption") or ht).strip(),
                    "hashtags": str(item.get("hashtags") or "").strip(),
                    "reason": str(item.get("reason") or "").strip(),
                }
            )
    except Exception as e:
        print(f"Viral clip AI selection warning ({str(e)[:200]}), building smart highlights with dedicated AI hooks...")

    # If big selection failed, carve clean non-overlapping 75s highlights & run tiny-prompt AI hook on each!
    if not clips:
        target_len = min(MAX_CLIP_SEC, max(MIN_CLIP_SEC, 75))
        starts = [max(0.0, total_dur * 0.15)]
        if num_clips >= 2 and total_dur > target_len * 2.2:
            starts.append(total_dur * 0.48)
        if num_clips >= 3 and total_dur > target_len * 3.2:
            starts.append(max(0.0, total_dur * 0.78 - target_len * 0.3))
        for p_idx, st in enumerate(starts[:num_clips], start=1):
            s_sec, e_sec = _snap_to_clean_sentence_bounds(st, min(total_dur, st + target_len), segments, total_dur)
            clip_txt = " ".join(seg["text"] for seg in segments if seg["end"] >= s_sec and seg["start"] <= e_sec)
            gen = _generate_story_specific_hook(clip_txt, lang, video_title=video_title, part_num=p_idx)
            clips.append(
                {
                    "start_sec": s_sec,
                    "end_sec": e_sec,
                    "title": gen["title"],
                    "hook_top": gen["hook_top"],
                    "hook_bottom": gen["hook_bottom"],
                    "caption": gen["caption"],
                    "hashtags": gen["hashtags"],
                    "reason": "Auto highlight with story-specific AI hook",
                }
            )

    return clips

# ==================================================================
# Optional AI Voiceover Mode (Only if AUDIO_MODE="ai_voice" or #ai_voice)
# ==================================================================


def _synthesize_ai_voice(text, out_mp3, lang):
    """Synthesize clean Sinhala or English voiceover via Gemini TTS -> Edge-TTS fallback."""
    global _GEMINI_KEY_IDX
    clean_text = re.sub(r"[*_#`~<>|]", "", (text or "")).strip()
    if not clean_text:
        return False

    raw_tts = out_mp3 + "_raw.mp3"
    generated = False

    if GEMINI_API_KEYS and GEMINI_TTS_MODELS:
        style = (
            "Clear, engaging, natural spoken Sinhala storyteller with smooth pacing"
            if lang == "si"
            else "Clear, engaging, cinematic English TikTok storyteller with smooth natural pacing"
        )
        for model in GEMINI_TTS_MODELS:
            for attempt in range(len(GEMINI_API_KEYS)):
                key = GEMINI_API_KEYS[(_GEMINI_KEY_IDX + attempt) % len(GEMINI_API_KEYS)]
                endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                payload = {
                    "contents": [{"role": "user", "parts": [{"text": clean_text, "speechMetadata": {"style": style}}]}],
                    "generationConfig": {
                        "responseModalities": ["AUDIO"],
                        "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": GEMINI_TTS_VOICE}}},
                    },
                }
                try:
                    r = requests.post(
                        endpoint,
                        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                        json=payload,
                        timeout=110,
                    )
                    if r.status_code != 200:
                        continue
                    data = r.json()
                    audio_b64 = None
                    mime_type = "audio/wav"
                    for cand in data.get("candidates") or []:
                        for part in (cand.get("content") or {}).get("parts") or []:
                            inline = part.get("inlineData") or part.get("inline_data")
                            if inline and inline.get("data"):
                                audio_b64 = inline["data"]
                                mime_type = str(inline.get("mimeType") or "audio/wav").lower()
                                break
                        if audio_b64:
                            break
                    if not audio_b64:
                        continue
                    raw_bytes = base64.b64decode(audio_b64)
                    is_pcm = ("l16" in mime_type or "pcm" in mime_type) and not raw_bytes.startswith(b"RIFF")
                    tmp_in = raw_tts + (".pcm" if is_pcm else ".wav")
                    with open(tmp_in, "wb") as af:
                        af.write(raw_bytes)
                    try:
                        if is_pcm:
                            run(
                                [
                                    "ffmpeg", "-y", "-f", "s16le", "-ar", "24000", "-ac", "1", "-i", tmp_in,
                                    "-ar", "44100", "-ac", "2", "-c:a", "libmp3lame", "-b:a", "192k", raw_tts,
                                ],
                                timeout=120,
                            )
                        else:
                            run(
                                [
                                    "ffmpeg", "-y", "-i", tmp_in,
                                    "-ar", "44100", "-ac", "2", "-c:a", "libmp3lame", "-b:a", "192k", raw_tts,
                                ],
                                timeout=120,
                            )
                    finally:
                        if os.path.exists(tmp_in):
                            os.remove(tmp_in)
                    if os.path.exists(raw_tts) and media_duration(raw_tts) > 0.5:
                        _GEMINI_KEY_IDX = (_GEMINI_KEY_IDX + 1) % len(GEMINI_API_KEYS)
                        generated = True
                        break
                except Exception:
                    continue
            if generated:
                break

    if not generated and HAS_EDGE_TTS:
        voice_name = EDGE_VOICE_SI if lang == "si" else EDGE_VOICE_EN
        try:
            async def _go():
                await asyncio.wait_for(edge_tts.Communicate(clean_text, voice_name).save(raw_tts), timeout=120)

            asyncio.run(_go())
            generated = os.path.exists(raw_tts) and os.path.getsize(raw_tts) > 500
        except Exception as e:
            print(f"Edge-TTS fallback warning: {e}")

    if generated:
        shutil.move(raw_tts, out_mp3)
        return True
    return False


# ==================================================================
# TikTok 9:16 Overlay & Frame-Accurate Renderer
# ==================================================================


def _measure_mixed(draw, text, si_font, en_font, stroke_w=0):
    total_w = 0
    max_h = 0
    for seg in re.findall(r"[\x00-\x7F]+|[^\x00-\x7F]+", text or ""):
        fnt = en_font if all(ord(c) < 128 for c in seg) else si_font
        b = draw.textbbox((0, 0), seg, font=fnt, stroke_width=stroke_w)
        total_w += b[2] - b[0]
        max_h = max(max_h, b[3] - b[1])
    return total_w, max_h


def _draw_mixed(draw, x, y, text, si_font, en_font, fill, stroke_w=0, stroke_fill=(0, 0, 0, 255)):
    cur_x = x
    for seg in re.findall(r"[\x00-\x7F]+|[^\x00-\x7F]+", text or ""):
        is_ascii = all(ord(c) < 128 for c in seg)
        fnt = en_font if is_ascii else si_font
        y_off = 3 if is_ascii else 0
        draw.text(
            (cur_x, y + y_off),
            seg,
            font=fnt,
            fill=fill,
            stroke_width=stroke_w,
            stroke_fill=stroke_fill,
        )
        b = draw.textbbox((cur_x, y + y_off), seg, font=fnt, stroke_width=stroke_w)
        cur_x = b[2]


def _wrap_text_mixed(draw, text, si_font, en_font, max_w, stroke_w=4):
    words = (text or "").split()
    if not words:
        return []
    lines = []
    cur = words[0]
    for w in words[1:]:
        test = f"{cur} {w}"
        tw, _ = _measure_mixed(draw, test, si_font, en_font, stroke_w=stroke_w)
        if tw <= max_w:
            cur = test
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines[:3]


def build_tiktok_overlay_png(out_png, w, h, hook_top, hook_bottom, lang):
    """
    Create a transparent 9:16 PNG with mixed Sinhala + English font rendering
    (ZERO □□□□ tofu boxes ever!).
    """
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    si_path = _ensure_sinhala_font()
    en_path = _ensure_english_font()
    top_sz = int(w * 0.056) if lang == "si" else int(w * 0.058)
    bot_sz = int(w * 0.038)

    top_si = _load_font(si_path, top_sz)
    top_en = _load_font(en_path, top_sz)
    bot_si = _load_font(si_path, bot_sz)
    bot_en = _load_font(en_path, bot_sz)

    # 1. Top Hook Pill Banner
    if ADD_HOOK_OVERLAY and hook_top:
        clean_top = re.sub(r"[\U00010000-\U0010FFFF]", "", hook_top).strip() or hook_top
        max_tw = int(w * 0.84)
        lines = _wrap_text_mixed(draw, clean_top, top_si, top_en, max_tw, stroke_w=4)
        if lines:
            line_heights = []
            max_lw = 0
            for ln in lines:
                lw, lh = _measure_mixed(draw, ln, top_si, top_en, stroke_w=4)
                max_lw = max(max_lw, lw)
                line_heights.append(max(lh, top_sz))
            line_gap = 14
            total_th = sum(line_heights) + line_gap * (len(lines) - 1)
            pad_x, pad_y = 34, 24
            box_w = min(w - 50, max_lw + pad_x * 2)
            box_h = total_th + pad_y * 2
            bx1 = (w - box_w) // 2
            by1 = int(h * 0.085)

            pill = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            pd = ImageDraw.Draw(pill)
            pd.rounded_rectangle(
                [bx1, by1, bx1 + box_w, by1 + box_h],
                radius=24,
                fill=(10, 10, 14, 220),
                outline=(255, 220, 40, 235),
                width=4,
            )
            img = Image.alpha_composite(img, pill)
            draw = ImageDraw.Draw(img)

            cur_y = by1 + pad_y
            for i, ln in enumerate(lines):
                lw, _ = _measure_mixed(draw, ln, top_si, top_en, stroke_w=4)
                lx = (w - lw) // 2
                fill_col = (255, 240, 40, 255) if i == len(lines) - 1 and len(lines) > 1 else (255, 255, 255, 255)
                _draw_mixed(draw, lx, cur_y, ln, top_si, top_en, fill=fill_col, stroke_w=4, stroke_fill=(0, 0, 0, 255))
                cur_y += line_heights[i] + line_gap

    # 2. Bottom Retention Prompt (mixed-font safe, ZERO tofu boxes!)
    if ADD_HOOK_OVERLAY and hook_bottom:
        clean_bot = re.sub(r"[\U00010000-\U0010FFFF]", "", hook_bottom).strip() or hook_bottom
        bw, bh = _measure_mixed(draw, clean_bot, bot_si, bot_en, stroke_w=3)
        bh = max(bh, bot_sz)
        bx = (w - bw) // 2
        by = int(h * 0.79)
        draw.rounded_rectangle(
            [max(18, bx - 24), by - 14, min(w - 18, bx + bw + 24), by + bh + 18],
            radius=18,
            fill=(0, 0, 0, 190),
        )
        _draw_mixed(draw, bx, by, clean_bot, bot_si, bot_en, fill=(255, 255, 255, 245), stroke_w=3, stroke_fill=(0, 0, 0, 255))

    # 3. Optional Brand Watermark
    if BRAND_WATERMARK:
        wm_font = _load_font(en_path, int(w * 0.028))
        wb = draw.textbbox((0, 0), BRAND_WATERMARK, font=wm_font, stroke_width=2)
        wx = (w - (wb[2] - wb[0])) // 2
        wy = int(h * 0.86)
        draw.text(
            (wx, wy),
            BRAND_WATERMARK,
            font=wm_font,
            fill=(255, 255, 255, 175),
            stroke_width=2,
            stroke_fill=(0, 0, 0, 210),
        )

    img.save(out_png)

def _find_bgm():
    candidates = [BGM_FILE, "bgm.mp3", "bgm (11).mp3", "bgm.wav"]
    for c in candidates:
        if c and os.path.isfile(c) and os.path.getsize(c) > 4096:
            return os.path.abspath(c)
    for m in sorted(glob.glob("bgm*.mp3")):
        if os.path.getsize(m) > 4096:
            return os.path.abspath(m)
    return None


def render_tiktok_clip(src_video, clip_info, out_mp4, wd, lang, clip_idx=1, audio_mode="original", segments=None):
    """
    Render a single 2-5 min clip into TikTok 9:16 vertical MP4 with crystal-clear
    frame-accurate audio-video sync.
    """
    w, h, fps = TIKTOK_WIDTH, TIKTOK_HEIGHT, TIKTOK_FPS
    start_s = float(clip_info["start_sec"])
    end_s = float(clip_info["end_sec"])
    clip_dur = max(1.0, end_s - start_s)

    overlay_png = os.path.join(wd, f"overlay_{clip_idx}.png")
    build_tiktok_overlay_png(
        overlay_png,
        w,
        h,
        clip_info.get("hook_top", ""),
        clip_info.get("hook_bottom", ""),
        lang,
    )

    if TIKTOK_FIT_MODE == "crop":
        v_chain = (
            f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},"
            f"eq=contrast=1.06:saturation=1.08:brightness=-0.02"
        )
    else:
        # Immersive zoomed foreground (~54% vertical height!) over deep dark blurred 9:16 backdrop
        fg_h = int(h * 0.54)
        v_chain = (
            f"split=2[vbg][vfg];"
            f"[vbg]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},"
            f"boxblur=30:30,eq=brightness=-0.34:contrast=1.12[bg];"
            f"[vfg]scale=-2:{fg_h}:force_original_aspect_ratio=increase,crop={w}:{fg_h},"
            f"eq=contrast=1.10:saturation=1.08:brightness=-0.02[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2"
        )

    # Check if AI Voiceover mode was requested
    ai_voice_mp3 = None
    if audio_mode == "ai_voice" and segments:
        clip_text = " ".join(
            seg["text"] for seg in segments if seg["end"] >= start_s and seg["start"] <= end_s
        ).strip()
        if clip_text:
            cand_mp3 = os.path.join(wd, f"ai_voice_{clip_idx}.mp3")
            if _synthesize_ai_voice(clip_text, cand_mp3, lang):
                ai_voice_mp3 = cand_mp3

    bgm_path = _find_bgm() if MIX_BGM else None
    fade_out_st = max(0.2, clip_dur - 0.6)

    if ai_voice_mp3:
        # Speed-sync the video clip cleanly to match the exact AI voiceover length
        voice_dur = max(1.0, media_duration(ai_voice_mp3))
        eff_speed = max(0.75, min(1.80, clip_dur / voice_dur))
        fade_out_v = max(0.2, voice_dur - 0.6)
        fc = (
            f"[0:v]setpts=(PTS-STARTPTS)/{eff_speed:.6f},fps={fps},{v_chain},"
            f"fade=t=in:st=0:d=0.3,fade=t=out:st={fade_out_v:.2f}:d=0.5[vbase];"
            f"[vbase][1:v]overlay=0:0,format=yuv420p[vout];"
            f"[2:a]aresample=44100,aformat=channel_layouts=stereo,"
            f"highpass=f=75,acompressor=threshold=-18dB:ratio=2.2:attack=15:release=150,"
            f"loudnorm=I=-14:TP=-1.5:LRA=11,afade=t=in:st=0:d=0.08,afade=t=out:st={fade_out_v:.2f}:d=0.5[aout]"
        )
        fc_path = os.path.join(wd, f"clip_{clip_idx}.filter")
        with open(fc_path, "w", encoding="utf-8") as f:
            f.write(fc)
        run(
            [
                "ffmpeg", "-y",
                "-ss", f"{start_s:.3f}", "-t", f"{clip_dur:.3f}", "-i", src_video,
                "-i", overlay_png,
                "-i", ai_voice_mp3,
                "-filter_complex_script", fc_path,
                "-map", "[vout]", "-map", "[aout]",
                "-t", f"{voice_dur:.3f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-r", str(fps),
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                out_mp4,
            ],
            timeout=900,
        )
        return

    # Default: Original Video Voice/Audio with Frame-Accurate Sync + Broadcast Voice Clarity
    src_info = probe_media(src_video)
    if src_info["has_audio"]:
        if bgm_path:
            vol = max(0.03, min(0.35, BGM_VOLUME))
            fc = (
                f"[0:v]setpts=PTS-STARTPTS,fps={fps},{v_chain},"
                f"fade=t=in:st=0:d=0.25,fade=t=out:st={fade_out_st:.2f}:d=0.5[vbase];"
                f"[vbase][1:v]overlay=0:0,format=yuv420p[vout];"
                f"[0:a]asetpts=PTS-STARTPTS,aresample=async=1:first_pts=0,"
                f"aformat=sample_rates=44100:channel_layouts=stereo,"
                f"highpass=f=75,equalizer=f=3000:t=q:w=1.4:g=1.8,"
                f"loudnorm=I=-14:TP=-1.5:LRA=11,asplit=2[v_main][v_sc];"
                f"[2:a]aresample=44100,aformat=channel_layouts=stereo,volume={vol:.3f},"
                f"atrim=0:{clip_dur:.3f},asetpts=PTS-STARTPTS[bgm_pre];"
                f"[bgm_pre][v_sc]sidechaincompress=threshold=0.04:ratio=2.2:attack=25:release=380[bgm_duck];"
                f"[v_main][bgm_duck]amix=inputs=2:duration=first:normalize=0,"
                f"afade=t=in:st=0:d=0.10,afade=t=out:st={fade_out_st:.2f}:d=0.5,alimiter=limit=0.95[aout]"
            )
            inputs = [
                "-ss", f"{start_s:.3f}", "-t", f"{clip_dur:.3f}", "-i", src_video,
                "-i", overlay_png,
                "-stream_loop", "-1", "-i", bgm_path,
            ]
        else:
            fc = (
                f"[0:v]setpts=PTS-STARTPTS,fps={fps},{v_chain},"
                f"fade=t=in:st=0:d=0.25,fade=t=out:st={fade_out_st:.2f}:d=0.5[vbase];"
                f"[vbase][1:v]overlay=0:0,format=yuv420p[vout];"
                f"[0:a]asetpts=PTS-STARTPTS,aresample=async=1:first_pts=0,"
                f"aformat=sample_rates=44100:channel_layouts=stereo,"
                f"highpass=f=75,equalizer=f=3000:t=q:w=1.4:g=1.8,"
                f"loudnorm=I=-14:TP=-1.5:LRA=11,"
                f"afade=t=in:st=0:d=0.10,afade=t=out:st={fade_out_st:.2f}:d=0.5,alimiter=limit=0.95[aout]"
            )
            inputs = [
                "-ss", f"{start_s:.3f}", "-t", f"{clip_dur:.3f}", "-i", src_video,
                "-i", overlay_png,
            ]

        fc_path = os.path.join(wd, f"clip_{clip_idx}.filter")
        with open(fc_path, "w", encoding="utf-8") as f:
            f.write(fc)
        run(
            [
                "ffmpeg", "-y", *inputs,
                "-filter_complex_script", fc_path,
                "-map", "[vout]", "-map", "[aout]",
                "-t", f"{clip_dur:.3f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-r", str(fps),
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                out_mp4,
            ],
            timeout=900,
        )
    else:
        # Video without audio stream
        fc = (
            f"[0:v]setpts=PTS-STARTPTS,fps={fps},{v_chain}[vbase];"
            f"[vbase][1:v]overlay=0:0,format=yuv420p[vout]"
        )
        fc_path = os.path.join(wd, f"clip_{clip_idx}.filter")
        with open(fc_path, "w", encoding="utf-8") as f:
            f.write(fc)
        run(
            [
                "ffmpeg", "-y",
                "-ss", f"{start_s:.3f}", "-t", f"{clip_dur:.3f}", "-i", src_video,
                "-i", overlay_png,
                "-filter_complex_script", fc_path,
                "-map", "[vout]", "-an",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-r", str(fps),
                "-movflags", "+faststart",
                out_mp4,
            ],
            timeout=900,
        )


def extract_reel_thumb(clip_mp4, thumb_jpg):
    dur = media_duration(clip_mp4)
    ts = min(max(dur * 0.25, 1.0), max(dur - 0.5, 0.2))
    run(
        ["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", clip_mp4, "-frames:v", "1", "-q:v", "3", thumb_jpg],
        timeout=60,
    )


# ==================================================================
# Telegram Intake & Upload (Works 100% with ONLY TELEGRAM_BOT_TOKEN!
# Zero TELEGRAM_SESSION_STRING needed — uses Bot API getUpdates +
# Bot API / Telethon bot_token for large files up to 2 GB)
# ==================================================================

OFFSET_FILE = os.getenv("OFFSET_FILE", "tg_last_offset.txt").strip() or "tg_last_offset.txt"


def _tg_bot_url(method):
    return f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/{method}"


def _tg_send_text_bot(chat_id, text):
    try:
        r = requests.post(
            _tg_bot_url("sendMessage"),
            data={"chat_id": str(chat_id), "text": text[:4096]},
            timeout=25,
        )
        return r.status_code == 200
    except Exception as e:
        print(f"Telegram sendMessage warning: {str(e)[:120]}")
        return False


def _load_done_ids():
    if not os.path.exists(DONE_FILE):
        return set()
    with open(DONE_FILE, "r", encoding="utf-8") as f:
        return {ln.strip() for ln in f if ln.strip()}


def _save_done_id(msg_key):
    with open(DONE_FILE, "a", encoding="utf-8") as f:
        f.write(f"{msg_key}\n")


def _load_offset():
    if not os.path.exists(OFFSET_FILE):
        return 0
    try:
        return int(open(OFFSET_FILE, "r", encoding="utf-8").read().strip() or "0")
    except Exception:
        return 0


def _save_offset(val):
    with open(OFFSET_FILE, "w", encoding="utf-8") as f:
        f.write(f"{int(val)}\n")


def _parse_caption_flags(caption_text):
    """Allow optional overrides in the Telegram video caption: #si, #en, #ai_voice."""
    low = (caption_text or "").lower()
    lang_ovr = REEL_LANGUAGE
    if "#si" in low or "#sinhala" in low:
        lang_ovr = "si"
    elif "#en" in low or "#english" in low:
        lang_ovr = "en"
    a_mode = "ai_voice" if "#ai_voice" in low else AUDIO_MODE
    return lang_ovr, a_mode


def _chat_matches_filter(msg_chat, filter_str):
    if not filter_str:
        return True
    target = filter_str.strip()
    cid = str((msg_chat or {}).get("id", "")).strip()
    if cid and cid == target:
        return True
    uname = ((msg_chat or {}).get("username") or "").strip().lower()
    if uname and target.lstrip("@").lower() == uname:
        return True
    return False


def _download_tg_video_bot_api(file_id, dest_path):
    r = requests.get(_tg_bot_url("getFile"), params={"file_id": file_id}, timeout=30)
    r.raise_for_status()
    fpath = (r.json().get("result") or {}).get("file_path")
    if not fpath:
        raise RuntimeError("Telegram Bot API getFile returned empty file_path (file may be > 20 MB).")
    dl_url = f"https://api.telegram.org/file/bot{TELEGRAM_BOT_TOKEN}/{fpath}"
    with requests.get(dl_url, stream=True, timeout=300) as dr:
        dr.raise_for_status()
        with open(dest_path, "wb") as out_f:
            for chunk in dr.iter_content(chunk_size=1024 * 256):
                if chunk:
                    out_f.write(chunk)
    return os.path.exists(dest_path) and os.path.getsize(dest_path) > 10000


async def _download_tg_video_telethon_bot(chat_id, msg_id, dest_path):
    """Download videos > 20 MB (up to 2 GB) using Telethon with ONLY TELEGRAM_BOT_TOKEN."""
    if not (HAS_TELETHON and TELEGRAM_API_ID and TELEGRAM_API_HASH and TELEGRAM_BOT_TOKEN):
        raise RuntimeError(
            "Video is > 20 MB. Set TELEGRAM_API_ID, TELEGRAM_API_HASH, and TELEGRAM_BOT_TOKEN for up to 2 GB downloads."
        )
    sess_file = tempfile.mktemp(prefix="tg_dl_bot_")
    client = TelegramClient(sess_file, TELEGRAM_API_ID, TELEGRAM_API_HASH)
    await client.start(bot_token=TELEGRAM_BOT_TOKEN)
    try:
        entity = int(chat_id) if str(chat_id).lstrip("-").isdigit() else chat_id
        msg = await client.get_messages(entity, ids=int(msg_id))
        if not msg or not msg.media:
            raise RuntimeError(f"Could not fetch message {msg_id} via Telethon bot.")
        await client.download_media(msg, file=dest_path)
    finally:
        await client.disconnect()
        for f in glob.glob(sess_file + "*"):
            try:
                os.remove(f)
            except Exception:
                pass
    return os.path.exists(dest_path) and os.path.getsize(dest_path) > 10000


def _upload_via_curl_bot_api(chat_id, video_path, thumb_path, caption, dur_sec):
    """Fallback uploader using native curl HTTP/2 + built-in retries (immune to urllib3 SSL 104 resets)."""
    cmd = [
        "curl", "-fsSL",
        "--retry", "4",
        "--retry-delay", "4",
        "--retry-all-errors",
        "--max-time", "600",
        "-F", f"chat_id={chat_id}",
        "-F", f"caption={caption[:1024]}",
        "-F", "supports_streaming=true",
        "-F", f"width={TIKTOK_WIDTH}",
        "-F", f"height={TIKTOK_HEIGHT}",
        "-F", f"duration={dur_sec}",
        "-F", f"video=@{video_path};type=video/mp4",
    ]
    if thumb_path and os.path.exists(thumb_path):
        cmd += ["-F", f"thumbnail=@{thumb_path};type=image/jpeg"]
    cmd.append(_tg_bot_url("sendVideo"))
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=660)
    if res.returncode != 0:
        raise RuntimeError(f"curl sendVideo failed (rc={res.returncode}): {(res.stderr or res.stdout)[-300:]}")
    try:
        j = json.loads(res.stdout or "{}")
        if not j.get("ok"):
            raise RuntimeError(f"Telegram API error: {str(j)[:250]}")
    except json.JSONDecodeError:
        pass
    return True


def _upload_via_telethon_bot(chat_id, video_path, thumb_path, caption, dur_sec):
    """Chunked MTProto uploader via Telethon bot_token (handles up to 2 GB cleanly)."""
    if not (HAS_TELETHON and TELEGRAM_API_ID and TELEGRAM_API_HASH and TELEGRAM_BOT_TOKEN):
        raise RuntimeError("Telethon credentials (TELEGRAM_API_ID / TELEGRAM_API_HASH) not set.")

    async def _send_mtproto():
        sess_file = tempfile.mktemp(prefix="tg_ul_bot_")
        client = TelegramClient(sess_file, TELEGRAM_API_ID, TELEGRAM_API_HASH)
        await client.start(bot_token=TELEGRAM_BOT_TOKEN)
        try:
            target = int(chat_id) if str(chat_id).lstrip("-").isdigit() else chat_id
            await client.send_file(
                target,
                file=video_path,
                thumb=thumb_path if (thumb_path and os.path.exists(thumb_path)) else None,
                caption=caption[:1024],
                supports_streaming=True,
                attributes=[
                    DocumentAttributeVideo(
                        duration=dur_sec,
                        w=TIKTOK_WIDTH,
                        h=TIKTOK_HEIGHT,
                        supports_streaming=True,
                    )
                ],
            )
        finally:
            await client.disconnect()
            for f in glob.glob(sess_file + "*"):
                try:
                    os.remove(f)
                except Exception:
                    pass

    asyncio.run(_send_mtproto())
    return True


def _compress_to_bot_api_limit(video_path, max_mb=46.0):
    """
    If a 2-5 min reel exceeds 46 MB, re-encode video stream cleanly to fit comfortably
    under Telegram Bot API's 50 MB limit so it ALWAYS uploads via Bot API (zero Telethon PeerChannel errors).
    """
    size_mb = os.path.getsize(video_path) / (1024 * 1024)
    if size_mb <= max_mb:
        return video_path
    dur_sec = max(10.0, media_duration(video_path))
    target_total_kbps = int(((max_mb - 1.5) * 8192.0) / dur_sec)
    audio_kbps = 128
    video_kbps = max(450, target_total_kbps - audio_kbps)
    shrunk = video_path + "_46mb.mp4"
    print(f"Reel is {size_mb:.1f} MB (> {max_mb:.0f} MB). Compressing cleanly to ~{video_kbps}k video + {audio_kbps}k audio...")
    run(
        [
            "ffmpeg", "-y", "-i", video_path,
            "-c:v", "libx264", "-preset", "veryfast",
            "-b:v", f"{video_kbps}k", "-maxrate", f"{int(video_kbps * 1.15)}k", "-bufsize", f"{video_kbps * 2}k",
            "-c:a", "aac", "-b:a", f"{audio_kbps}k",
            "-movflags", "+faststart",
            shrunk,
        ],
        timeout=900,
    )
    if os.path.exists(shrunk) and os.path.getsize(shrunk) > 20000:
        shutil.move(shrunk, video_path)
        new_mb = os.path.getsize(video_path) / (1024 * 1024)
        print(f"Compressed reel ready: {new_mb:.1f} MB (under 50 MB Bot API limit!)")
    return video_path


def _resolve_telegram_target(chat_id_str):
    s = str(chat_id_str or "").strip()
    if s.lstrip("-").isdigit():
        return int(s)
    return s


def _upload_via_telethon_exact(target_chat, video_path, thumb_path, caption, dur_sec):
    """Exact same Telethon MTProto exporter (up to 2 GB) as dr_bob_sinhala_youtube_bot.py."""
    if not (HAS_TELETHON and TELEGRAM_API_ID and TELEGRAM_API_HASH and (TELEGRAM_BOT_TOKEN or TELEGRAM_SESSION_STRING)):
        return False
    target = _resolve_telegram_target(target_chat)

    async def _send():
        sess_tmp = tempfile.mktemp(prefix="tg_bot_")
        if TELEGRAM_SESSION_STRING:
            client = TelegramClient(StringSession(TELEGRAM_SESSION_STRING), TELEGRAM_API_ID, TELEGRAM_API_HASH)
            await client.start()
        else:
            client = TelegramClient(sess_tmp, TELEGRAM_API_ID, TELEGRAM_API_HASH)
            await client.start(bot_token=TELEGRAM_BOT_TOKEN)
        try:
            await client.send_file(
                target,
                file=video_path,
                thumb=thumb_path if (thumb_path and os.path.exists(thumb_path)) else None,
                caption=caption[:1024],
                supports_streaming=True,
                attributes=[
                    DocumentAttributeVideo(
                        duration=dur_sec,
                        w=TIKTOK_WIDTH,
                        h=TIKTOK_HEIGHT,
                        supports_streaming=True,
                    )
                ],
            )
        finally:
            await client.disconnect()
            for f in glob.glob(sess_tmp + "*"):
                try:
                    os.remove(f)
                except Exception:
                    pass

    asyncio.run(_send())
    return True


def _upload_reel_to_telegram(chat_id, video_path, thumb_path, caption, fallback_chat_id=None):
    """
    Hybrid Exporter matching dr_bob_sinhala_youtube_bot.py:
    1. Primary: Telethon MTProto upload (up to 2 GB, zero compression needed) to target chat & fallback DM chat.
    2. Fallback: If Telethon fails (e.g. uncached PeerChannel), auto-clamps <= 46 MB and sends via curl / Bot API.
    """
    dur_sec = int(round(media_duration(video_path)))
    size_mb = os.path.getsize(video_path) / (1024 * 1024)

    targets = [str(chat_id)]
    if fallback_chat_id and str(fallback_chat_id) != str(chat_id):
        targets.append(str(fallback_chat_id))

    last_err = None

    # 1. Primary: Exact same Telethon MTProto upload as Dr. Bob bot (up to 2 GB!)
    if HAS_TELETHON and TELEGRAM_API_ID and TELEGRAM_API_HASH and (TELEGRAM_BOT_TOKEN or TELEGRAM_SESSION_STRING):
        for target_chat in targets:
            try:
                print(f"Uploading reel ({size_mb:.1f} MB) to {target_chat} via Telethon MTProto (up to 2 GB)...")
                if _upload_via_telethon_exact(target_chat, video_path, thumb_path, caption, dur_sec):
                    print("Telegram MTProto upload complete!")
                    return True
            except Exception as te:
                last_err = te
                print(f"Telethon MTProto note ({target_chat}): {str(te)[:160]}")

    # 2. Fallback: Auto-compress <= 46 MB & upload via curl / Bot API (never fails on PeerChannel!)
    video_path = _compress_to_bot_api_limit(video_path, max_mb=46.0)
    size_mb = os.path.getsize(video_path) / (1024 * 1024)
    for target_chat in targets:
        if shutil.which("curl"):
            try:
                print(f"Uploading reel ({size_mb:.1f} MB) to {target_chat} via curl Bot API fallback...")
                return _upload_via_curl_bot_api(target_chat, video_path, thumb_path, caption, dur_sec)
            except Exception as ce:
                last_err = ce
                print(f"curl upload warning ({str(ce)[:140]}), trying Python requests...")

        for attempt in range(1, 4):
            sess = requests.Session()
            files = {}
            try:
                print(f"Uploading reel ({size_mb:.1f} MB) to {target_chat} via requests (attempt {attempt}/3)...")
                files["video"] = (os.path.basename(video_path), open(video_path, "rb"), "video/mp4")
                if thumb_path and os.path.exists(thumb_path):
                    files["thumbnail"] = (os.path.basename(thumb_path), open(thumb_path, "rb"), "image/jpeg")
                data = {
                    "chat_id": target_chat,
                    "caption": caption[:1024],
                    "supports_streaming": "true",
                    "width": str(TIKTOK_WIDTH),
                    "height": str(TIKTOK_HEIGHT),
                    "duration": str(dur_sec),
                }
                r = sess.post(
                    _tg_bot_url("sendVideo"),
                    data=data,
                    files=files,
                    headers={"Connection": "close"},
                    timeout=(30, 600),
                )
                r.raise_for_status()
                return True
            except Exception as re_err:
                last_err = re_err
                print(f"requests upload attempt {attempt}/3 failed: {str(re_err)[:140]}")
                time.sleep(attempt * 3)
            finally:
                for _, fobj, _ in files.values():
                    try:
                        fobj.close()
                    except Exception:
                        pass
                sess.close()

    raise RuntimeError(f"All Telegram upload methods failed: {last_err}")

def _process_telegram_bot_updates_once():
    """
    Poll Telegram Bot API getUpdates for new videos sent directly to the bot (DM)
    or posted/forwarded into a group/channel where the bot is an Admin.
    Requires ONLY TELEGRAM_BOT_TOKEN (no TELEGRAM_SESSION_STRING needed!).
    """
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set in GitHub Secrets.")

    offset = _load_offset()
    done_ids = _load_done_ids()

    params = {"timeout": 5, "limit": 50}
    if offset > 0:
        params["offset"] = offset

    r = requests.get(_tg_bot_url("getUpdates"), params=params, timeout=30)
    r.raise_for_status()
    updates = r.json().get("result") or []

    if not updates:
        print("No new Telegram updates found.")
        return False

    max_upd_id = offset
    processed_any = False

    for upd in updates:
        upd_id = int(upd.get("update_id", 0))
        if upd_id >= max_upd_id:
            max_upd_id = upd_id + 1

        msg = upd.get("message") or upd.get("channel_post") or upd.get("edited_message")
        if not isinstance(msg, dict):
            continue

        msg_chat = msg.get("chat") or {}
        chat_id = msg_chat.get("id")
        msg_id = msg.get("message_id")
        if not chat_id or not msg_id:
            continue

        # If TELEGRAM_INPUT_CHAT_ID is explicitly set and not matching, still allow direct DM to bot
        chat_type = (msg_chat.get("type") or "").lower()
        if TELEGRAM_INPUT_CHAT_ID and chat_type != "private":
            if not _chat_matches_filter(msg_chat, TELEGRAM_INPUT_CHAT_ID):
                continue

        cap_text = (msg.get("caption") or msg.get("text") or "").strip()
        if "#TikTokReelReady" in cap_text or "Viral TikTok Reel" in cap_text:
            continue

        # Detect video or video-document attachment
        vid_obj = msg.get("video")
        if not vid_obj:
            doc = msg.get("document") or {}
            if str(doc.get("mime_type") or "").startswith("video/"):
                vid_obj = doc
        if not vid_obj or not vid_obj.get("file_id"):
            continue

        msg_key = f"{chat_id}:{msg_id}"
        if msg_key in done_ids:
            continue

        file_id = vid_obj["file_id"]
        file_size = int(vid_obj.get("file_size") or 0)
        orig_name = vid_obj.get("file_name") or (cap_text.splitlines()[0][:80] if cap_text else "Uploaded Video")
        out_chat = str(chat_id) if chat_type == "private" else (TELEGRAM_OUTPUT_CHAT_ID or str(chat_id))

        print(f"\n=== Found new Telegram video (chat={chat_id}, msg_id={msg_id}, size={file_size/1048576:.1f} MB) ===")
        _tg_send_text_bot(
            out_chat,
            f"📥 වීඩියෝව ලැබුණා! දැන් AI මගින් හොඳම Viral 2-5 min TikTok ක්ලිප් හොයනවා...",
        )

        with tempfile.TemporaryDirectory() as wd:
            src_path = os.path.join(wd, f"tg_video_{msg_id}.mp4")
            if file_size > 0 and file_size <= 19.5 * 1024 * 1024:
                print("Downloading video via Telegram Bot API...")
                _download_tg_video_bot_api(file_id, src_path)
            else:
                try:
                    print("Downloading video (>20 MB) via Telethon bot_token...")
                    asyncio.run(_download_tg_video_telethon_bot(chat_id, msg_id, src_path))
                except Exception as te:
                    print(f"Telethon bot download note ({str(te)[:120]}), trying Bot API fallback...")
                    _download_tg_video_bot_api(file_id, src_path)

            src_info = probe_media(src_path)
            total_dur = src_info["duration"]
            if total_dur < MIN_SOURCE_DURATION_SEC:
                print(f"Skipping msg {msg_id}: duration {total_dur:.1f}s < {MIN_SOURCE_DURATION_SEC}s.")
                _tg_send_text_bot(out_chat, f"ℹ️ මේ වීඩියෝව විනාඩි 2ට වඩා කෙටියි ({int(total_dur)}s), ඒ නිසා skip කළා.")
                _save_done_id(msg_key)
                done_ids.add(msg_key)
                continue

            lang_ovr, audio_mode = _parse_caption_flags(cap_text)
            segments, detected_lang = transcribe_video_with_lang(src_path, wd, lang_override=lang_ovr)

            clips = select_viral_clips(
                segments,
                total_dur,
                lang=detected_lang,
                video_title=orig_name,
                max_clips=MAX_CLIPS_PER_VIDEO,
            )
            print(f"Selected {len(clips)} viral clip(s) in {detected_lang.upper()}.")

            for idx, clip in enumerate(clips, start=1):
                out_mp4 = os.path.join(wd, f"tiktok_reel_{msg_id}_part{idx}.mp4")
                thumb_jpg = os.path.join(wd, f"thumb_{msg_id}_part{idx}.jpg")
                clip_dur = clip["end_sec"] - clip["start_sec"]
                # Let Gemini listen directly to this clip's audio for 100% spelling-accurate Sinhala/English caption!
                gem_cap = generate_gemini_audio_caption(
                    src_path, clip["start_sec"], clip["end_sec"], detected_lang, wd, clip_idx=idx, video_title=orig_name
                )
                if gem_cap:
                    if gem_cap.get("hook_top"):
                        clip["hook_top"] = gem_cap["hook_top"]
                    if gem_cap.get("hook_bottom"):
                        clip["hook_bottom"] = gem_cap["hook_bottom"]
                    if gem_cap.get("title"):
                        clip["title"] = gem_cap["title"]
                    if gem_cap.get("caption"):
                        clip["caption"] = gem_cap["caption"]
                    if gem_cap.get("hashtags"):
                        clip["hashtags"] = gem_cap["hashtags"]
                    print(f"  Gemini Audio Hook -> {clip['hook_top']} | {clip['hook_bottom']}")
                print(
                    f"Rendering Clip {idx}/{len(clips)}: "
                    f"{fmt_mmss(clip['start_sec'])} - {fmt_mmss(clip['end_sec'])} ({clip_dur:.1f}s)..."
                )
                render_tiktok_clip(
                    src_path,
                    clip,
                    out_mp4,
                    wd,
                    lang=detected_lang,
                    clip_idx=idx,
                    audio_mode=audio_mode,
                    segments=segments,
                )
                extract_reel_thumb(out_mp4, thumb_jpg)

                header = (
                    f"🎬 Viral TikTok Reel {idx}/{len(clips)} "
                    f"({fmt_mmss(clip['start_sec'])} - {fmt_mmss(clip['end_sec'])})"
                )
                post_caption = (
                    f"{header}\n"
                    f"🔥 {clip.get('title', '')}\n\n"
                    f"{clip.get('caption', '')}\n\n"
                    f"{clip.get('hashtags', '')} #TikTokReelReady"
                )[:1024]

                _upload_reel_to_telegram(out_chat, out_mp4, thumb_jpg, post_caption, fallback_chat_id=chat_id)
                print(f"Uploaded Reel {idx}/{len(clips)} to Telegram!")

            _save_done_id(msg_key)
            done_ids.add(msg_key)
            processed_any = True

    if max_upd_id > offset:
        _save_offset(max_upd_id)

    return processed_any


# ==================================================================
# Offline Self-Test (--test)
# ==================================================================


def run_self_test(out_path="test_tiktok_reel.mp4"):
    print("Running offline TikTok 9:16 + Sinhala Overlay + Audio Sync self-test...")
    with tempfile.TemporaryDirectory() as wd:
        src = os.path.join(wd, "dummy_long.mp4")
        run(
            [
                "ffmpeg", "-y",
                "-f", "lavfi", "-i", "testsrc=duration=12:size=1280x720:rate=30",
                "-f", "lavfi", "-i", "sine=frequency=320:duration=12",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                src,
            ],
            timeout=120,
        )
        dummy_clip = {
            "start_sec": 1.0,
            "end_sec": 9.0,
            "title": "Test Reel",
            "hook_top": "මූණ දිහා බැලුවොත් මරන අභිරහස!",
            "hook_bottom": "අවසානය වෙනකම් බලන්න...",
        }
        render_tiktok_clip(src, dummy_clip, out_path, wd, lang="si", clip_idx=1, audio_mode="original")
        info = probe_media(out_path)
        print(
            f"Self-test PASSED! Output: {out_path} | "
            f"{info['width']}x{info['height']} | {info['duration']:.2f}s | audio={info['has_audio']}"
        )


def main():
    if "--test" in sys.argv:
        run_self_test()
        return

    watch_mode = "--watch" in sys.argv
    if watch_mode:
        print(f"Watching Telegram Bot updates every {WATCH_POLL_SEC}s for new long videos...")
        while True:
            try:
                _process_telegram_bot_updates_once()
            except KeyboardInterrupt:
                print("Stopped by user.")
                break
            except Exception as e:
                print(f"Watch loop error: {e}")
            time.sleep(WATCH_POLL_SEC)
    else:
        found = _process_telegram_bot_updates_once()
        if not found:
            print("No new unprocessed long videos found in Telegram.")


if __name__ == "__main__":
    main()
