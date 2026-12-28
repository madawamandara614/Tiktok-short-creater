# Telegram Viral TikTok Reels Bot (Sinhala & English)

## GitHub Secrets Required
- `TELEGRAM_API_ID`
- `TELEGRAM_API_HASH`
- `TELEGRAM_SESSION_STRING` (recommended for 2 GB downloads/uploads) or `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID` (optional: `TELEGRAM_INPUT_CHAT_ID`, `TELEGRAM_OUTPUT_CHAT_ID`)
- `GEMINI_API_KEYS` (or `GEMINI_API_KEY`)
- `GROQ_API_KEY`

## Optional Telegram Video Caption Tags
- `#si` — Force Sinhala hooks/captions
- `#en` — Force English hooks/captions
- `#ai_voice` — Generate synced AI voiceover instead of original audio

## Run Locally / Termux
```bash
pip install -r requirements.txt
python3 telegram_viral_reels_bot.py --test
python3 telegram_viral_reels_bot.py --watch
```
