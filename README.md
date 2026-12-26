# J.A.R.V.I.S — Personal AI Voice Assistant

A Python-based voice-activated desktop assistant inspired by J.A.R.V.I.S that listens to voice commands, responds using text-to-speech, and automates everyday tasks.

## Features

- **Voice Recognition:** Listens and transcribes spoken commands in real time.
- **Text-to-Speech (TTS):** Responds audibly using offline or cloud-based speech synthesis.
- **Task Automation:** Opens applications, searches the web, fetches Wikipedia summaries, tells the time/date, and plays media.
- **AI Integration:** Answers general queries and handles conversational prompts (if connected to an LLM API).

## Tech Stack

- **Language:** Python 3
- **Speech Recognition:** `SpeechRecognition`, `PyAudio`
- **Text-to-Speech:** `pyttsx3` / `gTTS`
- **Utilities:** `wikipedia`, `webbrowser`, `os`, `datetime`

## Project Structure

```text
jarvis-assistant/
├── main.py          # Main J.A.R.V.I.S assistant script
├── .env             # API keys and secrets (excluded from Git)
├── .gitignore
└── README.md
