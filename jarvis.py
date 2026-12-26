from contextlib import contextmanager
import datetime
import io
import math
import os
from pathlib import Path
import queue
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
import urllib.parse
import urllib.request
import webbrowser

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import cv2
from dotenv import load_dotenv
import edge_tts
from faster_whisper import WhisperModel
from google import genai
from google.genai import types
import mss
import numpy as np
from PIL import Image
import psutil
import pygame
import speech_recognition as sr

try:
    from ddgs import DDGS
except ImportError:
    DDGS = None

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

# --- Daily-Driver Configuration ---
ASSISTANT_NAME = "JARVIS."
USER_TITLE = "Sir"
DEFAULT_CITY = "Kolkata"  # Used when you ask for weather or Daily Briefing without naming a city

# Free-tier automatic fallback chain (rotates automatically on 429 rate limits)
MODEL_CHAIN = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]
EMBED_MODEL = "gemini-embedding-2"
EMBED_DIMS = 768

VOICE_NAME = "en-GB-RyanNeural"  # Free realistic British neural voice
VOICE_RATE = "+6%"

MIC_INDEX = None  # Keep None for default, or set your 'pulse'/'pipewire' index
WHISPER_MODEL_SIZE = "small"  # "tiny" (fastest), "base" (balanced), "small" (most accurate)
CONVERSATION_TIMEOUT = 30

WAKE_WORDS = ("jarvis", "jervis", "javis", "harvis", "charvis")
CUSTOM_VOCAB = (
    "Jarvis, morning briefing, daily briefing, weather, news, search, "
    "remind me, timer, pomodoro, focus mode, pause music, resume music, next song, previous song, "
    "volume up, volume down, brightness, lock screen, look at my screen, webcam, clipboard, "
    "find file, read PDF, remember, forget, task, open VS Code, open PyCharm, open terminal, "
    "system status, battery, standby, shutdown, exit."
)

# Keep DB inside the project directory even when launched from Linux autostart
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "jarvis_daily.db"
ENV_PATH = BASE_DIR / ".env"

# Directories searched by find_files (skips heavy build/venv folders)
SEARCH_ROOTS = [
    Path.home() / "PycharmProjects",
    Path.home() / "Documents",
    Path.home() / "Desktop",
    Path.home() / "Downloads",
]
SKIP_DIRS = {".venv", "venv", ".git", "node_modules", "__pycache__", ".cache", ".idea"}

# --- Shared Thread State ---
ui_queue: queue.Queue = queue.Queue()
speech_lock = threading.Lock()
brain_lock = threading.Lock()
stop_event = threading.Event()
mic_muted = threading.Event()


def ui_post(kind: str, payload) -> None:
    ui_queue.put((kind, payload))


def ui_log(sender: str, text: str, tag: str = "system") -> None:
    print(f"{sender}: {text}")
    ui_post("log", (sender, text, tag))


def ui_status(label: str, color: str) -> None:
    ui_post("status", (label, color))


def desktop_notify(title: str, body: str) -> None:
    """Send a native Linux desktop notification banner."""
    if shutil.which("notify-send"):
        try:
            subprocess.Popen(
                ["notify-send", "-a", ASSISTANT_NAME, title, body],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass


@contextmanager
def suppress_audio_warnings():
    """Suppress C-level ALSA/JACK stderr noise without hiding Python errors."""
    sys.stderr.flush()
    devnull = os.open(os.devnull, os.O_WRONLY)
    old_stderr = os.dup(2)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(old_stderr, 2)
        os.close(devnull)
        os.close(old_stderr)


# --- 1. Initialize Gemini Client ---
load_dotenv(dotenv_path=ENV_PATH)
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError(f"GEMINI_API_KEY not found in {ENV_PATH}.")

client = genai.Client(api_key=api_key)


def compute_embedding(text: str) -> np.ndarray | None:
    """Compute a normalized 768-dim semantic vector (gracefully returns None if offline/limited)."""
    try:
        resp = client.models.embed_content(
            model=EMBED_MODEL,
            contents=text,
            config=types.EmbedContentConfig(output_dimensionality=EMBED_DIMS),
        )
        vec = np.array(resp.embeddings[0].values, dtype=np.float32)
        norm = np.linalg.norm(vec)
        return (vec / norm) if norm > 0 else vec
    except Exception:
        return None


# --- 2. Persistent Daily Database (Memories, Tasks, Scheduled Reminders, History) ---
class DailyBrainDB:
    def __init__(self, path: Path):
        self.path = path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    fact TEXT UNIQUE NOT NULL,
                    embedding BLOB,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    done INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message TEXT NOT NULL,
                    due_ts REAL NOT NULL,
                    due_label TEXT NOT NULL,
                    fired INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def add_memory(self, fact: str, category: str = "personal") -> str:
        clean_fact = fact.strip()
        clean_cat = category.lower().strip()
        vec = compute_embedding(f"{clean_cat}: {clean_fact}")
        blob = vec.tobytes() if vec is not None else None
        now = datetime.datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memories (category, fact, embedding, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(fact) DO UPDATE SET category=excluded.category, embedding=excluded.embedding
                """,
                (clean_cat, clean_fact, blob, now),
            )
        return f"Saved to long-term memory [{clean_cat}]: {clean_fact}"

    def search_memories(self, query: str, top_k: int = 5) -> str:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT category, fact, embedding FROM memories ORDER BY id DESC"
            ).fetchall()
        if not rows:
            return "No long-term memories stored yet."

        q_vec = compute_embedding(query)
        if q_vec is not None:
            scored = []
            for cat, fact, blob in rows:
                if blob:
                    vec = np.frombuffer(blob, dtype=np.float32)
                    if vec.shape == q_vec.shape:
                        scored.append((float(np.dot(q_vec, vec)), cat, fact))
            if scored:
                scored.sort(key=lambda x: x[0], reverse=True)
                hits = [f"[{c}] {f}" for s, c, f in scored[:top_k] if s > 0.35]
                if hits:
                    return "Relevant memories: " + "; ".join(hits)

        # Offline / keyword fallback
        tokens = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2}
        matches = [
            f"[{c}] {f}"
            for c, f, _ in rows
            if tokens & set(re.findall(r"[a-z0-9]+", f"{c} {f}".lower()))
        ]
        if matches:
            return "Matching memories: " + "; ".join(matches[:top_k])
        return "Recent memories: " + "; ".join(f"[{c}] {f}" for c, f, _ in rows[:top_k])

    def recent_memories(self, limit: int = 12) -> list[tuple[str, str]]:
        with self._connect() as conn:
            return conn.execute(
                "SELECT category, fact FROM memories ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()

    def delete_memory(self, keyword: str) -> str:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM memories WHERE LOWER(fact) LIKE ? OR LOWER(category) LIKE ?",
                (f"%{keyword.lower()}%", f"%{keyword.lower()}%"),
            )
            return f"Deleted {cur.rowcount} memory entry(s) matching '{keyword}'."

    def add_task(self, content: str) -> str:
        now = datetime.datetime.now().strftime("%b %d %I:%M %p")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO tasks (content, done, created_at) VALUES (?, 0, ?)",
                (content.strip(), now),
            )
        return f"Added task: {content}"

    def list_tasks(self) -> list[tuple[int, str, str]]:
        with self._connect() as conn:
            return conn.execute(
                "SELECT id, content, created_at FROM tasks WHERE done = 0 ORDER BY id ASC"
            ).fetchall()

    def complete_task(self, keyword: str) -> str:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE tasks SET done = 1 WHERE done = 0 AND LOWER(content) LIKE ?",
                (f"%{keyword.lower()}%",),
            )
            return f"Marked {cur.rowcount} task(s) matching '{keyword}' as done."

    def add_reminder(self, message: str, due_dt: datetime.datetime) -> str:
        label = due_dt.strftime("%b %d at %I:%M %p")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO reminders (message, due_ts, due_label, fired) VALUES (?, ?, ?, 0)",
                (message.strip(), due_dt.timestamp(), label),
            )
        return f"Reminder scheduled for {label}: {message}"

    def list_reminders(self) -> list[tuple[int, str, str]]:
        with self._connect() as conn:
            return conn.execute(
                "SELECT id, message, due_label FROM reminders WHERE fired = 0 ORDER BY due_ts ASC"
            ).fetchall()

    def pop_due_reminders(self) -> list[tuple[int, str]]:
        now_ts = time.time()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, message FROM reminders WHERE fired = 0 AND due_ts <= ?",
                (now_ts,),
            ).fetchall()
            if rows:
                conn.executemany(
                    "UPDATE reminders SET fired = 1 WHERE id = ?",
                    [(rid,) for rid, _ in rows],
                )
        return rows

    def log_turn(self, role: str, message: str) -> None:
        if not message.strip():
            return
        now = datetime.datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO history (role, message, created_at) VALUES (?, ?, ?)",
                (role, message.strip(), now),
            )

    def recent_history(self, limit: int = 8) -> list[tuple[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, message FROM history ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return list(reversed(rows))


db = DailyBrainDB(DB_PATH)

# --- 3. Neural TTS with Offline espeak-ng Fallback ---
with suppress_audio_warnings():
    pygame.mixer.init()


def clean_for_speech(text: str) -> str:
    cleaned = re.sub(r"[*_`#]", "", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def speak(text: str) -> None:
    spoken = clean_for_speech(text)
    if not spoken:
        return
    with speech_lock:
        ui_status("SPEAKING", "#00E5FF")
        ui_log(ASSISTANT_NAME, spoken, "jarvis")
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                tmp_path = tmp.name
            edge_tts.Communicate(spoken, voice=VOICE_NAME, rate=VOICE_RATE).save_sync(tmp_path)
            pygame.mixer.music.load(tmp_path)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy() and not stop_event.is_set():
                time.sleep(0.05)
            pygame.mixer.music.unload()
        except Exception:
            # Seamless offline voice fallback so Jarvis never goes silent without Wi-Fi
            if shutil.which("espeak-ng"):
                try:
                    subprocess.run(["espeak-ng", "-s", "165", spoken], check=False)
                except Exception:
                    pass
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass


# --- 4. Vision Helpers ---
def _encode_jpeg(img: Image.Image, max_width: int = 1280) -> bytes:
    img = img.convert("RGB")
    if img.width > max_width:
        ratio = max_width / float(img.width)
        img = img.resize((max_width, int(img.height * ratio)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    return buf.getvalue()


def _capture_screen_jpeg() -> bytes:
    is_wayland = os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"
    tmp_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    tmp_path = tmp_file.name
    tmp_file.close()
    try:
        if is_wayland and shutil.which("gnome-screenshot"):
            subprocess.run(["gnome-screenshot", "-f", tmp_path], check=True, timeout=5)
            return _encode_jpeg(Image.open(tmp_path))
        if is_wayland and shutil.which("grim"):
            subprocess.run(["grim", tmp_path], check=True, timeout=5)
            return _encode_jpeg(Image.open(tmp_path))
        try:
            with mss.mss() as sct:
                mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                raw = sct.grab(mon)
                return _encode_jpeg(Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX"))
        except Exception:
            if shutil.which("gnome-screenshot"):
                subprocess.run(["gnome-screenshot", "-f", tmp_path], check=True, timeout=5)
                return _encode_jpeg(Image.open(tmp_path))
            raise
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _capture_webcam_jpeg() -> bytes:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Webcam is busy or unavailable.")
    try:
        frame = None
        for _ in range(6):
            ok, frame = cap.read()
            if not ok:
                break
            time.sleep(0.04)
        if frame is None:
            raise RuntimeError("Webcam returned an empty frame.")
        return _encode_jpeg(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), max_width=960)
    finally:
        cap.release()


# --- 5. Daily-Driver Tools (Free Web Search, Weather, Reminders, OS, Files, Vision) ---
def search_web(query: str, news: bool = False) -> str:
    """Search the live web or latest news for free without using Gemini search quota."""
    ui_status("WEB SEARCH", "#FFD600")
    ui_log("TOOL", f"Web {'news' if news else 'search'} -> {query}", "tool")
    if DDGS is None:
        return "Web search package 'ddgs' is not installed. Run: pip install ddgs"
    try:
        with DDGS() as ddgs:
            results = (
                ddgs.news(query, max_results=5)
                if news
                else ddgs.text(query, max_results=5)
            )
        if not results:
            return f"No live results found for '{query}'."
        lines = []
        for item in results:
            title = item.get("title", "")
            body = item.get("body", "")
            date_str = f" ({item['date']})" if item.get("date") else ""
            lines.append(f"- {title}{date_str}: {body[:220]}")
        return "\n".join(lines)
    except Exception as exc:
        return f"Web search temporarily unavailable: {exc}"


def get_weather(city: str = "") -> str:
    """Get live current weather and temperature for any city (defaults to user's city)."""
    target = city.strip() or DEFAULT_CITY
    ui_log("TOOL", f"Weather -> {target}", "tool")
    url = f"https://wttr.in/{urllib.parse.quote(target)}?format=%l:+%C,+%t,+feels+like+%f,+humidity+%h,+wind+%w"
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
    try:
        with urllib.request.urlopen(req, timeout=6) as resp:
            return resp.read().decode("utf-8").strip()
    except Exception as exc:
        return f"Could not fetch live weather for {target}: {exc}"


def get_daily_briefing() -> str:
    """Compile a complete daily briefing: time, live weather, upcoming reminders, pending tasks, and laptop health."""
    ui_log("TOOL", "Compiling daily briefing", "tool")
    now = datetime.datetime.now().strftime("%A, %B %d, %I:%M %p")
    weather = get_weather(DEFAULT_CITY)
    tasks = db.list_tasks()
    reminders = db.list_reminders()
    status = get_system_status()

    task_summary = (
        "; ".join(c for _, c, _ in tasks[:5]) if tasks else "No pending tasks"
    )
    rem_summary = (
        "; ".join(f"{m} ({lbl})" for _, m, lbl in reminders[:4])
        if reminders
        else "No upcoming reminders"
    )
    return (
        f"Time: {now}. Weather: {weather}. "
        f"Upcoming reminders ({len(reminders)}): {rem_summary}. "
        f"Pending tasks ({len(tasks)}): {task_summary}. "
        f"System: {status}"
    )


def schedule_reminder(message: str, in_minutes: int = 0, at_time_24h: str = "") -> str:
    """Schedule a persistent reminder that survives restarts. Provide either in_minutes (e.g. 20) or at_time_24h (e.g. '19:30')."""
    now = datetime.datetime.now()
    if at_time_24h.strip():
        try:
            hour, minute = map(int, at_time_24h.strip().split(":"))
            due = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if due <= now:
                due += datetime.timedelta(days=1)
        except ValueError:
            return "Invalid time format. Use 24-hour HH:MM like '19:30'."
    elif int(in_minutes) > 0:
        due = now + datetime.timedelta(minutes=int(in_minutes))
    else:
        return "Specify either in_minutes (> 0) or at_time_24h (HH:MM)."

    ui_log("REMINDER", f"Scheduled -> {due.strftime('%I:%M %p')}: {message}", "tool")
    return db.add_reminder(message, due)


def list_reminders() -> str:
    """List all upcoming scheduled reminders."""
    rows = db.list_reminders()
    if not rows:
        return "You have no upcoming reminders."
    return "Upcoming reminders: " + "; ".join(f"#{rid} {msg} ({lbl})" for rid, msg, lbl in rows)


def start_pomodoro(work_minutes: int = 25, break_minutes: int = 5, task_name: str = "deep work") -> str:
    """Start a Pomodoro focus session with spoken alerts and desktop notifications for work end and break end."""
    w_min = max(1, int(work_minutes))
    b_min = max(1, int(break_minutes))
    now = datetime.datetime.now()
    work_end = now + datetime.timedelta(minutes=w_min)
    break_end = work_end + datetime.timedelta(minutes=b_min)
    db.add_reminder(f"Pomodoro focus session complete for {task_name}. Take a {b_min} minute break.", work_end)
    db.add_reminder(f"Break is over. Ready for your next session of {task_name}.", break_end)
    desktop_notify("Pomodoro Started", f"{w_min}m focus ({task_name}) + {b_min}m break")
    ui_log("POMODORO", f"Started {w_min}m work / {b_min}m break ({task_name})", "tool")
    return f"Pomodoro started: {w_min} minutes of focus on {task_name}, followed by a {b_min}-minute break."


def control_media(action: str) -> str:
    """Control music or video playback (YouTube, Spotify, browser): play, pause, play-pause, next, previous, or status."""
    act = action.lower().strip()
    valid = {"play", "pause", "play-pause", "next", "previous", "status"}
    if act not in valid:
        return f"Unsupported media action '{action}'. Use: {', '.join(sorted(valid))}."
    if not shutil.which("playerctl"):
        return "playerctl is not installed. Run: sudo apt install playerctl"
    ui_log("MEDIA", f"playerctl {act}", "tool")
    try:
        if act == "status":
            out = subprocess.check_output(
                ["playerctl", "metadata", "--format", "{{status}}: {{title}} by {{artist}}"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2,
            ).strip()
            return out or "No active media player detected."
        subprocess.run(["playerctl", act], check=False, timeout=2)
        return f"Media command '{act}' executed."
    except Exception as exc:
        return f"No active media player found ({exc})."


def set_brightness(percent: int) -> str:
    """Set laptop screen brightness between 10 and 100 percent."""
    level = max(10, min(100, int(percent)))
    ui_log("OS", f"Brightness -> {level}%", "tool")
    if shutil.which("brightnessctl"):
        res = subprocess.run(["brightnessctl", "set", f"{level}%"], capture_output=True, text=True)
        if res.returncode == 0:
            return f"Screen brightness set to {level}%."
        return "Brightness control requires user video group permissions (run: sudo usermod -aG video $USER)."
    return "brightnessctl is not installed."


def set_volume(percent: int) -> str:
    """Set Linux speaker volume between 0 and 100 percent."""
    level = max(0, min(100, int(percent)))
    ui_log("OS", f"Volume -> {level}%", "tool")
    if shutil.which("pactl"):
        subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{level}%"], check=False)
        return f"Volume set to {level}%."
    if shutil.which("amixer"):
        subprocess.run(["amixer", "sset", "Master", f"{level}%"], check=False)
        return f"Volume set to {level}%."
    return "No supported Linux volume utility found."


def adjust_volume(delta_percent: int) -> str:
    """Raise or lower speaker volume by a relative percentage (e.g., +10 or -10)."""
    sign = "+" if int(delta_percent) >= 0 else "-"
    amt = abs(int(delta_percent))
    if shutil.which("pactl"):
        subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{sign}{amt}%"], check=False)
        return f"Volume adjusted by {sign}{amt}%."
    return "pactl not available."


def toggle_mute() -> str:
    """Mute or unmute system speakers."""
    if shutil.which("pactl"):
        subprocess.run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "toggle"], check=False)
        return "Toggled speaker mute."
    return "pactl not available."


def lock_screen() -> str:
    """Lock the Linux desktop session immediately."""
    ui_log("OS", "Locking desktop screen", "tool")
    for cmd in (["loginctl", "lock-session"], ["gnome-screensaver-command", "-l"]):
        if shutil.which(cmd[0]):
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return "Screen locked."
    return "Could not find a desktop screen locker."


def find_files(filename_query: str) -> str:
    """Search for files or folders by name inside PycharmProjects, Documents, Desktop, and Downloads."""
    needle = filename_query.lower().strip()
    ui_log("FILES", f"Searching for '{needle}'", "tool")
    matches = []
    for root in SEARCH_ROOTS:
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for name in filenames:
                if needle in name.lower():
                    matches.append(str(Path(dirpath) / name))
                    if len(matches) >= 8:
                        return "Found files:\n" + "\n".join(matches)
    if not matches:
        return f"No files matching '{filename_query}' found in standard user folders."
    return "Found files:\n" + "\n".join(matches)


def read_local_file(filepath: str) -> str:
    """Read a local source code, text, or PDF file (up to 5000 characters) to explain or summarize it."""
    path = Path(filepath).expanduser().resolve()
    ui_log("FILES", f"Reading -> {path}", "tool")
    if not path.exists() or not path.is_file():
        return f"File not found: {path}"
    try:
        if path.suffix.lower() == ".pdf":
            if PdfReader is None:
                return "Install pypdf (pip install pypdf) to read PDF files."
            reader = PdfReader(str(path))
            pages_text = [page.extract_text() or "" for page in reader.pages[:8]]
            return ("\n".join(pages_text).strip()[:5000]) or "PDF had no extractable text."
        return path.read_text(encoding="utf-8", errors="replace")[:5000]
    except Exception as exc:
        return f"Could not read file: {exc}"


def read_clipboard() -> str:
    """Read current text copied to the system clipboard."""
    ui_log("OS", "Reading clipboard", "tool")
    for cmd in (["wl-paste", "--no-newline"], ["xclip", "-o", "-selection", "clipboard"], ["xsel", "-ob"]):
        if shutil.which(cmd[0]):
            try:
                out = subprocess.check_output(cmd, text=True, timeout=2).strip()
                if out:
                    return out[:4000]
            except Exception:
                continue
    return "Clipboard is empty."


def get_time_and_date() -> str:
    """Get current local time and date."""
    return datetime.datetime.now().strftime("It is %I:%M %p on %A, %B %d, %Y.")


def get_system_status() -> str:
    """Check CPU, RAM, disk, and battery percentage."""
    cpu = psutil.cpu_percent(interval=0.4)
    ram = psutil.virtual_memory().percent
    disk = psutil.disk_usage("/").percent
    bat = psutil.sensors_battery()
    bat_s = (
        f"Battery {int(bat.percent)}% ({'charging' if bat.power_plugged else 'discharging'})."
        if bat
        else "On AC power."
    )
    return f"CPU {cpu}%, RAM {ram}%, Disk {disk}%. {bat_s}"


def remember_fact(fact: str, category: str = "personal") -> str:
    """Store a permanent personal fact, habit, or preference into semantic long-term memory."""
    ui_log("MEMORY", f"Save [{category}]: {fact}", "tool")
    return db.add_memory(fact, category)


def recall_memory(query: str) -> str:
    """Semantically search saved personal memories by meaning or keyword."""
    ui_log("MEMORY", f"Search: {query}", "tool")
    return db.search_memories(query)


def forget_fact(keyword: str) -> str:
    """Delete saved long-term memories matching a keyword."""
    ui_log("MEMORY", f"Forget: {keyword}", "tool")
    return db.delete_memory(keyword)


def add_task(task: str) -> str:
    """Add a to-do item or daily note."""
    ui_log("TASK", f"Add: {task}", "tool")
    return db.add_task(task)


def list_tasks() -> str:
    """List all pending tasks and notes."""
    rows = db.list_tasks()
    if not rows:
        return "You have no pending tasks."
    return "Pending tasks: " + "; ".join(f"#{tid} {c} ({ts})" for tid, c, ts in rows)


def complete_task(keyword: str) -> str:
    """Mark a pending task matching the keyword as completed."""
    ui_log("TASK", f"Done: {keyword}", "tool")
    return db.complete_task(keyword)


def open_website(url: str) -> str:
    """Open any website URL in the default browser."""
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    ui_log("OS", f"Opening {url}", "tool")
    webbrowser.open(url)
    return f"Opened {url}."


def open_application(app_name: str) -> str:
    """Launch terminal, vscode, pycharm, files, calculator, or browser."""
    apps = {
        "terminal": ["gnome-terminal", "x-terminal-emulator", "konsole"],
        "vscode": ["code"],
        "vs code": ["code"],
        "pycharm": ["pycharm-community", "pycharm", "charm"],
        "files": ["nautilus", "nemo", "thunar", "dolphin"],
        "calculator": ["gnome-calculator", "kcalc"],
        "browser": ["google-chrome", "brave-browser", "firefox", "xdg-open"],
    }
    key = app_name.lower().strip()
    candidates = apps.get(key)
    if not candidates:
        return f"Unknown app '{app_name}'. Supported: {', '.join(apps)}."
    for binary in candidates:
        if shutil.which(binary):
            args = [binary, "https://www.google.com"] if binary == "xdg-open" else [binary]
            subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            ui_log("OS", f"Launched {key}", "tool")
            return f"Launched {key}."
    return f"Executable not found for {key}."


def analyze_screen(question: str = "Inspect my screen and explain what is shown or any error.") -> str:
    """Capture the desktop screen and visually inspect code, errors, or UI."""
    ui_status("SCREEN VISION", "#AA00FF")
    ui_log("TOOL", f"Screen -> {question}", "tool")
    jpeg = _capture_screen_jpeg()
    return brain.generate_multimodal(
        f"Inspect this desktop screenshot clearly in 2-3 spoken sentences: {question}",
        jpeg,
    )


def look_through_webcam(question: str = "Describe what you see through the webcam.") -> str:
    """Capture a webcam photo to identify objects, notes, or surroundings."""
    ui_status("CAMERA VISION", "#AA00FF")
    ui_log("TOOL", f"Webcam -> {question}", "tool")
    jpeg = _capture_webcam_jpeg()
    return brain.generate_multimodal(
        f"Inspect this webcam image clearly in 2-3 spoken sentences: {question}",
        jpeg,
    )


ALL_TOOLS = [
    search_web,
    get_weather,
    get_daily_briefing,
    schedule_reminder,
    list_reminders,
    start_pomodoro,
    control_media,
    set_brightness,
    set_volume,
    adjust_volume,
    toggle_mute,
    lock_screen,
    find_files,
    read_local_file,
    read_clipboard,
    get_time_and_date,
    get_system_status,
    remember_fact,
    recall_memory,
    forget_fact,
    add_task,
    list_tasks,
    complete_task,
    open_website,
    open_application,
    analyze_screen,
    look_through_webcam,
]


# --- 6. Auto-Fallback Resilient Gemini Brain ---
class ResilientBrain:
    def __init__(self, models: list[str]):
        self.models = models
        self.idx = 0
        self.chat = self._create_chat(self.current_model)

    @property
    def current_model(self) -> str:
        return self.models[self.idx]

    def _build_instruction(self) -> str:
        memories = db.recent_memories(limit=12)
        mem_block = "\n".join(f"- [{c}] {f}" for c, f in memories) if memories else "None yet."
        recent = db.recent_history(limit=8)
        hist_block = "\n".join(f"{r}: {m}" for r, m in recent) if recent else "None yet."
        now_str = datetime.datetime.now().strftime("%A, %B %d, %Y %I:%M %p")
        return (
            f"You are {ASSISTANT_NAME}, a reliable daily personal AI assistant inspired by Iron Man's J.A.R.V.I.S. "
            f"Current local time: {now_str}. Default city: {DEFAULT_CITY}. "
            f"Address the user as '{USER_TITLE}'. Be calm, sharp, helpful, and subtly witty. "
            "Keep spoken replies concise (1-3 crisp plain sentences) with zero markdown, bullets, or asterisks. "
            "Always pick the right tool: search_web for live info/news, get_weather for weather, "
            "get_daily_briefing for briefings, schedule_reminder for clock or timed reminders, "
            "start_pomodoro for study/work focus timers, control_media for music/video playback, "
            "find_files and read_local_file for local code/PDFs, analyze_screen/look_through_webcam for vision, "
            "and remember_fact/recall_memory for personal memory.\n\n"
            f"Saved long-term memories:\n{mem_block}\n\nRecent conversation:\n{hist_block}"
        )

    def _create_chat(self, model_id: str):
        return client.chats.create(
            model=model_id,
            config=types.GenerateContentConfig(
                system_instruction=self._build_instruction(),
                tools=ALL_TOOLS,
            ),
        )

    def _is_rotatable_error(self, exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(k in msg for k in ("429", "quota", "resource_exhausted", "404", "not found", "503", "overloaded"))

    def ask(self, prompt: str) -> str:
        attempts = len(self.models)
        last_err = None
        for _ in range(attempts):
            try:
                resp = self.chat.send_message(prompt)
                return (resp.text or "").strip() or f"Done, {USER_TITLE}."
            except Exception as exc:
                last_err = exc
                if self._is_rotatable_error(exc) and len(self.models) > 1:
                    prev = self.current_model
                    self.idx = (self.idx + 1) % len(self.models)
                    ui_log("BRAIN", f"{prev} busy/limited -> switching to {self.current_model}", "tool")
                    ui_post("model", self.current_model)
                    self.chat = self._create_chat(self.current_model)
                    continue
                raise
        raise last_err if last_err else RuntimeError("All models failed.")

    def generate_multimodal(self, prompt: str, jpeg_bytes: bytes) -> str:
        attempts = len(self.models)
        last_err = None
        for _ in range(attempts):
            try:
                resp = client.models.generate_content(
                    model=self.current_model,
                    contents=[prompt, types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg")],
                )
                return (resp.text or "Could not interpret the image.").strip()
            except Exception as exc:
                last_err = exc
                if self._is_rotatable_error(exc) and len(self.models) > 1:
                    self.idx = (self.idx + 1) % len(self.models)
                    ui_post("model", self.current_model)
                    continue
                raise
        raise last_err if last_err else RuntimeError("Vision call failed.")


brain = ResilientBrain(MODEL_CHAIN)


# --- 7. Zero-Quota Local Fast-Path (Instant Daily Controls) ---
def try_local_fast_path(command: str) -> str | None:
    """Execute routine daily OS/media commands locally in <0.1s with zero API calls."""
    c = command.lower().strip(" .!?")

    if c in ("pause", "pause music", "pause video", "stop music"):
        return control_media("pause")
    if c in ("play", "resume", "resume music", "play music", "play video"):
        return control_media("play")
    if c in ("next", "next song", "next track", "skip song"):
        return control_media("next")
    if c in ("previous", "previous song", "previous track", "last song"):
        return control_media("previous")
    if c in ("mute", "mute audio", "unmute", "unmute audio"):
        return toggle_mute()
    if c in ("volume up", "louder", "increase volume"):
        return adjust_volume(10)
    if c in ("volume down", "quieter", "decrease volume", "lower volume"):
        return adjust_volume(-10)

    vol_match = re.fullmatch(r"(?:set )?volume(?: to)? (\d{1,3})(?: ?%| percent)?", c)
    if vol_match:
        return set_volume(int(vol_match.group(1)))

    bri_match = re.fullmatch(r"(?:set )?brightness(?: to)? (\d{1,3})(?: ?%| percent)?", c)
    if bri_match:
        return set_brightness(int(bri_match.group(1)))

    if c in ("lock screen", "lock laptop", "lock my screen", "lock computer"):
        return lock_screen()
    if c in ("what time is it", "what is the time", "time", "tell me the time"):
        return get_time_and_date()
    if c in ("system status", "battery status", "check battery", "diagnostics"):
        return get_system_status()
    if c in ("open youtube", "launch youtube"):
        return open_website("https://www.youtube.com")
    if c in ("open github", "launch github"):
        return open_website("https://github.com")
    if c in ("open terminal", "launch terminal"):
        return open_application("terminal")
    if c in ("open vs code", "open vscode", "launch vs code"):
        return open_application("vscode")

    return None


def process_command(command: str) -> bool:
    cmd_lower = command.lower().strip()
    if any(w in cmd_lower for w in ("shutdown", "shut down", "goodbye", "power down")):
        speak(f"Powering down all systems. Have a great day, {USER_TITLE}.")
        stop_event.set()
        ui_post("quit", None)
        return False

    # 1. Instant local fast-path (0 API calls)
    local_reply = try_local_fast_path(command)
    if local_reply is not None:
        ui_log("FAST-PATH", local_reply, "tool")
        speak(local_reply)
        return True

    # 2. Full AI Brain with automatic free-tier model rotation
    with brain_lock:
        ui_status("THINKING", "#FF9100")
        db.log_turn("User", command)
        try:
            reply = brain.ask(command)
            db.log_turn(ASSISTANT_NAME, reply)
            speak(reply)
        except Exception as exc:
            err = str(exc)
            if "429" in err or "quota" in err.lower() or "resource_exhausted" in err.lower():
                ui_status("QUOTA LIMIT", "#FF5252")
                ui_log("QUOTA", "All free-tier models temporarily rate-limited. Wait 60s.", "error")
                speak(f"All free-tier models are currently rate limited, {USER_TITLE}. Please try again in a minute.")
            else:
                ui_status("ERROR", "#FF5252")
                ui_log("AI ERROR", err, "error")
                speak(f"I ran into an error reaching my neural core, {USER_TITLE}.")
    return True


# --- 8. Background Persistent Reminder Scheduler ---
def reminder_worker() -> None:
    while not stop_event.is_set():
        due_items = db.pop_due_reminders()
        for _, msg in due_items:
            ui_log("REMINDER", f"DUE NOW: {msg}", "tool")
            desktop_notify("J.A.R.V.I.S. Reminder", msg)
            speak(f"Excuse me {USER_TITLE}, reminder: {msg}")
            ui_status("STANDBY", "#0091EA")
        stop_event.wait(5.0)


# --- 9. Offline Voice Listener ---
def extract_after_wake_word(text: str) -> tuple[bool, str]:
    lower_text = text.lower()
    for word in WAKE_WORDS:
        idx = lower_text.find(word)
        if idx != -1:
            return True, text[idx + len(word):].strip(" ,.!?")
    return False, ""


def voice_worker() -> None:
    ui_status("BOOTING", "#FF9100")
    ui_log("SYSTEM", f"Loading local Whisper '{WHISPER_MODEL_SIZE}' model...", "system")
    try:
        whisper_model = WhisperModel(
            WHISPER_MODEL_SIZE, device="cpu", compute_type="int8", local_files_only=True
        )
    except Exception:
        ui_log("SYSTEM", "Downloading Whisper model once...", "system")
        whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")

    recognizer = sr.Recognizer()
    recognizer.pause_threshold = 0.8
    recognizer.non_speaking_duration = 0.4
    recognizer.dynamic_energy_threshold = True

    ui_log("SYSTEM", "Calibrating mic (stay quiet for 2 seconds)...", "system")
    with suppress_audio_warnings():
        with sr.Microphone(device_index=MIC_INDEX) as source:
            recognizer.adjust_for_ambient_noise(source, duration=2)
    ui_log("SYSTEM", f"Mic ready (threshold: {int(recognizer.energy_threshold)}).", "system")

    speak(f"All systems online. {ASSISTANT_NAME} Mark Four ready for daily operations, {USER_TITLE}.")

    active_until = 0.0
    while not stop_event.is_set():
        if mic_muted.is_set():
            ui_status("MIC MUTED", "#D50000")
            time.sleep(0.25)
            continue

        in_chat = time.time() < active_until
        ui_status("ACTIVE CHAT" if in_chat else "STANDBY", "#00E676" if in_chat else "#0091EA")

        with suppress_audio_warnings():
            with sr.Microphone(device_index=MIC_INDEX) as source:
                try:
                    audio = recognizer.listen(source, timeout=4, phrase_time_limit=12)
                except sr.WaitTimeoutError:
                    continue

        if stop_event.is_set() or mic_muted.is_set():
            continue

        ui_status("TRANSCRIBING", "#FFD600")
        raw_pcm = audio.get_raw_data(convert_rate=16000, convert_width=2)
        audio_np = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0

        segments, _ = whisper_model.transcribe(
            audio_np,
            language="en",
            beam_size=5,
            vad_filter=True,
            initial_prompt=CUSTOM_VOCAB,
        )
        heard = " ".join(seg.text.strip() for seg in segments).strip()
        if not heard:
            continue

        triggered, after_wake = extract_after_wake_word(heard)
        if not triggered and not in_chat:
            continue

        command = after_wake if triggered else heard
        ui_log("YOU", heard, "user")

        if not command:
            speak(f"Yes, {USER_TITLE}?")
            active_until = time.time() + CONVERSATION_TIMEOUT
            continue

        if any(w in command.lower() for w in ("standby", "go to sleep", "stop listening")):
            speak(f"Standing by, {USER_TITLE}.")
            active_until = 0.0
            continue

        if not process_command(command):
            break
        active_until = time.time() + CONVERSATION_TIMEOUT


# --- 10. Mark IV Daily-Driver HUD ---
class JarvisHUD:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("J.A.R.V.I.S. // MARK IV DAILY ASSISTANT")
        self.root.geometry("920x660")
        self.root.configure(bg="#050B14")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.angle = 0.0
        self.pulse = 0.0
        self.state_color = "#FF9100"
        self.active_model = brain.current_model

        self._build_ui()
        self._animate_reactor()
        self._update_telemetry()
        self._poll_queue()

    def _build_ui(self) -> None:
        top = tk.Frame(self.root, bg="#050B14")
        top.pack(fill=tk.X, padx=16, pady=(12, 6))

        self.canvas = tk.Canvas(top, width=180, height=180, bg="#050B14", highlightthickness=0)
        self.canvas.pack(side=tk.LEFT, padx=(0, 16))

        info = tk.Frame(top, bg="#050B14")
        info.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        tk.Label(
            info, text="J.A.R.V.I.S. // MARK IV DAILY DRIVER",
            font=("Consolas", 16, "bold"), fg="#00E5FF", bg="#050B14", anchor="w",
        ).pack(fill=tk.X, pady=(4, 2))

        self.status_label = tk.Label(
            info, text="STATUS: BOOTING",
            font=("Consolas", 12, "bold"), fg="#FF9100", bg="#050B14", anchor="w",
        )
        self.status_label.pack(fill=tk.X, pady=(0, 6))

        self.telemetry_label = tk.Label(
            info, text="CPU: --% | RAM: --% | BAT: --% | MODEL: --",
            font=("Consolas", 10), fg="#80DEEA", bg="#0A1929", padx=10, pady=6, anchor="w",
        )
        self.telemetry_label.pack(fill=tk.X, pady=(0, 10))

        # Daily Quick Action Row
        controls = tk.Frame(info, bg="#050B14")
        controls.pack(fill=tk.X)

        self.btn_mute = tk.Button(
            controls, text="MIC: ON", command=self._toggle_mute,
            bg="#00C853", fg="#050B14", font=("Consolas", 9, "bold"), relief=tk.FLAT, padx=10, pady=5,
        )
        self.btn_mute.pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            controls, text="BRIEFING",
            command=lambda: self._run_quick("Give me my daily briefing."),
            bg="#00838F", fg="#FFFFFF", font=("Consolas", 9, "bold"), relief=tk.FLAT, padx=10, pady=5,
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            controls, text="FOCUS 25m",
            command=lambda: self._run_quick("Start a 25 minute pomodoro focus session."),
            bg="#EF6C00", fg="#FFFFFF", font=("Consolas", 9, "bold"), relief=tk.FLAT, padx=10, pady=5,
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            controls, text="SCREEN",
            command=lambda: self._run_quick("Look at my screen and help with what is on it."),
            bg="#0288D1", fg="#FFFFFF", font=("Consolas", 9, "bold"), relief=tk.FLAT, padx=10, pady=5,
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            controls, text="WEBCAM",
            command=lambda: self._run_quick("Look through the webcam and describe what you see."),
            bg="#7B1FA2", fg="#FFFFFF", font=("Consolas", 9, "bold"), relief=tk.FLAT, padx=10, pady=5,
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            controls, text="CLIPBOARD",
            command=lambda: self._run_quick("Read my clipboard and explain or summarize it."),
            bg="#1C2E40", fg="#E0F7FA", font=("Consolas", 9, "bold"), relief=tk.FLAT, padx=10, pady=5,
        ).pack(side=tk.LEFT)

        # Log Panel
        log_frame = tk.Frame(self.root, bg="#0A1929")
        log_frame.pack(fill=tk.BOTH, expand=True, padx=16, pady=6)

        self.log_box = tk.Text(
            log_frame, bg="#07111E", fg="#E0F7FA", font=("Consolas", 10),
            wrap=tk.WORD, state=tk.DISABLED, padx=12, pady=10, borderwidth=0, highlightthickness=0,
        )
        sb = tk.Scrollbar(log_frame, command=self.log_box.yview)
        self.log_box.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.log_box.tag_config("user", foreground="#00E676")
        self.log_box.tag_config("jarvis", foreground="#00E5FF")
        self.log_box.tag_config("tool", foreground="#FFD600")
        self.log_box.tag_config("system", foreground="#78909C")
        self.log_box.tag_config("error", foreground="#FF5252")

        # Text Input Bar
        bar = tk.Frame(self.root, bg="#050B14")
        bar.pack(fill=tk.X, padx=16, pady=(6, 14))

        self.entry = tk.Entry(
            bar, bg="#0A1929", fg="#E0F7FA", insertbackground="#00E5FF",
            font=("Consolas", 11), relief=tk.FLAT,
        )
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=8, padx=(0, 8))
        self.entry.bind("<Return>", self._send_text)

        tk.Button(
            bar, text="SEND", command=self._send_text,
            bg="#00B8D4", fg="#050B14", font=("Consolas", 10, "bold"), relief=tk.FLAT, padx=18, pady=6,
        ).pack(side=tk.RIGHT)

    def _toggle_mute(self) -> None:
        if mic_muted.is_set():
            mic_muted.clear()
            self.btn_mute.config(text="MIC: ON", bg="#00C853", fg="#050B14")
        else:
            mic_muted.set()
            self.btn_mute.config(text="MIC: MUTED", bg="#D50000", fg="#FFFFFF")

    def _run_quick(self, prompt: str) -> None:
        ui_log("YOU (HUD)", prompt, "user")
        threading.Thread(target=process_command, args=(prompt,), daemon=True).start()

    def _send_text(self, event=None) -> None:
        text = self.entry.get().strip()
        if not text:
            return
        self.entry.delete(0, tk.END)
        ui_log("YOU (TEXT)", text, "user")
        threading.Thread(target=process_command, args=(text,), daemon=True).start()

    def _animate_reactor(self) -> None:
        if stop_event.is_set():
            return
        self.canvas.delete("all")
        cx, cy = 90, 90
        self.angle = (self.angle + 3.0) % 360
        self.pulse = (self.pulse + 0.15) % (2 * math.pi)
        glow_r = 25 + int(5 * math.sin(self.pulse))

        for offset in (0, 120, 240):
            self.canvas.create_arc(
                cx - 76, cy - 76, cx + 76, cy + 76,
                start=self.angle + offset, extent=75,
                style=tk.ARC, outline=self.state_color, width=4,
            )
        for offset in (0, 90, 180, 270):
            self.canvas.create_arc(
                cx - 54, cy - 54, cx + 54, cy + 54,
                start=-self.angle * 1.5 + offset, extent=50,
                style=tk.ARC, outline="#80DEEA", width=3,
            )
        self.canvas.create_oval(
            cx - glow_r, cy - glow_r, cx + glow_r, cy + glow_r,
            outline=self.state_color, width=3, fill="#082032",
        )
        self.canvas.create_oval(
            cx - 12, cy - 12, cx + 12, cy + 12,
            outline="#FFFFFF", width=2, fill=self.state_color,
        )
        self.root.after(40, self._animate_reactor)

    def _update_telemetry(self) -> None:
        if stop_event.is_set():
            return
        cpu = psutil.cpu_percent(interval=None)
        ram = psutil.virtual_memory().percent
        bat = psutil.sensors_battery()
        bat_s = f"{int(bat.percent)}%{'+' if bat.power_plugged else ''}" if bat else "AC"
        self.telemetry_label.config(
            text=f"CPU: {cpu:4.1f}% | RAM: {ram:4.1f}% | BAT: {bat_s} | MODEL: {self.active_model}"
        )
        self.root.after(2000, self._update_telemetry)

    def _poll_queue(self) -> None:
        while not ui_queue.empty():
            kind, payload = ui_queue.get_nowait()
            if kind == "log":
                sender, text, tag = payload
                ts = datetime.datetime.now().strftime("%H:%M:%S")
                self.log_box.configure(state=tk.NORMAL)
                self.log_box.insert(tk.END, f"[{ts}] {sender}: {text}\n", tag)
                self.log_box.see(tk.END)
                self.log_box.configure(state=tk.DISABLED)
            elif kind == "status":
                label, color = payload
                self.state_color = color
                self.status_label.config(text=f"STATUS: {label}", fg=color)
            elif kind == "model":
                self.active_model = payload
            elif kind == "quit":
                self.on_close()
                return
        if not stop_event.is_set():
            self.root.after(50, self._poll_queue)

    def on_close(self) -> None:
        stop_event.set()
        try:
            pygame.mixer.quit()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass

    def run(self) -> None:
        threading.Thread(target=reminder_worker, daemon=True).start()
        threading.Thread(target=voice_worker, daemon=True).start()
        self.root.mainloop()


if __name__ == "__main__":
    JarvisHUD().run()