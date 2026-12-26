"""
Shenava Voice Typer - fully offline Persian voice-to-text desktop tool.

Runs on Windows and Linux (X11/Wayland).

Listens to the microphone, segments speech by pause detection (simple
energy-based VAD -- no extra VAD model needed), transcribes each finished
utterance with a local sherpa-onnx NeMo-CTC model (Shenava Koochik v1.0),
shows the running transcript in the window, and injects the text into
whatever text field currently has OS focus (Notepad, Word, a browser
search box, etc.) as soon as you pause speaking.

Text injection uses the clipboard + Ctrl+V ("paste") instead of simulating
individual keystrokes. This is deliberate: Persian is a right-to-left,
shaped/combining script, and character-by-character key simulation is
unreliable in many Windows apps (dropped letters, wrong joining forms, IME
interference). Clipboard-paste sends the exact Unicode string in one shot
and works consistently in Notepad, Word, browsers, etc. The app saves
whatever text was on your clipboard before typing and restores it right
after, so it doesn't clobber your clipboard.

On Windows the Ctrl+V keystroke itself is sent with raw Windows SendInput
via ctypes (no third-party "keyboard" package) -- that library's own
key-send path was found to fail silently in some environments. On Linux
the clipboard goes through Qt, and Ctrl+V is sent with an installed
input-injection tool (xdotool on X11; ydotool, kdotool, or wtype on
Wayland). Set SHENAVA_PASTE_CMD to override the tool detection.

Model files must live in a folder named "model" next to this script:

    shenava-voice-typer/
        main.py
        model/
            model.onnx          (or model.int8.onnx)
            tokens.txt

Get these two files from the Shenava Koochik sherpa-onnx deployment
repository (NOT the FP32 NeMo source repo -- pick the "sherpa-onnx"
export variant), e.g. Reza2kn/Shenava-Koochik-v1.0-sherpa-onnx on
Hugging Face, and place them directly inside the "model" folder.

Install (Windows or Linux, Python 3.10+; uv manages Python 3.14):
    uv sync

On Linux the app uses the system PyQt6/Qt so it picks up KDE's native
look (Klassy/Breeze style, active color scheme, Breeze icons, KDE font).
Create the venv with access to system packages:
    sudo apt install python3-pyqt6 libportaudio2 ydotool
    uv venv --python /usr/bin/python3.14 --system-site-packages
    uv sync
    # xdotool instead of ydotool on X11

Run:
    uv run main.py

At startup the app checks the Python packages, the microphone backend,
the model files, and (on Linux) the auto-type helper, showing a dialog
with anything missing.

Notes:
- Keep the target text field (Notepad, Word, browser) focused -- click
  into it -- BEFORE you start talking. The app types into whatever
  window currently has focus, not into its own window.
- On Windows, if the target application is running "as Administrator",
  this app must also be run as Administrator, otherwise Windows blocks
  simulated input from a lower-privilege process into a higher-privilege
  one (Ctrl+V will silently do nothing).
- Everything runs 100% locally/offline once the model files are present;
  no network calls are made anywhere in this app.
"""

import os
import sys
import time
import queue
import shlex
import ssl
import urllib.request
import shutil
import tempfile
import ctypes
from ctypes import wintypes

IS_WINDOWS = os.name == "nt"

# On KDE, make Qt load the KDE platform theme: it supplies the active
# widget style (Klassy/Breeze), the MaterialYou color scheme, Breeze
# icons, and the KDE font. On Linux the app uses the system PyQt6/Qt
# (system-site-packages) because pip PyQt6 wheels bundle their own Qt
# and cannot load KDE's plugins.
if not IS_WINDOWS and "KDE" in os.environ.get("XDG_CURRENT_DESKTOP", "").upper():
    os.environ.setdefault("QT_QPA_PLATFORMTHEME", "kde")

try:
    import numpy as np
except ImportError as exc:
    sys.exit(
        "Missing Python package 'numpy'. Run 'uv sync' in the project folder.\n"
        f"({exc})"
    )

try:
    from PyQt6.QtCore import (
        Qt, QThread, pyqtSignal, pyqtSlot, QMetaObject, Q_ARG, QTimer, QProcess,
        QSize, QUrl,
    )
    from PyQt6.QtGui import QIcon, QAction, QPixmap, QPainter, QColor, QDesktopServices
    from PyQt6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QLabel, QVBoxLayout,
        QFormLayout, QComboBox, QDoubleSpinBox,
        QSpinBox, QCheckBox, QTextEdit, QSystemTrayIcon, QMenu, QMessageBox,
        QToolButton, QToolBar, QStatusBar,
        QProgressDialog,
    )
except ImportError as exc:
    sys.exit(
        "Missing Python package 'PyQt6'. On Linux install the system package: "
        "sudo apt install python3-pyqt6 (and use a --system-site-packages "
        f"venv; see README).\n({exc})"
    )

from concurrent.futures import ThreadPoolExecutor

SAMPLE_RATE = 16000
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Installed packages are read-only, so user files can also live here.
DATA_DIR = os.path.join(
    os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"),
    "shenava-voice-typer",
)
MODEL_DIR = os.path.join(SCRIPT_DIR, "model")
# Use the per-user folder when the app folder is read-only (.deb, AppImage).
if not IS_WINDOWS and (getattr(sys, "frozen", False) or (
        not os.path.isdir(MODEL_DIR) and not os.access(SCRIPT_DIR, os.W_OK))):
    MODEL_DIR = os.path.join(DATA_DIR, "model")

MODEL_REPO = "PersianML/Shenava-Koochik-v1.0-sherpa-onnx"
# Pinned, so a later change in the repository cannot break installed apps.
MODEL_REVISION = "103ab95b7a3918031537d0b26f2cfa45a21831d5"
MODEL_PAGE = f"https://huggingface.co/{MODEL_REPO}/tree/main"

# The AppImage's bundled libraries must not leak into ydotool/xdotool.
if getattr(sys, "frozen", False):
    original = os.environ.pop("LD_LIBRARY_PATH_ORIG", None)
    if original is None:
        os.environ.pop("LD_LIBRARY_PATH", None)
    else:
        os.environ["LD_LIBRARY_PATH"] = original
# Next to main.py, NOT in "model": any .onnx there may be loaded as the ASR model.
VAD_MODEL = os.path.join(SCRIPT_DIR, "silero_vad.onnx")


def _physical_cpu_count():
    """Best-effort physical core count (falls back to logical / 2)."""
    logical = os.cpu_count() or 1
    try:
        siblings = set()
        cpu_root = "/sys/devices/system/cpu"
        for name in os.listdir(cpu_root):
            if not (name.startswith("cpu") and name[3:].isdigit()):
                continue
            path = os.path.join(cpu_root, name, "topology", "thread_siblings_list")
            with open(path, encoding="utf-8") as fh:
                siblings.add(fh.read().strip())
        if siblings:
            return len(siblings)
    except OSError:
        pass
    return max(1, logical // 2) if logical > 2 else logical


def default_num_threads():
    """Number of CPU threads ONNX Runtime should use for decoding.

    Physical cores are the sweet spot on SMT CPUs: on this 4c/8t Ryzen 7
    3750H, 4 threads decoded a 13s clip in ~1.0s while 8 threads took
    ~1.4s (SMT siblings contend for the same execution units). The old
    hardcoded value of 2 left half the physical cores idle. Override with
    SHENAVA_NUM_THREADS.
    """
    override = os.environ.get("SHENAVA_NUM_THREADS")
    if override:
        try:
            value = int(override)
            if value >= 1:
                return value
        except ValueError:
            pass
    return max(1, _physical_cpu_count())

# persian_itn.py (spoken-number -> digit conversion) can live next to
# main.py or inside the model folder - either location works.
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, MODEL_DIR)
try:
    from persian_itn import itn as persian_itn
except ImportError:
    persian_itn = None


# --------------------------------------------------------------------------
# Raw Windows SendInput helpers, used to send the Ctrl+V keystroke.
# --------------------------------------------------------------------------
_INPUT_KEYBOARD = 1
_KEYEVENTF_KEYUP = 0x0002
_VK_CONTROL = 0x11
_VK_V = 0x56

_PUL = ctypes.POINTER(ctypes.c_ulong)


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _PUL),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _PUL),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT(ctypes.Structure):
    # The union must contain all three variants (ki/mi/hi), not just
    # KEYBDINPUT, or sizeof(_INPUT) won't match what Windows expects and
    # SendInput fails with WinError 87 (ERROR_INVALID_PARAMETER).
    class _Inner(ctypes.Union):
        _fields_ = [("ki", _KEYBDINPUT), ("mi", _MOUSEINPUT), ("hi", _HARDWAREINPUT)]

    _anonymous_ = ("_inner",)
    _fields_ = [("type", wintypes.DWORD), ("_inner", _Inner)]


def _send_vk(vk: int, keyup: bool):
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int)
    user32.SendInput.restype = wintypes.UINT

    extra = ctypes.pointer(ctypes.c_ulong(0))
    flags = _KEYEVENTF_KEYUP if keyup else 0
    inp = _INPUT(type=_INPUT_KEYBOARD, ki=_KEYBDINPUT(vk, 0, flags, 0, extra))
    sent = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
    if sent != 1:
        raise ctypes.WinError(ctypes.get_last_error())


def send_ctrl_v():
    """Sends a Ctrl+V keystroke to whatever window currently has OS focus."""
    if os.name != "nt":
        return
    _send_vk(_VK_CONTROL, keyup=False)
    time.sleep(0.02)
    _send_vk(_VK_V, keyup=False)
    time.sleep(0.02)
    _send_vk(_VK_V, keyup=True)
    time.sleep(0.02)
    _send_vk(_VK_CONTROL, keyup=True)


# --------------------------------------------------------------------------
# Direct Win32 clipboard access (bypasses Qt's OLE-based clipboard, which
# has no retry logic and fails outright whenever another process -
# clipboard history, an antivirus scanner, a remote-desktop client, etc -
# is briefly holding the clipboard open. OpenClipboard contention like
# that is normal on Windows and is meant to be retried, not treated as a
# hard failure.)
# --------------------------------------------------------------------------
_CF_UNICODETEXT = 13
_GMEM_MOVEABLE = 0x0002

if IS_WINDOWS:
    _user32 = ctypes.windll.user32
    _kernel32 = ctypes.windll.kernel32

    _user32.OpenClipboard.argtypes = [wintypes.HWND]
    _user32.OpenClipboard.restype = wintypes.BOOL
    _user32.CloseClipboard.restype = wintypes.BOOL
    _user32.EmptyClipboard.restype = wintypes.BOOL
    _user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    _user32.SetClipboardData.restype = wintypes.HANDLE
    _user32.GetClipboardData.argtypes = [wintypes.UINT]
    _user32.GetClipboardData.restype = wintypes.HANDLE
    _kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    _kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
    _kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    _kernel32.GlobalLock.restype = ctypes.c_void_p
    _kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]


def win_set_clipboard_text(text: str, retries: int = 15, delay: float = 0.05) -> bool:
    data = (text + "\0").encode("utf-16-le")
    for _ in range(retries):
        if _user32.OpenClipboard(0):
            try:
                _user32.EmptyClipboard()
                h_mem = _kernel32.GlobalAlloc(_GMEM_MOVEABLE, len(data))
                if not h_mem:
                    return False
                ptr = _kernel32.GlobalLock(h_mem)
                ctypes.memmove(ptr, data, len(data))
                _kernel32.GlobalUnlock(h_mem)
                _user32.SetClipboardData(_CF_UNICODETEXT, h_mem)
                return True
            finally:
                _user32.CloseClipboard()
        time.sleep(delay)
    return False


def win_get_clipboard_text(retries: int = 5, delay: float = 0.05) -> str:
    for _ in range(retries):
        if _user32.OpenClipboard(0):
            try:
                h_mem = _user32.GetClipboardData(_CF_UNICODETEXT)
                if not h_mem:
                    return ""
                ptr = _kernel32.GlobalLock(h_mem)
                if not ptr:
                    return ""
                text = ctypes.wstring_at(ptr)
                _kernel32.GlobalUnlock(h_mem)
                return text
            finally:
                _user32.CloseClipboard()
        time.sleep(delay)
    return ""


# --------------------------------------------------------------------------
# Linux paste backend: the clipboard is handled by Qt (which works under
# both X11 and Wayland), and Ctrl+V is sent by whichever input-injection
# tool is installed. Wayland blocks synthetic X11 input into native
# Wayland windows, so on Wayland we prefer ydotool/kdotool/wtype over
# xdotool. Set SHENAVA_PASTE_CMD to override the detection.
# --------------------------------------------------------------------------
def linux_paste_command():
    override = os.environ.get("SHENAVA_PASTE_CMD")
    if override:
        return shlex.split(override)

    def have(name):
        return shutil.which(name) is not None

    on_wayland = bool(os.environ.get("WAYLAND_DISPLAY")) or \
        os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"

    if on_wayland:
        if have("ydotool"):
            # Linux evdev keycodes: 29 = KEY_LEFTCTRL, 47 = KEY_V;
            # ":1" presses, ":0" releases (needs the ydotoold daemon).
            return ["ydotool", "key", "29:1", "47:1", "47:0", "29:0"]
        if have("kdotool"):
            return ["kdotool", "key", "ctrl+v"]
        if have("wtype"):
            return ["wtype", "-M", "ctrl", "v", "-m", "ctrl"]

    if have("xdotool"):
        return ["xdotool", "key", "--clearmodifiers", "ctrl+v"]
    if have("wtype"):
        return ["wtype", "-M", "ctrl", "v", "-m", "ctrl"]
    return None


def _ydotool_socket_path():
    env_sock = os.environ.get("YDOTOOL_SOCKET")
    if env_sock:
        return env_sock
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    if runtime_dir:
        return os.path.join(runtime_dir, ".ydotool_socket")
    return "/tmp/.ydotool_socket"


def check_dependencies(include_model=True):
    """Check everything the app needs to run.

    Returns a list of (severity, message) pairs, where severity is
    "error" for problems that block transcription and "warning" for
    optional helpers (e.g. auto-type). The app still opens when checks
    fail so the user can see the report and fix things.
    """
    problems = []

    # Python packages imported lazily by the app (PyQt6 and numpy are
    # checked at import time above).
    for module, package in (("numpy", "numpy"), ("sherpa_onnx", "sherpa-onnx")):
        try:
            __import__(module)
        except Exception as exc:
            problems.append((
                "error",
                f"Python package '{package}' is missing or broken ({exc}). "
                "Run 'uv sync' in the project folder.",
            ))

    # Microphone backend: sounddevice loads PortAudio when imported.
    try:
        import sounddevice as sd
        try:
            inputs = [
                d for d in sd.query_devices() if d.get("max_input_channels", 0) > 0
            ]
            if not inputs:
                problems.append(("warning", "No microphone input devices were found."))
        except Exception as exc:
            problems.append(("warning", f"Could not query microphone devices: {exc}"))
    except Exception as exc:
        if IS_WINDOWS:
            hint = "Reinstall it with 'uv sync'."
        else:
            hint = "Install it with 'sudo apt install libportaudio2'."
        problems.append((
            "error",
            f"Microphone support is unavailable: {exc}. {hint}",
        ))

    # Model files.
    model_path, tokens_path = ASREngine(MODEL_DIR).find_files()
    if include_model and (not model_path or not tokens_path):
        missing = []
        if not model_path:
            missing.append("model.onnx")
        if not tokens_path:
            missing.append("tokens.txt")
        problems.append((
            "error",
            f"Missing model file(s) in {MODEL_DIR}: {', '.join(missing)}. "
            "Download the sherpa-onnx export of Shenava Koochik and place "
            "them in the 'model' folder next to main.py.",
        ))

    # Optional number converter.
    if persian_itn is None:
        problems.append((
            "warning",
            "persian_itn.py was not found; spoken-number conversion is disabled.",
        ))

    # Auto-type helper (Linux only; Windows uses SendInput directly).
    if not IS_WINDOWS:
        cmd = linux_paste_command()
        if not cmd:
            problems.append((
                "warning",
                "Auto-type needs an input-injection tool: install xdotool "
                "(X11) or ydotool (Wayland), e.g. 'sudo apt install ydotool'. "
                "Transcription still works without it.",
            ))
        elif os.path.basename(cmd[0]) == "ydotool":
            sock = _ydotool_socket_path()
            if not os.path.exists(sock) or not os.access(sock, os.W_OK):
                problems.append((
                    "warning",
                    "ydotool is installed but ydotoold is not reachable "
                    f"(socket: {sock}). Start it with 'systemctl --user "
                    "enable --now ydotool.service', and after "
                    "'sudo usermod -aG input $USER' log out and back in.",
                ))

    # KDE look: the app must be using the system Qt/PyQt6 to load KDE's
    # platform theme; pip PyQt6 wheels fall back to Fusion.
    # (Skipped in the AppImage, which always uses its own bundled Qt.)
    if (not IS_WINDOWS and not getattr(sys, "frozen", False)
            and "KDE" in os.environ.get("XDG_CURRENT_DESKTOP", "").upper()):
        app = QApplication.instance()
        if app is not None and app.style().objectName().lower() in ("fusion", "windows"):
            problems.append((
                "warning",
                "Qt is using the fallback Fusion style instead of your KDE "
                "theme. Install the system PyQt6 (sudo apt install "
                "python3-pyqt6) and use a venv created with "
                "'uv venv --python /usr/bin/python3.14 --system-site-packages' "
                "(see README).",
            ))
    return problems


# --------------------------------------------------------------------------
# First-run model download
# --------------------------------------------------------------------------
class ModelDownloader(QThread):
    progress = pyqtSignal(int, int)  # bytes done, bytes total (of one file)
    file_started = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, names, target_dir, parent=None):
        super().__init__(parent)
        self.names = names
        self.target_dir = target_dir
        self.cancelled = False

    def run(self):
        part = None
        try:
            context = ssl.create_default_context()
            try:  # bundled in the AppImage, where system paths may differ
                import certifi
                context.load_verify_locations(certifi.where())
            except ImportError:
                pass
            os.makedirs(self.target_dir, exist_ok=True)
            for name in self.names:
                self.file_started.emit(name)
                url = (f"https://huggingface.co/{MODEL_REPO}/resolve/"
                       f"{MODEL_REVISION}/{name}")
                target = os.path.join(self.target_dir, name)
                part = target + ".part"  # never leave a half file in place
                with urllib.request.urlopen(url, timeout=30, context=context) as response:
                    total = int(response.headers.get("Content-Length") or 0)
                    if total > shutil.disk_usage(self.target_dir).free:
                        raise OSError("Not enough free disk space.")
                    done = 0
                    with open(part, "wb") as out:
                        while not self.cancelled:
                            block = response.read(256 * 1024)
                            if not block:
                                break
                            out.write(block)
                            done += len(block)
                            self.progress.emit(done, total)
                if self.cancelled:
                    break
                if total and done != total:
                    raise OSError("The connection closed before the file was complete.")
                os.replace(part, target)
        except Exception as exc:
            if not self.cancelled:
                self.failed.emit(str(exc))
        finally:
            if part and os.path.exists(part):
                os.remove(part)


# --------------------------------------------------------------------------
# ASR engine wrapper (sherpa-onnx, NeMo-CTC offline recognizer)
# --------------------------------------------------------------------------
class ASREngine:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.recognizer = None
        self.loaded_filename = None
        self.num_threads = None

    def find_files(self):
        if not os.path.isdir(self.model_dir):
            return None, None
        onnx_files = [f for f in os.listdir(self.model_dir) if f.endswith(".onnx")]
        # Prefer an int8-quantized model if present (smaller, faster, minimal accuracy loss).
        int8 = [f for f in onnx_files if "int8" in f.lower()]
        model_file = int8[0] if int8 else (onnx_files[0] if onnx_files else None)
        model_path = os.path.join(self.model_dir, model_file) if model_file else None
        tokens_path = os.path.join(self.model_dir, "tokens.txt")
        if not os.path.exists(tokens_path):
            tokens_path = None
        return model_path, tokens_path

    def load(self):
        import sherpa_onnx  # imported here so a missing package doesn't crash the app on startup

        model_path, tokens_path = self.find_files()
        if not model_path or not tokens_path:
            raise FileNotFoundError(
                "Could not find an .onnx model file and a tokens.txt file inside:\n"
                f"{self.model_dir}\n\n"
                "Download the sherpa-onnx export of Shenava Koochik and place both "
                "files directly in the 'model' folder next to main.py."
            )

        threads = default_num_threads()
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=model_path,
            tokens=tokens_path,
            num_threads=threads,
            sample_rate=SAMPLE_RATE,
            feature_dim=80,
            decoding_method="greedy_search",
        )
        self.num_threads = threads
        self.loaded_filename = os.path.basename(model_path)
        return self.loaded_filename

    def unload(self):
        self.recognizer = None
        self.loaded_filename = None
        self.num_threads = None

    def is_loaded(self):
        return self.recognizer is not None

    def transcribe(self, samples: np.ndarray) -> str:
        if self.recognizer is None:
            return ""
        stream = self.recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        self.recognizer.decode_stream(stream)
        return stream.result.text.strip()


# --------------------------------------------------------------------------
# Listener thread: mic capture + simple energy VAD + segment dispatch
# --------------------------------------------------------------------------
class ListenerThread(QThread):
    utterance_ready = pyqtSignal(np.ndarray)
    speaking_state = pyqtSignal(bool)
    error = pyqtSignal(str)

    def __init__(self, device_index, silence_ms, energy_threshold, min_speech_ms=250, max_utt_s=20):
        super().__init__()
        self.device_index = device_index
        self.silence_ms = silence_ms
        self.energy_threshold = energy_threshold
        self.min_speech_ms = min_speech_ms
        self.max_utt_s = max_utt_s
        self._running = True
        self._audio_q = queue.Queue()

    def stop(self):
        self._running = False

    def run(self):
        try:
            import sounddevice as sd
        except Exception as e:
            self.error.emit(f"sounddevice error: {e}")
            return

        frame_ms = 30
        frame_len = int(SAMPLE_RATE * frame_ms / 1000)

        def callback(indata, frames, time_info, status):
            if self._running:
                self._audio_q.put(indata[:, 0].copy())

        try:
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=frame_len,
                device=self.device_index if self.device_index >= 0 else None,
                callback=callback,
            )
        except Exception as e:
            self.error.emit(f"Could not open microphone: {e}")
            return

        speech_buf = []
        in_speech = False
        silence_run_ms = 0
        speech_ms = 0

        if os.path.exists(VAD_MODEL):
            try:
                with stream:
                    self._run_silero()
            except Exception as e:
                self.error.emit(f"Speech detector error: {e}")
            return

        print("silero_vad.onnx not found; using the volume threshold.", flush=True)
        with stream:
            while self._running:
                try:
                    chunk = self._audio_q.get(timeout=0.2)
                except queue.Empty:
                    continue

                rms = float(np.sqrt(np.mean(np.square(chunk)) + 1e-12))
                is_loud = rms > self.energy_threshold

                if is_loud:
                    if not in_speech:
                        in_speech = True
                        self.speaking_state.emit(True)
                    speech_buf.append(chunk)
                    speech_ms += frame_ms
                    silence_run_ms = 0
                else:
                    if in_speech:
                        speech_buf.append(chunk)  # keep a little trailing silence, sounds more natural
                        silence_run_ms += frame_ms
                        if silence_run_ms >= self.silence_ms:
                            if speech_ms >= self.min_speech_ms:
                                segment = np.concatenate(speech_buf).astype(np.float32)
                                self.utterance_ready.emit(segment)
                            speech_buf = []
                            in_speech = False
                            speech_ms = 0
                            silence_run_ms = 0
                            self.speaking_state.emit(False)

                # Safety flush: don't let a segment grow forever if silence never comes.
                if in_speech and speech_ms >= self.max_utt_s * 1000:
                    segment = np.concatenate(speech_buf).astype(np.float32)
                    self.utterance_ready.emit(segment)
                    speech_buf = []
                    speech_ms = 0
                    silence_run_ms = 0

        if not self._running:
            return

    def _run_silero(self):
        """Split speech with Silero VAD, which does not depend on mic volume."""
        import sherpa_onnx

        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = VAD_MODEL
        config.silero_vad.threshold = 0.4
        config.silero_vad.min_silence_duration = self.silence_ms / 1000
        config.silero_vad.min_speech_duration = self.min_speech_ms / 1000
        config.silero_vad.max_speech_duration = self.max_utt_s
        config.sample_rate = SAMPLE_RATE
        vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60)

        window = config.silero_vad.window_size
        pending = np.empty(0, dtype=np.float32)
        speaking = False
        while self._running:
            try:
                chunk = self._audio_q.get(timeout=0.2)
            except queue.Empty:
                continue
            pending = np.concatenate((pending, chunk))
            while len(pending) >= window:
                vad.accept_waveform(pending[:window])
                pending = pending[window:]
                if vad.is_speech_detected() != speaking:
                    speaking = not speaking
                    self.speaking_state.emit(speaking)
                while not vad.empty():
                    self.utterance_ready.emit(
                        np.array(vad.front.samples, dtype=np.float32)
                    )
                    vad.pop()


# --------------------------------------------------------------------------
# A collapsible section: click the header to expand/collapse its contents.
# --------------------------------------------------------------------------
class CollapsibleBox(QWidget):
    def __init__(self, title="", parent=None):
        super().__init__(parent)

        self.toggle_button = QToolButton(text=title)
        self.toggle_button.setCheckable(True)
        self.toggle_button.setChecked(False)
        self.toggle_button.setAutoRaise(True)
        self.toggle_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle_button.setArrowType(Qt.ArrowType.RightArrow)
        self.toggle_button.clicked.connect(self._on_toggle)

        self.content_area = QWidget()
        self.content_area.setVisible(False)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self.toggle_button)
        outer.addWidget(self.content_area)

    def setContentLayout(self, content_layout):
        self.content_area.setLayout(content_layout)

    def _on_toggle(self, checked):
        self.toggle_button.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)
        self.content_area.setVisible(checked)


# --------------------------------------------------------------------------
# Main window
# --------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Shenava Voice Typer")
        self.setFixedSize(420, 520)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, False)

        self.engine = ASREngine(MODEL_DIR)
        self.listener = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self._saved_clipboard = None
        self._downloader = None

        # Linux paste state: pastes run through the Qt event loop so the
        # clipboard stays served while the target app reads it.
        self._paste_queue = []
        self._paste_busy = False
        self._paste_gen = 0
        self._paste_proc = None
        self._paste_previous = ""
        self._paste_tool = ""

        self._build_ui()
        self._build_tray()
        self.setWindowIcon(self._app_icon())
        QTimer.singleShot(0, self._run_startup_checks)

    def _run_startup_checks(self):
        """Report missing packages, audio backend, model files, or helper tools."""
        problems = check_dependencies(include_model=False)
        if not problems:
            if self._model_missing():
                self._offer_model_download()
            else:
                print("Startup dependency check: all OK")
            return

        errors = [msg for severity, msg in problems if severity == "error"]
        warnings = [msg for severity, msg in problems if severity != "error"]
        sections = []
        if errors:
            sections.append(
                "Problems that will prevent transcription:\n"
                + "\n".join(f"- {msg}" for msg in errors)
            )
        if warnings:
            sections.append(
                "Warnings:\n" + "\n".join(f"- {msg}" for msg in warnings)
            )
        report = "\n\n".join(sections)
        print("Startup dependency check:\n" + report)
        self.status_label.setToolTip(report)
        if errors:
            QMessageBox.critical(self, "Dependency check", report)
        else:
            QMessageBox.warning(self, "Dependency check", report)
        if self._model_missing():
            self._offer_model_download()

    # ---- Model download ----
    def _model_missing(self):
        model_path, tokens_path = self.engine.find_files()
        missing = []
        if not model_path:
            missing.append("model.onnx")
        if not tokens_path:
            missing.append("tokens.txt")
        return missing

    def _offer_model_download(self):
        if self._downloader is not None:
            return
        missing = self._model_missing()
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Speech model needed")
        box.setText(f"Missing model file(s): {', '.join(missing)}")
        box.setInformativeText(
            "Download from Hugging Face now (about 460 MB), or put the files "
            f"here yourself:\n\n{MODEL_DIR}\n\n"
            f"Files: model.onnx and tokens.txt\nFrom: {MODEL_PAGE}"
        )
        box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        download = box.addButton("Download", QMessageBox.ButtonRole.AcceptRole)
        folder = box.addButton("Open Folder", QMessageBox.ButtonRole.ActionRole)
        box.addButton("Not Now", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is download:
            self._start_model_download(missing)
        elif box.clickedButton() is folder:
            try:
                os.makedirs(MODEL_DIR, exist_ok=True)
            except OSError as exc:
                QMessageBox.critical(self, "Cannot create folder", str(exc))
                return
            QDesktopServices.openUrl(QUrl.fromLocalFile(MODEL_DIR))

    def _start_model_download(self, names):
        dialog = QProgressDialog("Connecting…", "Cancel", 0, 1000, self)
        dialog.setWindowTitle("Downloading model")
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)

        worker = ModelDownloader(names, MODEL_DIR, self)
        self._downloader = worker
        self.load_action.setEnabled(False)
        current = {"name": ""}
        errors = []

        def on_progress(done, total):
            if worker.cancelled:
                return
            dialog.setLabelText(
                f"{current['name']}: {done / 1e6:.1f} of {total / 1e6:.1f} MB")
            dialog.setValue(int(done * 1000 / total) if total else 0)

        def on_cancel():
            worker.cancelled = True

        def on_finished():
            self._downloader = None
            # Closing emits "canceled", which must not count as the user cancelling.
            dialog.canceled.disconnect(on_cancel)
            dialog.close()
            self.load_action.setEnabled(True)
            if errors:
                QMessageBox.critical(
                    self, "Download failed",
                    f"{errors[0]}\n\nClick Load Model to try again.")
            elif not worker.cancelled and not self._model_missing():
                QMessageBox.information(
                    self, "Model ready", "Download finished. Click Load Model.")

        worker.file_started.connect(lambda name: current.update(name=name))
        worker.progress.connect(on_progress)
        worker.failed.connect(errors.append)
        worker.finished.connect(on_finished)
        dialog.canceled.connect(on_cancel)
        dialog.show()
        worker.start()

    # ---- Icons ----
    def _themed_icon(self, *names):
        """Return the first icon available in the desktop icon theme, or a null icon."""
        for name in names:
            icon = QIcon.fromTheme(name)
            if not icon.isNull():
                return icon
        return QIcon()

    def _painted_icon(self):
        pix = QPixmap(32, 32)
        pix.fill(Qt.GlobalColor.transparent)
        p = QPainter(pix)
        p.setBrush(QColor("#2e7d32"))
        p.drawEllipse(2, 2, 28, 28)
        p.end()
        return QIcon(pix)

    def _app_icon(self):
        icon = self._themed_icon("audio-input-microphone")
        return icon if not icon.isNull() else self._painted_icon()

    def _set_action_icon(self, action, *names):
        icon = self._themed_icon(*names)
        if not icon.isNull():
            action.setIcon(icon)

    # ---- UI ----
    def _build_ui(self):
        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(11, 8, 11, 8)
        layout.setSpacing(6)

        # Model status (loading/unloading lives in the toolbar)
        self.model_status_label = QLabel("Model: not loaded")
        layout.addWidget(self.model_status_label)

        # Settings (collapsed by default - click the header to expand)
        settings_box = CollapsibleBox("Settings")
        form = QFormLayout()

        self.device_combo = QComboBox()
        self._populate_devices()
        form.addRow("Microphone:", self.device_combo)

        self.silence_spin = QSpinBox()
        self.silence_spin.setRange(150, 3000)
        self.silence_spin.setSingleStep(50)
        self.silence_spin.setValue(600)
        self.silence_spin.setSuffix(" ms")
        form.addRow("Pause length to type:", self.silence_spin)

        self.sensitivity_spin = QDoubleSpinBox()
        self.sensitivity_spin.setRange(0.001, 0.5)
        self.sensitivity_spin.setSingleStep(0.005)
        self.sensitivity_spin.setDecimals(3)
        self.sensitivity_spin.setValue(0.02)
        form.addRow("Mic sensitivity threshold:", self.sensitivity_spin)

        self.autotype_chk = QCheckBox("Auto-type into focused window")
        self.autotype_chk.setChecked(True)
        if not IS_WINDOWS:
            self.autotype_chk.setToolTip(
                "Linux: pastes via the clipboard using xdotool (X11) or "
                "ydotool/wtype (Wayland). Install one of them, or set "
                "SHENAVA_PASTE_CMD to a custom paste command."
            )
        form.addRow(self.autotype_chk)

        self.stay_on_top_chk = QCheckBox("Stay on top")
        self.stay_on_top_chk.toggled.connect(self.on_stay_on_top)
        form.addRow(self.stay_on_top_chk)

        self.itn_chk = QCheckBox("Convert spoken numbers to digits")
        self.itn_enabled = False
        if persian_itn is None:
            self.itn_chk.setEnabled(False)
            self.itn_chk.setToolTip("persian_itn.py not found next to main.py or inside the model folder")
        else:
            self.itn_chk.toggled.connect(self._on_itn_toggled)
        form.addRow(self.itn_chk)

        self.itn_persian_digits_chk = QCheckBox("Use Persian digits (۰-۹) instead of 0-9")
        self.itn_persian_digits = False
        self.itn_persian_digits_chk.toggled.connect(self._on_itn_digits_toggled)
        self.itn_persian_digits_chk.setEnabled(False)
        form.addRow(self.itn_persian_digits_chk)

        settings_box.setContentLayout(form)
        layout.addWidget(settings_box)

        # Transcript
        layout.addWidget(QLabel("Transcript:"))
        self.transcript = QTextEdit()
        self.transcript.setReadOnly(True)
        self.transcript.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.transcript.setPlaceholderText("Transcribed text appears here…")
        layout.addWidget(self.transcript, 1)

        self.setCentralWidget(central)

        # Status bar (all status updates still go through status_label)
        self.status_bar = QStatusBar(self)
        self.status_bar.setSizeGripEnabled(False)
        self.status_label = QLabel("Idle")
        self.status_bar.addWidget(self.status_label, 1)
        self.setStatusBar(self.status_bar)

        # KDE-style toolbar with the main actions
        toolbar = QToolBar("Main", self)
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toolbar.setIconSize(QSize(22, 22))
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)

        self.load_action = QAction(
            self._themed_icon("document-open"), "Load Model", self
        )
        self.load_action.triggered.connect(self.on_load_model)
        toolbar.addAction(self.load_action)

        self.listen_action = QAction(
            self._themed_icon("media-record"), "Start Listening", self
        )
        self.listen_action.setEnabled(False)
        self.listen_action.triggered.connect(self.on_toggle_listening)
        toolbar.addAction(self.listen_action)

        toolbar.addSeparator()

        self.clear_action = QAction(self._themed_icon("edit-clear"), "Clear", self)
        self.clear_action.triggered.connect(self.transcript.clear)
        toolbar.addAction(self.clear_action)

    def _populate_devices(self):
        self.device_combo.addItem("Default device", -1)
        try:
            import sounddevice as sd
            for idx, dev in enumerate(sd.query_devices()):
                if dev.get("max_input_channels", 0) > 0:
                    self.device_combo.addItem(f"{idx}: {dev['name']}", idx)
        except Exception as e:
            self.device_combo.addItem(f"(sounddevice error: {e})", -1)

    def _build_tray(self):
        self.tray = QSystemTrayIcon(self._app_icon(), self)
        self.tray.setToolTip("Shenava Voice Typer")

        menu = QMenu()
        show_action = QAction(self._themed_icon("window-new"), "Show", self)
        show_action.triggered.connect(self.showNormal)
        menu.addAction(show_action)

        self.tray_listen_action = QAction(
            self._themed_icon("media-record"), "Start Listening", self
        )
        self.tray_listen_action.triggered.connect(self.on_toggle_listening)
        menu.addAction(self.tray_listen_action)

        menu.addSeparator()
        quit_action = QAction(self._themed_icon("application-exit"), "Quit", self)
        quit_action.triggered.connect(self.on_quit)
        menu.addAction(quit_action)

        self.tray.setContextMenu(menu)
        self.tray.activated.connect(
            lambda reason: self.showNormal() if reason == QSystemTrayIcon.ActivationReason.Trigger else None
        )
        self.tray.show()

    # ---- Model load/unload ----
    def on_load_model(self):
        if self.engine.is_loaded():
            if self.listener is not None:
                self.on_toggle_listening()  # force stop listening first
            self.engine.unload()
            self.model_status_label.setText("Model: not loaded")
            self.model_status_label.setToolTip("")
            self.load_action.setText("Load Model")
            self._set_action_icon(self.load_action, "document-open")
            self.listen_action.setEnabled(False)
            return

        if self._model_missing():
            self._offer_model_download()
            return

        self.load_action.setEnabled(False)
        self.model_status_label.setText("Model: loading…")
        QApplication.processEvents()
        try:
            model_file = self.engine.load()
            self.model_status_label.setText(f"Model: {model_file}")
            self.model_status_label.setToolTip(
                f"Decoding with {self.engine.num_threads} CPU thread(s); "
                "override with SHENAVA_NUM_THREADS."
            )
            self.load_action.setText("Unload Model")
            self._set_action_icon(self.load_action, "document-close")
            self.listen_action.setEnabled(True)
        except Exception as e:
            self.model_status_label.setText("Model: failed to load")
            QMessageBox.critical(self, "Model load error", str(e))
        finally:
            self.load_action.setEnabled(True)

    # ---- Listening ----
    def on_toggle_listening(self):
        if self.listener is None:
            device_index = self.device_combo.currentData()
            self.listener = ListenerThread(
                device_index=device_index,
                silence_ms=self.silence_spin.value(),
                energy_threshold=self.sensitivity_spin.value(),
            )
            self.listener.utterance_ready.connect(self.on_utterance_ready)
            self.listener.speaking_state.connect(self.on_speaking_state)
            self.listener.error.connect(self.on_listener_error)
            self.listener.start()
            self.listen_action.setText("Stop Listening")
            self._set_action_icon(self.listen_action, "media-playback-stop")
            self.tray_listen_action.setText("Stop Listening")
            self._set_action_icon(self.tray_listen_action, "media-playback-stop")
            self.status_label.setText("Listening...")
        else:
            self.listener.stop()
            self.listener.wait(1500)
            self.listener = None
            self.listen_action.setText("Start Listening")
            self._set_action_icon(self.listen_action, "media-record")
            self.tray_listen_action.setText("Start Listening")
            self._set_action_icon(self.tray_listen_action, "media-record")
            self.status_label.setText("Idle")

    def on_listener_error(self, msg):
        QMessageBox.critical(self, "Microphone error", msg)
        if self.listener is not None:
            self.on_toggle_listening()

    def on_speaking_state(self, is_speaking):
        if self.listener is not None:
            self.status_label.setText("Speaking..." if is_speaking else "Listening...")

    def on_utterance_ready(self, samples):
        # Transcribe off the GUI thread so the window and typing never stall.
        self.executor.submit(self._transcribe_and_emit, samples)

    def _transcribe_and_emit(self, samples):
        try:
            started = time.perf_counter()
            text = self.engine.transcribe(samples)
            print(
                f"Audio {len(samples) / SAMPLE_RATE:.1f}s, "
                f"decoded in {time.perf_counter() - started:.2f}s",
                flush=True,
            )
            if text and self.itn_enabled and persian_itn is not None:
                # ASR output sometimes glues number words together with a
                # ZWNJ (half-space) instead of a real space; itn.py splits
                # on plain whitespace, so normalize that first or the
                # merge loop stops early and drops the rest of the number.
                normalized = text.replace("\u200c", " ")
                text = persian_itn(normalized, persian_digits=self.itn_persian_digits)
        except Exception as e:
            text = ""
            print(f"Transcription error: {e}")
        if text:
            QMetaObject.invokeMethod(
                self, "_handle_result", Qt.ConnectionType.QueuedConnection, Q_ARG(str, text)
            )

    @pyqtSlot(str)
    def _handle_result(self, text):
        self.transcript.append(text)
        self.transcript.verticalScrollBar().setValue(self.transcript.verticalScrollBar().maximum())
        if self.autotype_chk.isChecked():
            self._type_text(text + " ")

    def _on_itn_toggled(self, checked):
        self.itn_enabled = checked
        self.itn_persian_digits_chk.setEnabled(checked)

    def _on_itn_digits_toggled(self, checked):
        self.itn_persian_digits = checked

    def _type_text(self, text):
        if IS_WINDOWS:
            self._type_text_windows(text)
        else:
            self._type_text_linux(text)

    def _type_text_windows(self, text):
        """
        Inject text into whichever window currently has OS focus (Windows).

        Uses clipboard + Ctrl+V rather than simulated per-character
        keystrokes: Persian is a shaped, right-to-left script and
        character-by-character key simulation is unreliable across
        Windows apps. Paste sends the exact string in one operation.

        Both the clipboard write and the Ctrl+V keystroke go through raw
        Win32 calls (win_set_clipboard_text / send_ctrl_v) instead of Qt's
        clipboard or the third-party "keyboard" package - both of those
        failed outright on transient OpenClipboard contention instead of
        retrying, which is normal and expected on Windows.
        """
        try:
            previous = win_get_clipboard_text()
            if not win_set_clipboard_text(text):
                self.status_label.setText("Typing failed: clipboard busy, try again")
                return
            time.sleep(0.05)
            send_ctrl_v()
            time.sleep(0.08)
            win_set_clipboard_text(previous)
        except Exception as e:
            print(f"Typing error: {e}")
            self.status_label.setText(f"Typing failed: {e}")

    def _type_text_linux(self, text):
        # Serialize pastes: the clipboard is temporarily replaced, so two
        # overlapping utterances would otherwise restore the wrong contents.
        self._paste_queue.append(text)
        if not self._paste_busy:
            self._start_next_paste()

    def _start_next_paste(self):
        cb = QApplication.clipboard()
        if cb is None:
            self._paste_queue.clear()
            self.status_label.setText("Typing failed: clipboard unavailable")
            return
        cmd = linux_paste_command()
        if not cmd:
            self._paste_queue.clear()
            self.status_label.setText(
                "Auto-type unavailable: install xdotool (X11) or ydotool (Wayland)"
            )
            return

        text = self._paste_queue.pop(0)
        self._paste_busy = True
        self._paste_gen += 1
        gen = self._paste_gen
        self._paste_tool = os.path.basename(cmd[0])
        self._paste_previous = cb.text()
        cb.setText(text)
        # Let the event loop publish the new clipboard before pasting, then
        # wait briefly before restoring so the target app can read it.
        QTimer.singleShot(100, lambda: self._run_paste_command(cmd, gen))

    def _run_paste_command(self, cmd, gen):
        if gen != self._paste_gen or not self._paste_busy:
            return
        proc = QProcess(self)
        self._paste_proc = proc
        proc.finished.connect(lambda code, status: self._on_paste_finished(gen, code))
        proc.errorOccurred.connect(lambda err: self._on_paste_error(gen, err))
        proc.start(cmd[0], cmd[1:])
        QTimer.singleShot(3000, lambda: self._finish_paste(gen))

    def _on_paste_finished(self, gen, exit_code):
        if gen != self._paste_gen or not self._paste_busy:
            return
        if exit_code != 0:
            hint = ""
            if self._paste_tool == "ydotool":
                hint = " (is ydotoold running?)"
            elif self._paste_tool == "wtype":
                hint = " (KWin does not support wtype; use ydotool)"
            self.status_label.setText(
                f"Typing failed: {self._paste_tool} exited with {exit_code}{hint}"
            )
            self.status_label.setToolTip(
                "ydotool needs the ydotoold user service and input-group "
                "membership. Check: systemctl --user status ydotool.service"
            )
        QTimer.singleShot(100, lambda: self._finish_paste(gen))

    def _on_paste_error(self, gen, error):
        if gen != self._paste_gen or not self._paste_busy:
            return
        self.status_label.setText("Typing failed: could not run paste command")
        self._finish_paste(gen)

    def _finish_paste(self, gen):
        if gen != self._paste_gen or not self._paste_busy:
            return
        self._paste_busy = False
        proc = self._paste_proc
        self._paste_proc = None
        if proc is not None:
            if proc.state() != QProcess.ProcessState.NotRunning:
                proc.kill()
            proc.deleteLater()
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(self._paste_previous)
        if self._paste_queue:
            self._start_next_paste()

    # ---- Misc ----
    def on_stay_on_top(self, checked):
        if self._uses_kwin_wayland():
            # Wayland ignores Qt's flag, so ask KWin directly.
            self._set_kwin_keep_above(checked)
            return
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, checked)
        self.show()

    def _uses_kwin_wayland(self):
        return (not IS_WINDOWS
                and QApplication.platformName().startswith("wayland")
                and "KDE" in os.environ.get("XDG_CURRENT_DESKTOP", "").upper())

    def _set_kwin_keep_above(self, above):
        """Run a tiny KWin script that sets "keep above" on this app's windows."""
        from PyQt6.QtDBus import QDBusConnection, QDBusInterface, QDBusMessage

        script = (
            "const list = workspace.windowList ? workspace.windowList()"
            " : workspace.clientList();\n"
            f"for (const w of list) {{ if (w.pid === {os.getpid()}) "
            f"w.keepAbove = {'true' if above else 'false'}; }}\n"
        )
        with tempfile.NamedTemporaryFile(
                "w", prefix="shenava-", suffix=".js", delete=False) as fh:
            fh.write(script)
        name = os.path.basename(fh.name)
        kwin = QDBusInterface(
            "org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting",
            QDBusConnection.sessionBus(),
        )
        replies = [kwin.call("loadScript", fh.name, name), kwin.call("start")]
        for reply in replies:
            if reply.type() == QDBusMessage.MessageType.ErrorMessage:
                print(f"Stay on top failed: {reply.errorMessage()}", flush=True)
                self.status_label.setText("Stay on top failed (see terminal)")
                break

        def cleanup():
            kwin.call("unloadScript", name)
            os.remove(fh.name)

        QTimer.singleShot(1000, cleanup)  # the script runs asynchronously

    def showEvent(self, event):
        super().showEvent(event)
        # KWin forgets "keep above" when the window is hidden to the tray.
        chk = getattr(self, "stay_on_top_chk", None)
        if chk is not None and chk.isChecked() and self._uses_kwin_wayland():
            QTimer.singleShot(300, lambda: self._set_kwin_keep_above(True))

    def closeEvent(self, event):
        event.ignore()
        self.hide()
        self.tray.showMessage(
            "Shenava Voice Typer",
            "Still running in the system tray. Right-click the tray icon to quit.",
            QSystemTrayIcon.MessageIcon.Information,
            2000,
        )

    def on_quit(self):
        if self._downloader is not None:
            self._downloader.cancelled = True
            self._downloader.wait(35000)
        if self.listener is not None:
            self.listener.stop()
            self.listener.wait(1500)
        self.executor.shutdown(wait=False)
        QApplication.quit()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("shenava-voice-typer")
    app.setApplicationDisplayName("Shenava Voice Typer")
    app.setDesktopFileName("shenava-voice-typer")
    app.setOrganizationName("Shenava")
    app.setQuitOnLastWindowClosed(False)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()