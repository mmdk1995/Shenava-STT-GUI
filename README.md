# Shenava Voice Typer

Fully offline Persian voice-to-text for Windows and Linux. Speak, pause, and
the transcribed Persian text is typed into whatever window currently has
focus (Notepad, Word, a browser search box, etc.).

## Features

- Offline speech recognition with Shenava Koochik v1.0 (NeMo CTC, run by
  [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)), on the CPU.
- Pause detection with [Silero VAD](https://github.com/snakers4/silero-vad),
  with a volume-threshold fallback.
- Auto-typing into the focused window.
- Optional conversion of spoken numbers to digits (Persian or 0-9).
- System tray icon and stay-on-top option.

## Requirements

- [uv](https://docs.astral.sh/uv/) — manages the virtual environment,
  dependencies, and the Python interpreter itself.
- **Windows:** nothing else.
- **Linux (Kubuntu/Ubuntu, X11 or Wayland):**
  - System PyQt6/Qt for the native KDE look (the pip wheel bundles its own
    Qt and ignores KDE's style/colors/icons):
    ```
    sudo apt install python3-pyqt6
    ```
  - PortAudio runtime for microphone capture (`sounddevice` loads it at
    import time):
    ```
    sudo apt install libportaudio2
    ```
  - An input-injection tool for auto-typing into the focused window:
    - **X11:** `sudo apt install xdotool`
    - **Wayland (KDE Plasma):** `sudo apt install ydotool`. The `ydotoold`
      daemon needs access to `/dev/uinput`, so add yourself to the `input`
      group, log out and back in (or reboot), then start the user service:
      ```
      sudo usermod -aG input "$USER"
      systemctl --user enable --now ydotool.service
      ```
      `wtype` is also supported (works on wlroots-based compositors; usually
      not on KWin). `kdotool` is detected if installed.
    - Any custom paste command can be forced with `SHENAVA_PASTE_CMD`, e.g.
      `SHENAVA_PASTE_CMD="xdotool key ctrl+v" uv run main.py`.

## 1. Install dependencies

**Windows:**

```
uv sync
```

**Linux:** the venv must see the system PyQt6 package, so create it with
`--system-site-packages` (remove an old isolated `.venv` first if you
have one):

```
uv venv --python /usr/bin/python3.14 --system-site-packages
uv sync
```

`uv sync` installs everything in `pyproject.toml` (`uv.lock` pins exact
versions). On Linux the pip `pyqt6` dependency is skipped and the system
PyQt6/Qt is used instead; on Windows the pip wheel is installed normally.
`.python-version` selects Python 3.14 (uv downloads it if needed).

## 2. Get the model files

On first start, if the model is missing, the app offers to download it from
[Hugging Face](https://huggingface.co/PersianML/Shenava-Koochik-v1.0-sherpa-onnx)
(about 460 MB, Apache-2.0). This is the only time it needs a network
connection.

To install it by hand (for example on an offline machine), download
`model.onnx` and `tokens.txt` and place them in the `model` folder:

- **Running from source:** `model/`, next to `main.py`.
- **`.deb` or AppImage:** `~/.local/share/shenava-voice-typer/model/`.

```
shenava-voice-typer/
    main.py
    model/
        model.onnx        (or model.int8.onnx)
        tokens.txt
```

If both a full-precision and an int8 `.onnx` file are present, the app
automatically prefers the int8 one (much smaller and lighter on RAM;
decoding speed was about the same as FP32 in testing).

### Speech detector (recommended)

Download
[`silero_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx)
and place it **next to `main.py`, not inside `model/`** (a file there could
be loaded as the speech recognition model):

```
shenava-voice-typer/
    main.py
    silero_vad.onnx
    model/
```

Without it the app falls back to a simple volume threshold, which is more
sensitive to microphone gain and background noise.

### Number conversion (optional)

Place `persian_itn.py` next to `main.py` or inside `model/` to enable
**Convert spoken numbers to digits** in Settings.

## 3. Run

```
uv run main.py
```

At startup the app checks its dependencies (Python packages, the
microphone/PortAudio backend, the model files, KDE theme integration, and
on Linux the auto-type helper) and shows a dialog listing anything
missing, with the command needed to fix it. When everything is fine it
prints `Startup dependency check: all OK` on the terminal.

## KDE integration

On a KDE session (`XDG_CURRENT_DESKTOP=KDE`) the app sets
`QT_QPA_PLATFORMTHEME=kde` so Qt uses the system platform theme: your
active widget style (Klassy or Breeze), color scheme (e.g. MaterialYouDark),
Breeze icons, and KDE font — the same look as Dolphin and other KDE apps.
This requires the system PyQt6 (`python3-pyqt6`) and a venv created with
`--system-site-packages` as shown above; if Qt falls back to Fusion the
startup check warns you.

To give the window the proper app icon/identity in the taskbar and app
menu, install the provided desktop entry (edit `Path=` and `Exec=` if the
project moves):

```
cp shenava-voice-typer.desktop ~/.local/share/applications/
```

## Troubleshooting

- **Words are cut off or missing:** raise the microphone input level in your
  system's audio settings and check that the right microphone is selected.
- **Sentences are split too early (or typed too late):** increase (or
  decrease) **Pause length to type**.
- **`silero_vad.onnx not found` in the terminal:** the file is not next to
  `main.py`.
- **Slow transcription:** the terminal prints each clip's length and decoding
  time (`Audio …s, decoded in …s`). See Performance below.

## Performance

- Decoding uses one thread per **physical** CPU core (4 on a 4c/8t
  laptop), which benchmarked ~20% faster than the old hardcoded 2
  threads; using all SMT siblings was slower. Override it with
  `SHENAVA_NUM_THREADS=6 uv run main.py`.
- On laptops, the Linux power profile affects CPU clocks a lot. If you
  want maximum speed, run `powerprofilesctl set performance` while
  using the app (and `powerprofilesctl set balanced` afterwards) — at
  the cost of more heat and battery drain.
- A heavy desktop load (compositor effects, many open apps) directly
  slows transcription, since inference is CPU-bound.

## Usage

1. Click **Load Model** in the toolbar.
2. (Optional) Expand **Settings** and adjust the microphone and pause
   length. **Mic sensitivity threshold** only applies when
   `silero_vad.onnx` is not installed.
3. Click **Start Listening** in the toolbar.
4. Click into any text field elsewhere on your desktop.
5. Speak. When you pause, the recognized Persian text is typed into
   that field automatically. Speech without a long enough pause is split
   after about 20 seconds.
6. Closing the window does **not** quit the app — it keeps running in
   the system tray. Right-click the tray icon and choose **Quit** to
   exit fully.

## Linux auto-type notes

- Clipboard handling uses Qt, which works under both X11 and Wayland. The
  app puts the recognized text on the clipboard and sends Ctrl+V with the
  first tool available: `SHENAVA_PASTE_CMD`, then (on Wayland) `ydotool`,
  `kdotool`, `wtype`, then `xdotool`.
- If no tool is installed the transcript still appears in the window; the
  status line reports `Auto-type unavailable: install xdotool (X11) or
  ydotool (Wayland)`.
- If the status line reports `Typing failed: ydotool exited with 2`, either
  `ydotoold` isn't running or your login session predates the
  `usermod -aG input` change. Log out and back in (or reboot), then run
  `systemctl --user reset-failed ydotool.service && systemctl --user restart ydotool.service`.
  Check it with `systemctl --user status ydotool.service` and
  `id -nG | grep -w input`.

## Notes

- Everything runs locally; no network access is used once the model
  files are in place.
- Text is injected via clipboard + Ctrl+V rather than simulated
  keystrokes, since Persian's right-to-left, shaped script types
  unreliably with plain key-simulation in many Windows apps. Your
  previous clipboard text is restored shortly after each paste (non-text
  content, such as images, is not preserved).
- On Windows, if the app you're typing into is running "as Administrator,"
  run this app as Administrator too, or Windows will silently block the
  simulated paste.
