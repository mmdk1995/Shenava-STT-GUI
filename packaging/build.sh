#!/usr/bin/env bash
# Usage: packaging/build.sh VERSION   (writes .deb and .AppImage to dist/)
set -euo pipefail
cd "$(dirname "$0")/.."

VERSION="${1:?usage: packaging/build.sh VERSION}"
NAME=shenava-voice-typer
DEB_PYTHON=3.14   # system Python of the target Ubuntu/Kubuntu release
ROOT="$PWD/build/deb"
APPDIR="$PWD/build/AppDir"

rm -rf build dist
mkdir -p build dist

curl -fsSL -o build/silero_vad.onnx \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

desktop_file() {
  cat <<DESKTOP
[Desktop Entry]
Type=Application
Name=Shenava Voice Typer
Comment=Offline Persian voice typing
Exec=$NAME
Icon=$NAME
Categories=Utility;Accessibility;
Terminal=false
DESKTOP
}

# A 256x256 PNG icon (appimagetool does not accept the SVG we used before).
python3 - "build/$NAME.png" <<'PY'
import struct, sys, zlib

def chunk(kind, data):
    return (struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data)))

rows = b"".join(
    b"\0" + b"".join(
        b"\x2e\x7d\x32\xff" if (x - 127.5) ** 2 + (y - 127.5) ** 2 <= 120 ** 2
        else b"\0\0\0\0"
        for x in range(256))
    for y in range(256))
with open(sys.argv[1], "wb") as out:
    out.write(b"\x89PNG\r\n\x1a\n"
              + chunk(b"IHDR", struct.pack(">IIBBBBB", 256, 256, 8, 6, 0, 0, 0))
              + chunk(b"IDAT", zlib.compress(rows, 9))
              + chunk(b"IEND", b""))
PY

# ---- .deb: uses the system Python, PyQt6 and numpy (native KDE look) ----
APP="$ROOT/opt/$NAME"
mkdir -p "$APP/lib" "$ROOT/DEBIAN" "$ROOT/usr/bin" \
  "$ROOT/usr/share/applications" "$ROOT/usr/share/icons/hicolor/256x256/apps"
cp main.py build/silero_vad.onnx "$APP/"
[ -f persian_itn.py ] && cp persian_itn.py "$APP/"
uv pip install --target "$APP/lib" --python-version "$DEB_PYTHON" \
  --python-platform x86_64-manylinux_2_28 --only-binary :all: \
  sherpa-onnx sounddevice

cat > "$ROOT/usr/bin/$NAME" <<LAUNCH
#!/bin/sh
PYTHONPATH=/opt/$NAME/lib exec /usr/bin/python$DEB_PYTHON /opt/$NAME/main.py "\$@"
LAUNCH
chmod 755 "$ROOT/usr/bin/$NAME"
desktop_file > "$ROOT/usr/share/applications/$NAME.desktop"
cp build/$NAME.png "$ROOT/usr/share/icons/hicolor/256x256/apps/"

cat > "$ROOT/DEBIAN/control" <<CONTROL
Package: $NAME
Version: $VERSION
Architecture: amd64
Maintainer: Mohammad
Depends: python$DEB_PYTHON, python3-pyqt6, python3-numpy, libportaudio2
Recommends: ydotool | xdotool
Section: utils
Priority: optional
Description: Fully offline Persian voice-to-text desktop tool
CONTROL
dpkg-deb --build --root-owner-group "$ROOT" "dist/${NAME}_${VERSION}_amd64.deb"

# ---- AppImage: self-contained (bundles Python and Qt) ----
uv venv --python 3.12 build/venv
uv pip install --python build/venv/bin/python \
  numpy sherpa-onnx sounddevice pyqt6 pyinstaller certifi

extra=(--add-data "$PWD/build/silero_vad.onnx:.")
[ -f persian_itn.py ] && extra+=(--paths "$PWD" --hidden-import persian_itn)
build/venv/bin/pyinstaller --noconfirm --onedir --name "$NAME" \
  --collect-all sherpa_onnx --hidden-import sounddevice --hidden-import certifi "${extra[@]}" \
  --distpath build/pyi --workpath build/work --specpath build main.py

mkdir -p "$APPDIR/usr"
cp -a "build/pyi/$NAME" "$APPDIR/usr/app"
ln -s "usr/app/$NAME" "$APPDIR/AppRun"
desktop_file > "$APPDIR/$NAME.desktop"
cp build/$NAME.png "$APPDIR/"

curl -fsSL -o build/appimagetool \
  https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage
chmod +x build/appimagetool
ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 build/appimagetool "$APPDIR" \
  "dist/Shenava_Voice_Typer-${VERSION}-x86_64.AppImage"
