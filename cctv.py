"""Konfigurasi kamera (path video diisi manual) dan pemutar playlist video per kamera."""
from __future__ import annotations

import os

# Matikan multi-thread decoder FFmpeg SEBELUM cv2 diimpor. Ini mencegah error
# "Assertion fctx->async_lock failed at libavcodec/pthread_frame.c".
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")

import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}
DROIDCAM_PORT = 4747


def normalize_source(src):
    """Ubah isian pengguna menjadi sumber kamera yang bisa dibuka OpenCV.

    - angka ("1", 2)                   -> indeks kamera (DroidCam Client / webcam USB)
    - "192.168.1.10"                   -> http://192.168.1.10:4747/video   (DroidCam WiFi)
    - "192.168.1.10:4747"              -> http://192.168.1.10:4747/video
    - "http://192.168.1.10:4747/video" -> dipakai apa adanya
    - kosong / None                    -> None
    """
    if src is None or isinstance(src, bool):
        return None
    if isinstance(src, int):
        return src
    s = str(src).strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    if "://" not in s:
        s = "http://" + s
    scheme, rest = s.split("://", 1)
    host, _, path = rest.partition("/")
    if ":" not in host:
        host = f"{host}:{DROIDCAM_PORT}"
    if not path:
        path = "video"
    return f"{scheme}://{host}/{path}"


def _natural(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


@dataclass
class Camera:
    no: int
    label: str
    banjar: str
    videos: list[Path]
    webcam: int | str | None = None  # indeks kamera (DroidCam Client) ATAU URL DroidCam; None = pakai video

    @property
    def online(self) -> bool:
        return bool(self.videos) or self.webcam is not None

    @property
    def title(self) -> str:
        return f"CCTV {self.no} · {self.label}"


def _expand(entry, base: Path) -> list[Path]:
    """Satu entri path -> daftar file video. Boleh berupa file ATAU folder."""
    p = Path(str(entry)).expanduser()
    if not p.is_absolute():
        p = base / p
    if p.is_dir():
        return sorted((f for f in p.iterdir() if f.suffix.lower() in VIDEO_EXT), key=_natural)
    if p.is_file() and p.suffix.lower() in VIDEO_EXT:
        return [p]
    print(f"[TrashSpot] PERINGATAN: path video tidak ditemukan / bukan video: {p}")
    return []


def build_cameras(config: dict, base: Path, slots: int = 4) -> list[Camera]:
    """Bangun daftar kamera dari CAMERA_CONFIG di app.py. Slot tanpa video = offline."""
    cams = []
    for no in sorted(set(range(1, slots + 1)) | set(config)):
        c = config.get(no, {})
        entries = c.get("videos", [])
        if isinstance(entries, (str, Path)):
            entries = [entries]
        videos: list[Path] = []
        for e in entries:
            videos += _expand(e, base)
        cams.append(Camera(no, c.get("label") or f"Titik {no}",
                           c.get("banjar") or "[Nama banjar]", videos,
                           normalize_source(c.get("webcam"))))
    return cams


class CameraPlayer:
    """Memutar semua video milik satu kamera secara berurutan (berulang).

    Semua akses ke cv2.VideoCapture dikunci (lock) karena Streamlit dapat menjalankan
    skrip lama dan baru bersamaan saat rerun; akses bersamaan ke FFmpeg itulah
    penyebab crash `async_lock`.
    """

    def __init__(self, videos: list[Path], webcam: int | str | None = None):
        self.videos = list(videos)
        webcam = normalize_source(webcam)
        self.webcam = webcam if not self.videos else None
        self.vi = 0
        self.cap = None
        self.fps = 25.0
        self.idx = 0
        self.last = None
        self.name = f"DroidCam {self.webcam}" if self.webcam is not None else ""
        self.error: str | None = None
        self._last_try = 0.0
        self._lock = threading.RLock()
        if self.videos:
            with self._lock:
                self._open()

    def _open_webcam(self) -> None:  # dipanggil saat lock dipegang; dibuka saat pertama kali dipakai
        self._last_try = time.time()
        cap = None
        if isinstance(self.webcam, str):                       # DroidCam lewat WiFi / USB (URL MJPEG)
            try:                                               # timeout 5 dtk agar UI tidak membeku
                cap = cv2.VideoCapture(self.webcam, cv2.CAP_FFMPEG,
                                       [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                                        cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
            except (TypeError, cv2.error):                     # OpenCV lama tanpa parameter timeout
                cap = cv2.VideoCapture(self.webcam)
            if cap is None or not cap.isOpened():              # coba lagi tanpa opsi tambahan
                if cap is not None:
                    cap.release()
                cap = cv2.VideoCapture(self.webcam)
            hint = (f"DroidCam di {self.webcam} tidak bisa dibuka. Pastikan HP dan laptop di WiFi "
                    "yang sama, aplikasi DroidCam di HP sedang berjalan (tampil IP & port), dan "
                    "alamatnya benar. Tutup tab browser / DroidCam Client yang sedang memakai "
                    "stream yang sama.")
        else:                                                  # DroidCam Client (kamera virtual di PC)
            backends = ([cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt"
                        else [cv2.CAP_ANY])                    # coba beberapa backend Windows
            cap = None
            for backend in backends:
                cap = cv2.VideoCapture(self.webcam, backend)
                if cap is not None and cap.isOpened():
                    break
                if cap is not None:
                    cap.release()
            hint = (f"Kamera nomor {self.webcam} tidak bisa dibuka. Jalankan DroidCam Client di "
                    "laptop dan klik Start, lalu coba nomor kamera lain (0, 1, 2, ...). Tutup "
                    "aplikasi lain yang memakai kamera (Zoom/Meet).")
        if cap is not None and cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)           # kurangi jeda (frame basi)
            self.cap, self.error = cap, None
        else:
            if cap is not None:
                cap.release()
            self.cap = None
            self.error = hint

    def _open(self) -> None:  # dipanggil saat lock dipegang
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        path = self.videos[self.vi]
        self.cap = cv2.VideoCapture(str(path))
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.fps = fps if 0 < fps < 120 else 25.0
        self.name = path.name
        self.idx = 0

    def close(self) -> None:
        with self._lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self._last_try = 0.0          # webcam boleh langsung dibuka lagi

    def next(self, step: int = 1):
        """Maju `step` frame (agar kecepatan putar mengikuti waktu nyata)."""
        with self._lock:
            if self.webcam is not None:                      # webcam: ambil frame terbaru saja
                if self.cap is None:
                    if time.time() - self._last_try < 3.0:   # gagal -> coba lagi tiap 3 detik
                        return self.last
                    self._open_webcam()
                if self.cap is not None:
                    ok, frame = self.cap.read()
                    if ok and frame is not None:
                        self.last, self.idx = frame, self.idx + 1
                    else:
                        self.cap.release()                   # kamera terputus -> buka ulang nanti
                        self.cap = None
                return self.last
            if not self.videos:
                return None
            got, fails = 0, 0
            while got < max(1, step):
                if self.cap is not None and self.cap.grab():
                    got += 1
                    fails = 0
                    self.idx += 1
                    continue
                fails += 1
                if fails > len(self.videos) + 1:   # semua video tak bisa dibaca
                    break
                self.vi = (self.vi + 1) % len(self.videos)
                self._open()
            if got and self.cap is not None:
                ok, frame = self.cap.retrieve()
                if ok and frame is not None:
                    self.last = frame
            return self.last