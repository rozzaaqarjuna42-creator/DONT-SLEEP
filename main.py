"""
Don't Sleep — Deteksi Kantuk Pengemudi (Desktop, Fuzzy Mamdani)

Daftar bagian:
    1. KONFIGURASI   : path, warna tema
    2. DATABASE      : init_db
    3. PERHITUNGAN   : jarak, hitung_ear, hitung_mar, hitung_sudut_kepala, hitung_durasi
    4. THREAD DETEKSI: DetectorThread
    5. HALAMAN UI    : Page, MainWindow (+ semua halaman dan aksi)
    6. STYLE         : style (QSS)
    7. ENTRY POINT
"""

import csv
import json
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap, QIcon
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFrame, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QStackedWidget, QCheckBox, QTableWidget,
    QTableWidgetItem, QMessageBox, QDoubleSpinBox, QFileDialog,
    QProgressBar, QSizePolicy, QHeaderView, QScrollArea
)

from fuzzy_system import hitung_kantuk, status_kantuk
# cv2 diimpor di sini agar hitung_sudut_kepala bisa memakainya;
# jika tidak terpasang, DetectorThread akan menampilkan pesan error.
try:
    import cv2
except ImportError:
    cv2 = None


# ============================================================
# 1. KONFIGURASI
# ============================================================

# --- [PATH] Lokasi file proyek ---
if getattr(sys, "frozen", False):
    ROOT = Path(sys.executable).resolve().parent        # folder .exe (DB & settings)
    BUNDLE = Path(getattr(sys, "_MEIPASS", ROOT))       # file yang dibungkus (model)
else:
    ROOT = BUNDLE = Path(__file__).resolve().parent
DB_PATH = ROOT / "dont_sleep.db"
SETTINGS_PATH = ROOT / "settings.json"


# --- [ICON] Lokasi ikon aplikasi ---
ICON_CANDIDATES = [
    BUNDLE / "assets" / "dont_sleep.ico",
    ROOT / "assets" / "dont_sleep.ico",
    BUNDLE / "dont_sleep.ico",
    ROOT / "dont_sleep.ico",
]

ICON_PATH = next(
    (p for p in ICON_CANDIDATES if p.is_file()), None
)

# --- [MODEL] Cari face_landmarker.task di beberapa folder ---
BUNDLE = Path(getattr(sys, "_MEIPASS", ROOT))

MODEL_CANDIDATES = [
    BUNDLE / "face_landmarker.task",
    ROOT / "face_landmarker.task",

    BUNDLE / "models" / "face_landmarker.task",
    ROOT / "models" / "face_landmarker.task",

    BUNDLE / "assets" / "face_landmarker.task",
    ROOT / "assets" / "face_landmarker.task",

    BUNDLE / "model" / "face_landmarker.task",
    ROOT / "model" / "face_landmarker.task",
]

MODEL_PATH = next(
    (p for p in MODEL_CANDIDATES if p.is_file()), None
)

if MODEL_PATH is None:
    matches = list(BUNDLE.rglob("face_landmarker.task"))
    if not matches and BUNDLE != ROOT:
        matches = list(ROOT.rglob("face_landmarker.task"))

    MODEL_PATH = matches[0] if matches else None


# --- [TEMA] Warna aplikasi ---
NAVY, NAVY2, MAROON = "#17243A", "#243750", "#8E2638"
BG, WHITE, TEXT, MUTED = "#F3F5F8", "#FFFFFF", "#202B3C", "#778397"
GREEN, YELLOW, RED = "#23845D", "#D69A25", "#C43D4B"

# --- [DEFAULT] Nilai awal pengaturan ---
DEFAULT_SETTINGS = {
    "ear_threshold": 0.21,
    "mar_threshold": 0.55,
    "head_threshold": 15,
    "alarm_enabled": True,
    "show_landmarks": True,
}


# 2. DATABASE
def init_db():
    """[DB] Buat tabel sessions jika belum ada."""
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS sessions(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at TEXT,
            ended_at TEXT,
            duration TEXT,
            avg_score REAL,
            normal_count INTEGER,
            alert_count INTEGER,
            drowsy_count INTEGER
        )
    """)
    con.commit()
    con.close()


# 3. PERHITUNGAN (EAR, MAR, SUDUT KEMIRINGAN KEPALA, DURASI)
def jarak(p1, p2):
    """[HITUNG] Jarak Euclidean antara dua titik."""
    return np.linalg.norm(np.array(p1) - np.array(p2))


def hitung_ear(titik):
    """[HITUNG] Eye Aspect Ratio (rasio keterbukaan mata) dari 6 titik mata."""
    vertikal = jarak(titik[1], titik[5]) + jarak(titik[2], titik[4])
    horizontal = 2.0 * jarak(titik[0], titik[3]) + 1e-6
    return vertikal / horizontal


def hitung_mar(wajah):
    """[HITUNG] Mouth Aspect Ratio (rasio keterbukaan mulut)."""
    return jarak(wajah[13], wajah[14]) / (jarak(wajah[78], wajah[308]) + 1e-6)


def hitung_sudut_kepala(wajah, lebar, tinggi):
    """[HITUNG] Sudut pitch kepala (derajat) memakai solvePnP.

    Konvensi: nilai POSITIF = kepala menunduk, NEGATIF = mendongak.
    Jika di perangkat Anda arahnya terbalik, tekan "Balik arah" di halaman Kalibrasi.
    """
    indeks = [1, 152, 33, 263, 61, 291]
    titik_2d = np.array(
        [[wajah[i][0], wajah[i][1]] for i in indeks], dtype=np.float64
    )

    # Model wajah 3D yang diselaraskan dengan sistem koordinat KAMERA:
    #   X ke kanan, Y ke BAWAH, Z menjauh dari lensa.
    # Hidung paling dekat lensa (Z=0), mata/mulut/dagu lebih jauh (Z positif).
    titik_3d = np.array([
        [0.0,      0.0,    0.0],     # 1   : ujung hidung
        [0.0,    330.0,   65.0],     # 152 : dagu
        [-225.0, -170.0, 135.0],     # 33  : sudut mata (kiri pada gambar)
        [225.0,  -170.0, 135.0],     # 263 : sudut mata (kanan pada gambar)
        [-150.0,  150.0, 125.0],     # 61  : sudut mulut kiri
        [150.0,   150.0, 125.0],     # 291 : sudut mulut kanan
    ], dtype=np.float64)

    fokus = lebar
    kamera = np.array([
        [fokus, 0, lebar / 2],
        [0, fokus, tinggi / 2],
        [0, 0, 1],
    ], dtype=np.float64)

    berhasil, rotasi, _ = cv2.solvePnP(
        titik_3d, titik_2d, kamera, np.zeros((4, 1)),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not berhasil:
        return 0.0

    matriks_rotasi, _ = cv2.Rodrigues(rotasi)

    # Rotasi mengelilingi sumbu X (mengangguk) = PITCH.
    # Rumus lama arctan2(-R[2,0], ...) adalah YAW (menoleh), bukan pitch.
    pitch = np.degrees(np.arctan2(matriks_rotasi[2, 1], matriks_rotasi[2, 2]))

    # Jaga agar nilai tetap di rentang -90..90 derajat
    if pitch > 90:
        pitch -= 180
    elif pitch < -90:
        pitch += 180
    return float(pitch)


def hitung_durasi(aktif, mulai, sekarang, batas=5):
    """[HITUNG] Lama kondisi aktif berturut-turut (maks `batas` detik).

    Mengembalikan (durasi, waktu_mulai_baru).
    """
    if aktif:
        mulai = sekarang if mulai is None else mulai
        return min(sekarang - mulai, batas), mulai
    return 0, None


# 4. THREAD DETEKSI
class DetectorThread(QThread):
    """[THREAD] Membaca kamera, mendeteksi landmark, dan menghitung skor kantuk."""

    frame_ready = Signal(QImage)
    metrics_ready = Signal(dict)
    state_message = Signal(str)
    alarm_signal = Signal()

    def __init__(self, settings):
        super().__init__()
        self.running = True

        # Kalibrasi KEMIRINGAN KEPALA
        self.pitch_normal = None
        self.head_down_sign = 1
        self.calibrate_requested = False
        self.auto_calibrate_requested = False
        self.calibration_samples = []
        self.flip_requested = False

        # Pengaturan dari pengguna
        self.show_landmarks = settings.get("show_landmarks", True)
        self.sound_enabled = settings.get("alarm_enabled", True)
        self.ear_threshold = float(settings.get("ear_threshold", 0.21))
        self.mar_threshold = float(settings.get("mar_threshold", 0.55))
        self.head_threshold = float(settings.get("head_threshold", 15))

    # --- [KONTROL] Permintaan dari UI ---
    def request_calibration(self):
        self.calibrate_requested = True

    def request_auto_calibration(self):
        self.calibration_samples = []
        self.auto_calibrate_requested = True

    def flip_direction(self):
        self.flip_requested = True

    def stop(self):
        self.running = False
        self.wait(3000)

    # --- [PROSES] Langkah-langkah di dalam loop ---
    def _proses_kalibrasi(self, pitch):
        """[KALIBRASI] Tangani kalibrasi manual, otomatis, dan pembalikan arah."""
        if self.calibrate_requested:
            self.pitch_normal = pitch
            self.calibrate_requested = False
            self.state_message.emit("Kalibrasi manual posisi Kemiringan Kepala berhasil.")

        if self.auto_calibrate_requested:
            self.calibration_samples.append(pitch)
            self.state_message.emit(
                f"Kalibrasi otomatis: {len(self.calibration_samples)}/30 sampel")
            if len(self.calibration_samples) >= 30:
                self.pitch_normal = float(np.median(self.calibration_samples))
                self.auto_calibrate_requested = False
                self.calibration_samples = []
                self.state_message.emit("Kalibrasi otomatis selesai. Acuan Kemiringan Kepala tersimpan.")

        if self.flip_requested:
            self.head_down_sign *= -1
            self.flip_requested = False
            self.state_message.emit("Arah Deteksi Kemiringan Kepala Dibalik.")

    def _bunyikan_alarm(self):
        """[ALARM] Kirim sinyal dan bunyi beep (Windows)."""
        if not self.sound_enabled:
            return
        self.alarm_signal.emit()
        try:
            import winsound
            winsound.Beep(1200, 250)
        except Exception:
            pass

    # --- [LOOP UTAMA] ---
    def run(self):
        # [CEK] Dependensi dan model
        try:
            if cv2 is None:
                raise ImportError("opencv (cv2) tidak terpasang")
            import mediapipe as mp
            # Import eksplisit agar tidak terkena error lazy import (mp.tasks)
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python import vision as Vision
        except Exception as e:
            self.state_message.emit(f"Dependensi kamera tidak siap: {e}")
            return

        if MODEL_PATH is None or not MODEL_PATH.exists():
            self.state_message.emit("Model face_landmarker.task tidak ditemukan di folder aplikasi.")
            return

        # [KAMERA] Buka kamera
        # Coba DirectShow dulu (lebih stabil di Windows), lalu cadangan default
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            camera = cv2.VideoCapture(0)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not camera.isOpened():
            self.state_message.emit("Kamera tidak dapat dibuka. Periksa kamera dan izin Windows.")
            return

        # [MODEL] Opsi MediaPipe Face Landmarker
        options = Vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=Vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # [STATE] Penanda waktu mulai tiap kondisi
        mulai_mata = mulai_menguap = mulai_kepala = None
        waktu_alarm = 0

        try:
            with Vision.FaceLandmarker.create_from_options(options) as landmarker:
                while self.running:
                    ok, frame = camera.read()
                    if not ok:
                        self.state_message.emit("Gagal membaca frame kamera.")
                        break

                    # [FRAME] Cermin, ubah ke RGB, deteksi wajah
                    frame = cv2.flip(frame, 1)
                    tinggi, lebar = frame.shape[:2]
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    timestamp = time.monotonic_ns() // 1_000_000
                    result = landmarker.detect_for_video(mp_image, timestamp)
                    now = time.monotonic()

                    data = {
                        "face": False, "ear": 0, "mar": 0, "pitch": 0,
                        "d_mata": 0, "d_menguap": 0, "d_kepala": 0,
                        "score": 0, "status": "WAJAH TIDAK TERDETEKSI",
                    }

                    if result.face_landmarks:
                        # [LANDMARK] Konversi ke koordinat piksel
                        lm = result.face_landmarks[0]
                        points = [(int(p.x * lebar), int(p.y * tinggi)) for p in lm]

                        # [METRIK] EAR, MAR, pitch
                        left = [points[i] for i in [33, 160, 158, 133, 153, 144]]
                        right = [points[i] for i in [362, 385, 387, 263, 373, 380]]
                        ear = (hitung_ear(left) + hitung_ear(right)) / 2
                        mar = hitung_mar(points)
                        pitch = hitung_sudut_kepala(points, lebar, tinggi)

                        # [KALIBRASI OTOMATIS] Jalankan sekali saat wajah pertama terdeteksi,
                        # supaya sensor kemiringan kepala tidak diam di 0 sebelum dikalibrasi.
                        if self.pitch_normal is None and not self.auto_calibrate_requested:
                            self.request_auto_calibration()

                        self._proses_kalibrasi(pitch)

                        # [TUNDUK] Sudut KEMIRINGAN KEPALA menunduk relatif terhadap posisi normal
                        if self.pitch_normal is None:
                            sudut_tunduk = 0
                        else:
                            sudut_tunduk = max(0, (pitch - self.pitch_normal) * self.head_down_sign)

                        # [KONDISI] Apakah ambang terlampaui
                        eye_active = ear < self.ear_threshold
                        yawn_active = mar > self.mar_threshold
                        head_active = sudut_tunduk > self.head_threshold

                        # [DURASI] Lama tiap kondisi aktif
                        d_eye, mulai_mata = hitung_durasi(eye_active, mulai_mata, now)
                        d_yawn, mulai_menguap = hitung_durasi(yawn_active, mulai_menguap, now)
                        d_head, mulai_kepala = hitung_durasi(head_active, mulai_kepala, now)

                        # [FUZZY] Skor dan status kantuk
                        score = hitung_kantuk(
                            d_eye,
                            d_yawn,
                            d_head,
                            ear,
                            mar,
                            sudut_tunduk
                        )
                        status = status_kantuk(score)

                        # [GAMBAR] Titik landmark mata dan mulut
                        if self.show_landmarks:
                            for i in [33, 133, 362, 263, 13, 14]:
                                cv2.circle(frame, points[i], 3, (0, 255, 0), -1)

                        # [ALARM] Bunyi jika skor tinggi (jeda minimal 3 detik)
                        if score >= 65 and now - waktu_alarm >= 3:
                            self._bunyikan_alarm()
                            waktu_alarm = now

                        data = {
                            "face": True, "ear": round(ear, 3), "mar": round(mar, 3),
                            "pitch": round(sudut_tunduk, 1), "d_mata": round(d_eye, 2),
                            "d_menguap": round(d_yawn, 2), "d_kepala": round(d_head, 2),
                            "score": score, "status": status,
                        }
                    else:
                        # [RESET] Wajah hilang, hentikan penghitung durasi
                        mulai_mata = mulai_menguap = mulai_kepala = None

                    # [OVERLAY] Teks status pada frame
                    if data["status"] == "KANTUK TINGGI":
                        color = (0, 0, 255)
                    elif data["status"] == "WASPADA":
                        color = (0, 200, 255)
                    else:
                        color = (0, 255, 0)
                    cv2.putText(frame, f'{data["status"]}  |  Skor: {data["score"]:.1f}',
                                (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

                    # [KIRIM] Frame dan metrik ke UI
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    h, w, ch = rgb_frame.shape
                    qimg = QImage(rgb_frame.data, w, h, ch * w, QImage.Format_RGB888).copy()
                    self.frame_ready.emit(qimg)
                    self.metrics_ready.emit(data)
                    self.msleep(20)

        except Exception as e:
            self.state_message.emit(f"Kesalahan deteksi: {e}")
        finally:
            camera.release()
            self.state_message.emit("Kamera dihentikan.")


# 5. HALAMAN UI
class Page(QWidget):
    """[DESAIN] Kerangka halaman: judul besar + subjudul opsional."""

    def __init__(self, title, subtitle=""):
        super().__init__()
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(26, 22, 26, 24)
        self.layout.setSpacing(16)

        heading = QLabel(title)
        heading.setObjectName("pageTitle")
        self.layout.addWidget(heading)

        if subtitle:
            sub = QLabel(subtitle)
            sub.setObjectName("muted")
            self.layout.addWidget(sub)


class MainWindow(QMainWindow):
    """[WINDOW] Jendela utama: sidebar navigasi + halaman bertumpuk."""

    NAV_ITEMS = [
        ("Dashboard", "⌂"),
        ("Monitoring", "◉"),
        ("Kalibrasi", "◎"),
        ("Batas Nilai", "▥"),
        ("Pengaturan", "⚙"),
        ("Riwayat", "◷"),
        ("Laporan", "▤"),
        ("Bantuan", "?"),
    ]

    # ---------- Inisialisasi ----------
    def __init__(self):
        super().__init__()
        init_db()

        # [ICON] Mengganti ikon jendela aplikasi
        if ICON_PATH:
            self.setWindowIcon(QIcon(str(ICON_PATH)))
        self.setWindowTitle("Don't Sleep — Deteksi Kantuk Pengemudi")
        self.resize(1280, 800)
        self.setMinimumSize(950, 650)

        # [STATE] Data sesi
        self.detector = None
        self.settings_data = self.load_settings()
        self.session_started = None
        self.scores = []
        self.counts = {"NORMAL": 0, "WASPADA": 0, "KANTUK TINGGI": 0}

        # [LAYOUT] Sidebar kiri + konten kanan
        root = QWidget()
        row = QHBoxLayout(root)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)

        self.stack = QStackedWidget()
        row.addWidget(self.build_sidebar())

        self.pages = {
            "Dashboard": self.dashboard(),
            "Monitoring": self.monitoring(),
            "Kalibrasi": self.calibration(),
            "Batas Nilai": self.batas_nilai(),
            "Pengaturan": self.settings(),
            "Riwayat": self.history(),
            "Laporan": self.reports(),
            "Bantuan": self.help_page(),
        }
        for page in self.pages.values():
            self.stack.addWidget(page)

        row.addWidget(self.stack, 1)
        self.setCentralWidget(root)
        self.go("Dashboard")

    def build_sidebar(self):
        """[DESAIN] Sidebar: logo, tagline, tombol navigasi."""
        side = QFrame()
        side.setObjectName("sidebar")
        side.setFixedWidth(220)
        layout = QVBoxLayout(side)
        layout.setContentsMargins(17, 22, 17, 18)

        brand = QLabel("◉  DON'T SLEEP")
        brand.setObjectName("brand")
        layout.addWidget(brand)

        tag = QLabel("DETECT EARLY, STAY ALERT")
        tag.setObjectName("tagline")
        layout.addWidget(tag)
        layout.addSpacing(24)

        for name, icon in self.NAV_ITEMS:
            btn = QPushButton(f"{icon}   {name}")
            btn.setObjectName("navButton")
            btn.clicked.connect(lambda _, n=name: self.go(n))
            layout.addWidget(btn)

        layout.addStretch()
        layout.addWidget(QLabel("DESKTOP • FUZZY MAMDANI"))
        return side

    def go(self, name):
        """[NAVIGASI] Pindah ke halaman bernama `name`."""
        self.stack.setCurrentWidget(self.pages[name])

    def card(self, title, value, detail):
        """[DESAIN] Kartu ringkas: judul, nilai besar, keterangan."""
        frame = QFrame()
        frame.setObjectName("card")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(16, 14, 16, 14)

        t = QLabel(title)
        t.setObjectName("muted")
        v = QLabel(value)
        v.setObjectName("metric")
        d = QLabel(detail)
        d.setObjectName("muted")

        layout.addWidget(t)
        layout.addWidget(v)
        layout.addWidget(d)
        return frame

    # ---------- Halaman: Dashboard ----------
    def dashboard(self):
        """[HALAMAN] Dashboard: ringkasan sistem + tombol ke Monitoring."""
        page = Page("Dashboard", "Ringkasan sistem deteksi kantuk.")

        cards = QHBoxLayout()
        cards.addWidget(self.card("STATUS SISTEM", "Siap", "Menunggu kamera"))
        cards.addWidget(self.card("SESI HARI INI", "0", "Sesi tersimpan"))
        cards.addWidget(self.card("METODE", "Mamdani", "6 input • 1 output"))
        page.layout.addLayout(cards)

        box = QFrame()
        box.setObjectName("card")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(20, 18, 20, 18)

        title = QLabel("Mulai pemantauan")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)
        layout.addWidget(QLabel(
            "Sistem menganalisis durasi mata, menguap, Kemiringan Kepala menunduk, "
            "serta nilai EAR, MAR, dan Head Pitch menggunakan fuzzy Mamdani."))

        btn = QPushButton("Buka Monitoring  →")
        btn.setObjectName("primaryButton")
        btn.clicked.connect(lambda: self.go("Monitoring"))
        layout.addWidget(btn)
        page.layout.addWidget(box)

        notice = QLabel("Model face_landmarker.task dapat diletakkan di folder utama, models/, atau assets/.")
        notice.setObjectName("notice")
        page.layout.addWidget(notice)
        page.layout.addStretch()
        return page

    # ---------- Halaman: Monitoring ----------
    def monitoring(self):
        """[HALAMAN] Monitoring: kamera langsung + panel hasil deteksi."""
        page = Page("Monitoring", "Kamera embedded dan hasil deteksi langsung.")
        row = QHBoxLayout()

        # --- [DESAIN] Kartu kamera ---
        cam = QFrame()
        cam.setObjectName("card")
        cam_layout = QVBoxLayout(cam)
        cam_layout.setContentsMargins(14, 14, 14, 14)

        head = QHBoxLayout()
        title = QLabel("LIVE CAMERA")
        title.setObjectName("sectionTitle")
        self.cam_state = QLabel("● NONAKTIF")
        self.cam_state.setObjectName("muted")
        head.addWidget(title)
        head.addStretch()
        head.addWidget(self.cam_state)
        cam_layout.addLayout(head)

        self.video = QLabel("Kamera belum dimulai")
        self.video.setObjectName("cameraView")
        self.video.setAlignment(Qt.AlignCenter)
        self.video.setMinimumSize(420, 320)
        self.video.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        cam_layout.addWidget(self.video, 1)

        controls = QHBoxLayout()
        start = QPushButton("Mulai Monitoring")
        start.setObjectName("primaryButton")
        start.clicked.connect(self.start_monitoring)
        stop = QPushButton("Hentikan")
        stop.setObjectName("secondaryButton")
        stop.clicked.connect(self.stop_monitoring)
        controls.addWidget(start)
        controls.addWidget(stop)
        cam_layout.addLayout(controls)

        # --- [DESAIN] Panel hasil deteksi ---
        panel = QFrame()
        panel.setObjectName("card")
        panel.setMinimumWidth(240)
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(16, 15, 16, 15)

        panel_title = QLabel("HASIL DETEKSI")
        panel_title.setObjectName("sectionTitle")
        panel_layout.addWidget(panel_title)

        self.status = QLabel("BELUM AKTIF")
        self.status.setObjectName("statusNeutral")
        self.status.setAlignment(Qt.AlignCenter)
        panel_layout.addWidget(self.status)

        self.score = QLabel("Skor: —")
        self.score.setObjectName("metric")
        panel_layout.addWidget(self.score)

        self.metric_labels = {}
        for key, label in [
            ("ear", "Bukaan Mata (EAR)"), ("mar", "Bukaan Mulut (MAR)"), ("pitch", "Kemiringan Kepala"),
            ("d_mata", "Durasi mata"), ("d_menguap", "Durasi menguap"),
            ("d_kepala", "Durasi Kemiringan Kepala"),
        ]:
            box = QFrame()
            box.setObjectName("softPanel")
            box_layout = QVBoxLayout(box)
            box_layout.setContentsMargins(10, 7, 10, 7)
            name = QLabel(label)
            name.setObjectName("muted")
            value = QLabel("—")
            value.setObjectName("bodyStrong")
            box_layout.addWidget(name)
            box_layout.addWidget(value)
            panel_layout.addWidget(box)
            self.metric_labels[key] = value
        panel_layout.addStretch()

        row.addWidget(cam, 3)
        row.addWidget(panel, 1)
        page.layout.addLayout(row, 1)
        return page

    # ---------- Halaman: Batas Nilai ----------
    def batas_nilai(self):
        """Menampilkan rentang nilai dan himpunan fuzzy."""

        page = Page(
            "Batas Nilai",
            "Rentang nilai dan himpunan fuzzy pada sistem deteksi kantuk."
        )

        # AREA SCROLL HALAMAN
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 10)
        content_layout.setSpacing(16)

        # KARTU UTAMA
        box = QFrame()
        box.setObjectName("card")

        layout = QVBoxLayout(box)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(14)

        title = QLabel("TABEL RENTANG NILAI FUZZY")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        # DATA FUZZY
        data = [
            # EAR
            ("Durasi Bukaan Mata", "Tertutup",
             "[0.00, 0.00, 0.15, 0.21]", "Mata tertutup"),
            ("Durasi Bukaan Mata", "Setengah Terbuka",
             "[0.15, 0.23, 0.31]", "Mata setengah terbuka"),
            ("Durasi Bukaan Mata", "Terbuka",
             "[0.25, 0.32, 0.50, 0.50]", "Mata terbuka"),

            # MAR
            ("Durasi Bukaan Mulut", "Tidak Menguap",
             "[0.00, 0.00, 0.20, 0.35]", "Mulut normal"),
            ("Durasi Bukaan Mulut", "Sedang",
             "[0.20, 0.45, 0.70]", "Mulut mulai terbuka"),
            ("Durasi Bukaan Mulut", "Menguap Lebar",
             "[0.55, 0.70, 1.20, 1.20]", "Mulut terbuka lebar"),

            # HEAD PITCH
            ("Kemiringan Kepala", "Tegak",
             "[0, 0, 5, 12]", "Posisi Kemiringan Kepala normal"),
            ("Kemiringan Kepala", "Sedikit Menunduk",
             "[8, 17, 26]", "Kemiringan Kepala sedikit menunduk"),
            ("Kemiringan Kepala", "Menunduk",
             "[20, 30, 60, 60]", "Kemiringan Kepala menunduk"),

            # DURASI MATA
            ("Durasi Mata", "Singkat",
             "[0, 0, 1.2]", "Durasi singkat"),
            ("Durasi Mata", "Sedang",
             "[0.5, 2, 3.5]", "Durasi sedang"),
            ("Durasi Mata", "Lama",
             "[2.5, 5, 5]", "Durasi lama"),

            # DURASI MENGUAP
            ("Durasi Menguap", "Singkat",
             "[0, 0, 1.2]", "Durasi singkat"),
            ("Durasi Menguap", "Sedang",
             "[0.5, 2, 3.5]", "Durasi sedang"),
            ("Durasi Menguap", "Lama",
             "[2.5, 5, 5]", "Durasi lama"),

            # DURASI KEMIRINGAN KEPALA
            ("Durasi Kemiringan Kepala", "Singkat",
             "[0, 0, 1.2]", "Durasi singkat"),
            ("Durasi Kemiringan Kepala", "Sedang",
             "[0.5, 2, 3.5]", "Durasi sedang"),
            ("Durasi Kemiringan Kepala", "Lama",
             "[2.5, 5, 5]", "Durasi lama"),

            # OUTPUT
            ("Skor Kantuk", "Rendah",
             "[0, 0, 40]", "Tingkat kantuk rendah"),
            ("Skor Kantuk", "Sedang",
             "[25, 50, 75]", "Tingkat kantuk sedang"),
            ("Skor Kantuk", "Tinggi",
             "[60, 100, 100]", "Tingkat kantuk tinggi"),
        ]

        # TABEL
        table = QTableWidget(len(data), 4)

        table.setHorizontalHeaderLabels([
            "Variabel",
            "Himpunan Fuzzy",
            "Parameter Keanggotaan",
            "Keterangan"
        ])

        table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )
        table.setAlternatingRowColors(True)
        table.verticalHeader().setVisible(False)

        # Mengatur tinggi baris
        table.verticalHeader().setDefaultSectionSize(34)

        # Mengatur lebar kolom
        header = table.horizontalHeader()

        header.setSectionResizeMode(
            0, QHeaderView.ResizeMode.Fixed
        )
        header.setSectionResizeMode(
            1, QHeaderView.ResizeMode.Fixed
        )
        header.setSectionResizeMode(
            2, QHeaderView.ResizeMode.Fixed
        )
        header.setSectionResizeMode(
            3, QHeaderView.ResizeMode.Stretch
        )

        table.setColumnWidth(0, 130)
        table.setColumnWidth(1, 175)
        table.setColumnWidth(2, 270)

        # Mengisi tabel
        for row, values in enumerate(data):
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                table.setItem(row, col, item)

        table.setMinimumHeight(430)
        table.setMaximumHeight(460)

        table.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed
        )

        layout.addWidget(table)

        # AMBANG DETEKSI UTAMA
        threshold_title = QLabel("AMBANG DETEKSI UTAMA")
        threshold_title.setObjectName("sectionTitle")
        layout.addWidget(threshold_title)

        threshold = QLabel(
            "Durasi Bukaan Mata       : 0.21 (mata tertutup jika di bawah ambang)\n"
            "Durasi Bukaan Mulut      : 0.55 (indikasi menguap jika di atas ambang)\n"
            "Kemiringan Kepala         : 15° (indikasi menunduk jika di atas ambang)\n\n"
            "Output Fuzzy   : 0–100\n"
            "NORMAL         : Skor < 35\n"
            "WASPADA        : Skor 35 sampai < 65\n"
            "KANTUK TINGGI  : Skor ≥ 65"
        )

        threshold.setObjectName("notice")
        threshold.setWordWrap(True)
        threshold.setAlignment(
            Qt.AlignmentFlag.AlignLeft |
            Qt.AlignmentFlag.AlignVCenter
        )
        layout.addWidget(threshold)

        # CATATAN
        note = QLabel(
            "Catatan: Parameter merupakan nilai fungsi keanggotaan fuzzy. "
            "Rentang antarhimpunan dapat saling tumpang tindih karena "
            "menggunakan metode Fuzzy Mamdani."
        )

        note.setObjectName("muted")
        note.setWordWrap(True)
        layout.addWidget(note)

        # MEMASUKKAN KARTU KE AREA SCROLL
        content_layout.addWidget(box)
        content_layout.addStretch()

        scroll.setWidget(content)
        page.layout.addWidget(scroll, 1)

        return page

    # ---------- Halaman: Kalibrasi ----------
    def calibration(self):
        """[HALAMAN] Kalibrasi: otomatis, manual, dan balik arah Kemiringan Kepala."""
        page = Page("Kalibrasi", "Atur acuan posisi Kemiringan Kepala saat kondisi normal.")
        box = QFrame()
        box.setObjectName("card")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(20, 18, 20, 18)

        # --- Kalibrasi otomatis ---
        title = QLabel("KALIBRASI OTOMATIS")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)
        layout.addWidget(QLabel(
            "Duduk tegak, pandang kamera, dan pertahankan posisi normal. "
            "Sistem akan mengambil 30 sampel pitch lalu menggunakan nilai median sebagai acuan."))

        self.cal_progress = QProgressBar()
        self.cal_progress.setRange(0, 30)
        self.cal_progress.setValue(0)
        layout.addWidget(self.cal_progress)

        auto = QPushButton("Mulai kalibrasi otomatis (30 sampel)")
        auto.setObjectName("primaryButton")
        auto.clicked.connect(self.auto_calibrate)
        layout.addWidget(auto)
        layout.addSpacing(15)

        # --- Kalibrasi manual ---
        title2 = QLabel("KALIBRASI MANUAL")
        title2.setObjectName("sectionTitle")
        layout.addWidget(title2)
        layout.addWidget(QLabel(
            "Jika ingin langsung menetapkan posisi Kemiringan Kepala saat ini sebagai posisi normal, "
            "gunakan tombol berikut. Kamera harus sedang aktif."))

        manual = QPushButton("Tetapkan posisi saat ini sebagai normal")
        manual.setObjectName("secondaryButton")
        manual.clicked.connect(self.calibrate_head)
        layout.addWidget(manual)

        flip = QPushButton("Balik arah deteksi Kemiringan Kepala")
        flip.setObjectName("secondaryButton")
        flip.clicked.connect(self.flip_head)
        layout.addWidget(flip)

        self.cal_status = QLabel("Status kalibrasi: belum dilakukan")
        self.cal_status.setObjectName("muted")
        layout.addWidget(self.cal_status)

        page.layout.addWidget(box)
        page.layout.addStretch()
        return page

    # ---------- Halaman: Pengaturan ----------
    def make_spinbox(self, minimum, maximum, step, decimals, value):
        """[DESAIN] Buat QDoubleSpinBox dengan rentang dan nilai awal."""
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        spin.setValue(value)
        return spin

    def settings(self):
        """[HALAMAN] Pengaturan: ambang deteksi, alarm, tampilan landmark."""
        page = Page("Pengaturan", "Atur ambang deteksi dan perilaku alarm.")
        box = QFrame()
        box.setObjectName("card")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(20, 18, 20, 18)

        title = QLabel("AMBANG DETEKSI")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        s = self.settings_data
        self.ear_input = self.make_spinbox(0.05, 0.60, 0.01, 2, s["ear_threshold"])
        self.mar_input = self.make_spinbox(0.10, 1.50, 0.01, 2, s["mar_threshold"])
        self.head_input = self.make_spinbox(1, 60, 1, 0, s["head_threshold"])

        for label, widget in [
            ("Durasi Bukaan Mata", self.ear_input),
            ("Durasi Bukaan Mulut", self.mar_input),
            ("Kemiringan Kepala (derajat)", self.head_input),
        ]:
            layout.addWidget(QLabel(label))
            layout.addWidget(widget)

        self.alarm_check = QCheckBox("Aktifkan alarm otomatis saat skor ≥ 65")
        self.alarm_check.setChecked(s["alarm_enabled"])
        layout.addWidget(self.alarm_check)

        self.landmark_check = QCheckBox("Tampilkan titik landmark wajah")
        self.landmark_check.setChecked(s["show_landmarks"])
        layout.addWidget(self.landmark_check)

        save = QPushButton("Simpan pengaturan")
        save.setObjectName("primaryButton")
        save.clicked.connect(self.save_settings)
        layout.addWidget(save)

        note = QLabel("Perubahan ambang berlaku untuk sesi monitoring berikutnya. "
                      "Nilai awal mengikuti program sumber: EAR 0.21, MAR 0.55, Kemiringan Kepala 15°.")
        note.setObjectName("notice")

        page.layout.addWidget(box)
        page.layout.addWidget(note)
        page.layout.addStretch()
        return page

    # ---------- Halaman: Riwayat ----------
    def history(self):
        """[HALAMAN] Riwayat: tabel sesi + tombol muat ulang dan ekspor CSV."""
        page = Page("Riwayat", "Sesi monitoring yang sudah disimpan.")

        bar = QHBoxLayout()
        bar.addStretch()
        refresh = QPushButton("Muat ulang")
        refresh.setObjectName("secondaryButton")
        refresh.clicked.connect(self.load_history)
        export = QPushButton("Ekspor CSV")
        export.setObjectName("primaryButton")
        export.clicked.connect(self.export_csv)
        bar.addWidget(refresh)
        bar.addWidget(export)
        page.layout.addLayout(bar)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["ID", "Mulai", "Selesai", "Durasi", "Skor rata-rata", "Waspada", "Kantuk tinggi"])
        self.table.horizontalHeader().setStretchLastSection(True)
        page.layout.addWidget(self.table)

        self.load_history()
        return page

    # ---------- Halaman: Laporan ----------
    def reports(self):
        """[HALAMAN] Laporan: rekap persentase status + ekspor PDF."""
        page = Page("Laporan", "Ringkasan distribusi status dari sesi yang tersimpan.")
        box = QFrame()
        box.setObjectName("card")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(20, 18, 20, 18)

        title = QLabel("REKAP STATUS DETEKSI")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        self.report_summary = QLabel("Muat data untuk melihat rekap status.")
        layout.addWidget(self.report_summary)

        # [DESAIN] Bar persentase per status
        self.report_bars = {}
        for key, label, color in [
            ("normal", "Normal", GREEN),
            ("alert", "Waspada", YELLOW),
            ("high", "Kantuk Tinggi", RED),
        ]:
            row = QHBoxLayout()
            name = QLabel(label)
            name.setMinimumWidth(115)
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setFormat("%p%")
            bar.setStyleSheet(f"QProgressBar::chunk{{background:{color};border-radius:5px;}}")
            row.addWidget(name)
            row.addWidget(bar)
            layout.addLayout(row)
            self.report_bars[key] = bar

        refresh = QPushButton("Perbarui rekap")
        refresh.setObjectName("secondaryButton")
        refresh.clicked.connect(self.update_report)
        pdf = QPushButton("Ekspor laporan PDF")
        pdf.setObjectName("primaryButton")
        pdf.clicked.connect(self.export_pdf)

        buttons = QHBoxLayout()
        buttons.addWidget(refresh)
        buttons.addWidget(pdf)
        layout.addLayout(buttons)

        page.layout.addWidget(box)
        page.layout.addStretch()
        self.update_report()
        return page

    def update_report(self):
        """[LAPORAN] Hitung ulang rekap dari database dan perbarui bar."""
        con = sqlite3.connect(DB_PATH)
        row = con.execute(
            "SELECT COALESCE(SUM(normal_count),0), COALESCE(SUM(alert_count),0), "
            "COALESCE(SUM(drowsy_count),0), COUNT(*) FROM sessions").fetchone()
        con.close()

        normal, alert, high, total_sessions = row
        total = normal + alert + high
        self.report_summary.setText(
            f"Total sesi tersimpan: {total_sessions}  •  Total sampel berwajah: {total}")

        for key, value in [("normal", normal), ("alert", alert), ("high", high)]:
            self.report_bars[key].setValue(round(value * 100 / total) if total else 0)

    # ---------- Halaman: Bantuan ----------
    def help_page(self):
        """[HALAMAN] Bantuan: kartu panduan penggunaan."""
        page = Page("Bantuan", "Panduan penggunaan Don't Sleep.")
        topics = [
            ("Persiapan", "Letakkan face_landmarker.task di folder utama, models/, atau assets/. "
                          "Program akan mencarinya otomatis. Pastikan kamera dan pencahayaan memadai."),
            ("Monitoring", "Klik Mulai Monitoring. Sistem akan mendeteksi landmark wajah dan "
                           "menghitung EAR, MAR, serta pitch Kemiringan Kepala."),
            ("Kalibrasi", "Tekan Kalibrasi posisi Kemiringan Kepala normal saat wajah menghadap kamera dalam "
                          "posisi normal. Gunakan balik arah jika arah tunduk tidak terbaca benar."),
            ("Status", "NORMAL: skor < 35. WASPADA: skor 35 hingga < 65. "
                       "KANTUK TINGGI: skor ≥ 65 dan memicu alarm otomatis."),
            ("Riwayat", "Sesi disimpan ke SQLite saat tombol Hentikan ditekan dan dapat "
                        "diekspor sebagai CSV."),
        ]
        for title, body in topics:
            frame = QFrame()
            frame.setObjectName("card")
            layout = QVBoxLayout(frame)
            layout.setContentsMargins(16, 12, 16, 12)
            label = QLabel(title)
            label.setObjectName("sectionTitle")
            layout.addWidget(label)
            layout.addWidget(QLabel(body))
            page.layout.addWidget(frame)
        page.layout.addStretch()
        return page

    # ---------- Pengaturan: baca/simpan ----------
    def load_settings(self):
        """[SETTINGS] Baca settings.json, pakai default jika gagal."""
        settings = dict(DEFAULT_SETTINGS)
        try:
            if SETTINGS_PATH.exists():
                settings.update(json.loads(SETTINGS_PATH.read_text(encoding="utf-8")))
        except Exception:
            pass
        return settings

    def save_settings(self):
        """[SETTINGS] Simpan nilai form ke settings.json."""
        self.settings_data = {
            "ear_threshold": self.ear_input.value(),
            "mar_threshold": self.mar_input.value(),
            "head_threshold": self.head_input.value(),
            "alarm_enabled": self.alarm_check.isChecked(),
            "show_landmarks": self.landmark_check.isChecked(),
        }
        SETTINGS_PATH.write_text(json.dumps(self.settings_data, indent=4), encoding="utf-8")
        QMessageBox.information(
            self, "Pengaturan",
            "Pengaturan berhasil disimpan dan akan digunakan pada sesi berikutnya.")

    # ---------- Aksi: Kalibrasi ----------
    def _detector_aktif(self):
        """[CEK] True jika thread deteksi sedang berjalan."""
        return self.detector is not None and self.detector.isRunning()

    def auto_calibrate(self):
        """[KALIBRASI] Mulai kalibrasi otomatis (butuh monitoring aktif)."""
        if self._detector_aktif():
            self.cal_progress.setValue(0)
            self.detector.request_auto_calibration()
            self.cal_status.setText("Kalibrasi otomatis sedang berjalan...")
        else:
            QMessageBox.information(
                self, "Kalibrasi",
                "Mulai monitoring terlebih dahulu agar kamera dapat mengambil sampel.")

    def calibrate_head(self):
        """[KALIBRASI] Tetapkan posisi Kemiringan Kepala saat ini sebagai normal."""
        if self._detector_aktif():
            self.detector.request_calibration()
        else:
            QMessageBox.information(self, "Kalibrasi", "Mulai monitoring terlebih dahulu.")

    def flip_head(self):
        """[KALIBRASI] Balik arah deteksi Kemiringan Kepala menunduk."""
        if self._detector_aktif():
            self.detector.flip_direction()
        else:
            QMessageBox.information(self, "Kalibrasi", "Mulai monitoring terlebih dahulu.")

    # ---------- Aksi: Monitoring ----------
    def start_monitoring(self):
        """[MONITORING] Reset data sesi dan jalankan thread deteksi."""
        if self._detector_aktif():
            return
        self.scores = []
        self.counts = {"NORMAL": 0, "WASPADA": 0, "KANTUK TINGGI": 0}
        self.session_started = datetime.now()

        self.detector = DetectorThread(self.settings_data)
        self.detector.frame_ready.connect(self.show_frame)
        self.detector.metrics_ready.connect(self.update_metrics)
        self.detector.state_message.connect(self.show_message)
        self.detector.start()
        self.cam_state.setText("● STARTING")

    def stop_monitoring(self):
        """[MONITORING] Hentikan thread, simpan sesi, bersihkan tampilan kamera."""
        if self._detector_aktif():
            self.detector.stop()
            self.save_session()
        self.cam_state.setText("● NONAKTIF")
        self.video.setText("Kamera dihentikan")
        self.video.setPixmap(QPixmap())

    def show_frame(self, img):
        """[TAMPIL] Tampilkan frame kamera pada label video."""
        self.video.setPixmap(
            QPixmap.fromImage(img).scaled(
                self.video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.cam_state.setText("● AKTIF")

    def update_metrics(self, d):
        """[TAMPIL] Perbarui skor, status, dan metrik; kumpulkan data sesi."""
        self.score.setText(f'Skor: {d["score"]:.2f}')
        status = d["status"]
        self.status.setText(status)

        if status == "NORMAL":
            color = GREEN
        elif status == "WASPADA":
            color = YELLOW
        else:
            color = RED
        self.status.setStyleSheet(
            f"background:{color};color:white;padding:11px;border-radius:8px;font-weight:800;")

        for key, label in self.metric_labels.items():
            val = d.get(key, "—")
            suffix = " s" if key.startswith("d_") else "°" if key == "pitch" else ""
            label.setText(f"{val}{suffix}" if d["face"] else "—")

        if d["face"]:
            self.scores.append(d["score"])
            self.counts[status] = self.counts.get(status, 0) + 1

    def show_message(self, msg):
        """[PESAN] Arahkan pesan dari thread ke label, status bar, atau dialog."""
        if hasattr(self, "cal_status"):
            if "Kalibrasi otomatis:" in msg:
                try:
                    self.cal_progress.setValue(int(msg.split(":")[1].split("/")[0].strip()))
                except Exception:
                    pass
            if "Kalibrasi" in msg:
                self.cal_status.setText(msg)

        if "Kamera dihentikan" in msg:
            self.cam_state.setText("● NONAKTIF")
        elif "berhasil" in msg or "dibalik" in msg:
            self.statusBar().showMessage(msg, 4000)
        elif any(k in msg for k in ("Dependensi", "tidak ditemukan", "tidak dapat dibuka",
                                    "Kesalahan deteksi", "Gagal membaca")):
            QMessageBox.warning(self, "Monitoring", msg)
            self.cam_state.setText("● ERROR")
        else:
            self.statusBar().showMessage(msg, 5000)

    # ---------- Aksi: Database & Ekspor ----------
    def save_session(self):
        """[DB] Simpan ringkasan sesi ke SQLite lalu segarkan riwayat dan laporan."""
        if not self.session_started:
            return
        ended = datetime.now()
        duration = str(ended - self.session_started).split(".")[0]
        avg = round(sum(self.scores) / len(self.scores), 2) if self.scores else 0

        con = sqlite3.connect(DB_PATH)
        con.execute(
            "INSERT INTO sessions(started_at,ended_at,duration,avg_score,"
            "normal_count,alert_count,drowsy_count) VALUES(?,?,?,?,?,?,?)",
            (self.session_started.strftime("%Y-%m-%d %H:%M:%S"),
             ended.strftime("%Y-%m-%d %H:%M:%S"),
             duration, avg,
             self.counts["NORMAL"], self.counts["WASPADA"], self.counts["KANTUK TINGGI"]))
        con.commit()
        con.close()
        self.session_started = None

        if hasattr(self, "table"):
            self.load_history()
        if hasattr(self, "report_summary"):
            self.update_report()

    def load_history(self):
        """[DB] Isi tabel riwayat dari database."""
        if not hasattr(self, "table"):
            return
        con = sqlite3.connect(DB_PATH)
        rows = con.execute(
            "SELECT id,started_at,ended_at,duration,avg_score,alert_count,drowsy_count "
            "FROM sessions ORDER BY id DESC").fetchall()
        con.close()

        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, val in enumerate(row):
                self.table.setItem(r, c, QTableWidgetItem(str(val if val is not None else "—")))

    def export_csv(self):
        """[EKSPOR] Simpan seluruh riwayat sesi sebagai file CSV."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Ekspor CSV", "riwayat_dont_sleep.csv", "CSV (*.csv)")
        if not path:
            return

        con = sqlite3.connect(DB_PATH)
        rows = con.execute("SELECT * FROM sessions ORDER BY id DESC").fetchall()
        con.close()

        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "started_at", "ended_at", "duration", "avg_score",
                             "normal_count", "alert_count", "drowsy_count"])
            writer.writerows(rows)
        QMessageBox.information(self, "Ekspor", "Riwayat CSV berhasil disimpan.")

    def export_pdf(self):
        """[EKSPOR] Buat laporan PDF dari 20 sesi terbaru (butuh reportlab)."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Ekspor PDF", "laporan_dont_sleep.pdf", "PDF (*.pdf)")
        if not path:
            return

        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.pdfgen import canvas

            con = sqlite3.connect(DB_PATH)
            rows = con.execute("SELECT * FROM sessions ORDER BY id DESC LIMIT 20").fetchall()
            con.close()

            c = canvas.Canvas(path, pagesize=A4)
            width, height = A4
            y = height - 55

            # [PDF] Judul dan tanggal
            c.setFont("Helvetica-Bold", 18)
            c.drawString(45, y, "Laporan Monitoring Don't Sleep")
            y -= 28
            c.setFont("Helvetica", 9)
            c.drawString(45, y, "Dibuat: " + datetime.now().strftime("%d-%m-%Y %H:%M"))
            y -= 30

            # [PDF] Header kolom
            headers = ["ID", "Mulai", "Durasi", "Skor rata-rata", "Normal", "Waspada", "Tinggi"]
            c.setFont("Helvetica-Bold", 8)
            c.drawString(45, y, " | ".join(headers))
            y -= 17

            # [PDF] Rekap total
            c.setFont("Helvetica", 8)
            if rows:
                totals = (sum((r[5] or 0) for r in rows),
                          sum((r[6] or 0) for r in rows),
                          sum((r[7] or 0) for r in rows))
                c.drawString(45, y, "Rekap 20 sesi terbaru — Normal: %s | Waspada: %s | "
                                    "Kantuk Tinggi: %s" % totals)
                y -= 20

            # [PDF] Baris data sesi
            c.setFont("Helvetica", 7)
            for r in rows:
                line = f"{r[0]} | {r[1]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} | {r[7]}"
                c.drawString(45, y, line[:115])
                y -= 14
                if y < 50:
                    c.showPage()
                    y = height - 50

            c.save()
            QMessageBox.information(self, "PDF", "Laporan PDF berhasil disimpan.")
        except Exception as e:
            QMessageBox.warning(self, "PDF", f"Gagal membuat PDF: {e}")

    def closeEvent(self, event):
        """[WINDOW] Hentikan monitoring saat jendela ditutup."""
        self.stop_monitoring()
        event.accept()


# ============================================================
# 6. STYLE
# ============================================================

def style(app):
    """[DESAIN] Terapkan stylesheet (QSS) ke seluruh aplikasi."""
    app.setStyleSheet(f"""
    /* --- Dasar --- */
    QWidget{{font-family:'Segoe UI';font-size:13px;color:{TEXT};}}
    QMainWindow{{background:{BG};}}

    /* --- Sidebar --- */
    #sidebar{{background:{NAVY};}}
    #brand{{color:white;font-size:20px;font-weight:800;}}
    #tagline{{color:#AAB6C8;font-size:9px;}}
    #navButton{{color:#D9E0EA;background:transparent;border:0;text-align:left;padding:12px;border-radius:8px;}}
    #navButton:hover{{background:{NAVY2};color:white;}}

    /* --- Teks --- */
    #pageTitle{{font-size:27px;font-weight:750;color:{NAVY};}}
    #muted{{color:{MUTED};}}
    #metric{{font-size:23px;font-weight:750;color:{NAVY};}}
    #sectionTitle{{font-size:15px;font-weight:750;color:{NAVY};}}
    #bodyStrong{{font-weight:650;}}

    /* --- Kartu & panel --- */
    #card{{background:white;border:1px solid #E7EBF1;border-radius:13px;}}
    #softPanel{{background:#F6F8FA;border:1px solid #E9EDF2;border-radius:8px;}}
    #notice{{background:#F9F0F1;color:{MAROON};padding:12px;border-radius:8px;}}

    /* --- Tombol --- */
    #primaryButton{{background:{MAROON};color:white;border:0;border-radius:8px;padding:11px 16px;font-weight:650;}}
    #primaryButton:hover{{background:#742031;}}
    #secondaryButton{{background:#E9EDF3;color:{NAVY};border:0;border-radius:8px;padding:10px 15px;}}

    /* --- Kamera & status --- */
    #cameraView{{background:#111A28;color:#AAB6C8;border-radius:9px;}}
    #statusNeutral{{background:#E9EDF3;color:{MUTED};padding:11px;border-radius:8px;font-weight:800;}}

    /* --- Tabel & input --- */
    QTableWidget{{background:white;border:1px solid #E7EBF1;gridline-color:#EEF1F5;}}
    QHeaderView::section{{background:#F3F5F8;padding:9px;border:0;font-weight:700;}}
    QCheckBox{{padding:8px 0;}}
    QDoubleSpinBox{{background:#F8FAFC;border:1px solid #DCE2EA;border-radius:7px;padding:8px;}}
    """)


# ============================================================
# 7. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    app = QApplication(sys.argv)

    # Ikon aplikasi
    if ICON_PATH:
        app.setWindowIcon(QIcon(str(ICON_PATH)))

    style(app)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())