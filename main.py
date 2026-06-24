import os
import sys
import numpy as np
import cv2
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import BatchNormalization

class PatchedBatchNormalization(BatchNormalization):
    def __init__(self, **kwargs):
        for k in ['renorm', 'renorm_clipping', 'renorm_momentum']:
            kwargs.pop(k, None)
        super().__init__(**kwargs)

# ── Direktori & Path ─────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model_cnn.h5")
IMG_SIZE   = 224

# ── Label kelas (harus sesuai urutan pelatihan) ──────────────────────────────
CLASS_NAMES = [
    "Bukan Motif Uis",
    "Kain Tidak Dikenali",
    "Uis Beka Buluh",
    "Uis Gara",
    "Uis Gatip",
    "Uis Julu",
    "Uis Ragi Barat",
]

# ── Warna & Font (Soft & Bright Theme) ─────────────────────────────────────────
BG_LIGHT      = "#f8fafc"   # Soft gray-blue background
BG_PANEL      = "#ffffff"   # Pure white for containers
BG_CARD       = "#f1f5f9"   # Very light blue-gray for image backgrounds/canvases
BORDER_COLOR  = "#cbd5e1"   # Light border line color
TEXT_DARK     = "#0f172a"   # Dark slate for primary text/headers
TEXT_MUTED    = "#475569"   # Slate gray for normal/secondary text
TEXT_LIGHT    = "#94a3b8"   # Light gray for minor details/placeholders

# Accent colors for the three columns
COLOR_PREPROCESS = "#0d9488"   # Teal
COLOR_FEATURES   = "#4f46e5"   # Indigo
COLOR_CLASSIFY   = "#db2777"   # Rose

FONT_TITLE = ("Segoe UI", 18, "bold")
FONT_HEAD  = ("Segoe UI", 12, "bold")
FONT_BODY  = ("Segoe UI", 10)
FONT_SMALL = ("Segoe UI", 9)


class MotifApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Pengenalan Motif Uis Nipes Karo")
        self.resizable(True, True)
        self.configure(bg=BG_LIGHT)
        self._setup_responsive_layout()
        self.minsize(self._s(1100), self._s(650))
        self._maximize_window()

        self.model        = None
        self.img_path     = None
        
        # Numpy images
        self.bgr_orig     = None
        self.bgr_resized  = None
        self.bgr_gray     = None
        self.arr_norm     = None
        self.features_conv = None
        self.features_gap = None

        self._load_model()
        self._build_ui()

    def _setup_responsive_layout(self):
        """Siapkan ukuran UI agar tetap muat di layar laptop yang berbeda."""
        self.screen_w = self.winfo_screenwidth()
        self.screen_h = self.winfo_screenheight()
        base_scale = min(self.screen_w / 1600, self.screen_h / 900)
        self.ui_scale = max(0.72, min(1.0, base_scale))
        self.compact_layout = self.screen_w < 1200

        global FONT_TITLE, FONT_HEAD, FONT_BODY, FONT_SMALL
        FONT_TITLE = self._font("Segoe UI", 18, "bold", minimum=13)
        FONT_HEAD = self._font("Segoe UI", 12, "bold", minimum=10)
        FONT_BODY = self._font("Segoe UI", 10, minimum=8)
        FONT_SMALL = self._font("Segoe UI", 9, minimum=8)

        # Semua kanvas visualisasi gambar disamakan ukurannya menjadi kotak (square)
        self.canvas_size = self._s(185)
        self.bar_width = self._s(150)

    def _font(self, family, size, style=None, minimum=8):
        scaled = max(minimum, int(round(size * self.ui_scale)))
        return (family, scaled, style) if style else (family, scaled)

    def _s(self, value, minimum=1):
        return max(minimum, int(round(value * self.ui_scale)))

    def _maximize_window(self):
        try:
            self.state("zoomed")
        except tk.TclError:
            self.geometry(f"{self.screen_w}x{self.screen_h}+0+0")

    # ── Model CNN ─────────────────────────────────────────────────────────────
    def _load_model(self):
        if not os.path.exists(MODEL_PATH):
            messagebox.showerror(
                "Model tidak ditemukan",
                f"File model tidak ada:\n{MODEL_PATH}\n\nLatih model terlebih dahulu."
            )
            return
        try:
            self.model = load_model(MODEL_PATH, custom_objects={'BatchNormalization': PatchedBatchNormalization})
        except Exception as e:
            messagebox.showerror("Gagal memuat model", str(e))

    # ── Antarmuka Pengguna ────────────────────────────────────────────────────
    def _build_ui(self):
        # ── Header / Judul ────────────────────────────────────────────────────
        header = tk.Frame(self, bg=BG_PANEL, height=self._s(60))
        header.pack(fill="x")
        
        tk.Label(
            header,
            text="🧵  Pengenalan Motif Uis Nipes Karo",
            font=FONT_TITLE,
            bg=BG_PANEL,
            fg=TEXT_DARK,
        ).pack(side="left", padx=self._s(24), pady=self._s(12))
        
        tk.Label(
            header,
            text="Klasifikasi Gambar CNN MobileNetV2",
            font=FONT_SMALL,
            bg=BG_PANEL,
            fg=TEXT_MUTED,
        ).pack(side="right", padx=self._s(24), pady=self._s(16))
        
        # Soft border line di bawah header
        header_border = tk.Frame(self, bg=BORDER_COLOR, height=1)
        header_border.pack(fill="x")

        # ── Badan Utama ───────────────────────────────────────────────────────
        body_shell = tk.Frame(self, bg=BG_LIGHT)
        body_shell.pack(fill="both", expand=True, padx=self._s(14), pady=self._s(12))
        
        self.body_canvas = tk.Canvas(body_shell, bg=BG_LIGHT, highlightthickness=0)
        self.body_canvas.pack(side="left", fill="both", expand=True)
        
        body_scroll = tk.Scrollbar(body_shell, orient="vertical", command=self.body_canvas.yview)
        body_scroll.pack(side="right", fill="y")
        self.body_canvas.configure(yscrollcommand=body_scroll.set)

        body = tk.Frame(self.body_canvas, bg=BG_LIGHT)
        self.body_window = self.body_canvas.create_window((0, 0), window=body, anchor="nw")
        
        body.bind("<Configure>", self._on_body_configure)
        body.bind("<Enter>", lambda _event: self._active_scroll_canvas(self.body_canvas))
        self.body_canvas.bind("<Configure>", self._on_body_canvas_configure)
        self.body_canvas.bind("<Enter>", lambda _event: self._active_scroll_canvas(self.body_canvas))
        self.active_scroll_canvas = self.body_canvas
        self.bind_all("<MouseWheel>", self._on_global_mousewheel)

        # Layout responsif multi-kolom
        side_val = "top" if self.compact_layout else "left"
        fill_val = "x" if self.compact_layout else "both"

        columns_container = tk.Frame(body, bg=BG_LIGHT)
        columns_container.pack(fill="both", expand=True)

        # ── KOLOM 1: PREPROCESSING ───────────────────────────────────────────
        col1 = tk.Frame(columns_container, bg=BG_PANEL, bd=1, relief="solid", highlightthickness=0, highlightbackground=BORDER_COLOR)
        col1.pack(side=side_val, fill=fill_val, expand=True, padx=self._s(8), pady=self._s(8))
        
        # Header Kolom 1
        col1_header = tk.Frame(col1, bg=BG_PANEL)
        col1_header.pack(fill="x", pady=(self._s(10), self._s(5)))
        tk.Label(col1_header, text="1. PREPROCESSING GAMBAR", font=FONT_HEAD, bg=BG_PANEL, fg=COLOR_PREPROCESS).pack(anchor="center")
        
        # Divider line
        div1 = tk.Frame(col1, bg=BORDER_COLOR, height=1)
        div1.pack(fill="x", pady=self._s(5))

        # Row 1 of Col 1 (Original & Resize)
        col1_row1 = tk.Frame(col1, bg=BG_PANEL)
        col1_row1.pack(fill="x", pady=self._s(2))
        
        # Card 1: Gambar Original
        card1 = tk.Frame(col1_row1, bg=BG_PANEL)
        card1.pack(side="left", expand=True, fill="both", padx=self._s(4))
        self.canvas_orig = tk.Canvas(
            card1, width=self.canvas_size, height=self.canvas_size,
            bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR
        )
        self.canvas_orig.pack()
        self._draw_placeholder(self.canvas_orig)
        tk.Label(card1, text="Gambar Original", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_MUTED).pack(pady=(self._s(2), 0))
        
        # Card 2: Hasil Resize
        card2 = tk.Frame(col1_row1, bg=BG_PANEL)
        card2.pack(side="left", expand=True, fill="both", padx=self._s(4))
        self.canvas_resize = tk.Canvas(
            card2, width=self.canvas_size, height=self.canvas_size,
            bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR
        )
        self.canvas_resize.pack()
        self._draw_placeholder(self.canvas_resize)
        tk.Label(card2, text="Hasil Resize (224×224)", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_MUTED).pack(pady=(self._s(2), 0))
        
        # Row 2 of Col 1 (Grayscale & Normalisasi)
        col1_row2 = tk.Frame(col1, bg=BG_PANEL)
        col1_row2.pack(fill="x", pady=self._s(6))

        # Card 2.5: Citra Grayscale
        card_gray = tk.Frame(col1_row2, bg=BG_PANEL)
        card_gray.pack(side="left", expand=True, fill="both", padx=self._s(4))
        self.canvas_gray = tk.Canvas(
            card_gray, width=self.canvas_size, height=self.canvas_size,
            bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR
        )
        self.canvas_gray.pack()
        self._draw_placeholder(self.canvas_gray)
        tk.Label(card_gray, text="Citra Grayscale", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_MUTED).pack(pady=(self._s(2), 0))

        # Card 2.7: Nilai RGB Asli (Sebelum Normalisasi)
        card_rgb = tk.Frame(col1_row2, bg=BG_PANEL)
        card_rgb.pack(side="left", expand=True, fill="both", padx=self._s(4))
        self.canvas_rgb = tk.Canvas(
            card_rgb, width=self.canvas_size, height=self.canvas_size,
            bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR
        )
        self.canvas_rgb.pack()
        self._draw_placeholder(self.canvas_rgb)
        tk.Label(card_rgb, text="Nilai RGB Asli ([0, 255])", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_MUTED).pack(pady=(self._s(2), 0))

        # Card 3: Normalisasi
        card3 = tk.Frame(col1_row2, bg=BG_PANEL)
        card3.pack(side="left", expand=True, fill="both", padx=self._s(4))
        self.canvas_norm = tk.Canvas(
            card3, width=self.canvas_size, height=self.canvas_size,
            bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR
        )
        self.canvas_norm.pack()
        self._draw_placeholder(self.canvas_norm)
        tk.Label(card3, text="Normalisasi Piksel ([-1, 1])", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_MUTED).pack(pady=(self._s(2), 0))
        
        # Row 3 of Col 1 (K-Means Clustering & Warna Dominan)
        col1_row3 = tk.Frame(col1, bg=BG_PANEL)
        col1_row3.pack(fill="x", pady=self._s(6))

        # Card 3.1: K-Means Segmentation
        card_cluster = tk.Frame(col1_row3, bg=BG_PANEL)
        card_cluster.pack(side="left", expand=True, fill="both", padx=self._s(4))
        self.canvas_cluster = tk.Canvas(
            card_cluster, width=self.canvas_size, height=self.canvas_size,
            bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR
        )
        self.canvas_cluster.pack()
        self._draw_placeholder(self.canvas_cluster)
        tk.Label(card_cluster, text="Segmentasi K-Means (K=3)", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_MUTED).pack(pady=(self._s(2), 0))

        # Card 3.2: Warna Dominan
        card_dom = tk.Frame(col1_row3, bg=BG_PANEL)
        card_dom.pack(side="left", expand=True, fill="both", padx=self._s(4))
        self.frame_dom_colors = tk.Frame(
            card_dom, width=self.canvas_size, height=self.canvas_size,
            bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR
        )
        self.frame_dom_colors.pack_propagate(False)
        self.frame_dom_colors.pack()
        self._reset_dominant_colors_ui()
        tk.Label(card_dom, text="Warna Dominan (K-Means)", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_MUTED).pack(pady=(self._s(2), 0))
        
        # Buttons Kolom 1
        btn_frame1 = tk.Frame(col1, bg=BG_PANEL)
        btn_frame1.pack(fill="x", side="bottom", pady=self._s(12), padx=self._s(12))
        
        self._make_btn(btn_frame1, "📂 Pilih Gambar", self._open_image, COLOR_PREPROCESS).pack(fill="x", pady=self._s(2))
        self._make_btn(btn_frame1, "⚙️ Preproses Gambar", self._do_preprocessing, "#0f766e").pack(fill="x", pady=self._s(2))
        self._make_btn(btn_frame1, "🔮 Augmentasi", self._show_augmentation_popup, "#4f46e5").pack(fill="x", pady=self._s(2))


        # ── KOLOM 2: EKSTRAKSI FITUR CNN (MobileNetV2) ────────────────────────
        col2 = tk.Frame(columns_container, bg=BG_PANEL, bd=1, relief="solid", highlightthickness=0, highlightbackground=BORDER_COLOR)
        col2.pack(side=side_val, fill=fill_val, expand=True, padx=self._s(8), pady=self._s(8))
        
        # Header Kolom 2
        col2_header = tk.Frame(col2, bg=BG_PANEL)
        col2_header.pack(fill="x", pady=(self._s(10), self._s(5)))
        tk.Label(col2_header, text="2. EKSTRAKSI FITUR CNN", font=FONT_HEAD, bg=BG_PANEL, fg=COLOR_FEATURES).pack(anchor="center")
        
        # Divider line
        div2 = tk.Frame(col2, bg=BORDER_COLOR, height=1)
        div2.pack(fill="x", pady=self._s(5))
        
        # Row 1 of Col 2
        col2_row1 = tk.Frame(col2, bg=BG_PANEL)
        col2_row1.pack(fill="x", pady=self._s(2))

        # Card 4: Activation Map overlay
        card4 = tk.Frame(col2_row1, bg=BG_PANEL)
        card4.pack(side="left", expand=True, fill="both", padx=self._s(4))
        self.canvas_activation = tk.Canvas(
            card4, width=self.canvas_size, height=self.canvas_size,
            bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR
        )
        self.canvas_activation.pack()
        self._draw_placeholder(self.canvas_activation)
        tk.Label(card4, text="Peta Aktivasi (Overlay Heatmap)", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_MUTED).pack(pady=(self._s(2), 0))
        
        # Card 5: Feature Channels Grid
        card5 = tk.Frame(col2_row1, bg=BG_PANEL)
        card5.pack(side="left", expand=True, fill="both", padx=self._s(4))
        self.canvas_channels = tk.Canvas(
            card5, width=self.canvas_size, height=self.canvas_size,
            bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR
        )
        self.canvas_channels.pack()
        self._draw_placeholder(self.canvas_channels)
        tk.Label(card5, text="Grid Channel Fitur (2x2)", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_MUTED).pack(pady=(self._s(2), 0))
        
        # Row 2 of Col 2
        col2_row2 = tk.Frame(col2, bg=BG_PANEL)
        col2_row2.pack(fill="x", pady=self._s(6))

        # Card 6: Feature Vector
        card6 = tk.Frame(col2_row2, bg=BG_PANEL)
        card6.pack(side="left", expand=True, fill="both", padx=self._s(4))
        self.canvas_vector = tk.Canvas(
            card6, width=self.canvas_size, height=self.canvas_size,
            bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR
        )
        self.canvas_vector.pack()
        self._draw_placeholder(self.canvas_vector)
        tk.Label(card6, text="Vektor Fitur GAP (1280-D)", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_MUTED).pack(pady=(self._s(2), 0))
        
        # Card 7: Statistik Fitur
        card_stats = tk.Frame(col2_row2, bg=BG_PANEL)
        card_stats.pack(side="left", expand=True, fill="both", padx=self._s(4))
        stats_outer = tk.Frame(card_stats, width=self.canvas_size, height=self.canvas_size,
                               bg=BG_CARD, bd=1, relief="solid", highlightthickness=0, highlightbackground=BORDER_COLOR)
        stats_outer.pack()
        stats_outer.pack_propagate(False)
        
        tk.Label(stats_outer, text="Statistik Vektor GAP", font=FONT_HEAD, bg=BG_CARD, fg=TEXT_DARK).pack(pady=(self._s(12), self._s(4)))
        
        self.lbl_feat_min = tk.Label(stats_outer, text="Min: —", font=FONT_SMALL, bg=BG_CARD, fg=TEXT_MUTED)
        self.lbl_feat_min.pack(anchor="w", padx=self._s(15), pady=self._s(2))
        
        self.lbl_feat_max = tk.Label(stats_outer, text="Max: —", font=FONT_SMALL, bg=BG_CARD, fg=TEXT_MUTED)
        self.lbl_feat_max.pack(anchor="w", padx=self._s(15), pady=self._s(2))
        
        self.lbl_feat_mean = tk.Label(stats_outer, text="Mean: —", font=FONT_SMALL, bg=BG_CARD, fg=TEXT_MUTED)
        self.lbl_feat_mean.pack(anchor="w", padx=self._s(15), pady=self._s(2))
        
        self.lbl_feat_std = tk.Label(stats_outer, text="Std Dev: —", font=FONT_SMALL, bg=BG_CARD, fg=TEXT_MUTED)
        self.lbl_feat_std.pack(anchor="w", padx=self._s(15), pady=self._s(2))
        
        tk.Label(card_stats, text="Statistik Vektor Fitur", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_MUTED).pack(pady=(self._s(2), 0))

        # Buttons Kolom 2
        btn_frame2 = tk.Frame(col2, bg=BG_PANEL)
        btn_frame2.pack(fill="x", side="bottom", pady=self._s(12), padx=self._s(12))
        self._make_btn(btn_frame2, "🧠 Ekstrak Fitur CNN", self._do_feature_extraction, COLOR_FEATURES).pack(fill="x", pady=self._s(3))


        # ── KOLOM 3: KLASIFIKASI & HASIL ─────────────────────────────────────
        col3 = tk.Frame(columns_container, bg=BG_PANEL, bd=1, relief="solid", highlightthickness=0, highlightbackground=BORDER_COLOR)
        col3.pack(side=side_val, fill=fill_val, expand=True, padx=self._s(8), pady=self._s(8))
        
        # Header Kolom 3
        col3_header = tk.Frame(col3, bg=BG_PANEL)
        col3_header.pack(fill="x", pady=(self._s(10), self._s(5)))
        tk.Label(col3_header, text="3. KLASIFIKASI & PROBABILITAS", font=FONT_HEAD, bg=BG_PANEL, fg=COLOR_CLASSIFY).pack(anchor="center")
        
        # Divider line
        div3 = tk.Frame(col3, bg=BORDER_COLOR, height=1)
        div3.pack(fill="x", pady=self._s(5))
        
        # Row 1 of Col 3
        col3_row1 = tk.Frame(col3, bg=BG_PANEL)
        col3_row1.pack(fill="x", pady=self._s(2))

        # Card 8: Deteksi Pola Motif
        card8 = tk.Frame(col3_row1, bg=BG_PANEL)
        card8.pack(side="left", expand=True, fill="both", padx=self._s(4))
        self.canvas_edge = tk.Canvas(
            card8, width=self.canvas_size, height=self.canvas_size,
            bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR
        )
        self.canvas_edge.pack()
        self._draw_placeholder(self.canvas_edge)
        tk.Label(card8, text="Deteksi Pola Motif Uis Nipes", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_MUTED).pack(pady=(self._s(2), 0))
        
        # Card 9: Gambar Terklasifikasi
        card9 = tk.Frame(col3_row1, bg=BG_PANEL)
        card9.pack(side="left", expand=True, fill="both", padx=self._s(4))
        self.canvas_pred = tk.Canvas(
            card9, width=self.canvas_size, height=self.canvas_size,
            bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR
        )
        self.canvas_pred.pack()
        self._draw_placeholder(self.canvas_pred)
        tk.Label(card9, text="Hasil Klasifikasi Motif", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_MUTED).pack(pady=(self._s(2), 0))
        
        # Hasil Prediksi Teks
        self.result_label = tk.Label(col3, text="Belum ada klasifikasi",
                                     font=self._font("Segoe UI", 12, "bold", minimum=10),
                                     bg=BG_PANEL, fg=TEXT_DARK, justify="center")
        self.result_label.pack(pady=(self._s(8), self._s(2)))
        
        self.conf_label = tk.Label(col3, text="",
                                   font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_MUTED, justify="center")
        self.conf_label.pack(pady=(0, self._s(6)))
        
        # Probability Bars
        self.bar_frame = tk.Frame(col3, bg=BG_PANEL)
        self.bar_frame.pack(fill="x", padx=self._s(16))
        self.bars = {}
        for cls in CLASS_NAMES:
            row = tk.Frame(self.bar_frame, bg=BG_PANEL)
            row.pack(fill="x", pady=self._s(2))
            tk.Label(row, text=cls, font=FONT_SMALL, bg=BG_PANEL,
                     fg=TEXT_MUTED, width=15, anchor="w").pack(side="left")
            
            bar_bg = tk.Frame(row, bg=BG_CARD, height=self._s(10), width=self.bar_width)
            bar_bg.pack(side="left", padx=self._s(4), fill="x", expand=True)
            bar_bg.pack_propagate(False)
            
            bar_fill = tk.Frame(bar_bg, bg=COLOR_CLASSIFY, height=self._s(10), width=0)
            bar_fill.place(x=0, y=0, relheight=1)
            
            pct_lbl = tk.Label(row, text="0%", font=FONT_SMALL,
                               bg=BG_PANEL, fg=TEXT_MUTED, width=5)
            pct_lbl.pack(side="left")
            self.bars[cls] = (bar_bg, bar_fill, pct_lbl)
            
        # Buttons Kolom 3
        btn_frame3 = tk.Frame(col3, bg=BG_PANEL)
        btn_frame3.pack(fill="x", side="bottom", pady=self._s(12), padx=self._s(12))
        self._make_btn(btn_frame3, "🔍 Jalankan Klasifikasi", self._do_classification, COLOR_CLASSIFY).pack(fill="x", pady=self._s(3))

        # ── Status Bar & RGB Display ──
        self.status_frame = tk.Frame(self, bg=BG_PANEL, bd=1, relief="solid", highlightthickness=0, highlightbackground=BORDER_COLOR)
        self.status_frame.pack(fill="x", padx=self._s(20), pady=(0, self._s(8)))
        
        self.rgb_display_frame = tk.Frame(self.status_frame, bg=BG_PANEL)
        self.rgb_display_frame.pack(side="left", padx=(self._s(10), self._s(20)), pady=self._s(4))
        
        self.status_var = tk.StringVar(value="Siap. Silakan pilih gambar motif untuk memulai analisis.")
        status = tk.Label(self.status_frame, textvariable=self.status_var,
                          font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_MUTED, anchor="w")
        status.pack(side="left", fill="x", expand=True, pady=self._s(4))

    # ── Fungsi Pembantu ───────────────────────────────────────────────────────
    def _make_btn(self, parent, text, cmd, color):
        return tk.Button(
            parent, text=text, command=cmd,
            font=FONT_BODY, bg=color, fg="white",
            activebackground=BG_LIGHT, activeforeground=TEXT_DARK,
            relief="flat", padx=self._s(12), pady=self._s(6), cursor="hand2",
            bd=0
        )

    def _draw_placeholder(self, canvas):
        canvas.delete("all")
        w = int(canvas.cget("width"))
        h = int(canvas.cget("height"))
        cx = w // 2
        cy = h // 2
        canvas.create_text(
            cx, cy, text="—",
            fill=TEXT_LIGHT, font=FONT_TITLE, justify="center"
        )
    
    def _active_scroll_canvas(self, canvas):
        self.active_scroll_canvas = canvas
        self.bind_all("<MouseWheel>", self._on_global_mousewheel)

    def _on_global_mousewheel(self, event):
        canvas = getattr(self, "active_scroll_canvas", self.body_canvas)
        canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _on_body_configure(self, event=None):
        self.body_canvas.configure(scrollregion=self.body_canvas.bbox("all"))

    def _on_body_canvas_configure(self, event):
        self.body_canvas.itemconfigure(self.body_window, width=event.width)

    def _update_rgb_display(self, mean_r, mean_g, mean_b):
        """Update RGB display di status bar dengan warna."""
        for widget in self.rgb_display_frame.winfo_children():
            widget.destroy()
        
        red_label = tk.Label(self.rgb_display_frame, text=f"Red: {mean_r:.1f}", 
                            font=FONT_SMALL, bg=BG_PANEL, fg="#e11d48")
        red_label.pack(side="left", padx=(0, self._s(12)))
        
        green_label = tk.Label(self.rgb_display_frame, text=f"Green: {mean_g:.1f}", 
                              font=FONT_SMALL, bg=BG_PANEL, fg="#0d9488")
        green_label.pack(side="left", padx=(0, self._s(12)))
        
        blue_label = tk.Label(self.rgb_display_frame, text=f"Blue: {mean_b:.1f}", 
                             font=FONT_SMALL, bg=BG_PANEL, fg="#2563eb")
        blue_label.pack(side="left")
    
    def _clear_rgb_display(self):
        """Hapus RGB display."""
        for widget in self.rgb_display_frame.winfo_children():
            widget.destroy()
    
    def _update_normalization_display(self, min_val, max_val, mean_val, std_val):
        """Update normalization/feature statistics di status bar."""
        for widget in self.rgb_display_frame.winfo_children():
            widget.destroy()
        
        min_label = tk.Label(self.rgb_display_frame, text=f"Min Fitur: {min_val:.3f}", 
                            font=FONT_SMALL, bg=BG_PANEL, fg="#d97706")
        min_label.pack(side="left", padx=(0, self._s(12)))
        
        max_label = tk.Label(self.rgb_display_frame, text=f"Max Fitur: {max_val:.3f}", 
                            font=FONT_SMALL, bg=BG_PANEL, fg="#db2777")
        max_label.pack(side="left", padx=(0, self._s(12)))
        
        mean_label = tk.Label(self.rgb_display_frame, text=f"Mean: {mean_val:.3f}", 
                             font=FONT_SMALL, bg=BG_PANEL, fg="#2563eb")
        mean_label.pack(side="left", padx=(0, self._s(12)))
        
        std_label = tk.Label(self.rgb_display_frame, text=f"Std Dev: {std_val:.3f}", 
                            font=FONT_SMALL, bg=BG_PANEL, fg="#7c3aed")
        std_label.pack(side="left")

    def _build_norm_value_grid_image(self, norm_img, grid=4):
        """Buat gambar kotak-kotak berisi nilai normalisasi [-1, 1]."""
        h, w = norm_img.shape[:2]
        ys = np.linspace(0, h - 1, grid, dtype=int)
        xs = np.linspace(0, w - 1, grid, dtype=int)

        out_size = self.canvas_size
        margin = 4
        cell_w = (out_size - (grid + 1) * margin) // grid
        cell_h = (out_size - (grid + 1) * margin) // grid
        
        out = np.full((out_size, out_size, 3), 245, dtype=np.uint8)

        for r, y in enumerate(ys):
            for c, x in enumerate(xs):
                nval = float(np.mean(norm_img[y, x]))
                x1 = margin + c * (cell_w + margin)
                y1 = margin + r * (cell_h + margin)
                x2 = x1 + cell_w
                y2 = y1 + cell_h

                cv2.rectangle(out, (x1, y1), (x2, y2), (220, 235, 252), thickness=-1)
                cv2.rectangle(out, (x1, y1), (x2, y2), (150, 190, 240), thickness=1)
                
                text = f"{nval:.2f}"
                font_scale = max(0.20, min(0.28, cell_w / 150.0))
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                tx = x1 + (cell_w - tw) // 2
                ty = y1 + (cell_h + th) // 2
                
                cv2.putText(out, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (15, 23, 42), 1, cv2.LINE_AA)
        return out

    def _build_rgb_value_grid_image(self, bgr_img, grid=3):
        """Buat gambar kotak-kotak berisi nilai RGB asli [0, 255] dengan warna background sesuai piksel."""
        h, w = bgr_img.shape[:2]
        ys = np.linspace(0, h - 1, grid, dtype=int)
        xs = np.linspace(0, w - 1, grid, dtype=int)

        out_size = self.canvas_size
        margin = 4
        cell_w = (out_size - (grid + 1) * margin) // grid
        cell_h = (out_size - (grid + 1) * margin) // grid
        
        out = np.full((out_size, out_size, 3), 245, dtype=np.uint8)

        for r, y in enumerate(ys):
            for c, x in enumerate(xs):
                b_val = int(bgr_img[y, x, 0])
                g_val = int(bgr_img[y, x, 1])
                r_val = int(bgr_img[y, x, 2])
                
                x1 = margin + c * (cell_w + margin)
                y1 = margin + r * (cell_h + margin)
                x2 = x1 + cell_w
                y2 = y1 + cell_h

                # Draw color block
                cv2.rectangle(out, (x1, y1), (x2, y2), (b_val, g_val, r_val), thickness=-1)
                cv2.rectangle(out, (x1, y1), (x2, y2), (150, 190, 240), thickness=1)
                
                # Calculate brightness to choose text color
                brightness = 0.299 * r_val + 0.587 * g_val + 0.114 * b_val
                text_color = (255, 255, 255) if brightness < 128 else (15, 23, 42)
                
                # Render R, G, B values vertically with clean spacing (3x3 grid provides larger cells)
                lines = [f"R:{r_val}", f"G:{g_val}", f"B:{b_val}"]
                font_scale = max(0.20, min(0.28, cell_w / 180.0))
                
                # Calculate text dimensions dynamically for centering
                (tw, th), _ = cv2.getTextSize("R:255", cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                line_spacing = th + int(cell_h * 0.08) + 2
                total_text_height = th * 3 + (line_spacing - th) * 2
                
                y_offset = y1 + (cell_h - total_text_height) // 2 + th
                for line in lines:
                    (w_l, h_l), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                    tx = x1 + (cell_w - w_l) // 2
                    cv2.putText(out, line, (tx, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, 1, cv2.LINE_AA)
                    y_offset += line_spacing
        return out

    def _build_gray_value_grid_image(self, gray_img, grid=5):
        """Buat gambar kotak-kotak berisi nilai grayscale."""
        h, w = gray_img.shape[:2]
        ys = np.linspace(0, h - 1, grid, dtype=int)
        xs = np.linspace(0, w - 1, grid, dtype=int)

        out_size = self.canvas_size
        margin = 4
        cell_w = (out_size - (grid + 1) * margin) // grid
        cell_h = (out_size - (grid + 1) * margin) // grid
        out = np.full((out_size, out_size, 3), 245, dtype=np.uint8)

        for r, y in enumerate(ys):
            for c, x in enumerate(xs):
                gv = int(gray_img[y, x])
                x1 = margin + c * (cell_w + margin)
                y1 = margin + r * (cell_h + margin)
                x2 = x1 + cell_w
                y2 = y1 + cell_h

                cv2.rectangle(out, (x1, y1), (x2, y2), (240, 240, 240), thickness=-1)
                cv2.rectangle(out, (x1, y1), (x2, y2), (180, 180, 180), thickness=1)
                cv2.putText(out, f"{gv}", (x1 + 6, y1 + cell_h // 2 + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32, (15, 23, 42), 1, cv2.LINE_AA)
        return out

    def _reset_dominant_colors_ui(self):
        """Reset panel warna dominan dengan tanda placeholder."""
        for child in self.frame_dom_colors.winfo_children():
            child.destroy()
        self.lbl_dom_placeholder = tk.Label(
            self.frame_dom_colors, text="—", font=FONT_TITLE, bg=BG_CARD, fg=TEXT_LIGHT
        )
        self.lbl_dom_placeholder.pack(expand=True)

    def _do_kmeans_clustering(self, bgr_img, k=3):
        """Segmentasi warna citra menggunakan K-Means Clustering."""
        pixels = bgr_img.reshape((-1, 3)).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        flags = cv2.KMEANS_RANDOM_CENTERS
        
        _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, flags)
        centers = np.uint8(centers)
        
        segmented_pixels = centers[labels.flatten()]
        segmented_img = segmented_pixels.reshape(bgr_img.shape)
        
        counts = np.bincount(labels.flatten())
        total_pixels = len(labels)
        
        colors_info = []
        for idx in range(len(centers)):
            b, g, r = centers[idx]
            pct = (counts[idx] / total_pixels) * 100.0
            colors_info.append({
                'rgb': (int(r), int(g), int(b)),
                'percentage': pct
            })
        
        # Urutkan berdasarkan persentase tertinggi
        colors_info = sorted(colors_info, key=lambda x: x['percentage'], reverse=True)
        return segmented_img, colors_info

    def _update_dominant_colors_ui(self, colors_info):
        """Update tampilan kotak warna dominan dan persentasenya pada panel GUI."""
        for child in self.frame_dom_colors.winfo_children():
            child.destroy()
            
        inner_frame = tk.Frame(self.frame_dom_colors, bg=BG_CARD)
        inner_frame.pack(expand=True, fill="both", padx=self._s(6), pady=self._s(6))
        
        for idx, info in enumerate(colors_info):
            r, g, b = info['rgb']
            pct = info['percentage']
            
            row = tk.Frame(inner_frame, bg=BG_CARD)
            row.pack(fill="x", pady=self._s(4))
            
            color_hex = f"#{r:02x}{g:02x}{b:02x}"
            color_box = tk.Canvas(row, width=self._s(18), height=self._s(18), bg=color_hex, 
                                  bd=1, relief="solid", highlightthickness=0)
            color_box.pack(side="left", padx=(0, self._s(8)))
            
            lbl_text = f"Warna #{idx+1}: {pct:.1f}%\nRGB({r}, {g}, {b})"
            lbl = tk.Label(row, text=lbl_text, font=FONT_SMALL, bg=BG_CARD, fg=TEXT_DARK, 
                           justify="left", anchor="w")
            lbl.pack(side="left", fill="x", expand=True)

    def _apply_augmentation(self, bgr_img, aug_type):
        """Menerapkan teknik augmentasi citra menggunakan OpenCV dan NumPy."""
        if aug_type == "None (Normal)":
            return bgr_img
        elif aug_type == "Flip Horizontal (Cermin)":
            return cv2.flip(bgr_img, 1)
        elif aug_type == "Flip Vertical":
            return cv2.flip(bgr_img, 0)
        elif aug_type == "Rotasi 90°":
            return cv2.rotate(bgr_img, cv2.ROTATE_90_CLOCKWISE)
        elif aug_type == "Rotasi 180°":
            return cv2.rotate(bgr_img, cv2.ROTATE_180)
        elif aug_type == "Kecerahan (Terang)":
            return cv2.convertScaleAbs(bgr_img, alpha=1.0, beta=40)
        elif aug_type == "Kecerahan (Gelap)":
            return cv2.convertScaleAbs(bgr_img, alpha=1.0, beta=-40)
        elif aug_type == "Zoom In (Perbesaran)":
            h, w = bgr_img.shape[:2]
            cy, cx = h // 2, w // 2
            dy, dx = int(h * 0.35), int(w * 0.35)
            cropped = bgr_img[cy - dy : cy + dy, cx - dx : cx + dx]
            return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LANCZOS4)
        return bgr_img

    def _show_augmentation_popup(self):
        """Membuka jendela pop-up yang menampilkan hasil augmentasi citra dan prediksinya."""
        if self.bgr_orig is None:
            messagebox.showwarning("Tidak ada gambar", "Silakan pilih gambar terlebih dahulu.")
            return
        if self.model is None:
            messagebox.showwarning("Model belum dimuat", "Model CNN tidak tersedia.")
            return

        # Create a new top-level window
        popup = tk.Toplevel(self)
        popup.title("Analisis Augmentasi Citra")
        popup.geometry("960x640")
        popup.configure(bg=BG_LIGHT)
        
        # Center the window relative to parent
        popup.transient(self)
        popup.grab_set()

        # Title Header
        header = tk.Frame(popup, bg=BG_PANEL)
        header.pack(fill="x", pady=(0, 10))
        tk.Label(
            header, 
            text="ANALISIS AUGMENTASI CITRA DAN KETANGGUHAN MODEL CNN", 
            font=FONT_HEAD, bg=BG_PANEL, fg="#4f46e5"
        ).pack(pady=10)

        # Subtitle
        tk.Label(
            popup, 
            text="Menampilkan variasi augmentasi citra masukan.", 
            font=FONT_SMALL, bg=BG_LIGHT, fg=TEXT_MUTED
        ).pack(pady=(0, 10))

        # Grid container
        grid_frame = tk.Frame(popup, bg=BG_LIGHT)
        grid_frame.pack(expand=True, fill="both", padx=20, pady=10)

        # 8 Augmentation types
        base_img = cv2.resize(self.bgr_orig, (150, 150), interpolation=cv2.INTER_LANCZOS4)
        
        dict_aug = [
            ("Normal (Asli)", base_img),
            ("Flip Horizontal (Cermin)", cv2.flip(base_img, 1)),
            ("Flip Vertical", cv2.flip(base_img, 0)),
            ("Rotasi 90°", cv2.rotate(base_img, cv2.ROTATE_90_CLOCKWISE)),
            ("Rotasi 180°", cv2.rotate(base_img, cv2.ROTATE_180)),
            ("Kecerahan (Terang)", cv2.convertScaleAbs(base_img, alpha=1.0, beta=40)),
            ("Kecerahan (Gelap)", cv2.convertScaleAbs(base_img, alpha=1.0, beta=-40)),
            ("Zoom In (Perbesaran)", self._apply_augmentation(base_img, "Zoom In (Perbesaran)"))
        ]

        # In order to display tk images correctly we must store their references
        self._popup_photo_refs = []

        for idx, (title, aug_img) in enumerate(dict_aug):
            # Place in grid
            row = idx // 4
            col = idx % 4
            
            card = tk.Frame(grid_frame, bg=BG_PANEL, bd=1, relief="solid", highlightthickness=0, highlightbackground=BORDER_COLOR)
            card.grid(row=row, column=col, padx=10, pady=10, sticky="nsew")
            
            # Make columns/rows stretchable inside grid_frame
            grid_frame.grid_columnconfigure(col, weight=1)
            grid_frame.grid_rowconfigure(row, weight=1)
            
            # Convert OpenCV BGR to Tkinter PhotoImage
            rgb_show = cv2.cvtColor(aug_img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_show)
            tk_img = ImageTk.PhotoImage(image=pil_img)
            self._popup_photo_refs.append(tk_img) # Keep reference
            
            # Image Label
            lbl_img = tk.Label(card, image=tk_img, bg=BG_CARD)
            lbl_img.pack(padx=8, pady=8)
            
            # Title Label
            tk.Label(card, text=title, font=("Segoe UI", 9, "bold"), bg=BG_PANEL, fg=TEXT_DARK).pack(pady=(2, 12))

    def _build_gray_value_grid_image(self, gray_img, grid=5):
        """Buat gambar kotak-kotak berisi nilai grayscale."""
        h, w = gray_img.shape[:2]
        ys = np.linspace(0, h - 1, grid, dtype=int)
        xs = np.linspace(0, w - 1, grid, dtype=int)

        out_size = self.canvas_size
        margin = 4
        cell_w = (out_size - (grid + 1) * margin) // grid
        cell_h = (out_size - (grid + 1) * margin) // grid
        out = np.full((out_size, out_size, 3), 245, dtype=np.uint8)

        for r, y in enumerate(ys):
            for c, x in enumerate(xs):
                gv = int(gray_img[y, x])
                x1 = margin + c * (cell_w + margin)
                y1 = margin + r * (cell_h + margin)
                x2 = x1 + cell_w
                y2 = y1 + cell_h

                cv2.rectangle(out, (x1, y1), (x2, y2), (240, 240, 240), thickness=-1)
                cv2.rectangle(out, (x1, y1), (x2, y2), (180, 180, 180), thickness=1)
                text = f"{gv}"
                font_scale = max(0.18, min(0.30, cell_w / 120.0))
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                tx = x1 + (cell_w - tw) // 2
                ty = y1 + (cell_h + th) // 2
                cv2.putText(out, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (15, 23, 42), 1, cv2.LINE_AA)
        return out

    def _build_channels_grid_image(self, features_conv, channels_to_show=[100, 300, 600, 900]):
        """Buat grid 2x2 yang menampilkan filter channel representatif."""
        out_size = self.canvas_size
        grid_img = np.full((out_size, out_size, 3), 245, dtype=np.uint8)
        
        cell_size = (out_size - 30) // 2
        
        positions = [
            (10, 10),                     # top-left
            (10, 10 + cell_size + 10),    # top-right
            (10 + cell_size + 10, 10),    # bottom-left
            (10 + cell_size + 10, 10 + cell_size + 10) # bottom-right
        ]
        
        for idx, chan in enumerate(channels_to_show):
            chan_map = features_conv[0, :, :, chan]
            c_min, c_max = chan_map.min(), chan_map.max()
            if c_max > c_min:
                chan_map = (chan_map - c_min) / (c_max - c_min) * 255
            chan_map = chan_map.astype(np.uint8)
            chan_map_resized = cv2.resize(chan_map, (cell_size, cell_size), interpolation=cv2.INTER_LINEAR)
            
            chan_heatmap = cv2.applyColorMap(chan_map_resized, cv2.COLORMAP_VIRIDIS)
            
            cv2.putText(chan_heatmap, f"Ch {chan}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
            
            y_off, x_off = positions[idx]
            grid_img[y_off:y_off+cell_size, x_off:x_off+cell_size] = chan_heatmap
            
        return grid_img

    def _build_vector_visualization(self, features_gap):
        """Buat visualisasi 2D untuk feature vector GAP 1280-D."""
        out_size = self.canvas_size
        gap_matrix = features_gap.reshape(32, 40)
        g_min, g_max = gap_matrix.min(), gap_matrix.max()
        if g_max > g_min:
            gap_matrix = (gap_matrix - g_min) / (g_max - g_min) * 255
        gap_matrix = gap_matrix.astype(np.uint8)
        gap_matrix_resized = cv2.resize(gap_matrix, (out_size, out_size), interpolation=cv2.INTER_NEAREST)
        
        vector_heatmap = cv2.applyColorMap(gap_matrix_resized, cv2.COLORMAP_VIRIDIS)
        return vector_heatmap

    # ── Aksi / Fungsi Utama ────────────────────────────────────────────────────
    def _open_image(self):
        path = filedialog.askopenfilename(
            title="Pilih Gambar Motif",
            filetypes=[("Berkas Gambar", "*.jpg *.jpeg *.png *.bmp *.tiff *.webp")]
        )
        if not path:
            return
        bgr = cv2.imread(path)
        if bgr is None:
            messagebox.showerror("Error", f"Tidak dapat membaca gambar:\n{path}")
            return
        
        self.img_path = path
        self.bgr_orig = bgr
        
        # Reset data perantara
        self.bgr_resized = None
        self.bgr_gray = None
        self.arr_norm = None
        self.features_conv = None
        self.features_gap = None
        
        # Tampilkan gambar original
        self._show_on_canvas(self.canvas_orig, bgr, "photo_orig")
        
        # Reset semua kanvas lain ke placeholder
        self._draw_placeholder(self.canvas_resize)
        self._draw_placeholder(self.canvas_gray)
        self._draw_placeholder(self.canvas_rgb)
        self._draw_placeholder(self.canvas_norm)
        self._draw_placeholder(self.canvas_cluster)
        self._reset_dominant_colors_ui()
        self._draw_placeholder(self.canvas_activation)
        self._draw_placeholder(self.canvas_channels)
        self._draw_placeholder(self.canvas_vector)
        self._draw_placeholder(self.canvas_edge)
        self._draw_placeholder(self.canvas_pred)
        
        # Reset hasil & statistik
        self.result_label.config(text="Belum ada klasifikasi")
        self.conf_label.config(text="")
        self.lbl_feat_min.config(text="Min: —")
        self.lbl_feat_max.config(text="Max: —")
        self.lbl_feat_mean.config(text="Mean: —")
        self.lbl_feat_std.config(text="Std Dev: —")
        self._reset_bars()
        
        self.status_var.set(f"Gambar dimuat: {os.path.basename(path)}. Silakan klik 'Preproses Gambar'.")
        self._clear_rgb_display()
 
    def _do_preprocessing(self):
        """Resize gambar ke 224x224, konversi grayscale, dan normalisasi piksel."""
        if self.bgr_orig is None:
            messagebox.showwarning("Tidak ada gambar", "Pilih gambar terlebih dahulu.")
            return
        
        self.status_var.set("Menjalankan Preprocessing...")
        self.update_idletasks()
        
        try:
            # 1. Resize ke 224x224
            self.bgr_resized = cv2.resize(self.bgr_orig, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LANCZOS4)
            self._show_on_canvas(self.canvas_resize, self.bgr_resized, "photo_resized")
            
            # 2. Citra Grayscale
            gray = cv2.cvtColor(self.bgr_resized, cv2.COLOR_BGR2GRAY)
            self.bgr_gray = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            self._show_on_canvas(self.canvas_gray, self.bgr_gray, "photo_gray")

            # 2.5. Buat visualisasi RGB sebelum normalisasi
            rgb_grid = self._build_rgb_value_grid_image(self.bgr_resized, grid=3)
            self._show_on_canvas(self.canvas_rgb, rgb_grid, "photo_rgb")
 
            # 3. Normalisasi input model (rentang [-1, 1] untuk MobileNetV2)
            rgb = cv2.cvtColor(self.bgr_resized, cv2.COLOR_BGR2RGB)
            self.arr_norm = (rgb.astype("float32") / 127.5) - 1.0
            
            # Buat visualisasi normalisasi
            norm_grid = self._build_norm_value_grid_image(self.arr_norm, grid=4)
            self._show_on_canvas(self.canvas_norm, norm_grid, "photo_norm")
            
            # 4. K-Means Color Clustering
            cluster_img, colors_info = self._do_kmeans_clustering(self.bgr_resized, k=3)
            self._show_on_canvas(self.canvas_cluster, cluster_img, "photo_cluster")
            self._update_dominant_colors_ui(colors_info)
            
            self.status_var.set("Preprocessing selesai. Klik 'Ekstrak Fitur CNN' untuk melihat ekstraksi fitur.")
            
            mean_r = float(np.mean(rgb[:, :, 0]))
            mean_g = float(np.mean(rgb[:, :, 1]))
            mean_b = float(np.mean(rgb[:, :, 2]))
            self._update_rgb_display(mean_r, mean_g, mean_b)
            
        except Exception as e:
            messagebox.showerror("Kesalahan Preprocessing", str(e))
            self.status_var.set("Terjadi kesalahan saat preprocessing.")

    def _do_feature_extraction(self):
        """Mengekstrak fitur CNN MobileNetV2 (Feature Map & Feature Vector)."""
        if self.model is None:
            messagebox.showwarning("Model belum dimuat", "Model CNN tidak tersedia.")
            return
        if self.arr_norm is None:
            messagebox.showwarning("Belum diproses", "Lakukan Preprocessing terlebih dahulu.")
            return
        
        self.status_var.set("Mengekstrak fitur dengan MobileNetV2 base...")
        self.update_idletasks()
        
        try:
            img_batch = np.expand_dims(self.arr_norm, axis=0)
            
            # Forward pass model secara eager untuk layer 0 dan layer 1
            import tensorflow as tf
            x = tf.constant(img_batch)
            y0 = self.model.layers[0](x)
            y1 = self.model.layers[1](y0)
            
            self.features_conv = y0.numpy()
            self.features_gap = y1.numpy()
            
            # 1. Peta Aktivasi (Overlay Heatmap Jet)
            activation_map = np.mean(self.features_conv[0], axis=-1)
            am_min, am_max = activation_map.min(), activation_map.max()
            if am_max > am_min:
                activation_map = (activation_map - am_min) / (am_max - am_min) * 255
            activation_map = activation_map.astype(np.uint8)
            
            sz = self.canvas_size
            activation_map_resized = cv2.resize(activation_map, (sz, sz), interpolation=cv2.INTER_LINEAR)
            heatmap = cv2.applyColorMap(activation_map_resized, cv2.COLORMAP_JET)
            
            resized_orig = cv2.resize(self.bgr_orig, (sz, sz))
            overlay = cv2.addWeighted(resized_orig, 0.6, heatmap, 0.4, 0)
            self._show_on_canvas(self.canvas_activation, overlay, "photo_activation")
            
            # 2. Grid Channel Fitur
            grid_img = self._build_channels_grid_image(self.features_conv, channels_to_show=[100, 300, 600, 900])
            self._show_on_canvas(self.canvas_channels, grid_img, "photo_channels")
            
            # 3. Vektor Fitur GAP
            vector_img = self._build_vector_visualization(self.features_gap[0])
            self._show_on_canvas(self.canvas_vector, vector_img, "photo_vector")
            
            self.status_var.set("Ekstraksi fitur selesai! Silakan klik 'Jalankan Klasifikasi'.")
            
            mean_feat = float(np.mean(self.features_gap))
            min_feat = float(np.min(self.features_gap))
            max_feat = float(np.max(self.features_gap))
            std_feat = float(np.std(self.features_gap))
            
            self.lbl_feat_min.config(text=f"Min: {min_feat:.4f}")
            self.lbl_feat_max.config(text=f"Max: {max_feat:.4f}")
            self.lbl_feat_mean.config(text=f"Mean: {mean_feat:.4f}")
            self.lbl_feat_std.config(text=f"Std Dev: {std_feat:.4f}")
            
            self._update_normalization_display(min_feat, max_feat, mean_feat, std_feat)
            
        except Exception as e:
            messagebox.showerror("Kesalahan Ekstraksi Fitur", str(e))
            self.status_var.set("Terjadi kesalahan saat mengekstrak fitur.")

    def _do_classification(self):
        """Klasifikasi gambar berdasarkan fitur yang telah diekstrak."""
        if self.model is None:
            messagebox.showwarning("Model belum dimuat", "Model CNN tidak tersedia.")
            return
        if self.arr_norm is None:
            messagebox.showwarning("Belum diproses", "Lakukan Preprocessing terlebih dahulu.")
            return
        
        self.status_var.set("Menjalankan Klasifikasi...")
        self.update_idletasks()
        
        try:
            img_batch = np.expand_dims(self.arr_norm, axis=0)
            probs = self.model.predict(img_batch, verbose=0)[0]
            
            idx = int(np.argmax(probs))
            label = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else f"Kelas {idx}"
            conf = float(probs[idx]) * 100
            
            # 1. Deteksi Pola Motif
            edge_img = self._extract_motif_pattern(self.bgr_orig)
            self._show_on_canvas(self.canvas_edge, edge_img, "photo_edge")
            
            # 2. Gambar Hasil Klasifikasi (Overlay Teks)
            sz = self.canvas_size
            pred_img = cv2.resize(self.bgr_orig, (sz, sz))
            # Tambahkan banner pink di bagian bawah
            cv2.rectangle(pred_img, (0, sz - 28), (sz, sz), (219, 39, 119), thickness=-1)
            cv2.putText(pred_img, f"{label} ({conf:.1f}%)", (8, sz - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
            self._show_on_canvas(self.canvas_pred, pred_img, "photo_pred")
            
            # Tampilkan teks hasil
            self.result_label.config(text=label)
            self.conf_label.config(text=f"Probabilitas per kelas: {conf:.1f}%")
            self._update_bars(probs)
            
            self.status_var.set(f"Klasifikasi Selesai: {label} ({conf:.1f}%)")
            
        except Exception as e:
            messagebox.showerror("Kesalahan Klasifikasi", str(e))
            self.status_var.set("Terjadi kesalahan saat klasifikasi.")

    def _show_on_canvas(self, canvas, bgr_img, attr):
        """Tampilkan gambar BGR numpy pada kanvas yang ditentukan."""
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        target_w = max(1, int(canvas.cget("width")))
        target_h = max(1, int(canvas.cget("height")))
        pil = pil.resize((target_w, target_h), Image.LANCZOS)
        ph = ImageTk.PhotoImage(pil)
        setattr(self, attr, ph)   # simpan referensi agar tidak dihapus garbage collector
        canvas.delete("all")
        canvas.create_image(target_w // 2, target_h // 2, anchor="center", image=ph)

    def _extract_motif_pattern(self, bgr_img):
        """Ekstrak pola motif menggunakan deteksi Pola Motif Uis Nipes."""
        try:
            gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
            gray_small = cv2.resize(gray, (200, 200))
            edges = cv2.Canny(gray_small, 50, 150)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
            edges = cv2.dilate(edges, kernel, iterations=1)
            edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            return edges_bgr
        except Exception:
            return bgr_img

    def _reset_bars(self):
        for cls, (bg, fill, lbl) in self.bars.items():
            fill.place(x=0, y=0, relheight=1, width=0)
            lbl.config(text="0%")

    def _update_bars(self, probs):
        for i, cls in enumerate(CLASS_NAMES):
            if cls not in self.bars:
                continue
            bg, fill, lbl = self.bars[cls]
            p = float(probs[i]) if i < len(probs) else 0.0
            bg.update_idletasks()
            bar_max_w = max(1, bg.winfo_width())
            w = int(p * bar_max_w)
            color = COLOR_CLASSIFY if i == int(np.argmax(probs)) else COLOR_FEATURES
            fill.config(bg=color)
            fill.place(x=0, y=0, relheight=1, width=w)
            lbl.config(text=f"{p*100:.1f}%")


if __name__ == "__main__":
    app = MotifApp()
    app.mainloop()

