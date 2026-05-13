"""
================================================================================
ỨNG DỤNG GUI DỰ ĐOÁN TIỂU ĐƯỜNG VỚI PERCEPTRON
================================================================================
Yêu cầu: Python 3.8+ (tkinter có sẵn), numpy, pandas, scikit-learn
Cài đặt thư viện: pip install numpy pandas scikit-learn

Chạy chương trình: python diabetes_gui.py
================================================================================
"""

import os
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import pandas as pd
from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


# ============================================================================
# CẤU HÌNH GIAO DIỆN — bảng màu y tế trầm
# ============================================================================
COLORS = {
    "bg":         "#f4f1ea",   # nền chính (kem nhạt)
    "card":       "#faf7f0",   # nền card
    "ink":        "#1a2820",   # chữ chính (xanh đậm gần đen)
    "ink_soft":   "#4a5a52",   # chữ phụ
    "ink_faint":  "#8a948e",   # chữ mờ
    "line":       "#d8d2c4",   # đường kẻ
    "accent":     "#2d5f4e",   # xanh y tế
    "accent_deep":"#1a3d31",
    "warn":       "#b8472a",   # cảnh báo (cam đỏ)
    "safe_bg":    "#e3ebe4",
    "warn_bg":    "#f5e6dd",
}

FONT_TITLE  = ("Georgia", 22, "bold")
FONT_H2     = ("Georgia", 14, "bold")
FONT_LABEL  = ("Segoe UI", 10)
FONT_HINT   = ("Consolas", 9)
FONT_INPUT  = ("Consolas", 12)
FONT_BTN    = ("Segoe UI", 10, "bold")
FONT_VERDICT= ("Georgia", 18, "bold")

# Metadata cho 8 đặc trưng
FEATURES = [
    # (key,                       tên hiển thị tiếng Việt,           đơn vị,   mẫu)
    ("Pregnancies",               "Số lần mang thai",                "lần",     2),
    ("Glucose",                   "Glucose huyết tương",             "mg/dL",   180),
    ("BloodPressure",             "Huyết áp tâm trương",             "mm Hg",   85),
    ("SkinThickness",             "Nếp da tam đầu",                  "mm",      30),
    ("Insulin",                   "Insulin huyết thanh",             "μU/mL",   150),
    ("BMI",                       "Chỉ số khối cơ thể (BMI)",        "kg/m²",   33.5),
    ("DiabetesPedigreeFunction",  "Hệ số di truyền tiểu đường",      "—",       0.8),
    ("Age",                       "Tuổi",                            "năm",     45),
]


# ============================================================================
# LỚP HUẤN LUYỆN MÔ HÌNH (logic ML tách khỏi GUI)
# ============================================================================
class DiabetesModel:
    """Đóng gói pipeline: nạp dữ liệu → chuẩn hóa → huấn luyện → dự đoán."""

    def __init__(self):
        self.scaler = None
        self.model = None
        self.feature_names = None
        self.train_acc = None
        self.test_acc = None
        self.n_train = 0
        self.n_test = 0
        self.n_iter = 0

    def train(self, csv_path: str):
        """Huấn luyện mô hình từ file CSV."""
        # 1. Đọc dữ liệu
        df = pd.read_csv(csv_path)
        if "Outcome" not in df.columns:
            raise ValueError("File CSV phải có cột 'Outcome'.")

        self.feature_names = [c for c in df.columns if c != "Outcome"]
        X = df[self.feature_names].values
        y = df["Outcome"].values

        # 2. Chia 80/20, giữ tỷ lệ lớp
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # 3. Chuẩn hóa (bắt buộc với Perceptron)
        self.scaler = StandardScaler()
        X_tr_s = self.scaler.fit_transform(X_tr)
        X_te_s = self.scaler.transform(X_te)

        # 4. Huấn luyện
        self.model = Perceptron(max_iter=1000, tol=1e-3, random_state=42)
        self.model.fit(X_tr_s, y_tr)

        # 5. Đánh giá
        self.train_acc = accuracy_score(y_tr, self.model.predict(X_tr_s))
        self.test_acc = accuracy_score(y_te, self.model.predict(X_te_s))
        self.n_train = len(X_tr)
        self.n_test = len(X_te)
        self.n_iter = int(self.model.n_iter_)

    def predict(self, values: list):
        """Dự đoán 1 bệnh nhân. Trả về (label, score, contributions)."""
        x = np.array(values, dtype=float).reshape(1, -1)
        x_scaled = self.scaler.transform(x)[0]
        contributions = self.model.coef_[0] * x_scaled
        score = float(contributions.sum() + self.model.intercept_[0])
        label = 1 if score >= 0 else 0
        return label, score, contributions.tolist()


# ============================================================================
# GIAO DIỆN CHÍNH
# ============================================================================
class DiabetesApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Glycos · Dự đoán Tiểu đường bằng Perceptron")
        self.geometry("1100x780")
        self.minsize(900, 700)
        self.configure(bg=COLORS["bg"])

        self.dmodel = DiabetesModel()
        self.entries = {}        # ô nhập theo tên đặc trưng
        self.contrib_bars = {}   # các thanh đóng góp

        self._setup_style()
        self._build_layout()
        self._auto_load_csv()

    # ----------------------------------------------------------------------
    # STYLE
    # ----------------------------------------------------------------------
    def _setup_style(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        # Frame nền card
        style.configure("Card.TFrame", background=COLORS["card"])
        style.configure("Bg.TFrame", background=COLORS["bg"])
        # Label
        style.configure("Card.TLabel",
                        background=COLORS["card"], foreground=COLORS["ink"])
        style.configure("Bg.TLabel",
                        background=COLORS["bg"], foreground=COLORS["ink"])
        style.configure("Faint.TLabel",
                        background=COLORS["card"],
                        foreground=COLORS["ink_faint"], font=FONT_HINT)
        # Entry
        style.configure("My.TEntry",
                        fieldbackground=COLORS["card"],
                        foreground=COLORS["ink"],
                        bordercolor=COLORS["line"],
                        lightcolor=COLORS["line"],
                        darkcolor=COLORS["line"],
                        insertcolor=COLORS["ink"])
        # Separator
        style.configure("TSeparator", background=COLORS["line"])

    # ----------------------------------------------------------------------
    # LAYOUT
    # ----------------------------------------------------------------------
    def _build_layout(self):
        # ===== HEADER =====
        header = tk.Frame(self, bg=COLORS["bg"])
        header.pack(fill="x", padx=28, pady=(22, 12))

        tk.Label(header, text="✦ Glycos",
                 font=("Georgia", 26, "bold italic"),
                 fg=COLORS["accent_deep"], bg=COLORS["bg"]).pack(side="left")

        tk.Label(header, text=" │  DIABETES RISK INDICATOR",
                 font=("Consolas", 9), fg=COLORS["ink_faint"],
                 bg=COLORS["bg"]).pack(side="left", padx=(6, 0), pady=(10, 0))

        self.status_lbl = tk.Label(
            header, text="Model: Perceptron · sklearn",
            font=("Consolas", 9),
            fg=COLORS["ink_faint"], bg=COLORS["bg"]
        )
        self.status_lbl.pack(side="right")

        # Đường kẻ ngang dưới header
        tk.Frame(self, height=1, bg=COLORS["line"]).pack(fill="x", padx=28)

        # ===== STATS STRIP =====
        self.stats_frame = tk.Frame(self, bg=COLORS["bg"])
        self.stats_frame.pack(fill="x", padx=28, pady=(16, 16))
        self._build_stats_strip()

        # Đường kẻ
        tk.Frame(self, height=1, bg=COLORS["line"]).pack(fill="x", padx=28)

        # ===== MAIN GRID (Form + Result) =====
        main = tk.Frame(self, bg=COLORS["bg"])
        main.pack(fill="both", expand=True, padx=28, pady=20)

        main.columnconfigure(0, weight=3, uniform="col")
        main.columnconfigure(1, weight=2, uniform="col")
        main.rowconfigure(0, weight=1)

        self._build_form(main)
        self._build_result(main)

        # ===== FOOTER =====
        footer = tk.Frame(self, bg=COLORS["bg"])
        footer.pack(fill="x", side="bottom", padx=28, pady=(6, 14))
        tk.Frame(footer, height=1, bg=COLORS["line"]).pack(fill="x",
                                                            pady=(0, 8))
        tk.Label(footer,
                 text=("⚠  Công cụ học thuật. Không thay thế chẩn đoán y khoa. "
                       "Vui lòng tham khảo ý kiến bác sĩ."),
                 font=("Segoe UI", 9), fg=COLORS["warn"],
                 bg=COLORS["bg"]).pack(side="left")
        tk.Label(footer, text="© Glycos · Perceptron · sklearn",
                 font=("Consolas", 8), fg=COLORS["ink_faint"],
                 bg=COLORS["bg"]).pack(side="right")

    # ----------------------------------------------------------------------
    # STATS STRIP — 4 ô thống kê mô hình
    # ----------------------------------------------------------------------
    def _build_stats_strip(self):
        self.stat_vals = {}
        items = [
            ("train_acc", "TRAIN ACC", "—"),
            ("test_acc",  "TEST ACC",  "—"),
            ("split",     "TRAIN/TEST", "—"),
            ("iter",      "ITERATIONS", "—"),
        ]
        for i, (key, label, init) in enumerate(items):
            self.stats_frame.columnconfigure(i, weight=1, uniform="s")
            box = tk.Frame(self.stats_frame, bg=COLORS["bg"])
            box.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 1, 0))

            tk.Label(box, text=label, font=("Consolas", 9),
                     fg=COLORS["ink_faint"], bg=COLORS["bg"]).pack(anchor="w")

            v = tk.Label(box, text=init, font=("Georgia", 22),
                         fg=COLORS["ink"], bg=COLORS["bg"])
            v.pack(anchor="w", pady=(2, 0))
            self.stat_vals[key] = v

            # Đường kẻ dọc ngăn cách
            if i < len(items) - 1:
                tk.Frame(self.stats_frame, width=1,
                         bg=COLORS["line"]).grid(row=0, column=i,
                                                  sticky="nse", padx=0)

    # ----------------------------------------------------------------------
    # FORM PANEL — ô nhập 8 chỉ số
    # ----------------------------------------------------------------------
    def _build_form(self, parent):
        card = tk.Frame(parent, bg=COLORS["card"],
                        highlightbackground=COLORS["line"],
                        highlightthickness=1)
        card.grid(row=0, column=0, sticky="nsew", padx=(0, 14))

        # Header card
        h = tk.Frame(card, bg=COLORS["card"])
        h.pack(fill="x", padx=24, pady=(20, 8))
        tk.Label(h, text="Chỉ số bệnh nhân", font=FONT_H2,
                 fg=COLORS["ink"], bg=COLORS["card"]).pack(side="left")
        tk.Label(h, text="§ 02 · INPUT", font=("Consolas", 9),
                 fg=COLORS["ink_faint"], bg=COLORS["card"]).pack(side="right")

        tk.Frame(card, height=1, bg=COLORS["line"]).pack(fill="x", padx=24,
                                                          pady=(8, 18))

        # Grid 2 cột cho 8 đặc trưng
        form = tk.Frame(card, bg=COLORS["card"])
        form.pack(fill="both", expand=True, padx=24)
        form.columnconfigure(0, weight=1, uniform="f")
        form.columnconfigure(1, weight=1, uniform="f")

        for idx, (key, vi, unit, sample) in enumerate(FEATURES):
            r, c = divmod(idx, 2)
            self._build_field(form, r, c, key, vi, unit)

        # Nút bấm
        actions = tk.Frame(card, bg=COLORS["card"])
        actions.pack(fill="x", padx=24, pady=(20, 22))

        self._button(actions, "Dự đoán  →", self.on_predict,
                     bg=COLORS["ink"], fg=COLORS["card"]).pack(side="left")
        self._button(actions, "Mẫu giả định", self.on_fill_sample,
                     bg=COLORS["card"], fg=COLORS["ink"],
                     border=True).pack(side="left", padx=(8, 0))
        self._button(actions, "Đặt lại", self.on_reset,
                     bg=COLORS["card"], fg=COLORS["ink"],
                     border=True).pack(side="left", padx=(8, 0))

    def _build_field(self, parent, row, col, key, vi_name, unit):
        wrap = tk.Frame(parent, bg=COLORS["card"])
        wrap.grid(row=row, column=col, sticky="ew",
                  padx=(0 if col == 0 else 12, 12 if col == 0 else 0),
                  pady=(0, 14))
        wrap.columnconfigure(0, weight=1)

        # Hàng nhãn
        top = tk.Frame(wrap, bg=COLORS["card"])
        top.grid(row=0, column=0, sticky="ew")
        tk.Label(top, text=key, font=("Segoe UI", 10, "bold"),
                 fg=COLORS["ink"], bg=COLORS["card"]).pack(side="left")
        tk.Label(top, text=f"  {vi_name}", font=("Segoe UI", 9),
                 fg=COLORS["ink_faint"], bg=COLORS["card"]).pack(side="left")
        tk.Label(top, text=unit, font=("Consolas", 9),
                 fg=COLORS["ink_faint"], bg=COLORS["card"]).pack(side="right")

        # Ô nhập (Entry với border-bottom giả lập bằng frame)
        entry_wrap = tk.Frame(wrap, bg=COLORS["line"])  # đường gạch dưới
        entry_wrap.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        e = tk.Entry(entry_wrap, font=FONT_INPUT,
                     bg=COLORS["card"], fg=COLORS["ink"],
                     bd=0, highlightthickness=0,
                     insertbackground=COLORS["ink"])
        e.pack(fill="x", padx=2, pady=(2, 2), ipady=4)
        e.bind("<Return>", lambda ev: self.on_predict())
        self.entries[key] = e

    # ----------------------------------------------------------------------
    # RESULT PANEL — verdict, score bar, đóng góp
    # ----------------------------------------------------------------------
    def _build_result(self, parent):
        card = tk.Frame(parent, bg=COLORS["card"],
                        highlightbackground=COLORS["line"],
                        highlightthickness=1)
        card.grid(row=0, column=1, sticky="nsew")

        h = tk.Frame(card, bg=COLORS["card"])
        h.pack(fill="x", padx=24, pady=(20, 8))
        tk.Label(h, text="Kết quả", font=FONT_H2,
                 fg=COLORS["ink"], bg=COLORS["card"]).pack(side="left")
        tk.Label(h, text="§ 03 · OUTPUT", font=("Consolas", 9),
                 fg=COLORS["ink_faint"], bg=COLORS["card"]).pack(side="right")

        tk.Frame(card, height=1, bg=COLORS["line"]).pack(fill="x", padx=24,
                                                          pady=(8, 18))

        # ===== Verdict =====
        self.verdict_frame = tk.Frame(card, bg=COLORS["card"])
        self.verdict_frame.pack(fill="x", padx=24)

        self.verdict_eyebrow = tk.Label(
            self.verdict_frame, text="TRẠNG THÁI",
            font=("Consolas", 9), fg=COLORS["ink_faint"], bg=COLORS["card"]
        )
        self.verdict_eyebrow.pack(anchor="w")

        self.verdict_text = tk.Label(
            self.verdict_frame, text="Chưa có dự đoán.",
            font=FONT_VERDICT, fg=COLORS["ink_faint"], bg=COLORS["card"],
            wraplength=380, justify="left"
        )
        self.verdict_text.pack(anchor="w", pady=(8, 6))

        self.verdict_desc = tk.Label(
            self.verdict_frame,
            text="Nhập đầy đủ 8 chỉ số và nhấn Dự đoán.",
            font=("Segoe UI", 10), fg=COLORS["ink_soft"],
            bg=COLORS["card"], wraplength=380, justify="left"
        )
        self.verdict_desc.pack(anchor="w")

        tk.Frame(card, height=1, bg=COLORS["line"]).pack(fill="x", padx=24,
                                                          pady=(18, 14))

        # ===== Score bar =====
        self.score_section = tk.Frame(card, bg=COLORS["card"])
        self.score_section.pack(fill="x", padx=24)

        sh = tk.Frame(self.score_section, bg=COLORS["card"])
        sh.pack(fill="x")
        tk.Label(sh, text="ĐIỂM PERCEPTRON (w·x + b)",
                 font=("Consolas", 9), fg=COLORS["ink_faint"],
                 bg=COLORS["card"]).pack(side="left")
        self.score_value_lbl = tk.Label(sh, text="—",
                                         font=("Consolas", 11, "bold"),
                                         fg=COLORS["ink"], bg=COLORS["card"])
        self.score_value_lbl.pack(side="right")

        # Canvas vẽ thanh điểm
        self.score_canvas = tk.Canvas(self.score_section, height=14,
                                       bg=COLORS["card"],
                                       highlightthickness=0)
        self.score_canvas.pack(fill="x", pady=(8, 4))
        self.score_canvas.bind("<Configure>", self._redraw_score)
        self._last_score = None

        ax = tk.Frame(self.score_section, bg=COLORS["card"])
        ax.pack(fill="x")
        tk.Label(ax, text="← Không TĐ", font=("Consolas", 8),
                 fg=COLORS["ink_faint"], bg=COLORS["card"]).pack(side="left")
        tk.Label(ax, text="0", font=("Consolas", 8),
                 fg=COLORS["ink_faint"], bg=COLORS["card"]).pack()
        tk.Label(ax, text="Tiểu đường →", font=("Consolas", 8),
                 fg=COLORS["ink_faint"], bg=COLORS["card"]).pack(side="right")

        tk.Frame(card, height=1, bg=COLORS["line"]).pack(fill="x", padx=24,
                                                          pady=(18, 14))

        # ===== Contributions =====
        contrib_h = tk.Frame(card, bg=COLORS["card"])
        contrib_h.pack(fill="x", padx=24)
        tk.Label(contrib_h, text="ĐÓNG GÓP CỦA TỪNG ĐẶC TRƯNG",
                 font=("Consolas", 9), fg=COLORS["ink_faint"],
                 bg=COLORS["card"]).pack(anchor="w")

        self.contrib_frame = tk.Frame(card, bg=COLORS["card"])
        self.contrib_frame.pack(fill="both", expand=True, padx=24,
                                 pady=(10, 22))
        self._build_contrib_rows()

    def _build_contrib_rows(self):
        """Tạo sẵn 8 hàng đóng góp (ẩn ban đầu)."""
        for key, *_ in FEATURES:
            row = tk.Frame(self.contrib_frame, bg=COLORS["card"])
            row.pack(fill="x", pady=2)
            row.columnconfigure(1, weight=1)

            name_lbl = tk.Label(row, text=key, font=("Segoe UI", 9),
                                 fg=COLORS["ink_soft"], bg=COLORS["card"],
                                 width=22, anchor="w")
            name_lbl.grid(row=0, column=0, sticky="w")

            canvas = tk.Canvas(row, height=10, bg=COLORS["card"],
                                highlightthickness=0)
            canvas.grid(row=0, column=1, sticky="ew", padx=8)

            val_lbl = tk.Label(row, text="—", font=("Consolas", 9),
                                fg=COLORS["ink_soft"], bg=COLORS["card"],
                                width=7, anchor="e")
            val_lbl.grid(row=0, column=2, sticky="e")

            self.contrib_bars[key] = {
                "name": name_lbl, "canvas": canvas, "val": val_lbl,
                "row": row, "data": 0.0, "max_abs": 1.0,
            }
            canvas.bind("<Configure>",
                         lambda ev, k=key: self._redraw_contrib(k))

    # ----------------------------------------------------------------------
    # NÚT BẤM (vẽ tay vì tk button mặc định xấu)
    # ----------------------------------------------------------------------
    def _button(self, parent, text, command, bg, fg, border=False):
        btn = tk.Label(parent, text=text, font=FONT_BTN,
                        bg=bg, fg=fg, padx=18, pady=10, cursor="hand2",
                        highlightbackground=COLORS["ink"] if border else bg,
                        highlightthickness=1 if border else 0)
        btn.bind("<Button-1>", lambda e: command())
        # Hover effect
        hover_bg = COLORS["accent_deep"] if bg == COLORS["ink"] else COLORS["bg"]
        btn.bind("<Enter>", lambda e: btn.config(bg=hover_bg))
        btn.bind("<Leave>", lambda e: btn.config(bg=bg))
        return btn

    # ----------------------------------------------------------------------
    # NẠP CSV
    # ----------------------------------------------------------------------
    def _auto_load_csv(self):
        """Tự động tìm diabetes.csv trong thư mục hiện tại; nếu không thì hỏi."""
        candidates = ["diabetes.csv",
                       os.path.join(os.path.dirname(__file__), "diabetes.csv")]
        for path in candidates:
            if os.path.exists(path):
                self._load_csv(path)
                return
        # Không tìm thấy → mở dialog
        self.after(200, self._ask_csv_path)

    def _ask_csv_path(self):
        messagebox.showinfo(
            "Chọn file dữ liệu",
            "Không tìm thấy diabetes.csv trong thư mục. "
            "Vui lòng chọn file CSV để huấn luyện."
        )
        path = filedialog.askopenfilename(
            title="Chọn diabetes.csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if path:
            self._load_csv(path)
        else:
            self.status_lbl.config(text="⚠ Chưa nạp dữ liệu",
                                    fg=COLORS["warn"])

    def _load_csv(self, path):
        try:
            self.status_lbl.config(text="Đang huấn luyện...",
                                    fg=COLORS["ink_faint"])
            self.update_idletasks()
            self.dmodel.train(path)
            # Cập nhật stats
            self.stat_vals["train_acc"].config(
                text=f"{self.dmodel.train_acc*100:.2f}%")
            self.stat_vals["test_acc"].config(
                text=f"{self.dmodel.test_acc*100:.2f}%")
            self.stat_vals["split"].config(
                text=f"{self.dmodel.n_train}/{self.dmodel.n_test}")
            self.stat_vals["iter"].config(text=f"{self.dmodel.n_iter}")
            self.status_lbl.config(
                text=f"✓ Đã nạp {os.path.basename(path)} · "
                     f"Test acc {self.dmodel.test_acc*100:.1f}%",
                fg=COLORS["accent_deep"]
            )
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể nạp dữ liệu:\n{e}")
            self.status_lbl.config(text="⚠ Lỗi nạp dữ liệu",
                                    fg=COLORS["warn"])

    # ----------------------------------------------------------------------
    # SỰ KIỆN NÚT
    # ----------------------------------------------------------------------
    def on_predict(self):
        if self.dmodel.model is None:
            messagebox.showwarning("Chưa có mô hình",
                                    "Vui lòng nạp file dữ liệu trước.")
            return
        try:
            values = []
            for key, *_ in FEATURES:
                txt = self.entries[key].get().strip()
                if not txt:
                    raise ValueError(f"Thiếu giá trị '{key}'.")
                values.append(float(txt))
        except ValueError as e:
            messagebox.showwarning("Đầu vào không hợp lệ", str(e))
            return

        label, score, contribs = self.dmodel.predict(values)
        self._render_result(label, score, contribs)

    def on_fill_sample(self):
        for (key, _, _, sample) in FEATURES:
            self.entries[key].delete(0, "end")
            self.entries[key].insert(0, str(sample))
        # Tự động dự đoán nếu đã có mô hình
        if self.dmodel.model is not None:
            self.on_predict()

    def on_reset(self):
        for key in self.entries:
            self.entries[key].delete(0, "end")
        self.verdict_eyebrow.config(text="TRẠNG THÁI")
        self.verdict_text.config(text="Chưa có dự đoán.",
                                  fg=COLORS["ink_faint"])
        self.verdict_desc.config(
            text="Nhập đầy đủ 8 chỉ số và nhấn Dự đoán.")
        self.score_value_lbl.config(text="—")
        self.score_canvas.delete("all")
        self._last_score = None
        for key in self.contrib_bars:
            bar = self.contrib_bars[key]
            bar["data"] = 0.0
            bar["val"].config(text="—")
            bar["canvas"].delete("all")

    # ----------------------------------------------------------------------
    # HIỂN THỊ KẾT QUẢ
    # ----------------------------------------------------------------------
    def _render_result(self, label, score, contribs):
        # Verdict
        if label == 1:
            self.verdict_eyebrow.config(text="TRẠNG THÁI · 01")
            self.verdict_text.config(
                text="Có dấu hiệu nguy cơ tiểu đường.",
                fg=COLORS["warn"])
            self.verdict_desc.config(
                text=("Mô hình phân loại bệnh nhân vào nhóm dương tính. "
                      "Đây không phải chẩn đoán y khoa — hãy đến cơ sở y tế "
                      "để xét nghiệm chính xác."))
        else:
            self.verdict_eyebrow.config(text="TRẠNG THÁI · 00")
            self.verdict_text.config(
                text="Không có dấu hiệu tiểu đường rõ rệt.",
                fg=COLORS["accent_deep"])
            self.verdict_desc.config(
                text=("Mô hình phân loại bệnh nhân vào nhóm âm tính. "
                      "Tiếp tục duy trì lối sống lành mạnh và kiểm tra "
                      "định kỳ."))

        # Score
        sign = "+" if score >= 0 else ""
        self.score_value_lbl.config(text=f"{sign}{score:.3f}")
        self._last_score = score
        self._redraw_score()

        # Contributions — sắp xếp theo độ lớn
        names = [f[0] for f in FEATURES]
        max_abs = max(abs(c) for c in contribs) or 1.0
        # Cập nhật dữ liệu trước
        for key, val in zip(names, contribs):
            self.contrib_bars[key]["data"] = val
            self.contrib_bars[key]["max_abs"] = max_abs
            sign_c = "+" if val >= 0 else "−"
            self.contrib_bars[key]["val"].config(
                text=f"{sign_c}{abs(val):.2f}",
                fg=COLORS["warn"] if val > 0 else COLORS["accent"])

        # Sắp xếp lại thứ tự hiển thị theo |contribution| giảm dần
        sorted_keys = sorted(names,
                              key=lambda k: -abs(self.contrib_bars[k]["data"]))
        for k in sorted_keys:
            self.contrib_bars[k]["row"].pack_forget()
        for k in sorted_keys:
            self.contrib_bars[k]["row"].pack(fill="x", pady=2)

        # Vẽ lại tất cả thanh
        for k in names:
            self._redraw_contrib(k)

    def _redraw_score(self, event=None):
        c = self.score_canvas
        c.delete("all")
        w = c.winfo_width() or 300
        h = 14
        # Nền
        c.create_rectangle(0, 4, w, h - 2, fill=COLORS["bg"], outline="")
        # Vạch giữa
        c.create_line(w // 2, 0, w // 2, h, fill=COLORS["ink_faint"])

        if self._last_score is None:
            return

        # Clamp score vào [-6, +6]
        s = max(-6.0, min(6.0, self._last_score))
        if s >= 0:
            fill_color = COLORS["warn"]
            x0 = w // 2
            x1 = w // 2 + int((s / 6.0) * (w / 2))
        else:
            fill_color = COLORS["accent"]
            x1 = w // 2
            x0 = w // 2 + int((s / 6.0) * (w / 2))  # s âm
        c.create_rectangle(x0, 4, x1, h - 2, fill=fill_color, outline="")

    def _redraw_contrib(self, key):
        bar = self.contrib_bars[key]
        c = bar["canvas"]
        c.delete("all")
        w = c.winfo_width() or 200
        h = 10
        val = bar["data"]
        max_abs = bar["max_abs"]

        # Nền
        c.create_rectangle(0, 3, w, h - 1, fill=COLORS["bg"], outline="")
        # Vạch giữa
        c.create_line(w // 2, 0, w // 2, h, fill=COLORS["line"])

        if max_abs == 0 or val == 0:
            return
        # Độ rộng thanh, tỉ lệ với |val|/max_abs
        bar_w = int((abs(val) / max_abs) * (w / 2))
        if val >= 0:
            c.create_rectangle(w // 2, 3, w // 2 + bar_w, h - 1,
                                fill=COLORS["warn"], outline="")
        else:
            c.create_rectangle(w // 2 - bar_w, 3, w // 2, h - 1,
                                fill=COLORS["accent"], outline="")


# ============================================================================
# CHẠY ỨNG DỤNG
# ============================================================================
if __name__ == "__main__":
    app = DiabetesApp()
    app.mainloop()
