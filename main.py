"""
Association Rule Mining - Analisis Pola Belanja
Modern Light Theme - Clean, Bright, Professional
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import threading
import time
import os
import sys

try:
    from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
    from mlxtend.preprocessing import TransactionEncoder
except ImportError:
    os.system(f"{sys.executable} -m pip install mlxtend --quiet")
    from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
    from mlxtend.preprocessing import TransactionEncoder


# ── Modern Light Color Palette ─────────────────────────────────────────────────
BG          = "#F8FAFC"      # Very light gray-blue background
SURFACE     = "#FFFFFF"      # Pure white surface
CARD        = "#FFFFFF"      # White card background
CARD2       = "#F1F5F9"      # Slightly gray card
CARD3       = "#E2E8F0"      # Border/gray card
ACCENT      = "#3B82F6"      # Bright blue
ACCENT2     = "#10B981"      # Emerald green
ACCENT3     = "#F59E0B"      # Amber
ACCENT4     = "#8B5CF6"      # Violet
SUCCESS     = "#10B981"      # Green
WARNING     = "#F59E0B"      # Amber
DANGER      = "#EF4444"      # Red
INFO        = "#06B6D4"      # Cyan
TEXT        = "#0F172A"      # Dark slate for text
SUBTEXT     = "#475569"      # Medium slate
MUTED       = "#94A3B8"      # Light slate
BORDER      = "#E2E8F0"      # Light border
BORDER2     = "#CBD5E1"      # Medium light border
HIGHLIGHT   = "#EFF6FF"      # Blue-tinted highlight
GLASS       = "#FFFFFFCC"    # White glass effect

STEP_DONE   = "#10B981"
STEP_ACT    = "#3B82F6"
STEP_IDLE   = "#CBD5E1"

FONT_TITLE  = ("Inter", 18, "bold")
FONT_H2     = ("Inter", 14, "bold")
FONT_H3     = ("Inter", 12, "bold")
FONT_LABEL  = ("Inter", 10)
FONT_LABEL_B= ("Inter", 10, "bold")
FONT_BODY   = ("Inter", 10)
FONT_SMALL  = ("Inter", 9)
FONT_MONO   = ("JetBrains Mono", 9)
FONT_BTN    = ("Inter", 10, "bold")
FONT_BTN_LG = ("Inter", 11, "bold")
FONT_STAT   = ("Inter", 24, "bold")


# ══════════════════════════════════════════════════════════════════════════════
class HoverButton(tk.Button):
    """Modern button with smooth hover effects"""
    def __init__(self, parent, **kwargs):
        self.default_bg = kwargs.pop('bg', ACCENT)
        self.hover_bg = kwargs.pop('hover_bg', "#2563EB")
        self.default_fg = kwargs.pop('fg', "white")
        super().__init__(parent, **kwargs)
        self.bind("<Enter>", self.on_enter)
        self.bind("<Leave>", self.on_leave)
        
    def on_enter(self, e):
        self.configure(bg=self.hover_bg)
        
    def on_leave(self, e):
        self.configure(bg=self.default_bg)


class Tooltip:
    def __init__(self, widget, text):
        self.widget = widget
        self.text   = text
        self.tw     = None
        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)

    def show(self, event=None):
        x = self.widget.winfo_rootx() + 22
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self.tw = tk.Toplevel(self.widget)
        self.tw.wm_overrideredirect(True)
        self.tw.wm_geometry(f"+{x}+{y}")
        
        frame = tk.Frame(self.tw, bg=SURFACE, highlightthickness=1, 
                        highlightbackground=BORDER)
        frame.pack()
        lbl = tk.Label(frame, text=self.text, font=FONT_SMALL,
                       bg=SURFACE, fg=SUBTEXT,
                       padx=12, pady=8, wraplength=260, justify="left")
        lbl.pack()

    def hide(self, event=None):
        if self.tw:
            self.tw.destroy()
            self.tw = None


# ══════════════════════════════════════════════════════════════════════════════
class ScrollableFrame(tk.Frame):
    """Smooth-scrolling frame"""
    def __init__(self, parent, bg=BG, **kwargs):
        super().__init__(parent, bg=bg, **kwargs)

        self.canvas = tk.Canvas(self, bg=bg, bd=0, highlightthickness=0,
                                yscrollcommand=self._on_scroll)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical",
                                       command=self.canvas.yview)
        self.inner = tk.Frame(self.canvas, bg=bg)
        self.inner_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")

        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        self.inner.bind("<Configure>", self._on_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)

        self.canvas.bind("<MouseWheel>", self._on_mousewheel)
        self.inner.bind("<MouseWheel>", self._on_mousewheel)
        self._bind_children_scroll(self.inner)

    def _bind_children_scroll(self, widget):
        widget.bind("<MouseWheel>", self._on_mousewheel)
        for child in widget.winfo_children():
            self._bind_children_scroll(child)

    def _on_scroll(self, *args):
        self.canvas.yview(*args)

    def _on_configure(self, event):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        self.canvas.itemconfig(self.inner_id, width=event.width)

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def rebind_scroll(self):
        self._bind_children_scroll(self.inner)


# ══════════════════════════════════════════════════════════════════════════════
class AssociationMiningApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Analisis Pola Belanja · Association Rule Mining")
        self.configure(bg=BG)
        self.geometry("1500x900")
        self.minsize(1200, 700)

        self.df_raw      = None
        self.rules_df    = None
        self._full_path  = ""
        self._adv_visible= False
        self._sort_asc   = {}

        self._setup_styles()
        self._build_ui()

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")

        # Notebook styling
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab",
                        background=SURFACE, foreground=SUBTEXT,
                        font=FONT_LABEL_B, padding=[20, 12])
        style.map("TNotebook.Tab",
                  background=[("selected", CARD2), ("active", HIGHLIGHT)],
                  foreground=[("selected", ACCENT), ("active", ACCENT)])

        # Treeview styling
        style.configure("Treeview",
                        background=SURFACE, foreground=TEXT,
                        fieldbackground=SURFACE, rowheight=34,
                        font=FONT_BODY, borderwidth=0)
        style.configure("Treeview.Heading",
                        background=CARD2, foreground=SUBTEXT,
                        font=FONT_LABEL_B, relief="flat", padding=[12, 10])
        style.map("Treeview",
                  background=[("selected", HIGHLIGHT)],
                  foreground=[("selected", ACCENT)])
        style.map("Treeview.Heading",
                  background=[("active", HIGHLIGHT)])

        # Progressbar styling
        style.configure("Blue.Horizontal.TProgressbar",
                        troughcolor=CARD3, background=ACCENT,
                        thickness=5, borderwidth=0)
        style.configure("Green.Horizontal.TProgressbar",
                        troughcolor=CARD3, background=SUCCESS,
                        thickness=5, borderwidth=0)

        # Combobox styling
        style.configure("TCombobox",
                        fieldbackground=SURFACE, background=SURFACE,
                        foreground=TEXT, selectforeground=TEXT,
                        selectbackground=ACCENT, arrowcolor=ACCENT,
                        bordercolor=BORDER, padding=8)
        style.map("TCombobox",
                  fieldbackground=[("readonly", SURFACE)],
                  foreground=[("readonly", TEXT)],
                  selectbackground=[("readonly", ACCENT)])

        # Scrollbar styling
        style.configure("Vertical.TScrollbar",
                        background=CARD3, troughcolor=BG,
                        arrowcolor=SUBTEXT, relief="flat", borderwidth=0)
        style.configure("Horizontal.TScrollbar",
                        background=CARD3, troughcolor=BG,
                        arrowcolor=SUBTEXT, relief="flat", borderwidth=0)

    # ── MAIN LAYOUT ────────────────────────────────────────────────────────────
    def _build_ui(self):
        # Header with shadow effect
        hdr = tk.Frame(self, bg=SURFACE, height=70)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)

        left_hdr = tk.Frame(hdr, bg=SURFACE)
        left_hdr.pack(side="left", padx=28, pady=12)

        # Animated badge
        badge = tk.Label(left_hdr, text="  ✨  ", font=("Inter", 14),
                         bg=ACCENT, fg="white", padx=6, pady=4)
        badge.pack(side="left")
        
        tk.Label(left_hdr, text="  Analisis Pola Belanja",
                 font=FONT_TITLE, bg=SURFACE, fg=TEXT).pack(side="left")
        tk.Label(left_hdr,
                 text="  —  Association Rule Mining · Intelligence Analytics",
                 font=FONT_LABEL, bg=SURFACE, fg=MUTED).pack(side="left", padx=6)

        # Version badge
        version_frame = tk.Frame(hdr, bg=CARD2)
        version_frame.pack(side="right", padx=20, pady=18)
        tk.Label(version_frame, text="v3.0", font=FONT_SMALL,
                 bg=CARD2, fg=ACCENT, padx=12, pady=4).pack()

        # Subtle separator
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x")

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True)

        # LEFT sidebar
        sidebar_outer = tk.Frame(body, bg=BG, width=360)
        sidebar_outer.pack(side="left", fill="y")
        sidebar_outer.pack_propagate(False)

        self.sidebar = ScrollableFrame(sidebar_outer, bg=BG)
        self.sidebar.pack(fill="both", expand=True, padx=(0, 0))

        # Vertical divider
        divider = tk.Frame(body, bg=BORDER, width=1)
        divider.pack(side="left", fill="y", padx=0)

        # RIGHT content
        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True)

        self._build_wizard(self.sidebar.inner)
        self._build_results(right)

    # ──────────────────────────────────────────────────────────────────────────
    # WIZARD
    # ──────────────────────────────────────────────────────────────────────────
    def _build_wizard(self, parent):
        tk.Frame(parent, bg=BG, height=16).pack()

        self._build_step_indicator(parent)

        self.card_step1 = self._step_card(parent, "1", "Data Source", ACCENT)
        self._build_step1(self.card_step1)

        self.card_step2 = self._step_card(parent, "2", "Configuration", STEP_IDLE)
        self._build_step2(self.card_step2)

        self.card_step3 = self._step_card(parent, "3", "Execute Mining", STEP_IDLE)
        self._build_step3(self.card_step3)

        # Status bar
        status_frame = tk.Frame(parent, bg=SURFACE, highlightthickness=1, 
                                highlightbackground=BORDER)
        status_frame.pack(fill="x", padx=14, pady=(8, 14))
        
        self.lbl_status = tk.Label(status_frame, text="✓ Ready", 
                                   font=FONT_SMALL, bg=SURFACE, fg=SUCCESS,
                                   padx=12, pady=8, anchor="w")
        self.lbl_status.pack(fill="x")

        self.sidebar.rebind_scroll()

    def _build_step_indicator(self, parent):
        bar = tk.Frame(parent, bg=BG, padx=14)
        bar.pack(fill="x", pady=(0, 16))

        self.step_circles   = []
        self.step_labels_w  = []
        steps = ["Data", "Config", "Analyze"]

        for i, label in enumerate(steps):
            col = tk.Frame(bar, bg=BG)
            col.pack(side="left", expand=True)

            color = ACCENT if i == 0 else STEP_IDLE
            circ = tk.Label(col, text=str(i + 1),
                            font=("Inter", 10, "bold"),
                            width=3, height=1, bg=color, fg="white", 
                            relief="flat", pady=4)
            circ.pack(pady=(0, 4))
            self.step_circles.append(circ)

            lbl = tk.Label(col, text=label, font=FONT_SMALL,
                           bg=BG, fg=ACCENT if i == 0 else MUTED)
            lbl.pack()
            self.step_labels_w.append(lbl)

            if i < len(steps) - 1:
                line_f = tk.Frame(bar, bg=STEP_IDLE, height=2, width=30)
                line_f.pack(side="left", pady=8)

    def _step_card(self, parent, num, title, color):
        outer = tk.Frame(parent, bg=BG, padx=14, pady=6)
        outer.pack(fill="x")

        # Card with left accent border
        card_wrap = tk.Frame(outer, bg=color, padx=2)
        card_wrap.pack(fill="x")

        inner = tk.Frame(card_wrap, bg=SURFACE, padx=16, pady=16)
        inner.pack(fill="x")

        # Title row
        title_row = tk.Frame(inner, bg=SURFACE)
        title_row.pack(fill="x", pady=(0, 12))

        # Modern badge
        badge = tk.Label(title_row, text=f"  {num}  ",
                         font=("Inter", 10, "bold"),
                         bg=color, fg="white", padx=3)
        badge.pack(side="left", padx=(0, 12))
        
        tk.Label(title_row, text=title, font=FONT_H3,
                 bg=SURFACE, fg=TEXT).pack(side="left")

        return inner

    # ── Step 1: File Upload ─────────────────────────────────────────────
    def _build_step1(self, frame):
        # Drop zone
        drop = tk.Frame(frame, bg=CARD2, relief="flat",
                        highlightthickness=1, highlightbackground=BORDER)
        drop.pack(fill="x", pady=(0, 12))

        icon = tk.Label(drop, text="📂", font=("Inter", 32),
                        bg=CARD2, fg=ACCENT)
        icon.pack(pady=(16, 4))
        
        tk.Label(drop, text="Drop or Click to Upload",
                 font=FONT_LABEL_B, bg=CARD2, fg=TEXT).pack()
        tk.Label(drop, text="Excel Format · Online Retail II Dataset",
                 font=FONT_SMALL, bg=CARD2, fg=MUTED).pack(pady=(2, 8))

        self.var_filepath = tk.StringVar(value="")
        self.lbl_file = tk.Label(drop, textvariable=self.var_filepath,
                                 font=FONT_MONO, bg=CARD2, fg=ACCENT2,
                                 wraplength=300)
        self.lbl_file.pack(pady=(4, 12))

        btn_browse = HoverButton(drop, text="  Choose File  ",
                                 bg=ACCENT, fg="white",
                                 font=FONT_BTN,
                                 cursor="hand2", bd=0,
                                 command=self._browse_file)
        btn_browse.pack(pady=(0, 16))
        drop.bind("<Button-1>", lambda e: self._browse_file())

        # Year selector
        self._section_label(frame, "Select Year")

        self.var_sheet = tk.StringVar(value="Year 2009-2010")
        sheet_row = tk.Frame(frame, bg=SURFACE)
        sheet_row.pack(fill="x", pady=(0, 12))

        sheet_opts = [("2009–10", "Year 2009-2010"),
                      ("2010–11", "Year 2010-2011"),
                      ("Both",  "Keduanya")]
        
        self.sheet_btns = []
        for i, (lbl, val) in enumerate(sheet_opts):
            btn = tk.Button(sheet_row, text=lbl, font=FONT_SMALL,
                            bg=ACCENT if i == 0 else CARD2,
                            fg="white" if i == 0 else TEXT,
                            relief="flat", cursor="hand2", 
                            padx=12, pady=8,
                            command=lambda v=val, idx=i: self._select_sheet(v, idx))
            btn.pack(side="left", expand=True, fill="x",
                     padx=(0, 6 if i < 2 else 0))
            self.sheet_btns.append(btn)

        # Row limit
        limit_frame = tk.Frame(frame, bg=CARD2,
                               highlightthickness=1, highlightbackground=BORDER)
        limit_frame.pack(fill="x", pady=(0, 12))

        top_r = tk.Frame(limit_frame, bg=CARD2)
        top_r.pack(fill="x", padx=12, pady=(10, 4))
        
        tk.Label(top_r, text="⚡ Row Limit", font=FONT_LABEL_B,
                 bg=CARD2, fg=TEXT).pack(side="left")
        
        self.var_use_limit = tk.BooleanVar(value=True)
        chk = tk.Checkbutton(top_r, text="Enable",
                             variable=self.var_use_limit,
                             font=FONT_SMALL, bg=CARD2, fg=SUBTEXT,
                             selectcolor=CARD2, activebackground=CARD2,
                             command=self._toggle_maxrows)
        chk.pack(side="right")

        tk.Label(limit_frame, text="Optimized: 50,000 rows for best performance",
                 font=FONT_SMALL, bg=CARD2, fg=MUTED).pack(anchor="w", padx=12, pady=(2, 6))

        slid_r = tk.Frame(limit_frame, bg=CARD2)
        slid_r.pack(fill="x", padx=12, pady=(0, 12))

        self.var_maxrows = tk.IntVar(value=50000)
        self.lbl_maxrows_val = tk.Label(slid_r, text="50,000 rows",
                                        font=FONT_MONO, width=12,
                                        bg=CARD2, fg=ACCENT2)
        self.lbl_maxrows_val.pack(side="right")

        self.slider_maxrows = tk.Scale(
            slid_r, from_=5000, to=500000, resolution=5000,
            variable=self.var_maxrows, orient="horizontal",
            bg=CARD2, fg=SUBTEXT, troughcolor=BORDER2,
            highlightthickness=0, showvalue=False, 
            activebackground=ACCENT,
            command=self._update_maxrows_label)
        self.slider_maxrows.pack(side="left", fill="x", expand=True, padx=(0, 12))
        Tooltip(self.slider_maxrows,
                "Left = faster processing\nRight = more complete data")

        # Load button
        self.btn_load = HoverButton(
            frame, text="📥  Load Data",
            bg=SUCCESS, fg="white", hover_bg="#059669",
            font=FONT_BTN_LG, pady=12, cursor="hand2", bd=0,
            command=self._load_data)
        self.btn_load.pack(fill="x", pady=(4, 0))

        # Progress
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(frame, variable=self.progress_var,
                                            mode="indeterminate", 
                                            style="Blue.Horizontal.TProgressbar")
        
        # Info box
        self.info_box = tk.Frame(frame, bg="#ECFDF5",
                                 highlightthickness=1, highlightbackground=SUCCESS)
        self.lbl_info = tk.Label(self.info_box, text="", font=FONT_SMALL,
                                 bg="#ECFDF5", fg=SUCCESS,
                                 justify="left", wraplength=300, padx=12, pady=10)
        self.lbl_info.pack()

    def _section_label(self, parent, text):
        f = tk.Frame(parent, bg=SURFACE)
        f.pack(fill="x", pady=(8, 6))
        tk.Label(f, text=text, font=FONT_LABEL_B,
                 bg=SURFACE, fg=SUBTEXT).pack(anchor="w")

    def _select_sheet(self, val, idx):
        self.var_sheet.set(val)
        for i, b in enumerate(self.sheet_btns):
            b.configure(bg=ACCENT if i == idx else CARD2,
                        fg="white" if i == idx else TEXT)

    def _update_maxrows_label(self, val=None):
        v = int(self.var_maxrows.get())
        self.lbl_maxrows_val.configure(text=f"{v:,} rows")

    def _toggle_maxrows(self):
        if self.var_use_limit.get():
            self.slider_maxrows.configure(state="normal")
            self.lbl_maxrows_val.configure(fg=ACCENT2)
        else:
            self.slider_maxrows.configure(state="disabled")
            self.lbl_maxrows_val.configure(fg=MUTED, text="All rows")

    # ── Step 2: Configuration ─────────────────────────────────────────────────
    def _build_step2(self, frame):
        self._section_label(frame, "🌍 Country Filter")
        tk.Label(frame, text="Select specific country or analyze all transactions",
                 font=FONT_SMALL, bg=SURFACE, fg=MUTED).pack(anchor="w", pady=(0, 8))

        self.var_country = tk.StringVar(value="Semua")
        self.combo_country = ttk.Combobox(frame, textvariable=self.var_country,
                                          state="readonly", font=FONT_LABEL)
        self.combo_country["values"] = ["Semua"]
        self.combo_country.pack(fill="x", pady=(0, 12))
        Tooltip(self.combo_country, "'All' = analyze without country filter")
        self.combo_country.bind("<<ComboboxSelected>>", self._on_country_changed)

        # Advanced toggle
        self.adv_toggle_btn = tk.Button(
            frame, text="⚙️  Advanced Settings  ▼",
            font=FONT_SMALL, bg=CARD2, fg=TEXT,
            relief="flat", cursor="hand2", pady=8, padx=12,
            command=self._toggle_advanced)
        self.adv_toggle_btn.pack(fill="x")

        # Advanced panel
        self.adv_frame = tk.Frame(frame, bg=CARD2, padx=14, pady=12)

        # Algorithm selection
        self._section_label(self.adv_frame, "Algorithm")
        self.var_algo = tk.StringVar(value="Apriori")
        algo_row = tk.Frame(self.adv_frame, bg=CARD2)
        algo_row.pack(fill="x", pady=(4, 12))
        
        for algo, tip, icon in [("Apriori", "Easy to understand, good for small-medium data", "🔍"),
                                ("FP-Growth", "Faster, ideal for large datasets", "⚡")]:
            rb_frame = tk.Frame(algo_row, bg=CARD2)
            rb_frame.pack(side="left", padx=(0, 20))
            tk.Label(rb_frame, text=icon, font=FONT_SMALL,
                     bg=CARD2).pack(side="left", padx=(0, 4))
            rb = tk.Radiobutton(rb_frame, text=algo, variable=self.var_algo, 
                                value=algo, font=FONT_LABEL, bg=CARD2, 
                                fg=TEXT, selectcolor=CARD2, activebackground=CARD2)
            rb.pack(side="left")
            Tooltip(rb, tip)

        # Parameter sliders
        self._adv_slider(self.adv_frame,
                         "Support Threshold", "var_minsup", 
                         0.005, 0.5, 0.005,
                         "Lower = more patterns\nHigher = only frequent items",
                         "%.3f", 0.02, "🎯")
        
        self._adv_slider(self.adv_frame,
                         "Confidence Threshold", "var_minconf", 
                         0.01, 1.0, 0.01,
                         "If A bought, probability of B\n0.5 = 50% likelihood",
                         "%.2f", 0.2, "✓")
        
        self._adv_slider(self.adv_frame,
                         "Minimum Lift", "var_minlift", 
                         1.0, 10.0, 0.5,
                         "Lift > 1 = genuine relationship\nHigher = stronger",
                         "%.1f", 1.0, "📈")

        # Max length
        tk.Label(self.adv_frame, text="Maximum Items per Itemset:",
                 font=FONT_LABEL_B, bg=CARD2, fg=TEXT).pack(anchor="w", pady=(10, 4))
        
        spin_frame = tk.Frame(self.adv_frame, bg=CARD2)
        spin_frame.pack(anchor="w")
        self.var_maxlen = tk.IntVar(value=3)
        spin = tk.Spinbox(spin_frame, from_=2, to=8, increment=1,
                          textvariable=self.var_maxlen, width=8,
                          font=FONT_MONO, bg=SURFACE, fg=TEXT,
                          buttonbackground=CARD3, relief="flat",
                          insertbackground=TEXT, highlightthickness=0)
        spin.pack()
        Tooltip(spin, "2-3 = simpler patterns\n4-5 = more complex combinations")

    def _adv_slider(self, parent, label, attr, lo, hi, step, tip, fmt, default, icon):
        row = tk.Frame(parent, bg=CARD2)
        row.pack(fill="x", pady=(8, 0))
        
        left = tk.Frame(row, bg=CARD2)
        left.pack(side="left")
        
        tk.Label(left, text=icon, font=FONT_SMALL,
                 bg=CARD2).pack(side="left", padx=(0, 6))
        tk.Label(left, text=label, font=FONT_LABEL_B,
                 bg=CARD2, fg=TEXT).pack(side="left")

        slider_row = tk.Frame(parent, bg=CARD2)
        slider_row.pack(fill="x", pady=(4, 8))
        
        var = tk.DoubleVar(value=default)
        setattr(self, attr, var)

        val_lbl = tk.Label(slider_row, text=fmt % default, font=FONT_MONO,
                           width=7, bg=CARD2, fg=ACCENT2)
        val_lbl.pack(side="right")

        slider = tk.Scale(slider_row, from_=lo, to=hi, resolution=step,
                          variable=var, orient="horizontal",
                          bg=CARD2, fg=SUBTEXT, troughcolor=BORDER2,
                          activebackground=ACCENT,
                          highlightthickness=0, showvalue=False,
                          command=lambda v, lbl=val_lbl, f=fmt:
                              lbl.configure(text=f % float(v)))
        slider.pack(side="left", fill="x", expand=True, padx=(0, 12))
        Tooltip(slider, tip)

    def _toggle_advanced(self):
        if self._adv_visible:
            self.adv_frame.pack_forget()
            self.adv_toggle_btn.configure(text="⚙️  Advanced Settings  ▼")
            self._adv_visible = False
        else:
            self.adv_frame.pack(fill="x", pady=(8, 0))
            self.adv_toggle_btn.configure(text="⚙️  Advanced Settings  ▲")
            self._adv_visible = True
        self.sidebar.rebind_scroll()

    # ── Step 3: Execution ─────────────────────────────────────────────────────
    def _build_step3(self, frame):
        self.btn_run = HoverButton(
            frame, text="🔍  Start Pattern Mining",
            bg=ACCENT, fg="white", hover_bg="#2563EB",
            font=FONT_BTN_LG, pady=16, cursor="hand2", bd=0,
            command=self._run_mining)
        self.btn_run.pack(fill="x")
        Tooltip(self.btn_run, "Begin association rule mining analysis")

        tk.Label(frame, text="⏱️  Processing time: 1-3 minutes depending on data size",
                 font=FONT_SMALL, bg=SURFACE, fg=MUTED,
                 wraplength=300, justify="left").pack(pady=(8, 0))

        self.mine_progress = ttk.Progressbar(frame, mode="indeterminate",
                                             style="Blue.Horizontal.TProgressbar")
        self.mine_status_lbl = tk.Label(frame, text="", font=FONT_SMALL,
                                        bg=SURFACE, fg=ACCENT2,
                                        wraplength=300, justify="left")

        self.btn_export = HoverButton(
            frame, text="💾  Export Results to CSV",
            bg=CARD2, fg=TEXT, hover_bg=CARD3,
            command=self._export_csv)
        self.btn_export.configure(state="disabled")
        self.btn_export.pack(fill="x", pady=(12, 0))
        Tooltip(self.btn_export, "Save all rules as CSV for Excel/analysis")

    # ──────────────────────────────────────────────────────────────────────────
    # RESULTS PANEL
    # ──────────────────────────────────────────────────────────────────────────
    def _build_results(self, parent):
        # Stats dashboard
        self.stat_vars = {}
        stats_frame = tk.Frame(parent, bg=BG)
        stats_frame.pack(fill="x", padx=20, pady=(16, 12))

        stat_defs = [
            ("stat_trx",   "Transactions",     "🧾", ACCENT,   SURFACE),
            ("stat_items", "Unique Products",   "📦", ACCENT2,  SURFACE),
            ("stat_freq",  "Patterns Found",    "🔗", ACCENT3,  SURFACE),
            ("stat_rules", "Association Rules", "⚡", INFO,     SURFACE),
        ]
        
        for key, label, icon, color, bg_c in stat_defs:
            box = tk.Frame(stats_frame, bg=bg_c,
                           highlightthickness=1, highlightbackground=BORDER)
            box.pack(side="left", expand=True, fill="x", padx=(0, 12))

            tk.Label(box, text=icon, font=("Inter", 24),
                     bg=bg_c).pack(pady=(16, 4))
            var = tk.StringVar(value="—")
            self.stat_vars[key] = var
            tk.Label(box, textvariable=var, font=FONT_STAT,
                     bg=bg_c, fg=color).pack()
            tk.Label(box, text=label, font=FONT_SMALL,
                     bg=bg_c, fg=MUTED).pack(pady=(4, 16))

        # Notebook
        nb_frame = tk.Frame(parent, bg=BG)
        nb_frame.pack(fill="both", expand=True, padx=20, pady=(0, 16))

        self.nb = ttk.Notebook(nb_frame)
        self.nb.pack(fill="both", expand=True)

        tab_summary = tk.Frame(self.nb, bg=BG)
        self.nb.add(tab_summary, text="  📊  Summary  ")
        self._build_summary_tab(tab_summary)

        tab_rules = tk.Frame(self.nb, bg=BG)
        self.nb.add(tab_rules, text="  📋  All Rules  ")
        self._build_rules_tab(tab_rules)

        tab_freq = tk.Frame(self.nb, bg=BG)
        self.nb.add(tab_freq, text="  🔢  Frequent Itemsets  ")
        self._build_freq_tab(tab_freq)

        tab_log = tk.Frame(self.nb, bg=BG)
        self.nb.add(tab_log, text="  📝  Execution Log  ")
        self._build_log_tab(tab_log)

    def _build_summary_tab(self, parent):
        # Empty state
        self.empty_state = tk.Frame(parent, bg=BG)
        self.empty_state.pack(expand=True, fill="both")

        inner_empty = tk.Frame(self.empty_state, bg=BG)
        inner_empty.place(relx=0.5, rely=0.45, anchor="center")

        tk.Label(inner_empty, text="🔮", font=("Inter", 56),
                 bg=BG, fg=ACCENT).pack()
        tk.Label(inner_empty, text="No Analysis Results Yet",
                 font=FONT_H2, bg=BG, fg=TEXT).pack(pady=(8, 0))
        tk.Label(inner_empty,
                 text="Load data → Configure filters → Click \"Start Pattern Mining\"",
                 font=FONT_BODY, bg=BG, fg=MUTED).pack(pady=(6, 0))

        # Quick guide
        guide_frame = tk.Frame(inner_empty, bg=SURFACE,
                               highlightthickness=1, highlightbackground=BORDER)
        guide_frame.pack(pady=(24, 0), fill="x", padx=20)
        
        for step, desc, icon in [
            ("1. Load Data",   "Select Excel file & click 'Load Data'", "📁"),
            ("2. Configure",   "Choose country & advanced parameters", "⚙️"),
            ("3. Analyze",     "Click 'Start Pattern Mining'", "🔍"),
        ]:
            row = tk.Frame(guide_frame, bg=SURFACE)
            row.pack(fill="x", padx=16, pady=10)
            tk.Label(row, text=icon, font=FONT_BODY,
                     bg=SURFACE).pack(side="left", padx=(0, 12))
            tk.Label(row, text=step, font=FONT_LABEL_B,
                     bg=SURFACE, fg=ACCENT, width=14, anchor="w").pack(side="left")
            tk.Label(row, text=desc, font=FONT_LABEL,
                     bg=SURFACE, fg=SUBTEXT, anchor="w").pack(side="left")

        # Result frame
        self.result_frame = tk.Frame(parent, bg=BG)

        hdr_lbl = tk.Frame(self.result_frame, bg=SURFACE,
                           highlightthickness=1, highlightbackground=BORDER)
        hdr_lbl.pack(fill="x", padx=2, pady=(2, 10))
        
        tk.Label(hdr_lbl, text="🏆  Top 10 Strongest Rules",
                 font=FONT_H2, bg=SURFACE, fg=TEXT,
                 padx=20, pady=12).pack(side="left")
        tk.Label(hdr_lbl,
                 text="Sorted by Lift (relationship strength)",
                 font=FONT_SMALL, bg=SURFACE, fg=MUTED,
                 padx=12, pady=12).pack(side="left")

        legend = tk.Frame(self.result_frame, bg=BG)
        legend.pack(fill="x", pady=(0, 8))
        for lbl, col, marker in [("Lift > 3 : Very Strong", SUCCESS, "●"),
                                 ("Lift > 2 : Strong", ACCENT2, "●"),
                                 ("Lift ≥ 1 : Relevant", MUTED, "●")]:
            tk.Label(legend, text=f"{marker} {lbl}", font=FONT_SMALL,
                     bg=BG, fg=col).pack(side="left", padx=(0, 20))

        self.top_text = tk.Text(self.result_frame, font=FONT_MONO,
                                bg=SURFACE, fg=TEXT,
                                relief="flat", state="disabled", 
                                wrap="none", padx=16, pady=14,
                                insertbackground=TEXT,
                                selectbackground=HIGHLIGHT,
                                spacing1=2, spacing2=2)
        
        sb = ttk.Scrollbar(self.result_frame, orient="vertical",
                           command=self.top_text.yview)
        xb = ttk.Scrollbar(self.result_frame, orient="horizontal",
                           command=self.top_text.xview)
        self.top_text.configure(yscrollcommand=sb.set, xscrollcommand=xb.set)
        sb.pack(side="right", fill="y")
        xb.pack(side="bottom", fill="x")
        self.top_text.pack(fill="both", expand=True, padx=2)
        self._summary_tags_configured = False

    def _build_rules_tab(self, parent):
        # Filter toolbar
        toolbar = tk.Frame(parent, bg=SURFACE, pady=12, padx=16)
        toolbar.pack(fill="x")

        tk.Label(toolbar, text="🔎  Min Lift Filter:",
                 font=FONT_LABEL_B, bg=SURFACE, fg=TEXT).pack(side="left", padx=(0, 10))

        self.var_filter_lift = tk.DoubleVar(value=1.0)
        spin = tk.Spinbox(toolbar, from_=1.0, to=20.0, increment=0.5, width=8,
                          textvariable=self.var_filter_lift, font=FONT_MONO,
                          bg=SURFACE, fg=TEXT, relief="flat",
                          buttonbackground=CARD3, insertbackground=TEXT,
                          highlightthickness=0)
        spin.pack(side="left")
        Tooltip(spin, "Show only rules with Lift ≥ this value")

        HoverButton(toolbar, text="  Apply Filter  ", 
                    bg=ACCENT, fg="white", hover_bg="#2563EB",
                    pady=6, command=self._apply_filter).pack(side="left", padx=12)

        self.lbl_rule_count = tk.Label(toolbar, text="", font=FONT_SMALL,
                                       bg=SURFACE, fg=ACCENT2)
        self.lbl_rule_count.pack(side="right")

        tk.Frame(parent, bg=BORDER, height=1).pack(fill="x")

        # Table
        cols = ["antecedents", "consequents", "support", "confidence", "lift", "leverage", "conviction"]
        col_labels = {
            "antecedents": "If Bought...",
            "consequents": "Then Bought...",
            "support":     "Support",
            "confidence":  "Confidence",
            "lift":        "Lift",
            "leverage":    "Leverage",
            "conviction":  "Conviction",
        }
        
        tbl_frame = tk.Frame(parent, bg=BG)
        tbl_frame.pack(fill="both", expand=True, padx=4, pady=4)

        self.tree = ttk.Treeview(tbl_frame, columns=cols,
                                 show="headings", selectmode="browse",
                                 style="Treeview")
        widths = [280, 180, 90, 100, 80, 100, 100]
        for c, w in zip(cols, widths):
            self.tree.heading(c, text=col_labels[c],
                              command=lambda _c=c: self._sort_tree(_c))
            self.tree.column(c, width=w,
                             anchor="w" if c in ("antecedents","consequents") else "center")

        ysb = ttk.Scrollbar(tbl_frame, orient="vertical",   command=self.tree.yview)
        xsb = ttk.Scrollbar(tbl_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
        ysb.pack(side="right",  fill="y")
        xsb.pack(side="bottom", fill="x")
        self.tree.pack(fill="both", expand=True)

    def _build_freq_tab(self, parent):
        tk.Label(parent, text="Product combinations that frequently appear together in transactions",
                 font=FONT_SMALL, bg=BG, fg=MUTED).pack(anchor="w", padx=16, pady=(12, 6))
        tk.Frame(parent, bg=BORDER, height=1).pack(fill="x", padx=16)

        cols = ["itemsets", "support", "length"]
        col_labels = {"itemsets": "Product Combinations",
                      "support": "Frequency (Support)",
                      "length": "# Products"}
        
        fr = tk.Frame(parent, bg=BG)
        fr.pack(fill="both", expand=True, padx=16, pady=8)

        self.freq_tree = ttk.Treeview(fr, columns=cols, show="headings",
                                      selectmode="browse")
        for c in cols:
            self.freq_tree.heading(c, text=col_labels[c])
            self.freq_tree.column(c,
                                  width=400 if c == "itemsets" else 140,
                                  anchor="w" if c == "itemsets" else "center")
        
        ysb = ttk.Scrollbar(fr, orient="vertical",   command=self.freq_tree.yview)
        xsb = ttk.Scrollbar(fr, orient="horizontal", command=self.freq_tree.xview)
        self.freq_tree.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
        ysb.pack(side="right",  fill="y")
        xsb.pack(side="bottom", fill="x")
        self.freq_tree.pack(fill="both", expand=True)

    def _build_log_tab(self, parent):
        tk.Label(parent, text="📝  Technical execution log",
                 font=FONT_SMALL, bg=BG, fg=MUTED).pack(anchor="w", padx=16, pady=(12, 6))
        tk.Frame(parent, bg=BORDER, height=1).pack(fill="x", padx=16)

        self.log_text = tk.Text(parent, font=FONT_MONO, bg=SURFACE, fg=SUBTEXT,
                                relief="flat", state="disabled", wrap="word",
                                padx=16, pady=12, insertbackground=TEXT,
                                selectbackground=HIGHLIGHT,
                                spacing1=1, spacing2=1)
        
        sb = ttk.Scrollbar(parent, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y", padx=(0, 16))
        self.log_text.pack(fill="both", expand=True, padx=16, pady=8)

    # ──────────────────────────────────────────────────────────────────────────
    # ACTIONS (Business logic unchanged)
    # ──────────────────────────────────────────────────────────────────────────
    def _browse_file(self):
        path = filedialog.askopenfilename(
            filetypes=[("Excel files", "*.xlsx *.xls"), ("All", "*.*")])
        if not path:
            return
        self._full_path = path
        self.var_filepath.set(os.path.basename(path))
        self._log(f"File selected: {path}")
        self._prefetch_countries(path)

    def _prefetch_countries(self, path):
        def _fetch():
            try:
                sheet  = self.var_sheet.get()
                sheets = ["Year 2009-2010","Year 2010-2011"] \
                    if sheet == "Keduanya" else [sheet]
                frames = [pd.read_excel(path, sheet_name=s, usecols=["Country"])
                          for s in sheets]
                countries = ["Semua"] + sorted(
                    pd.concat(frames)["Country"].dropna().unique().tolist())
                self.after(0, lambda: (
                    self.combo_country.__setitem__("values", countries),
                    self.combo_country.set("Semua")))
            except Exception:
                pass
        threading.Thread(target=_fetch, daemon=True).start()

    def _on_country_changed(self, event=None):
        if self.df_raw is None:
            return
        sel = self.var_country.get()
        df_s = self.df_raw if sel == "Semua" \
               else self.df_raw[self.df_raw["Country"] == sel]
        self.stat_vars["stat_trx"].set(f"{df_s['Invoice'].nunique():,}")
        self.stat_vars["stat_items"].set(f"{df_s['Description'].nunique():,}")
        self._log(f"Country filter → {sel}: {len(df_s):,} rows")

    def _log(self, msg):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"[{time.strftime('%H:%M:%S')}]  {msg}\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _set_status(self, msg, color=SUBTEXT):
        self.lbl_status.configure(text=msg, fg=color)

    # ── LOAD ───────────────────────────────────────────────────────────────────
    def _load_data(self):
        path = self._full_path
        if not path or not os.path.exists(path):
            self._flash_error("File not found. Click 'Choose File' first.")
            return

        self.btn_load.configure(state="disabled", text="⏳  Loading…")
        self.progress_bar.pack(fill="x", pady=(8, 0))
        self.progress_bar.start(12)
        self.info_box.pack_forget()
        self._set_status("Loading data, please wait…", WARNING)
        self._log(f"Starting load: {path}")

        def _load():
            try:
                sheet  = self.var_sheet.get()
                sheets = ["Year 2009-2010","Year 2010-2011"] \
                    if sheet == "Keduanya" else [sheet]
                nrows  = int(self.var_maxrows.get()) if self.var_use_limit.get() else None

                frames = []
                for s in sheets:
                    frames.append(pd.read_excel(path, sheet_name=s, nrows=nrows))
                df = pd.concat(frames, ignore_index=True)

                df = df[df["Invoice"].notna()]
                df = df[~df["Invoice"].astype(str).str.startswith("C")]
                df = df[df["Quantity"] > 0]
                df = df[df["Customer ID"].notna()]
                df.dropna(subset=["Description"], inplace=True)
                df["Description"] = df["Description"].str.strip().str.upper()
                self.df_raw = df

                countries = ["Semua"] + sorted(df["Country"].dropna().unique().tolist())
                n_trx   = df["Invoice"].nunique()
                n_items = df["Description"].nunique()
                n_rows  = len(df)

                def _ui():
                    self.combo_country["values"] = countries
                    self.combo_country.set("Semua")
                    self.stat_vars["stat_trx"].set(f"{n_trx:,}")
                    self.stat_vars["stat_items"].set(f"{n_items:,}")
                    self.progress_bar.stop()
                    self.progress_bar.pack_forget()
                    self.btn_load.configure(state="normal", text="📥  Reload Data")
                    self.lbl_info.configure(
                        text=f"✅  Success!\n"
                             f"   {n_rows:,} rows  ·  {n_trx:,} transactions  ·  {n_items:,} products")
                    self.info_box.pack(fill="x", pady=(10, 0))
                    self._update_step_ui(step_done=1)
                    self._set_status("✓ Data loaded successfully", SUCCESS)
                    self._log(f"Complete: {n_rows:,} rows | {n_trx:,} transactions | {n_items:,} items")
                    self.sidebar.rebind_scroll()
                self.after(0, _ui)

            except Exception as e:
                def _err():
                    self.progress_bar.stop()
                    self.progress_bar.pack_forget()
                    self.btn_load.configure(state="normal", text="📥  Load Data")
                    self._set_status("✗ Failed to load data", DANGER)
                    self._log(f"ERROR: {e}")
                    messagebox.showerror("Load Failed",
                                         f"Error reading file:\n\n{e}\n\n"
                                         "Ensure the Excel file has the correct sheets.")
                self.after(0, _err)

        threading.Thread(target=_load, daemon=True).start()

    def _update_step_ui(self, step_done):
        for i, (circ, lbl) in enumerate(zip(self.step_circles, self.step_labels_w)):
            if i < step_done:
                circ.configure(bg=STEP_DONE, text="✓")
                lbl.configure(fg=STEP_DONE)
            elif i == step_done:
                circ.configure(bg=STEP_ACT, text=str(i+1))
                lbl.configure(fg=ACCENT)
            else:
                circ.configure(bg=STEP_IDLE, text=str(i+1))
                lbl.configure(fg=MUTED)

    def _flash_error(self, msg):
        err = tk.Toplevel(self)
        err.title("Alert")
        err.configure(bg=SURFACE)
        err.geometry("360x140")
        err.resizable(False, False)
        err.transient(self)
        
        tk.Label(err, text=f"⚠️  {msg}", font=FONT_BODY,
                 bg=SURFACE, fg=WARNING, wraplength=320,
                 justify="left", padx=24, pady=24).pack()
        
        HoverButton(err, text="  OK  ", bg=ACCENT, fg="white",
                    pady=6, command=err.destroy).pack(pady=(0, 20))

    # ── MINING (Logic unchanged) ───────────────────────────────────────────────
    def _run_mining(self):
        if self.df_raw is None:
            self._flash_error("Data not loaded yet.\nComplete Step 1 first.")
            return
        
        self.btn_run.configure(state="disabled", text="⏳  Mining patterns…")
        self.mine_progress.pack(fill="x", pady=(8, 0))
        self.mine_progress.start(12)
        self.mine_status_lbl.configure(text="Building transaction matrix…")
        self.mine_status_lbl.pack(anchor="w", pady=(4, 0))
        self._update_step_ui(step_done=2)
        threading.Thread(target=self._mining_thread, daemon=True).start()

    def _mining_thread(self):
        try:
            t0  = time.time()
            df  = self.df_raw.copy()
            country = self.var_country.get()
            if country != "Semua":
                df = df[df["Country"] == country]

            algo    = self.var_algo.get()
            minsup  = self.var_minsup.get()
            minconf = self.var_minconf.get()
            minlift = self.var_minlift.get()
            maxlen  = max(2, int(self.var_maxlen.get()))

            self._log(f"Mining | {algo} | sup={minsup:.4f} conf={minconf:.2f} lift={minlift:.1f}")

            def _status(msg):
                self.after(0, lambda: self.mine_status_lbl.configure(text=msg))
                self._log(msg)

            _status("Processing transaction data…")
            basket = (df.groupby(["Invoice", "Description"])["Quantity"]
                        .sum().unstack().fillna(0))
            basket = basket.map(lambda x: 1 if x > 0 else 0).astype(bool)

            _status(f"Finding patterns with {algo}…")
            if algo == "Apriori":
                freq = apriori(basket, min_support=minsup,
                               use_colnames=True, max_len=maxlen)
            else:
                freq = fpgrowth(basket, min_support=minsup,
                                use_colnames=True, max_len=maxlen)

            n_freq = len(freq)
            self.stat_vars["stat_freq"].set(f"{n_freq:,}")
            _status(f"{n_freq:,} patterns found. Generating rules…")

            if n_freq == 0:
                self.after(0, lambda: self._mining_done_error(
                    "No patterns found.\n💡 Decrease Support value in Advanced Settings."))
                return

            rules = association_rules(freq, metric="lift", min_threshold=minlift)
            rules = rules[rules["lift"] >= minlift]
            rules = rules[rules["confidence"] >= minconf]
            rules.sort_values("lift", ascending=False, inplace=True)
            rules.reset_index(drop=True, inplace=True)
            self.rules_df = rules

            n_rules = len(rules)
            elapsed = time.time() - t0
            self.stat_vars["stat_rules"].set(f"{n_rules:,}")
            self._log(f"Complete: {n_rules:,} rules | {elapsed:.1f} seconds")

            if n_rules == 0:
                self.after(0, lambda: self._mining_done_error(
                    "Patterns found but no rules meeting criteria.\n"
                    "💡 Decrease Confidence or Lift in Advanced Settings."))
                return

            self.after(0, lambda: self._populate_rules(rules))
            self.after(0, lambda: self._populate_freq(freq))
            self.after(0, lambda: self._populate_summary(rules))
            self.after(0, lambda: self._mining_done_success(n_rules, n_freq, elapsed))

        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            self._log(f"ERROR: {e}\n{tb}")
            self.after(0, lambda: self._mining_done_error(f"Error occurred:\n{e}"))

    def _mining_done_success(self, n_rules, n_freq, elapsed):
        self.mine_progress.stop()
        self.mine_progress.pack_forget()
        self.mine_status_lbl.pack_forget()
        self.btn_run.configure(state="normal", text="🔍  Re-run Mining")
        self.btn_export.configure(state="normal", bg=SUCCESS, fg="white")
        self._update_step_ui(step_done=3)
        self._set_status(
            f"✓ Complete in {elapsed:.1f}s  ·  {n_rules:,} rules from {n_freq:,} patterns",
            SUCCESS)
        self.sidebar.rebind_scroll()

        self.empty_state.pack_forget()
        self.result_frame.pack(fill="both", expand=True)
        self.nb.select(0)

    def _mining_done_error(self, msg):
        self.mine_progress.stop()
        self.mine_progress.pack_forget()
        self.mine_status_lbl.pack_forget()
        self.btn_run.configure(state="normal", text="🔍  Start Pattern Mining")
        self._set_status(f"⚠️  {msg.splitlines()[0]}", WARNING)
        self._flash_error(msg)

    # ── POPULATE ───────────────────────────────────────────────────────────────
    def _populate_rules(self, rules):
        for row in self.tree.get_children():
            self.tree.delete(row)
        
        for _, r in rules.iterrows():
            ant = ", ".join(list(r["antecedents"]))
            con = ", ".join(list(r["consequents"]))
            lift = r["lift"]
            tag = "high" if lift >= 3 else ("med" if lift >= 2 else "norm")
            self.tree.insert("", "end", values=(
                ant, con,
                f"{r['support']:.4f}",
                f"{r['confidence']:.4f}",
                f"{lift:.4f}",
                f"{r.get('leverage', 0):.4f}",
                f"{r.get('conviction', 0):.4f}",
            ), tags=(tag,))
        
        self.tree.tag_configure("high", background="#ECFDF5", foreground=SUCCESS)
        self.tree.tag_configure("med",  background="#EFF6FF", foreground=ACCENT2)
        self.tree.tag_configure("norm", background=SURFACE, foreground=TEXT)
        self.lbl_rule_count.configure(text=f"Total: {len(rules):,} rules")

    def _populate_freq(self, freq):
        for row in self.freq_tree.get_children():
            self.freq_tree.delete(row)
        
        for _, r in freq.sort_values("support", ascending=False).iterrows():
            items = ", ".join(sorted(list(r["itemsets"])))
            self.freq_tree.insert("", "end", values=(
                items, f"{r['support']:.4f}", len(r["itemsets"])))

    def _populate_summary(self, rules):
        self.top_text.configure(state="normal")
        self.top_text.delete("1.0", "end")

        if not self._summary_tags_configured:
            self.top_text.tag_configure("header",  foreground=MUTED, font=FONT_H3)
            self.top_text.tag_configure("divider", foreground=BORDER)
            self.top_text.tag_configure("high",    foreground=SUCCESS)
            self.top_text.tag_configure("med",     foreground=ACCENT2)
            self.top_text.tag_configure("normal",  foreground=TEXT)
            self.top_text.tag_configure("arrow",   foreground=ACCENT)
            self._summary_tags_configured = True

        top10  = rules.head(10)
        header = (f"{'#':<4} {'IF BOUGHT (Antecedent)':<44} "
                  f"{'':3} {'THEN BOUGHT (Consequent)':<32} "
                  f"{'Support':>9}  {'Confidence':>10}  {'Lift':>8}\n")
        self.top_text.insert("end", header, "header")
        self.top_text.insert("end", "─" * 118 + "\n", "divider")

        for i, (_, r) in enumerate(top10.iterrows(), 1):
            ant  = ", ".join(list(r["antecedents"]))[:41]
            con  = ", ".join(list(r["consequents"]))[:29]
            lift = r["lift"]
            tag  = "high" if lift >= 3 else ("med" if lift >= 2 else "normal")

            line = f"{i:<4} {ant:<44} "
            self.top_text.insert("end", line, tag)
            self.top_text.insert("end", "→   ", "arrow")
            rest = (f"{con:<32} "
                    f"{r['support']:>9.4f}  {r['confidence']:>10.4f}  {lift:>8.4f}\n")
            self.top_text.insert("end", rest, tag)

        self.top_text.configure(state="disabled")

    # ── FILTER & SORT ──────────────────────────────────────────────────────────
    def _apply_filter(self):
        if self.rules_df is None:
            return
        min_lift = self.var_filter_lift.get()
        filtered = self.rules_df[self.rules_df["lift"] >= min_lift]
        self._populate_rules(filtered)
        self._log(f"Filter Lift ≥ {min_lift}: {len(filtered):,} rules")

    def _sort_tree(self, col):
        data = [(self.tree.set(k, col), k) for k in self.tree.get_children("")]
        rev = self._sort_asc.get(col, True)
        try:
            data.sort(key=lambda x: float(x[0]), reverse=rev)
        except ValueError:
            data.sort(key=lambda x: x[0], reverse=rev)
        for ix, (_, k) in enumerate(data):
            self.tree.move(k, "", ix)
        self._sort_asc[col] = not rev

    # ── EXPORT ─────────────────────────────────────────────────────────────────
    def _export_csv(self):
        if self.rules_df is None:
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv"), ("All", "*.*")],
            initialfile="association_rules_analysis.csv")
        if not path:
            return
        try:
            exp = self.rules_df.copy()
            exp["antecedents"] = exp["antecedents"].apply(lambda x: ", ".join(list(x)))
            exp["consequents"] = exp["consequents"].apply(lambda x: ", ".join(list(x)))
            exp.to_csv(path, index=False)
            self._log(f"Exported: {path}")
            messagebox.showinfo("Export Successful ✅",
                                f"File saved!\n{os.path.basename(path)}\n"
                                f"{len(exp):,} association rules exported.")
        except Exception as e:
            self._log(f"ERROR export: {e}")
            messagebox.showerror("Export Failed", str(e))


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = AssociationMiningApp()
    app.mainloop()