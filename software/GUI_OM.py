"""
GUI_OM.py — Fabric Analyser optical scan control interface.

A Tkinter desktop GUI for interactive optical-microscopy (OM) scan
acquisition. It shows a live camera preview, lets the operator enter the
sample ID / depth and the yaw/pitch/roll pose-range steps, and runs the
scan on a background worker thread via ``src.ScanPipeline.run_scan`` while a
progress bar and console mirror the pipeline's stdout.

Camera / lightbox field values are persisted to ``gui_settings.json`` (next
to this file) via the SAVE and LOAD buttons.

Launch:
    python GUI_OM.py
(run from the ``software`` directory so ``src`` and ``config`` resolve).

Dependencies:
    - Tkinter (stdlib) for the UI
    - OpenCV (``cv2``) for camera capture / image I/O
    - Pillow (``PIL``) for rendering frames in the Tk label (optional; the
      preview is disabled if missing)
    - ``src.ScanPipeline`` for the actual scan, ``src.IceGimbal`` for the
      motorised gimbal / lightbox (optional; light control disabled if missing)

Saves images to:
  {DATA_FOLDER}/{sampleID}-ID/OM/{depth}/
        raw/         processed/         debug/
next to the UM folder created by the CNC ultrasound system.
"""

import json
import queue
import sys
import time
import threading
import tkinter as tk
import tkinter.messagebox
from tkinter import filedialog, ttk
import traceback
from datetime import datetime
from pathlib import Path

try:
    from PIL import Image, ImageTk
    _PIL_OK = True
except ImportError:
    _PIL_OK = False

import cv2

from src.ScanPipeline import ScanConfig, ScanProgress, run_scan

try:
    from src.IceGimbal import IceGimbal, IceGimbalError
    _GIMBAL_OK = True
except ImportError:
    _GIMBAL_OK = False

# ------------------------------------------------------------------
# Output root — same parent as the CNC ultrasound results
# ------------------------------------------------------------------
DATA_FOLDER = "G:/My Drive/LSBU/PhD/Results/GUI Store 2/"

# Hardware angle limits (degrees)
YAW_MAX   = 359
PITCH_MAX =  45
ROLL_MAX  =  45

# Default camera / lightbox settings (used when no gui_settings.json exists)
DEFAULT_LIGHT_PCT = 15.0
DEFAULT_FOCUS     = 440.0
DEFAULT_EXPOSURE  = -6.0
DEFAULT_GAIN      =  0.0

# ------------------------------------------------------------------
# Colour palette — identical to GUI.py (Ice CNC Ultrasound)
# ------------------------------------------------------------------
BG       = "#1e1e2e"
PANEL    = "#2a2a3e"
BORDER   = "#44475a"
FG       = "#cdd6f4"
GREEN    = "#a6e3a1"
RED      = "#f38ba8"
YELLOW   = "#f9e2af"
BLUE     = "#89b4fa"
CYAN     = "#89dceb"
GREY     = "#585b70"
DARK_RED = "#3b1218"

FONT   = ("Consolas", 10)
FONT_B = ("Consolas", 10, "bold")
FONT_S = ("Consolas",  9)

_BACKEND_MAP = {
    "CAP_DSHOW": cv2.CAP_DSHOW,
    "CAP_MSMF":  cv2.CAP_MSMF,
    "CAP_ANY":   cv2.CAP_ANY,
    "DSHOW":     cv2.CAP_DSHOW,
    "MSMF":      cv2.CAP_MSMF,
    "ANY":       cv2.CAP_ANY,
}

_GUI_SETTINGS_PATH = Path(__file__).parent / "gui_settings.json"

stop_event = threading.Event()


def _angle_list(step: int, max_angle: int) -> tuple:
    """Symmetric list centred on 0: 0, ±step, ±2·step … up to ±max_angle."""
    positives = list(range(0, max_angle + 1, step))
    negatives = [-v for v in positives if v > 0]
    return tuple(sorted(set(negatives + positives)))


def _yaw_list(step: int) -> tuple:
    """Yaw angles from 0 up to (but not including) 360 in ``step`` increments."""
    return tuple(range(0, 360, step))


def _fmt_eta(seconds: float) -> str:
    """Format a duration in seconds as an ``HH:MM:SS`` string."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02}:{m:02}:{s:02}"


# ------------------------------------------------------------------
# Redirect stdout into a queue so the GUI console picks it up
# ------------------------------------------------------------------
class _QueueWriter:
    """File-like stdout replacement that tees output to a queue line-by-line.

    Writes still go to the original stream; complete lines are also pushed to
    ``q`` so the GUI's main-thread poll loop can render them in the console
    panel (safe cross-thread hand-off — worker threads never touch Tk directly).
    """

    def __init__(self, q: queue.Queue, original):
        self._q        = q
        self._original = original
        self._buf      = ""

    def write(self, text):
        try:
            self._original.write(text)
        except (UnicodeEncodeError, OSError):
            pass  # Windows console may not support all Unicode characters
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line:
                self._q.put(line)

    def flush(self):
        self._original.flush()
        if self._buf.strip():
            self._q.put(self._buf.strip())
            self._buf = ""


# ------------------------------------------------------------------
# Main GUI class
# ------------------------------------------------------------------
class FabricScanGUI:
    """Main application window: scan controls, camera preview, console, progress.

    Owns the Tk widgets, the camera-preview thread, the scan worker thread, and
    the shared camera/light settings. All Tk widget updates happen on the main
    thread (via ``_poll``); worker threads communicate only through the log
    queue, the ``ScanProgress`` object, and ``stop_event``.
    """

    POLL_MS       = 150   # main-loop poll interval (ms) for log/preview/progress
    MAX_LOG_LINES = 1000  # console ring-buffer cap; oldest lines trimmed above this

    def __init__(self, root):
        self.root = root
        self.root.title("Fabric Analyser — Optical Scan")
        self.root.geometry("1180x920")
        self.root.config(bg=BG)
        self.root.resizable(True, True)

        self._scan_thread = None
        self._progress: ScanProgress | None = None
        self._log_lines   = 0
        self._errors      = []
        self._log_queue   = queue.Queue()
        self._log_file    = None   # open file handle; written on main thread
        self._scan_active = False  # True while a scan thread is alive

        self._preview_running = False
        self._preview_thread  = None
        self._latest_frame    = [None]  # index-0 shared with preview thread (GIL-safe)
        self._last_shown_path = ""      # path of the last scan image displayed

        self._gimbal_lock = threading.Lock()  # prevents concurrent GUI light calls

        # Camera/lightbox settings — read by preview thread and scan worker
        self._cam_settings = {
            "light_pct": DEFAULT_LIGHT_PCT,
            "focus":     DEFAULT_FOCUS,
            "exposure":  DEFAULT_EXPOSURE,
            "gain":      DEFAULT_GAIN,
        }

        self._build_ui()
        sys.stdout = _QueueWriter(self._log_queue, sys.__stdout__)

        # Route Tkinter callback exceptions to a messagebox so they never
        # try to write to sys.stderr (which can be None on Windows without a console)
        self.root.report_callback_exception = self._tk_exception_handler

        # Load persisted GUI settings (populates fields + self._cam_settings)
        self._load_gui_settings(silent=True)

        # Camera starts automatically on launch
        self._start_preview()

        # Lightbox on at startup — _load_gui_settings already called _apply_cam_settings
        # which triggers the light. If no saved settings exist, trigger it here.
        if not _GUI_SETTINGS_PATH.exists():
            self._set_light_async(self._cam_settings["light_pct"])

        self._poll()

    # ==================================================================
    # Tkinter exception handler — prevents stderr crashes on Windows
    # ==================================================================
    def _tk_exception_handler(self, exc, val, tb):
        """Show uncaught Tk-callback exceptions in a messagebox (never via stderr)."""
        msg = "".join(traceback.format_exception(exc, val, tb))
        print(f"ERROR: {val}")          # goes to console panel via _QueueWriter
        tkinter.messagebox.showerror("Unexpected error", msg[:1000])

    # ==================================================================
    # UI builder
    # ==================================================================
    def _build_ui(self):
        """Construct and lay out every Tk widget (called once from __init__)."""
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Scan.Horizontal.TProgressbar",
                        troughcolor=BORDER, background=GREEN,
                        bordercolor=BORDER, lightcolor=GREEN, darkcolor=GREEN)

        # ---- title / status bar ----
        top = tk.Frame(self.root, bg=PANEL, pady=8)
        top.pack(fill="x")

        tk.Label(top, text="FABRIC ANALYSER — OPTICAL SCAN", bg=PANEL, fg=CYAN,
                 font=("Consolas", 16, "bold")).pack(side="left", padx=14)

        self._status_var = tk.StringVar(value="IDLE")
        self._status_lbl = tk.Label(top, textvariable=self._status_var,
                                    bg=GREY, fg="white", font=FONT_B,
                                    padx=12, pady=4, width=22)
        self._status_lbl.pack(side="left", padx=10)

        # ---- scan control panel ----
        ctrl = tk.Frame(self.root, bg=PANEL, padx=14, pady=10)
        ctrl.pack(fill="x", padx=8, pady=8)
        ctrl.columnconfigure(1, weight=1)
        ctrl.columnconfigure(3, weight=1)

        # Row 0: Sample ID | Depth | buttons (rowspan=4)
        tk.Label(ctrl, text="Sample ID:", bg=PANEL, fg=GREY,
                 font=FONT).grid(row=0, column=0, sticky="e", padx=(0, 6), pady=(0, 6))
        self._sample_entry = tk.Entry(ctrl, width=22, bg=BORDER, fg=FG,
                                      insertbackground=FG, font=FONT_B, relief="flat")
        self._sample_entry.grid(row=0, column=1, sticky="w", padx=(0, 20), pady=(0, 6))

        tk.Label(ctrl, text="Depth:", bg=PANEL, fg=GREY,
                 font=FONT).grid(row=0, column=2, sticky="e", padx=(0, 6), pady=(0, 6))
        self._depth_entry = tk.Entry(ctrl, width=10, bg=BORDER, fg=FG,
                                     insertbackground=FG, font=FONT_B, relief="flat")
        self._depth_entry.grid(row=0, column=3, sticky="w", padx=(0, 20), pady=(0, 6))

        btn_frame = tk.Frame(ctrl, bg=PANEL)
        btn_frame.grid(row=0, column=4, rowspan=4, padx=(4, 0), sticky="n")
        tk.Button(btn_frame, text="START", width=10,
                  bg=GREEN, fg="#1e1e2e", font=FONT_B, relief="flat",
                  activebackground="#7dcc7d",
                  command=self._start).pack(pady=(0, 6))
        tk.Button(btn_frame, text="STOP", width=10,
                  bg=RED, fg="white", font=FONT_B, relief="flat",
                  activebackground="#cc6677",
                  command=self._stop).pack(pady=(0, 6))
        tk.Button(btn_frame, text="LOAD", width=10,
                  bg=BLUE, fg="#1e1e2e", font=FONT_B, relief="flat",
                  activebackground="#6a9fd8",
                  command=self._load_settings).pack(pady=(0, 6))
        tk.Button(btn_frame, text="SAVE\nSETTINGS", width=10,
                  bg=CYAN, fg="#1e1e2e", font=FONT_B, relief="flat",
                  activebackground="#6ec8d8",
                  command=self._save_gui_settings).pack()

        # Row 1: Yaw step | Pitch step
        tk.Label(ctrl, text="Yaw step °:", bg=PANEL, fg=GREY,
                 font=FONT).grid(row=1, column=0, sticky="e", padx=(0, 6))
        self._yaw_step = tk.Entry(ctrl, width=6, bg=BORDER, fg=FG,
                                  insertbackground=FG, font=FONT_B, relief="flat")
        self._yaw_step.insert(0, "36")
        self._yaw_step.grid(row=1, column=1, sticky="w", padx=(0, 20))

        tk.Label(ctrl, text="Pitch step °:", bg=PANEL, fg=GREY,
                 font=FONT).grid(row=1, column=2, sticky="e", padx=(0, 6))
        self._pitch_step = tk.Entry(ctrl, width=6, bg=BORDER, fg=FG,
                                    insertbackground=FG, font=FONT_B, relief="flat")
        self._pitch_step.insert(0, "12")
        self._pitch_step.grid(row=1, column=3, sticky="w", padx=(0, 20))

        # Row 2: Roll step | position-count preview
        tk.Label(ctrl, text="Roll step °:", bg=PANEL, fg=GREY,
                 font=FONT).grid(row=2, column=0, sticky="e", padx=(0, 6), pady=(6, 0))
        self._roll_step = tk.Entry(ctrl, width=6, bg=BORDER, fg=FG,
                                   insertbackground=FG, font=FONT_B, relief="flat")
        self._roll_step.insert(0, "12")
        self._roll_step.grid(row=2, column=1, sticky="w", pady=(6, 0))

        self._pos_var = tk.StringVar(value="")
        tk.Label(ctrl, textvariable=self._pos_var, bg=PANEL, fg=CYAN,
                 font=FONT_S).grid(row=2, column=2, columnspan=2,
                                   sticky="w", pady=(6, 0))

        # Row 3: output path preview
        tk.Label(ctrl, text="Output:", bg=PANEL, fg=GREY,
                 font=FONT_S).grid(row=3, column=0, sticky="e", padx=(0, 6), pady=(6, 0))
        self._path_var = tk.StringVar(value="—")
        tk.Label(ctrl, textvariable=self._path_var, bg=PANEL, fg=YELLOW,
                 font=FONT_S, anchor="w").grid(row=3, column=1, columnspan=4,
                                               sticky="w", pady=(6, 0))

        # Row 4: progress bar
        self._progress_bar = ttk.Progressbar(ctrl, style="Scan.Horizontal.TProgressbar",
                                             mode="determinate", maximum=100)
        self._progress_bar.grid(row=4, column=0, columnspan=5,
                                sticky="ew", pady=(10, 2))

        # Row 5: ETA / count label
        self._eta_var = tk.StringVar(value="")
        tk.Label(ctrl, textvariable=self._eta_var, bg=PANEL, fg=CYAN,
                 font=FONT_S, anchor="w").grid(row=5, column=0, columnspan=5, sticky="w")

        for entry in (self._sample_entry, self._depth_entry,
                      self._yaw_step, self._pitch_step, self._roll_step):
            entry.bind("<KeyRelease>", lambda _e: self._update_previews())

        # ---- camera / lightbox settings panel ----
        cam_cf = tk.Frame(self.root, bg=PANEL, padx=14, pady=8)
        cam_cf.pack(fill="x", padx=8, pady=(0, 4))

        tk.Label(cam_cf, text="CAMERA / LIGHT SETTINGS", bg=PANEL, fg=CYAN,
                 font=FONT_B).grid(row=0, column=0, columnspan=8,
                                   sticky="w", pady=(0, 4))

        # Four fields: Light % | Focus | Exposure | Gain
        _fields = [
            ("Light %:",   "_light_entry",    DEFAULT_LIGHT_PCT),
            ("Focus:",     "_focus_entry",     DEFAULT_FOCUS),
            ("Exposure:",  "_exposure_entry",  DEFAULT_EXPOSURE),
            ("Gain:",      "_gain_entry",      DEFAULT_GAIN),
        ]
        for col, (lbl_text, attr, default) in enumerate(_fields):
            tk.Label(cam_cf, text=lbl_text, bg=PANEL, fg=GREY, font=FONT).grid(
                row=1, column=col * 2, sticky="e", padx=(16 if col > 0 else 0, 4))
            entry = tk.Entry(cam_cf, width=8, bg=BORDER, fg=FG,
                             insertbackground=FG, font=FONT_B, relief="flat")
            entry.insert(0, str(default))
            entry.grid(row=1, column=col * 2 + 1, sticky="w")
            setattr(self, attr, entry)
            entry.bind("<FocusOut>", lambda _: self._apply_cam_settings())
            entry.bind("<Return>",   lambda _: self._apply_cam_settings())

        # ---- error panel ----
        ef = tk.Frame(self.root, bg=DARK_RED, padx=10, pady=6)
        ef.pack(fill="x", padx=8)

        self._err_count_lbl = tk.Label(ef, text="ERRORS  0",
                                       bg=DARK_RED, fg=RED, font=FONT_B)
        self._err_count_lbl.pack(anchor="w")

        self._err_text = tk.Text(ef, height=3, bg="#1a0608", fg=RED,
                                 font=FONT_S, relief="flat",
                                 state="disabled", wrap="none")
        err_sb = tk.Scrollbar(ef, command=self._err_text.yview, bg=DARK_RED)
        self._err_text.configure(yscrollcommand=err_sb.set)
        err_sb.pack(side="right", fill="y")
        self._err_text.pack(fill="x")

        # ---- bottom row: console (left, expands) + camera panel (right, fixed) ----
        bottom = tk.Frame(self.root, bg=BG)
        bottom.pack(fill="both", expand=True, padx=8, pady=(4, 8))

        # Console
        lf = tk.Frame(bottom, bg=PANEL, padx=8, pady=6)
        lf.pack(side="left", fill="both", expand=True, padx=(0, 4))

        tk.Label(lf, text="CONSOLE", bg=PANEL, fg=CYAN,
                 font=FONT_B).pack(anchor="w")

        self._console = tk.Text(lf, bg="#13131f", fg=FG, font=FONT_S,
                                relief="flat", state="disabled", wrap="none")
        sb_y = tk.Scrollbar(lf, command=self._console.yview, bg=PANEL)
        sb_x = tk.Scrollbar(lf, command=self._console.xview,
                             orient="horizontal", bg=PANEL)
        self._console.configure(yscrollcommand=sb_y.set, xscrollcommand=sb_x.set)
        sb_y.pack(side="right", fill="y")
        sb_x.pack(side="bottom", fill="x")
        self._console.pack(fill="both", expand=True)

        self._console.tag_config("error",  foreground=RED)
        self._console.tag_config("warn",   foreground=YELLOW)
        self._console.tag_config("save",   foreground=GREEN)
        self._console.tag_config("status", foreground=BLUE)
        self._console.tag_config("grey",   foreground=GREY)

        # Camera panel
        cf = tk.Frame(bottom, bg=PANEL, padx=8, pady=6, width=400)
        cf.pack(side="right", fill="y")
        cf.pack_propagate(False)

        tk.Label(cf, text="CAMERA", bg=PANEL, fg=CYAN,
                 font=FONT_B).pack(anchor="w")

        self._cam_lbl = tk.Label(cf, bg="#13131f", relief="flat",
                                 text="Starting camera…", fg=GREY, font=FONT_S,
                                 compound="center")
        self._cam_lbl.pack(fill="both", expand=True)

    # ==================================================================
    # Helper
    # ==================================================================
    @staticmethod
    def _get_float_field(entry: tk.Entry, default: float) -> float:
        """Parse an Entry as a float, falling back to ``default`` if invalid/empty."""
        try:
            return float(entry.get())
        except (ValueError, tk.TclError):
            return default

    # ==================================================================
    # Camera / lightbox settings
    # ==================================================================
    def _apply_cam_settings(self):
        """Read camera/light fields, update self._cam_settings, and push light change."""
        self._cam_settings["light_pct"] = self._get_float_field(
            self._light_entry, DEFAULT_LIGHT_PCT)
        self._cam_settings["focus"]     = self._get_float_field(
            self._focus_entry, DEFAULT_FOCUS)
        self._cam_settings["exposure"]  = self._get_float_field(
            self._exposure_entry, DEFAULT_EXPOSURE)
        self._cam_settings["gain"]      = self._get_float_field(
            self._gain_entry, DEFAULT_GAIN)
        if not self._scan_active:
            self._set_light_async(self._cam_settings["light_pct"])

    def _set_light_async(self, pct: float):
        """Fire-and-forget: set the lightbox brightness in a background thread."""
        if not _GIMBAL_OK:
            return
        threading.Thread(target=self._set_light_worker, args=(pct,), daemon=True).start()

    def _set_light_worker(self, pct: float):
        """Connect to the gimbal, set light level, then disconnect."""
        if self._scan_active:
            return  # scan manages its own gimbal connection
        if not self._gimbal_lock.acquire(blocking=False):
            return  # another GUI light call is already in flight
        try:
            with IceGimbal(auto_connect=True, timeout=2.0,
                           move_timeout=5.0, reset_delay_s=1.0) as g:
                g.set_light(pct)
        except IceGimbalError as e:
            print(f"[WARN] Light control: {e}")
        except Exception as e:
            print(f"[WARN] Light control: {e}")
        finally:
            self._gimbal_lock.release()

    def _load_gui_settings(self, silent: bool = False):
        """Load gui_settings.json and populate fields. Called on startup."""
        try:
            data = json.loads(_GUI_SETTINGS_PATH.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except Exception as e:
            if not silent:
                tkinter.messagebox.showerror("Load error",
                                             f"Could not read gui_settings.json:\n{e}")
            return

        def _set(entry, key, default):
            entry.delete(0, "end")
            entry.insert(0, str(data.get(key, default)))

        _set(self._light_entry,    "light_pct", DEFAULT_LIGHT_PCT)
        _set(self._focus_entry,    "focus",     DEFAULT_FOCUS)
        _set(self._exposure_entry, "exposure",  DEFAULT_EXPOSURE)
        _set(self._gain_entry,     "gain",      DEFAULT_GAIN)

        self._apply_cam_settings()
        if not silent:
            self.log(f"GUI settings loaded from {_GUI_SETTINGS_PATH.name}")

    def _save_gui_settings(self):
        """Write current camera/light field values to gui_settings.json."""
        self._apply_cam_settings()
        data = {
            "light_pct": self._cam_settings["light_pct"],
            "focus":     self._cam_settings["focus"],
            "exposure":  self._cam_settings["exposure"],
            "gain":      self._cam_settings["gain"],
        }
        try:
            _GUI_SETTINGS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
            self.log(f"GUI settings saved -> {_GUI_SETTINGS_PATH.name}")
        except Exception as e:
            tkinter.messagebox.showerror("Save error",
                                         f"Could not save gui_settings.json:\n{e}")

    # ==================================================================
    # Console write — called on the main thread via _poll
    # ==================================================================
    def log(self, line: str):
        """Append one line to the console panel (and log file), colour-tagged
        by content, trimming the ring buffer and mirroring errors to the error
        panel. Must be called on the main thread."""
        upper = line.upper()
        if   "ERROR" in upper:                         tag = "error"
        elif "[WARN]" in upper or "WARNING" in upper:  tag = "warn"
        elif "SAVED" in upper or "=== SCAN" in upper:  tag = "save"
        elif "/" in line and "%" in line:               tag = "status"
        elif "DEBUG" in upper:                          tag = "grey"
        else:                                           tag = ""

        if self._log_file is not None:
            ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            try:
                self._log_file.write(f"[{ts}] {line}\n")
            except OSError:
                pass

        self._console.config(state="normal")
        self._console.insert("end", line + "\n", (tag,) if tag else ())
        self._log_lines += 1
        if self._log_lines > self.MAX_LOG_LINES:
            self._console.delete("1.0", "2.0")
            self._log_lines -= 1
        self._console.see("end")
        self._console.config(state="disabled")

        if tag == "error":
            self._errors.append(line)
            self._err_count_lbl.config(text=f"ERRORS  {len(self._errors)}")
            self._err_text.config(state="normal")
            self._err_text.insert("end", line + "\n")
            self._err_text.see("end")
            self._err_text.config(state="disabled")

    # ==================================================================
    # Live path / position-count previews
    # ==================================================================
    def _update_previews(self):
        """Refresh the output-path label and the total-position-count label from
        the current field values (bound to ``<KeyRelease>`` on the entries)."""
        sid = self._sample_entry.get().strip()
        dep = self._depth_entry.get().strip()
        if sid and dep:
            self._path_var.set(f"{DATA_FOLDER}{sid}-ID/OM/{dep}/")
        elif sid:
            self._path_var.set(f"{DATA_FOLDER}{sid}-ID/OM/...")
        else:
            self._path_var.set("—")

        try:
            ys = int(self._yaw_step.get())
            ps = int(self._pitch_step.get())
            rs = int(self._roll_step.get())
            n_y = len(_yaw_list(ys))
            n_p = len(_angle_list(ps, PITCH_MAX))
            n_r = len(_angle_list(rs, ROLL_MAX))
            self._pos_var.set(
                f"{n_y} yaw x {n_p} pitch x {n_r} roll = {n_y * n_p * n_r} positions")
        except (ValueError, ZeroDivisionError):
            self._pos_var.set("")

    # ==================================================================
    # Camera preview
    # ==================================================================
    def _start_preview(self):
        """Start the live camera preview thread (reads camera index/backend from
        config/scan_config.json). No-op if already running or Pillow is missing."""
        if self._preview_running:
            return
        if not _PIL_OK:
            self._cam_lbl.config(text="Pillow not installed\n(pip install Pillow)")
            return

        camera_index   = 0
        camera_backend = cv2.CAP_DSHOW  # default avoids MSMF grab-frame errors
        try:
            cfg_path = Path(__file__).parent / "config" / "scan_config.json"
            cfg_json = json.loads(cfg_path.read_text(encoding="utf-8"))
            camera_index = int(cfg_json.get("camera_index", 0))
            bval = cfg_json.get("camera_backend")
            if isinstance(bval, str):
                camera_backend = _BACKEND_MAP.get(bval, cv2.CAP_DSHOW)
            elif isinstance(bval, int):
                camera_backend = bval
        except Exception:
            pass

        self._preview_running = True
        self._cam_lbl.config(image="", text="Starting camera…")
        self._preview_thread = threading.Thread(
            target=self._preview_loop, args=(camera_index, camera_backend), daemon=True)
        self._preview_thread.start()

    def _stop_preview(self):
        """Signal the preview thread to stop and clear the shared frame slot."""
        self._preview_running = False
        self._cam_lbl.config(image="", text="Camera paused")
        self._latest_frame[0] = None

    def _preview_loop(self, camera_index: int, camera_backend: int):
        """Background thread: grab frames (~10 fps) into ``self._latest_frame[0]``,
        re-applying focus/exposure/gain whenever the settings dict changes. The
        main-thread poll loop is responsible for rendering the frame."""
        cap = cv2.VideoCapture(camera_index, camera_backend)
        if not cap.isOpened():
            self._preview_running = False
            self.root.after(0, lambda: self._cam_lbl.config(text="Camera not found"))
            return

        # Flush pipeline — DSHOW needs a moment before frames are valid
        for _ in range(5):
            cap.read()
            time.sleep(0.05)

        last_applied: dict = {}
        try:
            while self._preview_running:
                # Apply camera settings when they change
                current = dict(self._cam_settings)
                if current != last_applied:
                    focus    = current.get("focus")
                    exposure = current.get("exposure")
                    gain     = current.get("gain")
                    if focus is not None:
                        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
                        cap.set(cv2.CAP_PROP_FOCUS, float(focus))
                    if exposure is not None:
                        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  # 1 = manual on DSHOW
                        cap.set(cv2.CAP_PROP_EXPOSURE, float(exposure))
                    if gain is not None:
                        cap.set(cv2.CAP_PROP_GAIN, float(gain))
                    last_applied = current

                ret, frame = cap.read()
                if ret:
                    self._latest_frame[0] = frame
                time.sleep(0.1)   # ~10 fps — plenty for a live preview
        finally:
            cap.release()
            self._latest_frame[0] = None

    def _show_frame(self, frame):
        """Render a BGR OpenCV frame into the camera label, scaled to fit while
        keeping aspect ratio. Must run on the main thread (touches Tk)."""
        pw = self._cam_lbl.winfo_width()
        ph = self._cam_lbl.winfo_height()
        if pw < 10 or ph < 10:
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = min(pw / w, ph / h)
        rgb = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))))
        photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        self._cam_lbl.config(image=photo, text="")
        self._cam_lbl.image = photo   # prevent garbage-collection

    # ==================================================================
    # Load settings from a previous scan_settings.json
    # ==================================================================
    def _load_settings(self):
        """LOAD button: pick a previous scan_settings.json and repopulate the
        sample/depth, yaw/pitch/roll step, and camera/light fields from it."""
        path = filedialog.askopenfilename(
            title="Load scan settings",
            filetypes=[("Settings files", "scan_settings.json"),
                       ("JSON files", "*.json"),
                       ("All files", "*.*")],
            initialdir=DATA_FOLDER,
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            res  = data.get("scan_resolution", {})
            hw   = data.get("hardware", {})

            # Sample ID and depth
            sid = data.get("sample_id", "")
            dep = data.get("depth", "")
            if sid:
                self._sample_entry.delete(0, "end")
                self._sample_entry.insert(0, sid)
            if dep:
                self._depth_entry.delete(0, "end")
                self._depth_entry.insert(0, dep)

            # Scan resolution
            for entry, key in (
                (self._yaw_step,   "yaw_step_deg"),
                (self._pitch_step, "pitch_step_deg"),
                (self._roll_step,  "roll_step_deg"),
            ):
                if key in res:
                    entry.delete(0, "end")
                    entry.insert(0, str(res[key]))

            # Camera / lightbox fields (from hardware section)
            cam_fields = [
                (self._light_entry,    "light_percent"),
                (self._focus_entry,    "manual_focus_override"),
                (self._exposure_entry, "manual_exposure_override"),
                (self._gain_entry,     "manual_gain_override"),
            ]
            for entry, key in cam_fields:
                if key in hw and hw[key] is not None:
                    entry.delete(0, "end")
                    entry.insert(0, str(hw[key]))

            self._apply_cam_settings()
            self._update_previews()
            self.log(f"Settings loaded from {Path(path).name}")
        except Exception as e:
            tkinter.messagebox.showerror("Load error",
                                         f"Could not read settings file:\n{e}")

    # ==================================================================
    # Scan control
    # ==================================================================
    def _start(self):
        """START button: validate the sample/depth/step fields, then launch the
        scan via ``_start_impl``. On any failure, report it and clean up the log
        file so a later start is not left with a stale open handle."""
        sid = self._sample_entry.get().strip()
        dep = self._depth_entry.get().strip()
        if not sid:
            tkinter.messagebox.showerror("Error", "Please enter a Sample ID.")
            return
        if not dep:
            tkinter.messagebox.showerror("Error", "Please enter a Depth.")
            return

        try:
            ys = int(self._yaw_step.get())
            ps = int(self._pitch_step.get())
            rs = int(self._roll_step.get())
            if ys <= 0 or ps <= 0 or rs <= 0:
                raise ValueError
        except ValueError:
            tkinter.messagebox.showerror(
                "Error", "Yaw / Pitch / Roll step must be positive integers.")
            return

        if self._scan_thread and self._scan_thread.is_alive():
            tkinter.messagebox.showwarning("Warning", "Scan already running.")
            return

        try:
            self._start_impl(sid, dep, ys, ps, rs)
        except Exception as e:
            tkinter.messagebox.showerror("Start error",
                                         f"Could not start scan:\n{e}\n\n"
                                         f"{traceback.format_exc()}")
            self._scan_active = False
            if self._log_file is not None:
                try:
                    self._log_file.close()
                except OSError:
                    pass
                self._log_file = None

    def _start_impl(self, sid: str, dep: str, ys: int, ps: int, rs: int):
        """Inner body of _start — separated so exceptions are catchable."""
        # Mark as active BEFORE applying settings so _apply_cam_settings won't
        # spawn a light thread that races with the scan pipeline's gimbal connection.
        self._scan_active = True
        self._apply_cam_settings()  # updates self._cam_settings; no light call while active

        # Wait for any in-flight GUI light thread to finish releasing the COM port
        self._gimbal_lock.acquire()
        self._gimbal_lock.release()

        self._errors.clear()
        self._err_count_lbl.config(text="ERRORS  0")
        self._err_text.config(state="normal")
        self._err_text.delete("1.0", "end")
        self._err_text.config(state="disabled")

        self._progress = ScanProgress()
        self._progress_bar.configure(mode="determinate")
        self._progress_bar["value"] = 0
        self._eta_var.set("")

        # Create output folder and open log file before the thread starts
        output_root = Path(f"{DATA_FOLDER}{sid}-ID/OM/{dep}")
        output_root.mkdir(parents=True, exist_ok=True)
        ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = output_root / f"scan_{ts}.log"
        self._log_file = open(log_path, "w", encoding="utf-8", buffering=1)
        self._log_file.write("# Fabric Analyser OM Scan Log\n")
        self._log_file.write(f"# Started  : {datetime.now().isoformat(timespec='seconds')}\n")
        self._log_file.write(f"# Sample   : {sid}\n")
        self._log_file.write(f"# Depth    : {dep}\n")
        self._log_file.write(f"# Output   : {output_root}\n")
        self._log_file.write(f"# Steps    : yaw {ys}  pitch {ps}  roll {rs} deg\n")
        self._log_file.write("# " + "-" * 58 + "\n")

        # Stop the preview and wait for the camera to be fully released before
        # the scan pipeline opens the same device index
        if self._preview_running:
            self._stop_preview()
        if self._preview_thread is not None and self._preview_thread.is_alive():
            self._preview_thread.join(timeout=3.0)

        stop_event.clear()
        self._scan_thread = threading.Thread(
            target=self._scan_worker, args=(sid, dep, ys, ps, rs), daemon=True)
        self._scan_thread.start()

    def _stop(self):
        """STOP button: set the shared stop_event so the scan worker exits its
        capture loop at the next check point."""
        stop_event.set()
        print("Stop requested by user.")

    def _scan_worker(self, sid: str, dep: str,
                     yaw_step: int, pitch_step: int, roll_step: int):
        """Scan worker thread: load config, build the angle lists, write
        scan_settings.json, assemble a ScanConfig, and call ``run_scan``. All
        progress/output flows back to the GUI via stdout and ``self._progress``;
        never touches Tk widgets directly."""
        output_root = f"{DATA_FOLDER}{sid}-ID/OM/{dep}"
        Path(output_root).mkdir(parents=True, exist_ok=True)
        print("=== Scan starting ===")
        print(f"Output: {output_root}")

        cfg_path = Path(__file__).parent / "config" / "scan_config.json"
        try:
            cfg_json = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"ERROR: Could not load config {cfg_path}: {e}")
            return

        backend_val = cfg_json.get("camera_backend")
        if isinstance(backend_val, str):
            backend_val = _BACKEND_MAP.get(backend_val)
        elif not isinstance(backend_val, int):
            backend_val = None

        # GUI fields override config file for camera/light settings
        light_pct    = self._cam_settings["light_pct"]
        focus_val    = self._cam_settings["focus"]
        exposure_val = self._cam_settings["exposure"]
        gain_val     = self._cam_settings["gain"]

        yaw_angles   = _yaw_list(yaw_step)
        pitch_angles = _angle_list(pitch_step, PITCH_MAX)
        roll_angles  = _angle_list(roll_step,  ROLL_MAX)
        n_total      = len(yaw_angles) * len(pitch_angles) * len(roll_angles)

        print(f"Yaw  {len(yaw_angles)} angles  (step {yaw_step} deg): {list(yaw_angles)}")
        print(f"Pitch {len(pitch_angles)} angles (step {pitch_step} deg): {list(pitch_angles)}")
        print(f"Roll  {len(roll_angles)} angles  (step {roll_step} deg): {list(roll_angles)}")
        print(f"Total positions: {n_total}")
        print(f"Light: {light_pct}%  Focus: {focus_val}  "
              f"Exposure: {exposure_val}  Gain: {gain_val}")

        # ---- settings file ----
        settings = {
            "timestamp":   datetime.now().isoformat(timespec="seconds"),
            "sample_id":   sid,
            "depth":       dep,
            "output_root": output_root,
            "scan_resolution": {
                "yaw_step_deg":    yaw_step,
                "pitch_step_deg":  pitch_step,
                "roll_step_deg":   roll_step,
                "yaw_angles":      list(yaw_angles),
                "pitch_angles":    list(pitch_angles),
                "roll_angles":     list(roll_angles),
                "total_positions": n_total,
            },
            "hardware": {
                "mode":                     str(cfg_json.get("mode", "all")),
                "light_percent":            light_pct,
                "settle_seconds":           float(cfg_json["settle_seconds"]),
                "axis_rotation_mode":       str(cfg_json["axis_rotation_mode"]),
                "camera_index":             int(cfg_json["camera_index"]),
                "width":                    int(cfg_json["width"]),
                "height":                   int(cfg_json["height"]),
                "fps":                      int(cfg_json["fps"]),
                "focus":                    float(cfg_json["focus"]),
                "manual_focus_override":    focus_val,
                "manual_exposure_override": exposure_val,
                "manual_gain_override":     gain_val,
                "rectified_size":           int(cfg_json.get("rectified_size", 1400)),
                "use_intrinsics":           bool(cfg_json.get("use_intrinsics", True)),
                "use_homography":           bool(cfg_json.get("use_homography", True)),
                "calibration_file":         str(cfg_json["calibration_file"]),
            },
        }
        settings_path = Path(output_root) / "scan_settings.json"
        try:
            settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        except Exception as e:
            print(f"WARNING: Could not save settings file: {e}")
        else:
            print(f"Settings saved -> {settings_path.name}")

        cfg = ScanConfig(
            mode=str(cfg_json.get("mode", "all")),
            output_root=output_root,
            light_percent=light_pct,
            settle_seconds=float(cfg_json["settle_seconds"]),
            axis_rotation_mode=str(cfg_json["axis_rotation_mode"]),
            yaw_angles=yaw_angles,
            pitch_angles=pitch_angles,
            roll_angles=roll_angles,
            max_positions=cfg_json.get("max_positions"),
            calibration_file=str(cfg_json["calibration_file"]),
            camera_index=int(cfg_json["camera_index"]),
            camera_backend=backend_val,
            width=int(cfg_json["width"]),
            height=int(cfg_json["height"]),
            fps=int(cfg_json["fps"]),
            focus=float(cfg_json["focus"]),
            auto_settle_seconds=float(cfg_json.get("auto_settle_seconds", 2.0)),
            auto_settle_flush_frames=int(cfg_json.get("auto_settle_flush_frames", 60)),
            use_autofocus_for_settle=bool(cfg_json.get("use_autofocus_for_settle", True)),
            manual_focus_override=focus_val,
            manual_exposure_override=exposure_val,
            manual_gain_override=gain_val,
            rectified_size=int(cfg_json.get("rectified_size", 1400)),
            use_intrinsics=bool(cfg_json.get("use_intrinsics", True)),
            use_homography=bool(cfg_json.get("use_homography", True)),
        )

        try:
            run_scan(cfg, stop_event=stop_event, progress=self._progress)
            if not stop_event.is_set():
                print("=== Scan complete ===")
        except Exception as e:
            print(f"ERROR: Scan failed: {e}\n{traceback.format_exc()}")

    # ==================================================================
    # Poll loop — drains log queue, refreshes status banner + progress
    # ==================================================================
    def _poll(self):
        """Main-thread heartbeat (re-armed every POLL_MS): drain the log queue,
        update the camera image (saved scan frame while scanning, else live
        preview), refresh the progress bar / status banner, and detect scan
        completion (close the log file, restart preview + lightbox)."""
        try:
            while True:
                self.log(self._log_queue.get_nowait())
        except queue.Empty:
            pass

        # During scan: show each new raw image as it is saved
        if self._scan_active and self._progress is not None and _PIL_OK:
            new_path = self._progress.last_raw_path
            if new_path and new_path != self._last_shown_path:
                self._last_shown_path = new_path
                try:
                    bgr = cv2.imread(new_path)
                    if bgr is not None:
                        self._show_frame(bgr)
                except Exception:
                    pass
        # When not scanning: show live camera preview
        elif not self._scan_active:
            frame = self._latest_frame[0]
            if frame is not None:
                self._latest_frame[0] = None
                if _PIL_OK:
                    self._show_frame(frame)

        self._refresh_progress()
        self._refresh_status()

        # Detect scan completion
        if (self._scan_active
                and self._scan_thread is not None
                and not self._scan_thread.is_alive()):
            self._scan_active = False
            if self._log_file is not None:
                try:
                    self._log_file.write(
                        f"# Ended: {datetime.now().isoformat(timespec='seconds')}\n")
                    self._log_file.close()
                except OSError:
                    pass
                self._log_file = None
            # Restart live camera preview and lightbox after scan releases hardware
            self._last_shown_path = ""
            self.root.after(500, self._start_preview)
            self.root.after(1500, lambda: self._set_light_async(
                self._cam_settings["light_pct"]))

        self.root.after(self.POLL_MS, self._poll)

    def _refresh_progress(self):
        """Update the progress bar and ETA/count label from the ScanProgress
        object, according to its current phase (capture / process / done)."""
        p = self._progress
        if p is None:
            return

        if p.phase == "capture" and p.total > 0:
            pct = (p.done / p.total) * 100
            self._progress_bar.configure(mode="determinate")
            self._progress_bar["value"] = pct

            elapsed        = time.time() - p.t_loop_start if p.t_loop_start > 0 else 0.0
            done_this_loop = p.done - p.done_at_loop_start
            parts = [f"{p.done}/{p.total} positions",
                     f"{p.captured} captured",
                     f"{p.skipped} skipped"]
            if done_this_loop > 0 and elapsed > 0:
                rate      = done_this_loop / elapsed
                remaining = p.total - p.done
                if rate > 0:
                    parts.append(f"ETA {_fmt_eta(remaining / rate)}")
            self._eta_var.set("  |  ".join(parts))

        elif p.phase == "process":
            if p.process_total > 0:
                pct = (p.process_done / p.process_total) * 100
                self._progress_bar.configure(mode="determinate")
                self._progress_bar["value"] = pct
                self._eta_var.set(f"Processing {p.process_done}/{p.process_total} images")
            else:
                self._progress_bar.configure(mode="indeterminate")
                self._progress_bar.start(20)
                self._eta_var.set("Processing ...")

        elif p.phase in ("done", "stopped"):
            self._progress_bar.stop()
            self._progress_bar.configure(mode="determinate")
            self._progress_bar["value"] = 100 if p.phase == "done" else (
                (p.done / p.total * 100) if p.total > 0 else 0)
            total_cap = p.captured + p.skipped
            self._eta_var.set(
                f"{'Complete' if p.phase == 'done' else 'Stopped'}  —  "
                f"{p.captured} captured  {p.skipped} skipped  ({total_cap}/{p.total})")

    def _refresh_status(self):
        """Update the status banner colour/text from error count and run state."""
        n_err   = len(self._errors)
        running = self._scan_thread is not None and self._scan_thread.is_alive()

        if n_err and not running:
            self._set_status(f"!  STOPPED  {n_err} ERROR{'S' if n_err>1 else ''}", RED, "white")
        elif n_err:
            self._set_status(f"!  ERRORS  ({n_err})", RED, "white")
        elif running:
            self._set_status("RUNNING", GREEN, "#1e1e2e")
        else:
            self._set_status("IDLE", GREY, "white")

    def _set_status(self, text, bg, fg):
        """Set the status banner text and its background/foreground colours."""
        self._status_var.set(text)
        self._status_lbl.config(bg=bg, fg=fg)


# ------------------------------------------------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app  = FabricScanGUI(root)
    root.mainloop()
