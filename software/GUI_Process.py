"""GUI_Process.py — standalone post-processing GUI for completed scans.

A Tkinter GUI to re-process an existing scan folder offline, with no camera
or gimbal hardware attached. The operator picks a scan output folder (which
must contain a ``raw/`` subfolder) and a calibration ``.npz`` file, sets the
rectified size / intrinsics / homography options, and the ``process_only``
pipeline runs on a background thread while the log and progress bar update
live on the main thread.

If the chosen folder contains a ``scan_settings.json`` (written by the
acquisition GUI), its hardware options are used to pre-fill the fields.

Launch:
    python GUI_Process.py
(run from the ``software`` directory so ``src`` resolves).

Dependencies:
    - Tkinter (stdlib) for the UI
    - ``src.ScanPipeline`` for ``run_scan`` (imported lazily-guarded; if the
      import fails the GUI still opens and reports the error)

Runs the process_only pipeline on an existing scan folder.
No camera or gimbal hardware needed.
Data root: D:\
"""
from __future__ import annotations

import json
import queue
import sys
import threading
import traceback
from pathlib import Path

import tkinter as tk
import tkinter.filedialog
import tkinter.messagebox
import tkinter.ttk as ttk

# ── paths ─────────────────────────────────────────────────────────────
DATA_FOLDER   = "D:/"
_HERE         = Path(__file__).parent
_DEFAULT_CAL  = str(_HERE / "calibration/out/full_system_calibration.npz")

# ── colours (Catppuccin Mocha) ────────────────────────────────────────
BG     = "#1e1e2e"
PANEL  = "#313244"
BORDER = "#45475a"
FG     = "#cdd6f4"
GREY   = "#6c7086"
CYAN   = "#89dceb"
GREEN  = "#a6e3a1"
RED    = "#f38ba8"
YELLOW = "#f9e2af"
FONT_B = ("Consolas", 10, "bold")
FONT   = ("Consolas", 10)
FONT_S = ("Consolas", 9)

# ── pipeline import ───────────────────────────────────────────────────
try:
    from src.ScanPipeline import ScanConfig, ScanProgress, run_scan
    _PIPELINE_OK  = True
    _PIPELINE_ERR = ""
except ImportError as _e:
    _PIPELINE_OK  = False
    _PIPELINE_ERR = str(_e)


class _QueueWriter:
    """File-like stdout replacement that tees output to a queue.

    Everything written is pushed to ``q`` so the main-thread poll loop can
    render it in the log panel, and (if given) also forwarded to the original
    stream. Lets the worker thread ``print`` freely without touching Tk.
    """

    def __init__(self, q: queue.Queue, fallback=None):
        self._q  = q
        self._fb = fallback

    def write(self, s: str):
        if s:
            self._q.put(s)
        if self._fb:
            try:
                self._fb.write(s)
            except Exception:
                pass

    def flush(self):
        if self._fb:
            try:
                self._fb.flush()
            except Exception:
                pass


class ProcessGUI:
    """Main window: folder/calibration pickers, options, log, and progress bar.

    Constructing an instance builds the UI and enters the Tk main loop. The
    processing pipeline runs on a worker thread; the worker communicates back
    only through the log queue, the shared ``ScanProgress``, and the stop event.
    """

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Scan Image Processor")
        self.root.configure(bg=BG)
        self.root.resizable(True, True)
        self.root.geometry("780x580")

        self._log_queue:   queue.Queue     = queue.Queue()
        self._stop_event                   = threading.Event()
        self._proc_thread: threading.Thread | None = None
        self._progress                     = ScanProgress() if _PIPELINE_OK else None
        self._proc_active                  = False

        sys.stdout = _QueueWriter(self._log_queue, sys.__stdout__)
        self.root.report_callback_exception = self._tk_exc

        self._build_ui()

        if not _PIPELINE_OK:
            self._log_append(f"[ERROR] Could not import pipeline: {_PIPELINE_ERR}\n")

        self._poll()
        self.root.mainloop()

    # ── UI construction ───────────────────────────────────────────────
    def _build_ui(self):
        """Construct and lay out every Tk widget (called once from __init__)."""
        root = self.root

        # ── header ──────────────────────────────────────────────────
        hdr = tk.Frame(root, bg=PANEL, padx=14, pady=10)
        hdr.pack(fill="x", padx=8, pady=(8, 0))

        tk.Label(hdr, text="SCAN IMAGE PROCESSOR", bg=PANEL, fg=CYAN,
                 font=FONT_B).grid(row=0, column=0, columnspan=3, sticky="w",
                                   pady=(0, 8))

        # Scan folder row
        tk.Label(hdr, text="Scan folder:", bg=PANEL, fg=GREY,
                 font=FONT).grid(row=1, column=0, sticky="e", padx=(0, 6))
        self._folder_var = tk.StringVar()
        tk.Entry(hdr, textvariable=self._folder_var, width=60,
                 bg=BORDER, fg=FG, insertbackground=FG,
                 font=FONT, relief="flat").grid(row=1, column=1, sticky="ew",
                                                padx=(0, 6))
        tk.Button(hdr, text="Browse…", bg=BORDER, fg=FG, font=FONT,
                  relief="flat", padx=6,
                  command=self._browse_folder).grid(row=1, column=2)

        # Calibration row
        tk.Label(hdr, text="Calibration:", bg=PANEL, fg=GREY,
                 font=FONT).grid(row=2, column=0, sticky="e", padx=(0, 6),
                                 pady=(4, 0))
        self._cal_var = tk.StringVar(value=_DEFAULT_CAL)
        tk.Entry(hdr, textvariable=self._cal_var, width=60,
                 bg=BORDER, fg=FG, insertbackground=FG,
                 font=FONT, relief="flat").grid(row=2, column=1, sticky="ew",
                                                padx=(0, 6), pady=(4, 0))
        tk.Button(hdr, text="Browse…", bg=BORDER, fg=FG, font=FONT,
                  relief="flat", padx=6,
                  command=self._browse_cal).grid(row=2, column=2, pady=(4, 0))

        # Options row
        opts = tk.Frame(hdr, bg=PANEL)
        opts.grid(row=3, column=0, columnspan=3, sticky="w", pady=(8, 0))

        tk.Label(opts, text="Rectified px:", bg=PANEL, fg=GREY,
                 font=FONT).pack(side="left")
        self._size_entry = tk.Entry(opts, width=6, bg=BORDER, fg=FG,
                                    insertbackground=FG, font=FONT_B,
                                    relief="flat")
        self._size_entry.insert(0, "1400")
        self._size_entry.pack(side="left", padx=(4, 20))

        self._intrinsics_var = tk.BooleanVar(value=True)
        tk.Checkbutton(opts, text="Intrinsics", variable=self._intrinsics_var,
                       bg=PANEL, fg=FG, selectcolor=BORDER,
                       activebackground=PANEL, font=FONT).pack(side="left",
                                                               padx=(0, 8))
        self._homography_var = tk.BooleanVar(value=True)
        tk.Checkbutton(opts, text="Homography", variable=self._homography_var,
                       bg=PANEL, fg=FG, selectcolor=BORDER,
                       activebackground=PANEL, font=FONT).pack(side="left")

        hdr.columnconfigure(1, weight=1)

        # ── start / stop ─────────────────────────────────────────────
        btn_row = tk.Frame(root, bg=BG)
        btn_row.pack(fill="x", padx=8, pady=6)

        self._start_btn = tk.Button(btn_row, text="START PROCESSING",
                                    bg=GREEN, fg=BG, font=FONT_B,
                                    relief="flat", padx=20, pady=6,
                                    command=self._start)
        self._start_btn.pack(side="left", padx=(0, 8))

        self._stop_btn = tk.Button(btn_row, text="STOP", bg=RED, fg=BG,
                                   font=FONT_B, relief="flat", padx=12,
                                   pady=6, state="disabled",
                                   command=self._stop)
        self._stop_btn.pack(side="left")

        self._status_var = tk.StringVar(value="Ready")
        tk.Label(btn_row, textvariable=self._status_var, bg=BG, fg=GREY,
                 font=FONT_S).pack(side="left", padx=16)

        # ── progress ─────────────────────────────────────────────────
        prog_frame = tk.Frame(root, bg=PANEL, padx=12, pady=8)
        prog_frame.pack(fill="x", padx=8, pady=(0, 4))

        self._prog_var = tk.StringVar(value="0 / 0 images")
        tk.Label(prog_frame, textvariable=self._prog_var, bg=PANEL, fg=FG,
                 font=FONT_S).pack(anchor="w")

        style = ttk.Style()
        style.theme_use("default")
        style.configure("P.Horizontal.TProgressbar",
                        troughcolor=BORDER, background=CYAN, thickness=14)
        self._prog_bar = ttk.Progressbar(prog_frame,
                                          style="P.Horizontal.TProgressbar",
                                          orient="horizontal",
                                          mode="determinate")
        self._prog_bar.pack(fill="x", pady=(4, 0))

        # ── log ──────────────────────────────────────────────────────
        log_frame = tk.Frame(root, bg=BG)
        log_frame.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        self._log_txt = tk.Text(log_frame, bg=BG, fg=FG, font=FONT_S,
                                wrap="word", state="disabled",
                                relief="flat", height=16)
        sb = tk.Scrollbar(log_frame, command=self._log_txt.yview)
        self._log_txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self._log_txt.pack(fill="both", expand=True)

    # ── browse helpers ────────────────────────────────────────────────
    def _browse_folder(self):
        """Browse for the scan output folder; on selection, pre-fill from any
        scan_settings.json it contains."""
        path = tkinter.filedialog.askdirectory(
            title="Select scan output folder (must contain a raw/ subfolder)",
            initialdir=DATA_FOLDER,
        )
        if path:
            self._folder_var.set(path)
            self._try_load_settings(Path(path))

    def _browse_cal(self):
        """Browse for the calibration .npz file and store it in the field."""
        path = tkinter.filedialog.askopenfilename(
            title="Select calibration .npz file",
            initialdir=str(_HERE / "calibration/out"),
            filetypes=[("NumPy archive", "*.npz"), ("All files", "*.*")],
        )
        if path:
            self._cal_var.set(path)

    def _try_load_settings(self, folder: Path):
        """Read scan_settings.json and pre-fill fields."""
        settings_file = folder / "scan_settings.json"
        if not settings_file.exists():
            return
        try:
            hw = json.loads(settings_file.read_text(encoding="utf-8")).get(
                "hardware", {})

            cal = hw.get("calibration_file", "")
            if cal:
                # Calibration may have been saved with G:\ path — remap to D:\
                cal_path = Path(cal)
                if not cal_path.exists():
                    remapped = Path(str(cal_path).replace("G:/", "D:/")
                                                  .replace("G:\\", "D:\\"))
                    if remapped.exists():
                        cal_path = remapped
                if cal_path.exists():
                    self._cal_var.set(str(cal_path))

            rs = hw.get("rectified_size")
            if rs is not None:
                self._size_entry.delete(0, "end")
                self._size_entry.insert(0, str(rs))

            self._intrinsics_var.set(bool(hw.get("use_intrinsics", True)))
            self._homography_var.set(bool(hw.get("use_homography", True)))
            self._log_append(f"[INFO] Settings loaded from {settings_file.name}\n")
        except Exception as e:
            self._log_append(f"[WARN] Could not read scan_settings.json: {e}\n")

    # ── start / stop ──────────────────────────────────────────────────
    def _start(self):
        """START button: validate the folder (must contain raw/), build a
        ``process_only`` ScanConfig from the fields, toggle the buttons, and
        launch the worker thread. Hardware fields are set to inert defaults
        since no hardware is used in this mode."""
        if not _PIPELINE_OK:
            tkinter.messagebox.showerror("Import error", _PIPELINE_ERR)
            return

        folder = self._folder_var.get().strip()
        if not folder:
            tkinter.messagebox.showerror("Error", "Select a scan folder first.")
            return
        if not (Path(folder) / "raw").is_dir():
            tkinter.messagebox.showerror(
                "Error",
                f"No raw/ subfolder found in:\n{folder}\n\n"
                "Please select the scan output directory that contains raw/.")
            return

        try:
            rect_size = int(self._size_entry.get())
        except ValueError:
            rect_size = 1400

        cfg = ScanConfig(
            mode="process_only",
            output_root=folder,
            calibration_file=self._cal_var.get().strip(),
            rectified_size=rect_size,
            use_intrinsics=self._intrinsics_var.get(),
            use_homography=self._homography_var.get(),
            # Hardware fields — not used in process_only mode
            light_percent=0.0,
            settle_seconds=0.0,
            axis_rotation_mode="cw90",
            yaw_angles=(),
            pitch_angles=(),
            roll_angles=(),
            max_positions=None,
            camera_index=0,
            camera_backend=None,
            width=1280,
            height=720,
            fps=30,
            focus=0.0,
            auto_settle_seconds=0.0,
            auto_settle_flush_frames=0,
            use_autofocus_for_settle=False,
            manual_focus_override=None,
            manual_exposure_override=None,
            manual_gain_override=None,
        )

        self._progress = ScanProgress()
        self._stop_event.clear()
        self._proc_active = True
        self._start_btn.configure(state="disabled")
        self._stop_btn.configure(state="normal")
        self._status_var.set("Processing…")
        self._prog_bar["value"] = 0

        self._proc_thread = threading.Thread(
            target=self._worker, args=(cfg,), daemon=True)
        self._proc_thread.start()

    def _stop(self):
        """STOP button: signal the worker to halt at its next check point."""
        self._stop_event.set()
        self._status_var.set("Stopping…")

    def _worker(self, cfg: ScanConfig):
        """Worker thread: run the processing pipeline, then mark progress
        ``done`` so the poll loop re-enables the buttons. Never touches Tk."""
        try:
            run_scan(cfg, stop_event=self._stop_event, progress=self._progress)
        except Exception as e:
            print(f"ERROR: {e}\n{traceback.format_exc()}")
        finally:
            self._progress.phase = "done"
            self._proc_active = False

    # ── poll loop ─────────────────────────────────────────────────────
    def _poll(self):
        """Main-thread heartbeat (re-armed every 250 ms): drain the log queue,
        update the progress bar from ScanProgress, and on completion re-enable
        the buttons and reset the phase to idle."""
        try:
            while True:
                self._log_append(self._log_queue.get_nowait())
        except queue.Empty:
            pass

        if self._progress is not None:
            p = self._progress
            total = p.process_total
            done  = p.process_done
            if total > 0:
                self._prog_bar["maximum"] = total
                self._prog_bar["value"]   = done
                self._prog_var.set(f"{done} / {total} images")

            if p.phase == "done":
                self._start_btn.configure(state="normal")
                self._stop_btn.configure(state="disabled")
                self._status_var.set(
                    "Stopped" if self._stop_event.is_set() else "Done ✓")
                self._progress.phase = "idle"

        self.root.after(250, self._poll)

    def _log_append(self, text: str):
        """Append text to the read-only log widget and scroll to the end."""
        self._log_txt.configure(state="normal")
        self._log_txt.insert("end", text)
        self._log_txt.see("end")
        self._log_txt.configure(state="disabled")

    def _tk_exc(self, exc, val, tb):
        """Show uncaught Tk-callback exceptions in a messagebox (never via stderr)."""
        msg = "".join(traceback.format_exception(exc, val, tb))
        print(f"ERROR: {val}")
        tkinter.messagebox.showerror("Unexpected error", msg[:1000])


if __name__ == "__main__":
    ProcessGUI()
