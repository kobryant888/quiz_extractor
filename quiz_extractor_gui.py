#!/usr/bin/env python3
"""
quiz_extractor_gui.py — tkinter GUI for Quiz Extractor
=======================================================
Run the multi-stage Vision LLM pipeline from a desktop window.
No command line required.

Build to .exe:
    pip install pyinstaller
    pyinstaller --onefile --windowed --name QuizExtractor quiz_extractor_gui.py
"""

import asyncio
import io
import os
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

# ── resolve path for PyInstaller frozen mode ──────────────────────────────────
def _resource_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).parent


sys.path.insert(0, str(_resource_dir()))

# ── load .env from executable's directory (override=False: env vars win) ──────
try:
    from dotenv import load_dotenv
    load_dotenv(_resource_dir() / ".env", override=False)
except ImportError:
    pass  # python-dotenv not installed; rely on system env vars

import quiz_extractor as qe  # noqa: E402  (local module)


# ═══════════════════════════════════════════════════════════════
# THEME / CONSTANTS
# ═══════════════════════════════════════════════════════════════

APP_TITLE   = "Quiz Extractor"
APP_VERSION = "1.0"
WIN_W, WIN_H = 640, 520

CLR_BG      = "#f5f6fa"
CLR_ACCENT  = "#3b7dd8"
CLR_ACCENT2 = "#2d62b5"
CLR_LOG_BG  = "#1e2230"
CLR_LOG_FG  = "#d4e0f7"
CLR_OK      = "#27ae60"
CLR_ERR     = "#e74c3c"
CLR_WARN    = "#e67e22"

MODELS = [
    "claude-sonnet-4-6",
    "claude-opus-4-7",
]
FORMATS = ["both", "html", "pdf"]


# ═══════════════════════════════════════════════════════════════
# LOG REDIRECTOR  (thread-safe, queues lines to tkinter after_idle)
# ═══════════════════════════════════════════════════════════════

class _LogRedirector(io.TextIOBase):
    """Captures writes from background thread → forwards to ScrolledText."""

    def __init__(self, widget: scrolledtext.ScrolledText, root: tk.Tk,
                 orig_stdout: object = None):
        self._widget = widget
        self._root   = root
        # In --windowed exe sys.__stdout__ is None; guard against that.
        self._orig   = orig_stdout  # caller passes the pre-redirect stdout

    def write(self, s: str) -> int:
        if s:
            self._root.after(0, self._append, s)
            if self._orig is not None:  # only echo when a real console exists
                try:
                    self._orig.write(s)
                except Exception:
                    pass
        return len(s)

    def flush(self) -> None:
        if self._orig is not None:
            try:
                self._orig.flush()
            except Exception:
                pass

    def _append(self, s: str) -> None:
        widget = self._widget
        widget.configure(state="normal")
        widget.insert(tk.END, s)
        widget.see(tk.END)
        widget.configure(state="disabled")


# ═══════════════════════════════════════════════════════════════
# MAIN GUI CLASS
# ═══════════════════════════════════════════════════════════════

class QuizExtractorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"{APP_TITLE}  v{APP_VERSION}")
        self.geometry(f"{WIN_W}x{WIN_H}")
        self.resizable(True, True)
        self.configure(bg=CLR_BG)
        self.minsize(520, 500)

        self._running = False
        self._thread: threading.Thread | None = None

        self._build_ui()
        self._load_env()
        self._redirector: _LogRedirector | None = None

    # ──────────────────────────────────────────
    # UI BUILD
    # ──────────────────────────────────────────

    def _build_ui(self):
        # ── title bar ──
        hdr = tk.Frame(self, bg=CLR_ACCENT, height=46)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(
            hdr, text=f"  {APP_TITLE}",
            bg=CLR_ACCENT, fg="white",
            font=("Segoe UI", 14, "bold"),
            anchor="w",
        ).pack(side="left", fill="y")

        # ── form ──
        form = tk.Frame(self, bg=CLR_BG, padx=14, pady=10)
        form.pack(fill="x")

        # Row builder helper
        def row(parent, label: str, row_idx: int) -> tk.Frame:
            tk.Label(
                parent, text=label, bg=CLR_BG,
                font=("Segoe UI", 9), anchor="w", width=12,
            ).grid(row=row_idx, column=0, sticky="w", pady=3)
            f = tk.Frame(parent, bg=CLR_BG)
            f.grid(row=row_idx, column=1, sticky="ew", pady=3)
            parent.columnconfigure(1, weight=1)
            return f

        # Input — file OR folder
        f = row(form, "輸入圖片", 0)
        self.input_var = tk.StringVar()
        tk.Entry(f, textvariable=self.input_var, font=("Segoe UI", 9)).pack(
            side="left", fill="x", expand=True
        )
        tk.Button(
            f, text="圖片…", command=self._browse_input,
            bg="#dde3f0", relief="flat", cursor="hand2",
        ).pack(side="left", padx=(4, 0))
        tk.Button(
            f, text="資料夾…", command=self._browse_input_folder,
            bg="#dde3f0", relief="flat", cursor="hand2",
        ).pack(side="left", padx=(4, 0))

        # Output
        f = row(form, "輸出資料夾", 1)
        self.output_var = tk.StringVar()
        tk.Entry(f, textvariable=self.output_var, font=("Segoe UI", 9)).pack(
            side="left", fill="x", expand=True
        )
        tk.Button(
            f, text="瀏覽…", command=self._browse_output,
            bg="#dde3f0", relief="flat", cursor="hand2",
        ).pack(side="left", padx=(4, 0))

        # Model
        f = row(form, "模型", 2)
        self.model_var = tk.StringVar(value=MODELS[0])
        cb = ttk.Combobox(f, textvariable=self.model_var, values=MODELS, width=34)
        cb.pack(side="left")

        # Format
        f = row(form, "輸出格式", 3)
        self.fmt_var = tk.StringVar(value="both")
        for val, lbl in [("both", "HTML + PDF"), ("html", "僅 HTML"), ("pdf", "僅 PDF")]:
            tk.Radiobutton(
                f, text=lbl, variable=self.fmt_var, value=val,
                bg=CLR_BG, font=("Segoe UI", 9),
            ).pack(side="left", padx=(0, 10))

        # ── run / stop ──
        btn_frame = tk.Frame(self, bg=CLR_BG, padx=14, pady=4)
        btn_frame.pack(fill="x")

        self._run_btn = tk.Button(
            btn_frame, text="▶  開始擷取",
            command=self._on_run,
            bg=CLR_ACCENT, fg="white",
            font=("Segoe UI", 10, "bold"),
            relief="flat", cursor="hand2", pady=6,
        )
        self._run_btn.pack(side="left")

        self._stop_btn = tk.Button(
            btn_frame, text="■  停止",
            command=self._on_stop,
            bg="#888", fg="white",
            font=("Segoe UI", 10),
            relief="flat", cursor="hand2", pady=6,
            state="disabled",
        )
        self._stop_btn.pack(side="left", padx=(8, 0))

        # ── status bar ──
        self._status_var = tk.StringVar(value="就緒")
        self._status_lbl = tk.Label(
            btn_frame, textvariable=self._status_var,
            bg=CLR_BG, fg="#555", font=("Segoe UI", 9), anchor="w",
        )
        self._status_lbl.pack(side="left", padx=(14, 0))

        # ── progress bar (determinate, hidden until running) ──
        self._progress = ttk.Progressbar(
            self, mode="determinate", length=WIN_W
        )
        # (packed dynamically when running)

        # ── log header + clear button ──
        log_hdr = tk.Frame(self, bg=CLR_BG, padx=14)
        log_hdr.pack(fill="x", pady=(6, 0))
        tk.Label(
            log_hdr, text="處理記錄", bg=CLR_BG,
            font=("Segoe UI", 9, "bold"), anchor="w",
        ).pack(side="left")
        tk.Button(
            log_hdr, text="清除日誌", command=self._clear_log,
            bg="#dde3f0", relief="flat", cursor="hand2",
            font=("Segoe UI", 8),
        ).pack(side="right")

        self._log = scrolledtext.ScrolledText(
            self,
            bg=CLR_LOG_BG, fg=CLR_LOG_FG,
            font=("Consolas", 9),
            relief="flat", borderwidth=0,
            state="disabled",
        )
        self._log.pack(fill="both", expand=True, padx=14, pady=(2, 12))
        self._log.tag_config("ok",   foreground=CLR_OK)
        self._log.tag_config("err",  foreground=CLR_ERR)
        self._log.tag_config("warn", foreground=CLR_WARN)

    # ──────────────────────────────────────────
    # HELPERS
    # ──────────────────────────────────────────

    def _load_env(self):
        """API key and base URL are read from environment variables at runtime."""
        pass  # no UI fields to pre-fill

    def _browse_input(self):
        path = filedialog.askopenfilename(
            title="選擇圖片",
            filetypes=[
                ("圖片檔案", "*.jpg *.jpeg *.png *.bmp *.webp *.tiff *.tif"),
                ("全部", "*.*"),
            ],
        )
        if path:
            self.input_var.set(path)
            if not self.output_var.get():
                self.output_var.set(str(Path(path).parent / "quiz_out"))

    def _browse_input_folder(self):
        path = filedialog.askdirectory(title="選擇圖片資料夾")
        if path:
            self.input_var.set(path)
            if not self.output_var.get():
                self.output_var.set(str(Path(path) / "quiz_out"))

    def _browse_output(self):
        path = filedialog.askdirectory(title="選擇輸出資料夾")
        if path:
            self.output_var.set(path)

    def _clear_log(self):
        self._log.configure(state="normal")
        self._log.delete("1.0", tk.END)
        self._log.configure(state="disabled")

    def _log_write(self, text: str, tag: str = "") -> None:
        """Thread-safe log append (called from any thread via after())."""
        def _do():
            self._log.configure(state="normal")
            self._log.insert(tk.END, text, tag)
            self._log.see(tk.END)
            self._log.configure(state="disabled")
        self.after(0, _do)

    def _set_status(self, text: str, color: str = "#555") -> None:
        def _do():
            self._status_var.set(text)
            self._status_lbl.configure(fg=color)
        self.after(0, _do)

    # ──────────────────────────────────────────
    # RUN / STOP
    # ──────────────────────────────────────────

    def _on_run(self):
        inp  = self.input_var.get().strip()
        out  = self.output_var.get().strip()
        model = self.model_var.get().strip()
        fmt  = self.fmt_var.get()

        # Read credentials from environment variables
        api_key  = os.getenv("OPENAI_API_KEY", "").strip()
        base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None

        if not inp:
            messagebox.showwarning("缺少輸入", "請選擇輸入圖片或資料夾")
            return
        if not api_key:
            messagebox.showerror(
                "缺少 API Key",
                "請設定環境變數 OPENAI_API_KEY 後重新啟動程式。",
            )
            return
        if not model:
            messagebox.showwarning("缺少模型", "請選擇模型名稱")
            return

        self._running = True
        self._run_btn.configure(state="disabled")
        self._stop_btn.configure(state="normal", bg=CLR_ERR)
        self._progress.configure(value=0, maximum=1)
        self._progress.pack(fill="x", padx=14, before=self._log.master
                            if self._log.master != self else self._log)
        self._set_status("準備中…", CLR_ACCENT)

        self._orig_stdout = sys.stdout
        self._redirector  = _LogRedirector(self._log, self, orig_stdout=self._orig_stdout)
        sys.stdout        = self._redirector

        self._thread = threading.Thread(
            target=self._worker,
            args=(inp, out or None, api_key, base_url, model, fmt),
            daemon=True,
        )
        self._thread.start()

    def _on_stop(self):
        """Signal stop — the asyncio loop is not cancellable mid-flight,
        but we flag it so the UI resets after the current operation finishes."""
        self._running = False
        self._set_status("正在停止…", CLR_WARN)
        self._log_write("\n[使用者停止]\n", "warn")

    def _set_progress(self, current: int, total: int) -> None:
        """Update determinate progress bar from any thread."""
        def _do():
            self._progress.configure(maximum=total, value=current)
            self._set_status(f"處理中… 第 {current}/{total} 張", CLR_ACCENT)
        self.after(0, _do)

    def _worker(self, inp: str, out: str | None, api_key: str, base_url: str | None,
                model: str, fmt: str):
        """Background thread: runs the async pipeline."""
        try:
            img_path = Path(inp)
            images   = qe.collect_images(img_path)

            if not images:
                self._log_write(f"[錯誤] 找不到圖片: {inp}\n", "err")
                return

            base_info = f", endpoint: {base_url}" if base_url else ""
            self._log_write(
                f"找到 {len(images)} 張圖片，模型: {model}{base_info}，格式: {fmt}\n"
                + "─" * 48 + "\n"
            )

            total = len(images)

            async def _run_all():
                for i, img in enumerate(images, 1):
                    if not self._running:
                        break
                    self._set_progress(i, total)
                    # Output prefix: always use img.stem so name follows input
                    if out:
                        prefix = Path(out) / img.stem
                    else:
                        prefix = img.parent / img.stem
                    await qe.process_one(img, prefix, api_key, model, fmt,
                                         base_url=base_url)

            asyncio.run(_run_all())

            if self._running:
                self._log_write("\n✓ 全部完成。\n", "ok")
                self._set_status("完成", CLR_OK)
            else:
                self._set_status("已停止", CLR_WARN)

        except Exception as exc:
            self._log_write(f"\n[例外] {exc}\n", "err")
            self._set_status(f"錯誤: {exc}", CLR_ERR)
        finally:
            self._running = False
            sys.stdout = getattr(self, "_orig_stdout", None) or sys.__stdout__
            self.after(0, self._reset_ui)

    def _reset_ui(self):
        self._run_btn.configure(state="normal")
        self._stop_btn.configure(state="disabled", bg="#888")
        self._progress.configure(value=0)
        try:
            self._progress.pack_forget()
        except Exception:
            pass


# ═══════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════

def main():
    app = QuizExtractorApp()
    app.mainloop()


if __name__ == "__main__":
    main()
