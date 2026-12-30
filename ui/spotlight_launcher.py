"""
Spotlight-Style Global Hotkey & Floating Launcher for DeepSearch AI.

Summons a frameless, always-on-top search popup over any active application
using a global hotkey without blocking Tkinter's mainloop.
"""

from __future__ import annotations

import io
import os
import platform
import subprocess
import tempfile
import threading
import tkinter as tk
from dataclasses import dataclass
from typing import Callable, List, Optional

from PIL import Image, ImageOps, ImageTk

try:
    from pynput import keyboard
except ImportError:
    keyboard = None


@dataclass
class SearchResult:
    """Represents a single visual match returned by DeepSearch AI."""

    file_path: str
    score: float  # Cosine similarity (0.0-1.0) or percentage (0-100)


SearchFn = Callable[[str, int], List[SearchResult]]


def copy_image_to_clipboard(image_path: str) -> bool:
    """
    Copy actual image pixel data to the system clipboard so it can be pasted
    directly into chats, documents, or image editors.
    """
    if not os.path.exists(image_path):
        return False

    system = platform.system()
    try:
        if system == "Darwin":
            with Image.open(image_path) as img:
                img_rgb = img.convert("RGB")
                buf = io.BytesIO()
                img_rgb.save(buf, format="PNG")
                png_bytes = buf.getvalue()

            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp.write(png_bytes)
                tmp_path = tmp.name

            try:
                subprocess.run(
                    [
                        "osascript",
                        "-e",
                        "on run argv",
                        "-e",
                        "set the clipboard to (read (POSIX file (item 1 of argv)) as «class PNGf»)",
                        "-e",
                        "end run",
                        tmp_path,
                    ],
                    check=True,
                )
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            return True

        if system == "Windows":
            import win32clipboard

            with Image.open(image_path) as img:
                output = io.BytesIO()
                img.convert("RGB").save(output, "BMP")
                dib_data = output.getvalue()[14:]  # Strip 14-byte BMP header for CF_DIB

            win32clipboard.OpenClipboard()
            try:
                win32clipboard.EmptyClipboard()
                win32clipboard.SetClipboardData(win32clipboard.CF_DIB, dib_data)
            finally:
                win32clipboard.CloseClipboard()
            return True

        subprocess.run(
            ["xclip", "-selection", "clipboard", "-t", "image/png", "-i", image_path],
            check=True,
        )
        return True
    except Exception as exc:
        print(f"[Spotlight] Clipboard copy failed: {exc}")
        return False


def reveal_in_folder(file_path: str) -> None:
    """Reveal the given file in macOS Finder, Windows Explorer, or Linux file manager."""
    if not os.path.exists(file_path):
        return
    system = platform.system()
    if system == "Darwin":
        subprocess.run(["open", "-R", file_path], check=False)
    elif system == "Windows":
        subprocess.run(["explorer", "/select,", os.path.normpath(file_path)], check=False)
    else:
        subprocess.run(["xdg-open", os.path.dirname(file_path)], check=False)


class SpotlightLauncher:
    """
    Global hotkey listener + frameless floating Spotlight-style search bar.

    Exposes `search_fn(query: str, top_k: int = 6)` integration contract.
    """

    def __init__(
        self,
        root: tk.Tk,
        search_fn: SearchFn,
        hotkey: Optional[str] = None,
        top_k: int = 6,
    ) -> None:
        self.root = root
        self.search_fn = search_fn
        self.top_k = top_k

        if hotkey is None:
            self.hotkey = (
                "<cmd>+<shift>+<space>"
                if platform.system() == "Darwin"
                else "<ctrl>+<shift>+<space>"
            )
        else:
            self.hotkey = hotkey

        self._listener: Optional[object] = None
        self._window: Optional[tk.Toplevel] = None
        self._entry: Optional[tk.Entry] = None
        self._results_frame: Optional[tk.Frame] = None
        self._status_label: Optional[tk.Label] = None

        self._results: List[SearchResult] = []
        self._thumb_refs: List[ImageTk.PhotoImage] = []
        self._search_after_id: Optional[str] = None
        self._hide_after_id: Optional[str] = None
        self._search_seq = 0

    def start(self) -> bool:
        """
        Start the global hotkey listener.
        On macOS, avoids pynput's background HIToolbox TSMGetInputSourceProperty
        calls (which trigger SIGTRAP on macOS) by using main-thread bindings / Cocoa.
        """
        if platform.system() == "Darwin":
            try:
                self.root.bind_all("<Command-Shift-space>", lambda _e: self.toggle())
                self.root.bind_all("<Command-Shift-Space>", lambda _e: self.toggle())
                print("[Spotlight] Bound <Command-Shift-Space> on macOS main thread.")
                return True
            except Exception as exc:
                print(f"[Spotlight] Could not bind macOS hotkey: {exc}")
                return False

        if keyboard is None:
            print("[Spotlight] pynput is not installed. Run: pip install pynput")
            return False

        def on_activate() -> None:
            self.root.after(0, self.toggle)

        try:
            self._listener = keyboard.GlobalHotKeys({self.hotkey: on_activate})
            self._listener.daemon = True
            self._listener.start()
            print(f"[Spotlight] Listening for global hotkey: {self.hotkey}")
            return True
        except Exception as exc:
            print(f"[Spotlight] Could not start global hotkey listener ({exc}).")
            return False

    def stop(self) -> None:
        """Stop the global hotkey listener."""
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None

    def toggle(self) -> None:
        """Show/focus the floating launcher, or hide if already visible."""
        if self._window is not None and self._window.winfo_exists() and self._window.state() == "normal":
            self.hide()
        else:
            self.show()

    def show(self) -> None:
        """Create (if needed) and display the floating launcher centered near the top."""
        if self._hide_after_id is not None:
            self.root.after_cancel(self._hide_after_id)
            self._hide_after_id = None

        if self._window is None or not self._window.winfo_exists():
            self._build_window()

        assert self._window is not None and self._entry is not None

        width, height = 740, 270
        screen_w = self.root.winfo_screenwidth()
        x = (screen_w - width) // 2
        y = int(self.root.winfo_screenheight() * 0.16)

        self._window.geometry(f"{width}x{height}+{x}+{y}")
        self._window.deiconify()
        self._window.lift()
        self._window.attributes("-topmost", True)
        self._window.focus_force()

        self._entry.focus_set()
        self._entry.select_range(0, tk.END)

    def hide(self) -> None:
        """Hide the floating launcher cleanly."""
        if self._window is not None and self._window.winfo_exists():
            self._window.withdraw()

    def _build_window(self) -> None:
        win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.configure(bg="#1E1F22", highlightbackground="#EF4444", highlightthickness=2)

        top_bar = tk.Frame(win, bg="#1E1F22", padx=14, pady=12)
        top_bar.pack(fill=tk.X)

        tk.Label(top_bar, text="DeepSearch", bg="#1E1F22", fg="#EF4444", font=("Inter", 13, "bold")).pack(
            side=tk.LEFT, padx=(0, 10)
        )

        entry = tk.Entry(
            top_bar,
            bg="#2B2D31",
            fg="#F2F3F5",
            insertbackground="#F2F3F5",
            relief=tk.FLAT,
            font=("Inter", 14),
        )
        entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6, ipadx=8)
        entry.bind("<KeyRelease>", self._on_key_release)
        entry.bind("<Return>", self._on_enter)
        entry.bind("<Escape>", lambda _e: self.hide())

        self._status_label = tk.Label(
            top_bar, text="ESC to close", bg="#1E1F22", fg="#80848E", font=("Inter", 10)
        )
        self._status_label.pack(side=tk.RIGHT, padx=(10, 0))

        results_frame = tk.Frame(win, bg="#1E1F22", padx=12, pady=8)
        results_frame.pack(fill=tk.BOTH, expand=True)

        win.bind("<FocusOut>", self._on_focus_out)

        self._window = win
        self._entry = entry
        self._results_frame = results_frame

    def _on_focus_out(self, _event: tk.Event) -> None:
        if self._hide_after_id is not None:
            self.root.after_cancel(self._hide_after_id)
        self._hide_after_id = self.root.after(160, self._check_focus_and_hide)

    def _check_focus_and_hide(self) -> None:
        self._hide_after_id = None
        if self._window is None or not self._window.winfo_exists():
            return
        focused = self.root.focus_get()
        if focused is None or focused.winfo_toplevel() != self._window:
            self.hide()

    def _on_key_release(self, event: tk.Event) -> None:
        if event.keysym in ("Return", "Escape", "Shift_L", "Shift_R", "Control_L", "Meta_L"):
            return
        if self._search_after_id is not None:
            self.root.after_cancel(self._search_after_id)
        self._search_after_id = self.root.after(180, self._trigger_search)

    def _trigger_search(self) -> None:
        self._search_after_id = None
        if self._entry is None:
            return
        query = self._entry.get().strip()
        if not query:
            self._render_results([])
            return

        self._search_seq += 1
        seq = self._search_seq
        if self._status_label:
            self._status_label.config(text="Searching...")

        def worker() -> None:
            try:
                matches = self.search_fn(query, self.top_k)
            except Exception as exc:
                print(f"[Spotlight] Search error: {exc}")
                matches = []
            self.root.after(0, lambda: self._on_search_complete(seq, matches))

        threading.Thread(target=worker, daemon=True).start()

    def _on_search_complete(self, seq: int, matches: List[SearchResult]) -> None:
        if seq != self._search_seq:
            return
        if self._status_label:
            self._status_label.config(text="Enter: Copy top match")
        self._render_results(matches)

    def _render_results(self, matches: List[SearchResult]) -> None:
        if self._results_frame is None:
            return
        for child in self._results_frame.winfo_children():
            child.destroy()
        self._thumb_refs.clear()
        self._results = matches

        if not matches:
            tk.Label(
                self._results_frame,
                text="Type a visual description to search...",
                bg="#1E1F22",
                fg="#80848E",
                font=("Inter", 11),
            ).pack(pady=40)
            return

        for idx, res in enumerate(matches):
            card = tk.Frame(self._results_frame, bg="#2B2D31", padx=6, pady=6)
            card.pack(side=tk.LEFT, padx=4, fill=tk.Y)

            try:
                with Image.open(res.file_path) as img:
                    thumb = ImageOps.fit(img.convert("RGB"), (96, 96), Image.Resampling.LANCZOS)
                    tk_img = ImageTk.PhotoImage(thumb)
                self._thumb_refs.append(tk_img)
                img_lbl = tk.Label(card, image=tk_img, bg="#2B2D31", cursor="hand2")
                img_lbl.pack()
                img_lbl.bind("<Button-1>", lambda _e, p=res.file_path: self._copy_and_hide(p))
            except Exception:
                tk.Label(card, text="[No Preview]", width=12, height=5, bg="#1E1F22", fg="#80848E").pack()

            name = os.path.basename(res.file_path)
            short_name = (name[:13] + "...") if len(name) > 15 else name
            score_txt = f"{res.score * 100:.0f}%" if res.score <= 1.0 else f"{res.score:.1f}%"

            tk.Label(card, text=short_name, bg="#2B2D31", fg="#F2F3F5", font=("Inter", 9, "bold")).pack(pady=(4, 0))
            tk.Label(card, text=score_txt, bg="#2B2D31", fg="#949BA4", font=("Inter", 8)).pack()

            folder_btn = tk.Button(
                card,
                text="Open Folder",
                command=lambda p=res.file_path: reveal_in_folder(p),
                bg="#383A40",
                fg="#DBDEE1",
                relief=tk.FLAT,
                font=("Inter", 8),
                cursor="hand2",
            )
            folder_btn.pack(pady=(3, 0), fill=tk.X)

            if idx == 0:
                card.configure(highlightbackground="#EF4444", highlightthickness=1)

    def _on_enter(self, _event: tk.Event) -> None:
        if self._results:
            self._copy_and_hide(self._results[0].file_path)

    def _copy_and_hide(self, file_path: str) -> None:
        copy_image_to_clipboard(file_path)
        self.hide()
