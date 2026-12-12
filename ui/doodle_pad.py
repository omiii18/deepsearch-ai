"""
Sketch-to-Search Doodle Pad for DeepSearch AI.

Mirrors Tkinter Canvas strokes onto an in-memory PIL.ImageDraw surface
in real time so CLIP receives a clean RGB image without PostScript quirks.
"""

from __future__ import annotations

import tkinter as tk
from typing import Callable, List, Optional, Tuple

import customtkinter as ctk
import numpy as np
from PIL import Image, ImageDraw

EncodeImageFn = Callable[[Image.Image], np.ndarray]
SearchVectorFn = Callable[[np.ndarray, int], List[Tuple[str, float]]]


class DoodlePadPanel(tk.Frame):
    """
    Embeddable Sketch-to-Search panel with color swatches, eraser,
    brush-size slider, and optional debounced auto-search.
    """

    CANVAS_BG = "#F8F9FA"  # Off-white neutral visual search surface
    PALETTE = [
        ("Black", "#111111"),
        ("White", "#FFFFFF"),
        ("Blue", "#2563EB"),
        ("Red", "#DC2626"),
        ("Yellow", "#EAB308"),
        ("Green", "#16A34A"),
    ]

    def __init__(
        self,
        parent: tk.Widget,
        encode_image_fn: EncodeImageFn,
        search_vector_fn: SearchVectorFn,
        on_results_fn: Callable[[List[Tuple[str, float]]], None],
        canvas_size: int = 280,
        top_k: int = 12,
    ) -> None:
        super().__init__(parent, bg="#FFFFFF", padx=12, pady=12, highlightbackground="#E5E7EB", highlightthickness=1)
        self.encode_image_fn = encode_image_fn
        self.search_vector_fn = search_vector_fn
        self.on_results_fn = on_results_fn
        self.canvas_size = canvas_size
        self.top_k = top_k

        self.current_color: str = "#111111"
        self.is_eraser: bool = False
        self.brush_size = tk.IntVar(value=10)
        self.auto_search = tk.BooleanVar(value=False)

        self._last_xy: Optional[Tuple[int, int]] = None
        self._debounce_id: Optional[str] = None

        # In-memory RGB surface mirrored in real time for CLIP
        self._pil_image = Image.new("RGB", (canvas_size, canvas_size), self.CANVAS_BG)
        self._pil_draw = ImageDraw.Draw(self._pil_image)

        self._build_ui()

    def _build_ui(self) -> None:
        tk.Label(
            self,
            text="Sketch-to-Search",
            bg="#FFFFFF",
            fg="#1F2937",
            font=("Inter", 12, "bold"),
        ).pack(anchor=tk.W, pady=(0, 6))

        self.canvas = tk.Canvas(
            self,
            width=self.canvas_size,
            height=self.canvas_size,
            bg=self.CANVAS_BG,
            highlightthickness=1,
            highlightbackground="#D1D5DB",
            cursor="crosshair",
        )
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        palette_row = tk.Frame(self, bg="#FFFFFF")
        palette_row.pack(fill=tk.X, pady=(8, 4))

        for _name, hex_color in self.PALETTE:
            swatch = tk.Label(
                palette_row,
                bg=hex_color,
                width=3,
                height=1,
                relief=tk.SOLID,
                bd=1,
                cursor="hand2",
            )
            swatch.pack(side=tk.LEFT, padx=3, pady=2)
            swatch.bind("<Button-1>", lambda _e, c=hex_color: self._select_color(c))

        ctk.CTkButton(
            palette_row,
            text="Eraser",
            width=64,
            height=26,
            corner_radius=6,
            command=self._select_eraser,
            fg_color="#F3F4F6",
            text_color="#1F2937",
            hover_color="#E5E7EB",
            font=("Inter", 11, "bold"),
        ).pack(side=tk.RIGHT)

        slider_row = tk.Frame(self, bg="#FFFFFF")
        slider_row.pack(fill=tk.X, pady=4)
        tk.Label(slider_row, text="Brush:", bg="#FFFFFF", fg="#6B7280", font=("Inter", 9)).pack(
            side=tk.LEFT
        )
        tk.Scale(
            slider_row,
            from_=2,
            to=32,
            orient=tk.HORIZONTAL,
            variable=self.brush_size,
            bg="#FFFFFF",
            fg="#1F2937",
            highlightthickness=0,
            troughcolor="#E5E7EB",
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 0))

        action_row = tk.Frame(self, bg="#FFFFFF")
        action_row.pack(fill=tk.X, pady=(6, 0))

        ctk.CTkButton(
            action_row,
            text="Clear",
            width=76,
            height=32,
            corner_radius=8,
            command=self.clear_canvas,
            fg_color="#E5E7EB",
            text_color="#1F2937",
            hover_color="#D1D5DB",
            font=("Inter", 12, "bold"),
        ).pack(side=tk.LEFT)

        ctk.CTkButton(
            action_row,
            text="Search Sketch",
            width=120,
            height=32,
            corner_radius=8,
            command=self.run_search,
            fg_color="#1F2937",
            text_color="#FFFFFF",
            hover_color="#374151",
            font=("Inter", 12, "bold"),
        ).pack(side=tk.RIGHT)

        tk.Checkbutton(
            self,
            text="Auto-search while drawing",
            variable=self.auto_search,
            bg="#FFFFFF",
            fg="#4B5563",
            selectcolor="#F3F4F6",
            activebackground="#FFFFFF",
            font=("Inter", 9),
        ).pack(anchor=tk.W, pady=(6, 0))

    def _select_color(self, hex_color: str) -> None:
        self.is_eraser = False
        self.current_color = hex_color

    def _select_eraser(self) -> None:
        self.is_eraser = True

    def _active_stroke_color(self) -> str:
        return self.CANVAS_BG if self.is_eraser else self.current_color

    def _on_press(self, event: tk.Event) -> None:
        self._last_xy = (event.x, event.y)
        self._draw_segment(event.x, event.y, event.x, event.y)

    def _on_drag(self, event: tk.Event) -> None:
        if self._last_xy is None:
            self._last_xy = (event.x, event.y)
        x0, y0 = self._last_xy
        self._draw_segment(x0, y0, event.x, event.y)
        self._last_xy = (event.x, event.y)

    def _on_release(self, _event: tk.Event) -> None:
        self._last_xy = None
        if self.auto_search.get():
            self._schedule_debounced_search()

    def _draw_segment(self, x0: int, y0: int, x1: int, y1: int) -> None:
        color = self._active_stroke_color()
        width = self.brush_size.get()
        r = width / 2.0

        self.canvas.create_line(
            x0, y0, x1, y1, fill=color, width=width, capstyle=tk.ROUND, smooth=True
        )
        self._pil_draw.line([(x0, y0), (x1, y1)], fill=color, width=width)
        self._pil_draw.ellipse([x1 - r, y1 - r, x1 + r, y1 + r], fill=color)

    def _schedule_debounced_search(self) -> None:
        if self._debounce_id is not None:
            self.after_cancel(self._debounce_id)
        self._debounce_id = self.after(450, self.run_search)

    def clear_canvas(self) -> None:
        """Reset both the Tkinter canvas and the backing PIL image."""
        self.canvas.delete("all")
        self._pil_image = Image.new("RGB", (self.canvas_size, self.canvas_size), self.CANVAS_BG)
        self._pil_draw = ImageDraw.Draw(self._pil_image)

    def get_pil_image(self) -> Image.Image:
        """Return a copy of the current sketch as an RGB PIL.Image."""
        return self._pil_image.copy()

    def run_search(self) -> None:
        """Encode the current sketch and query the vector index."""
        self._debounce_id = None
        sketch = self.get_pil_image()
        query_vec = self.encode_image_fn(sketch)
        results = self.search_vector_fn(query_vec, self.top_k)
        self.on_results_fn(results)


if __name__ == "__main__":
    def mock_encode_image(pil_img: Image.Image) -> np.ndarray:
        arr = np.asarray(pil_img.resize((16, 16)), dtype=np.float32).flatten()
        norm = np.linalg.norm(arr) or 1.0
        return (arr / norm).reshape(1, -1)

    def mock_search_vector(vec: np.ndarray, top_k: int) -> List[Tuple[str, float]]:
        mean_val = float(vec.mean())
        return [(f"sketch_match_{i}.jpg", round(95.0 - i * 5.0 + mean_val, 1)) for i in range(min(top_k, 4))]

    root = tk.Tk()
    root.title("DeepSearch AI - Doodle Pad Test")
    root.configure(bg="#F8F9FA")

    out_var = tk.StringVar(value="Draw something and click 'Search Sketch'")

    def handle_results(res: List[Tuple[str, float]]) -> None:
        out_var.set("\n".join(f"{name}  (score: {score})" for name, score in res))

    pad = DoodlePadPanel(root, mock_encode_image, mock_search_vector, handle_results)
    pad.pack(padx=12, pady=12)
    tk.Label(root, textvariable=out_var, bg="#F8F9FA", fg="#1F2937", justify=tk.LEFT).pack(pady=(0, 12))

    root.mainloop()
