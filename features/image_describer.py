"""
Local Image Description & Visual Q&A Engine for DeepSearch AI.

Caches generated descriptions in SQLite keyed by (file_hash, describer_model).
Supports local `transformers` (BLIP) or Ollama Vision when available, with an
instant offline EXIF + OCR + visual-metadata fallback so it always works.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sqlite3
import urllib.request
from typing import Optional

from PIL import Image, ExifTags

try:
    from transformers import (
        BlipForConditionalGeneration,
        BlipForQuestionAnswering,
        BlipProcessor,
    )
    import torch
except ImportError:
    BlipForConditionalGeneration = None
    BlipForQuestionAnswering = None
    BlipProcessor = None
    torch = None


class ImageDescriber:
    """Local image captioning, SQLite caching, and follow-up visual Q&A."""

    def __init__(self, db_path: str, model_label: str = "Auto (Local VLM / Ollama / Fallback)") -> None:
        self.db_path = db_path
        self.model_label = model_label
        self._blip_processor = None
        self._blip_model = None
        self._vqa_processor = None
        self._vqa_model = None
        self._init_db()

    def _init_db(self) -> None:
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS image_descriptions (
                file_hash TEXT NOT NULL,
                describer_model TEXT NOT NULL,
                file_path TEXT NOT NULL,
                description TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (file_hash, describer_model)
            )
            """
        )
        conn.commit()
        conn.close()

    @staticmethod
    def _hash_file(image_path: str) -> str:
        h = hashlib.sha256()
        with open(image_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def _get_cached(self, file_hash: str, model_key: str) -> Optional[str]:
        conn = sqlite3.connect(self.db_path)
        row = conn.execute(
            "SELECT description FROM image_descriptions WHERE file_hash = ? AND describer_model = ?",
            (file_hash, model_key),
        ).fetchone()
        conn.close()
        return row[0] if row else None

    def _save_cache(self, file_hash: str, model_key: str, image_path: str, description: str) -> None:
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """
            INSERT OR REPLACE INTO image_descriptions (file_hash, describer_model, file_path, description)
            VALUES (?, ?, ?, ?)
            """,
            (file_hash, model_key, image_path, description),
        )
        conn.commit()
        conn.close()

    def _try_blip_caption(self, image_path: str) -> Optional[str]:
        if BlipProcessor is None or BlipForConditionalGeneration is None:
            return None
        try:
            if self._blip_processor is None:
                self._blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
                self._blip_model = BlipForConditionalGeneration.from_pretrained(
                    "Salesforce/blip-image-captioning-base"
                )
            with Image.open(image_path) as img:
                rgb = img.convert("RGB")
                inputs = self._blip_processor(rgb, return_tensors="pt")
                with torch.no_grad():
                    out = self._blip_model.generate(**inputs, max_new_tokens=60)
                return self._blip_processor.decode(out[0], skip_special_tokens=True).strip()
        except Exception as exc:
            print(f"[ImageDescriber] BLIP caption error: {exc}")
            return None

    def _try_ollama_vision(self, image_path: str, prompt: str) -> Optional[str]:
        try:
            with open(image_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            payload = json.dumps(
                {"model": "llava", "prompt": prompt, "images": [b64], "stream": False}
            ).encode("utf-8")
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data.get("response", "").strip() or None
        except Exception:
            return None

    @staticmethod
    def _fallback_summary(image_path: str, ocr_text: str = "") -> str:
        parts = []
        try:
            with Image.open(image_path) as img:
                w, h = img.size
                orient = "landscape" if w > h else "portrait" if h > w else "square"
                parts.append(f"Image '{os.path.basename(image_path)}' ({w}x{h}px, {orient}, {img.mode}).")
                exif = img.getexif()
                if exif:
                    meta = []
                    for tag_id, val in exif.items():
                        tag = ExifTags.TAGS.get(tag_id, tag_id)
                        if tag in ("DateTimeOriginal", "Make", "Model"):
                            meta.append(f"{tag}: {str(val).strip()}")
                    if meta:
                        parts.append("EXIF: " + ", ".join(meta) + ".")
        except Exception as exc:
            parts.append(f"Could not read image metadata ({exc}).")

        if ocr_text.strip():
            snippet = ocr_text.strip().replace("\n", " ")[:240]
            parts.append(f"Detected text: \"{snippet}\"")
        else:
            parts.append("No embedded OCR text detected. (Install 'transformers' or run Ollama 'llava' for rich VLM captions.)")
        return "\n".join(parts)

    def describe(self, image_path: str, ocr_text: str = "") -> str:
        """Generate or return cached description for `image_path`."""
        file_hash = self._hash_file(image_path)
        cached = self._get_cached(file_hash, self.model_label)
        if cached:
            return cached

        desc: Optional[str] = None
        if "BLIP" in self.model_label or "Auto" in self.model_label:
            desc = self._try_blip_caption(image_path)

        if desc is None and ("Ollama" in self.model_label or "Auto" in self.model_label):
            desc = self._try_ollama_vision(
                image_path,
                "Describe this image concisely, listing key visual elements and any visible text.",
            )

        if not desc:
            return self._fallback_summary(image_path, ocr_text=ocr_text)

        self._save_cache(file_hash, self.model_label, image_path, desc)
        return desc

    def _try_blip_vqa(self, image_path: str, question: str) -> Optional[str]:
        if BlipProcessor is None or BlipForQuestionAnswering is None:
            return None
        try:
            if self._vqa_processor is None:
                self._vqa_processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
                self._vqa_model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")
            with Image.open(image_path) as img:
                rgb = img.convert("RGB")
                inputs = self._vqa_processor(rgb, question, return_tensors="pt")
                with torch.no_grad():
                    out = self._vqa_model.generate(**inputs, max_new_tokens=30)
                return self._vqa_processor.decode(out[0], skip_special_tokens=True).strip()
        except Exception as exc:
            print(f"[ImageDescriber] BLIP VQA error: {exc}")
            return None

    def ask_question(self, image_path: str, question: str, ocr_text: str = "") -> str:
        """Answer a follow-up question about `image_path` locally."""
        ans = self._try_blip_vqa(image_path, question)
        if ans:
            return ans

        ans = self._try_ollama_vision(image_path, question)
        if ans:
            return ans

        # Fallback: answer from OCR + metadata + cached description
        base_desc = self.describe(image_path, ocr_text=ocr_text)
        if ocr_text.strip():
            return f"Based on local OCR & metadata:\n{base_desc}\n\nVisible OCR text:\n{ocr_text.strip()[:400]}"
        return f"Local VLM Q&A requires 'transformers' or Ollama ('llava').\n\nSummary:\n{base_desc}"
