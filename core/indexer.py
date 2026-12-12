"""
Configurable Batched Indexer for DeepSearch AI.

Supports configurable batch sizes (4, 8, 16, 32, 64), per-file corruption
isolation, OOM chunk-halving fallback, and model-aware FAISS metadata.
"""

from __future__ import annotations

import json
import os
import pickle
import time
from collections import OrderedDict
from typing import Any, Callable, List, Optional, Tuple

import faiss
import numpy as np
from PIL import Image
import torch

from index import extract_text_from_image, get_catalog_paths, hide_folder_windows, init_ocr_db
from core.models_manager import write_index_model_meta

BATCH_SIZE_PRESETS: List[int] = [4, 8, 16, 32, 64]
VALID_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".heic", ".HEIC")


def _encode_with_oom_fallback(
    model: Any,
    preprocess: Any,
    images: List[Image.Image],
    filenames: List[str],
    device: str,
) -> Tuple[List[np.ndarray], List[str]]:
    """
    Encode a list of PIL images. On OOM / RuntimeError, recursively splits
    the batch in half (down to 1) so indexing completes safely.
    """
    if not images:
        return [], []

    try:
        tensors = torch.stack([preprocess(img) for img in images]).to(device)
        with torch.no_grad():
            embeds = model.encode_image(tensors)
            embeds = embeds / embeds.norm(dim=-1, keepdim=True)
        vecs = [e.cpu().numpy().flatten() for e in embeds]
        return vecs, filenames
    except RuntimeError as exc:
        if len(images) == 1:
            print(f"[Indexer] Skipping {filenames[0]} due to runtime/memory error: {exc}")
            return [], []
        mid = len(images) // 2
        print(f"[Indexer] Batch memory pressure ({exc}); retrying with chunk size {mid}...")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        v1, f1 = _encode_with_oom_fallback(model, preprocess, images[:mid], filenames[:mid], device)
        v2, f2 = _encode_with_oom_fallback(model, preprocess, images[mid:], filenames[mid:], device)
        return v1 + v2, f1 + f2


def build_index_batched(
    image_folder: str,
    model: Any,
    preprocess: Any,
    device: str,
    batch_size: int = 32,
    model_name: str = "ViT-B/32",
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> int:
    """
    Build FAISS, OCR SQLite, thumbnail, and model_meta catalog with configurable
    batch_size, bad-file isolation, and OOM fallback.
    """
    if not image_folder or not os.path.isdir(image_folder) or model is None:
        return 0

    batch_size = max(1, int(batch_size))
    catalog_dir, index_file, mapping_file, keywords_file, ocr_db_file = get_catalog_paths(image_folder)
    os.makedirs(catalog_dir, exist_ok=True)
    hide_folder_windows(catalog_dir)

    ocr_conn = init_ocr_db(ocr_db_file)
    ocr_cursor = ocr_conn.cursor()
    ocr_cursor.execute("DELETE FROM ocr_data")
    ocr_conn.commit()

    image_files = [
        f for f in os.listdir(image_folder)
        if not f.startswith("._") and f.lower().endswith(VALID_EXTS)
    ]
    total_images = len(image_files)
    if total_images == 0:
        ocr_conn.close()
        return 0

    thumb_dir = os.path.join(catalog_dir, "thumbnails")
    os.makedirs(thumb_dir, exist_ok=True)

    categories = [
        "animal", "bird", "city", "building", "landscape", "food", "people",
        "car", "beach", "mountain", "sunset", "party", "night", "flower",
        "water", "snow", "forest", "indoor", "outdoor", "sky", "sea", "street",
        "dog", "cat", "architecture", "nature", "portrait", "vehicle", "dance", "drive",
    ]
    try:
        import clip
        text_inputs = clip.tokenize(categories).to(device)
        with torch.no_grad():
            text_features = model.encode_text(text_inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        cat_dim = text_features.shape[1]
    except Exception:
        text_features = None
        cat_dim = 0

    category_counts = np.zeros(len(categories))
    filenames_map: OrderedDict[str, int] = OrderedDict()
    embeddings_list: List[np.ndarray] = []

    total_batches = (total_images + batch_size - 1) // batch_size
    processed = 0
    start_time = time.time()

    for batch_idx, start in enumerate(range(0, total_images, batch_size), start=1):
        chunk_files = image_files[start : start + batch_size]
        valid_imgs: List[Image.Image] = []
        valid_names: List[str] = []

        for fname in chunk_files:
            path = os.path.join(image_folder, fname)
            try:
                with Image.open(path) as raw:
                    img = raw.convert("RGB")
                img.thumbnail((1024, 1024))

                thumb = img.copy()
                thumb.thumbnail((250, 250))
                thumb.save(os.path.join(thumb_dir, fname))

                extracted_text = extract_text_from_image(img)
                if extracted_text:
                    ocr_cursor.execute(
                        "INSERT INTO ocr_data (filename, text_content) VALUES (?, ?)",
                        (fname, extracted_text),
                    )

                valid_imgs.append(img)
                valid_names.append(fname)
            except Exception as exc:
                print(f"[Indexer] Isolated bad/corrupted file '{fname}': {exc}")

            processed += 1
            if progress_callback:
                elapsed = max(0.01, time.time() - start_time)
                rate = processed / elapsed
                eta = int((total_images - processed) / rate) if rate > 0 else 0
                progress_callback(
                    processed,
                    total_images,
                    f"Batch {batch_idx}/{total_batches} (bs={batch_size}) | ETA {eta}s",
                )

        if valid_imgs:
            vecs, ok_names = _encode_with_oom_fallback(model, preprocess, valid_imgs, valid_names, device)
            for vec, fname in zip(vecs, ok_names):
                embeddings_list.append(vec)
                filenames_map[fname] = len(filenames_map)

            if vecs and text_features is not None and len(vecs[0]) == cat_dim:
                v_tensor = torch.from_numpy(np.stack(vecs)).to(device)
                similarity = (100.0 * v_tensor @ text_features.T).softmax(dim=-1)
                for idx in similarity.argmax(dim=-1).cpu().numpy():
                    category_counts[idx] += 1

    ocr_conn.commit()
    ocr_conn.close()

    if not embeddings_list:
        return 0

    embeddings_matrix = np.stack(embeddings_list).astype("float32")
    dim = int(embeddings_matrix.shape[1])
    faiss_index = faiss.IndexFlatL2(dim)
    faiss_index.add(embeddings_matrix)
    faiss.write_index(faiss_index, index_file)

    with open(mapping_file, "wb") as f:
        pickle.dump(list(filenames_map.keys()), f)

    write_index_model_meta(catalog_dir, model_name, dim)

    top_indices = np.argsort(category_counts)[::-1][:12]
    top_keywords = [categories[i] for i in top_indices if category_counts[i] > 0]
    with open(keywords_file, "w", encoding="utf-8") as f:
        json.dump(top_keywords, f)

    return len(filenames_map)
