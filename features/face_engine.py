"""
Local Face Detection, Embeddings & Clustering Engine for DeepSearch AI.

Uses InsightFace (FaceAnalysis + ONNXRuntime) when available, keeping all
face embeddings and clusters 100% local in SQLite + FAISS.
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import faiss
import numpy as np
from PIL import Image

try:
    from insightface.app import FaceAnalysis
except ImportError:
    FaceAnalysis = None


@dataclass
class FaceRecord:
    face_id: int
    filename: str
    image_path: str
    bbox: Tuple[float, float, float, float]
    thumb_path: str
    cluster_id: int
    cluster_label: str


@dataclass
class PersonCluster:
    cluster_id: int
    label: str
    face_count: int
    sample_thumb_path: str


class FaceEngine:
    """Local face detection, FAISS indexing, clustering, and search."""

    def __init__(self, catalog_dir: str) -> None:
        self.catalog_dir = catalog_dir
        self.db_path = os.path.join(catalog_dir, "faces.db")
        self.index_path = os.path.join(catalog_dir, "faces.index")
        self.thumb_dir = os.path.join(catalog_dir, "face_thumbs")
        self._app = None
        self._init_db()

    @staticmethod
    def is_available() -> bool:
        return FaceAnalysis is not None

    @staticmethod
    def install_instructions() -> str:
        return (
            "Face Search requires insightface and onnxruntime.\n"
            "Install with: pip install insightface onnxruntime"
        )

    def _init_db(self) -> None:
        os.makedirs(self.catalog_dir, exist_ok=True)
        os.makedirs(self.thumb_dir, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS faces (
                face_id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                image_path TEXT NOT NULL,
                x1 REAL NOT NULL,
                y1 REAL NOT NULL,
                x2 REAL NOT NULL,
                y2 REAL NOT NULL,
                thumb_path TEXT NOT NULL,
                cluster_id INTEGER DEFAULT -1,
                embedding BLOB NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS clusters (
                cluster_id INTEGER PRIMARY KEY,
                label TEXT NOT NULL
            )
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_faces_filename ON faces(filename)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_faces_cluster ON faces(cluster_id)")
        conn.commit()
        conn.close()

    def _ensure_model(self) -> None:
        if FaceAnalysis is None:
            raise RuntimeError(self.install_instructions())
        if self._app is None:
            self._app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
            self._app.prepare(ctx_id=0, det_size=(640, 640))

    def detect_embeddings(
        self,
        image_path: str,
        min_det_score: float = 0.65,
        min_face_px: int = 24,
    ) -> List[Tuple[Tuple[float, float, float, float], np.ndarray]]:
        """Detect real faces in an image and return [(bbox, l2_normalized_embedding), ...]."""
        self._ensure_model()
        with Image.open(image_path) as raw:
            rgb = raw.convert("RGB")
            arr = np.asarray(rgb)[:, :, ::-1]  # BGR for insightface
        faces = self._app.get(arr)
        results = []
        for f in faces:
            if float(getattr(f, "det_score", 1.0)) < min_det_score:
                continue
            x1, y1, x2, y2 = [float(v) for v in f.bbox]
            if (x2 - x1) < min_face_px or (y2 - y1) < min_face_px:
                continue
            emb = np.asarray(f.embedding, dtype="float32")
            norm = float(np.linalg.norm(emb)) or 1.0
            emb = emb / norm
            results.append(((x1, y1, x2, y2), emb))
        return results

    def scan_folder(
        self,
        image_folder: str,
        filenames: List[str],
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> int:
        """Scan images in folder, store face crops + embeddings, and rebuild FAISS + clusters."""
        self._ensure_model()
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("DELETE FROM faces")
        conn.commit()

        total = len(filenames)
        all_embeds: List[np.ndarray] = []

        for idx, fname in enumerate(filenames, start=1):
            img_path = os.path.join(image_folder, fname)
            if progress_callback:
                progress_callback(idx, total, f"Scanning faces: {fname}")
            try:
                detected = self.detect_embeddings(img_path)
                if not detected:
                    continue
                with Image.open(img_path) as raw:
                    rgb = raw.convert("RGB")
                    w, h = rgb.size
                    for f_i, (bbox, emb) in enumerate(detected):
                        x1, y1, x2, y2 = bbox
                        cx1, cy1 = max(0, int(x1)), max(0, int(y1))
                        cx2, cy2 = min(w, int(x2)), min(h, int(y2))
                        if cx2 <= cx1 or cy2 <= cy1:
                            continue
                        crop = rgb.crop((cx1, cy1, cx2, cy2))
                        crop.thumbnail((160, 160))
                        thumb_name = f"{os.path.splitext(fname)[0]}_f{f_i}.jpg"
                        thumb_path = os.path.join(self.thumb_dir, thumb_name)
                        crop.save(thumb_path)

                        cur.execute(
                            """
                            INSERT INTO faces (filename, image_path, x1, y1, x2, y2, thumb_path, cluster_id, embedding)
                            VALUES (?, ?, ?, ?, ?, ?, ?, -1, ?)
                            """,
                            (fname, img_path, x1, y1, x2, y2, thumb_path, emb.tobytes()),
                        )
                        all_embeds.append(emb)
            except Exception as exc:
                print(f"[FaceEngine] Skipping {fname}: {exc}")

        conn.commit()
        conn.close()

        if all_embeds:
            mat = np.stack(all_embeds).astype("float32")
            f_idx = faiss.IndexFlatIP(mat.shape[1])
            f_idx.add(mat)
            faiss.write_index(f_idx, self.index_path)
            self.cluster_faces()

        return len(all_embeds)

    def cluster_faces(self, cosine_threshold: float = 0.55, min_cluster_size: int = 2) -> List[PersonCluster]:
        """
        Group similar face embeddings using greedy centroid clustering.
        Only faces with >= `min_cluster_size` similar appearances are grouped;
        isolated/unique faces remain ungrouped (cluster_id = -1).
        """
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        rows = cur.execute("SELECT face_id, embedding FROM faces ORDER BY face_id").fetchall()
        if not rows:
            conn.close()
            return []

        face_ids = [r[0] for r in rows]
        vecs = np.stack([np.frombuffer(r[1], dtype="float32") for r in rows])

        # Greedy centroid clustering (prevents transitive chaining of unrelated faces)
        groups: List[List[int]] = []
        centroids: List[np.ndarray] = []
        for idx_pos, vec in enumerate(vecs):
            if not centroids:
                groups.append([idx_pos])
                centroids.append(vec.copy())
                continue
            sims = np.dot(np.stack(centroids), vec)
            best_c = int(np.argmax(sims))
            if float(sims[best_c]) >= cosine_threshold:
                groups[best_c].append(idx_pos)
                new_cent = np.mean(vecs[groups[best_c]], axis=0)
                norm = float(np.linalg.norm(new_cent)) or 1.0
                centroids[best_c] = new_cent / norm
            else:
                groups.append([idx_pos])
                centroids.append(vec.copy())

        existing_labels = dict(cur.execute("SELECT cluster_id, label FROM clusters").fetchall())
        cur.execute("UPDATE faces SET cluster_id = -1")
        cur.execute("DELETE FROM clusters")

        cid = 0
        for comp in groups:
            if len(comp) < min_cluster_size:
                continue
            label = existing_labels.get(cid, f"Person {cid + 1}")
            cur.execute("INSERT INTO clusters (cluster_id, label) VALUES (?, ?)", (cid, label))
            for idx_pos in comp:
                cur.execute("UPDATE faces SET cluster_id = ? WHERE face_id = ?", (cid, face_ids[idx_pos]))
            cid += 1

        conn.commit()
        conn.close()
        return self.list_clusters()

    def list_clusters(self) -> List[PersonCluster]:
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        rows = cur.execute(
            """
            SELECT c.cluster_id, c.label, COUNT(DISTINCT f.filename), MIN(f.thumb_path)
            FROM clusters c
            JOIN faces f ON f.cluster_id = c.cluster_id
            WHERE c.cluster_id >= 0
            GROUP BY c.cluster_id
            ORDER BY COUNT(DISTINCT f.filename) DESC
            """
        ).fetchall()
        conn.close()
        return [PersonCluster(r[0], r[1], r[2], r[3]) for r in rows]

    def rename_cluster(self, cluster_id: int, new_label: str) -> None:
        conn = sqlite3.connect(self.db_path)
        conn.execute("UPDATE clusters SET label = ? WHERE cluster_id = ?", (new_label.strip(), cluster_id))
        conn.commit()
        conn.close()

    def get_images_for_cluster(self, cluster_id: int) -> List[Tuple[str, float]]:
        conn = sqlite3.connect(self.db_path)
        rows = conn.execute(
            "SELECT DISTINCT filename FROM faces WHERE cluster_id = ?", (cluster_id,)
        ).fetchall()
        conn.close()
        return [(r[0], 100.0) for r in rows]

    def search_by_reference_image(self, ref_image_path: str, top_k: int = 20, min_sim: float = 0.35) -> List[Tuple[str, float]]:
        """Find all indexed images containing the face in `ref_image_path`."""
        detected = self.detect_embeddings(ref_image_path)
        if not detected:
            return []
        query_emb = detected[0][1].reshape(1, -1).astype("float32")
        return self.search_by_embedding(query_emb, top_k=top_k, min_sim=min_sim)

    def search_by_embedding(self, query_emb: np.ndarray, top_k: int = 20, min_sim: float = 0.35) -> List[Tuple[str, float]]:
        if not os.path.exists(self.index_path):
            return []
        f_idx = faiss.read_index(self.index_path)
        k = min(top_k, f_idx.ntotal)
        if k <= 0:
            return []
        D, I = f_idx.search(query_emb.reshape(1, -1).astype("float32"), k)

        conn = sqlite3.connect(self.db_path)
        rows = conn.execute("SELECT face_id, filename FROM faces ORDER BY face_id").fetchall()
        conn.close()

        seen: Dict[str, float] = {}
        for sim, idx in zip(D[0], I[0]):
            if idx == -1 or idx >= len(rows) or float(sim) < min_sim:
                continue
            fname = rows[int(idx)][1]
            pct = min(100.0, max(0.0, float(sim) * 100.0))
            if fname not in seen or pct > seen[fname]:
                seen[fname] = pct
        return sorted(seen.items(), key=lambda x: x[1], reverse=True)
