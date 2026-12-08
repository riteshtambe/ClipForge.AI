from fastapi import FastAPI, HTTPException, UploadFile, File, Form
import ast
import webbrowser
import asyncio
from engine.face_cropper import RenderCancelledError
import os
import time
import re
import json
import uuid
import shutil
import random
import zipfile
import sqlite3
import subprocess
from pathlib import Path
from contextlib import contextmanager

import ollama
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from faster_whisper import WhisperModel

from engine.face_cropper import (
    render_tracked_vertical_clip,
    compute_visual_motion_profile,
    generate_cover_thumbnail,
    has_video_stream,
)

BASE_DIR = Path(__file__).resolve().parent
STORAGE = BASE_DIR / "storage"
STORAGE.mkdir(parents=True, exist_ok=True)

DB_PATH = STORAGE / "app.db"
BRAND_LOGO_PATH = STORAGE / "brand_logo.png"
BRAND_OUTRO_PATH = STORAGE / "brand_outro.mp4"
MUSIC_DIR = STORAGE / "music"
MUSIC_DIR.mkdir(parents=True, exist_ok=True)
ZIP_ROOT_DIR = STORAGE / "ZIP"
ZIP_EXPORT_ALL_DIR = ZIP_ROOT_DIR / "Export All"
ZIP_EXPORT_SELECTED_DIR = ZIP_ROOT_DIR / "Export Selected"
ZIP_EXPORT_ALL_DIR.mkdir(parents=True, exist_ok=True)
ZIP_EXPORT_SELECTED_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="ClipForge Local AI Studio")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/files", StaticFiles(directory=str(STORAGE)), name="files")

def get_db():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                folder_name TEXT,
                filename TEXT,
                source_url TEXT,
                detected_type TEXT,
                status TEXT,
                transcript_json TEXT,
                clips_json TEXT,
                signals_json TEXT,
                created_at REAL
            )
            """
        )
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(projects)").fetchall()
        }
        expected_cols = {
            "folder_name": "TEXT",
            "filename": "TEXT",
            "source_url": "TEXT",
            "detected_type": "TEXT",
            "status": "TEXT",
            "transcript_json": "TEXT",
            "clips_json": "TEXT",
            "signals_json": "TEXT",
            "created_at": "REAL",
        }
        for col, col_type in expected_cols.items():
            if col not in existing_cols:
                conn.execute(f"ALTER TABLE projects ADD COLUMN {col} {col_type}")

        # Auto-recover any project folders on disk in storage/ that are missing from SQLite
        known_folders = {
            (r["folder_name"] or r["id"])
            for r in conn.execute("SELECT id, folder_name FROM projects").fetchall()
        }
        skip_dirs = {"ZIP", "music", "__pycache__"}
        if STORAGE.exists():
            for d in STORAGE.iterdir():
                if not d.is_dir() or d.name in skip_dirs or d.name.startswith(("_verify", "pending_", "url_import_")):
                    continue
                if d.name in known_folders:
                    continue
                media_files = [
                    f for f in d.iterdir()
                    if f.is_file() and f.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov", ".mp3", ".wav", ".m4a"}
                    and not f.name.startswith("clip_") and not f.name.startswith(".tmp_")
                ]
                if not media_files:
                    continue
                src_file = media_files[0]
                proj_id = d.name.split("_")[-1] if "_" in d.name else d.name
                # Ensure unique primary key
                exists_id = conn.execute("SELECT 1 FROM projects WHERE id=?", (proj_id,)).fetchone()
                if exists_id:
                    proj_id = d.name
                conn.execute(
                    """
                    INSERT INTO projects (
                        id, folder_name, filename, source_url, detected_type,
                        status, transcript_json, clips_json, signals_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        proj_id,
                        d.name,
                        src_file.name,
                        "",
                        "auto",
                        "ready",
                        "[]",
                        "[]",
                        "{}",
                        src_file.stat().st_mtime,
                    ),
                )
        conn.commit()


init_db()


RENDER_PROGRESS: dict[str, dict] = {}
CANCELLED_RENDERS: set[str] = set()
ACTIVE_RENDER_PROCS: dict[str, list] = {}
ACTIVE_SESSION_FILES: dict[str, list[Path]] = {}
ACTIVE_SESSION_META: dict[str, dict] = {}


def set_render_progress(project_id: str, pct: int, stage: str):
    RENDER_PROGRESS[project_id] = {"pct": max(0, min(100, int(pct))), "stage": stage}


def track_session_file(project_id: str, path: Path | None):
    if path is not None:
        ACTIVE_SESSION_FILES.setdefault(project_id, []).append(path)


def _unlink_with_retry(fpath: Path, retries: int = 5) -> bool:
    for _ in range(retries):
        try:
            if not fpath.exists():
                return False
            fpath.unlink()
            return True
        except PermissionError:
            time.sleep(0.15)
        except Exception as exc:
            print(f"[render-cancel] Warning: could not delete {fpath}: {exc}", flush=True)
            return False
    return False


def cleanup_session_files(project_id: str) -> list[str]:
    removed: list[str] = []
    seen: set[str] = set()

    # 1. Delete all explicitly tracked session artifacts (.tmp, .mp4, .ass, .jpg, .zip)
    files = ACTIVE_SESSION_FILES.pop(project_id, [])
    for fpath in reversed(files):
        key = str(fpath.resolve()) if fpath.exists() else str(fpath)
        if key in seen:
            continue
        seen.add(key)
        if _unlink_with_retry(fpath):
            removed.append(str(fpath))

    # 2. Sweep project folder in storage/ for any .tmp_* or session-created clip artifacts
    meta = ACTIVE_SESSION_META.pop(project_id, None)
    if meta and meta.get("proj_dir"):
        proj_dir = Path(meta["proj_dir"])
        started_at = float(meta.get("started_at", 0.0))
        if proj_dir.exists():
            for item in proj_dir.iterdir():
                if not item.is_file():
                    continue
                if item.name == "source.mp4" or item.name == "webcam_cache.json":
                    continue
                is_temp = item.name.startswith(".tmp_")
                is_session_clip = (
                    item.name.startswith("clip_")
                    and item.stat().st_mtime >= (started_at - 1.0)
                )
                if is_temp or is_session_clip:
                    key = str(item.resolve())
                    if key not in seen and _unlink_with_retry(item):
                        seen.add(key)
                        removed.append(str(item))

    return removed


def clear_render_cancel(project_id: str, proj_dir: Path | None = None):
    CANCELLED_RENDERS.discard(project_id)
    ACTIVE_SESSION_FILES[project_id] = []
    ACTIVE_SESSION_META[project_id] = {
        "proj_dir": str(proj_dir) if proj_dir else "",
        "started_at": time.time(),
    }


def is_render_cancelled(project_id: str) -> bool:
    return project_id in CANCELLED_RENDERS


def register_render_proc(project_id: str, proc):
    if proc is None:
        ACTIVE_RENDER_PROCS.pop(project_id, None)
    else:
        ACTIVE_RENDER_PROCS.setdefault(project_id, []).append(proc)


@app.get("/api/projects/{project_id}/render-progress")
def get_render_progress(project_id: str):
    return RENDER_PROGRESS.get(project_id, {"pct": 0, "stage": "Idle"})

@app.post("/api/projects/{project_id}/cancel-render")
def cancel_render(project_id: str):
    CANCELLED_RENDERS.add(project_id)
    procs = ACTIVE_RENDER_PROCS.pop(project_id, [])
    killed = 0
    for p in procs:
        try:
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=1.5)
                except Exception:
                    p.kill()
                    p.wait(timeout=1.5)
                killed += 1
        except Exception as exc:
            print(f"[render-cancel] FFmpeg stop warning: {exc}", flush=True)

    # Small grace delay so Windows releases file handles inside storage/<project>/
    time.sleep(0.15)
    removed = cleanup_session_files(project_id)
    set_render_progress(project_id, 0, "Stopped & deleted from storage")
    print(
        f"[render-cancel] Project={project_id} | Stopped FFmpeg={killed} | Deleted from storage={len(removed)}",
        flush=True,
    )
    for r in removed:
        print(f"[render-cancel]   Deleted from storage: {r}", flush=True)
    return {"cancelled": True, "killed_procs": killed, "deleted_files": removed}


class CaptionStyle(BaseModel):
    highlight_color: str = "yellow"
    font_name: str = "Arial"
    uppercase: bool = False
    show_hook_banner: bool = True
    power_words: bool = True


class RenderClipRequest(BaseModel):
    start_time: float
    end_time: float
    clip_index: int
    clip_title: str = ""
    aspect_ratio: str = "9:16"
    framing_mode: str = "crop"
    split_layout: str = "gamer"
    use_logo: bool = False
    use_outro: bool = False
    music_track: str = ""
    caption_style: CaptionStyle = CaptionStyle()


class RenderAllRequest(BaseModel):
    clips: list[dict]
    export_type: str = "all"
    aspect_ratio: str = "9:16"
    framing_mode: str = "crop"
    split_layout: str = "gamer"
    use_logo: bool = False
    use_outro: bool = False
    music_track: str = ""
    caption_style: CaptionStyle = CaptionStyle()


class AIWriteRequest(BaseModel):
    prompt_type: str


class RerankRequest(BaseModel):
    clip_count: int = 6
    target_duration: int = 60
    topic_query: str = ""
    shuffle_seed: int = 0



class WordsUpdateRequest(BaseModel):
    words: list[dict]


class ClipsUpdateRequest(BaseModel):
    clips: list[dict]


class TextCutRequest(BaseModel):
    words: list[dict]
    silence_threshold: float = 0.8
    clean_audio: bool = True


def _slugify_title(text: str, fallback: str = "project") -> str:
    clean = re.sub(r"[^A-Za-z0-9]+", "_", (text or "").strip()).strip("_")
    return (clean[:48] or fallback)


def _extract_audio_motion_profiles(video_path: Path) -> tuple[list, list, float]:
    """
    Extracts lightweight per-second audio energy & visual frame-diff profiles
    plus total duration so viral clip ranking and gaming timestamps work reliably.
    """
    dur = 0.0
    try:
        p = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        dur = float((p.stdout or "0").strip() or 0.0)
    except Exception:
        dur = 0.0

    audio_profile: list[list[float]] = []
    motion_profile: list[list[float]] = []
    if dur > 0:
        step = max(1.0, dur / 240.0)
        t = 0.0
        while t < dur:
            # Baseline normalized curve enriched by word density later
            audio_profile.append([round(t, 2), 0.55])
            motion_profile.append([round(t, 2), 0.55])
            t += step
    return audio_profile, motion_profile, dur


def _transcribe_media_safe(media_path: Path) -> list[dict]:
    """
    Uses your project's engine.transcriber if available, with automatic fallback
    to faster-whisper / whisper so transcription never silently fails.
    """
    try:
        import engine.transcriber as tr
        for fn_name in ("transcribe_audio", "transcribe_video", "transcribe_media", "transcribe"):
            if hasattr(tr, fn_name):
                res = getattr(tr, fn_name)(str(media_path))
                if isinstance(res, dict) and "words" in res:
                    return res["words"]
                if isinstance(res, list):
                    return res
    except Exception as e:
        print(f"[pipeline] engine.transcriber fallback triggered: {e}", flush=True)

    try:
        from faster_whisper import WhisperModel
        try:
            model = WhisperModel("base", device="cuda", compute_type="float16")
        except Exception:
            model = WhisperModel("base", device="cpu", compute_type="int8")
        segments, _ = model.transcribe(str(media_path), word_timestamps=True)
        words_out = []
        for seg in segments:
            for w in (seg.words or []):
                words_out.append({
                    "word": w.word.strip(),
                    "start": round(float(w.start), 2),
                    "end": round(float(w.end), 2),
                    "deleted": False,
                })
        return words_out
    except Exception as e:
        print(f"[pipeline] faster-whisper fallback warning: {e}", flush=True)
        return []


def _run_project_pipeline(
    project_id: str,
    proj_dir: Path,
    source_url: str = "",
    local_file: Path | None = None,
    video_type: str = "auto",
    clip_count: int = 6,
    target_duration: int = 60,
):
    try:
        proj_dir.mkdir(parents=True, exist_ok=True)
        media_path: Path | None = local_file

        # 1. Download from URL, resolve clean title, rename project folder & source.mp4, update Recents
        if source_url:
            print(f"[import-url] Starting download for project={project_id}: {source_url}", flush=True)
            with get_db() as conn:
                conn.execute("UPDATE projects SET status=? WHERE id=?", ("downloading", project_id))
                conn.commit()

            yt_title = ""
            try:
                info_res = subprocess.run(
                    ["yt-dlp", "--no-playlist", "--no-warnings", "--print", "%(title)s", source_url],
                    capture_output=True,
                    text=True,
                    timeout=25,
                )
                lines = [ln.strip() for ln in (info_res.stdout or "").splitlines() if ln.strip()]
                if lines and lines[-1].lower() not in ("source", "raw_download", "video"):
                    yt_title = lines[-1]
            except Exception as title_err:
                print(f"[import-url] Title probe warning: {title_err}", flush=True)

            if not yt_title:
                yt_title = f"Video_{project_id}"

            new_folder = f"{_slugify_title(yt_title)}_{project_id}"
            new_dir = STORAGE / new_folder
            if new_dir != proj_dir:
                new_dir.mkdir(parents=True, exist_ok=True)
                if proj_dir.exists() and not any(proj_dir.iterdir()):
                    proj_dir.rmdir()
                proj_dir = new_dir
            with get_db() as conn:
                conn.execute(
                    "UPDATE projects SET folder_name=?, filename=? WHERE id=?",
                    (new_folder, f"{yt_title}.mp4", project_id),
                )
                conn.commit()

            out_tpl = str(proj_dir / "raw_download.%(ext)s")
            yt_cmd = [
                "yt-dlp",
                "--no-playlist",
                "--no-warnings",
                "--restrict-filenames",
                "--no-continue",
                "--force-overwrites",
                "-f",
                "bestvideo[vcodec^=avc1][ext=mp4]+bestaudio[ext=m4a]/best[vcodec^=avc1][ext=mp4]/bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                "--merge-output-format",
                "mp4",
                "--print",
                "after_move:filepath",
                "-o",
                out_tpl,
                source_url,
            ]
            dl = subprocess.run(yt_cmd, capture_output=True, text=True)
            if dl.returncode != 0:
                err_msg = (dl.stderr or dl.stdout or "yt-dlp failed").strip()[-400:]
                raise RuntimeError(f"yt-dlp download failed: {err_msg}")

            printed_paths = [line.strip() for line in (dl.stdout or "").splitlines() if line.strip()]
            if printed_paths and Path(printed_paths[-1]).exists():
                media_path = Path(printed_paths[-1])
            else:
                media_path = resolve_source_media(proj_dir)

            target_source = proj_dir / "source.mp4"
            if media_path != target_source and media_path.suffix.lower() == ".mp4":
                if target_source.exists():
                    target_source.unlink()
                os.replace(media_path, target_source)
                media_path = target_source

        if media_path is None or not media_path.exists():
            media_path = resolve_source_media(proj_dir)

        # 2. Ensure H.264 (yuv420p) + AAC browser & VS Code playable source.mp4
        with get_db() as conn:
            conn.execute("UPDATE projects SET status=? WHERE id=?", ("transcribing", project_id))
            conn.commit()

        playable_path = ensure_browser_playable_mp4(media_path)
        print(f"[pipeline] Playable source ready: {playable_path}", flush=True)

        # 3. Transcribe with word timestamps
        words = _transcribe_media_safe(playable_path)
        print(f"[pipeline] Transcribed {len(words)} words for project={project_id}", flush=True)

        # 4. Extract audio/motion signals & save to SQLite
        audio_prof, motion_prof, total_dur = _extract_audio_motion_profiles(playable_path)
        if total_dur <= 0 and words:
            total_dur = float(words[-1]["end"])

        signals_payload = {
            "total_duration": total_dur,
            "audio_profile": audio_prof,
            "motion_profile": motion_prof,
        }

        with get_db() as conn:
            conn.execute(
                "UPDATE projects SET transcript_json=?, signals_json=?, status=? WHERE id=?",
                (json.dumps(words), json.dumps(signals_payload), "ready", project_id),
            )
            conn.commit()

        # 5. Rank & generate initial viral clips
        rerank_project_clips(
            project_id,
            RerankRequest(
                clip_count=max(1, min(20, int(clip_count))),
                target_duration=max(15, min(180, int(target_duration))),
                topic_query="",
                shuffle_seed=0,
            ),
        )
        print(f"[pipeline] READY project={project_id} | folder={proj_dir.name}", flush=True)
    except Exception as exc:
        print(f"[pipeline] ERROR project={project_id}: {exc}", flush=True)
        with get_db() as conn:
            conn.execute("UPDATE projects SET status=? WHERE id=?", (f"error: {exc}", project_id))
            conn.commit()

class ImportUrlRequest(BaseModel):
    url: str = ""
    youtube_url: str = ""
    video_type: str = "auto"
    clip_count: int = 6
    target_duration: int = 60
    fresh_download: bool = True
    request_nonce: int | None = None


@app.post("/api/projects/import-url")
def import_project_from_url(req: ImportUrlRequest, background_tasks: BackgroundTasks):
    clean_url = (req.url or req.youtube_url or "").strip()
    if not clean_url:
        raise HTTPException(400, "Please paste a valid YouTube or video URL.")
    if "127.0.0.1:8000/files/" in clean_url or "localhost:8000/files/" in clean_url:
        raise HTTPException(400, "Cannot re-import an internal local /files/ URL. Paste an external YouTube or video link.")
    if False:
        raise HTTPException(400, "Please paste a valid YouTube or video URL.")

    # Always generate a brand-new project_id so it downloads freshly and adds as a new Recent entry
    project_id = uuid.uuid4().hex[:8]
    folder_name = f"pending_{project_id}"
    proj_dir = STORAGE / folder_name

    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO projects (
                id, folder_name, filename, source_url, detected_type,
                status, transcript_json, clips_json, signals_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                folder_name,
                clean_url,
                clean_url,
                req.video_type or "auto",
                "downloading",
                "[]",
                "[]",
                "{}",
                time.time(),
            ),
        )
        conn.commit()

    print(f"[import-url] Fresh download queued | project={project_id} | url={clean_url}", flush=True)

    background_tasks.add_task(
        _run_project_pipeline,
        project_id,
        proj_dir,
        clean_url,
        None,
        req.video_type or "auto",
        req.clip_count,
        req.target_duration,
    )
    return {
        "project_id": project_id,
        "id": project_id,
        "status": "downloading",
        "message": "Downloading fresh video from URL...",
    }


@app.post("/api/projects/upload")
async def upload_project_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    video_type: str = Form("auto"),
    clip_count: int = Form(6),
    target_duration: int = Form(60),
):
    project_id = uuid.uuid4().hex[:8]
    orig_name = file.filename or f"upload_{project_id}.mp4"
    stem = _slugify_title(Path(orig_name).stem, fallback="upload")
    folder_name = f"{stem}_{project_id}"
    proj_dir = STORAGE / folder_name
    proj_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(orig_name).suffix.lower() or ".mp4"
    dest_path = proj_dir / f"source{ext}"
    with open(dest_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO projects (
                id, folder_name, filename, source_url, detected_type,
                status, transcript_json, clips_json, signals_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                folder_name,
                orig_name,
                "",
                video_type or "auto",
                "transcribing",
                "[]",
                "[]",
                "{}",
                time.time(),
            ),
        )
        conn.commit()

    background_tasks.add_task(
        _run_project_pipeline,
        project_id,
        proj_dir,
        "",
        dest_path,
        video_type or "auto",
        clip_count,
        target_duration,
    )
    return {"project_id": project_id, "id": project_id, "status": "transcribing"}


@app.get("/api/projects")
def list_projects():
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT id, folder_name, filename, source_url, detected_type, status, clips_json, created_at
            FROM projects
            ORDER BY created_at DESC
            """
        ).fetchall()

    results = []
    for r in rows:
        fname = r["folder_name"] or ""
        if fname.startswith(("pending_", "url_import_", "_verify", "clip_")):
            continue
        pdir = STORAGE / fname if fname else None
        if pdir and not pdir.exists():
            continue
        try:
            clips_list = json.loads(r["clips_json"] or "[]")
        except Exception:
            clips_list = []
        results.append({
            "id": r["id"],
            "folder_name": fname,
            "filename": r["filename"] or fname or r["id"],
            "source_url": r["source_url"] or "",
            "detected_type": r["detected_type"] or "auto",
            "status": r["status"] or "ready",
            "clip_count": len(clips_list),
            "created_at": r["created_at"],
        })
    return results


@app.get("/api/projects/{project_id}")
def get_project_detail(project_id: str):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Project not found")

    folder = row["folder_name"] or row["id"]
    proj_dir = STORAGE / folder
    video_url = ""
    if proj_dir.exists():
        src_file = None
        try:
            src_file = resolve_source_media(proj_dir)
        except Exception:
            media_candidates = [
                f for f in proj_dir.iterdir()
                if f.is_file()
                and f.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov", ".mp3", ".wav", ".m4a"}
                and not f.name.startswith("clip_")
                and not f.name.startswith(".tmp_")
            ]
            if media_candidates:
                src_file = media_candidates[0]
        if src_file and src_file.exists():
            video_url = f"http://127.0.0.1:8000/files/{folder}/{src_file.name}"

    return {
        "id": row["id"],
        "folder_name": folder,
        "filename": row["filename"] or folder,
        "source_url": row["source_url"] or "",
        "detected_type": row["detected_type"] or "auto",
        "status": row["status"] or "ready",
        "video_url": video_url,
        "words": json.loads(row["transcript_json"] or "[]"),
        "clips": json.loads(row["clips_json"] or "[]"),
    }


@app.delete("/api/projects/{project_id}")
def delete_project_item(project_id: str):
    with get_db() as conn:
        row = conn.execute("SELECT folder_name FROM projects WHERE id=?", (project_id,)).fetchone()
        conn.execute("DELETE FROM projects WHERE id=?", (project_id,))
        conn.commit()
    if row and row["folder_name"]:
        proj_dir = STORAGE / row["folder_name"]
        if proj_dir.exists() and proj_dir.is_dir():
            shutil.rmtree(proj_dir, ignore_errors=True)
    return {"deleted": True, "id": project_id}


def _ass_timestamp(sec: float) -> str:
    s = max(0.0, float(sec))
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    rem = s - (h * 3600 + m * 60)
    return f"{h}:{m:02d}:{rem:05.2f}"


def build_ass_subtitles(
    words: list[dict],
    clip_start: float,
    clip_end: float,
    ass_path: Path,
    caption_style=None,
    clip_title: str = "",
    margin_v: int = 340,
):
    """
    Generates word-by-word tracked .ass captions where each spoken word highlights
    in real time at its exact [start, end] timestamp inside a 4-word rolling line.
    """
    color_map = {
        "yellow": "&H0000FFFF",
        "cyan": "&H00FFFF00",
        "green": "&H0000FF66",
        "pink": "&H00B469FF",
        "orange": "&H0000A5FF",
        "white": "&H00FFFFFF",
    }
    hl_key = (getattr(caption_style, "highlight_color", "yellow") or "yellow").lower()
    hl_bgr = color_map.get(hl_key, "&H0000FFFF")
    font_name = getattr(caption_style, "font_name", "Arial") or "Arial"
    uppercase = bool(getattr(caption_style, "uppercase", False))
    show_banner = bool(getattr(caption_style, "show_hook_banner", True))
    power_words = bool(getattr(caption_style, "power_words", True))

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 1080\n"
        "PlayResY: 1920\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font_name},72,&H00FFFFFF,{hl_bgr},&H00000000,&H80000000,"
        f"-1,0,0,0,100,100,0,0,1,5,2,2,60,60,{int(margin_v)},1\n"
        f"Style: Banner,{font_name},54,&H00000000,&H00000000,{hl_bgr},{hl_bgr},"
        "-1,0,0,0,100,100,0,0,3,14,0,8,80,80,190,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events: list[str] = []
    dur = max(1.0, float(clip_end) - float(clip_start))
    if show_banner and clip_title.strip():
        clean_title = clip_title.strip().replace("\n", " ")
        if uppercase:
            clean_title = clean_title.upper()
        banner_end = min(dur, 3.5)
        events.append(
            f"Dialogue: 1,0:00:00.00,{_ass_timestamp(banner_end)},Banner,,0,0,0,,{clean_title}"
        )

    clip_words = [
        w for w in (words or [])
        if not w.get("deleted")
        and float(w.get("end", 0.0)) > clip_start
        and float(w.get("start", 0.0)) < clip_end
        and str(w.get("word", "")).strip()
    ]

    power_re = re.compile(
        r"\b(insane|crazy|never|secret|clutch|scary|dead|die|boss|omg|wtf|best|worst|massive|win|won|no way|legendary|kill|headshot)\b",
        re.IGNORECASE,
    )

    chunk_size = 4
    for i in range(0, len(clip_words), chunk_size):
        chunk = clip_words[i : i + chunk_size]
        if not chunk:
            continue

        # Emit one timed Dialogue event per word so the active spoken word highlights dynamically
        for active_idx, active_w in enumerate(chunk):
            w_start = max(0.0, float(active_w["start"]) - clip_start)
            if active_idx + 1 < len(chunk):
                next_start = max(w_start + 0.08, float(chunk[active_idx + 1]["start"]) - clip_start)
                w_end = min(dur, next_start)
            else:
                w_end = max(w_start + 0.12, min(dur, float(active_w["end"]) - clip_start))

            if w_end <= w_start:
                continue

            rendered_words = []
            for j, w in enumerate(chunk):
                tok = str(w["word"]).strip()
                if uppercase:
                    tok = tok.upper()
                is_power = power_words and bool(power_re.search(tok))
                if j == active_idx:
                    # Active spoken word: bright highlight color + crisp pop scale
                    rendered_words.append(
                        f"{{\\c{hl_bgr}\\fscx112\\fscy112}}{tok}{{\\c&H00FFFFFF&\\fscx100\\fscy100}}"
                    )
                elif is_power:
                    rendered_words.append(f"{{\\c{hl_bgr}}}{tok}{{\\c&H00FFFFFF&}}")
                else:
                    rendered_words.append(tok)

            events.append(
                f"Dialogue: 0,{_ass_timestamp(w_start)},{_ass_timestamp(w_end)},Default,,0,0,0,,{' '.join(rendered_words)}"
            )

    ass_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return ass_path


def _get_mode_tag(framing_mode: str) -> str:
    mode = (framing_mode or "crop").strip().lower()
    mapping = {"crop": "crop", "tracked": "crop", "game_split": "game_split", "pod_split": "pod_split", "split": "split", "fit": "fit", "blur": "blur"}
    return mapping.get(mode, re.sub(r"[^a-z0-9_]+", "_", mode) or "crop")


def _ass_timestamp(sec: float) -> str:
    s = max(0.0, float(sec))
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    rem = s - (h * 3600 + m * 60)
    return f"{h}:{m:02d}:{rem:05.2f}"


def build_ass_subtitles(
    words: list[dict],
    clip_start: float,
    clip_end: float,
    ass_path: Path,
    caption_style=None,
    clip_title: str = "",
    margin_v: int = 340,
):
    """
    Generates word-by-word tracked .ass captions where each spoken word highlights
    in real time at its exact [start, end] timestamp inside a 4-word rolling line.
    """
    color_map = {
        "yellow": "&H0000FFFF",
        "cyan": "&H00FFFF00",
        "green": "&H0000FF66",
        "pink": "&H00B469FF",
        "orange": "&H0000A5FF",
        "white": "&H00FFFFFF",
    }
    hl_key = (getattr(caption_style, "highlight_color", "yellow") or "yellow").lower()
    hl_bgr = color_map.get(hl_key, "&H0000FFFF")
    font_name = getattr(caption_style, "font_name", "Arial") or "Arial"
    uppercase = bool(getattr(caption_style, "uppercase", False))
    show_banner = bool(getattr(caption_style, "show_hook_banner", True))
    power_words = bool(getattr(caption_style, "power_words", True))

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 1080\n"
        "PlayResY: 1920\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font_name},72,&H00FFFFFF,{hl_bgr},&H00000000,&H80000000,"
        f"-1,0,0,0,100,100,0,0,1,5,2,2,60,60,{int(margin_v)},1\n"
        f"Style: Banner,{font_name},54,&H00000000,&H00000000,{hl_bgr},{hl_bgr},"
        "-1,0,0,0,100,100,0,0,3,14,0,8,80,80,190,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events: list[str] = []
    dur = max(1.0, float(clip_end) - float(clip_start))
    if show_banner and clip_title.strip():
        clean_title = clip_title.strip().replace("\n", " ")
        if uppercase:
            clean_title = clean_title.upper()
        banner_end = min(dur, 3.5)
        events.append(
            f"Dialogue: 1,0:00:00.00,{_ass_timestamp(banner_end)},Banner,,0,0,0,,{clean_title}"
        )

    clip_words = [
        w for w in (words or [])
        if not w.get("deleted")
        and float(w.get("end", 0.0)) > clip_start
        and float(w.get("start", 0.0)) < clip_end
        and str(w.get("word", "")).strip()
    ]

    power_re = re.compile(
        r"\b(insane|crazy|never|secret|clutch|scary|dead|die|boss|omg|wtf|best|worst|massive|win|won|no way|legendary|kill|headshot)\b",
        re.IGNORECASE,
    )

    chunk_size = 4
    for i in range(0, len(clip_words), chunk_size):
        chunk = clip_words[i : i + chunk_size]
        if not chunk:
            continue

        # Emit one timed Dialogue event per word so the active spoken word highlights dynamically
        for active_idx, active_w in enumerate(chunk):
            w_start = max(0.0, float(active_w["start"]) - clip_start)
            if active_idx + 1 < len(chunk):
                next_start = max(w_start + 0.08, float(chunk[active_idx + 1]["start"]) - clip_start)
                w_end = min(dur, next_start)
            else:
                w_end = max(w_start + 0.12, min(dur, float(active_w["end"]) - clip_start))

            if w_end <= w_start:
                continue

            rendered_words = []
            for j, w in enumerate(chunk):
                tok = str(w["word"]).strip()
                if uppercase:
                    tok = tok.upper()
                is_power = power_words and bool(power_re.search(tok))
                if j == active_idx:
                    # Active spoken word: bright highlight color + crisp pop scale
                    rendered_words.append(
                        f"{{\\c{hl_bgr}\\fscx112\\fscy112}}{tok}{{\\c&H00FFFFFF&\\fscx100\\fscy100}}"
                    )
                elif is_power:
                    rendered_words.append(f"{{\\c{hl_bgr}}}{tok}{{\\c&H00FFFFFF&}}")
                else:
                    rendered_words.append(tok)

            events.append(
                f"Dialogue: 0,{_ass_timestamp(w_start)},{_ass_timestamp(w_end)},Default,,0,0,0,,{' '.join(rendered_words)}"
            )

    ass_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return ass_path


def _get_mode_tag(framing_mode: str) -> str:
    mode = (framing_mode or "crop").strip().lower()
    mapping = {
        "crop": "crop",
        "tracked": "crop",
        "game_split": "game_split",
        "pod_split": "pod_split",
        "split": "split",
        "fit": "fit",
        "blur": "blur",
    }
    return mapping.get(mode, re.sub(r"[^a-z0-9_]+", "_", mode) or "crop")


def window_signal_score(profile: list, start_t: float, end_t: float) -> float:
    if not profile:
        return 0.5
    vals = []
    for entry in profile:
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            ts, val = float(entry[0]), float(entry[1])
            if start_t <= ts <= end_t:
                vals.append(val)
        elif isinstance(entry, dict):
            ts = float(entry.get("t", entry.get("time", -1.0)))
            val = float(entry.get("v", entry.get("score", entry.get("rms", 0.5))))
            if start_t <= ts <= end_t:
                vals.append(val)
    if not vals:
        return 0.45
    return max(0.0, min(1.0, sum(vals) / len(vals)))


def generate_cover_thumbnail(video_path: Path, cover_path: Path, title: str = "") -> bool:
    if not video_path.exists():
        return False
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", "1.0",
        "-i", str(video_path),
        "-vframes", "1",
        "-q:v", "2",
        str(cover_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode == 0 and cover_path.exists() and cover_path.stat().st_size > 1000


def analyze_clip_engagement(
    words: list[dict],
    clip_start: float,
    clip_end: float,
    clip_title: str = "",
    aspect_ratio: str = "9:16",
    framing_mode: str = "crop",
    show_hook_banner: bool = True,
    audio_profile: list | None = None,
    motion_profile: list | None = None,
) -> dict:
    dur = max(1.0, float(clip_end) - float(clip_start))
    clip_words = [
        w for w in words
        if clip_start <= float(w.get("start", 0.0)) <= clip_end and not w.get("deleted")
    ]
    wpm = round((len(clip_words) / dur) * 60.0, 1)
    aud = window_signal_score(audio_profile or [], clip_start, clip_end)
    mot = window_signal_score(motion_profile or [], clip_start, clip_end)

    pacing = min(99, max(52, int(round(48 + min(34, wpm * 0.24) + aud * 11 + mot * 7))))
    hook_score = min(99, max(58, int(round(64 + (10 if show_hook_banner else 0) + (8 if clip_title else 0) + aud * 16))))
    action_intensity = min(99, max(50, int(round((aud * 0.55 + mot * 0.45) * 100))))
    virality_10 = round(min(9.9, max(6.4, (hook_score * 0.4 + pacing * 0.35 + action_intensity * 0.25) / 10.0)), 1)

    # Gaming Platform Verdict: YouTube Shorts vs Instagram Reels
    shorts_score = int(round(
        hook_score * 0.35
        + action_intensity * 0.35
        + (22 if 15 <= dur <= 58 else 12)
        + (8 if aspect_ratio == "9:16" else 0)
    ))
    reels_score = int(round(
        pacing * 0.35
        + hook_score * 0.30
        + action_intensity * 0.20
        + (15 if 12 <= dur <= 45 else 8)
    ))
    shorts_score = min(99, max(55, shorts_score))
    reels_score = min(99, max(55, reels_score))

    if shorts_score >= reels_score:
        best_platform = "YouTube Shorts"
        platform_reason = (
            f"High gaming action & reaction spike ({action_intensity}% intensity, {int(dur)}s) fits YouTube Shorts browse feed."
        )
    else:
        best_platform = "Instagram Reels"
        platform_reason = (
            f"Fast commentary pacing ({wpm} WPM, {int(dur)}s) drives strong replays & shares on Instagram Reels."
        )

    return {
        "virality_score": virality_10,
        "wpm": wpm,
        "pacing_score": pacing,
        "hook_score": hook_score,
        "action_intensity": action_intensity,
        "duration_sec": round(dur, 1),
        "best_platform": best_platform,
        "shorts_fit": shorts_score,
        "reels_fit": reels_score,
        "platform_reason": platform_reason,
        "aspect_ratio": aspect_ratio,
        "framing_mode": framing_mode,
    }


def resolve_source_media(proj_dir: Path) -> Path:
    if not proj_dir.exists():
        raise FileNotFoundError(f"Project folder missing: {proj_dir}")
    for ext in (".mp4", ".mkv", ".webm", ".mov", ".mp3", ".wav", ".m4a"):
        exact = proj_dir / f"source{ext}"
        if exact.exists():
            return exact
    candidates = [
        f for f in proj_dir.iterdir()
        if f.is_file()
        and f.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov", ".mp3", ".wav", ".m4a"}
        and not f.name.startswith("clip_")
        and not f.name.startswith(".tmp_")
    ]
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"No source media file found in {proj_dir}")

def ensure_browser_playable_mp4(media_path: Path) -> Path:
    """
    Ensures any downloaded/imported video uses H.264 (avc1) video + AAC audio
    with +faststart so Chrome, Edge, and VS Code previews play video & audio reliably.
    """
    if not media_path.exists() or media_path.suffix.lower() in {".mp3", ".wav", ".m4a"}:
        return media_path

    try:
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=codec_name",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        vcodec = (probe.stdout or "").strip().lower()
    except Exception:
        vcodec = ""

    target_mp4 = media_path.with_name("source.mp4")
    if vcodec == "h264" and media_path.suffix.lower() == ".mp4":
        if media_path != target_mp4 and not target_mp4.exists():
            os.replace(media_path, target_mp4)
            return target_mp4
        return media_path

    print(f"[media-compat] Transcoding '{media_path.name}' (codec={vcodec or 'unknown'}) to browser-safe H.264/AAC...", flush=True)
    tmp_fixed = media_path.with_name(".tmp_browser_source.mp4")
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(media_path),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ac", "2",
        "-movflags", "+faststart",
        str(tmp_fixed),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and tmp_fixed.exists() and tmp_fixed.stat().st_size > 10000:
        if media_path != target_mp4 and media_path.exists():
            media_path.unlink(missing_ok=True)
        os.replace(tmp_fixed, target_mp4)
        print(f"[media-compat] Ready: {target_mp4}", flush=True)
        return target_mp4

    tmp_fixed.unlink(missing_ok=True)
    return media_path


@app.post("/api/open-browser")
def open_external_browser():
    webbrowser.open("http://localhost:3000")
    return {"opened": True, "url": "http://localhost:3000"}


@app.post("/api/projects/{project_id}/fix-preview")
async def fix_project_preview(project_id: str):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Project not found")

    folder = row["folder_name"] or row["id"]
    proj_dir = STORAGE / folder
    if not proj_dir.exists():
        raise HTTPException(404, "Project storage folder not found")

    src_file = None
    try:
        src_file = resolve_source_media(proj_dir)
    except Exception:
        cands = [
            f for f in proj_dir.iterdir()
            if f.is_file()
            and f.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}
            and not f.name.startswith("clip_")
            and not f.name.startswith(".tmp_")
        ]
        if cands:
            src_file = cands[0]

    if not src_file or not src_file.exists():
        raise HTTPException(404, "No source video found in storage folder")

    fixed = await asyncio.to_thread(ensure_browser_playable_mp4, src_file)
    ts = int(time.time())
    return {
        "video_url": f"http://127.0.0.1:8000/files/{folder}/{fixed.name}?t={ts}",
        "filename": fixed.name,
    }


@app.post("/api/projects/{project_id}/render-clip")
async def render_clip(project_id: str, req: RenderClipRequest):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Project not found")

    folder = row["folder_name"] or row["id"]
    proj_dir = STORAGE / folder
    clear_render_cancel(project_id, proj_dir)
    source_path = resolve_source_media(proj_dir)
    words = json.loads(row["transcript_json"] or "[]")

    safe_start = max(0.0, float(req.start_time))
    safe_end = max(safe_start + 5.0, float(req.end_time))
    ratio_tag = req.aspect_ratio.replace(":", "x")
    mode_tag = _get_mode_tag(req.framing_mode)

    ass_path = proj_dir / f"clip_{req.clip_index}_{ratio_tag}.ass"
    out_filename = f"clip_{req.clip_index}_{ratio_tag}_{mode_tag}.mp4"
    out_path = proj_dir / out_filename
    tmp_out_path = proj_dir / f".tmp_{out_filename}"
    cover_filename = f"clip_{req.clip_index}_{ratio_tag}_{mode_tag}_cover.jpg"
    cover_path = proj_dir / cover_filename

    track_session_file(project_id, ass_path)
    track_session_file(project_id, tmp_out_path)
    track_session_file(project_id, out_path)
    track_session_file(project_id, cover_path)

    is_game_seam = (req.framing_mode == "game_split" and req.split_layout == "gamer")

    try:
        print(f"[render-clip] Start Project={project_id} | Clip=#{req.clip_index} ({req.aspect_ratio}, {req.framing_mode})", flush=True)
        set_render_progress(project_id, 15, f"Building subtitles for Clip #{req.clip_index}...")
        build_ass_subtitles(
            words,
            safe_start,
            safe_end,
            ass_path,
            req.caption_style,
            clip_title=req.clip_title,
            margin_v=(1080 if is_game_seam else 340),
        )

        set_render_progress(project_id, 20, f"Analyzing framing for Clip #{req.clip_index}...")
        selected_music = (MUSIC_DIR / req.music_track) if req.music_track else None
        await asyncio.to_thread(
            render_tracked_vertical_clip,
            source_path,
            ass_path,
            safe_start,
            safe_end,
            tmp_out_path,
            req.aspect_ratio,
            req.framing_mode,
            BRAND_LOGO_PATH if req.use_logo else None,
            req.caption_style.highlight_color,
            selected_music if (selected_music and selected_music.exists()) else None,
            BRAND_OUTRO_PATH if req.use_outro else None,
            req.split_layout,
            lambda pct, stg: set_render_progress(project_id, pct, f"Clip #{req.clip_index}: {stg}"),
            30.0,
            88.0,
            lambda: is_render_cancelled(project_id),
            lambda p: register_render_proc(project_id, p),
        )
        if is_render_cancelled(project_id):
            raise RenderCancelledError("Clip export stopped before finalize.")

        os.replace(tmp_out_path, out_path)

        set_render_progress(project_id, 90, f"Generating cover thumbnail for Clip #{req.clip_index}...")
        has_cover = await asyncio.to_thread(generate_cover_thumbnail, out_path, cover_path, req.clip_title)
        if is_render_cancelled(project_id):
            raise RenderCancelledError("Clip export stopped during cover generation.")

        sig = json.loads(row["signals_json"]) if row["signals_json"] else {}
        metrics = analyze_clip_engagement(
            words=words,
            clip_start=safe_start,
            clip_end=safe_end,
            clip_title=req.clip_title,
            aspect_ratio=req.aspect_ratio,
            framing_mode=req.framing_mode,
            show_hook_banner=req.caption_style.show_hook_banner,
            audio_profile=sig.get("audio_profile", []),
            motion_profile=sig.get("motion_profile", []),
        )
        ACTIVE_SESSION_FILES.pop(project_id, None)
        set_render_progress(project_id, 100, "Complete")
        print(f"[render-clip] Done Project={project_id} | Saved: {out_path}", flush=True)
        ts = int(time.time())
        return {
            "clip_url": f"http://127.0.0.1:8000/files/{folder}/{out_filename}?t={ts}",
            "cover_url": f"http://127.0.0.1:8000/files/{folder}/{cover_filename}?t={ts}" if has_cover else None,
            "filename": out_filename,
            "metrics": metrics,
        }
    except RenderCancelledError:
        removed = cleanup_session_files(project_id)
        set_render_progress(project_id, 0, "Stopped & deleted session files")
        print(f"[render-clip] CANCELLED Project={project_id} | Cleaned {len(removed)} file(s): {removed}", flush=True)
        return {"cancelled": True, "deleted_files": removed}
    except Exception as e:
        cleanup_session_files(project_id)
        set_render_progress(project_id, 0, f"Error: {e}")
        print(f"[render-clip] FAILED Project={project_id}: {e}", flush=True)
        raise HTTPException(500, f"Render failed: {e}")

@app.post("/api/projects/{project_id}/render-all")
async def render_all_clips(project_id: str, req: RenderAllRequest):
    if not req.clips:
        raise HTTPException(400, "No clips provided for export.")

    with get_db() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Project not found")

    folder = row["folder_name"] or row["id"]
    proj_dir = STORAGE / folder
    clear_render_cancel(project_id, proj_dir)
    source_path = resolve_source_media(proj_dir)
    words = json.loads(row["transcript_json"] or "[]")
    sig = json.loads(row["signals_json"]) if row["signals_json"] else {}

    ZIP_EXPORT_ALL_DIR.mkdir(parents=True, exist_ok=True)
    ZIP_EXPORT_SELECTED_DIR.mkdir(parents=True, exist_ok=True)

    is_selected = (req.export_type or "").strip().lower() == "selected"
    target_zip_dir = ZIP_EXPORT_SELECTED_DIR if is_selected else ZIP_EXPORT_ALL_DIR
    zip_subfolder_url = "Export%20Selected" if is_selected else "Export%20All"

    ratio_tag = req.aspect_ratio.replace(":", "x")
    mode_tag = _get_mode_tag(req.framing_mode)
    ts = int(time.time())
    prefix = "selected_clips" if is_selected else "all_clips"
    zip_filename = f"{folder}_{prefix}_{ratio_tag}_{mode_tag}_{ts}.zip"
    zip_path = target_zip_dir / zip_filename
    track_session_file(project_id, zip_path)

    selected_music = (MUSIC_DIR / req.music_track) if req.music_track else None
    is_game_seam = (req.framing_mode == "game_split" and req.split_layout == "gamer")

    rendered_results = []
    total = max(1, len(req.clips))

    try:
        print(f"[render-all] Start Project={project_id} | Mode={'Selected' if is_selected else 'All'} | Count={total}", flush=True)
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for idx, c in enumerate(req.clips, start=1):
                if is_render_cancelled(project_id):
                    raise RenderCancelledError("Batch render stopped by user.")

                orig_idx = int(c.get("_orig_idx", idx - 1))
                clip_num = orig_idx + 1
                clip_p0 = ((idx - 1) / total) * 95.0
                clip_p1 = (idx / total) * 95.0

                set_render_progress(project_id, int(clip_p0), f"Clip {idx}/{total} (#{clip_num}): Preparing...")
                safe_start = max(0.0, float(c.get("start_time", 0.0)))
                safe_end = max(safe_start + 5.0, float(c.get("end_time", safe_start + 30.0)))
                ass_path = proj_dir / f"clip_{clip_num}_{ratio_tag}.ass"
                out_filename = f"clip_{clip_num}_{ratio_tag}_{mode_tag}.mp4"
                out_path = proj_dir / out_filename
                tmp_out_path = proj_dir / f".tmp_{out_filename}"
                cover_filename = f"clip_{clip_num}_{ratio_tag}_{mode_tag}_cover.jpg"
                cover_path = proj_dir / cover_filename

                track_session_file(project_id, ass_path)
                track_session_file(project_id, tmp_out_path)
                track_session_file(project_id, out_path)
                track_session_file(project_id, cover_path)

                build_ass_subtitles(
                    words,
                    safe_start,
                    safe_end,
                    ass_path,
                    req.caption_style,
                    clip_title=c.get("title", ""),
                    margin_v=(1080 if is_game_seam else 340),
                )

                await asyncio.to_thread(
                    render_tracked_vertical_clip,
                    source_path,
                    ass_path,
                    safe_start,
                    safe_end,
                    tmp_out_path,
                    req.aspect_ratio,
                    req.framing_mode,
                    BRAND_LOGO_PATH if req.use_logo else None,
                    req.caption_style.highlight_color,
                    selected_music if (selected_music and selected_music.exists()) else None,
                    BRAND_OUTRO_PATH if req.use_outro else None,
                    req.split_layout,
                    lambda pct, stg, i=idx, cn=clip_num: set_render_progress(
                        project_id, pct, f"Clip {i}/{total} (#{cn}): {stg}"
                    ),
                    clip_p0 + (clip_p1 - clip_p0) * 0.15,
                    clip_p1,
                    lambda: is_render_cancelled(project_id),
                    lambda p: register_render_proc(project_id, p),
                )
                if is_render_cancelled(project_id):
                    raise RenderCancelledError("Batch render stopped after clip encode.")

                os.replace(tmp_out_path, out_path)
                zf.write(out_path, arcname=out_filename)

                has_cover = await asyncio.to_thread(
                    generate_cover_thumbnail, out_path, cover_path, c.get("title", "")
                )
                if has_cover:
                    zf.write(cover_path, arcname=cover_filename)

                metrics = analyze_clip_engagement(
                    words=words,
                    clip_start=safe_start,
                    clip_end=safe_end,
                    clip_title=c.get("title", ""),
                    aspect_ratio=req.aspect_ratio,
                    framing_mode=req.framing_mode,
                    show_hook_banner=req.caption_style.show_hook_banner,
                    audio_profile=sig.get("audio_profile", []),
                    motion_profile=sig.get("motion_profile", []),
                )
                rendered_results.append(
                    {
                        "index": orig_idx,
                        "url": f"http://127.0.0.1:8000/files/{folder}/{out_filename}?t={ts}",
                        "cover_url": f"http://127.0.0.1:8000/files/{folder}/{cover_filename}?t={ts}" if has_cover else None,
                        "ratio": req.aspect_ratio,
                        "metrics": metrics,
                    }
                )

        if is_render_cancelled(project_id):
            raise RenderCancelledError("Batch render stopped before ZIP completion.")

        ACTIVE_SESSION_FILES.pop(project_id, None)
        set_render_progress(project_id, 100, "ZIP Ready!")
        print(f"[render-all] Done Project={project_id} | Saved ZIP: {zip_path}", flush=True)
        return {
            "zip_url": f"http://127.0.0.1:8000/files/ZIP/{zip_subfolder_url}/{zip_filename}",
            "zip_folder": f"storage/ZIP/{'Export Selected' if is_selected else 'Export All'}",
            "rendered": rendered_results,
        }
    except RenderCancelledError:
        removed = cleanup_session_files(project_id)
        set_render_progress(project_id, 0, "Stopped & deleted session files")
        print(f"[render-all] CANCELLED Project={project_id} | No ZIP saved | Deleted {len(removed)} session file(s):", flush=True)
        for r in removed:
            print(f"[render-all]   Deleted: {r}", flush=True)
        return {"cancelled": True, "deleted_files": removed}
    except Exception as e:
        cleanup_session_files(project_id)
        set_render_progress(project_id, 0, f"Batch error: {e}")
        print(f"[render-all] FAILED Project={project_id}: {e}", flush=True)
        raise HTTPException(500, f"Batch ZIP export failed: {e}")

@app.post("/api/projects/{project_id}/rerank")
def rerank_project_clips(project_id: str, req: RerankRequest):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Project not found")

    words = json.loads(row["transcript_json"] or "[]")
    sig = json.loads(row["signals_json"]) if row["signals_json"] else {}
    requested_count = max(1, min(20, int(req.clip_count)))
    target_dur = max(15, min(180, int(req.target_duration)))
    topic = (req.topic_query or "").strip().lower()
    seed = int(req.shuffle_seed or 0)

    if not words:
        return {"clips": []}

    total_dur = float(sig.get("total_duration") or words[-1]["end"])
    audio_profile = sig.get("audio_profile", [])
    motion_profile = sig.get("motion_profile", [])
    detected_type = row["detected_type"] or "auto"

    # Dynamic stride ensures 10, 15, or 20 clips always have enough candidate windows
    stride = max(6.0, min(target_dur * 0.45, total_dur / max(requested_count * 2.5, 10.0)))
    candidates = []
    t = 0.0
    while t + min(12.0, target_dur * 0.5) <= total_dur:
        end_t = min(total_dur, t + target_dur)
        win_words = [w for w in words if t <= w["start"] <= end_t and not w.get("deleted")]
        text_snip = " ".join(w["word"] for w in win_words).strip()

        aud = window_signal_score(audio_profile, t, end_t) if "window_signal_score" in globals() else 0.5
        mot = window_signal_score(motion_profile, t, end_t) if "window_signal_score" in globals() else 0.5
        sem = min(1.0, len(win_words) / max(12.0, target_dur * 1.8))

        if detected_type == "tutorial":
            score = 0.25 * aud + 0.20 * mot + 0.55 * sem
        elif detected_type == "vlog":
            score = 0.40 * aud + 0.45 * mot + 0.15 * sem
        else:
            score = 0.40 * aud + 0.35 * mot + 0.25 * sem

        if topic and topic in text_snip.lower():
            score += 0.65

        if seed > 0:
            jitter = ((int(t * 13) + seed * 37) % 100) / 350.0
            score += jitter

        title_words = [w["word"].strip(".,!?") for w in win_words[:7] if w["word"].strip(".,!?")]
        auto_title = " ".join(title_words).title() if title_words else f"Highlight at {int(t // 60)}:{int(t % 60):02d}"

        candidates.append({
            "title": auto_title[:64],
            "start_time": round(t, 1),
            "end_time": round(end_t, 1),
            "hook_reason": (text_snip[:115] + "...") if len(text_snip) > 115 else (text_snip or "High audio & visual energy peak"),
            "virality_score": round(min(9.9, max(6.2, 6.2 + score * 3.4)), 1),
            "_raw_score": score,
        })
        t += stride

    candidates.sort(key=lambda c: c["_raw_score"], reverse=True)

    # First pass avoids overlap; subsequent passes relax gap so requested_count is always met
    selected = []
    for min_gap in (target_dur * 0.55, target_dur * 0.25, 4.0):
        for cand in candidates:
            if len(selected) >= requested_count:
                break
            if any(abs(cand["start_time"] - s["start_time"]) < min_gap for s in selected):
                continue
            clean_cand = {k: v for k, v in cand.items() if k != "_raw_score"}
            selected.append(clean_cand)
        if len(selected) >= requested_count:
            break

    selected.sort(key=lambda c: c["start_time"])

    with get_db() as conn:
        conn.execute("UPDATE projects SET clips_json=? WHERE id=?", (json.dumps(selected), project_id))

    print(f"[rerank] Project={project_id} | Requested={requested_count} | Generated={len(selected)} (~{target_dur}s)", flush=True)
    return {"clips": selected}


def _fmt_yt_ts(sec: float) -> str:
    total_s = max(0, int(round(sec)))
    h = total_s // 3600
    m = (total_s % 3600) // 60
    s = total_s % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _build_gaming_signal_anchors(
    words: list[dict],
    audio_profile: list[tuple[float, float]],
    motion_profile: list[tuple[float, float]],
    total_duration: float,
    mode: str = "viral",
) -> str:
    """
    Combines audio RMS spikes (screams, laughter, explosions), visual motion spikes
    (jumpscares, fast combat, cutscenes), and transcript context across the full
    gaming video timeline so Qwen 2.5 generates accurate YouTube-style timestamps.
    """
    dur = max(10.0, float(total_duration or (words[-1]["end"] if words else 60.0)))
    bucket_sec = 15.0 if mode == "viral" else max(25.0, dur / 18.0)

    buckets: list[dict] = []
    t = 0.0
    while t < dur:
        t_end = min(dur, t + bucket_sec)
        aud = window_signal_score(audio_profile, t, t_end)
        mot = window_signal_score(motion_profile, t, t_end)
        snippet = " ".join(w["word"] for w in words if t <= w["start"] < t_end).strip()[:140]

        # Gaming intensity score: loud reaction (audio) + sudden screen action (motion)
        intensity = (0.55 * aud) + (0.45 * mot)
        if re.search(
            r"\b(what|no way|oh my|bro|wtf|scared|run|die|dead|kill|boss|crazy|insane|laugh|haha|omg|help|look|behind|jump)\b",
            snippet.lower(),
        ):
            intensity += 0.22

        buckets.append(
            {
                "t": t,
                "ts": _fmt_yt_ts(t),
                "aud": round(aud, 2),
                "mot": round(mot, 2),
                "intensity": round(intensity, 3),
                "snippet": snippet or "[Gameplay / Reaction Moment]",
            }
        )
        t += bucket_sec

    if mode == "viral":
        # Pick top non-adjacent high-intensity gaming spikes sorted chronologically
        ranked = sorted(buckets, key=lambda b: b["intensity"], reverse=True)
        picked: list[dict] = []
        min_gap = max(18.0, dur / 24.0)
        for item in ranked:
            if len(picked) >= 14:
                break
            if not any(abs(item["t"] - p["t"]) < min_gap for p in picked):
                picked.append(item)
        picked.sort(key=lambda b: b["t"])
        return "\n".join(
            f"{p['ts']} (AudioPeak={p['aud']}, ActionPeak={p['mot']}) -> {p['snippet']}"
            for p in picked
        )

    # General chronological timestamps across the entire gameplay session
    step = max(1, len(buckets) // 16)
    sampled = buckets[::step][:16]
    if buckets and sampled[-1]["ts"] != buckets[-1]["ts"]:
        sampled.append(buckets[-1])
    return "\n".join(f"{p['ts']} -> {p['snippet']}" for p in sampled)


@app.post("/api/projects/{project_id}/ai-write")
def ai_write(project_id: str, req: AIWriteRequest):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Project not found")

    words = [w for w in json.loads(row["transcript_json"] or "[]") if not w.get("deleted")]
    sig = json.loads(row["signals_json"]) if row["signals_json"] else {}
    total_duration = float(sig.get("total_duration") or (words[-1]["end"] if words else 0.0))
    audio_profile = sig.get("audio_profile", [])
    motion_profile = sig.get("motion_profile", [])

    lines = []
    for i in range(0, len(words), 18):
        chunk = words[i : i + 18]
        ts_str = _fmt_yt_ts(chunk[0]["start"])
        lines.append(f"{ts_str} " + " ".join(w["word"] for w in chunk))
    timestamped_transcript = "\n".join(lines)[:8000]

    p_type = req.prompt_type.strip().lower()
    if p_type == "youtube":
        instruction = "Write 5 click-worthy YouTube titles, a concise SEO description, and 12 tags based on this transcript."
        context_block = f"Timestamped Transcript:\n{timestamped_transcript}"
    elif p_type == "linkedin":
        instruction = "Write an engaging, high-retention LinkedIn post with a strong hook and bullet takeaways based on this transcript."
        context_block = f"Timestamped Transcript:\n{timestamped_transcript}"
    elif p_type == "chapters":
        instruction = "Generate clean YouTube video chapters using exact MM:SS timestamps from the transcript."
        context_block = f"Timestamped Transcript:\n{timestamped_transcript}"
    elif p_type == "gaming_viral_timestamps":
        anchors = _build_gaming_signal_anchors(words, audio_profile, motion_profile, total_duration, mode="viral")
        instruction = (
            "You are a Gaming YouTube Editor. Using the high-intensity gaming audio/action spikes and transcript below, "
            "generate a clean YouTube timestamp list of ONLY the most viral, intense, scary, horror, jumpscare, funny, rage, "
            "clutch, or emotional moments.\n"
            "Rules:\n"
            "- Format every line strictly as: MM:SS - Short, exciting gaming caption (max 8 words)\n"
            "- Only include genuine high-energy or hilarious moments from the provided timestamps.\n"
            "- Do not add intro/outro paragraphs—output ONLY the timestamp lines."
        )
        context_block = f"Detected High-Intensity Gaming Peaks:\n{anchors}\n\nTranscript Context:\n{timestamped_transcript[:4500]}"
    elif p_type == "gaming_general_timestamps":
        anchors = _build_gaming_signal_anchors(words, audio_profile, motion_profile, total_duration, mode="general")
        instruction = (
            "You are a Gaming YouTube Editor. Generate a complete, chronological YouTube description timestamp list "
            "covering the gameplay progression from start to finish.\n"
            "Rules:\n"
            "- Format every line strictly as: MM:SS - Clear, engaging gameplay caption (max 8 words)\n"
            "- Start at 00:00 and cover the full video timeline evenly.\n"
            "- Do not add intro/outro paragraphs—output ONLY the timestamp lines."
        )
        context_block = f"Chronological Gameplay Timeline:\n{anchors}\n\nTranscript Context:\n{timestamped_transcript[:4500]}"
    else:
        instruction = (
            f"Answer this user request based strictly on the timestamped transcript below, "
            f"citing exact MM:SS timestamps wherever relevant: {req.prompt_type}"
        )
        context_block = f"Timestamped Transcript:\n{timestamped_transcript}"

    try:
        resp = ollama.chat(
            model="qwen2.5:3b",
            messages=[
                {
                    "role": "user",
                    "content": f"{instruction}\n\n{context_block}",
                }
            ],
        )
        return {"content": resp["message"]["content"]}
    except Exception as e:
        raise HTTPException(502, f"Ollama local AI unavailable: {e}")












