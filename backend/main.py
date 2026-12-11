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

def _calc_blur_fg_dims(out_w: int, out_h: int, blur_fg_pct: int = 45) -> tuple[int, int]:
    pct = max(30, min(65, int(blur_fg_pct or 45)))
    fg_h = int(round(out_h * (pct / 100.0)))
    fg_h = fg_h - (fg_h % 2)
    fg_w = int(round(fg_h * (16.0 / 9.0)))
    fg_w = max(out_w, fg_w - (fg_w % 2))
    return fg_w, fg_h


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
    blur_fg_pct: int = 45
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
    blur_fg_pct: int = 45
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
    Extracts real per-second audio RMS energy and visual scene-motion profiles
    directly from video_path via FFmpeg so every clip window reflects its actual
    action peaks, vocal reactions, and quiet stretches.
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

    # 1. Per-second audio RMS energy using astats + ametadata (fast downsampled mono 8kHz)
    try:
        ap = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-nostats", "-i", str(video_path),
                "-vn", "-ac", "1", "-ar", "8000",
                "-af", "asetnsamples=n=8000:p=0,astats=metadata=1:reset=1,ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-",
                "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        cur_t = 0.0
        raw_db: list[tuple[float, float]] = []
        for line in (ap.stdout or "").splitlines():
            line = line.strip()
            if line.startswith("frame:") and "pts_time:" in line:
                try:
                    cur_t = float(line.split("pts_time:")[1].split()[0])
                except Exception:
                    pass
            elif "lavfi.astats.Overall.RMS_level=" in line:
                val_str = line.split("=", 1)[1].strip()
                if val_str not in ("-inf", "inf", "nan"):
                    try:
                        raw_db.append((cur_t, float(val_str)))
                    except Exception:
                        pass

        if raw_db:
            # Adaptive min/max normalization per video so quiet streams & loud streams both show true peaks
            dbs = [v for _, v in raw_db]
            lo_db = max(-60.0, min(dbs))
            hi_db = min(-3.0, max(dbs))
            span = max(8.0, hi_db - lo_db)
            for t_sec, db in raw_db:
                norm = max(0.08, min(1.0, (db - lo_db) / span))
                audio_profile.append([round(t_sec, 1), round(norm, 3)])
    except Exception as e:
        print(f"[signals] audio RMS extraction warning: {e}", flush=True)

    # 2. Per-second visual action / scene change energy via tblend frame difference
    try:
        mp = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-nostats", "-i", str(video_path),
                "-an", "-vf", "fps=1,scale=160:90,format=gray,tblend=all_mode=difference,signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-",
                "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        cur_t = 0.0
        raw_y: list[tuple[float, float]] = []
        for line in (mp.stdout or "").splitlines():
            line = line.strip()
            if line.startswith("frame:") and "pts_time:" in line:
                try:
                    cur_t = float(line.split("pts_time:")[1].split()[0])
                except Exception:
                    pass
            elif "lavfi.signalstats.YAVG=" in line:
                try:
                    raw_y.append((cur_t, float(line.split("=", 1)[1].strip())))
                except Exception:
                    pass

        if raw_y:
            ys = [v for _, v in raw_y]
            lo_y = min(ys)
            hi_y = max(ys)
            span_y = max(4.0, hi_y - lo_y)
            for t_sec, yval in raw_y:
                norm_m = max(0.08, min(1.0, (yval - lo_y) / span_y))
                motion_profile.append([round(t_sec, 1), round(norm_m, 3)])
    except Exception as e:
        print(f"[signals] visual motion extraction warning: {e}", flush=True)

    if dur > 0 and not audio_profile:
        step = max(1.0, dur / 240.0)
        t = 0.0
        while t < dur:
            audio_profile.append([round(t, 1), 0.50])
            t += step

    if dur > 0 and not motion_profile:
        step = max(1.0, dur / 240.0)
        t = 0.0
        while t < dur:
            motion_profile.append([round(t, 1), 0.50])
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


IMPORT_PROGRESS: dict[str, dict] = {}


def _set_import_progress(project_id: str, pct: int, stage: str, detail: str = "") -> None:
    IMPORT_PROGRESS[project_id] = {
        "progress_pct": max(0, min(100, int(pct))),
        "progress_stage": stage,
        "progress_detail": detail,
    }


import threading
import time


def _run_stage_with_heartbeat(
    project_id: str,
    start_pct: int,
    end_pct: int,
    stage: str,
    detail: str,
    fn,
    *args,
    **kwargs,
):
    """Runs a long stage (transcribe/FFmpeg/scoring) while smoothly advancing progress_pct."""
    stop_evt = threading.Event()
    t0 = time.time()

    def _ticker():
        cur = start_pct
        while not stop_evt.wait(1.5):
            if cur < end_pct - 1:
                cur += 1
            elapsed = int(time.time() - t0)
            _set_import_progress(project_id, cur, stage, f"{detail} ({elapsed}s)")

    _set_import_progress(project_id, start_pct, stage, detail)
    th = threading.Thread(target=_ticker, daemon=True)
    th.start()
    try:
        res = fn(*args, **kwargs)
        _set_import_progress(project_id, end_pct, stage, f"{detail} ? Done")
        return res
    finally:
        stop_evt.set()
        th.join(timeout=0.5)


def _run_ytdlp_streaming(
    base_args: list[str],
    source_url: str,
    project_id: str,
) -> tuple[int, list[str], str]:
    """
    Runs yt-dlp with live --newline progress streaming into IMPORT_PROGRESS[project_id]
    and falls back cleanly across clients/cookies without hanging.
    """
    attempts: list[tuple[str, list[str]]] = []
    cookies_file = Path(__file__).resolve().parent / "cookies.txt"
    if cookies_file.exists():
        attempts.append(("cookies.txt", ["--cookies", str(cookies_file)]))

    attempts.extend([
        ("default", []),
        ("android/web", ["--extractor-args", "youtube:player_client=android,web"]),
        ("tv_embedded", ["--extractor-args", "youtube:player_client=tv_embedded,web"]),
        ("ios", ["--extractor-args", "youtube:player_client=ios,web"]),
    ])

    last_code = 1
    last_lines: list[str] = []
    last_err = ""

    pct_re = re.compile(r"\[download\]\s+(\d+(?:\.\d+)?)%(?:.*?at\s+(\S+))?(?:.*?ETA\s+(\S+))?")

    for label, extra in attempts:
        _set_import_progress(project_id, 5, "Connecting to source", f"Trying {label} stream...")
        cmd = [
            "yt-dlp",
            "--newline",
            "--progress",
            "--socket-timeout",
            "15",
            "--retries",
            "2",
            *extra,
            *base_args,
            source_url,
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        out_lines: list[str] = []
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            out_lines.append(line)
            m = pct_re.search(line)
            if m:
                raw_pct = float(m.group(1))
                spd = m.group(2) or ""
                eta = m.group(3) or ""
                # Map download 0..100% -> overall pipeline 8..65%
                mapped = 8 + int(raw_pct * 0.57)
                detail = f"{raw_pct:.1f}%"
                if spd:
                    detail += f" ? {spd}"
                if eta and eta != "Unknown":
                    detail += f" ? ETA {eta}"
                _set_import_progress(project_id, mapped, "Downloading video", detail)
            elif line.startswith("[Merger]") or line.startswith("[ExtractAudio]"):
                _set_import_progress(project_id, 66, "Merging video & audio", "Finalizing MP4 container...")

        proc.wait()
        last_code = proc.returncode or 0
        last_lines = out_lines
        last_err = "\n".join(out_lines[-12:])

        if last_code == 0:
            _set_import_progress(project_id, 68, "Download complete", "Preparing video stream...")
            return 0, out_lines, ""

        low_err = last_err.lower()
        retryable = any(
            k in low_err
            for k in (
                "not a bot",
                "sign in",
                "requested format is not available",
                "only images are available",
                "http error 403",
                "timed out",
            )
        )
        if not retryable:
            break

    return last_code, last_lines, last_err


def _format_pipeline_error(raw_err: str) -> str:
    """Translates raw yt-dlp / FFmpeg stderr into a clear, actionable user message."""
    msg = (raw_err or "").strip()
    low = msg.lower()
    if "not a bot" in low or "sign in to confirm" in low or "cookies" in low:
        return (
            "YouTube blocked this download with a bot-verification check. "
            "Export your YouTube cookies to backend/cookies.txt (using 'Get cookies.txt LOCALLY') or upload the MP4 file directly."
        )
    if "private video" in low or "members-only" in low or "join this channel" in low:
        return "This video is private or members-only and cannot be downloaded without account cookies."
    if "video unavailable" in low or "has been removed" in low or "copyright" in low:
        return "This video is unavailable, deleted, or blocked in your region."
    if "requested format is not available" in low:
        return "YouTube did not offer a matching stream format for this link. Try updating yt-dlp or using another video URL."
    if "unsupported url" in low or "is not a valid url" in low:
        return "Invalid or unsupported link. Please paste a direct YouTube or video URL."
    if "timed out" in low or "connection" in low or "temporary failure in name resolution" in low:
        return "Network timeout while downloading the video. Check your internet connection and try again."
    if "no space left" in low or "errno 28" in low:
        return "Not enough free disk space on your drive to download and process this video."
    if "ffmpeg" in low or "moov atom" in low or "invalid data found" in low:
        return "The downloaded media file was corrupted or incomplete during video conversion. Please try importing again."
    clean_tail = msg.splitlines()[-1] if msg else "Unknown processing error"
    return f"Import failed: {clean_tail[:220]}"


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
        _set_import_progress(project_id, 2, "Starting import", "Initializing workspace...")

        # 1. Single-pass download + title resolution with live percentage progress
        if source_url:
            print(f"[import-url] Starting download for project={project_id}: {source_url}", flush=True)
            with get_db() as conn:
                conn.execute("UPDATE projects SET status=? WHERE id=?", ("downloading", project_id))
                conn.commit()

            out_tpl = str(proj_dir / "raw_download.%(ext)s")
            yt_base_args = [
                "--no-playlist",
                "--no-warnings",
                "--restrict-filenames",
                "--no-continue",
                "--force-overwrites",
                "-f",
                "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b",
                "--merge-output-format",
                "mp4",
                "--print",
                "before_dl:TITLE::%(title)s",
                "--print",
                "after_move:FILEPATH::%(filepath)s",
                "-o",
                out_tpl,
            ]
            rc, out_lines, err_tail = _run_ytdlp_streaming(yt_base_args, source_url, project_id)
            if rc != 0:
                raise RuntimeError(f"yt-dlp download failed: {err_tail[-400:]}")

            yt_title = ""
            printed_filepath = ""
            for ln in out_lines:
                if ln.startswith("TITLE::"):
                    cand = ln.split("TITLE::", 1)[1].strip()
                    if cand and cand.lower() not in ("source", "raw_download", "video"):
                        yt_title = cand
                elif ln.startswith("FILEPATH::"):
                    printed_filepath = ln.split("FILEPATH::", 1)[1].strip()

            if not yt_title:
                yt_title = f"Video_{project_id}"

            if printed_filepath and Path(printed_filepath).exists():
                media_path = Path(printed_filepath)
            else:
                media_path = resolve_source_media(proj_dir)

            # Rename pending folder to clean <Title>_<id> folder right beside existing Recents
            new_folder = f"{_slugify_title(yt_title)}_{project_id}"
            new_dir = STORAGE / new_folder
            if new_dir != proj_dir:
                new_dir.mkdir(parents=True, exist_ok=True)
                for f_item in list(proj_dir.iterdir()):
                    dest_item = new_dir / f_item.name
                    if dest_item.exists():
                        dest_item.unlink()
                    os.replace(f_item, dest_item)
                if proj_dir.exists() and not any(proj_dir.iterdir()):
                    proj_dir.rmdir()
                media_path = new_dir / media_path.name
                proj_dir = new_dir

            if media_path.name.startswith("raw_download"):
                target_raw = proj_dir / f"source{media_path.suffix.lower()}"
                if target_raw != media_path:
                    if target_raw.exists():
                        target_raw.unlink()
                    os.replace(media_path, target_raw)
                    media_path = target_raw

            with get_db() as conn:
                conn.execute(
                    "UPDATE projects SET folder_name=?, filename=? WHERE id=?",
                    (new_folder, f"{yt_title}.mp4", project_id),
                )
                conn.commit()

        if media_path is None or not media_path.exists():
            media_path = resolve_source_media(proj_dir)

        # 2. Ensure H.264 + AAC playable source.mp4 (70% -> 78%)
        with get_db() as conn:
            conn.execute("UPDATE projects SET status=? WHERE id=?", ("optimizing", project_id))
            conn.commit()

        playable_path = _run_stage_with_heartbeat(
            project_id,
            70,
            78,
            "Optimizing video",
            "Preparing H.264 / AAC playback",
            ensure_browser_playable_mp4,
            media_path,
        )
        if media_path != playable_path and media_path.exists():
            try:
                media_path.unlink()
            except Exception:
                pass
        print(f"[pipeline] Playable source ready: {playable_path}", flush=True)

        # 3. Transcribe speech & build word-level captions (78% -> 88%)
        with get_db() as conn:
            conn.execute("UPDATE projects SET status=? WHERE id=?", ("transcribing", project_id))
            conn.commit()

        words = _run_stage_with_heartbeat(
            project_id,
            78,
            88,
            "Transcribing & building captions",
            "Generating word-level timestamps",
            _transcribe_media_safe,
            playable_path,
        )
        print(f"[pipeline] Transcribed {len(words)} words for project={project_id}", flush=True)

        # 4. Extract audio/motion signals & save transcript (88% -> 94%)
        with get_db() as conn:
            conn.execute("UPDATE projects SET status=? WHERE id=?", ("analyzing", project_id))
            conn.commit()

        audio_prof, motion_prof, total_dur = _run_stage_with_heartbeat(
            project_id,
            88,
            94,
            "Scanning audio & scene motion",
            "Detecting peaks, hooks & reactions",
            _extract_audio_motion_profiles,
            playable_path,
        )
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
                (json.dumps(words), json.dumps(signals_payload), "scoring", project_id),
            )
            conn.commit()

        # 5. Rank clips, sync captions & score YT Shorts vs IG Reels (94% -> 99%)
        _run_stage_with_heartbeat(
            project_id,
            94,
            99,
            "Generating clips & scoring virality",
            "Ranking YT Shorts & IG Reels fit",
            rerank_project_clips,
            project_id,
            RerankRequest(
                clip_count=max(1, min(20, int(clip_count))),
                target_duration=max(15, min(180, int(target_duration))),
                topic_query="",
                shuffle_seed=0,
            ),
        )

        with get_db() as conn:
            conn.execute("UPDATE projects SET status=? WHERE id=?", ("ready", project_id))
            conn.commit()

        _set_import_progress(project_id, 100, "Complete", "All clips & captions ready!")
        print(f"[pipeline] READY project={project_id} | folder={proj_dir.name}", flush=True)
    except Exception as exc:
        friendly = _format_pipeline_error(str(exc))
        IMPORT_PROGRESS.pop(project_id, None)
        print(f"[pipeline] ERROR project={project_id}: {exc}", flush=True)
        with get_db() as conn:
            conn.execute("UPDATE projects SET status=? WHERE id=?", (f"error: {friendly}", project_id))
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
        **IMPORT_PROGRESS.get(project_id, {"progress_pct": 100 if row["status"] == "ready" else 0, "progress_stage": row["status"], "progress_detail": ""}),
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


def _window_vals(profile: list | None, t0: float, t1: float) -> list[float]:
    vals: list[float] = []
    for item in (profile or []):
        try:
            if isinstance(item, dict):
                t = float(item.get("t", item.get("time", 0.0)))
                v = float(item.get("v", item.get("val", item.get("score", 0.0))))
            else:
                t = float(item[0])
                v = float(item[1])
            if t0 <= t <= t1:
                vals.append(v)
        except Exception:
            continue
    return vals


def analyze_clip_engagement(
    words: list[dict],
    clip_start: float,
    clip_end: float,
    clip_title: str = "",
    aspect_ratio: str = "9:16",
    framing_mode: str = "crop", blur_fg_pct: int = 45,
    show_hook_banner: bool = True,
    audio_profile: list | None = None,
    motion_profile: list | None = None,
) -> dict:
    """
    Balanced, unbiased multi-factor Virality & Platform Fit engine:
      - YouTube Shorts: 2.5s visual/audio hook + late climax surge + high action peak
      - Instagram Reels: commentary WPM rhythm + vocal expression variance + shareable/funny/story flow
    Both formulas operate on an equal 45-98 scale with zero duration or baseline bias.
    """
    dur = max(1.0, float(clip_end) - float(clip_start))
    clip_words = [
        w for w in (words or [])
        if float(w.get("end", 0.0)) > clip_start
        and float(w.get("start", 0.0)) < clip_end
        and not w.get("deleted")
        and str(w.get("word", "")).strip()
    ]

    # 1. Speech pacing, continuity & dead-air gaps
    wpm = round((len(clip_words) / dur) * 60.0, 1)
    max_silence = 0.0
    total_speech_sec = 0.0
    first_word_delay = dur
    if clip_words:
        first_word_delay = max(0.0, float(clip_words[0]["start"]) - clip_start)
        prev_end = float(clip_words[0]["end"])
        for w in clip_words:
            ws = max(clip_start, float(w["start"]))
            we = min(clip_end, float(w["end"]))
            if we > ws:
                total_speech_sec += (we - ws)
        for w in clip_words[1:]:
            gap = max(0.0, float(w["start"]) - prev_end)
            if gap > max_silence:
                max_silence = gap
            prev_end = max(prev_end, float(w["end"]))

    speech_density = min(1.0, total_speech_sec / dur)
    dead_air_penalty = min(14.0, max(0.0, max_silence - 3.0) * 3.0)

    # 2. Audio & Visual Motion signals inside THIS clip window
    aud_vals = _window_vals(audio_profile, clip_start, clip_end)
    mot_vals = _window_vals(motion_profile, clip_start, clip_end)

    avg_aud = (sum(aud_vals) / len(aud_vals)) if aud_vals else 0.52
    peak_aud = max(aud_vals) if aud_vals else avg_aud
    avg_mot = (sum(mot_vals) / len(mot_vals)) if mot_vals else 0.50
    peak_mot = max(mot_vals) if mot_vals else avg_mot

    # Vocal expressiveness (std-dev of audio energy: laughs, surprise, tone shifts)
    if len(aud_vals) >= 2:
        aud_var = (sum((v - avg_aud) ** 2 for v in aud_vals) / len(aud_vals)) ** 0.5
    else:
        aud_var = 0.12
    expressiveness = min(1.0, aud_var / 0.24)

    # 3. Opening Hook Window (first 2.5 seconds)
    hook_end = min(clip_end, clip_start + 2.5)
    hook_aud_vals = _window_vals(audio_profile, clip_start, hook_end)
    hook_mot_vals = _window_vals(motion_profile, clip_start, hook_end)
    hook_aud = (sum(hook_aud_vals) / len(hook_aud_vals)) if hook_aud_vals else avg_aud
    hook_mot = (sum(hook_mot_vals) / len(hook_mot_vals)) if hook_mot_vals else avg_mot
    hook_words = [w for w in clip_words if float(w["start"]) <= hook_end]

    speech_start_pts = 14.0 if first_word_delay <= 1.2 else (8.0 if first_word_delay <= 2.5 else 2.0)
    hook_score = int(round(
        42.0
        + speech_start_pts
        + min(14.0, len(hook_words) * 2.4)
        + hook_aud * 16.0
        + hook_mot * 14.0
        + (4.0 if show_hook_banner else 0.0)
    ))
    hook_score = min(98, max(45, hook_score))

    # 4. Ending Climax Surge (last 25% of clip -> key YT Shorts retention & rewatch signal)
    climax_start = max(clip_start, clip_end - min(6.0, dur * 0.25))
    clim_aud_vals = _window_vals(audio_profile, climax_start, clip_end)
    clim_mot_vals = _window_vals(motion_profile, climax_start, clip_end)
    clim_aud = (sum(clim_aud_vals) / len(clim_aud_vals)) if clim_aud_vals else avg_aud
    clim_mot = (sum(clim_mot_vals) / len(clim_mot_vals)) if clim_mot_vals else avg_mot
    climax_ratio = (clim_aud * 0.5 + clim_mot * 0.5) / max(0.15, (avg_aud * 0.5 + avg_mot * 0.5))
    climax_score = min(98, max(45, int(round(52.0 + (climax_ratio - 0.85) * 65.0 + clim_mot * 18.0))))

    # 5. Transcript Viral Triggers (Intense/Action vs Funny/Relatable/Story)
    intense_re = re.compile(
        r"\b(clutch|insane|boss|dead|die|kill|headshot|snipe|legendary|unbelievable|impossible|massive|win|won|defeat|one hp|no way|watch out|run|fight|attack|destroy|hulk|power|level|monster)\b",
        re.IGNORECASE,
    )
    funny_re = re.compile(
        r"\b(haha|lol|lmao|bro|dude|wtf|omg|bruh|hilarious|funny|prank|fail|troll|wait what|seriously|crazy|weird|what the|why|look|guy|man|actually|secret|never|story|remember)\b",
        re.IGNORECASE,
    )

    intense_hits = sum(1 for w in clip_words if intense_re.search(str(w.get("word", ""))))
    funny_hits = sum(1 for w in clip_words if funny_re.search(str(w.get("word", ""))))

    # 6. Action Intensity vs Commentary Pacing
    action_intensity = int(round(
        (peak_aud * 0.32 + avg_aud * 0.20 + peak_mot * 0.28 + avg_mot * 0.20) * 100.0
    ))
    action_intensity = min(98, max(42, action_intensity))

    pacing_score = int(round(
        44.0
        + min(26.0, wpm * 0.19)
        + speech_density * 16.0
        + expressiveness * 14.0
        - dead_air_penalty
    ))
    pacing_score = min(98, max(44, pacing_score))

    # 7. Equal-Scale Platform Scoring (Zero Artificial Bias)
    # YouTube Shorts: rewards visual/audio action intensity, opening hook & late climax payoff
    yt_action_edge = min(10.0, intense_hits * 2.2) + (4.0 if dur >= 38 else 0.0)
    shorts_fit = int(round(
        hook_score * 0.34
        + action_intensity * 0.34
        + climax_score * 0.22
        + yt_action_edge
        - dead_air_penalty * 0.35
    ))
    shorts_fit = min(98, max(45, shorts_fit))

    # Instagram Reels: rewards vocal expressiveness, fast commentary rhythm, relatable/funny words & loop flow
    ig_social_edge = min(10.0, funny_hits * 2.2) + (5.0 if dur <= 48 else 2.0) + (expressiveness * 8.0)
    reels_fit = int(round(
        pacing_score * 0.36
        + hook_score * 0.28
        + (expressiveness * 100.0) * 0.24
        + ig_social_edge
        - dead_air_penalty * 0.30
    ))
    reels_fit = min(98, max(45, reels_fit))

    # Tag the dominant moment style
    if shorts_fit >= reels_fit and (intense_hits >= 2 or peak_mot >= 0.72):
        moment_tag = "Intense / Action Peak"
    elif reels_fit > shorts_fit and (funny_hits >= 2 or expressiveness >= 0.55):
        moment_tag = "Funny / Expressive Reaction"
    elif reels_fit > shorts_fit:
        moment_tag = "Fast Commentary / Loop"
    else:
        moment_tag = "High-Retention Highlight"

    top_platform_score = max(shorts_fit, reels_fit)
    raw_10 = (top_platform_score * 0.62 + action_intensity * 0.19 + pacing_score * 0.19) / 10.0
    virality_10 = round(min(9.8, max(5.0, raw_10)), 1)

    if shorts_fit >= reels_fit:
        best_platform = "YouTube Shorts"
        platform_reason = (
            f"{moment_tag}: {hook_score}% 2.5s hook & {action_intensity}% action/climax surge ({int(dur)}s) fit YT Shorts watch-time."
        )
    else:
        best_platform = "Instagram Reels"
        platform_reason = (
            f"{moment_tag}: {wpm} WPM commentary & expressive reaction ({int(dur)}s) drive IG Reels replays & DM sends."
        )

    return {
        "virality_score": virality_10,
        "moment_tag": moment_tag,
        "wpm": wpm,
        "pacing_score": pacing_score,
        "hook_score": hook_score,
        "action_intensity": action_intensity,
        "duration_sec": round(dur, 1),
        "best_platform": best_platform,
        "shorts_fit": shorts_fit,
        "reels_fit": reels_fit,
        "platform_reason": platform_reason,
        "aspect_ratio": aspect_ratio,
        "framing_mode": framing_mode,
    }

def _enrich_clips_with_virality(
    raw_clips: list[dict],
    words: list[dict],
    audio_prof: list,
    motion_prof: list,
) -> list[dict]:
    enriched: list[dict] = []
    for c in (raw_clips or []):
        item = dict(c)
        s = float(item.get("start", item.get("start_time", item.get("start_sec", 0.0))))
        e = float(item.get("end", item.get("end_time", item.get("end_sec", s + 30.0))))
        t = str(item.get("title", "Highlight Clip"))
        m = analyze_clip_engagement(
            words,
            s,
            e,
            clip_title=t,
            audio_profile=audio_prof,
            motion_profile=motion_prof,
        )
        item["start"] = round(s, 2)
        item["end"] = round(e, 2)
        item["virality_score"] = m["virality_score"]
        item["moment_tag"] = m["moment_tag"]
        item["metrics"] = m
        enriched.append(item)
    enriched.sort(key=lambda x: float(x.get("virality_score", 0.0)), reverse=True)
    return enriched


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
    Fast browser-compatibility check:
      - If already MP4 with H.264 (avc1) video and AAC (or no) audio, returns immediately in <1s (zero re-encode).
      - Otherwise transcodes quickly using NVIDIA h264_nvenc with automatic libx264 ultrafast fallback.
    """
    media_path = Path(media_path)
    out_mp4 = media_path.parent / "source.mp4"

    vcodec = ""
    acodec = ""
    try:
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "stream=codec_type,codec_name",
                "-of", "csv=p=0",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        for line in (probe.stdout or "").splitlines():
            parts = [x.strip().lower() for x in line.split(",")]
            if len(parts) >= 2:
                if parts[0] == "video" and not vcodec:
                    vcodec = parts[1]
                elif parts[0] == "audio" and not acodec:
                    acodec = parts[1]
    except Exception as e:
        print(f"[optimize] ffprobe check warning: {e}", flush=True)

    # Fast path: already H.264 + AAC (or silent H.264) -> remux/rename without re-encoding
    if vcodec == "h264" and acodec in ("aac", "mp3", ""):
        if media_path.suffix.lower() == ".mp4":
            if media_path != out_mp4:
                if out_mp4.exists():
                    out_mp4.unlink()
                os.replace(media_path, out_mp4)
            print(f"[optimize] Fast-path H.264/AAC ready (0s re-encode): {out_mp4}", flush=True)
            return out_mp4
        else:
            temp_remux = media_path.parent / "source_remux.mp4"
            remux = subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(media_path), "-c", "copy", "-movflags", "+faststart", str(temp_remux)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if remux.returncode == 0 and temp_remux.exists() and temp_remux.stat().st_size > 1024:
                if out_mp4.exists():
                    out_mp4.unlink()
                os.replace(temp_remux, out_mp4)
                print(f"[optimize] Fast remux to MP4 complete: {out_mp4}", flush=True)
                return out_mp4

    # Transcode path (VP9 / AV1 / Opus -> H.264 + AAC): try NVENC first, then CPU ultrafast
    temp_out = media_path.parent / "source_h264_tmp.mp4"
    if temp_out.exists():
        temp_out.unlink()

    encoder_cmds = [
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(media_path),
            "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart",
            str(temp_out),
        ],
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(media_path),
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart",
            str(temp_out),
        ],
    ]

    for cmd in encoder_cmds:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if res.returncode == 0 and temp_out.exists() and temp_out.stat().st_size > 1024:
            if out_mp4.exists():
                out_mp4.unlink()
            os.replace(temp_out, out_mp4)
            print(f"[optimize] Transcoded ({cmd[7]}) to {out_mp4}", flush=True)
            return out_mp4
        if temp_out.exists():
            temp_out.unlink()

    raise RuntimeError(f"FFmpeg could not convert {media_path.name} into playable H.264 MP4.")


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
            blur_fg_pct=getattr(req, "blur_fg_pct", 45),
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
            framing_mode=req.framing_mode, blur_fg_pct=getattr(req, "blur_fg_pct", 45),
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
                    framing_mode=req.framing_mode, blur_fg_pct=getattr(req, "blur_fg_pct", 45),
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
    _scored = _enrich_clips_with_virality(selected, words, audio_profile, motion_profile)
    if isinstance(selected, list):
        selected[:] = _scored
    with get_db() as _conn:
        _conn.execute("UPDATE projects SET clips_json=? WHERE id=?", (json.dumps(_scored), project_id))
        _conn.commit()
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












