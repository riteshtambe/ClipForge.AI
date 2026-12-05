import asyncio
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

app = FastAPI(title="ClipForge Local AI Studio")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/files", StaticFiles(directory=str(STORAGE)), name="files")

RENDER_PROGRESS: dict[str, dict] = {}


def set_render_progress(project_id: str, pct: int, stage: str = "Rendering..."):
    RENDER_PROGRESS[project_id] = {
        "pct": max(0, min(100, int(pct))),
        "stage": stage,
    }


@contextmanager
def get_db():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db():
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                folder_name TEXT,
                filename TEXT,
                status TEXT,
                transcript_json TEXT,
                clips_json TEXT,
                detected_type TEXT,
                signals_json TEXT,
                source_url TEXT
            )
            """
        )
        cols = [r["name"] for r in conn.execute("PRAGMA table_info(projects)").fetchall()]
        if "folder_name" not in cols:
            conn.execute("ALTER TABLE projects ADD COLUMN folder_name TEXT")
        if "detected_type" not in cols:
            conn.execute("ALTER TABLE projects ADD COLUMN detected_type TEXT")
        if "signals_json" not in cols:
            conn.execute("ALTER TABLE projects ADD COLUMN signals_json TEXT")
        if "source_url" not in cols:
            conn.execute("ALTER TABLE projects ADD COLUMN source_url TEXT")
        conn.commit()


init_db()


# -------------------- Pydantic Schemas --------------------

class CaptionStyle(BaseModel):
    highlight_color: str = "yellow"
    font_name: str = "Arial"
    uppercase: bool = False
    show_hook_banner: bool = True
    power_words: bool = True


class RerankRequest(BaseModel):
    clip_count: int = 6
    target_duration: int = 60
    topic_query: str = ""
    shuffle_seed: int = 0


class ImportUrlRequest(BaseModel):
    url: str
    video_type: str = "auto"
    clip_count: int = 6
    target_duration: int = 60


class UpdateWordsRequest(BaseModel):
    words: list[dict]


class UpdateClipsRequest(BaseModel):
    clips: list[dict]


class ExportTextCutRequest(BaseModel):
    words: list[dict]
    silence_threshold: float = 0.8
    clean_audio: bool = True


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
    aspect_ratio: str = "9:16"
    framing_mode: str = "crop"
    split_layout: str = "gamer"
    use_logo: bool = False
    use_outro: bool = False
    music_track: str = ""
    caption_style: CaptionStyle = CaptionStyle()


class AIWriteRequest(BaseModel):
    prompt_type: str


# -------------------- Helpers --------------------

GENRE_WEIGHTS = {
    "gamer":     {"semantic": 0.28, "audio": 0.34, "motion": 0.38},
    "podcast":   {"semantic": 0.52, "audio": 0.35, "motion": 0.13},
    "tutorial":  {"semantic": 0.55, "audio": 0.25, "motion": 0.20},
    "interview": {"semantic": 0.50, "audio": 0.35, "motion": 0.15},
    "vlog":      {"semantic": 0.30, "audio": 0.30, "motion": 0.40},
    "auto":      {"semantic": 0.45, "audio": 0.30, "motion": 0.25},
}

ASS_COLORS = {
    "yellow": "&H0000FFFF&",
    "green":  "&H004ADE80&",
    "cyan":   "&H00FFFF00&",
    "red":    "&H004444EF&",
    "blue":   "&H00F6823B&",
}


def extract_canonical_media_key(url: str) -> str:
    clean = url.strip()
    yt_match = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})", clean)
    if yt_match:
        return f"yt:{yt_match.group(1)}"
    return clean.rstrip("/")


def sanitize_folder_name(raw_name: str, fallback_id: str) -> str:
    stem = Path(raw_name).stem
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_")[:42]
    return f"{clean}_{fallback_id}" if clean else fallback_id


def resolve_source_media(proj_dir: Path) -> Path:
    for candidate in ("source.mp4", "source.webm", "source.mkv", "source.mov", "source.mp3", "source.wav", "source.m4a"):
        p = proj_dir / candidate
        if p.exists() and p.stat().st_size > 0:
            return p
    if proj_dir.exists():
        for p in sorted(proj_dir.glob("source.*")):
            if p.is_file() and p.stat().st_size > 0:
                return p
    return proj_dir / "source.mp4"


def get_video_duration(media_path: Path) -> float:
    if not media_path.exists():
        return 0.0
    res = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        capture_output=True,
        text=True,
    )
    try:
        return max(0.0, float(res.stdout.strip()))
    except Exception:
        return 0.0


def set_project_status(project_id: str, status: str):
    with get_db() as conn:
        conn.execute("UPDATE projects SET status=? WHERE id=?", (status, project_id))
        conn.commit()


def compute_audio_rms_profile(wav_path: Path, window_sec: float = 2.0) -> list[tuple[float, float]]:
    if not wav_path.exists():
        return []
    import wave
    import array

    samples = []
    try:
        with wave.open(str(wav_path), "rb") as wf:
            rate = wf.getframerate() or 16000
            chunk_frames = max(1, int(rate * window_sec))
            t = 0.0
            while True:
                raw = wf.readframes(chunk_frames)
                if not raw:
                    break
                arr = array.array("h", raw)
                if arr:
                    rms = (sum(x * x for x in arr) / len(arr)) ** 0.5
                    samples.append((round(t, 2), rms))
                t += window_sec
    except Exception:
        return []

    if not samples:
        return []
    max_rms = max(s[1] for s in samples) or 1.0
    return [(t, round(val / max_rms, 4)) for t, val in samples]


def window_signal_score(profile: list[tuple[float, float]], start: float, end: float) -> float:
    if not profile:
        return 0.5
    vals = [v for t, v in profile if start <= t <= end]
    if not vals:
        nearest = min(profile, key=lambda item: abs(item[0] - start))
        return float(nearest[1])
    return float(sum(vals) / len(vals))


def detect_video_genre(words: list[dict], motion_profile: list[tuple[float, float]]) -> str:
    text = " ".join(w["word"].lower() for w in words[:400])
    tutorial_hits = len(re.findall(r"\b(step|how to|tutorial|install|setup|code|click|build|configure|guide|learn)\b", text))
    interview_hits = len(re.findall(r"\b(podcast|interview|question|tell us|story|guest|conversation)\b", text))
    avg_motion = (sum(v for _, v in motion_profile) / len(motion_profile)) if motion_profile else 0.3

    if tutorial_hits >= 3:
        return "tutorial"
    if interview_hits >= 2:
        return "interview"
    if avg_motion > 0.48:
        return "vlog"
    return "auto"


def snap_to_sentence_boundaries(
    words: list[dict],
    raw_start: float,
    raw_end: float,
    total_duration: float,
    target_duration: float = 60.0,
) -> tuple[float, float]:
    safe_target = max(15.0, min(120.0, float(target_duration)))
    if not words:
        st = max(0.0, min(raw_start, max(0.0, total_duration - safe_target)))
        return round(st, 2), round(min(total_duration, st + safe_target), 2)

    snapped_start = raw_start
    for i in range(len(words) - 1, -1, -1):
        w = words[i]
        if w["start"] > raw_start:
            continue
        if raw_start - w["start"] > 8.0:
            break
        if i == 0:
            snapped_start = 0.0
            break
        prev = words[i - 1]
        gap = w["start"] - prev["end"]
        if prev["word"].endswith((".", "?", "!")) or gap >= 0.45:
            snapped_start = w["start"]
            break

    snapped_start = max(0.0, snapped_start)
    target_end = min(total_duration, snapped_start + safe_target)
    min_end = snapped_start + (safe_target * 0.78)
    max_end = min(total_duration, snapped_start + (safe_target * 1.15))

    best_end = target_end
    best_dist = 999.0
    for i, w in enumerate(words):
        if w["end"] < min_end:
            continue
        if w["end"] > max_end:
            break
        next_gap = (words[i + 1]["start"] - w["end"]) if i + 1 < len(words) else 1.0
        if w["word"].endswith((".", "?", "!")) or next_gap >= 0.45:
            dist = abs(w["end"] - target_end)
            if dist < best_dist:
                best_dist = dist
                best_end = w["end"] + 0.15

    best_end = min(total_duration, max(snapped_start + 10.0, best_end))
    return round(snapped_start, 2), round(best_end, 2)


def select_full_video_clips(
    candidates: list[dict],
    total_duration: float,
    words: list[dict],
    audio_profile: list[tuple[float, float]],
    motion_profile: list[tuple[float, float]],
    video_type: str = "auto",
    target_count: int = 6,
    target_duration: float = 60.0,
    topic_query: str = "",
    shuffle_seed: int = 0,
) -> list[dict]:
    weights = GENRE_WEIGHTS.get(video_type, GENRE_WEIGHTS["auto"])
    safe_target_dur = max(15.0, min(120.0, float(target_duration)))
    topic_terms = [t.lower() for t in re.findall(r"[a-zA-Z0-9]{2,}", topic_query or "")]

    rng = random.Random(shuffle_seed) if shuffle_seed else None
    pool = list(candidates)
    if total_duration > 15.0:
        desired_windows = max(16, target_count * 5)
        scan_step = max(9.0, total_duration / desired_windows)
        t = rng.uniform(0.0, min(scan_step, max(1.0, total_duration * 0.15))) if rng else 0.0
        while t < total_duration - 10.0:
            snippet = " ".join(w["word"] for w in words if t <= w["start"] <= t + 14.0)[:65]
            pool.append(
                {
                    "title": f"{snippet}..." if snippet else f"Highlight at {int(t // 60)}m{int(t % 60):02d}s",
                    "start_time": t,
                    "end_time": min(total_duration, t + safe_target_dur),
                    "hook_reason": "High audio-visual engagement peak detected across timeline.",
                    "virality_score": 6,
                }
            )
            t += scan_step

    scored = []
    for c in pool:
        st, et = snap_to_sentence_boundaries(
            words,
            float(c.get("start_time", 0.0)),
            float(c.get("end_time", safe_target_dur)),
            total_duration,
            target_duration=safe_target_dur,
        )
        if et - st < 8.0:
            continue

        sem_norm = max(0.1, min(1.0, float(c.get("virality_score", 7)) / 10.0))
        aud_norm = window_signal_score(audio_profile, st, et)
        mot_norm = window_signal_score(motion_profile, st, et)

        raw_score = (
            weights["semantic"] * sem_norm
            + weights["audio"] * aud_norm
            + weights["motion"] * mot_norm
        )

        matched_hits = 0
        if topic_terms:
            win_words = [w["word"].lower() for w in words if st <= w["start"] <= et]
            win_text = " ".join(win_words)
            matched_hits = sum(win_text.count(term) for term in topic_terms)
            if matched_hits > 0:
                raw_score += min(0.85, 0.25 + matched_hits * 0.12)
            else:
                raw_score *= 0.25

        if total_duration > 180.0 and not topic_terms:
            if st < 40.0:
                raw_score *= 0.72
            elif et > total_duration - 25.0:
                raw_score *= 0.78

        if rng is not None:
            raw_score = raw_score * rng.uniform(0.72, 1.28)

        final_10 = max(1, min(10, int(round(raw_score * 10.0))))
        reason = str(c.get("hook_reason", "")).strip()[:160] or "Strong multi-modal engagement peak."
        if topic_terms and matched_hits > 0:
            reason = f"Matches '{topic_query.strip()}' ({matched_hits} mentions) • {reason}"[:160]

        scored.append(
            {
                "title": str(c.get("title", "")).strip()[:85] or "Key Highlight",
                "start_time": st,
                "end_time": et,
                "hook_reason": reason,
                "virality_score": final_10,
                "_rank": raw_score,
                "_hits": matched_hits,
            }
        )

    if topic_terms:
        scored = [s for s in scored if s["_hits"] > 0] or scored

    min_gap = 12.0 if (target_count >= 12 or safe_target_dur <= 35.0) else 22.0
    selected = []
    used_starts = []

    if not topic_terms:
        num_zones = min(target_count, max(1, int(total_duration // max(30.0, safe_target_dur))))
        zone_len = total_duration / max(1, num_zones)
        for z in range(num_zones):
            z_start = z * zone_len
            z_end = (z + 1) * zone_len
            zone_items = [
                item
                for item in scored
                if z_start <= item["start_time"] < z_end
                and not any(abs(item["start_time"] - u) < min_gap for u in used_starts)
            ]
            if zone_items:
                best_in_zone = max(zone_items, key=lambda x: x["_rank"])
                used_starts.append(best_in_zone["start_time"])
                selected.append(best_in_zone)

    for item in sorted(scored, key=lambda x: x["_rank"], reverse=True):
        if len(selected) >= target_count:
            break
        if not any(abs(item["start_time"] - u) < min_gap for u in used_starts):
            used_starts.append(item["start_time"])
            selected.append(item)

    selected.sort(key=lambda x: x["_rank"], reverse=True)
    for item in selected:
        item.pop("_rank", None)
        item.pop("_hits", None)
    return selected[:target_count]


def analyze_clip_engagement(
    words: list[dict],
    clip_start: float,
    clip_end: float,
    clip_title: str,
    aspect_ratio: str,
    framing_mode: str,
    show_hook_banner: bool,
    audio_profile: list[tuple[float, float]],
    motion_profile: list[tuple[float, float]],
) -> dict:
    duration = max(1.0, clip_end - clip_start)
    clip_words = [
        w
        for w in words
        if not w.get("deleted") and w["end"] > clip_start and w["start"] < clip_end
    ]

    first_word_delay = (clip_words[0]["start"] - clip_start) if clip_words else 3.0
    speech_start_score = max(0.0, min(1.0, 1.0 - (max(0.0, first_word_delay - 0.25) / 2.5)))
    hook_audio = window_signal_score(audio_profile, clip_start, min(clip_end, clip_start + 3.5))
    hook_motion = window_signal_score(motion_profile, clip_start, min(clip_end, clip_start + 3.5))
    banner_bonus = 0.12 if (show_hook_banner and clip_title.strip()) else 0.0
    hook_score = min(1.0, (0.45 * speech_start_score) + (0.25 * hook_audio) + (0.18 * hook_motion) + banner_bonus)

    word_count = len(clip_words)
    wpm = round((word_count / duration) * 60.0, 1)
    if 135 <= wpm <= 175:
        pace_score = 1.0
    elif wpm < 135:
        pace_score = max(0.35, wpm / 135.0)
    else:
        pace_score = max(0.55, 1.0 - ((wpm - 175.0) / 140.0))

    dead_air_sec = 0.0
    for i in range(1, len(clip_words)):
        gap = clip_words[i]["start"] - clip_words[i - 1]["end"]
        if gap > 0.65:
            dead_air_sec += gap
    dead_air_pct = round(min(100.0, (dead_air_sec / duration) * 100.0), 1)
    silence_score = max(0.2, 1.0 - (dead_air_pct / 35.0))
    mid_motion = window_signal_score(motion_profile, clip_start, clip_end)
    retention_score = min(1.0, (0.45 * pace_score) + (0.35 * silence_score) + (0.20 * mid_motion))

    last_word = clip_words[-1]["word"] if clip_words else ""
    clean_ending = 1.0 if last_word.endswith((".", "?", "!")) else 0.72
    ideal_len_score = 1.0 if 24.0 <= duration <= 62.0 else (0.85 if duration <= 90.0 else 0.68)
    title_hook_words = len(re.findall(r"\b(how|why|secret|mistake|best|stop|never|truth|fast|step|vs|top|\d+)\b", clip_title.lower()))
    curiosity_boost = min(0.20, title_hook_words * 0.07)
    share_score = min(1.0, (0.45 * clean_ending) + (0.35 * ideal_len_score) + curiosity_boost + 0.12)

    ig_format = 1.0 if aspect_ratio == "9:16" else (0.92 if aspect_ratio == "4:5" else (0.82 if aspect_ratio == "1:1" else 0.45))
    yt_format = 1.0 if (aspect_ratio == "9:16" and duration <= 60.5) else (0.78 if aspect_ratio == "9:16" else (0.60 if aspect_ratio == "1:1" else 0.50))
    if framing_mode == "audiogram":
        ig_format *= 0.86
        yt_format *= 0.84

    ig_pct = max(35, min(98, int(round((0.32 * hook_score + 0.28 * retention_score + 0.25 * share_score + 0.15 * ig_format) * 100))))
    yt_pct = max(35, min(98, int(round((0.30 * hook_score + 0.33 * retention_score + 0.22 * share_score + 0.15 * yt_format) * 100))))
    overall_pct = int(round((ig_pct + yt_pct) / 2.0))

    if aspect_ratio == "4:5":
        recommended_use = "Instagram Feed Post / Carousel Cover"
    elif aspect_ratio == "1:1":
        recommended_use = "Instagram Square Post & LinkedIn"
    elif aspect_ratio == "16:9":
        recommended_use = "YouTube Standard / Community Video"
    elif ig_pct >= yt_pct + 3:
        recommended_use = "Instagram Reels (Primary) + YT Shorts"
    elif yt_pct >= ig_pct + 3:
        recommended_use = "YouTube Shorts (Primary) + IG Reels"
    else:
        recommended_use = "Both Instagram Reels & YouTube Shorts"

    tips = []
    if first_word_delay > 1.0:
        tips.append(f"Trim {first_word_delay:.1f}s of silence at start to boost 3s Hook Hold.")
    if dead_air_pct > 12.0:
        tips.append(f"{dead_air_pct}% dead-air pauses detected — lower Silence Slider or trim pauses.")
    if wpm < 120:
        tips.append(f"Pace is {wpm} WPM (slow for Shorts/Reels) — tighter cuts will lift retention.")
    if aspect_ratio != "9:16":
        tips.append(f"Exported in {aspect_ratio} (great for IG Feed Posts); use 9:16 for Reels/Shorts algorithm reach.")
    if not show_hook_banner:
        tips.append("Enable 3.5s Hook Banner to stop fast scrollers in the first 3 seconds.")
    if not tips:
        tips.append("Strong 3s hook onset, tight speech pacing, and clean sentence ending for loop rewatches.")

    return {
        "overall_pct": overall_pct,
        "instagram_pct": ig_pct,
        "youtube_pct": yt_pct,
        "hook_3s_pct": int(round(hook_score * 100)),
        "retention_pct": int(round(retention_score * 100)),
        "shareability_pct": int(round(share_score * 100)),
        "wpm": wpm,
        "dead_air_pct": dead_air_pct,
        "recommended_use": recommended_use,
        "tip": tips[0],
    }


def format_ass_time(seconds: float) -> str:
    sec = max(0.0, seconds)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - int(sec)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def build_ass_subtitles(
    words: list[dict],
    clip_start: float,
    clip_end: float,
    out_ass: Path,
    style: CaptionStyle,
    clip_title: str = "",
    margin_v: int = 340,
):
    highlight_bgr = ASS_COLORS.get(style.highlight_color, "&H0000FFFF&")
    font = style.font_name or "Arial"
    safe_margin_v = max(60, min(1600, int(margin_v)))
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},66,&H00FFFFFF&,&H000000FF&,&H00000000&,&H80000000&,-1,0,0,0,100,100,0,0,1,4,2,2,60,60,{safe_margin_v},1
Style: HookBanner,{font},52,&H0000FFFF&,&H000000FF&,&H00000000&,&HC0000000&,-1,0,0,0,100,100,0,0,3,6,0,8,70,70,190,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]

    if style.show_hook_banner and clip_title.strip():
        banner_end = min(3.5, max(1.5, clip_end - clip_start))
        clean_banner = clip_title.strip().upper()[:54].replace("{", "").replace("}", "")
        lines.append(
            f"Dialogue: 1,0:00:00.00,{format_ass_time(banner_end)},HookBanner,,0,0,0,,{clean_banner}"
        )

    clip_words = [
        w
        for w in words
        if not w.get("deleted") and w["end"] > clip_start and w["start"] < clip_end
    ]

    power_re = re.compile(
        r"(\d+|%|[$₹€£]|secret|mistake|never|always|fast|best|stop|why|how|free|pro|truth|now|hack|proven)",
        re.I,
    )

    chunk_size = 4
    for idx in range(0, len(clip_words), chunk_size):
        group = clip_words[idx : idx + chunk_size]
        for active_idx, active_word in enumerate(group):
            ev_start = max(0.0, active_word["start"] - clip_start)
            if active_idx + 1 < len(group):
                ev_end = max(ev_start + 0.08, group[active_idx + 1]["start"] - clip_start)
            else:
                ev_end = max(ev_start + 0.12, active_word["end"] - clip_start)

            line_parts = []
            for j, w in enumerate(group):
                raw_w = w["word"]
                is_power = style.power_words and bool(power_re.search(raw_w))
                txt = raw_w.upper() if (style.uppercase or is_power) else raw_w
                if j == active_idx:
                    if is_power:
                        line_parts.append(
                            r"{\fscx122\fscy122\c" + highlight_bgr + "}" + txt + r"{\fscx100\fscy100\c&H00FFFFFF&}"
                        )
                    else:
                        line_parts.append(r"{\c" + highlight_bgr + "}" + txt + r"{\c&H00FFFFFF&}")
                else:
                    if is_power:
                        line_parts.append(r"{\c&H0066FFFF&}" + txt + r"{\c&H00FFFFFF&}")
                    else:
                        line_parts.append(txt)

            dialogue_text = " ".join(line_parts)
            lines.append(
                f"Dialogue: 0,{format_ass_time(ev_start)},{format_ass_time(ev_end)},Default,,0,0,0,,{dialogue_text}"
            )

    out_ass.write_text("\n".join(lines), encoding="utf-8")


# -------------------- Background Processing Pipeline --------------------

def process_video_pipeline(
    project_id: str,
    video_path: Path,
    video_type: str = "auto",
    clip_count: int = 6,
    target_duration: int = 60,
):
    try:
        proj_dir = video_path.parent
        wav_path = proj_dir / "audio.wav"

        set_project_status(project_id, "Extracting audio track...")
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(video_path),
                "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                str(wav_path),
            ],
            check=True,
        )

        set_project_status(project_id, "Transcribing & translating to English (Whisper)...")
        try:
            model = WhisperModel("small", device="cuda", compute_type="int8")
        except Exception as cuda_err:
            print(f"[{project_id}] CUDA Whisper unavailable ({cuda_err}); falling back to CPU int8...", flush=True)
            set_project_status(project_id, "Transcribing on CPU fallback (Whisper int8)...")
            model = WhisperModel("small", device="cpu", compute_type="int8")

        segments, _ = model.transcribe(str(wav_path), task="translate", word_timestamps=True)
        words = []
        for seg in segments:
            if seg.words:
                for w in seg.words:
                    words.append(
                        {
                            "word": w.word.strip(),
                            "start": round(float(w.start), 2),
                            "end": round(float(w.end), 2),
                            "deleted": False,
                        }
                    )

        set_project_status(project_id, "Analyzing audio & visual engagement across full video...")
        total_duration = get_video_duration(video_path)
        audio_profile = compute_audio_rms_profile(wav_path)
        motion_profile = compute_visual_motion_profile(video_path)
        detected_type = detect_video_genre(words, motion_profile) if video_type == "auto" else video_type

        set_project_status(project_id, "Finding viral highlights with local AI (Ollama)...")
        transcript_excerpt = " ".join(w["word"] for w in words[:900])
        ai_candidates = []
        try:
            prompt = (
                "Extract 5 viral short-form video clip ideas from this transcript. "
                "Return ONLY valid JSON array of objects with keys: title, start_time (float seconds), "
                "end_time (float seconds), hook_reason, virality_score (1-10).\n\n"
                f"Transcript:\n{transcript_excerpt}"
            )
            resp = ollama.chat(
                model="qwen2.5:3b",
                messages=[{"role": "user", "content": prompt}],
            )
            raw_ai = resp["message"]["content"]
            match = re.search(r"\[[\s\S]*\]", raw_ai)
            if match:
                ai_candidates = json.loads(match.group(0))
        except Exception as ai_err:
            print(f"[{project_id}] Ollama candidate extraction skipped ({ai_err}); using signal scan.", flush=True)

        clips = select_full_video_clips(
            ai_candidates,
            total_duration,
            words,
            audio_profile,
            motion_profile,
            video_type=detected_type,
            target_count=max(1, min(25, clip_count)),
            target_duration=target_duration,
        )

        signals_dump = json.dumps(
            {
                "total_duration": total_duration,
                "audio_profile": audio_profile,
                "motion_profile": motion_profile,
                "candidates": ai_candidates,
                "video_type": detected_type,
            }
        )

        with get_db() as conn:
            conn.execute(
                """
                UPDATE projects
                SET status=?, transcript_json=?, clips_json=?, detected_type=?, signals_json=?
                WHERE id=?
                """,
                ("ready", json.dumps(words), json.dumps(clips), detected_type, signals_dump, project_id),
            )
            conn.commit()
    except Exception as e:
        print(f"[{project_id}] error: {e}", flush=True)
        set_project_status(project_id, f"error: {e}")


def download_youtube_and_process(
    project_id: str,
    url: str,
    video_type: str = "auto",
    clip_count: int = 6,
    target_duration: int = 60,
):
    try:
        set_project_status(project_id, "Fetching video metadata from YouTube...")
        title_res = subprocess.run(
            ["yt-dlp", "--no-playlist", "--get-title", url],
            capture_output=True,
            text=True,
        )
        raw_title = (title_res.stdout or "").strip() or project_id
        folder_name = sanitize_folder_name(raw_title, project_id)
        proj_dir = STORAGE / folder_name
        proj_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = proj_dir / "source.mp4"

        with get_db() as conn:
            conn.execute(
                "UPDATE projects SET folder_name=?, filename=?, status=? WHERE id=?",
                (folder_name, raw_title[:80], "Downloading YouTube video...", project_id),
            )
            conn.commit()

        subprocess.run(
            [
                "yt-dlp",
                "--no-playlist",
                "-f", "bestvideo[vcodec^=avc1][height<=1080]+bestaudio[ext=m4a]/bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                "--merge-output-format", "mp4",
                "-o", str(out_mp4),
                url,
            ],
            check=True,
        )
        process_video_pipeline(
            project_id,
            out_mp4,
            video_type=video_type,
            clip_count=clip_count,
            target_duration=target_duration,
        )
    except Exception as e:
        print(f"[{project_id}] error: {e}", flush=True)
        set_project_status(project_id, f"error: {e}")


# -------------------- API Routes --------------------

@app.get("/api/health")
def system_health():
    ffmpeg_ok = False
    ollama_ok = False
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        ffmpeg_ok = True
    except Exception:
        pass
    try:
        ollama.list()
        ollama_ok = True
    except Exception:
        pass
    return {"ffmpeg": ffmpeg_ok, "ollama": ollama_ok}


@app.get("/api/brand-logo")
def get_brand_logo():
    return {
        "exists": BRAND_LOGO_PATH.exists(),
        "logo_url": "http://127.0.0.1:8000/files/brand_logo.png" if BRAND_LOGO_PATH.exists() else None,
    }


@app.post("/api/brand-logo")
async def upload_brand_logo(file: UploadFile = File(...)):
    STORAGE.mkdir(parents=True, exist_ok=True)
    BRAND_LOGO_PATH.write_bytes(await file.read())
    return {
        "exists": True,
        "logo_url": "http://127.0.0.1:8000/files/brand_logo.png",
    }


@app.get("/api/brand-outro")
def get_brand_outro():
    return {
        "exists": BRAND_OUTRO_PATH.exists(),
        "outro_url": "http://127.0.0.1:8000/files/brand_outro.mp4" if BRAND_OUTRO_PATH.exists() else None,
    }


@app.post("/api/brand-outro")
async def upload_brand_outro(file: UploadFile = File(...)):
    STORAGE.mkdir(parents=True, exist_ok=True)
    BRAND_OUTRO_PATH.write_bytes(await file.read())
    return {
        "exists": True,
        "outro_url": "http://127.0.0.1:8000/files/brand_outro.mp4",
    }


@app.get("/api/music")
def list_music_tracks():
    MUSIC_DIR.mkdir(parents=True, exist_ok=True)
    tracks = [p.name for p in sorted(MUSIC_DIR.iterdir()) if p.suffix.lower() in {".mp3", ".wav", ".m4a"}]
    return {"tracks": tracks}


@app.post("/api/music")
async def upload_music_track(file: UploadFile = File(...)):
    MUSIC_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", file.filename or "bg_track.mp3")
    dest = MUSIC_DIR / safe_name
    dest.write_bytes(await file.read())
    tracks = [p.name for p in sorted(MUSIC_DIR.iterdir()) if p.suffix.lower() in {".mp3", ".wav", ".m4a"}]
    return {"uploaded": safe_name, "tracks": tracks}


@app.get("/api/projects/{project_id}/render-progress")
def get_render_progress(project_id: str):
    return RENDER_PROGRESS.get(project_id, {"pct": 0, "stage": "Idle"})


@app.get("/api/projects")
def list_projects():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, folder_name, filename, status FROM projects ORDER BY rowid DESC LIMIT 25"
        ).fetchall()
    return [dict(r) for r in rows]


@app.delete("/api/projects/{project_id}")
def delete_single_project(project_id: str):
    with get_db() as conn:
        row = conn.execute("SELECT folder_name FROM projects WHERE id=?", (project_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Project not found")
        folder = row["folder_name"] or project_id
        conn.execute("DELETE FROM projects WHERE id=?", (project_id,))
        conn.commit()

    proj_dir = STORAGE / folder
    if proj_dir.exists() and proj_dir.is_dir() and proj_dir.resolve() != STORAGE.resolve():
        shutil.rmtree(proj_dir, ignore_errors=True)
    return {"deleted": project_id}


@app.delete("/api/projects")
def clear_all_projects():
    with get_db() as conn:
        rows = conn.execute("SELECT id, folder_name FROM projects").fetchall()
        conn.execute("DELETE FROM projects")
        conn.commit()

    for r in rows:
        folder = r["folder_name"] or r["id"]
        proj_dir = STORAGE / folder
        if proj_dir.exists() and proj_dir.is_dir() and proj_dir.resolve() != STORAGE.resolve():
            shutil.rmtree(proj_dir, ignore_errors=True)
    return {"cleared": len(rows)}


@app.post("/api/upload")
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    video_type: str = "auto",
    clip_count: int = 6,
    target_duration: int = 60,
):
    project_id = str(uuid.uuid4())[:8]
    folder_name = sanitize_folder_name(file.filename or "upload", project_id)
    proj_dir = STORAGE / folder_name
    proj_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(file.filename or "source.mp4").suffix.lower()
    if ext not in {".mp4", ".mov", ".mkv", ".mp3", ".wav", ".m4a"}:
        ext = ".mp4"
    media_path = proj_dir / ("source.mp4" if ext in {".mp4", ".mov", ".mkv"} else f"source{ext}")
    media_path.write_bytes(await file.read())

    with get_db() as conn:
        conn.execute(
            "INSERT INTO projects (id, folder_name, filename, status, transcript_json, clips_json) VALUES (?, ?, ?, ?, ?, ?)",
            (project_id, folder_name, file.filename or "upload.mp4", "Queued...", "[]", "[]"),
        )
        conn.commit()

    background_tasks.add_task(
        process_video_pipeline, project_id, media_path, video_type, clip_count, target_duration
    )
    return {"project_id": project_id, "folder_name": folder_name}


@app.post("/api/import-url")
def import_url(background_tasks: BackgroundTasks, req: ImportUrlRequest):
    canonical_key = extract_canonical_media_key(req.url)
    safe_count = max(1, min(25, int(req.clip_count)))

    with get_db() as conn:
        existing = conn.execute(
            "SELECT * FROM projects WHERE source_url=? OR filename=? ORDER BY rowid DESC LIMIT 1",
            (canonical_key, req.url.strip()),
        ).fetchone()

        if existing:
            ex_id = existing["id"]
            ex_folder = existing["folder_name"] or ex_id
            ex_dir = STORAGE / ex_folder
            ex_media = resolve_source_media(ex_dir)

            if existing["status"] == "ready" and ex_media.exists():
                if existing["signals_json"]:
                    sig = json.loads(existing["signals_json"])
                    new_clips = select_full_video_clips(
                        sig.get("candidates", []),
                        sig.get("total_duration", get_video_duration(ex_media)),
                        json.loads(existing["transcript_json"]),
                        sig.get("audio_profile", []),
                        sig.get("motion_profile", []),
                        video_type=sig.get("video_type", "auto"),
                        target_count=safe_count,
                        target_duration=req.target_duration,
                    )
                    conn.execute("UPDATE projects SET clips_json=? WHERE id=?", (json.dumps(new_clips), ex_id))
                    conn.commit()
                return {"project_id": ex_id, "folder_name": ex_folder, "reused": True, "status": "ready"}

            if ex_media.exists() and ex_media.stat().st_size > 50_000:
                conn.execute("UPDATE projects SET status=? WHERE id=?", ("Resuming from cached video...", ex_id))
                conn.commit()
                background_tasks.add_task(
                    process_video_pipeline, ex_id, ex_media, req.video_type, safe_count, req.target_duration
                )
                return {"project_id": ex_id, "folder_name": ex_folder, "reused": True, "status": "processing"}

        project_id = str(uuid.uuid4())[:8]
        conn.execute(
            "INSERT INTO projects (id, folder_name, filename, status, transcript_json, clips_json, source_url) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (project_id, project_id, req.url, "Queued download...", "[]", "[]", canonical_key),
        )
        conn.commit()

    background_tasks.add_task(
        download_youtube_and_process, project_id, req.url, req.video_type, safe_count, req.target_duration
    )
    return {"project_id": project_id, "reused": False, "status": "queued"}


@app.get("/api/projects/{project_id}")
def get_project(project_id: str):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Project not found")

    folder = row["folder_name"] or row["id"]
    proj_dir = STORAGE / folder
    media_file = resolve_source_media(proj_dir)
    mtime = int(media_file.stat().st_mtime) if media_file.exists() else 0
    return {
        "id": row["id"],
        "folder_name": folder,
        "filename": row["filename"],
        "status": row["status"],
        "detected_type": row["detected_type"] or "auto",
        "video_url": f"http://127.0.0.1:8000/files/{folder}/{media_file.name}?t={mtime}",
        "words": json.loads(row["transcript_json"] or "[]"),
        "clips": json.loads(row["clips_json"] or "[]"),
    }


@app.post("/api/projects/{project_id}/rerank")
def rerank_clips(project_id: str, req: RerankRequest):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Project not found")

    folder = row["folder_name"] or row["id"]
    proj_dir = STORAGE / folder
    source_path = resolve_source_media(proj_dir)
    wav_path = proj_dir / "audio.wav"
    words = json.loads(row["transcript_json"] or "[]")
    old_clips = json.loads(row["clips_json"] or "[]")
    safe_count = max(1, min(25, int(req.clip_count)))

    if row["signals_json"]:
        sig = json.loads(row["signals_json"])
        total_duration = sig.get("total_duration") or get_video_duration(source_path)
        audio_profile = sig.get("audio_profile", [])
        motion_profile = sig.get("motion_profile", [])
        candidates = sig.get("candidates", old_clips)
        vtype = sig.get("video_type", "auto")
    else:
        total_duration = get_video_duration(source_path)
        audio_profile = compute_audio_rms_profile(wav_path) if wav_path.exists() else []
        motion_profile = compute_visual_motion_profile(source_path)
        candidates = old_clips
        vtype = "auto"

    new_clips = select_full_video_clips(
        candidates,
        total_duration,
        words,
        audio_profile,
        motion_profile,
        video_type=vtype,
        target_count=safe_count,
        target_duration=req.target_duration,
        topic_query=req.topic_query,
        shuffle_seed=int(req.shuffle_seed),
    )

    with get_db() as conn:
        if not row["signals_json"]:
            sig_dump = json.dumps(
                {
                    "total_duration": total_duration,
                    "audio_profile": audio_profile,
                    "motion_profile": motion_profile,
                    "candidates": candidates,
                    "video_type": vtype,
                }
            )
            conn.execute(
                "UPDATE projects SET clips_json=?, signals_json=? WHERE id=?",
                (json.dumps(new_clips), sig_dump, project_id),
            )
        else:
            conn.execute("UPDATE projects SET clips_json=? WHERE id=?", (json.dumps(new_clips), project_id))
        conn.commit()

    return {"clips": new_clips}


@app.post("/api/projects/{project_id}/words")
def update_words(project_id: str, req: UpdateWordsRequest):
    with get_db() as conn:
        conn.execute("UPDATE projects SET transcript_json=? WHERE id=?", (json.dumps(req.words), project_id))
        conn.commit()
    return {"ok": True}


@app.post("/api/projects/{project_id}/clips")
def update_clips(project_id: str, req: UpdateClipsRequest):
    with get_db() as conn:
        conn.execute("UPDATE projects SET clips_json=? WHERE id=?", (json.dumps(req.clips), project_id))
        conn.commit()
    return {"ok": True}


@app.get("/api/projects/{project_id}/export-subtitles/{fmt}")
def export_subtitles(project_id: str, fmt: str):
    from fastapi.responses import PlainTextResponse

    with get_db() as conn:
        row = conn.execute("SELECT transcript_json FROM projects WHERE id=?", (project_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Project not found")

    words = [w for w in json.loads(row["transcript_json"] or "[]") if not w.get("deleted")]
    fmt_clean = fmt.lower().strip()

    if fmt_clean == "txt":
        return PlainTextResponse(" ".join(w["word"] for w in words))

    def fmt_ts(sec: float, sep: str) -> str:
        h = int(sec // 3600)
        m = int((sec % 3600) // 60)
        s = int(sec % 60)
        ms = int(round((sec - int(sec)) * 1000))
        return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"

    blocks = ["WEBVTT\n"] if fmt_clean == "vtt" else []
    sep = "." if fmt_clean == "vtt" else ","
    chunk = 7
    idx = 1
    for i in range(0, len(words), chunk):
        grp = words[i : i + chunk]
        st = fmt_ts(grp[0]["start"], sep)
        et = fmt_ts(grp[-1]["end"], sep)
        text = " ".join(w["word"] for w in grp)
        if fmt_clean == "srt":
            blocks.append(f"{idx}\n{st} --> {et}\n{text}\n")
        else:
            blocks.append(f"{st} --> {et}\n{text}\n")
        idx += 1

    return PlainTextResponse("\n".join(blocks))


@app.post("/api/projects/{project_id}/export-text-cut")
def export_text_cut(project_id: str, req: ExportTextCutRequest):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Project not found")

    folder = row["folder_name"] or row["id"]
    proj_dir = STORAGE / folder
    source_path = resolve_source_media(proj_dir)
    out_path = proj_dir / "edited_clean_cut.mp4"

    kept_words = [w for w in req.words if not w.get("deleted")]
    if not kept_words:
        raise HTTPException(400, "Cannot export when all words are deleted.")

    segments: list[tuple[float, float]] = []
    cur_start = max(0.0, kept_words[0]["start"] - 0.1)
    cur_end = kept_words[0]["end"] + 0.1
    for w in kept_words[1:]:
        gap = w["start"] - cur_end
        if gap <= req.silence_threshold:
            cur_end = w["end"] + 0.1
        else:
            segments.append((round(cur_start, 2), round(cur_end, 2)))
            cur_start = max(0.0, w["start"] - 0.1)
            cur_end = w["end"] + 0.1
    segments.append((round(cur_start, 2), round(cur_end, 2)))

    fc_parts = []
    concat_inputs = []
    audio_filter = ",highpass=f=80,lowpass=f=12000,loudnorm=I=-14:TP=-1.5:LRA=11" if req.clean_audio else ""
    for i, (st, et) in enumerate(segments):
        fc_parts.append(f"[0:v]trim=start={st}:end={et},setpts=PTS-STARTPTS[v{i}]")
        fc_parts.append(f"[0:a]atrim=start={st}:end={et},asetpts=PTS-STARTPTS{audio_filter}[a{i}]")
        concat_inputs.append(f"[v{i}][a{i}]")

    fc_parts.append(f"{''.join(concat_inputs)}concat=n={len(segments)}:v=1:a=1[outv][outa]")
    filter_complex = ";".join(fc_parts)

    base_cut_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(source_path),
        "-filter_complex", filter_complex,
        "-map", "[outv]", "-map", "[outa]",
    ]
    try:
        subprocess.run(
            base_cut_cmd
            + [
                "-c:v", "h264_nvenc", "-preset", "p5", "-cq", "19", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out_path),
            ],
            check=True,
        )
    except subprocess.CalledProcessError:
        subprocess.run(
            base_cut_cmd
            + [
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out_path),
            ],
            check=True,
        )

    return {
        "edited_url": f"http://127.0.0.1:8000/files/{folder}/edited_clean_cut.mp4",
        "segments_kept": len(segments),
    }


def _get_mode_tag(framing_mode: str) -> str:
    if framing_mode == "game_split":
        return "gamesplit"
    if framing_mode == "pod_split":
        return "podsplit"
    if framing_mode == "audiogram":
        return "wave"
    if framing_mode == "blur_bg":
        return "fit"
    return "crop"


@app.post("/api/projects/{project_id}/render-clip")
async def render_clip(project_id: str, req: RenderClipRequest):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Project not found")

    folder = row["folder_name"] or row["id"]
    proj_dir = STORAGE / folder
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

    is_game_seam = (req.framing_mode == "game_split" and req.split_layout == "gamer")

    try:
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
        )
        os.replace(tmp_out_path, out_path)

        set_render_progress(project_id, 85, f"Generating cover thumbnail for Clip #{req.clip_index}...")
        cover_filename = f"clip_{req.clip_index}_{ratio_tag}_{mode_tag}_cover.jpg"
        cover_path = proj_dir / cover_filename
        has_cover = await asyncio.to_thread(generate_cover_thumbnail, out_path, cover_path, req.clip_title)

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
        set_render_progress(project_id, 100, "Complete")
        ts = int(time.time())
        return {
            "clip_url": f"http://127.0.0.1:8000/files/{folder}/{out_filename}?t={ts}",
            "cover_url": f"http://127.0.0.1:8000/files/{folder}/{cover_filename}?t={ts}" if has_cover else None,
            "filename": out_filename,
            "metrics": metrics,
        }
    except Exception as e:
        set_render_progress(project_id, 0, f"Error: {e}")
        print(f"[render-clip] failed: {e}", flush=True)
        raise HTTPException(500, f"Render failed: {e}")

@app.post("/api/projects/{project_id}/render-all")
def render_all_clips(project_id: str, req: RenderAllRequest):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Project not found")

    folder = row["folder_name"] or row["id"]
    proj_dir = STORAGE / folder
    source_path = resolve_source_media(proj_dir)
    words = json.loads(row["transcript_json"] or "[]")
    sig = json.loads(row["signals_json"]) if row["signals_json"] else {}

    ratio_tag = req.aspect_ratio.replace(":", "x")
    mode_tag = _get_mode_tag(req.framing_mode)
    zip_filename = f"all_clips_{ratio_tag}_{mode_tag}.zip"
    zip_path = proj_dir / zip_filename
    selected_music = (MUSIC_DIR / req.music_track) if req.music_track else None
    is_game_seam = (req.framing_mode == "game_split" and req.split_layout == "gamer")

    rendered_results = []
    total = max(1, len(req.clips))
    ts = int(time.time())
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for idx, c in enumerate(req.clips, start=1):
            clip_p0 = ((idx - 1) / total) * 95.0
            clip_p1 = (idx / total) * 95.0
            set_render_progress(project_id, int(clip_p0), f"Clip {idx}/{total}: Preparing...")
            safe_start = max(0.0, float(c.get("start_time", 0.0)))
            safe_end = max(safe_start + 5.0, float(c.get("end_time", safe_start + 30.0)))
            ass_path = proj_dir / f"clip_{idx}_{ratio_tag}.ass"
            out_filename = f"clip_{idx}_{ratio_tag}_{mode_tag}.mp4"
            out_path = proj_dir / out_filename
            tmp_out_path = proj_dir / f".tmp_{out_filename}"

            build_ass_subtitles(
                words,
                safe_start,
                safe_end,
                ass_path,
                req.caption_style,
                clip_title=c.get("title", ""),
                margin_v=(1080 if is_game_seam else 340),
            )
            render_tracked_vertical_clip(
                source_path,
                ass_path,
                safe_start,
                safe_end,
                tmp_out_path,
                aspect_ratio=req.aspect_ratio,
                framing_mode=req.framing_mode,
                logo_path=BRAND_LOGO_PATH if req.use_logo else None,
                wave_color=req.caption_style.highlight_color,
                music_path=selected_music if (selected_music and selected_music.exists()) else None,
                outro_path=BRAND_OUTRO_PATH if req.use_outro else None,
                split_layout=req.split_layout,
                progress_cb=lambda pct, stg, i=idx: set_render_progress(project_id, pct, f"Clip {i}/{total}: {stg}"),
                pct_start=clip_p0 + (clip_p1 - clip_p0) * 0.15,
                pct_end=clip_p1,
            )
            os.replace(tmp_out_path, out_path)
            zf.write(out_path, arcname=out_filename)

            cover_filename = f"clip_{idx}_{ratio_tag}_{mode_tag}_cover.jpg"
            cover_path = proj_dir / cover_filename
            has_cover = generate_cover_thumbnail(out_path, cover_path, clip_title=c.get("title", ""))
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
                    "index": idx - 1,
                    "url": f"http://127.0.0.1:8000/files/{folder}/{out_filename}?t={ts}",
                    "cover_url": f"http://127.0.0.1:8000/files/{folder}/{cover_filename}?t={ts}" if has_cover else None,
                    "ratio": req.aspect_ratio,
                    "metrics": metrics,
                }
            )

    set_render_progress(project_id, 100, "Complete")
    return {
        "zip_url": f"http://127.0.0.1:8000/files/{folder}/{zip_filename}?t={ts}",
        "rendered": rendered_results,
    }


@app.post("/api/projects/{project_id}/ai-write")
def ai_write(project_id: str, req: AIWriteRequest):
    with get_db() as conn:
        row = conn.execute("SELECT transcript_json FROM projects WHERE id=?", (project_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Project not found")

    words = [w for w in json.loads(row["transcript_json"] or "[]") if not w.get("deleted")]
    lines = []
    for i in range(0, len(words), 18):
        chunk = words[i : i + 18]
        ts_sec = int(chunk[0]["start"])
        mmss = f"[{ts_sec // 60:02d}:{ts_sec % 60:02d}]"
        lines.append(f"{mmss} " + " ".join(w["word"] for w in chunk))
    timestamped_transcript = "\n".join(lines)[:9000]

    p_type = req.prompt_type.strip().lower()
    if p_type == "youtube":
        instruction = "Write 5 click-worthy YouTube titles, a concise SEO description, and 12 tags based on this transcript."
    elif p_type == "linkedin":
        instruction = "Write an engaging, high-retention LinkedIn post with a strong hook and bullet takeaways based on this transcript."
    elif p_type == "chapters":
        instruction = "Generate clean YouTube video chapters using exact [MM:SS] timestamps from the transcript."
    else:
        instruction = (
            f"Answer this user request based strictly on the timestamped transcript below, "
            f"citing exact [MM:SS] timestamps wherever relevant: {req.prompt_type}"
        )

    try:
        resp = ollama.chat(
            model="qwen2.5:3b",
            messages=[
                {
                    "role": "user",
                    "content": f"{instruction}\n\nTimestamped Transcript:\n{timestamped_transcript}",
                }
            ],
        )
        return {"content": resp["message"]["content"]}
    except Exception as e:
        raise HTTPException(502, f"Ollama local AI unavailable: {e}")



