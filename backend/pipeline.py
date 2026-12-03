import gc
import json
import subprocess
from pathlib import Path
from pydantic import BaseModel
from faster_whisper import WhisperModel
import ollama

STORAGE = Path("storage")
STORAGE.mkdir(exist_ok=True)

class ViralClip(BaseModel):
    title: str
    start_time: float
    end_time: float
    hook_reason: str

class ClipSelection(BaseModel):
    clips: list[ViralClip]

def extract_audio(video_path: Path, audio_path: Path):
    subprocess.run([
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        str(audio_path)
    ], check=True)

def transcribe_words(audio_path: Path) -> list[dict]:
    print("1. Loading Faster-Whisper on RTX GPU (int8)...")
    model = WhisperModel("small", device="cuda", compute_type="int8")
    segments, _ = model.transcribe(str(audio_path), word_timestamps=True)
    
    words = []
    for seg in segments:
        if seg.words:
            for w in seg.words:
                words.append({
                    "word": w.word.strip(),
                    "start": round(w.start, 2),
                    "end": round(w.end, 2)
                })
    
    # Critical for 4GB VRAM: free GPU memory before calling Ollama
    del model
    gc.collect()
    return words

def find_viral_clips(words: list[dict]) -> list[ViralClip]:
    print("2. Finding viral hooks with local Ollama (qwen2.5:3b)...")
    transcript_lines = []
    for i in range(0, len(words), 12):
        chunk = words[i:i+12]
        text = " ".join(w["word"] for w in chunk)
        transcript_lines.append(f"[{chunk[0]['start']}s - {chunk[-1]['end']}s] {text}")
    
    prompt = (
        "You are an expert short-form video editor. From the timestamped transcript below, "
        "select the top 2 self-contained, engaging segments (each 25 to 55 seconds long) "
        "that work great as YouTube Shorts or Reels.\n\n"
        + "\n".join(transcript_lines)
    )

    response = ollama.chat(
        model="qwen2.5:3b",
        messages=[{"role": "user", "content": prompt}],
        format=ClipSelection.model_json_schema(),
        options={"temperature": 0},
        keep_alive=0  # Unloads Ollama from VRAM immediately after responding
    )
    parsed = ClipSelection.model_validate_json(response.message.content)
    return parsed.clips

def format_ass_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"

def build_ass_subtitles(words: list[dict], clip_start: float, clip_end: float, ass_path: Path):
    clip_words = [w for w in words if w["start"] >= clip_start and w["end"] <= clip_end]
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,72,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,2,60,60,320,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    # Group 4 words per caption screen and highlight active word in yellow (&H0000FFFF)
    for i in range(0, len(clip_words), 4):
        group = clip_words[i:i+4]
        for active_idx, active_word in enumerate(group):
            st = format_ass_time(max(0, active_word["start"] - clip_start))
            et = format_ass_time(max(0, active_word["end"] - clip_start))
            line_parts = []
            for j, w in enumerate(group):
                if j == active_idx:
                    line_parts.append(r"{\c&H0000FFFF&}" + w["word"] + r"{\c&H00FFFFFF&}")
                else:
                    line_parts.append(w["word"])
            events.append(f"Dialogue: 0,{st},{et},Default,,0,0,0,,{' '.join(line_parts)}")

    ass_path.write_text(header + "\n".join(events), encoding="utf-8")

def render_vertical_clip(video_path: Path, ass_path: Path, start: float, end: float, out_path: Path):
    print(f"3. Rendering {out_path.name} with GPU NVENC...")
    duration = round(end - start, 2)
    # Escape path for FFmpeg subtitles filter on Windows/Linux
    ass_escaped = str(ass_path).replace("\\", "/").replace(":", "\\:")
    vf = f"crop=ih*9/16:ih,scale=1080:1920,subtitles='{ass_escaped}'"
    
    subprocess.run([
        "ffmpeg", "-y",
        "-ss", str(start), "-t", str(duration),
        "-i", str(video_path),
        "-vf", vf,
        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23",
        "-c:a", "aac", "-b:a", "128k",
        str(out_path)
    ], check=True)

if __name__ == "__main__":
    input_video = STORAGE / "sample.mp4"
    wav_file = STORAGE / "temp.wav"
    
    extract_audio(input_video, wav_file)
    word_list = transcribe_words(wav_file)
    (STORAGE / "transcript.json").write_text(json.dumps(word_list, indent=2))
    
    clips = find_viral_clips(word_list)
    for idx, clip in enumerate(clips, 1):
        ass_file = STORAGE / f"clip_{idx}.ass"
        out_video = STORAGE / f"viral_clip_{idx}.mp4"
        build_ass_subtitles(word_list, clip.start_time, clip.end_time, ass_file)
        render_vertical_clip(input_video, ass_file, clip.start_time, clip.end_time, out_video)
        print(f"Done: {out_video} | Title: {clip.title}")