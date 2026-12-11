import json
import re
import subprocess
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

MODEL_PATH = Path(__file__).resolve().parent / "blaze_face_short_range.tflite"
YOLO_WEIGHTS_PATH = Path(__file__).resolve().parent / "yolov8n.pt"
_YOLO_MODEL = None

ASPECT_DIMENSIONS = {
    "9:16": (1080, 1920),
    "1:1":  (1080, 1080),
    "4:5":  (1080, 1350),
    "16:9": (1920, 1080),
}

WAVE_HEX_COLORS = {
    "yellow": "0xFACC15",
    "green":  "0x4ADE80",
    "cyan":   "0x22D3EE",
    "red":    "0xEF4444",
    "blue":   "0x3B82F6",
}


def _get_yolo_model():
    global _YOLO_MODEL
    if _YOLO_MODEL is None and YOLO is not None:
        try:
            _YOLO_MODEL = YOLO(str(YOLO_WEIGHTS_PATH))
        except Exception as e:
            print(f"[face_cropper] YOLOv8n load skipped ({e}); using MediaPipe + motion.", flush=True)
    return _YOLO_MODEL


def has_video_stream(media_path: Path) -> bool:
    if not media_path.exists():
        return False
    res = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=codec_type",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        capture_output=True,
        text=True,
    )
    return "video" in (res.stdout or "").lower()


def get_video_dimensions(video_path: Path) -> tuple[int, int]:
    cap = cv2.VideoCapture(str(video_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    cap.release()
    return w, h


def compute_visual_motion_profile(video_path: Path, window_sec: float = 2.0) -> list[tuple[float, float]]:
    if not has_video_stream(video_path):
        return []
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * window_sec)))
    prev_gray = None
    profile = []
    frame_idx = 0

    try:
        while True:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break
            small = cv2.resize(frame, (160, 90))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                diff = float(np.mean(cv2.absdiff(gray, prev_gray)))
                profile.append((round(frame_idx / fps, 2), diff))
            prev_gray = gray
            frame_idx += step
    finally:
        cap.release()

    if not profile:
        return []
    max_d = max(p[1] for p in profile) or 1.0
    return [(t, round(val / max_d, 4)) for t, val in profile]


def generate_cover_thumbnail(video_path: Path, out_jpg: Path, clip_title: str = "") -> bool:
    if not video_path.exists():
        return False
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    duration = total_frames / fps
    sample_times = np.linspace(min(0.8, duration * 0.1), max(1.0, duration * 0.85), num=8)

    best_frame = None
    best_score = -1.0
    try:
        for t_sec in sample_times:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t_sec * fps))
            ret, frame = cap.read()
            if not ret:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            brightness = float(np.mean(gray))
            if brightness < 25 or brightness > 235:
                sharpness *= 0.3
            if sharpness > best_score:
                best_score = sharpness
                best_frame = frame.copy()
    finally:
        cap.release()

    if best_frame is None:
        return False

    h, w = best_frame.shape[:2]
    clean_title = re.sub(r"[^A-Za-z0-9 .,!?&'-]", " ", (clip_title or "")).strip().upper()[:42]

    if clean_title:
        overlay = best_frame.copy()
        box_y0 = max(0, h - 280)
        box_y1 = max(box_y0 + 60, h - 130)
        cv2.rectangle(overlay, (40, box_y0), (w - 40, box_y1), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.74, best_frame, 0.26, 0, best_frame)

        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = max(0.75, min(1.35, (w - 140) / max(1, len(clean_title) * 23.0)))
        thickness = 2
        (tw, th), _ = cv2.getTextSize(clean_title, font, font_scale, thickness)
        tx = max(55, (w - tw) // 2)
        ty = box_y0 + ((box_y1 - box_y0 + th) // 2)

        cv2.putText(best_frame, clean_title, (tx + 2, ty + 2), font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(best_frame, clean_title, (tx, ty), font, font_scale, (0, 255, 255), thickness, cv2.LINE_AA)

    cv2.imwrite(str(out_jpg), best_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out_jpg.exists()


def _detect_primary_object_x(
    yolo_model,
    frame: np.ndarray,
    width: int,
    height: int,
    last_x: float | None,
) -> float | None:
    if yolo_model is None:
        return None
    try:
        results = yolo_model.predict(
            frame,
            imgsz=320,
            conf=0.35,
            classes=[0, 1, 2, 3, 5, 7],
            verbose=False,
        )
    except Exception:
        return None

    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return None

    best_score = -1.0
    best_cx = None
    frame_area = float(max(1, width * height))

    for box in results[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = float(box.conf[0].item())
        cls_id = int(box.cls[0].item())
        cx = ((x1 + x2) / 2.0) / width
        area_ratio = ((x2 - x1) * (y2 - y1)) / frame_area
        if area_ratio < 0.008:
            continue

        class_boost = 1.25 if cls_id in (2, 3, 5, 7) else 1.0
        proximity = (1.0 - min(1.0, abs(cx - last_x))) if last_x is not None else 0.7
        score = conf * (area_ratio ** 0.45) * class_boost * (0.65 + 0.35 * proximity)
        if score > best_score:
            best_score = score
            best_cx = cx

    return best_cx


def get_smart_subject_x(
    video_path: Path,
    start: float,
    end: float,
    sample_fps: int = 8,
) -> list[tuple[float, float]]:
    """
    Smoothly tracks the active speaker, person, or vehicle in standard Smart Track Crop mode.
    """
    detector_ctx = None
    if MODEL_PATH.exists():
        base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
        options = vision.FaceDetectorOptions(base_options=base_options, min_detection_confidence=0.45)
        detector_ctx = vision.FaceDetector.create_from_options(options)

    yolo_model = _get_yolo_model()
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    step_frames = max(1, int(round(fps / sample_fps)))
    dt = step_frames / fps

    start_frame = int(start * fps)
    end_frame = int(end * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    raw_points: list[tuple[float, float]] = []
    smooth_x = 0.5
    vel_x = 0.0
    last_locked_x: float | None = None
    prev_small_gray = None

    try:
        curr = start_frame
        while curr <= end_frame:
            ret, frame = cap.read()
            if not ret:
                break

            if (curr - start_frame) % step_frames == 0:
                target_x = None

                if detector_ctx is not None:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    res = detector_ctx.detect(mp_image)
                    if res.detections:
                        best_det = None
                        best_score = -1.0
                        for det in res.detections:
                            b = det.bounding_box
                            cx = (b.origin_x + b.width / 2.0) / width
                            area = float(b.width * b.height)
                            proximity = (1.0 - min(1.0, abs(cx - last_locked_x))) if last_locked_x is not None else 0.7
                            score = area * (0.65 + 0.35 * proximity)
                            if score > best_score:
                                best_score = score
                                best_det = det
                        if best_det is not None:
                            bbox = best_det.bounding_box
                            target_x = (bbox.origin_x + bbox.width / 2.0) / width

                if target_x is None and yolo_model is not None:
                    target_x = _detect_primary_object_x(yolo_model, frame, width, height, last_locked_x)

                small = cv2.resize(frame, (160, 90))
                small_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                if target_x is None and prev_small_gray is not None:
                    diff = cv2.absdiff(small_gray, prev_small_gray)
                    _, thresh = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
                    col_weights = np.sum(thresh[:, 16:144], axis=0)
                    total_weight = float(np.sum(col_weights))
                    if total_weight > 750:
                        indices = np.arange(16, 144)
                        target_x = float(np.sum(indices * col_weights) / total_weight) / 160.0
                prev_small_gray = small_gray

                if target_x is not None:
                    last_locked_x = target_x
                    desired_x = max(0.08, min(0.92, target_x))
                    error = desired_x - smooth_x
                    deadband = 0.038
                    if abs(error) <= deadband:
                        vel_x *= 0.45
                    else:
                        effective_err = error - (deadband if error > 0 else -deadband)
                        max_speed = 0.48
                        desired_vel = max(-max_speed, min(max_speed, effective_err * 3.2))
                        vel_x = (0.55 * desired_vel) + (0.45 * vel_x)
                        smooth_x = max(0.08, min(0.92, smooth_x + vel_x * dt))
                else:
                    vel_x *= 0.65
                    smooth_x += (0.5 - smooth_x) * 0.05

                rel_t = round((curr - start_frame) / fps, 3)
                raw_points.append((rel_t, round(smooth_x, 4)))

            curr += 1
    finally:
        cap.release()
        if detector_ctx is not None:
            detector_ctx.close()

    if not raw_points:
        return [(0.0, 0.5)]

    xs = [p[1] for p in raw_points]
    if len(xs) >= 5:
        kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
        padded = np.pad(xs, (2, 2), mode="edge")
        xs = np.convolve(padded, kernel, mode="valid").tolist()
        raw_points = [(raw_points[i][0], round(float(xs[i]), 4)) for i in range(len(raw_points))]

    stride = max(1, len(raw_points) // 55)
    return raw_points[::stride]


def build_pixel_crop_expr(
    trajectory: list[tuple[float, float]],
    crop_w: int,
    src_w: int,
) -> str:
    max_x = max(0, src_w - crop_w)
    if max_x == 0 or not trajectory:
        return "0"

    px_pts = []
    for t, nx in trajectory:
        px = int(round(nx * src_w - crop_w / 2.0))
        px = max(0, min(max_x, px))
        px_pts.append((t, px))

    if len(px_pts) == 1:
        return str(px_pts[0][1])

    expr = str(px_pts[-1][1])
    for i in range(len(px_pts) - 2, -1, -1):
        t0, x0 = px_pts[i]
        t1, x1 = px_pts[i + 1]
        dt = max(0.001, round(t1 - t0, 3))
        dx = x1 - x0
        if dx == 0:
            seg = f"{x0}"
        else:
            seg = f"({x0}+{dx}*((t-{t0})/{dt}))"
        expr = f"if(lt(t,{t1}),{seg},{expr})"
    return expr


# ==============================================================================
# SECTION 1: GAMING / STREAM SPLIT VIEW PIPELINE (100% ISOLATED FROM PODCAST)
# ==============================================================================

def _find_static_overlay_boxes(cap: cv2.VideoCapture, total_dur: float, width: int, height: int) -> list[tuple[int, int, int, int]]:
    if total_dur <= 2.0:
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sample_times = np.linspace(total_dur * 0.08, total_dur * 0.92, num=10)
    edge_accum = np.zeros((height, width), dtype=np.float32)
    valid = 0

    for t_sec in sample_times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t_sec * fps))
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 55, 160)
        edge_accum += (edges > 0).astype(np.float32)
        valid += 1

    if valid < 4:
        return []

    persistent = ((edge_accum / valid) >= 0.60).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed = cv2.morphologyEx(persistent, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        rx, ry, rw, rh = cv2.boundingRect(cnt)
        aspect = rw / float(max(1, rh))
        cx_norm = (rx + rw / 2.0) / width
        is_side = (cx_norm <= 0.35) or (cx_norm >= 0.65)
        if (
            is_side
            and 1.15 <= aspect <= 2.15
            and (width * 0.15) <= rw <= (width * 0.40)
            and (height * 0.15) <= rh <= (height * 0.45)
        ):
            boxes.append((rx, ry, rx + rw, ry + rh))

    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return boxes


def _refine_webcam_border(
    frame: np.ndarray,
    rough_x0: int,
    rough_y0: int,
    rough_x1: int,
    rough_y1: int,
) -> tuple[float, float, float, float]:
    h, w = frame.shape[:2]
    pad_x = int((rough_x1 - rough_x0) * 0.30)
    pad_y = int((rough_y1 - rough_y0) * 0.30)
    sx0 = max(0, rough_x0 - pad_x)
    sy0 = max(0, rough_y0 - pad_y)
    sx1 = min(w, rough_x1 + pad_x)
    sy1 = min(h, rough_y1 + pad_y)

    roi = frame[sy0:sy1, sx0:sx1]
    if roi.size == 0:
        return (rough_x0 / w, rough_y0 / h, rough_x1 / w, rough_y1 / h)

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 45, 140)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cx_mid = (rough_x0 + rough_x1) / 2.0
    cy_mid = (rough_y0 + rough_y1) / 2.0
    best_rect = None
    best_area = 0

    for cnt in contours:
        rx, ry, rw, rh = cv2.boundingRect(cnt)
        gx0, gy0, gx1, gy1 = sx0 + rx, sy0 + ry, sx0 + rx + rw, sy0 + ry + rh
        aspect = rw / float(max(1, rh))
        area = rw * rh
        if (
            1.15 <= aspect <= 2.15
            and (w * 0.14) <= rw <= (w * 0.40)
            and (h * 0.14) <= rh <= (h * 0.45)
            and (gx0 + rw * 0.12) <= cx_mid <= (gx1 - rw * 0.12)
            and (gy0 + rh * 0.12) <= cy_mid <= (gy1 - rh * 0.12)
        ):
            if area > best_area:
                best_area = area
                best_rect = (gx0, gy0, gx1, gy1)

    if best_rect is not None:
        bx0, by0, bx1, by1 = best_rect
        return (bx0 / w, by0 / h, bx1 / w, by1 / h)

    return (rough_x0 / w, rough_y0 / h, rough_x1 / w, rough_y1 / h)


def _detect_webcam_in_zones(
    frame: np.ndarray,
    detector_ctx,
    yolo_model,
) -> list[tuple[float, float, float, float]]:
    h, w = frame.shape[:2]
    zones = [
        (0.0, 0.0, 0.36, 0.44),   # Top-Left
        (0.0, 0.28, 0.36, 0.72),  # Mid-Left
        (0.0, 0.54, 0.36, 1.0),   # Bottom-Left
        (0.64, 0.0, 1.0, 0.44),   # Top-Right
        (0.64, 0.28, 1.0, 0.72),  # Mid-Right
        (0.64, 0.54, 1.0, 1.0),   # Bottom-Right
    ]
    found: list[tuple[float, float, float, float]] = []

    for zx0, zy0, zx1, zy1 in zones:
        px0, py0 = int(zx0 * w), int(zy0 * h)
        px1, py1 = int(zx1 * w), int(zy1 * h)
        crop = frame[py0:py1, px0:px1]
        if crop.size == 0:
            continue

        zone_hit = False
        if detector_ctx is not None:
            upscaled = cv2.resize(crop, (0, 0), fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
            rgb = cv2.cvtColor(upscaled, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = detector_ctx.detect(mp_image)
            if res.detections:
                uh, uw = upscaled.shape[:2]
                for det in res.detections:
                    b = det.bounding_box
                    fcx = (px0 + ((b.origin_x + b.width / 2.0) / uw) * (px1 - px0)) / w
                    fcy = (py0 + ((b.origin_y + b.height / 2.0) / uh) * (py1 - py0)) / h
                    fnw = ((b.width / uw) * (px1 - px0)) / w
                    fnh = ((b.height / uh) * (py1 - py0)) / h
                    if fnw < 0.22:
                        found.append((fcx, fcy, fnw, fnh))
                        zone_hit = True

        if not zone_hit and yolo_model is not None:
            yres = yolo_model.predict(crop, imgsz=256, conf=0.35, classes=[0], verbose=False)
            if yres and yres[0].boxes is not None and len(yres[0].boxes) > 0:
                zh, zw = crop.shape[:2]
                for box in yres[0].boxes:
                    bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                    bw_ratio = (bx2 - bx1) / float(max(1, zw))
                    bh_ratio = (by2 - by1) / float(max(1, zh))
                    if 0.28 <= bw_ratio <= 0.90 and 0.35 <= bh_ratio <= 0.95:
                        fcx = (px0 + (bx1 + bx2) / 2.0) / w
                        fcy = (py0 + by1 + (by2 - by1) * 0.35) / h
                        fnw = ((bx2 - bx1) * 0.55) / w
                        fnh = ((by2 - by1) * 0.45) / h
                        found.append((fcx, fcy, fnw, fnh))
                        break

    return found


def find_gamer_webcam_info(video_path: Path, start: float, end: float) -> dict:
    """
    Fast, cached streamer webcam locator (~1s first run, instant thereafter).
    Saves detected 4-corner webcam bounds to `webcam_cache.json` beside `source.mp4`
    so exporting clips never hangs or re-scans the entire stream.
    """
    cache_file = video_path.parent / "webcam_cache.json"
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if "cam_rect" in cached and len(cached["cam_rect"]) == 4:
                return {
                    "cam_rect": tuple(float(v) for v in cached["cam_rect"]),
                    "face_cx": float(cached.get("face_cx", 0.145)),
                    "face_cy": float(cached.get("face_cy", 0.47)),
                }
        except Exception:
            pass

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    total_dur = total_frames / fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080

    detector_ctx = None
    if MODEL_PATH.exists():
        base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
        options = vision.FaceDetectorOptions(base_options=base_options, min_detection_confidence=0.30)
        detector_ctx = vision.FaceDetector.create_from_options(options)

    yolo_model = _get_yolo_model()
    hits: list[tuple[float, float, float, float]] = []
    sample_frame = None

    try:
        # Sample 6 frames in the clip + up to 6 frames across the stream, stopping early once locked
        scan_times = list(np.linspace(start, max(start + 0.5, end - 0.15), num=6))
        if total_dur > 15.0:
            scan_times.extend(list(np.linspace(total_dur * 0.10, total_dur * 0.90, num=6)))

        for t_sec in scan_times:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t_sec * fps))
            ret, frame = cap.read()
            if not ret:
                continue
            zhits = _detect_webcam_in_zones(frame, detector_ctx, yolo_model)
            if zhits:
                hits.extend(zhits)
                if sample_frame is None:
                    sample_frame = frame.copy()
            if len(hits) >= 4:
                break
    finally:
        cap.release()
        if detector_ctx is not None:
            detector_ctx.close()

    result = {"cam_rect": (0.005, 0.34, 0.285, 0.60), "face_cx": 0.145, "face_cy": 0.47}

    if hits:
        med_cx = float(np.median([h[0] for h in hits]))
        med_cy = float(np.median([h[1] for h in hits]))
        inliers = [h for h in hits if abs(h[0] - med_cx) < 0.09 and abs(h[1] - med_cy) < 0.09]
        if inliers:
            fx = float(np.median([h[0] for h in inliers]))
            fy = float(np.median([h[1] for h in inliers]))
            fnw = float(np.median([h[2] for h in inliers]))
            fnh = float(np.median([h[3] for h in inliers]))

            est_w = max(0.22, min(0.35, fnw * 3.8))
            est_h = max(0.23, min(0.39, max(fnh * 2.8, est_w * (width / float(max(1, height))) * 0.62)))
            half_w, half_h = est_w / 2.0, est_h / 2.0
            box_cx = max(half_w, min(1.0 - half_w, fx))
            box_cy = max(half_h, min(1.0 - half_h, fy))

            rx0, ry0 = int((box_cx - half_w) * width), int((box_cy - half_h) * height)
            rx1, ry1 = int((box_cx + half_w) * width), int((box_cy + half_h) * height)
            rect = (
                _refine_webcam_border(sample_frame, rx0, ry0, rx1, ry1)
                if sample_frame is not None
                else (box_cx - half_w, box_cy - half_h, box_cx + half_w, box_cy + half_h)
            )
            result = {"cam_rect": rect, "face_cx": fx, "face_cy": fy}

    try:
        cache_file.write_text(json.dumps(result), encoding="utf-8")
    except Exception:
        pass

    return result

def _get_gameplay_subject_x(
    video_path: Path,
    start: float,
    end: float,
    cam_rect_norm: tuple[float, float, float, float],
    sample_fps: int = 8,
) -> list[tuple[float, float]]:
    yolo_model = _get_yolo_model()
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    step_frames = max(1, int(round(fps / sample_fps)))
    dt = step_frames / fps

    cx0 = int(cam_rect_norm[0] * width)
    cy0 = int(cam_rect_norm[1] * height)
    cx1 = int(cam_rect_norm[2] * width)
    cy1 = int(cam_rect_norm[3] * height)

    start_frame = int(start * fps)
    end_frame = int(end * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    raw_points: list[tuple[float, float]] = []
    smooth_x = 0.60 if cx1 < width * 0.45 else 0.5
    vel_x = 0.0
    last_locked_x: float | None = smooth_x
    prev_small_gray = None

    try:
        curr = start_frame
        while curr <= end_frame:
            ret, frame = cap.read()
            if not ret:
                break

            if (curr - start_frame) % step_frames == 0:
                masked = frame.copy()
                masked[max(0, cy0):min(height, cy1), max(0, cx0):min(width, cx1)] = 0

                target_x = None
                if yolo_model is not None:
                    target_x = _detect_primary_object_x(yolo_model, masked, width, height, last_locked_x)

                small = cv2.resize(masked, (160, 90))
                small_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                if target_x is None and prev_small_gray is not None:
                    diff = cv2.absdiff(small_gray, prev_small_gray)
                    _, thresh = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
                    col_weights = np.sum(thresh[:, 16:144], axis=0)
                    total_weight = float(np.sum(col_weights))
                    if total_weight > 750:
                        indices = np.arange(16, 144)
                        target_x = float(np.sum(indices * col_weights) / total_weight) / 160.0
                prev_small_gray = small_gray

                if target_x is not None:
                    last_locked_x = target_x
                    desired_x = max(0.15, min(0.85, target_x))
                    error = desired_x - smooth_x
                    if abs(error) <= 0.045:
                        vel_x *= 0.4
                    else:
                        eff = error - (0.045 if error > 0 else -0.045)
                        desired_vel = max(-0.40, min(0.40, eff * 3.0))
                        vel_x = (0.55 * desired_vel) + (0.45 * vel_x)
                        smooth_x = max(0.15, min(0.85, smooth_x + vel_x * dt))
                else:
                    vel_x *= 0.6
                    smooth_x += (0.60 - smooth_x) * 0.06

                rel_t = round((curr - start_frame) / fps, 3)
                raw_points.append((rel_t, round(smooth_x, 4)))

            curr += 1
    finally:
        cap.release()

    if not raw_points:
        return [(0.0, 0.60)]

    xs = [p[1] for p in raw_points]
    if len(xs) >= 5:
        kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
        padded = np.pad(xs, (2, 2), mode="edge")
        xs = np.convolve(padded, kernel, mode="valid").tolist()
        raw_points = [(raw_points[i][0], round(float(xs[i]), 4)) for i in range(len(raw_points))]

    stride = max(1, len(raw_points) // 48)
    return raw_points[::stride]


def build_game_split_filter(
    video_path: Path,
    start: float,
    end: float,
    out_w: int,
    out_h: int,
    game_layout: str = "gamer",
) -> str:
    """
    Isolated Gaming / Streamer Split View filtergraph (NEVER calls Podcast functions):
    - 'gamer': 40% Top Streamer Webcam Window (static full-bleed) + 60% Bottom Gameplay (zero peeping)
    - 'gamer_pip': Blur-Fit Full 16:9 Gameplay + Cropped Streamer Webcam Overlay in lower-left
    """
    src_w, src_h = get_video_dimensions(video_path)
    src_w -= (src_w % 2)
    src_h -= (src_h % 2)
    divider = 4

    cam_info = find_gamer_webcam_info(video_path, start, end)
    rx0, ry0, rx1, ry1 = cam_info["cam_rect"]
    cam_x = max(0, int(round(rx0 * src_w)))
    cam_y = max(0, int(round(ry0 * src_h)))
    cam_w = max(160, min(src_w - cam_x, int(round((rx1 - rx0) * src_w))))
    cam_h = max(120, min(src_h - cam_y, int(round((ry1 - ry0) * src_h))))
    cam_x -= (cam_x % 2)
    cam_y -= (cam_y % 2)
    cam_w -= (cam_w % 2)
    cam_h -= (cam_h % 2)

    if game_layout == "gamer_pip":
        pip_w = int(round(out_w * 0.48))
        pip_w -= (pip_w % 2)
        pip_h = int(round(pip_w * (cam_h / float(max(1, cam_w)))))
        pip_h -= (pip_h % 2)
        pip_x = 28
        pip_y = int(round(out_h * 0.56))

        return (
            f"[0:v]split=3[bg][fg][vcam];"
            f"[bg]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},boxblur=25:4,eq=brightness=-0.12[b];"
            f"[fg]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease[f];"
            f"[b][f]overlay=(W-w)/2:(H-h)/2[blur_game];"
            f"[vcam]crop={cam_w}:{cam_h}:{cam_x}:{cam_y},scale={pip_w}:{pip_h}:flags=lanczos,"
            f"drawbox=x=0:y=0:w={pip_w}:h={pip_h}:color=#A855F7@0.90:t=4,setsar=1[pip_cam];"
            f"[blur_game][pip_cam]overlay={pip_x}:{pip_y},setsar=1[base]"
        )

    # Default 'gamer': 40% Top Streamer Window + 60% Bottom Gameplay (ZERO peeping of streamer area)
    top_h = int(round(out_h * 0.40))
    top_h -= (top_h % 2)
    bot_h = out_h - top_h - divider
    bot_h -= (bot_h % 2)

    gp_ratio = out_w / max(1, bot_h)
    gp_crop_h = src_h
    gp_crop_w = min(src_w, int(round(gp_crop_h * gp_ratio)))
    gp_crop_w -= (gp_crop_w % 2)

    if rx1 <= 0.48:
        safe_min_x = cam_x + cam_w + 8
        if safe_min_x + gp_crop_w > src_w:
            gp_crop_w = max(320, (src_w - safe_min_x) - ((src_w - safe_min_x) % 2))
            gp_crop_h = min(src_h, int(round(gp_crop_w / max(0.5, gp_ratio))))
            gp_crop_h -= (gp_crop_h % 2)
        gp_traj = _get_gameplay_subject_x(video_path, start, end, (rx0, ry0, rx1, ry1))
        min_center_nx = (safe_min_x + gp_crop_w / 2.0) / float(src_w)
        gp_traj = [(t, max(min_center_nx, x)) for t, x in gp_traj]
    elif rx0 >= 0.52:
        safe_max_x = max(0, cam_x - 8)
        if gp_crop_w > safe_max_x:
            gp_crop_w = max(320, safe_max_x - (safe_max_x % 2))
            gp_crop_h = min(src_h, int(round(gp_crop_w / max(0.5, gp_ratio))))
            gp_crop_h -= (gp_crop_h % 2)
        gp_traj = _get_gameplay_subject_x(video_path, start, end, (rx0, ry0, rx1, ry1))
        max_center_nx = (safe_max_x - gp_crop_w / 2.0) / float(src_w)
        gp_traj = [(t, min(max_center_nx, x)) for t, x in gp_traj]
    else:
        gp_traj = _get_gameplay_subject_x(video_path, start, end, (rx0, ry0, rx1, ry1))

    gp_y = max(0, (src_h - gp_crop_h) // 2)
    gp_y -= (gp_y % 2)
    gp_x_expr = build_pixel_crop_expr(gp_traj, gp_crop_w, src_w)

    return (
        f"[0:v]split=2[vcam_src][vgame_src];"
        f"[vcam_src]crop={cam_w}:{cam_h}:{cam_x}:{cam_y},"
        f"scale={out_w}:{top_h}:force_original_aspect_ratio=increase,crop={out_w}:{top_h},setsar=1[top];"
        f"[vgame_src]crop={gp_crop_w}:{gp_crop_h}:'{gp_x_expr}':{gp_y},scale={out_w}:{bot_h}:flags=lanczos,setsar=1[bot];"
        f"color=c=#EC4899:s={out_w}x{divider}:r=30[div];"
        f"[top][div][bot]vstack=inputs=3,scale={out_w}:{out_h},setsar=1[base]"
    )


# ==============================================================================
# SECTION 2: PODCAST SPLIT VIEW PIPELINE (100% ISOLATED FROM GAMING)
# ==============================================================================

def _track_podcast_speakers(
    video_path: Path,
    start: float,
    end: float,
    sample_fps: int = 6,
) -> dict:
    """
    Live-tracks Speaker 1 (Left Half) and Speaker 2 (Right Half) across the clip using
    MediaPipe FaceDetector + YOLOv8n body detection (`classes=[0]`).
    Returns live trajectories `left_traj`, `right_traj`, and `has_two_speakers` boolean.
    """
    detector_ctx = None
    if MODEL_PATH.exists():
        base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
        options = vision.FaceDetectorOptions(base_options=base_options, min_detection_confidence=0.42)
        detector_ctx = vision.FaceDetector.create_from_options(options)

    yolo_model = _get_yolo_model()
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    step_frames = max(1, int(round(fps / sample_fps)))

    start_frame = int(start * fps)
    end_frame = int(end * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    left_raw: list[tuple[float, float]] = []
    right_raw: list[tuple[float, float]] = []
    left_hits = 0
    right_hits = 0
    dual_frames = 0

    smooth_l = 0.25
    smooth_r = 0.75

    try:
        curr = start_frame
        while curr <= end_frame:
            ret, frame = cap.read()
            if not ret:
                break

            if (curr - start_frame) % step_frames == 0:
                l_det: list[float] = []
                r_det: list[float] = []

                if detector_ctx is not None:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    res = detector_ctx.detect(mp_image)
                    if res.detections:
                        for det in res.detections:
                            b = det.bounding_box
                            cx = (b.origin_x + b.width / 2.0) / width
                            if cx < 0.48:
                                l_det.append(cx)
                            elif cx > 0.52:
                                r_det.append(cx)

                # YOLOv8n body tracking fallback/reinforcement
                if (not l_det or not r_det) and yolo_model is not None:
                    yres = yolo_model.predict(frame, imgsz=320, conf=0.38, classes=[0], verbose=False)
                    if yres and yres[0].boxes is not None:
                        for box in yres[0].boxes:
                            x1, _, x2, _ = box.xyxy[0].tolist()
                            cx = ((x1 + x2) / 2.0) / width
                            if cx < 0.47 and not l_det:
                                l_det.append(cx)
                            elif cx > 0.53 and not r_det:
                                r_det.append(cx)

                if l_det:
                    left_hits += 1
                    target_l = float(np.clip(np.mean(l_det), 0.12, 0.44))
                    smooth_l = 0.72 * smooth_l + 0.28 * target_l
                if r_det:
                    right_hits += 1
                    target_r = float(np.clip(np.mean(r_det), 0.56, 0.88))
                    smooth_r = 0.72 * smooth_r + 0.28 * target_r
                if l_det and r_det:
                    dual_frames += 1

                rel_t = round((curr - start_frame) / fps, 3)
                left_raw.append((rel_t, round(smooth_l, 4)))
                right_raw.append((rel_t, round(smooth_r, 4)))

            curr += 1
    finally:
        cap.release()
        if detector_ctx is not None:
            detector_ctx.close()

    total_sampled = max(1, len(left_raw))
    has_two = (dual_frames >= 2) or (left_hits >= max(2, total_sampled // 5) and right_hits >= max(2, total_sampled // 5))

    def _smooth_traj(pts: list[tuple[float, float]], default_x: float) -> list[tuple[float, float]]:
        if not pts:
            return [(0.0, default_x)]
        xs = [p[1] for p in pts]
        if len(xs) >= 5:
            kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
            padded = np.pad(xs, (2, 2), mode="edge")
            xs = np.convolve(padded, kernel, mode="valid").tolist()
            pts = [(pts[i][0], round(float(xs[i]), 4)) for i in range(len(pts))]
        stride = max(1, len(pts) // 48)
        return pts[::stride]

    return {
        "has_two_speakers": has_two,
        "left_traj": _smooth_traj(left_raw, 0.25),
        "right_traj": _smooth_traj(right_raw, 0.75),
    }


def _build_isolated_speaker_expr(trajectory: list[tuple[float, float]], crop_w: int, src_w: int, side: str) -> str:
    """
    Clamps live speaker tracking strictly within Left Half (`[0, src_w//2 - crop_w]`)
    or Right Half (`[src_w//2, src_w - crop_w]`) so speakers NEVER bleed into each other's panel.
    """
    half_w = src_w // 2
    if side == "left":
        min_x = 0
        max_x = max(0, half_w - crop_w)
    else:
        min_x = min(src_w - crop_w, half_w)
        max_x = max(min_x, src_w - crop_w)

    if max_x <= min_x or not trajectory:
        return str(min_x)

    px_pts = []
    for t, nx in trajectory:
        px = int(round(nx * src_w - crop_w / 2.0))
        px = max(min_x, min(max_x, px))
        px_pts.append((t, px))

    if len(px_pts) == 1:
        return str(px_pts[0][1])

    expr = str(px_pts[-1][1])
    for i in range(len(px_pts) - 2, -1, -1):
        t0, x0 = px_pts[i]
        t1, x1 = px_pts[i + 1]
        dt = max(0.001, round(t1 - t0, 3))
        dx = x1 - x0
        seg = f"{x0}" if dx == 0 else f"({x0}+{dx}*((t-{t0})/{dt}))"
        expr = f"if(lt(t,{t1}),{seg},{expr})"
    return expr


def build_pod_split_filter(
    video_path: Path,
    start: float,
    end: float,
    out_w: int,
    out_h: int,
    pod_layout: str = "pod_auto",
) -> str:
    """
    Isolated Podcast Split View filtergraph (NEVER calls Gaming functions):
    - 'pod_auto': Checks if 2 speakers are present -> 50/50 Live-Tracked Top/Bottom;
                  If NOT 2 speakers -> falls back cleanly to Smart Track Crop (no forced split!).
    - 'pod_2_top_bot': Forced 50/50 Top & Bottom Split with live face+body tracking for both speakers.
    - 'pod_3_way': 3-Way Stack -> Top Person 1 (live tracked) + Middle Full 16:9 Blur-Fit (both speakers) + Bottom Person 2 (live tracked).
    """
    src_w, src_h = get_video_dimensions(video_path)
    src_w -= (src_w % 2)
    src_h -= (src_h % 2)
    divider = 4

    track = _track_podcast_speakers(video_path, start, end)

    # 1. pod_auto: If 2 people are NOT detected, use Smart Track Crop instead of splitting
    if pod_layout == "pod_auto" and not track["has_two_speakers"]:
        crop_ratio = out_w / float(max(1, out_h))
        crop_h = src_h
        crop_w = min(src_w, int(round(crop_h * crop_ratio)))
        crop_w -= (crop_w % 2)
        traj = get_smart_subject_x(video_path, start, end)
        crop_x_expr = build_pixel_crop_expr(traj, crop_w, src_w)
        return (
            f"[0:v]crop={crop_w}:{crop_h}:'{crop_x_expr}':0,"
            f"scale={out_w}:{out_h}:flags=lanczos,setsar=1[base]"
        )

    # 2. pod_3_way: Top Person 1 + Middle Blur-Fit Wide (both speakers) + Bottom Person 2
    if pod_layout == "pod_3_way":
        tier_h = (out_h - (divider * 2)) // 3
        tier_h -= (tier_h % 2)
        rem_h = out_h - (tier_h * 2) - (divider * 2)
        rem_h -= (rem_h % 2)

        max_single_w = int(round(src_w * 0.48))
        max_single_w -= (max_single_w % 2)
        crop_h = src_h
        crop_w = max(240, max_single_w)

        top_x_expr = _build_isolated_speaker_expr(track["left_traj"], crop_w, src_w, "left")
        bot_x_expr = _build_isolated_speaker_expr(track["right_traj"], crop_w, src_w, "right")

        return (
            f"[0:v]split=4[vtop_in][vmid_bg][vmid_fg][vbot_in];"
            f"[vtop_in]crop={crop_w}:{crop_h}:'{top_x_expr}':0,scale={out_w}:{tier_h}:force_original_aspect_ratio=increase,crop={out_w}:{tier_h},setsar=1[t1];"
            f"[vmid_bg]scale={out_w}:{tier_h}:force_original_aspect_ratio=increase,crop={out_w}:{tier_h},boxblur=22:4,eq=brightness=-0.12[mb];"
            f"[vmid_fg]scale={out_w}:{tier_h}:force_original_aspect_ratio=decrease[mf];"
            f"[mb][mf]overlay=(W-w)/2:(H-h)/2,setsar=1[t2];"
            f"[vbot_in]crop={crop_w}:{crop_h}:'{bot_x_expr}':0,scale={out_w}:{rem_h}:force_original_aspect_ratio=increase,crop={out_w}:{rem_h},setsar=1[t3];"
            f"color=c=#18181B:s={out_w}x{divider}:r=30[d1];"
            f"color=c=#18181B:s={out_w}x{divider}:r=30[d2];"
            f"[t1][d1][t2][d2][t3]vstack=inputs=5,scale={out_w}:{out_h},setsar=1[base]"
        )

    # 3. 50/50 Top & Bottom Split ('pod_2_top_bot' or 'pod_auto' when 2 speakers detected)
    half_h = (out_h - divider) // 2
    half_h -= (half_h % 2)

    max_single_w = int(round(src_w * 0.48))
    max_single_w -= (max_single_w % 2)
    crop_h = src_h
    crop_w = max(240, max_single_w)

    top_x_expr = _build_isolated_speaker_expr(track["left_traj"], crop_w, src_w, "left")
    bot_x_expr = _build_isolated_speaker_expr(track["right_traj"], crop_w, src_w, "right")

    return (
        f"[0:v]split=2[vtop_in][vbot_in];"
        f"[vtop_in]crop={crop_w}:{crop_h}:'{top_x_expr}':0,scale={out_w}:{half_h}:force_original_aspect_ratio=increase,crop={out_w}:{half_h},setsar=1[top];"
        f"[vbot_in]crop={crop_w}:{crop_h}:'{bot_x_expr}':0,scale={out_w}:{half_h}:force_original_aspect_ratio=increase,crop={out_w}:{half_h},setsar=1[bot];"
        f"color=c=#18181B:s={out_w}x{divider}:r=30[div];"
        f"[top][div][bot]vstack=inputs=3,scale={out_w}:{out_h},setsar=1[base]"
    )


# ==============================================================================
# MAIN RENDER ENTRYPOINT
# ==============================================================================

class RenderCancelledError(Exception):
    """Raised when the user clicks Stop / Stop All during rendering."""


def _cap_nested_if_expr(expr: str, max_segments: int = 16) -> str:
    """
    FFmpeg's av_expr_parse fails with EINVAL (-22 / 4294967274) when a crop expression
    has >30 nested if(lt(t,...)) branches. Downsamples dense keyframe ramps to <= max_segments.
    """
    if not isinstance(expr, str) or expr.count("if(lt(t,") <= max_segments:
        return expr
    # Extract (time_threshold, start_val, delta_val) tuples from standard piecewise ramp
    segments = re.findall(
        r"if\(lt\(t,([0-9.]+)\),\(?(-?[0-9.]+)(?:\+(-?[0-9.]+)\*\(\(t-[0-9.]+\)/[0-9.]+\))?\)?",
        expr,
    )
    tail_match = re.search(r",(-?[0-9.]+)\)+$", expr)
    if len(segments) <= max_segments or not tail_match:
        return expr

    final_val = float(tail_match.group(1))
    step = max(1, (len(segments) + max_segments - 1) // max_segments)
    sampled = []
    for i in range(0, len(segments), step):
        t_end = float(segments[i][0])
        v0 = float(segments[i][1])
        next_idx = min(len(segments) - 1, i + step)
        t_next = float(segments[next_idx][0]) if i + step < len(segments) else t_end
        v1 = float(segments[next_idx][1]) if i + step < len(segments) else final_val
        sampled.append((t_next, v0, v1 - v0, t_end if i == 0 else float(segments[i - 1][0])))

    out = f"{int(round(final_val))}"
    for t_hi, v0, dv, t_lo in reversed(sampled):
        dt = max(0.1, round(t_hi - t_lo, 2))
        iv0 = int(round(v0))
        idv = int(round(dv))
        if idv == 0:
            out = f"if(lt(t,{t_hi:.2f}),{iv0},{out})"
        else:
            out = f"if(lt(t,{t_hi:.2f}),({iv0}+{idv}*((t-{t_lo:.2f})/{dt:.2f})),{out})"
    return out

def _run_ffmpeg_with_progress(
    cmd: list[str],
    total_duration: float,
    progress_cb=None,
    pct_start: float = 30.0,
    pct_end: float = 88.0,
    cancel_check=None,
    proc_register=None,
) -> None:
    """
    Executes FFmpeg with `-progress pipe:1 -nostats`, streams exact `out_time_us`
    encoding progress, and terminates FFmpeg immediately if `cancel_check()` triggers.
    """
    if cancel_check is not None and cancel_check():
        raise RenderCancelledError("Render stopped by user.")

    exec_cmd = cmd[:-1] + ["-progress", "pipe:1", "-nostats", cmd[-1]]
    proc = subprocess.Popen(
        exec_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    if proc_register is not None:
        proc_register(proc)

    last_reported = int(pct_start)
    safe_dur_us = max(1_000_000.0, float(total_duration) * 1_000_000.0)

    try:
        if proc.stdout is not None:
            for raw_line in proc.stdout:
                if cancel_check is not None and cancel_check():
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except Exception:
                        proc.kill()
                    raise RenderCancelledError("Render stopped by user.")

                line = raw_line.strip()
                if line.startswith("out_time_us="):
                    val_str = line.split("=", 1)[1].strip()
                    if val_str.isdigit():
                        ratio = max(0.0, min(1.0, int(val_str) / safe_dur_us))
                        mapped_pct = int(round(pct_start + ratio * (pct_end - pct_start)))
                        if mapped_pct > last_reported:
                            last_reported = mapped_pct
                            if progress_cb is not None:
                                progress_cb(mapped_pct, f"Encoding video ({int(round(ratio * 100))}%)...")
                elif line == "progress=end":
                    if progress_cb is not None:
                        progress_cb(int(pct_end), "Finalizing MP4 container...")

        if cancel_check is not None and cancel_check():
            proc.terminate()
            raise RenderCancelledError("Render stopped by user.")

        stderr_out = proc.stderr.read() if proc.stderr is not None else ""
        ret = proc.wait()
        if cancel_check is not None and cancel_check():
            raise RenderCancelledError("Render stopped by user.")
        if ret != 0:
            err_tail = (stderr_out or "").strip()[-600:]
            print(f"[ffmpeg-error] exit={ret} | {err_tail}", flush=True)
            raise RuntimeError(f"FFmpeg failed (exit {ret}): {err_tail}")
    finally:
        if proc_register is not None:
            proc_register(None)
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass


def render_tracked_vertical_clip(
    video_path: Path,
    ass_path: Path,
    start: float,
    end: float,
    out_path: Path,
    aspect_ratio: str = "9:16",
    framing_mode: str = "crop",
    logo_path: Path | None = None,
    wave_color: str = "yellow",
    music_path: Path | None = None,
    outro_path: Path | None = None,
    split_layout: str = "gamer",
    progress_cb=None,
    pct_start: float = 30.0,
    pct_end: float = 88.0,
    cancel_check=None,
    proc_register=None,
    blur_fg_pct: int = 45,
):
    if cancel_check is not None and cancel_check():
        raise RenderCancelledError("Render stopped by user.")
    duration = max(1.0, end - start)
    out_w, out_h = ASPECT_DIMENSIONS.get(aspect_ratio, (1080, 1920))
    video_exists = has_video_stream(video_path)
    effective_mode = framing_mode if video_exists else "audiogram"

    if progress_cb is not None:
        progress_cb(int(max(15, pct_start - 10)), "Tracking subject & building layout...")

    escaped_ass = str(ass_path).replace("\\", "/").replace(":", "\\:")
    use_logo = bool(logo_path and logo_path.exists())
    use_music = bool(music_path and music_path.exists())
    use_outro = bool(outro_path and outro_path.exists())
    wave_hex = WAVE_HEX_COLORS.get(wave_color, "0xFACC15")

    filter_chains = []
    if effective_mode == "audiogram":
        filter_chains.append(
            f"color=c=#09090B:s={out_w}x{out_h}:r=30:d={duration}[bg];"
            f"[0:a]showwaves=s={out_w}x340:mode=cline:rate=30:colors={wave_hex}[wave];"
            f"[bg][wave]overlay=0:(H-h)/2-140,setsar=1[base]"
        )
    elif effective_mode == "game_split" and aspect_ratio != "16:9":
        filter_chains.append(build_game_split_filter(video_path, start, end, out_w, out_h, game_layout=split_layout))
    elif effective_mode == "pod_split" and aspect_ratio != "16:9":
        filter_chains.append(build_pod_split_filter(video_path, start, end, out_w, out_h, pod_layout=split_layout))
    elif effective_mode == "blur_bg" and aspect_ratio != "16:9":
        pct = max(30, min(65, int(blur_fg_pct or 45)))
        fg_h = int(round(out_h * (pct / 100.0)))
        fg_h -= (fg_h % 2)
        fg_w_scaled = max(out_w, int(round(fg_h * (16.0 / 9.0))))
        fg_w_scaled -= (fg_w_scaled % 2)
        print(f"[face_cropper] blur_bg pct={pct}% -> fg={out_w}x{fg_h} (scaled {fg_w_scaled}x{fg_h})", flush=True)
        filter_chains.append(
            f"[0:v]split=2[bg][fg];"
            f"[bg]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},boxblur=35:5,eq=brightness=-0.24:saturation=0.85[b];"
            f"[fg]scale={fg_w_scaled}:{fg_h}:flags=lanczos,crop={out_w}:{fg_h}[f];"
            f"[b][f]overlay=(W-w)/2:(H-h)/2,setsar=1[base]"
        )
    else:
        src_w, src_h = get_video_dimensions(video_path)
        src_w -= (src_w % 2)
        src_h -= (src_h % 2)
        crop_ratio = out_w / out_h
        crop_h = src_h
        crop_w = min(src_w, int(round(crop_h * crop_ratio)))
        crop_w -= (crop_w % 2)

        if crop_w < src_w:
            trajectory = get_smart_subject_x(video_path, start, end)
            crop_x_expr = build_pixel_crop_expr(trajectory, crop_w, src_w)
            filter_chains.append(
                f"[0:v]crop={crop_w}:{crop_h}:'{crop_x_expr}':0,"
                f"scale={out_w}:{out_h}:flags=lanczos,setsar=1[base]"
            )
        else:
            filter_chains.append(
                f"[0:v]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease,"
                f"pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2:color=#09090B,setsar=1[base]"
            )

    if use_logo:
        filter_chains.append(
            f"[1:v]scale=170:-1[logo];"
            f"[base][logo]overlay=W-w-44:44[with_logo];"
            f"[with_logo]ass='{escaped_ass}'[v_main]"
        )
    else:
        filter_chains.append(f"[base]ass='{escaped_ass}'[v_main]")

    music_idx = 2 if use_logo else 1
    outro_idx = music_idx + (1 if use_music else 0)

    if use_music:
        filter_chains.append(
            f"[0:a]asplit=2[voice][sc];"
            f"[{music_idx}:a]aloop=loop=-1:size=2e+09,atrim=0:{duration},asetpts=PTS-STARTPTS,volume=0.22[mus];"
            f"[mus][sc]sidechaincompress=threshold=0.03:ratio=6:attack=40:release=350[ducked];"
            f"[voice][ducked]amix=inputs=2:duration=first:dropout_transition=2[a_main]"
        )
    else:
        filter_chains.append("[0:a]anull[a_main]")

    if use_outro:
        filter_chains.append(
            f"[{outro_idx}:v]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease,"
            f"pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2:color=#09090B,setsar=1,fps=30[v_outro];"
            f"[{outro_idx}:a]aformat=sample_rates=44100:channel_layouts=stereo[a_outro];"
            f"[v_main]fps=30[v_m30];"
            f"[a_main]aformat=sample_rates=44100:channel_layouts=stereo[a_m30];"
            f"[v_m30][a_m30][v_outro][a_outro]concat=n=2:v=1:a=1[outv][outa]"
        )
    else:
        filter_chains.append("[v_main]null[outv];[a_main]anull[outa]")

    filter_complex = ";".join(filter_chains)

    inputs = ["-ss", str(start), "-t", str(duration), "-i", str(video_path)]
    if use_logo:
        inputs += ["-i", str(logo_path)]
    if use_music:
        inputs += ["-i", str(music_path)]
    if use_outro:
        inputs += ["-i", str(outro_path)]

    base_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        *inputs,
        "-filter_complex", filter_complex,
        "-map", "[outv]",
        "-map", "[outa]",
    ]

    nvenc_cmd = base_cmd + [
        "-c:v", "h264_nvenc", "-preset", "p5", "-cq", "19", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out_path),
    ]
    cpu_cmd = base_cmd + [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out_path),
    ]

    if progress_cb is not None:
        progress_cb(int(pct_start), "Starting FFmpeg GPU/CPU encoder...")

    for _cmd_list in (nvenc_cmd, cpu_cmd):
        for _i, _tok in enumerate(_cmd_list):
            if isinstance(_tok, str) and "crop=" in _tok and _tok.count("if(lt(t,") > 16:
                _cmd_list[_i] = re.sub(
                    r"(crop=\d+:\d+:)'([^']+)'",
                    lambda m: f"{m.group(1)}'{_cap_nested_if_expr(m.group(2), 16)}'",
                    _tok,
                )

    try:
        _run_ffmpeg_with_progress(
            nvenc_cmd,
            duration,
            progress_cb=progress_cb,
            pct_start=pct_start,
            pct_end=pct_end,
            cancel_check=cancel_check,
            proc_register=proc_register,
        )
    except RenderCancelledError:
        raise
    except (subprocess.CalledProcessError, RuntimeError):
        _run_ffmpeg_with_progress(
            cpu_cmd,
            duration,
            progress_cb=progress_cb,
            pct_start=pct_start,
            pct_end=pct_end,
            cancel_check=cancel_check,
            proc_register=proc_register,
        )

