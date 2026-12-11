"use client";

import React, { useState, useRef, useEffect } from "react";


function getClipStartSec(c: any): number {
  if (!c) return 0;
  const raw = c.start ?? c.start_time ?? c.start_sec ?? c.begin ?? 0;
  if (typeof raw === "number" && !Number.isNaN(raw)) return raw;
  if (typeof raw === "string") {
    if (raw.includes(":")) {
      const parts = raw.split(":").map(Number);
      if (parts.length === 2 && !parts.some(Number.isNaN)) return parts[0] * 60 + parts[1];
      if (parts.length === 3 && !parts.some(Number.isNaN)) return parts[0] * 3600 + parts[1] * 60 + parts[2];
    }
    const parsed = parseFloat(raw);
    return Number.isNaN(parsed) ? 0 : parsed;
  }
  return 0;
}

function getClipVirality(c: any): number {
  if (!c) return 0;
  const val = Number(c.metrics?.virality_score ?? c.virality_score ?? 0);
  return Number.isNaN(val) ? 0 : val;
}
const API = "http://127.0.0.1:8000";

type Word = {
  word: string;
  start: number;
  end: number;
  deleted?: boolean;
};

type ClipMetrics = {
  wpm?: number;
  virality_score?: number;
  pacing_score?: number;
  hook_score?: number;
  action_intensity?: number;
  duration_sec?: number;
  best_platform?: string;
  shorts_fit?: number;
  reels_fit?: number;
  platform_reason?: string;
  aspect_ratio?: string;
  framing_mode?: string;
  [key: string]: any;
};;

type Clip = {
  start?: number;
  moment_tag?: string;
  title: string;
  start_time: number;
  end_time: number;
  hook_reason: string;
  virality_score?: number;
  rendered_url?: string;
  cover_url?: string;
  rendered_ratio?: string;
  metrics?: ClipMetrics;
};

type ProjectSummary = {
  id: string;
  folder_name?: string;
  filename: string;
  status: string;
};

const VIDEO_TYPES = [
  { value: "auto", label: "Auto Detect" },
  { value: "tutorial", label: "Tutorial / How-To" },
  { value: "interview", label: "Interview / Podcast" },
  { value: "vlog", label: "Vlog / Action" },
];

const DURATION_OPTIONS = [30, 45, 60, 90];

const GAME_SPLIT_OPTIONS = [
  { value: "gamer", label: "Gamer (40% Cam Top + 60% Game Bot)" },
  { value: "gamer_pip", label: "Gamer PiP (Blur-Fit Game + Cam)" },
];

const POD_SPLIT_OPTIONS = [
  { value: "pod_auto", label: "Auto Detect (2-Person 50/50 | 1-Person Smart Crop)" },
  { value: "pod_2_top_bot", label: "2-Way Top & Bottom (50/50 Live Tracked)" },
  { value: "pod_3_way", label: "3-Way Split (Top P1 + Mid Blur-Fit Both + Bot P2)" },
];

const HIGHLIGHT_COLORS = [
  { value: "yellow", swatch: "bg-yellow-400" },
  { value: "green", swatch: "bg-green-400" },
  { value: "cyan", swatch: "bg-cyan-400" },
  { value: "red", swatch: "bg-red-500" },
  { value: "blue", swatch: "bg-blue-500" },
];

const FONT_OPTIONS = ["Arial", "Impact", "Verdana", "Georgia"];

function formatSec(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export default function StudioPage() {
  const [health, setHealth] = useState<{ ffmpeg: boolean; ollama: boolean } | null>(null);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [projectId, setProjectId] = useState<string | null>(null);
  const [didInitialAutoLoad, setDidInitialAutoLoad] = useState<boolean>(false);
  const [importError, setImportError] = useState<string | null>(null);
  const [downloadProgress, setDownloadProgress] = useState<{ pct: number; stage: string; detail: string }>({
    pct: 0,
    stage: "",
    detail: "",
  });
  const [filename, setFilename] = useState<string>("");
  const [status, setStatus] = useState<string>("idle");
  const [detectedType, setDetectedType] = useState<string>("auto");
  const [videoUrl, setVideoUrl] = useState<string>("");
  const [fixingPreview, setFixingPreview] = useState<boolean>(false);

  async function openInExternalBrowser() {
    window.open("http://localhost:3000", "_blank", "noopener,noreferrer");
    try {
      await fetch(`${API}/api/open-browser`, { method: "POST" });
    } catch {}
  }

  async function repairPreviewVideo() {
    if (!projectId || fixingPreview) return;
    setFixingPreview(true);
    try {
      const res = await fetch(`${API}/api/projects/${projectId}/fix-preview`, { method: "POST" });
      const data = await res.json();
      if (res.ok && data.video_url) {
        setVideoUrl(data.video_url);
      } else {
        alert(data.detail || "Could not re-encode preview video.");
      }
    } catch (err) {
      console.error("Preview repair failed:", err);
    } finally {
      setFixingPreview(false);
    }
  }
  const [words, setWords] = useState<Word[]>([]);
  const [clips, setClips] = useState<Clip[]>([]);
  const [currentTime, setCurrentTime] = useState<number>(0);

  // Import & Clip Extraction
  const [youtubeUrl, setYoutubeUrl] = useState<string>("");
  const [videoType, setVideoType] = useState<string>("auto");
  const [clipCount, setClipCount] = useState<number>(6);
  const [targetDuration, setTargetDuration] = useState<number>(60);
  const [topicQuery, setTopicQuery] = useState<string>("");
  const [shuffleSeed, setShuffleSeed] = useState<number>(0);
  const [reranking, setReranking] = useState<boolean>(false);

  // Framing (Separate Game & Podcast Split Views) + Style + Brand + BG Music
  const [framingMode, setFramingMode] = useState<string>("crop");
  const [blurFgPct, setBlurFgPct] = useState<number>(45);
  const [gameSplitLayout, setGameSplitLayout] = useState<string>("gamer");
  const [podSplitLayout, setPodSplitLayout] = useState<string>("pod_auto");
  const [highlightColor, setHighlightColor] = useState<string>("yellow");
  const [fontName, setFontName] = useState<string>("Arial");
  const [uppercaseCaps, setUppercaseCaps] = useState<boolean>(false);
  const [showHookBanner, setShowHookBanner] = useState<boolean>(true);
  const [powerWords, setPowerWords] = useState<boolean>(true);
  const [hasLogo, setHasLogo] = useState<boolean>(false);
  const [useLogo, setUseLogo] = useState<boolean>(false);
  const [hasOutro, setHasOutro] = useState<boolean>(false);
  const [useOutro, setUseOutro] = useState<boolean>(false);
  const [musicTracks, setMusicTracks] = useState<string[]>([]);
  const [selectedMusic, setSelectedMusic] = useState<string>("");

  // Text Cut & Silence Removal
  const [silenceThreshold, setSilenceThreshold] = useState<number>(0.8);
  const [cleanAudio, setCleanAudio] = useState<boolean>(true);
  const [exportingCut, setExportingCut] = useState<boolean>(false);
  const [editedCutUrl, setEditedCutUrl] = useState<string | null>(null);

  // Rendering & Progress
  const [renderingIndices, setRenderingIndices] = useState<number[]>([]);
  const [renderingAll, setRenderingAll] = useState<boolean>(false);
  const [renderPct, setRenderPct] = useState<number>(0);
  const [renderStage, setRenderStage] = useState<string>("");
  const renderAbortRefs = useRef<Record<string, AbortController>>({});
  const [zipUrl, setZipUrl] = useState<string | null>(null);
  const [zipLabel, setZipLabel] = useState<string>("Download Clips (.ZIP)");
  const [exportMenuOpen, setExportMenuOpen] = useState<boolean>(false);
  const [selectMode, setSelectMode] = useState<boolean>(false);
  const [selectedClipIndices, setSelectedClipIndices] = useState<number[]>([]);
  const [clipSortMode, setClipSortMode] = useState<"virality" | "timeline">("virality");
  const [platformFilter, setPlatformFilter] = useState<"all" | "shorts" | "reels">("all");

  // AI Co-Pilot
  const [customAiPrompt, setCustomAiPrompt] = useState<string>("");
  const [timestampMenuOpen, setTimestampMenuOpen] = useState<boolean>(false);
  const [aiOutput, setAiOutput] = useState<string>("");

  function parseTimestampToSeconds(ts: string): number | null {
    const clean = ts.replace(/[\[\]]/g, "").trim();
    const parts = clean.split(":").map((n) => Number(n));
    if (parts.some((n) => Number.isNaN(n))) return null;
    if (parts.length === 2) return parts[0] * 60 + parts[1];
    if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
    return null;
  }

  function seekPreviewToTimestamp(sec: number) {
    if (!videoRef.current) return;
    videoRef.current.currentTime = Math.max(0, sec);
    videoRef.current.scrollIntoView({ behavior: "smooth", block: "nearest" });
    videoRef.current.play().catch(() => {});
  }
  const [aiLoading, setAiLoading] = useState<boolean>(false);

  const videoRef = useRef<HTMLVideoElement>(null);
  const aiAbortRef = useRef<AbortController | null>(null);
  const logoInputRef = useRef<HTMLInputElement>(null);
  const outroInputRef = useRef<HTMLInputElement>(null);
  const musicInputRef = useRef<HTMLInputElement>(null);

  const refreshProjects = async (autoLoadLatest: boolean = false) => {
    try {
      const res = await fetch(`${API}/api/projects`);
      if (res.ok) {
        const list: ProjectSummary[] = await res.json();
        setProjects(list);
        if (autoLoadLatest && list.length > 0) {
          const latestReady = list.find((p) => p.status === "ready");
          if (latestReady) {
            await loadProject(latestReady.id);
          }
        }
      }
    } catch {}
  };

  const refreshAssets = async () => {
    try {
      const [hRes, lRes, oRes, mRes] = await Promise.all([
        fetch(`${API}/api/health`),
        fetch(`${API}/api/brand-logo`),
        fetch(`${API}/api/brand-outro`),
        fetch(`${API}/api/music`),
      ]);
      if (hRes.ok) setHealth(await hRes.json());
      if (lRes.ok) {
        const d = await lRes.json();
        setHasLogo(Boolean(d.exists));
        if (d.exists) setUseLogo(true);
      }
      if (oRes.ok) {
        const d = await oRes.json();
        setHasOutro(Boolean(d.exists));
        if (d.exists) setUseOutro(true);
      }
      if (mRes.ok) {
        const d = await mRes.json();
        setMusicTracks(d.tracks || []);
      }
    } catch {}
  };

  useEffect(() => {
    refreshAssets();
    refreshProjects(true);
  }, []);

  useEffect(() => {
    if (!projectId || status === "idle" || status === "ready" || status.startsWith("error")) return;
    const timer = setInterval(async () => {
      try {
        const res = await fetch(`${API}/api/projects/${projectId}`);
        if (!res.ok) return;
        const data = await res.json();
        setStatus(data.status);
        if (data.filename) setFilename(data.filename);
        if (data.detected_type) setDetectedType(data.detected_type);
        if (typeof data.status === "string" && data.status.startsWith("error:")) {
        setStatus("idle");
        alert(data.status);
        return;
      }
      if (data.status === "ready") {
          setVideoUrl(data.video_url);
          setWords(data.words || []);
          const loadedClips = data.clips || [];
    setClips(loadedClips);
    if ([3, 6, 10, 15, 20].includes(loadedClips.length)) {
      setClipCount(loadedClips.length);
    }
          refreshProjects(true);
          clearInterval(timer);
        } else if (data.status.startsWith("error")) {
          clearInterval(timer);
        }
      } catch {}
    }, 2500);
  return () => clearInterval(timer);
  }, [projectId, status]);

  useEffect(() => {
    if (!projectId || (renderingIndices.length === 0 && !renderingAll)) return;
    const timer = setInterval(async () => {
      try {
        const res = await fetch(`${API}/api/projects/${projectId}/render-progress`);
        if (res.ok) {
          const d = await res.json();
          setRenderPct(d.pct || 0);
          setRenderStage(d.stage || "Rendering...");
        }
      } catch {}
    }, 800);
    return () => clearInterval(timer);
  }, [projectId, renderingIndices.length, renderingAll]);

  async function loadProject(id: string) {
    setDidInitialAutoLoad(true);
    setImportError(null);
    setImportError(null);
    const res = await fetch(`${API}/api/projects/${id}`);
    if (!res.ok) return;
    const data = await res.json();
    setProjectId(data.id);
    setFilename(data.filename || id);
    setStatus(data.status);
    setDetectedType(data.detected_type || "auto");
    setVideoUrl(data.video_url || "");
    setWords(data.words || []);
    const loadedClips = data.clips || [];
    setClips(loadedClips);
    if ([3, 6, 10, 15, 20].includes(loadedClips.length)) {
      setClipCount(loadedClips.length);
    }
    setEditedCutUrl(null);
    setZipUrl(null);
  }

  async function deleteProject(e: React.MouseEvent, id: string) {
    e.stopPropagation();
    await fetch(`${API}/api/projects/${id}`, { method: "DELETE" });
    if (projectId === id) {
      setProjectId(null);
      setStatus("idle");
      setWords([]);
      setClips([]);
      setVideoUrl("");
    }
    refreshProjects(true);
  }

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setStatus("Uploading media...");
    setFilename(file.name);
    setEditedCutUrl(null);
    setZipUrl(null);
    setAiOutput("");
    const form = new FormData();
    form.append("file", file);
    const res = await fetch(
      `${API}/api/upload?video_type=${videoType}&clip_count=${clipCount}&target_duration=${targetDuration}`,
      { method: "POST", body: form }
    );
    const data = await res.json();
    setProjectId(data.project_id);
    setStatus("processing");
    refreshProjects(true);
  }

  async function handleImportUrl(e?: React.FormEvent) {
    if (e) e.preventDefault();
    const exactInput = document.querySelector('input[placeholder*="YouTube"]') as HTMLInputElement | null;
    const rawTyped = (exactInput ? exactInput.value : (videoUrl || "")).trim();
    const targetUrl = rawTyped;
    if (!targetUrl) {
      setImportError("Please paste a YouTube or video link into the URL box before clicking Import URL.");
      return;
    }
    if (targetUrl.includes("127.0.0.1:8000/files/") || targetUrl.includes("localhost:8000/files/")) {
      setImportError("That is an internal local clip link. Please paste an external YouTube or video URL.");
      return;
    }

    // Lock out initial recent auto-load so this fresh download owns the workspace
    setDidInitialAutoLoad(true);
    setImportError(null);
    setImportError(null);
    setProjectId(null);
    setStatus("downloading");
    setDownloadProgress({ pct: 3, stage: "Connecting to source", detail: "Starting download..." });
    setClips([]);
    setWords([]);
    setZipUrl(null);
    setSelectedClipIndices([]);

    try {
      const res = await fetch(`${API}/api/projects/import-url`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url: targetUrl,
          youtube_url: targetUrl,
          fresh_download: true,
          request_nonce: Date.now(),
          video_type: videoType,
          clip_count: clipCount,
          target_duration: targetDuration,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        setStatus("idle");
        setImportError(data.detail || "Could not start the download. Please check the URL and try again.");
        return;
      }

      const pid = data.project_id || data.id;
      if (!pid) {
        setStatus("idle");
        setImportError("Backend did not return a project ID. Please verify the API server is running.");
        return;
      }

      setProjectId(pid); if (exactInput) exactInput.value = ""; setVideoUrl("");
      setVideoUrl(""); setYoutubeUrl("");

      const pollInterval = window.setInterval(async () => {
        try {
          const pRes = await fetch(`${API}/api/projects/${pid}`);
          if (!pRes.ok) return;
          const pData = await pRes.json();

          if (typeof pData.status === "string" && pData.status.startsWith("error:")) {
            window.clearInterval(pollInterval);
            setStatus("idle");
            setImportError(String(pData.status).replace(/^error:\s*/i, ""));
            return;
          }

          if (["downloading", "optimizing", "transcribing", "analyzing", "scoring"].includes(String(pData.status || ""))) {
            setStatus(pData.status);
            setDownloadProgress((prev) => ({
              pct: typeof pData.progress_pct === "number" ? Math.max(prev.pct, pData.progress_pct) : prev.pct,
              stage: pData.progress_stage || (pData.status === "downloading" ? "Downloading video" : "Transcribing & scoring"),
              detail: pData.progress_detail || "",
            }));
            return;
          }

          if (pData.status === "ready") {
            window.clearInterval(pollInterval);
            setDownloadProgress({ pct: 100, stage: "Complete", detail: "" });
            await loadProject(pid);
            
          }
        } catch (pollErr) {
          console.error("Polling error:", pollErr);
        }
      }, 1000);
    } catch (err) {
      console.error("Import URL failed:", err);
      setStatus("idle");
      setImportError("Cannot reach the local backend server on port 8000. Make sure Uvicorn is running.");
    }
  }

  async function uploadAsset(file: File | undefined, endpoint: string, onDone: (data: any) => void) {
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    const res = await fetch(`${API}${endpoint}`, { method: "POST", body: form });
    if (res.ok) onDone(await res.json());
  }

  async function rerankClips(overrideCount?: number, overrideDur?: number, nextSeed?: number) {
    if (!projectId) return;
    const countToUse = overrideCount ?? clipCount;
    const durToUse = overrideDur ?? targetDuration;
    const seedToUse = nextSeed !== undefined ? nextSeed : shuffleSeed;

    setReranking(true);
    setZipUrl(null);
    setSelectedClipIndices([]);
    try {
      const res = await fetch(`${API}/api/projects/${projectId}/rerank`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          clip_count: countToUse,
          target_duration: durToUse,
          topic_query: topicQuery,
          shuffle_seed: seedToUse,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        alert(data.detail || "Failed to generate requested number of clips.");
        return;
      }
      setClips(data.clips || []);
    } catch (err) {
      console.error("Rerank failed:", err);
    } finally {
      setReranking(false);
    }
  }

  async function toggleDeleteWord(index: number) {
    const updated = words.map((w, i) => (i === index ? { ...w, deleted: !w.deleted } : w));
    setWords(updated);
    if (projectId) {
      await fetch(`${API}/api/projects/${projectId}/words`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ words: updated }),
      });
    }
  }

  async function removeFillerWords() {
    const fillers = new Set(["um", "uh", "erm", "ah", "like", "you know", "basically", "literally"]);
    const updated = words.map((w) => {
      const clean = w.word.toLowerCase().replace(/[.,!?]/g, "").trim();
      return fillers.has(clean) ? { ...w, deleted: true } : w;
    });
    setWords(updated);
    if (projectId) {
      await fetch(`${API}/api/projects/${projectId}/words`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ words: updated }),
      });
    }
  }

  async function exportTextCut() {
    if (!projectId) return;
    setExportingCut(true);
    try {
      const res = await fetch(`${API}/api/projects/${projectId}/export-text-cut`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ words, silence_threshold: silenceThreshold, clean_audio: cleanAudio }),
      });
      const data = await res.json();
      setEditedCutUrl(`${data.edited_url}?t=${Date.now()}`);
    } finally {
      setExportingCut(false);
    }
  }

  async function adjustClipBoundary(idx: number, field: "start_time" | "end_time", delta: number) {
    const updated = clips.map((c, i) => {
      if (i !== idx) return c;
      const nextVal = Math.max(0, Number((c[field] + delta).toFixed(1)));
      if (field === "start_time" && nextVal >= c.end_time - 4) return c;
      if (field === "end_time" && nextVal <= c.start_time + 4) return c;
      return { ...c, [field]: nextVal, rendered_url: undefined, cover_url: undefined };
    });
    setClips(updated);
    if (projectId) {
      await fetch(`${API}/api/projects/${projectId}/clips`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ clips: updated }),
      });
    }
  }

  async function deleteClip(idx: number) {
    const updated = clips.filter((_, i) => i !== idx);
    setClips(updated);
    setZipUrl(null);
    if (projectId) {
      await fetch(`${API}/api/projects/${projectId}/clips`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ clips: updated }),
      });
    }
  }

  const activeSplitLayout =
    framingMode === "game_split" ? gameSplitLayout : framingMode === "pod_split" ? podSplitLayout : "gamer";

  function toggleClipSelection(idx: number) {
    setSelectedClipIndices((prev) =>
      prev.includes(idx) ? prev.filter((i) => i !== idx) : [...prev, idx].sort((a, b) => a - b)
    );
  }

  function stopAIContent() {
    if (aiAbortRef.current) {
      aiAbortRef.current.abort();
      aiAbortRef.current = null;
    }
    setAiLoading(false);
  }

  async function stopRenderExports() {
    Object.values(renderAbortRefs.current).forEach((ctrl) => {
      try {
        ctrl.abort();
      } catch {}
    });
    renderAbortRefs.current = {};
    setRenderingIndices([]);
    setRenderingAll(false);
    setRenderPct(0);
    setRenderStage("Stopped");

    if (projectId) {
      try {
        await fetch(`${API}/api/projects/${projectId}/cancel-render`, { method: "POST" });
      } catch {}
    }
  }

  async function renderVerticalClip(clip: Clip, idx: number, ratio: string = "9:16") {
    if (!projectId) return;
    const reqKey = `clip_${idx}`;
    const controller = new AbortController();
    renderAbortRefs.current[reqKey] = controller;

    setRenderingIndices((prev) => (prev.includes(idx) ? prev : [...prev, idx]));
    setRenderPct(5);
    setRenderStage(`Starting Clip #${idx + 1}...`);
    try {
      const res = await fetch(`${API}/api/projects/${projectId}/render-clip`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          start_time: clip.start_time,
          end_time: clip.end_time,
          clip_index: idx + 1,
          clip_title: clip.title,
          aspect_ratio: ratio,
          framing_mode: framingMode, blur_fg_pct: blurFgPct,
          split_layout: activeSplitLayout,
          use_logo: useLogo && hasLogo,
          use_outro: useOutro && hasOutro,
          music_track: selectedMusic,
          caption_style: {
            highlight_color: highlightColor,
            font_name: fontName,
            uppercase: uppercaseCaps,
            show_hook_banner: showHookBanner,
            power_words: powerWords,
          },
        }),
      });
      const data = await res.json();
      if (data?.cancelled) return;
      if (!res.ok) {
        alert(data.detail || "Clip render failed on backend.");
        return;
      }
      setClips((prev) =>
        prev.map((c, i) =>
          i === idx
            ? {
                ...c,
                rendered_url: data.clip_url,
                cover_url: data.cover_url || undefined,
                rendered_ratio: ratio,
                metrics: data.metrics,
              }
            : c
        )
      );
    } catch (err: any) {
      if (err?.name !== "AbortError") {
        console.error("Clip render error:", err);
      }
    } finally {
      delete renderAbortRefs.current[reqKey];
      setRenderingIndices((prev) => prev.filter((i) => i !== idx));
      if (Object.keys(renderAbortRefs.current).length === 0) {
        setRenderPct(0);
      }
    }
  }

  async function runZipExport(exportType: "all" | "selected") {
    if (!projectId || clips.length === 0) return;
    const targetList =
      exportType === "selected"
        ? clips
            .map((c, idx) => ({ ...c, _orig_idx: idx }))
            .filter((_, idx) => selectedClipIndices.includes(idx))
        : clips.map((c, idx) => ({ ...c, _orig_idx: idx }));

    if (targetList.length === 0) {
      alert("Select at least one clip checkbox first.");
      return;
    }

    const controller = new AbortController();
    renderAbortRefs.current["batch_zip"] = controller;

    setExportMenuOpen(false);
    setRenderingAll(true);
    setRenderPct(3);
    setRenderStage(
      exportType === "selected"
        ? `Preparing ${targetList.length} selected clip(s) for ZIP...`
        : `Preparing all ${targetList.length} clip(s) for ZIP...`
    );
    setZipUrl(null);
    try {
      const res = await fetch(`${API}/api/projects/${projectId}/render-all`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          clips: targetList,
          export_type: exportType,
          aspect_ratio: "9:16",
          framing_mode: framingMode, blur_fg_pct: blurFgPct,
          split_layout: activeSplitLayout,
          use_logo: useLogo && hasLogo,
          use_outro: useOutro && hasOutro,
          music_track: selectedMusic,
          caption_style: {
            highlight_color: highlightColor,
            font_name: fontName,
            uppercase: uppercaseCaps,
            show_hook_banner: showHookBanner,
            power_words: powerWords,
          },
        }),
      });
      const data = await res.json();
      if (data?.cancelled) return;
      if (!res.ok) {
        alert(data.detail || "ZIP export failed.");
        return;
      }
      setZipUrl(data.zip_url);
      setZipLabel(
        exportType === "selected"
          ? `Download Export Selected ZIP (${targetList.length} clips) • storage/ZIP/Export Selected`
          : `Download Export All ZIP (${targetList.length} clips) • storage/ZIP/Export All`
      );
      if (data.rendered) {
        setClips((prev) =>
          prev.map((c, i) => {
            const m = data.rendered.find((r: any) => r.index === i);
            return m
              ? { ...c, rendered_url: m.url, cover_url: m.cover_url || undefined, rendered_ratio: m.ratio, metrics: m.metrics }
              : c;
          })
        );
      }
    } catch (err: any) {
      if (err?.name !== "AbortError") {
        console.error("Batch ZIP error:", err);
      }
    } finally {
      delete renderAbortRefs.current["batch_zip"];
      setRenderingAll(false);
      if (Object.keys(renderAbortRefs.current).length === 0) {
        setRenderPct(0);
      }
    }
  }
  async function generateAIContent(promptType: string) {
    if (!projectId || !promptType.trim()) return;
    if (aiAbortRef.current) {
      aiAbortRef.current.abort();
    }
    const controller = new AbortController();
    aiAbortRef.current = controller;
    setAiLoading(true);
    try {
      const res = await fetch(`${API}/api/projects/${projectId}/ai-write`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt_type: promptType }),
        signal: controller.signal,
      });
      const data = await res.json();
      setAiOutput(data.content || "");
    } catch (err: any) {
      if (err?.name !== "AbortError") {
        console.error("AI generation failed:", err);
      }
    } finally {
      if (aiAbortRef.current === controller) {
        aiAbortRef.current = null;
        setAiLoading(false);
      }
    }
  }

  const deletedCount = words.filter((w) => w.deleted).length;

  return (
    <main className="min-h-screen bg-zinc-950 text-zinc-100 p-6">
      {/* Header matching original clean layout + all controls */}
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 pb-4 mb-6">
        <div className="flex items-center gap-3">
          <h1 className="text-xl font-bold tracking-tight">Local AI Video Studio (RTX Powered)</h1>
          {health && (
            <span className="text-xs bg-zinc-900 border border-zinc-800 px-2.5 py-1 rounded-lg text-zinc-400">
              <span className={health.ffmpeg ? "text-emerald-400" : "text-red-400"}>● FFmpeg</span>{" "}
              <span className={health.ollama ? "text-emerald-400" : "text-amber-400"}>● Ollama</span>
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {projects.length > 0 && (
            <>
              <select
                value={projectId || ""}
                onChange={(e) => e.target.value && loadProject(e.target.value)}
                className="bg-zinc-900 border border-zinc-700 rounded-lg px-2.5 py-2 text-xs text-zinc-200 max-w-[190px]"
              >
                <option value="">Recent ({projects.length})</option>
                {projects.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.filename || p.id}
                  </option>
                ))}
              </select>
              {projectId && (
                <button
                  onClick={(e) => deleteProject(e, projectId)}
                  className="bg-zinc-900 hover:bg-red-950 border border-zinc-700 text-xs px-2.5 py-2 rounded-lg text-zinc-300"
                >
                  Delete
                </button>
              )}
            </>
          )}

          <select
            value={videoType}
            onChange={(e) => setVideoType(e.target.value)}
            className="bg-zinc-900 border border-zinc-700 rounded-lg px-2.5 py-2 text-xs text-zinc-200"
          >
            {VIDEO_TYPES.map((vt) => (
              <option key={vt.value} value={vt.value}>
                {vt.label}
              </option>
            ))}
          </select>

          <select
            value={targetDuration}
            onChange={(e) => {
              const d = Number(e.target.value);
              setTargetDuration(d);
              rerankClips(clipCount, d);
            }}
            className="bg-zinc-900 border border-zinc-700 rounded-lg px-2.5 py-2 text-xs text-zinc-200"
          >
            {DURATION_OPTIONS.map((d) => (
              <option key={d} value={d}>
                ~{d}s
              </option>
            ))}
          </select>

          <select
            value={clipCount}
            disabled={reranking}
            onChange={(e) => {
              const n = Number(e.target.value);
              setClipCount(n);
              if (projectId && status === "ready") {
                rerankClips(n, targetDuration);
              }
            }}
            className="bg-zinc-900 border border-zinc-700 rounded-lg px-2.5 py-2 text-xs text-zinc-200 disabled:opacity-50"
          >
            {[3, 6, 10, 15, 20].map((n) => (
              <option key={n} value={n}>
                {n} Clips
              </option>
            ))}
          </select>

          <div className="flex items-center bg-zinc-900 border border-zinc-700 rounded-lg overflow-hidden">
            <input
              type="text"
              value={youtubeUrl}
              onChange={(e) => setYoutubeUrl(e.target.value)}
              placeholder="YouTube / Media URL..."
              className="bg-transparent px-3 py-2 text-xs w-48 focus:outline-none"
            />
            <button type="button"
              onClick={handleImportUrl}
              className="bg-zinc-800 hover:bg-zinc-700 px-3 py-2 text-xs font-medium border-l border-zinc-700"
            >Import URL</button>
          </div>

          <label className="bg-blue-600 hover:bg-blue-500 px-4 py-2 rounded-lg text-sm font-medium cursor-pointer">
            Upload Media
            <input type="file" accept="video/*,audio/*" onChange={handleUpload} className="hidden" />
          </label>
        </div>
      </header>
      {["downloading", "optimizing", "transcribing", "analyzing", "scoring"].includes(status) && (
        <div className="mx-4 mt-3 px-4 py-3 rounded-lg bg-zinc-900/95 border border-indigo-500/40 text-xs space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="inline-block w-2 h-2 rounded-full bg-indigo-400 animate-ping" />
              <span className="font-semibold text-indigo-200">
                {downloadProgress.stage || (status === "downloading" ? "Downloading video..." : "Processing video...")}
              </span>
              {downloadProgress.detail && (
                <span className="text-zinc-400">({downloadProgress.detail})</span>
              )}
            </div>
            <span className="font-mono font-semibold text-indigo-300">{downloadProgress.pct}%</span>
          </div>
          <div className="w-full h-2 rounded-full bg-zinc-800 overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-indigo-500 via-blue-500 to-emerald-400 transition-all duration-300 ease-out"
              style={{ width: `${Math.max(4, Math.min(100, downloadProgress.pct))}%` }}
            />
          </div>
        </div>
      )}
      {importError && (
        <div className="mx-4 mt-3 px-4 py-2.5 rounded-lg bg-red-950/80 border border-red-700/70 text-red-200 text-xs flex items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-red-400">Import Error:</span>
            <span>{importError}</span>
          </div>
          <button
            type="button"
            onClick={() => setImportError(null)}
            className="px-2 py-0.5 rounded bg-red-900/60 hover:bg-red-800 text-red-100 text-[11px] font-medium shrink-0"
          >
            Dismiss
          </button>
        </div>
      )}

      {status !== "idle" && status !== "ready" && (
        <div className="p-8 mb-6 text-center border border-zinc-800 rounded-xl bg-zinc-900">
          <p className="text-base font-medium animate-pulse text-indigo-300">
            {filename ? `${filename}: ` : ""}{status}
          </p>
        </div>
      )}

      {status === "ready" && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* LEFT (7 cols): Video Player + Framing/Split Controls + Text-Based Editor */}
          <div className="lg:col-span-7 space-y-4">
            {videoUrl ? (
              <div className="space-y-1.5">
                <video
                  ref={videoRef}
                  src={videoUrl || undefined}
                  controls
                  playsInline
                  preload="metadata"
                  onLoadedMetadata={(e) => {
                    if (e.currentTarget.videoWidth === 0) {
                      repairPreviewVideo();
                    }
                  }}
                  onError={() => repairPreviewVideo()}
                  className="w-full rounded-xl bg-black border border-zinc-800 aspect-video"
                  style={framingMode === "fit" ? { height: `%` } : undefined}
                />
                <div className="flex items-center justify-between text-[11px] text-zinc-500 px-1">
                  <span>
                    {fixingPreview
                      ? "Converting video stream to H.264 (yuv420p) for VS Code preview..."
                      : "Black video in VS Code preview?"}
                  </span>
                  <button
                    type="button"
                    disabled={fixingPreview}
                    onClick={repairPreviewVideo}
                    className="text-indigo-400 hover:underline disabled:opacity-50 font-medium"
                  >
                    {fixingPreview ? "Converting..." : "Fix Black Video"}
                  </button>
                </div>
              </div>
            ) : (
              <div className="w-full aspect-video rounded-xl bg-zinc-950 border border-zinc-800 flex flex-col items-center justify-center text-center p-6 space-y-2">
                <p className="text-sm font-medium text-zinc-300">No playable source video URL found for this project</p>
                <p className="text-xs text-zinc-500">Check that the media file exists inside backend/storage or repair its codec below.</p>
                <button
                  type="button"
                  disabled={fixingPreview}
                  onClick={repairPreviewVideo}
                  className="px-3 py-1.5 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 rounded text-xs font-medium text-white"
                >
                  {fixingPreview ? "Converting to H.264/AAC..." : "Repair Video Preview"}
                </button>
              </div>
            )}

            {/* Framing Mode (Separate Game Split View & Pod Split View) + Caption/Brand Bar */}
            <div className="p-3 bg-zinc-900 border border-zinc-800 rounded-xl space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-zinc-800">
                <span className="text-xs font-semibold text-zinc-400">Framing:</span>
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setFramingMode("crop")}
                    className={`px-2.5 py-1 rounded text-xs font-medium border ${
                      framingMode === "crop"
                        ? "bg-indigo-600 border-indigo-400 text-white"
                        : "bg-zinc-950 border-zinc-700 text-zinc-400"
                    }`}
                  >
                    Smart Track Crop
                  </button>
                  <button
                    type="button"
                    onClick={() => setFramingMode("blur_bg")}
                    className={`px-2.5 py-1 rounded text-xs font-medium border ${
                      framingMode === "blur_bg"
                        ? "bg-indigo-600 border-indigo-400 text-white"
                        : "bg-zinc-950 border-zinc-700 text-zinc-400"
                    }`}
                  >
                    Fit Full (Blur BG)
                  </button>
                  {framingMode === "blur_bg" && (
                    <select
                      value={blurFgPct}
                      onChange={(e) => setBlurFgPct(Number(e.target.value))}
                      title="Sharp Foreground Screen Share"
                      className="px-2 py-1 rounded bg-zinc-900 border border-indigo-500/60 text-zinc-100 text-xs focus:outline-none focus:border-indigo-400"
                    >
                      <option value={65}>65% Tall Portrait (1080?1248)</option>
                      <option value={60}>60% Close-Up (1080?1152)</option>
                      <option value={56}>56% Square Viral (1080?1080)</option>
                      <option value={45}>45% Balanced (1080?864)</option>
                      <option value={42}>42% Subtle Zoom (1080?806)</option>
                      <option value={32}>32% Full Width (No Crop)</option>
                    </select>
                  )}
                  <button
                    type="button"
                    onClick={() => setFramingMode("game_split")}
                    className={`px-2.5 py-1 rounded text-xs font-medium border ${
                      framingMode === "game_split"
                        ? "bg-pink-600 border-pink-400 text-white"
                        : "bg-zinc-950 border-zinc-700 text-zinc-300 hover:border-pink-500/60"
                    }`}
                  >
                    Game Split View
                  </button>
                  <button
                    type="button"
                    onClick={() => setFramingMode("pod_split")}
                    className={`px-2.5 py-1 rounded text-xs font-medium border ${
                      framingMode === "pod_split"
                        ? "bg-emerald-600 border-emerald-400 text-white"
                        : "bg-zinc-950 border-zinc-700 text-zinc-300 hover:border-emerald-500/60"
                    }`}
                  >
                    Pod Split View
                  </button>
                  <button
                    type="button"
                    onClick={() => setFramingMode("audiogram")}
                    className={`px-2.5 py-1 rounded text-xs font-medium border ${
                      framingMode === "audiogram"
                        ? "bg-indigo-600 border-indigo-400 text-white"
                        : "bg-zinc-950 border-zinc-700 text-zinc-400"
                    }`}
                  >
                    Audiogram Wave
                  </button>
                </div>
              </div>

              {/* Isolated Game Split View Options */}
              {framingMode === "game_split" && (
                <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-zinc-800">
                  <span className="text-xs text-pink-300 font-medium">Game Split Layout:</span>
                  <div className="flex flex-wrap gap-1.5">
                    {GAME_SPLIT_OPTIONS.map((opt) => (
                      <button
                        key={opt.value}
                        type="button"
                        onClick={() => setGameSplitLayout(opt.value)}
                        className={`px-2.5 py-1 rounded text-xs font-medium border ${
                          gameSplitLayout === opt.value
                            ? "bg-pink-600 border-pink-400 text-white"
                            : "bg-zinc-950 border-zinc-700 text-zinc-300"
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* Isolated Pod Split View Options */}
              {framingMode === "pod_split" && (
                <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-zinc-800">
                  <span className="text-xs text-emerald-300 font-medium">Podcast Split Layout:</span>
                  <div className="flex flex-wrap gap-1.5">
                    {POD_SPLIT_OPTIONS.map((opt) => (
                      <button
                        key={opt.value}
                        type="button"
                        onClick={() => setPodSplitLayout(opt.value)}
                        className={`px-2.5 py-1 rounded text-xs font-medium border ${
                          podSplitLayout === opt.value
                            ? "bg-emerald-600 border-emerald-400 text-white"
                            : "bg-zinc-950 border-zinc-700 text-zinc-300"
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* Captions, Brand Kit & BG Music Row */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5">
                  {HIGHLIGHT_COLORS.map((c) => (
                    <button
                      key={c.value}
                      type="button"
                      onClick={() => setHighlightColor(c.value)}
                      className={`h-4 w-4 rounded-full ${c.swatch} border ${
                        highlightColor === c.value ? "border-white scale-110" : "border-transparent opacity-70"
                      }`}
                    />
                  ))}
                  <select
                    value={fontName}
                    onChange={(e) => setFontName(e.target.value)}
                    className="ml-1 bg-zinc-950 border border-zinc-700 rounded px-2 py-1 text-xs"
                  >
                    {FONT_OPTIONS.map((f) => (
                      <option key={f} value={f}>
                        {f}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <label className="flex items-center gap-1 cursor-pointer">
                    <input type="checkbox" checked={showHookBanner} onChange={(e) => setShowHookBanner(e.target.checked)} />
                    Hook
                  </label>
                  <label className="flex items-center gap-1 cursor-pointer">
                    <input type="checkbox" checked={powerWords} onChange={(e) => setPowerWords(e.target.checked)} />
                    Pop
                  </label>
                  <label className="flex items-center gap-1 cursor-pointer">
                    <input type="checkbox" checked={uppercaseCaps} onChange={(e) => setUppercaseCaps(e.target.checked)} />
                    CAPS
                  </label>

                  <input
                    ref={logoInputRef}
                    type="file"
                    accept="image/*"
                    onChange={(e) => uploadAsset(e.target.files?.[0], "/api/brand-logo", () => { setHasLogo(true); setUseLogo(true); })}
                    className="hidden"
                  />
                  <button
                    type="button"
                    onClick={() => (hasLogo ? setUseLogo(!useLogo) : logoInputRef.current?.click())}
                    className={`px-2 py-1 rounded border ${useLogo && hasLogo ? "bg-indigo-600/30 border-indigo-500 text-indigo-200" : "bg-zinc-950 border-zinc-700 text-zinc-400"}`}
                  >
                    {hasLogo ? (useLogo ? "Logo: ON" : "Logo: OFF") : "+ Logo"}
                  </button>

                  <input
                    ref={outroInputRef}
                    type="file"
                    accept="video/*"
                    onChange={(e) => uploadAsset(e.target.files?.[0], "/api/brand-outro", () => { setHasOutro(true); setUseOutro(true); })}
                    className="hidden"
                  />
                  <button
                    type="button"
                    onClick={() => (hasOutro ? setUseOutro(!useOutro) : outroInputRef.current?.click())}
                    className={`px-2 py-1 rounded border ${useOutro && hasOutro ? "bg-emerald-600/30 border-emerald-500 text-emerald-200" : "bg-zinc-950 border-zinc-700 text-zinc-400"}`}
                  >
                    {hasOutro ? (useOutro ? "Outro: ON" : "Outro: OFF") : "+ Outro"}
                  </button>

                  <select
                    value={selectedMusic}
                    onChange={(e) => setSelectedMusic(e.target.value)}
                    className="bg-zinc-950 border border-zinc-700 rounded px-2 py-1 max-w-[130px]"
                  >
                    <option value="">No BG Music</option>
                    {musicTracks.map((t) => (
                      <option key={t} value={t}>
                        {t}
                      </option>
                    ))}
                  </select>
                  <input
                    ref={musicInputRef}
                    type="file"
                    accept="audio/*"
                    onChange={(e) => uploadAsset(e.target.files?.[0], "/api/music", (d) => { setMusicTracks(d.tracks || []); if (d.uploaded) setSelectedMusic(d.uploaded); })}
                    className="hidden"
                  />
                  <button
                    type="button"
                    onClick={() => musicInputRef.current?.click()}
                    className="bg-zinc-950 hover:bg-zinc-800 border border-zinc-700 px-2 py-1 rounded"
                  >
                    +MP3
                  </button>
                </div>
              </div>
            </div>

            {/* Text-Based Editor Controls */}
            <div className="flex flex-wrap justify-between items-center gap-2">
              <span className="text-xs text-zinc-400">
                Click word to seek • Double-click to cut ({deletedCount} cut)
              </span>
              <div className="flex flex-wrap items-center gap-2">
                <a href={`${API}/api/projects/${projectId}/export-subtitles/srt`} download="transcript.srt" className="bg-zinc-800 hover:bg-zinc-700 px-2 py-1 rounded text-xs">
                  .SRT
                </a>
                <a href={`${API}/api/projects/${projectId}/export-subtitles/vtt`} download="transcript.vtt" className="bg-zinc-800 hover:bg-zinc-700 px-2 py-1 rounded text-xs">
                  .VTT
                </a>
                <button
                  onClick={removeFillerWords}
                  className="bg-amber-600/20 border border-amber-500/40 text-amber-300 px-2.5 py-1 rounded text-xs"
                >
                  Cut Fillers
                </button>
                <label className="flex items-center gap-1 text-xs text-zinc-400">
                  Gap&gt;{silenceThreshold}s
                  <input
                    type="range"
                    min="0.3"
                    max="2.5"
                    step="0.1"
                    value={silenceThreshold}
                    onChange={(e) => setSilenceThreshold(parseFloat(e.target.value))}
                    className="w-16 accent-indigo-500"
                  />
                </label>
                <label className="flex items-center gap-1 text-xs text-zinc-300">
                  <input type="checkbox" checked={cleanAudio} onChange={(e) => setCleanAudio(e.target.checked)} />
                  Polish Audio
                </label>
                <button
                  onClick={exportTextCut}
                  disabled={exportingCut}
                  className="bg-emerald-600 hover:bg-emerald-500 disabled:opacity-40 px-3 py-1.5 rounded-lg text-xs font-semibold"
                >
                  {exportingCut ? "Stitching..." : "Render Text Cuts"}
                </button>
              </div>
            </div>

            {editedCutUrl && (
              <a href={editedCutUrl} target="_blank" rel="noreferrer" className="block text-xs text-emerald-400 underline">
                Download Edited Clean Video (.mp4)
              </a>
            )}

            <div className="p-4 bg-zinc-900 border border-zinc-800 rounded-xl max-h-80 overflow-y-auto leading-relaxed text-sm">
              {words.map((w, idx) => {
                const active = currentTime >= w.start && currentTime <= w.end;
                return (
                  <span
                    key={idx}
                    onClick={() => {
                      if (videoRef.current) videoRef.current.currentTime = w.start;
                    }}
                    onDoubleClick={() => toggleDeleteWord(idx)}
                    className={`cursor-pointer px-1 rounded select-none ${
                      w.deleted
                        ? "line-through text-red-400/60 bg-red-950/30"
                        : active
                        ? "bg-yellow-400 text-black font-semibold"
                        : "hover:bg-zinc-800"
                    }`}
                  >
                    {w.word}{" "}
                  </span>
                );
              })}
            </div>
          </div>

          {/* RIGHT (5 cols): Viral 9:16 Clips + AI Content Repurposer */}
          <div className="lg:col-span-5 space-y-6">
            <section className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="font-semibold text-sm uppercase tracking-wider text-zinc-400">
                  AI Viral Clips ({clips.length})
                </h2>
                <div className="flex items-center gap-1.5">
                  <button
                    onClick={() => {
                      const next = shuffleSeed + 1;
                      setShuffleSeed(next);
                      rerankClips(clipCount, targetDuration, next);
                    }}
                    disabled={reranking}
                    title="Re-scan timeline with a fresh seed to generate new clips"
                    className="px-2.5 py-1 bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 rounded text-xs border border-zinc-700"
                  >
                    {reranking ? "Refreshing..." : "Refresh Clips"}
                  </button>
                  <button
                    onClick={() => {
                      const nextCount = Math.min(20, clipCount + 3);
                      setClipCount(nextCount);
                      rerankClips(nextCount, targetDuration, shuffleSeed);
                    }}
                    disabled={reranking}
                    title="Expand clip count (+3 clips)"
                    className="px-2.5 py-1 bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 rounded text-xs"
                  >
                    {reranking ? "Finding..." : "Find More"}
                  </button>
                  <div className="relative">
                    {renderingAll ? (
                      <button
                        type="button"
                        onClick={stopRenderExports}
                        title="Stop batch ZIP export immediately"
                        className="px-2.5 py-1 bg-red-600 hover:bg-red-500 text-white rounded text-xs font-semibold flex items-center gap-1"
                      >
                        Stop All ({renderPct}%)
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setExportMenuOpen((o) => !o)}
                        disabled={clips.length === 0}
                        className="px-2.5 py-1 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 rounded text-xs font-semibold flex items-center gap-1"
                      >
                        Export ▾
                      </button>
                    )}
                    {exportMenuOpen && !renderingAll && (
                      <div className="absolute right-0 mt-1 w-44 bg-zinc-900 border border-zinc-700 rounded-lg shadow-xl z-30 py-1 text-xs">
                        <button
                          type="button"
                          onClick={() => {
                            setSelectMode(false);
                            runZipExport("all");
                          }}
                          className="w-full text-left px-3 py-1.5 hover:bg-zinc-800 text-zinc-100 font-medium"
                        >
                          Export All (ZIP)
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setExportMenuOpen(false);
                            setSelectMode((prev) => {
                              const next = !prev;
                              if (next && selectedClipIndices.length === 0) {
                                setSelectedClipIndices(clips.map((_, i) => i));
                              }
                              return next;
                            });
                          }}
                          className="w-full text-left px-3 py-1.5 hover:bg-zinc-800 text-emerald-300 font-medium border-t border-zinc-800"
                        >
                          {selectMode ? "Done Selecting" : "Export Selected..."}
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              </div>

              {(renderingIndices.length > 0 || renderingAll) && (
                <div className="bg-zinc-950 border border-indigo-500/40 rounded-lg p-2 text-xs text-indigo-300 space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate">{renderStage}</span>
                    <div className="flex items-center gap-2 shrink-0">
                      <span className="font-mono font-semibold">{renderPct}%</span>
                      <button
                        type="button"
                        onClick={stopRenderExports}
                        className="px-2 py-0.5 bg-red-600 hover:bg-red-500 text-white rounded text-[11px] font-semibold transition"
                      >
                        {renderingAll || renderingIndices.length > 1 ? "Stop All" : "Stop"}
                      </button>
                    </div>
                  </div>
                  <div className="w-full h-1.5 bg-zinc-800 rounded-full overflow-hidden">
                    <div className="h-full bg-indigo-500 transition-all" style={{ width: `${Math.max(8, renderPct)}%` }} />
                  </div>
                </div>
              )}

              <div className="flex gap-1.5">
                <input
                  type="text"
                  value={topicQuery}
                  onChange={(e) => setTopicQuery(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && rerankClips()}
                  placeholder="Search clips by keyword..."
                  className="flex-1 bg-zinc-950 border border-zinc-800 rounded px-2.5 py-1.5 text-xs focus:outline-none"
                />
                <button onClick={() => rerankClips()} className="px-3 py-1.5 bg-zinc-800 hover:bg-zinc-700 rounded text-xs">
                  Find
                </button>
              </div>

              {selectMode && (
                <div className="flex items-center justify-between gap-2 bg-zinc-950 border border-emerald-500/40 rounded-lg px-2.5 py-1.5 text-xs">
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setSelectedClipIndices(clips.map((_, i) => i))}
                      className="text-zinc-300 hover:text-white underline"
                    >
                      All
                    </button>
                    <button
                      type="button"
                      onClick={() => setSelectedClipIndices([])}
                      className="text-zinc-400 hover:text-white underline"
                    >
                      None
                    </button>
                    <span className="text-zinc-400">({selectedClipIndices.length} checked)</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      disabled={renderingAll || selectedClipIndices.length === 0}
                      onClick={() => runZipExport("selected")}
                      className="bg-emerald-600 hover:bg-emerald-500 disabled:opacity-40 text-white px-2.5 py-1 rounded font-semibold"
                    >
                      Export Selected ({selectedClipIndices.length})
                    </button>
                    <button
                      type="button"
                      onClick={() => setSelectMode(false)}
                      className="text-zinc-500 hover:text-zinc-300 px-1"
                    >
                      ✕
                    </button>
                  </div>
                </div>
              )}

              {zipUrl && (
                <a href={zipUrl} className="block text-center py-1.5 px-2 bg-emerald-600/20 border border-emerald-500/40 text-emerald-300 rounded text-[11px] font-medium">
                  {zipLabel}
                </a>
              )}

              <div className="space-y-3 max-h-[540px] overflow-y-auto pr-1">
                {clips.length > 0 && (
              <div className="flex flex-wrap items-center justify-between gap-2 pb-2 mb-2 border-b border-zinc-800/80 text-[11px]">
                <div className="flex items-center gap-1">
                  <span className="text-zinc-400 mr-1">Sort:</span>
                  <button
                    type="button"
                    onClick={() => setClipSortMode("virality")}
                    className={`px-2 py-0.5 rounded border transition ${
                      clipSortMode === "virality"
                        ? "bg-indigo-600/30 border-indigo-500 text-indigo-200 font-semibold"
                        : "bg-zinc-900 border-zinc-800 text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    Top Virality
                  </button>
                  <button
                    type="button"
                    onClick={() => setClipSortMode("timeline")}
                    className={`px-2 py-0.5 rounded border transition ${
                      clipSortMode === "timeline"
                        ? "bg-indigo-600/30 border-indigo-500 text-indigo-200 font-semibold"
                        : "bg-zinc-900 border-zinc-800 text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    Timeline
                  </button>
                </div>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() => setPlatformFilter("all")}
                    className={`px-2 py-0.5 rounded border transition ${
                      platformFilter === "all"
                        ? "bg-zinc-700 border-zinc-600 text-white font-semibold"
                        : "bg-zinc-900 border-zinc-800 text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    All ({clips.length})
                  </button>
                  <button
                    type="button"
                    onClick={() => setPlatformFilter("shorts")}
                    className={`px-2 py-0.5 rounded border transition ${
                      platformFilter === "shorts"
                        ? "bg-red-500/20 border-red-500/50 text-red-200 font-semibold"
                        : "bg-zinc-900 border-zinc-800 text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    YT Shorts
                  </button>
                  <button
                    type="button"
                    onClick={() => setPlatformFilter("reels")}
                    className={`px-2 py-0.5 rounded border transition ${
                      platformFilter === "reels"
                        ? "bg-pink-500/20 border-pink-500/50 text-pink-200 font-semibold"
                        : "bg-zinc-900 border-zinc-800 text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    IG Reels
                  </button>
                </div>
              </div>
            )}
            {clips
              .map((c, originalIdx) => ({
                clip: c,
                idx: originalIdx,
                startSec: getClipStartSec(c),
                scoreVal: getClipVirality(c),
              }))
              .filter(({ clip }) => {
                if (platformFilter === "all") return true;
                const best = String(clip.metrics?.best_platform || "").toLowerCase();
                if (platformFilter === "shorts") return best.includes("shorts");
                if (platformFilter === "reels") return best.includes("reels");
                return true;
              })
              .sort((a, b) => {
                if (clipSortMode === "timeline") {
                  if (a.startSec !== b.startSec) return a.startSec - b.startSec;
                  return a.idx - b.idx;
                }
                if (b.scoreVal !== a.scoreVal) return b.scoreVal - a.scoreVal;
                return a.startSec - b.startSec;
              })
              .map(({ clip, idx }) => (
                  <div key={`${clipSortMode}-${idx}-${getClipStartSec(clip)}`} className="p-3 bg-zinc-950 rounded-lg border border-zinc-800 space-y-2">
                    <div className="flex justify-between items-start gap-2">
                      <h3 className="font-medium text-sm">
                        #{idx + 1} {clip.title}
                      </h3>
                      <div className="flex items-center gap-1.5 shrink-0">
                        {selectMode && (
                          <input
                            type="checkbox"
                            checked={selectedClipIndices.includes(idx)}
                            onChange={() => toggleClipSelection(idx)}
                            title="Select clip for ZIP export"
                            className="h-3.5 w-3.5 accent-emerald-500 cursor-pointer"
                          />
                        )}
                        {clip.virality_score && (
                          <span className="text-[11px] bg-indigo-500/20 text-indigo-300 px-1.5 py-0.5 rounded font-semibold">
                            Clip {idx + 1}/{clips.length} • ★ {(clip.metrics?.virality_score ?? clip.virality_score ?? 7.5).toFixed(1)}/10 • {clip.metrics?.best_platform === "Instagram Reels" ? "IG Reels" : "YT Shorts"}
                          </span>
                        )}
                        <button onClick={() => deleteClip(idx)} className="text-zinc-500 hover:text-red-400 text-xs">
                          ✕
                        </button>
                      </div>
                    </div>

                    <div className="flex items-center justify-between text-xs text-zinc-400 bg-zinc-900 px-2 py-1 rounded">
                      <div className="flex items-center gap-1">
                        <button onClick={() => adjustClipBoundary(idx, "start_time", -1)} className="px-1 bg-zinc-800 rounded">-1s</button>
                        <span>{formatSec(clip.start_time)}</span>
                        <button onClick={() => adjustClipBoundary(idx, "start_time", 1)} className="px-1 bg-zinc-800 rounded">+1s</button>
                      </div>
                      <span>–</span>
                      <div className="flex items-center gap-1">
                        <button onClick={() => adjustClipBoundary(idx, "end_time", -1)} className="px-1 bg-zinc-800 rounded">-1s</button>
                        <span>{formatSec(clip.end_time)}</span>
                        <button onClick={() => adjustClipBoundary(idx, "end_time", 1)} className="px-1 bg-zinc-800 rounded">+1s</button>
                      </div>
                      <button
                        onClick={() => {
                          if (videoRef.current) {
                            videoRef.current.currentTime = clip.start_time;
                            videoRef.current.play().catch(() => {});
                          }
                        }}
                        className="text-indigo-400 hover:underline"
                      >
                        Preview
                      </button>
                    </div>

                    <p className="text-xs text-zinc-400">{clip.hook_reason}</p>

                    <div className="flex gap-1.5">
                      {renderingIndices.includes(idx) ? (
                        <button
                          type="button"
                          onClick={stopRenderExports}
                          className="flex-1 py-1.5 bg-red-600 hover:bg-red-500 text-white rounded text-xs font-semibold transition"
                        >
                          {renderingIndices.length > 1 ? `Stop All (${renderPct}%)` : `Stop (${renderPct}%)`}
                        </button>
                      ) : (
                        <button
                          type="button"
                          onClick={() => renderVerticalClip(clip, idx, "9:16")}
                          className="flex-1 py-1.5 bg-indigo-600 hover:bg-indigo-500 rounded text-xs font-medium"
                        >
                          Export 9:16 Captioned Clip
                        </button>
                      )}
                      <button onClick={() => renderVerticalClip(clip, idx, "1:1")} className="px-2 py-1.5 bg-zinc-800 hover:bg-zinc-700 rounded text-xs">
                        1:1
                      </button>
                      <button onClick={() => renderVerticalClip(clip, idx, "4:5")} className="px-2 py-1.5 bg-zinc-800 hover:bg-zinc-700 rounded text-xs">
                        4:5
                      </button>
                      <button onClick={() => renderVerticalClip(clip, idx, "16:9")} className="px-2 py-1.5 bg-zinc-800 hover:bg-zinc-700 rounded text-xs">
                        16:9
                      </button>
                    </div>

                    {clip.rendered_url && (
                      <div className="space-y-2 pt-1">
                        <video src={clip.rendered_url} controls className="w-48 mx-auto rounded-lg" />
                        <div className="flex justify-center gap-3 text-xs">
                          <a href={clip.rendered_url} target="_blank" rel="noreferrer" className="text-emerald-400 underline">
                            Download .MP4
                          </a>
                          {clip.cover_url && (
                            <a href={clip.cover_url} target="_blank" rel="noreferrer" className="text-amber-300 underline">
                              Cover .JPG
                            </a>
                          )}
                        </div>
                      </div>
                    )}

                    {clip.metrics && (
                        <div className="bg-zinc-950/90 border border-zinc-800 rounded-lg p-2.5 space-y-2 text-[11px]">
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-semibold text-zinc-200">
                              🎮 {clip.metrics.moment_tag || clip.moment_tag || "Viral Moment"}
                            </span>
                            <span className="px-2 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 font-semibold">
                              Best: {clip.metrics.best_platform || "YouTube Shorts"}
                            </span>
                          </div>
                          <div className="grid grid-cols-4 gap-1.5 text-center">
                            <div className="bg-zinc-900 rounded p-1.5">
                              <div className="text-[10px] text-zinc-400">Virality</div>
                              <div className="font-bold text-indigo-300">
                                {clip.metrics.virality_score ?? clip.virality_score}/10
                              </div>
                            </div>
                            <div className="bg-zinc-900 rounded p-1.5">
                              <div className="text-[10px] text-zinc-400">YT Shorts</div>
                              <div className="font-bold text-red-300">
                                {clip.metrics.shorts_fit ?? clip.metrics.hook_score ?? 85}%
                              </div>
                            </div>
                            <div className="bg-zinc-900 rounded p-1.5">
                              <div className="text-[10px] text-zinc-400">IG Reels</div>
                              <div className="font-bold text-pink-300">
                                {clip.metrics.reels_fit ?? clip.metrics.pacing_score ?? 82}%
                              </div>
                            </div>
                            <div className="bg-zinc-900 rounded p-1.5">
                              <div className="text-[10px] text-zinc-400">Intensity</div>
                              <div className="font-bold text-amber-300">
                                {clip.metrics.action_intensity ?? clip.metrics.wpm ?? 80}%
                              </div>
                            </div>
                          </div>
                          {clip.metrics.platform_reason && (
                            <p className="text-[10px] text-zinc-400 leading-snug">
                              {clip.metrics.platform_reason}
                            </p>
                          )}
                        </div>
                      )}
                  </div>
                ))}
              </div>
            </section>

            <section className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3">
              <h2 className="font-semibold text-sm uppercase tracking-wider text-zinc-400">
                AI Content Repurposer
              </h2>
              <div className="flex flex-wrap items-center gap-2">
                <button onClick={() => generateAIContent("youtube")} className="px-3 py-1.5 bg-zinc-800 hover:bg-zinc-700 rounded text-xs">
                  YouTube SEO
                </button>
                <button onClick={() => generateAIContent("linkedin")} className="px-3 py-1.5 bg-zinc-800 hover:bg-zinc-700 rounded text-xs">
                  LinkedIn Post
                </button>
                <button onClick={() => generateAIContent("chapters")} className="px-3 py-1.5 bg-zinc-800 hover:bg-zinc-700 rounded text-xs">
                  Chapters
                </button>
                <div className="relative">
                  <button
                    type="button"
                    onClick={() => setTimestampMenuOpen((o) => !o)}
                    className="px-3 py-1.5 bg-pink-600/20 hover:bg-pink-600/30 border border-pink-500/40 text-pink-200 rounded text-xs font-medium flex items-center gap-1"
                  >
                    Timestamps ▾
                  </button>
                  {timestampMenuOpen && (
                    <div className="absolute right-0 mt-1 w-56 bg-zinc-900 border border-zinc-700 rounded-lg shadow-xl z-30 py-1 text-xs">
                      <button
                        type="button"
                        onClick={() => {
                          setTimestampMenuOpen(false);
                          generateAIContent("gaming_viral_timestamps");
                        }}
                        className="w-full text-left px-3 py-2 hover:bg-zinc-800 text-pink-300 font-medium"
                      >
                        🔥 Viral Gaming Timestamps
                        <span className="block text-[10px] text-zinc-400 font-normal">
                          Scary, intense, jumpscares, funny &amp; clutch
                        </span>
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setTimestampMenuOpen(false);
                          generateAIContent("gaming_general_timestamps");
                        }}
                        className="w-full text-left px-3 py-2 hover:bg-zinc-800 text-zinc-200 font-medium border-t border-zinc-800"
                      >
                        🎮 General Gaming Timestamps
                        <span className="block text-[10px] text-zinc-400 font-normal">
                          Full gameplay timeline progression
                        </span>
                      </button>
                    </div>
                  )}
                </div>
              </div>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={customAiPrompt}
                  onChange={(e) => setCustomAiPrompt(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && generateAIContent(customAiPrompt)}
                  placeholder="Ask AI about this video..."
                  className="flex-1 bg-zinc-950 border border-zinc-800 rounded px-2.5 py-1.5 text-xs focus:outline-none"
                />
                <button
                  onClick={() => generateAIContent(customAiPrompt)}
                  disabled={aiLoading || !customAiPrompt.trim()}
                  className="px-3 py-1.5 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 rounded text-xs font-medium"
                >
                  Ask
                </button>
              </div>
              {aiLoading && (
                <div className="flex items-center justify-between bg-zinc-950 border border-zinc-800 rounded-lg px-3 py-2">
                  <span className="text-xs text-zinc-400 animate-pulse">Generating with Ollama...</span>
                  <button
                    type="button"
                    onClick={stopAIContent}
                    className="px-3 py-1 bg-red-600 hover:bg-red-500 text-white rounded text-xs font-semibold transition"
                  >
                    Stop
                  </button>
                </div>
              )}
              {aiOutput && (
                <div className="bg-zinc-950 p-3 rounded-lg border border-zinc-800 space-y-2">
                  <div className="flex items-center justify-between text-[11px] text-zinc-500 border-b border-zinc-800/80 pb-1.5">
                    <span>Click any timestamp to jump Source Preview</span>
                    <button
                      type="button"
                      onClick={() => navigator.clipboard?.writeText(aiOutput)}
                      className="text-indigo-400 hover:underline font-medium"
                    >
                      Copy All
                    </button>
                  </div>
                  <div className="text-xs whitespace-pre-wrap max-h-60 overflow-y-auto space-y-1 leading-relaxed">
                    {aiOutput.split("\n").map((line, lineIdx) => {
                      const match = line.match(/(\[?\b\d{1,2}:\d{2}(?::\d{2})?\b\]?)/);
                      if (!match) {
                        return <div key={lineIdx}>{line}</div>;
                      }
                      const rawTs = match[1];
                      const sec = parseTimestampToSeconds(rawTs);
                      const idxPos = line.indexOf(rawTs);
                      const before = line.slice(0, idxPos);
                      const after = line.slice(idxPos + rawTs.length);
                      return (
                        <div key={lineIdx} className="flex items-start gap-1.5">
                          {before && <span>{before}</span>}
                          {sec !== null ? (
                            <button
                              type="button"
                              onClick={() => seekPreviewToTimestamp(sec)}
                              title={`Jump preview video to ${rawTs}`}
                              className="px-1.5 py-0.5 rounded bg-indigo-500/20 hover:bg-indigo-500/40 text-indigo-300 font-mono font-semibold shrink-0 transition"
                            >
                              {rawTs.replace(/[\[\]]/g, "")}
                            </button>
                          ) : (
                            <span className="font-mono text-indigo-300">{rawTs}</span>
                          )}
                          <span className="text-zinc-200">{after}</span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </section>
          </div>
        </div>
      )}
    </main>
  );
}


















