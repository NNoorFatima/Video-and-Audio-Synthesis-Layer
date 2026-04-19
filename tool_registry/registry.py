"""
tool_registry/registry.py — MCP Tool Registry for Phase 2: The Studio Floor
Agents NEVER call APIs directly. All calls go through invoke(tool_name, input_dict).
"""

import os
import json
from typing import Any, Dict, List
from dotenv import load_dotenv

load_dotenv()

PHASE1_OUTPUTS_DIR = os.getenv(
    "PHASE1_OUTPUTS_DIR",
    os.path.join(os.path.expanduser("~"), "Desktop", "Agentic-03", "outputs")
)


# ── Helpers ───────────────────────────────────────────────────────────────────

_LOCATION_COLORS: Dict[str, tuple] = {
    "snow":    (190, 215, 235),
    "cave":    (45,  35,  65),
    "cottage": (175, 155, 135),
    "mountain":(105, 125, 105),
    "trail":   (115, 145, 100),
    "village": (200, 180, 140),
    "town":    (170, 150, 130),
    "hall":    (185, 165, 145),
    "hidden":  (55,  40,  75),
    "forest":  (80,  120, 80),
    "city":    (100, 100, 120),
}

def _scene_color(location: str) -> tuple:
    loc = location.lower()
    for keyword, color in _LOCATION_COLORS.items():
        if keyword in loc:
            return color
    return (100, 110, 130)


def _load_font(size: int = 24):
    try:
        from PIL import ImageFont
        candidates = [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/calibri.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/System/Library/Fonts/Arial.ttf",
        ]
        for path in candidates:
            if os.path.exists(path):
                return ImageFont.truetype(path, size)
    except Exception:
        pass
    return None


# ── Tool 1: get_task_graph ────────────────────────────────────────────────────

def _get_task_graph(input_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Decompose scene_manifest into a parallelisable task graph.
    Each scene becomes one audio_task + one video_task.

    Input:  { scene_manifest: {...} }
    Output: { status, task_graph: { total_scenes, scenes: [...] } }
    """
    manifest = input_dict.get("scene_manifest", {})
    scenes = manifest.get("scenes", [])

    tasks = []
    for scene in scenes:
        sid = scene["scene_id"]
        tasks.append({
            "scene_id":          sid,
            "location":          scene.get("location", ""),
            "characters":        scene.get("characters", []),
            "dialogue_lines":    [
                {
                    "speaker":    d.get("speaker", ""),
                    "line":       d.get("line", ""),
                    "visual_cue": d.get("visual_cue", ""),
                }
                for d in scene.get("dialogue", [])
            ],
            "action_description": scene.get("action_description", ""),
            "audio_task": f"synthesize_audio_scene_{sid:02d}",
            "video_task": f"generate_video_scene_{sid:02d}",
            "status":     "pending",
        })

    return {
        "status":     "success",
        "task_graph": {"total_scenes": len(tasks), "scenes": tasks},
    }


# ── Tool 2: commit_memory ─────────────────────────────────────────────────────

def _commit_memory(input_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Save intermediate pipeline data to disk (JSON) for fault-tolerant resumability.

    Input:  { key: str, data: dict, output_dir: str }
    Output: { status, path }
    """
    key        = input_dict.get("key", "unnamed")
    data       = input_dict.get("data", {})
    output_dir = input_dict.get("output_dir", "outputs/memory")

    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{key}.json")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    return {"status": "success", "path": path, "key": key}


# ── Tool 3: query_memory ──────────────────────────────────────────────────────

def _query_memory(input_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Retrieve previously committed pipeline data from disk.

    Input:  { key: str, output_dir: str }
    Output: { status, data } or { status: "not_found" }
    """
    key        = input_dict.get("key", "unnamed")
    output_dir = input_dict.get("output_dir", "outputs/memory")
    path       = os.path.join(output_dir, f"{key}.json")

    if not os.path.exists(path):
        return {"status": "not_found", "key": key}

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return {"status": "success", "data": data, "key": key}


# ── Tool 4: voice_cloning_synthesizer ────────────────────────────────────────

def _voice_cloning_synthesizer(input_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate a WAV speech file for one dialogue line.
    Tries gTTS (online, natural) then pyttsx3 (offline fallback).

    Input:  { dialogue, character_name, scene_id, line_idx, output_dir }
    Output: { status, wav_path, duration_seconds, engine }
    """
    dialogue       = input_dict.get("dialogue", "Hello.")
    character_name = input_dict.get("character_name", "character")
    scene_id       = int(input_dict.get("scene_id", 1))
    line_idx       = int(input_dict.get("line_idx", 0))
    output_dir     = input_dict.get("output_dir", "outputs/audio")

    os.makedirs(output_dir, exist_ok=True)
    safe = "".join(c if c.isalnum() else "_" for c in character_name.lower())
    filename = f"scene_{scene_id:02d}_line_{line_idx:02d}_{safe}.wav"
    wav_path = os.path.join(output_dir, filename)

    # ── Attempt 1: pyttsx3 — fully offline, 100 % free, no API key ──────────────
    try:
        import pyttsx3
        from moviepy.editor import AudioFileClip

        engine = pyttsx3.init()
        engine.setProperty("rate", 150)
        engine.save_to_file(dialogue, wav_path)
        engine.runAndWait()

        clip = AudioFileClip(wav_path)
        duration = clip.duration
        clip.close()

        return {
            "status": "success",
            "wav_path": wav_path,
            "duration_seconds": duration,
            "engine": "pyttsx3",
            "character": character_name,
            "scene_id": scene_id,
            "line_idx": line_idx,
        }

    except Exception as e_pyttsx3:
        pass  # fall through to gTTS

    # ── Attempt 2: gTTS — free online TTS, no API key needed ─────────────────
    try:
        from gtts import gTTS
        from moviepy.editor import AudioFileClip

        mp3_path = wav_path.replace(".wav", ".mp3")
        gTTS(text=dialogue, lang="en", slow=False).save(mp3_path)

        clip = AudioFileClip(mp3_path)
        clip.write_audiofile(wav_path, fps=22050, nbytes=2,
                             codec="pcm_s16le", logger=None)
        duration = clip.duration
        clip.close()
        os.remove(mp3_path)

        return {
            "status": "success",
            "wav_path": wav_path,
            "duration_seconds": duration,
            "engine": "gtts",
            "character": character_name,
            "scene_id": scene_id,
            "line_idx": line_idx,
        }

    except Exception as e_gtts:
        return {
            "status": "error",
            "error": (
                "Both TTS engines failed.\n"
                f"  pyttsx3: {e_pyttsx3}\n"
                f"  gTTS:    {e_gtts}\n"
                "Run: pip install pyttsx3 gtts moviepy"
            ),
            "wav_path": None,
        }


# ── Tool 5: query_stock_footage ───────────────────────────────────────────────

def _query_stock_footage(input_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate animated scene frames using PIL.
    Creates a background matching the scene's mood, overlays character images.

    Input:  { scene_id, location, action_description, characters,
              character_images: {name: abs_path}, duration_seconds, fps, output_dir }
    Output: { status, frame_dir, frame_paths, frame_count, fps }
    """
    scene_id           = int(input_dict.get("scene_id", 1))
    location           = input_dict.get("location", "")
    action_description = input_dict.get("action_description", "")
    characters         = input_dict.get("characters", [])
    character_images   = input_dict.get("character_images", {})
    duration_seconds   = float(input_dict.get("duration_seconds", 3.0))
    fps                = int(input_dict.get("fps", 12))
    output_dir         = input_dict.get(
        "output_dir", os.path.join("outputs", "frames", f"scene_{scene_id:02d}")
    )

    os.makedirs(output_dir, exist_ok=True)

    try:
        from PIL import Image, ImageDraw

        W, H = 1280, 720
        bg   = _scene_color(location)
        font_large  = _load_font(28)
        font_medium = _load_font(20)
        font_small  = _load_font(16)

        # Load character PNG files once
        loaded: Dict[str, Any] = {}
        for name, path in character_images.items():
            if path and os.path.exists(path):
                try:
                    img = Image.open(path).convert("RGBA").resize((240, 240), Image.LANCZOS)
                    loaded[name] = img
                except Exception:
                    pass

        total_frames = max(int(fps * duration_seconds), 1)
        frame_paths: List[str] = []

        for i in range(total_frames):
            # ── Background ──────────────────────────────────────────────────
            frame = Image.new("RGBA", (W, H), (*bg, 255))
            draw  = ImageDraw.Draw(frame)

            # Gradient darkening toward bottom
            for y in range(H // 2, H):
                t = (y - H // 2) / (H // 2)
                r = int(bg[0] * (1 - t * 0.55))
                g = int(bg[1] * (1 - t * 0.55))
                b = int(bg[2] * (1 - t * 0.55))
                draw.line([(0, y), (W, y)], fill=(r, g, b, 255))

            # ── Header bar ──────────────────────────────────────────────────
            header = Image.new("RGBA", (W, 65), (0, 0, 0, 180))
            frame.paste(header, (0, 0), header)
            draw.text(
                (20, 18),
                f"SCENE {scene_id}  ·  {location[:70]}",
                fill=(255, 255, 220),
                font=font_large,
            )

            # ── Action description at bottom ─────────────────────────────────
            if action_description:
                footer = Image.new("RGBA", (W, 45), (0, 0, 0, 160))
                frame.paste(footer, (0, H - 45), footer)
                draw.text(
                    (20, H - 32),
                    action_description[:100],
                    fill=(210, 210, 210),
                    font=font_small,
                )

            # ── Character images ─────────────────────────────────────────────
            n = len(loaded)
            if n > 0:
                spacing = W // (n + 1)
                for idx, (name, cimg) in enumerate(loaded.items()):
                    cx = spacing * (idx + 1) - 120
                    cy = H - 310
                    frame.paste(cimg, (cx, cy), cimg)
                    # Name label
                    label_bg = Image.new("RGBA", (200, 30), (0, 0, 0, 140))
                    frame.paste(label_bg, (cx + 20, H - 68), label_bg)
                    draw.text(
                        (cx + 30, H - 66),
                        name,
                        fill=(255, 240, 180),
                        font=font_medium,
                    )

            # ── Frame counter (subtle, for debugging) ───────────────────────
            draw.text((W - 80, H - 25), f"{i+1}/{total_frames}", fill=(120, 120, 120))

            # ── Save ─────────────────────────────────────────────────────────
            out_path = os.path.join(output_dir, f"frame_{i:04d}.jpg")
            frame.convert("RGB").save(out_path, quality=90)
            frame_paths.append(out_path)

        return {
            "status":      "success",
            "frame_dir":   output_dir,
            "frame_paths": frame_paths,
            "frame_count": total_frames,
            "fps":         fps,
            "scene_id":    scene_id,
        }

    except Exception as e:
        return {"status": "error", "error": str(e)}


# ── Tool 6: identity_validator ────────────────────────────────────────────────

def _identity_validator(input_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate that a character image exists, is readable, and meets minimum quality.
    Must pass before face_swapper is allowed to run.

    Input:  { character_name, image_path }
    Output: { valid: bool, character_name, image_path, width, height, message }
    """
    character_name = input_dict.get("character_name", "")
    image_path     = input_dict.get("image_path", "")

    if not image_path or not os.path.exists(image_path):
        return {
            "valid": False,
            "character_name": character_name,
            "image_path": image_path,
            "message": f"Image file not found: {image_path}",
        }

    try:
        from PIL import Image
        img = Image.open(image_path)
        w, h = img.size

        if w < 64 or h < 64:
            return {
                "valid": False,
                "character_name": character_name,
                "image_path": image_path,
                "message": f"Image too small ({w}x{h}). Minimum 64x64.",
            }

        return {
            "valid": True,
            "character_name": character_name,
            "image_path": image_path,
            "width": w,
            "height": h,
            "message": "Identity validated successfully.",
        }

    except Exception as e:
        return {
            "valid": False,
            "character_name": character_name,
            "image_path": image_path,
            "message": f"Cannot open image: {e}",
        }


# ── Tool 7: face_swapper ──────────────────────────────────────────────────────

def _face_swapper(input_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Overlay the character portrait onto every frame in frame_dir.
    identity_validator MUST have been called first (identity_validated=True).

    Input:  { character_name, image_path, frame_dir, output_dir, identity_validated }
    Output: { status, output_dir, frame_paths, frame_count, character }
    """
    character_name     = input_dict.get("character_name", "")
    image_path         = input_dict.get("image_path", "")
    frame_dir          = input_dict.get("frame_dir", "")
    output_dir         = input_dict.get("output_dir", "")
    identity_validated = input_dict.get("identity_validated", False)

    if not identity_validated:
        return {
            "status": "error",
            "error":  "identity_validator must pass before face_swapper can run.",
        }

    if not os.path.exists(image_path):
        return {"status": "error", "error": f"Character image not found: {image_path}"}

    if not os.path.isdir(frame_dir):
        return {"status": "error", "error": f"Frame directory not found: {frame_dir}"}

    os.makedirs(output_dir, exist_ok=True)

    try:
        from PIL import Image

        char_img = Image.open(image_path).convert("RGBA").resize(
            (220, 220), Image.LANCZOS
        )

        frame_files = sorted(
            f for f in os.listdir(frame_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )

        output_paths: List[str] = []
        for fname in frame_files:
            src  = os.path.join(frame_dir, fname)
            dst  = os.path.join(output_dir, fname)
            frame = Image.open(src).convert("RGBA")

            # Place character portrait in bottom-right corner
            x = frame.width  - 240
            y = frame.height - 290
            frame.paste(char_img, (x, y), char_img)

            frame.convert("RGB").save(dst, quality=90)
            output_paths.append(dst)

        return {
            "status":      "success",
            "output_dir":  output_dir,
            "frame_paths": output_paths,
            "frame_count": len(output_paths),
            "character":   character_name,
        }

    except Exception as e:
        return {"status": "error", "error": str(e)}


# ── Tool 8: lip_sync_aligner ──────────────────────────────────────────────────

def _lip_sync_aligner(input_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Combine face-swapped frames + audio tracks into a final .mp4 for one scene.
    Audio tracks are concatenated in dialogue order; video loops to match duration.

    Input:  { scene_id, audio_tracks: [{wav_path, duration_seconds}],
              frame_dir, fps, output_dir }
    Output: { status, mp4_path, duration_seconds, scene_id }
    """
    scene_id     = int(input_dict.get("scene_id", 1))
    audio_tracks = input_dict.get("audio_tracks", [])
    frame_dir    = input_dict.get("frame_dir", "")
    fps          = int(input_dict.get("fps", 12))
    output_dir   = input_dict.get("output_dir", "outputs/raw_scenes")

    os.makedirs(output_dir, exist_ok=True)
    mp4_path = os.path.join(output_dir, f"scene_{scene_id:02d}.mp4")

    try:
        from moviepy.editor import (
            ImageSequenceClip, AudioFileClip, concatenate_audioclips
        )

        # Collect valid audio clips
        valid_tracks = [
            t for t in audio_tracks
            if t.get("wav_path") and os.path.exists(t["wav_path"])
        ]
        if not valid_tracks:
            return {"status": "error", "error": "No valid WAV files in audio_tracks."}

        audio_clips = [AudioFileClip(t["wav_path"]) for t in valid_tracks]
        combined_audio    = concatenate_audioclips(audio_clips)
        total_duration    = combined_audio.duration

        # Collect frame files
        frame_files = sorted(
            os.path.join(frame_dir, f)
            for f in os.listdir(frame_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        if not frame_files:
            return {"status": "error", "error": f"No frames found in {frame_dir}"}

        # Loop frames to cover full audio duration
        needed = max(int(total_duration * fps) + 1, len(frame_files))
        extended = (frame_files * (needed // len(frame_files) + 1))[:needed]

        video_clip = (
            ImageSequenceClip(extended, fps=fps)
            .set_duration(total_duration)
            .set_audio(combined_audio)
        )

        video_clip.write_videofile(
            mp4_path, fps=fps,
            audio_codec="aac",
            logger=None,
        )

        # Clean up
        video_clip.close()
        combined_audio.close()
        for ac in audio_clips:
            ac.close()

        return {
            "status":           "success",
            "mp4_path":         mp4_path,
            "duration_seconds": total_duration,
            "scene_id":         scene_id,
        }

    except Exception as e:
        return {"status": "error", "error": str(e)}


# ── Registry ──────────────────────────────────────────────────────────────────

TOOL_REGISTRY: Dict[str, Any] = {
    "get_task_graph":            _get_task_graph,
    "commit_memory":             _commit_memory,
    "query_memory":              _query_memory,
    "voice_cloning_synthesizer": _voice_cloning_synthesizer,
    "query_stock_footage":       _query_stock_footage,
    "identity_validator":        _identity_validator,
    "face_swapper":              _face_swapper,
    "lip_sync_aligner":          _lip_sync_aligner,
}


# ── Public MCP interface ──────────────────────────────────────────────────────

def discover_tools() -> List[str]:
    """Returns all registered tool names (MCP dynamic discovery)."""
    return list(TOOL_REGISTRY.keys())


def invoke(tool_name: str, input_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Only entry point for agents. Agents never call APIs directly.
    """
    if tool_name not in TOOL_REGISTRY:
        return {
            "status": "error",
            "error":  f"Tool '{tool_name}' not found. Available: {discover_tools()}",
        }
    print(f"  [MCP] → {tool_name}")
    try:
        return TOOL_REGISTRY[tool_name](input_dict)
    except Exception as e:
        return {"status": "error", "error": str(e)}
