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

def _emotion_to_speech_params(personality_traits: list, emotion_cue: str) -> dict:
    """
    Map personality traits and visual_cue emotion keywords to pyttsx3 rate/volume.
    Returns {"rate": int, "volume": float}.
    """
    rate, volume = 150, 0.9

    cue = emotion_cue.lower()
    if any(k in cue for k in ("frustrat", "anger", "angry", "shout")):
        rate, volume = 185, 1.0
    elif any(k in cue for k in ("faraway", "distant", "dreamy", "whisper", "faraway look")):
        rate, volume = 115, 0.65
    elif any(k in cue for k in ("concern", "worried", "sad", "sorrow")):
        rate, volume = 135, 0.75
    elif any(k in cue for k in ("excit", "eager", "happy", "joy")):
        rate, volume = 195, 1.0
    elif any(k in cue for k in ("mysterious", "secret", "quiet")):
        rate, volume = 120, 0.7

    for trait in [t.lower() for t in personality_traits]:
        if trait in ("determined",):
            rate = max(rate, 160)
        elif trait in ("skeptical", "knowledgeable"):
            rate = min(rate, 140)
        elif trait in ("imaginative", "sensitive"):
            rate = min(rate, 130); volume = min(volume, 0.8)
        elif trait in ("adventurous", "confident"):
            rate = max(rate, 165)

    return {"rate": rate, "volume": round(volume, 2)}


def _voice_cloning_synthesizer(input_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate a WAV speech file for one dialogue line.
    Uses personality_traits + emotion_cue to set emotion-aware pyttsx3 rate/volume.
    Tries pyttsx3 (offline) first, then gTTS (online fallback).

    Input:  { dialogue, character_name, scene_id, line_idx, output_dir,
              personality_traits, emotion_cue }
    Output: { status, wav_path, duration_seconds, engine }
    """
    dialogue           = input_dict.get("dialogue", "Hello.")
    character_name     = input_dict.get("character_name", "character")
    scene_id           = int(input_dict.get("scene_id", 1))
    line_idx           = int(input_dict.get("line_idx", 0))
    output_dir         = input_dict.get("output_dir", "outputs/audio")
    personality_traits = input_dict.get("personality_traits", [])
    emotion_cue        = input_dict.get("emotion_cue", "")

    speech_params = _emotion_to_speech_params(personality_traits, emotion_cue)

    os.makedirs(output_dir, exist_ok=True)
    safe = "".join(c if c.isalnum() else "_" for c in character_name.lower())
    filename = f"scene_{scene_id:02d}_line_{line_idx:02d}_{safe}.wav"
    wav_path = os.path.join(output_dir, filename)

    # ── Attempt 1: pyttsx3 — fully offline, 100 % free, no API key ──────────────
    try:
        import pyttsx3
        from moviepy import AudioFileClip

        engine = pyttsx3.init()
        engine.setProperty("rate",   speech_params["rate"])
        engine.setProperty("volume", speech_params["volume"])
        engine.save_to_file(dialogue, wav_path)
        engine.runAndWait()

        clip = AudioFileClip(wav_path)
        duration = clip.duration
        clip.close()

        return {
            "status":           "success",
            "wav_path":         wav_path,
            "duration_seconds": duration,
            "engine":           "pyttsx3",
            "character":        character_name,
            "scene_id":         scene_id,
            "line_idx":         line_idx,
            "rate":             speech_params["rate"],
            "volume":           speech_params["volume"],
        }

    except Exception as e_pyttsx3:
        pass  # fall through to gTTS

    # ── Attempt 2: gTTS — free online TTS, no API key needed ─────────────────
    try:
        from gtts import gTTS
        from moviepy import AudioFileClip

        mp3_path = wav_path.replace(".wav", ".mp3")
        gTTS(text=dialogue, lang="en", slow=False).save(mp3_path)

        clip = AudioFileClip(mp3_path)
        clip.write_audiofile(wav_path, logger=None)
        duration = clip.duration
        clip.close()
        os.remove(mp3_path)

        return {
            "status":           "success",
            "wav_path":         wav_path,
            "duration_seconds": duration,
            "engine":           "gtts",
            "character":        character_name,
            "scene_id":         scene_id,
            "line_idx":         line_idx,
            "rate":             speech_params["rate"],
            "volume":           speech_params["volume"],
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

def _wrap_text(text: str, max_chars: int = 72) -> List[str]:
    """Wrap a string into lines of at most max_chars characters."""
    words, lines, current = text.split(), [], ""
    for word in words:
        if len(current) + len(word) + 1 <= max_chars:
            current = (current + " " + word).strip()
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


def _query_stock_footage(input_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate animated scene frames using PIL.

    Sub-phase 3 enhancements:
      • Dialogue-aware subtitle bar — shows who's speaking + their line,
        divided into equal sections (one per dialogue line).
      • Active-speaker highlight — the speaking character's portrait is
        rendered 20 % larger and brighter than the others.
      • Vignette overlay — darkened edges for a cinematic look.

    Input:  { scene_id, location, action_description, characters,
              character_images: {name: abs_path}, dialogue_lines: [...],
              duration_seconds, fps, output_dir }
    Output: { status, frame_dir, frame_paths, frame_count, fps }
    """
    scene_id           = int(input_dict.get("scene_id", 1))
    location           = input_dict.get("location", "")
    action_description = input_dict.get("action_description", "")
    characters         = input_dict.get("characters", [])
    character_images   = input_dict.get("character_images", {})
    dialogue_lines     = input_dict.get("dialogue_lines", [])
    duration_seconds   = float(input_dict.get("duration_seconds", 3.0))
    fps                = int(input_dict.get("fps", 12))
    output_dir         = input_dict.get(
        "output_dir", os.path.join("outputs", "frames", f"scene_{scene_id:02d}")
    )

    os.makedirs(output_dir, exist_ok=True)

    try:
        from PIL import Image, ImageDraw, ImageFilter, ImageEnhance

        W, H = 1280, 720
        bg   = _scene_color(location)

        font_large  = _load_font(30)
        font_medium = _load_font(22)
        font_small  = _load_font(17)

        # ── Load + cache character images ────────────────────────────────────
        loaded: Dict[str, Any] = {}
        for name, path in character_images.items():
            if path and os.path.exists(path):
                try:
                    img = Image.open(path).convert("RGBA")
                    loaded[name] = img          # kept at original size; resized per frame
                except Exception:
                    pass

        total_frames = max(int(fps * duration_seconds), 1)

        # Pre-compute which dialogue line is "active" for each frame
        n_lines = len(dialogue_lines)
        frames_per_line = total_frames // n_lines if n_lines > 0 else total_frames

        frame_paths: List[str] = []

        for i in range(total_frames):
            # Which dialogue line is currently "on screen"
            active_idx  = min(i // frames_per_line, n_lines - 1) if n_lines else -1
            active_line = dialogue_lines[active_idx] if active_idx >= 0 else {}
            speaker     = active_line.get("speaker", "")

            # ── Background ────────────────────────────────────────────────────
            frame = Image.new("RGBA", (W, H), (*bg, 255))
            draw  = ImageDraw.Draw(frame)

            # Gradient: top bright → bottom dark
            for y in range(H):
                t = y / H
                r = int(bg[0] * (1.0 - t * 0.6))
                g = int(bg[1] * (1.0 - t * 0.6))
                b = int(bg[2] * (1.0 - t * 0.6))
                draw.line([(0, y), (W, y)], fill=(r, g, b, 255))

            # Vignette (dark elliptical edges)
            vig = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            vd  = ImageDraw.Draw(vig)
            for step in range(60):
                alpha = int(step * 2.5)
                margin = step * 5
                vd.rectangle([margin, margin, W - margin, H - margin],
                              outline=(0, 0, 0, alpha), width=4)
            frame = Image.alpha_composite(frame, vig)
            draw  = ImageDraw.Draw(frame)

            # ── Scene header ──────────────────────────────────────────────────
            hdr = Image.new("RGBA", (W, 68), (0, 0, 0, 190))
            frame.paste(hdr, (0, 0), hdr)
            draw.text((20, 18),
                      f"SCENE {scene_id}  ·  {location[:68]}",
                      fill=(255, 248, 200), font=font_large)

            # ── Character portraits ───────────────────────────────────────────
            n_chars = len(loaded)
            if n_chars:
                spacing = W // (n_chars + 1)
                for idx, (name, raw_img) in enumerate(loaded.items()):
                    is_speaking = (name == speaker)

                    # Active speaker: 290 × 290  |  others: 230 × 230
                    size = (290, 290) if is_speaking else (230, 230)
                    cimg = raw_img.resize(size, Image.LANCZOS)

                    # Brighten the active speaker portrait
                    if is_speaking:
                        cimg = ImageEnhance.Brightness(cimg).enhance(1.25)

                    cx = spacing * (idx + 1) - size[0] // 2
                    cy = H - size[1] - 130     # sit above subtitle bar

                    # Glow ring for active speaker
                    if is_speaking:
                        ring = Image.new("RGBA", (size[0] + 16, size[1] + 16), (0, 0, 0, 0))
                        rd   = ImageDraw.Draw(ring)
                        rd.ellipse([0, 0, size[0] + 15, size[1] + 15],
                                   outline=(255, 230, 80, 200), width=5)
                        frame.paste(ring, (cx - 8, cy - 8), ring)

                    frame.paste(cimg, (cx, cy), cimg)

                    # Name badge
                    badge_col = (255, 210, 60, 220) if is_speaking else (0, 0, 0, 160)
                    txt_col   = (0, 0, 0) if is_speaking else (255, 240, 180)
                    badge = Image.new("RGBA", (size[0], 32), badge_col)
                    frame.paste(badge, (cx, cy + size[1] + 4), badge)
                    draw.text((cx + 8, cy + size[1] + 8), name,
                              fill=txt_col, font=font_medium)

            # ── Subtitle bar ──────────────────────────────────────────────────
            if active_line:
                sub_h  = 110
                sub_bg = Image.new("RGBA", (W, sub_h), (0, 0, 0, 210))
                frame.paste(sub_bg, (0, H - sub_h), sub_bg)

                # Speaker label
                draw.text((24, H - sub_h + 10),
                          f"▶  {speaker}",
                          fill=(255, 220, 60), font=font_medium)

                # Dialogue text (wrapped)
                wrapped = _wrap_text(active_line.get("line", ""), max_chars=85)
                for li, ln in enumerate(wrapped[:3]):            # max 3 lines
                    draw.text((24, H - sub_h + 38 + li * 24),
                              ln, fill=(255, 255, 255), font=font_medium)

            # ── Frame counter ─────────────────────────────────────────────────
            draw.text((W - 90, 8), f"{i+1}/{total_frames}",
                      fill=(150, 150, 150), font=font_small)

            # ── Save ──────────────────────────────────────────────────────────
            out_path = os.path.join(output_dir, f"frame_{i:04d}.jpg")
            frame.convert("RGB").save(out_path, quality=92)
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
        from moviepy import ImageSequenceClip, AudioFileClip, concatenate_audioclips

        # Collect valid audio clips
        valid_tracks = [
            t for t in audio_tracks
            if t.get("wav_path") and os.path.exists(t["wav_path"])
        ]
        if not valid_tracks:
            return {"status": "error", "error": "No valid WAV files in audio_tracks."}

        audio_clips = [AudioFileClip(t["wav_path"]) for t in valid_tracks]
        combined_audio = concatenate_audioclips(audio_clips)
        total_duration = combined_audio.duration

        # Collect frame files
        frame_files = sorted(
            os.path.join(frame_dir, f)
            for f in os.listdir(frame_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        if not frame_files:
            return {"status": "error", "error": f"No frames found in {frame_dir}"}

        # Loop frames to cover full audio duration (moviepy 2.x: with_* API)
        needed   = max(int(total_duration * fps) + 1, len(frame_files))
        extended = (frame_files * (needed // len(frame_files) + 1))[:needed]

        video_clip = ImageSequenceClip(extended, fps=fps)
        video_clip = video_clip.with_duration(total_duration)
        video_clip = video_clip.with_audio(combined_audio)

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
