"""
agents/video_gen.py — Video Generation Agent  (Video Branch)
Generates animated scene frames using character reference images from Phase 1.
Runs in parallel with voice_synth_node via LangGraph Send().
Triggers face_swap_node afterwards via a conditional edge.
"""

import os
from typing import Dict, Any

from tool_registry import registry


def _resolve_image_path(char_name: str, raw_path: str, phase1_dir: str) -> str:
    """
    Try several strategies to find the character image from Phase 1.
    Returns an absolute path or '' if not found.
    """
    candidates = []

    # 1. Absolute path as-is
    if raw_path and os.path.isabs(raw_path):
        candidates.append(raw_path)

    # 2. Relative to phase1_dir
    if raw_path:
        candidates.append(os.path.join(phase1_dir, raw_path))

    # 3. Basename in phase1_dir root
    if raw_path:
        candidates.append(os.path.join(phase1_dir, os.path.basename(raw_path)))

    # 4. outputs/images/<name>.png relative to phase1_dir
    safe = char_name.lower().replace(" ", "_")
    candidates.append(os.path.join(phase1_dir, "images", f"{safe}.png"))
    candidates.append(os.path.join(phase1_dir, "images", f"{safe}.jpg"))

    for path in candidates:
        if path and os.path.exists(path):
            return path
    return ""


def video_gen_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Video branch node. Receives one scene_task via Send() and generates
    a sequence of JPEG frames for that scene.
    Passes its frame_sequence forward to face_swap via a conditional edge.
    """
    scene_task    = state.get("current_scene_task", {})
    scene_id      = int(scene_task.get("scene_id", 0))
    character_db  = state.get("character_db", {}) or {}
    phase1_dir    = state.get("phase1_outputs_dir", "")
    characters    = scene_task.get("characters", [])

    print(f"\n[VideoGen] Scene {scene_id:02d} — generating frames for: {characters}")

    # ── Resolve absolute character image paths ────────────────────────────────
    char_lookup = {c["name"]: c for c in character_db.get("characters", [])}
    character_images: Dict[str, str] = {}
    for name in characters:
        char = char_lookup.get(name, {})
        path = _resolve_image_path(name, char.get("image_path", ""), phase1_dir)
        character_images[name] = path
        if path:
            print(f"  ✓ Found image for '{name}': {os.path.basename(path)}")
        else:
            print(f"  ✗ No image found for '{name}'")

    # Estimate duration: 3.5 s per dialogue line, minimum 3 s
    n_lines  = len(scene_task.get("dialogue_lines", []))
    duration = max(n_lines * 3.5, 3.0)

    result = registry.invoke("query_stock_footage", {
        "scene_id":           scene_id,
        "location":           scene_task.get("location", ""),
        "action_description": scene_task.get("action_description", ""),
        "characters":         characters,
        "character_images":   character_images,
        "dialogue_lines":     scene_task.get("dialogue_lines", []),   # subtitle rendering
        "duration_seconds":   duration,
        "fps":                12,
        "output_dir":         f"outputs/frames/scene_{scene_id:02d}",
    })

    if result.get("status") != "success":
        print(f"  ✗ Frame generation failed: {result.get('error')}")
        return {
            "task_log": [{
                "step":     "video_gen",
                "scene_id": scene_id,
                "status":   "error",
                "error":    result.get("error"),
            }],
        }

    print(f"  ✓ {result['frame_count']} frames → {result['frame_dir']}")

    frame_sequence = {
        "scene_id":         scene_id,
        "frame_dir":        result["frame_dir"],
        "frame_paths":      result["frame_paths"],
        "frame_count":      result["frame_count"],
        "fps":              result["fps"],
        "characters":       characters,
        "character_images": character_images,
    }

    return {
        "frame_sequences":   [frame_sequence],
        "current_scene_task": scene_task,        # carried forward to face_swap
        "task_log": [{
            "step":     "video_gen",
            "scene_id": scene_id,
            "frames":   result["frame_count"],
            "status":   "done",
        }],
    }
