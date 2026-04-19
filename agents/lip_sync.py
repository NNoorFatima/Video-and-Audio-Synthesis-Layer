"""
agents/lip_sync.py — Lip Sync Agent  (Fusion Layer)
Combines the scene's audio tracks with its face-swapped frames into a final .mp4.
Called once per scene via conditional-edge Send() from face_swap.
By the time this runs, all voice_synth_nodes have completed (superstep ordering),
so state.audio_tracks contains audio for ALL scenes — we filter by scene_id.
"""

from typing import Dict, Any

from tool_registry import registry


def lip_sync_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fusion node. Reads:
      - state.audio_tracks  → filters to current scene_id
      - state.current_frame_sequence → face-swapped frames directory
    Produces: outputs/raw_scenes/scene_XX.mp4
    """
    scene_task = state.get("current_scene_task", {})
    face_seq   = state.get("current_frame_sequence", {})
    scene_id   = int(scene_task.get("scene_id", 0))

    print(f"\n[LipSync] Scene {scene_id:02d} — fusing audio + video...")

    # Filter audio tracks for this scene only
    all_audio   = state.get("audio_tracks", [])
    scene_audio = [t for t in all_audio if int(t.get("scene_id", -1)) == scene_id]

    if not scene_audio:
        print(f"  ✗ No audio tracks found for scene {scene_id:02d}.")
        return {
            "task_log": [{
                "step":     "lip_sync",
                "scene_id": scene_id,
                "status":   "skipped",
                "reason":   "no_audio",
            }],
        }

    frame_dir = face_seq.get("frame_dir", "")
    fps       = int(face_seq.get("fps", 12))

    print(f"  Audio: {len(scene_audio)} track(s) | Frames: {frame_dir} | FPS: {fps}")

    result = registry.invoke("lip_sync_aligner", {
        "scene_id":     scene_id,
        "audio_tracks": scene_audio,
        "frame_dir":    frame_dir,
        "fps":          fps,
        "output_dir":   "outputs/raw_scenes",
    })

    if result.get("status") != "success":
        print(f"  ✗ Lip sync failed: {result.get('error')}")
        return {
            "task_log": [{
                "step":     "lip_sync",
                "scene_id": scene_id,
                "status":   "error",
                "error":    result.get("error"),
            }],
        }

    mp4_path = result["mp4_path"]
    duration = result.get("duration_seconds", 0.0)

    print(f"  ✓ MP4 → {mp4_path}  ({duration:.1f}s)")

    # Commit for resumability
    registry.invoke("commit_memory", {
        "key":        f"mp4_scene_{scene_id:02d}",
        "data":       result,
        "output_dir": "outputs/memory",
    })

    return {
        "lip_synced_scenes": [{
            "scene_id":         scene_id,
            "mp4_path":         mp4_path,
            "duration_seconds": duration,
        }],
        "output_mp4_paths": [mp4_path],
        "completed_scenes": [scene_id],
        "task_log": [{
            "step":             "lip_sync",
            "scene_id":         scene_id,
            "mp4_path":         mp4_path,
            "duration_seconds": duration,
            "status":           "done",
        }],
        "status": "scene_complete",
    }
