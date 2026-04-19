"""
agents/voice_synth.py — Voice Synthesis Agent  (Audio Branch)
Generates one WAV file per dialogue line for a single scene.
Runs in parallel with video_gen_node via LangGraph Send().
"""

from typing import Dict, Any

from tool_registry import registry


def voice_synth_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Audio branch node. Receives one scene_task via Send() and produces
    WAV files for every dialogue line in that scene.
    Results are appended to state.audio_tracks via operator.add reducer.
    """
    scene_task = state.get("current_scene_task", {})
    scene_id   = int(scene_task.get("scene_id", 0))
    dialogue   = scene_task.get("dialogue_lines", [])

    print(f"\n[VoiceSynth] Scene {scene_id:02d} — synthesising {len(dialogue)} line(s)...")

    audio_tracks = []

    for idx, line in enumerate(dialogue):
        speaker  = line.get("speaker", "narrator")
        text     = line.get("line", "")

        result = registry.invoke("voice_cloning_synthesizer", {
            "dialogue":       text,
            "character_name": speaker,
            "scene_id":       scene_id,
            "line_idx":       idx,
            "output_dir":     "outputs/audio",
        })

        if result.get("status") == "success":
            audio_tracks.append({
                "scene_id":         scene_id,
                "line_idx":         idx,
                "character":        speaker,
                "dialogue":         text,
                "wav_path":         result["wav_path"],
                "duration_seconds": result.get("duration_seconds", 0.0),
                "engine":           result.get("engine", "unknown"),
            })
            print(f"  ✓ [{speaker}] → {result['wav_path']}")
        else:
            print(f"  ✗ [{speaker}] failed: {result.get('error')}")

    # Commit audio progress for resumability
    registry.invoke("commit_memory", {
        "key":        f"audio_scene_{scene_id:02d}",
        "data":       {"scene_id": scene_id, "tracks": audio_tracks},
        "output_dir": "outputs/memory",
    })

    print(f"  Scene {scene_id:02d} audio done: {len(audio_tracks)}/{len(dialogue)} tracks saved.")

    return {
        "audio_tracks": audio_tracks,
        "task_log": [{
            "step":     "voice_synth",
            "scene_id": scene_id,
            "tracks":   len(audio_tracks),
            "status":   "done",
        }],
    }
