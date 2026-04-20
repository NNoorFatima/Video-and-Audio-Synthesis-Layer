"""
workflow.py — LangGraph StateGraph for Phase 2: The Studio Floor

Parallel architecture (mirrors the assignment PDF diagram):

  scene_parser_node
        │
        │  Send() × N scenes  (one audio task + one video task per scene)
        │
   ┌────┴────────────────────────┐
   │ AUDIO BRANCH                │ VIDEO BRANCH
   │ voice_synth_node (×N)       │ video_gen_node (×N)
   │  └─ writes audio_tracks     │  └─ cond-edge → face_swap_node (×N)
   │     → END                   │                   └─ cond-edge → lip_sync_node (×N)
   └─────────────────────────────┘
                                        ↓
                               raw_scenes/scene_XX.mp4

Superstep ordering guarantees all voice_synth calls finish before any
lip_sync call starts, so audio_tracks are fully populated when lip_sync reads them.
"""

import os
from typing import Dict, Any, List

from langgraph.graph import StateGraph, END
from langgraph.types import Send

from state import StudioState
from agents.scene_parser import scene_parser_node
from agents.voice_synth   import voice_synth_node
from agents.video_gen     import video_gen_node
from agents.face_swap     import face_swap_node
from agents.lip_sync      import lip_sync_node


# ── Routing functions ─────────────────────────────────────────────────────────

def dispatch_scenes(state: StudioState) -> List[Send]:
    """
    Fan-out after scene_parser.
    Each scene is dispatched to BOTH the audio branch (voice_synth_node)
    and the video branch (video_gen_node) simultaneously.
    All 2×N tasks run in parallel as a single LangGraph superstep.
    """
    task_graph = state.get("task_graph") or {}
    scenes     = task_graph.get("scenes", [])

    if not scenes:
        print("[Workflow] No scenes found — nothing to process.")
        return []

    sends: List[Send] = []
    for scene_task in scenes:
        sid = scene_task.get("scene_id", "?")
        print(f"  [Dispatch] Scene {sid} → audio branch + video branch")
        sends.append(Send("voice_synth_node", {**state, "current_scene_task": scene_task}))
        sends.append(Send("video_gen_node",   {**state, "current_scene_task": scene_task}))

    return sends


def route_video_to_faceswap(state: StudioState) -> List[Send]:
    """
    Called once after ALL parallel video_gen_node invocations finish.
    Fans out to face_swap_node for every frame_sequence in the accumulated state.
    Each Send injects current_scene_task + current_frame_sequence for that scene.
    """
    task_graph  = state.get("task_graph") or {}
    scene_tasks = {s["scene_id"]: s for s in task_graph.get("scenes", [])}
    sends: List[Send] = []

    for frame_seq in (state.get("frame_sequences") or []):
        scene_id  = int(frame_seq.get("scene_id", -1))
        scene_task = scene_tasks.get(scene_id)
        if scene_task:
            sends.append(Send("face_swap_node", {
                **state,
                "current_scene_task":     scene_task,
                "current_frame_sequence": frame_seq,
            }))
        else:
            print(f"  [Workflow] No scene task for scene {scene_id} — skipping face_swap.")

    return sends


def route_faceswap_to_lipsync(state: StudioState) -> List[Send]:
    """
    Called once after ALL parallel face_swap_node invocations finish.
    Fans out to lip_sync_node for every face_swapped_sequence in the accumulated state.
    By this superstep ALL voice_synth_nodes have completed, so audio_tracks is full.
    """
    task_graph  = state.get("task_graph") or {}
    scene_tasks = {s["scene_id"]: s for s in task_graph.get("scenes", [])}
    sends: List[Send] = []

    for face_seq in (state.get("face_swapped_sequences") or []):
        scene_id   = int(face_seq.get("scene_id", -1))
        scene_task = scene_tasks.get(scene_id)
        if scene_task and face_seq.get("frame_dir"):
            sends.append(Send("lip_sync_node", {
                **state,
                "current_scene_task":     scene_task,
                "current_frame_sequence": face_seq,
            }))
        else:
            print(f"  [Workflow] No face-swapped frames for scene {scene_id} — skipping lip_sync.")

    return sends


# ── Graph assembly ────────────────────────────────────────────────────────────

def build_workflow():
    graph = StateGraph(StudioState)

    # Register nodes
    graph.add_node("scene_parser_node", scene_parser_node)
    graph.add_node("voice_synth_node",  voice_synth_node)
    graph.add_node("video_gen_node",    video_gen_node)
    graph.add_node("face_swap_node",    face_swap_node)
    graph.add_node("lip_sync_node",     lip_sync_node)

    # Entry point
    graph.set_entry_point("scene_parser_node")

    # Parallel fan-out: one Send per scene to each branch
    graph.add_conditional_edges(
        "scene_parser_node",
        dispatch_scenes,
        ["voice_synth_node", "video_gen_node"],
    )

    # Audio branch terminates after writing to audio_tracks
    graph.add_edge("voice_synth_node", END)

    # Video branch: gen → face_swap → lip_sync
    graph.add_conditional_edges(
        "video_gen_node",
        route_video_to_faceswap,
        ["face_swap_node"],
    )
    graph.add_conditional_edges(
        "face_swap_node",
        route_faceswap_to_lipsync,
        ["lip_sync_node"],
    )
    graph.add_edge("lip_sync_node", END)

    return graph.compile()


# ── Pipeline runner ───────────────────────────────────────────────────────────

def run_pipeline(
    phase1_outputs_dir: str,
    scene_manifest: Dict[str, Any] = None,
    character_db:   Dict[str, Any] = None,
) -> Dict[str, Any]:
    """
    Execute the full Phase 2 pipeline.

    Args:
        phase1_outputs_dir: Absolute path to Phase 1 outputs folder
                            (scene_manifest.json, character_db.json, images/).
        scene_manifest:     Optional pre-loaded manifest dict. When supplied,
                            scene_parser_node skips file I/O. Useful for
                            running a subset of scenes (--scenes N in main.py).
        character_db:       Optional pre-loaded character_db dict.

    Returns:
        Final LangGraph state dict.
    """
    print("\n" + "═" * 60)
    print("  PROJECT MONTAGE — Phase 2: The Studio Floor")
    print("═" * 60)

    app = build_workflow()

    initial_state: StudioState = {
        "scene_manifest":       None,
        "character_db":         None,
        "phase1_outputs_dir":   phase1_outputs_dir,
        "task_graph":             None,
        "task_log":               [],
        "audio_tracks":           [],
        "frame_sequences":        [],
        "face_swapped_sequences": [],
        "lip_synced_scenes":      [],
        "output_mp4_paths":       [],
        "completed_scenes":       [],
        "current_scene_task":     None,
        "current_frame_sequence": None,
        "status":                 "initializing",
        "error":                  None,
        "current_scene_idx":      0,
        # Pre-loaded data (scene_parser uses these directly when not None)
        "scene_manifest":         scene_manifest,
        "character_db":           character_db,
    }

    final_state = app.invoke(initial_state)
    return final_state
