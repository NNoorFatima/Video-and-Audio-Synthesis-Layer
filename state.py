"""
state.py — Shared state schema for Phase 2: The Studio Floor
All LangGraph nodes read from and write to StudioState.

List fields use Annotated[List, operator.add] so parallel Send() branches
append rather than overwrite when they write to the same field.
"""

import operator
from typing import Annotated, TypedDict, Optional, List, Dict, Any
from pydantic import BaseModel, Field


# ── Phase 1 input models (consumed read-only) ─────────────────────────────────

class DialogueLine(BaseModel):
    speaker: str
    line: str
    visual_cue: str = ""


class Scene(BaseModel):
    scene_id: int
    location: str
    characters: List[str]
    dialogue: List[DialogueLine]
    action_description: str = ""


class SceneManifest(BaseModel):
    scenes: List[Scene]


class Character(BaseModel):
    name: str
    personality_traits: List[str] = Field(default_factory=list)
    appearance_description: str = ""
    reference_style: str = "realistic"
    image_path: str = ""


class CharacterDB(BaseModel):
    characters: List[Character]


# ── Phase 2 processing models ─────────────────────────────────────────────────

class SceneTask(BaseModel):
    scene_id: int
    location: str
    characters: List[str]
    dialogue_lines: List[Dict[str, str]]
    action_description: str = ""
    audio_task: str
    video_task: str
    status: str = "pending"


class TaskGraph(BaseModel):
    total_scenes: int
    scenes: List[SceneTask]


class AudioTrack(BaseModel):
    scene_id: int
    line_idx: int
    character: str
    dialogue: str
    wav_path: str
    duration_seconds: float = 0.0


class FrameSequence(BaseModel):
    scene_id: int
    frame_dir: str
    frame_paths: List[str] = Field(default_factory=list)
    frame_count: int = 0
    fps: int = 12


class LipSyncedScene(BaseModel):
    scene_id: int
    mp4_path: str
    duration_seconds: float = 0.0


# ── Main LangGraph state ──────────────────────────────────────────────────────

class StudioState(TypedDict):
    # ── Inputs (from Phase 1) ──
    scene_manifest: Optional[Dict[str, Any]]
    character_db: Optional[Dict[str, Any]]
    phase1_outputs_dir: str

    # ── Scene parsing ──
    task_graph: Optional[Dict[str, Any]]

    # ── Parallel-safe accumulation (operator.add = list concatenation) ──
    task_log:                Annotated[List[Dict[str, Any]], operator.add]
    audio_tracks:            Annotated[List[Dict[str, Any]], operator.add]
    frame_sequences:         Annotated[List[Dict[str, Any]], operator.add]
    face_swapped_sequences:  Annotated[List[Dict[str, Any]], operator.add]
    lip_synced_scenes:       Annotated[List[Dict[str, Any]], operator.add]
    output_mp4_paths:        Annotated[List[str],            operator.add]
    completed_scenes:        Annotated[List[int],            operator.add]

    # ── Per-execution context (injected by Send(), not globally merged) ──
    current_scene_task:     Optional[Dict[str, Any]]
    current_frame_sequence: Optional[Dict[str, Any]]

    # ── Control ──
    status:            str
    error:             Optional[str]
    current_scene_idx: int
