"""
state.py — Shared state schema for Phase 2: The Studio Floor
All LangGraph nodes read from and write to StudioState.
"""

from typing import TypedDict, Optional, List, Dict, Any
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
    phase1_outputs_dir: str           # absolute path to Phase 1 outputs folder

    # ── Scene parsing ──
    task_graph: Optional[Dict[str, Any]]
    task_log: List[Dict[str, Any]]

    # ── Audio pipeline ──
    audio_tracks: List[Dict[str, Any]]

    # ── Video pipeline ──
    frame_sequences: List[Dict[str, Any]]
    face_swapped_sequences: List[Dict[str, Any]]

    # ── Fusion output ──
    lip_synced_scenes: List[Dict[str, Any]]
    output_mp4_paths: List[str]

    # ── Control ──
    status: str
    error: Optional[str]
    completed_scenes: List[int]
    current_scene_idx: int
