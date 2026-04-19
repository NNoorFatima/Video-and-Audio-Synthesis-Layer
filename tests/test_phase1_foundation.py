"""
Sub-phase 1 Tests — Foundation (State + Tool Registry)

Run:
    cd C:/Users/Noor/Desktop/agentic-04
    python -m pytest tests/test_phase1_foundation.py -v

These tests verify:
  1. StudioState TypedDict has all required fields
  2. Pydantic models validate correctly
  3. Tool registry discovers all 8 MCP tools
  4. get_task_graph parses a scene manifest correctly
  5. commit_memory writes JSON to disk
  6. query_memory reads it back
  7. identity_validator rejects missing files
  8. identity_validator accepts a valid image
  9. query_stock_footage generates real frame files
  10. invoke() returns an error dict (not exception) for unknown tools
"""

import os
import sys
import json

import pytest

# Make sure project root is on sys.path regardless of where pytest is invoked
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from state import (
    StudioState, SceneManifest, CharacterDB,
    DialogueLine, Scene, Character,
    TaskGraph, AudioTrack, FrameSequence, LipSyncedScene,
)
from tool_registry import registry

# ── Sample data ───────────────────────────────────────────────────────────────

SAMPLE_MANIFEST = {
    "scenes": [
        {
            "scene_id": 1,
            "location": "A snow-covered cottage in the mountain village",
            "characters": ["Mapmaker", "Child"],
            "action_description": "The mapmaker studies her maps with concern.",
            "dialogue": [
                {
                    "speaker": "Mapmaker",
                    "line": "The paths have changed overnight.",
                    "visual_cue": "gestures at maps",
                },
                {
                    "speaker": "Child",
                    "line": "The mountains are whispering to me.",
                    "visual_cue": "looks upward with a faraway gaze",
                },
            ],
        },
        {
            "scene_id": 2,
            "location": "The village town hall, where old documents are kept",
            "characters": ["Historian", "Mapmaker"],
            "action_description": "The historian looks up from dusty tomes.",
            "dialogue": [
                {
                    "speaker": "Mapmaker",
                    "line": "Something is hiding beneath the snow.",
                    "visual_cue": "leans in conspiratorially",
                },
            ],
        },
    ]
}

SAMPLE_CHARACTER_DB = {
    "characters": [
        {
            "name": "Mapmaker",
            "personality_traits": ["determined", "intuitive"],
            "appearance_description": "practical clothing, carrying maps",
            "reference_style": "realistic",
            "image_path": "",
        },
        {
            "name": "Child",
            "personality_traits": ["imaginative", "mysterious"],
            "appearance_description": "warm layered clothing, faraway eyes",
            "reference_style": "stylized",
            "image_path": "",
        },
    ]
}

EXPECTED_TOOLS = [
    "get_task_graph",
    "commit_memory",
    "query_memory",
    "voice_cloning_synthesizer",
    "query_stock_footage",
    "identity_validator",
    "face_swapper",
    "lip_sync_aligner",
]


# ── 1. State schema ───────────────────────────────────────────────────────────

class TestStateSchema:
    def test_studio_state_has_all_fields(self):
        """StudioState must declare every field the pipeline uses."""
        required = [
            "scene_manifest", "character_db", "phase1_outputs_dir",
            "task_graph", "task_log",
            "audio_tracks",
            "frame_sequences", "face_swapped_sequences",
            "lip_synced_scenes", "output_mp4_paths",
            "status", "error", "completed_scenes", "current_scene_idx",
        ]
        annotations = StudioState.__annotations__
        missing = [f for f in required if f not in annotations]
        assert not missing, f"StudioState missing fields: {missing}"

    def test_scene_manifest_pydantic(self):
        manifest = SceneManifest(**SAMPLE_MANIFEST)
        assert len(manifest.scenes) == 2
        assert manifest.scenes[0].scene_id == 1
        assert manifest.scenes[0].characters == ["Mapmaker", "Child"]
        assert len(manifest.scenes[0].dialogue) == 2

    def test_character_db_pydantic(self):
        db = CharacterDB(**SAMPLE_CHARACTER_DB)
        assert len(db.characters) == 2
        names = [c.name for c in db.characters]
        assert "Mapmaker" in names
        assert "Child" in names

    def test_dialogue_line_pydantic(self):
        dl = DialogueLine(speaker="Mapmaker", line="Hello.", visual_cue="waves")
        assert dl.speaker == "Mapmaker"

    def test_audio_track_pydantic(self):
        track = AudioTrack(
            scene_id=1, line_idx=0,
            character="Mapmaker",
            dialogue="The paths changed.",
            wav_path="outputs/audio/scene_01_line_00_mapmaker.wav",
        )
        assert track.duration_seconds == 0.0

    def test_frame_sequence_pydantic(self):
        fs = FrameSequence(scene_id=1, frame_dir="outputs/frames/scene_01")
        assert fs.fps == 12

    def test_lip_synced_scene_pydantic(self):
        lss = LipSyncedScene(
            scene_id=1,
            mp4_path="outputs/raw_scenes/scene_01.mp4",
            duration_seconds=4.5,
        )
        assert lss.scene_id == 1


# ── 2. Tool registry ──────────────────────────────────────────────────────────

class TestToolRegistry:
    def test_discover_tools_returns_all_8(self):
        tools = registry.discover_tools()
        missing = [t for t in EXPECTED_TOOLS if t not in tools]
        assert not missing, f"Missing tools: {missing}"
        assert len(tools) == 8

    def test_invoke_unknown_tool_returns_error_dict(self):
        result = registry.invoke("nonexistent_tool", {})
        assert result["status"] == "error"
        assert "nonexistent_tool" in result["error"]

    def test_invoke_does_not_raise_on_unknown_tool(self):
        # Must return a dict, never raise
        try:
            result = registry.invoke("totally_made_up", {})
            assert isinstance(result, dict)
        except Exception as exc:
            pytest.fail(f"invoke() raised instead of returning error dict: {exc}")


# ── 3. get_task_graph ─────────────────────────────────────────────────────────

class TestGetTaskGraph:
    def test_returns_success(self):
        result = registry.invoke("get_task_graph", {"scene_manifest": SAMPLE_MANIFEST})
        assert result["status"] == "success"

    def test_total_scenes_count(self):
        result = registry.invoke("get_task_graph", {"scene_manifest": SAMPLE_MANIFEST})
        assert result["task_graph"]["total_scenes"] == 2

    def test_scene_task_structure(self):
        result = registry.invoke("get_task_graph", {"scene_manifest": SAMPLE_MANIFEST})
        scene = result["task_graph"]["scenes"][0]
        assert scene["scene_id"] == 1
        assert "audio_task" in scene
        assert "video_task" in scene
        assert scene["audio_task"] == "synthesize_audio_scene_01"
        assert scene["video_task"] == "generate_video_scene_01"

    def test_dialogue_lines_preserved(self):
        result = registry.invoke("get_task_graph", {"scene_manifest": SAMPLE_MANIFEST})
        scene = result["task_graph"]["scenes"][0]
        assert len(scene["dialogue_lines"]) == 2
        assert scene["dialogue_lines"][0]["speaker"] == "Mapmaker"

    def test_empty_manifest_returns_zero_scenes(self):
        result = registry.invoke("get_task_graph", {"scene_manifest": {"scenes": []}})
        assert result["status"] == "success"
        assert result["task_graph"]["total_scenes"] == 0

    def test_validates_with_pydantic_task_graph(self):
        result = registry.invoke("get_task_graph", {"scene_manifest": SAMPLE_MANIFEST})
        tg = TaskGraph(**result["task_graph"])
        assert tg.total_scenes == 2


# ── 4. commit_memory + query_memory ──────────────────────────────────────────

class TestMemory:
    def test_commit_creates_json_file(self, tmp_path):
        result = registry.invoke("commit_memory", {
            "key": "test_scene",
            "data": {"hello": "world", "number": 42},
            "output_dir": str(tmp_path),
        })
        assert result["status"] == "success"
        assert os.path.exists(result["path"])

    def test_query_returns_same_data(self, tmp_path):
        data = {"scene_id": 1, "status": "audio_done"}
        registry.invoke("commit_memory", {
            "key": "scene_progress",
            "data": data,
            "output_dir": str(tmp_path),
        })
        result = registry.invoke("query_memory", {
            "key": "scene_progress",
            "output_dir": str(tmp_path),
        })
        assert result["status"] == "success"
        assert result["data"]["scene_id"] == 1
        assert result["data"]["status"] == "audio_done"

    def test_query_missing_key_returns_not_found(self, tmp_path):
        result = registry.invoke("query_memory", {
            "key": "does_not_exist",
            "output_dir": str(tmp_path),
        })
        assert result["status"] == "not_found"

    def test_commit_overwrites_existing_key(self, tmp_path):
        for val in ["first", "second"]:
            registry.invoke("commit_memory", {
                "key": "overwrite_test",
                "data": {"value": val},
                "output_dir": str(tmp_path),
            })
        result = registry.invoke("query_memory", {
            "key": "overwrite_test",
            "output_dir": str(tmp_path),
        })
        assert result["data"]["value"] == "second"


# ── 5. identity_validator ─────────────────────────────────────────────────────

class TestIdentityValidator:
    def test_missing_path_is_invalid(self):
        result = registry.invoke("identity_validator", {
            "character_name": "Ghost",
            "image_path": "/no/such/file.png",
        })
        assert result["valid"] is False
        assert "Ghost" == result["character_name"]

    def test_empty_path_is_invalid(self):
        result = registry.invoke("identity_validator", {
            "character_name": "Nobody",
            "image_path": "",
        })
        assert result["valid"] is False

    def test_valid_image_passes(self, tmp_path):
        from PIL import Image
        img_path = str(tmp_path / "character.png")
        Image.new("RGB", (512, 512), color=(100, 150, 200)).save(img_path)

        result = registry.invoke("identity_validator", {
            "character_name": "TestHero",
            "image_path": img_path,
        })
        assert result["valid"] is True
        assert result["width"] == 512
        assert result["character_name"] == "TestHero"

    def test_tiny_image_is_invalid(self, tmp_path):
        from PIL import Image
        img_path = str(tmp_path / "tiny.png")
        Image.new("RGB", (32, 32), color=(0, 0, 0)).save(img_path)

        result = registry.invoke("identity_validator", {
            "character_name": "Tiny",
            "image_path": img_path,
        })
        assert result["valid"] is False


# ── 6. query_stock_footage (frame generation) ─────────────────────────────────

class TestQueryStockFootage:
    def test_generates_correct_frame_count(self, tmp_path):
        result = registry.invoke("query_stock_footage", {
            "scene_id": 1,
            "location": "A snow-covered cottage",
            "action_description": "The mapmaker studies maps.",
            "characters": ["Mapmaker"],
            "character_images": {},
            "duration_seconds": 1.0,
            "fps": 6,
            "output_dir": str(tmp_path / "frames_s1"),
        })
        assert result["status"] == "success"
        assert result["frame_count"] == 6
        assert len(result["frame_paths"]) == 6

    def test_frame_files_exist_on_disk(self, tmp_path):
        out = str(tmp_path / "frames_s2")
        result = registry.invoke("query_stock_footage", {
            "scene_id": 2,
            "location": "A dark hidden cave",
            "action_description": "They discover the ancient city.",
            "characters": [],
            "character_images": {},
            "duration_seconds": 0.5,
            "fps": 4,
            "output_dir": out,
        })
        assert result["status"] == "success"
        for path in result["frame_paths"]:
            assert os.path.exists(path), f"Frame not found: {path}"

    def test_generates_frames_with_character_overlay(self, tmp_path):
        # Create a dummy character image
        from PIL import Image
        char_img_path = str(tmp_path / "char.png")
        Image.new("RGBA", (200, 200), (180, 100, 60, 255)).save(char_img_path)

        out = str(tmp_path / "frames_char")
        result = registry.invoke("query_stock_footage", {
            "scene_id": 3,
            "location": "Mountain trail",
            "action_description": "Travelers prepare to depart.",
            "characters": ["Traveler"],
            "character_images": {"Traveler": char_img_path},
            "duration_seconds": 0.5,
            "fps": 4,
            "output_dir": out,
        })
        assert result["status"] == "success"
        assert result["frame_count"] == 2


# ── 7. face_swapper (guard checks) ───────────────────────────────────────────

class TestFaceSwapper:
    def test_blocked_without_identity_validation(self, tmp_path):
        result = registry.invoke("face_swapper", {
            "character_name": "Mapmaker",
            "image_path": str(tmp_path / "char.png"),
            "frame_dir": str(tmp_path),
            "output_dir": str(tmp_path / "out"),
            "identity_validated": False,
        })
        assert result["status"] == "error"
        assert "identity_validator" in result["error"].lower() or "identity" in result["error"].lower()

    def test_blocked_with_missing_character_image(self, tmp_path):
        result = registry.invoke("face_swapper", {
            "character_name": "Ghost",
            "image_path": "/no/such/image.png",
            "frame_dir": str(tmp_path),
            "output_dir": str(tmp_path / "out"),
            "identity_validated": True,
        })
        assert result["status"] == "error"

    def test_applies_overlay_to_frames(self, tmp_path):
        from PIL import Image

        # Create a character image
        char_path = str(tmp_path / "char.png")
        Image.new("RGBA", (300, 300), (200, 100, 50, 255)).save(char_path)

        # Create 3 dummy frames
        frame_dir = tmp_path / "frames"
        frame_dir.mkdir()
        for i in range(3):
            Image.new("RGB", (1280, 720), (80, 80, 120)).save(
                str(frame_dir / f"frame_{i:04d}.jpg")
            )

        out_dir = str(tmp_path / "swapped")
        result = registry.invoke("face_swapper", {
            "character_name": "Mapmaker",
            "image_path": char_path,
            "frame_dir": str(frame_dir),
            "output_dir": out_dir,
            "identity_validated": True,
        })
        assert result["status"] == "success"
        assert result["frame_count"] == 3
        for path in result["frame_paths"]:
            assert os.path.exists(path)
