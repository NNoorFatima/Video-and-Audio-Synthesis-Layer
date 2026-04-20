"""
Sub-phase 2 Tests — Agent Nodes + Workflow Routing

Run:
    cd C:/Users/Noor/Desktop/agentic-04
    python -m pytest tests/test_phase2_agents.py -v

All tests mock registry.invoke so no TTS/video APIs are called.
Tests verify that each agent node:
  - Reads the right fields from state
  - Calls the right MCP tools with correct arguments
  - Returns the correct state update keys
  - Handles failures gracefully
Also tests the three workflow routing functions.
"""

import os
import sys
import json
from unittest.mock import patch, MagicMock

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from state import StudioState

# ── Shared fixtures ───────────────────────────────────────────────────────────

SCENE_TASK_1 = {
    "scene_id": 1,
    "location": "A snow-covered cottage",
    "characters": ["Mapmaker", "Child"],
    "dialogue_lines": [
        {"speaker": "Mapmaker", "line": "The paths have changed.", "visual_cue": "gestures"},
        {"speaker": "Child",    "line": "Mountains whisper to me.", "visual_cue": "looks up"},
    ],
    "action_description": "Mapmaker studies maps with concern.",
    "audio_task": "synthesize_audio_scene_01",
    "video_task": "generate_video_scene_01",
    "status": "pending",
}

SCENE_TASK_2 = {
    "scene_id": 2,
    "location": "The village town hall",
    "characters": ["Historian", "Mapmaker"],
    "dialogue_lines": [
        {"speaker": "Mapmaker",   "line": "Something hides beneath the snow.", "visual_cue": "leans in"},
        {"speaker": "Historian",  "line": "That's absurd.", "visual_cue": "waves hand"},
    ],
    "action_description": "Historian looks up from dusty tomes.",
    "audio_task": "synthesize_audio_scene_02",
    "video_task": "generate_video_scene_02",
    "status": "pending",
}

TASK_GRAPH = {
    "total_scenes": 2,
    "scenes": [SCENE_TASK_1, SCENE_TASK_2],
}

CHARACTER_DB = {
    "characters": [
        {"name": "Mapmaker", "personality_traits": [], "appearance_description": "practical",
         "reference_style": "realistic", "image_path": "outputs/images/mapmaker.png"},
        {"name": "Child",    "personality_traits": [], "appearance_description": "curious",
         "reference_style": "stylized",  "image_path": "outputs/images/child.png"},
    ]
}

BASE_STATE: StudioState = {
    "scene_manifest":         {"scenes": []},
    "character_db":           CHARACTER_DB,
    "phase1_outputs_dir":     "C:/Users/Noor/Desktop/Agentic-03/outputs",
    "task_graph":             TASK_GRAPH,
    "task_log":               [],
    "audio_tracks":           [],
    "frame_sequences":        [],
    "face_swapped_sequences": [],
    "lip_synced_scenes":      [],
    "output_mp4_paths":       [],
    "completed_scenes":       [],
    "current_scene_task":     None,
    "current_frame_sequence": None,
    "status":                 "parsing_complete",
    "error":                  None,
    "current_scene_idx":      0,
}


# ═══════════════════════════════════════════════════════════════════════════════
# 1. scene_parser_node
# ═══════════════════════════════════════════════════════════════════════════════

class TestSceneParserNode:

    def test_returns_error_when_manifest_missing(self, tmp_path):
        from agents.scene_parser import scene_parser_node
        # scene_manifest=None forces disk read; query_memory not_found forces rebuild
        state = {**BASE_STATE, "phase1_outputs_dir": str(tmp_path),
                 "scene_manifest": None, "character_db": None}
        with patch("agents.scene_parser.registry") as mock_reg:
            mock_reg.invoke.side_effect = lambda tool, inp: {"status": "not_found"}
            result = scene_parser_node(state)
        assert result["status"] == "error"
        assert "scene_manifest" in result["error"].lower() or "not found" in result["error"].lower()

    def test_returns_error_when_chardb_missing(self, tmp_path):
        from agents.scene_parser import scene_parser_node
        # Create manifest but not chardb; scene_manifest=None forces disk read
        manifest = {"scenes": [SCENE_TASK_1]}
        (tmp_path / "scene_manifest.json").write_text(json.dumps(manifest))
        state = {**BASE_STATE, "phase1_outputs_dir": str(tmp_path),
                 "scene_manifest": None, "character_db": None}
        with patch("agents.scene_parser.registry") as mock_reg:
            mock_reg.invoke.side_effect = lambda tool, inp: {"status": "not_found"}
            result = scene_parser_node(state)
        assert result["status"] == "error"

    def test_loads_manifest_and_builds_task_graph(self, tmp_path):
        from agents.scene_parser import scene_parser_node

        manifest = {"scenes": [SCENE_TASK_1, SCENE_TASK_2]}
        chardb   = CHARACTER_DB
        (tmp_path / "scene_manifest.json").write_text(json.dumps(manifest))
        (tmp_path / "character_db.json").write_text(json.dumps(chardb))

        state = {**BASE_STATE, "phase1_outputs_dir": str(tmp_path)}

        # Mock registry so no ChromaDB / disk writes happen in unrelated dirs
        with patch("agents.scene_parser.registry") as mock_reg:
            mock_reg.invoke.side_effect = lambda tool, inp: (
                {"status": "not_found"} if tool == "query_memory"
                else {"status": "success",
                      "task_graph": {"total_scenes": 2, "scenes": [SCENE_TASK_1, SCENE_TASK_2]}}
                if tool == "get_task_graph"
                else {"status": "success"}
            )
            result = scene_parser_node(state)

        assert result["status"] == "parsing_complete"
        assert result["task_graph"]["total_scenes"] == 2
        assert "scene_manifest" in result
        assert "character_db" in result

    def test_returns_task_log_entry(self, tmp_path):
        from agents.scene_parser import scene_parser_node

        manifest = {"scenes": [SCENE_TASK_1]}
        (tmp_path / "scene_manifest.json").write_text(json.dumps(manifest))
        (tmp_path / "character_db.json").write_text(json.dumps(CHARACTER_DB))

        with patch("agents.scene_parser.registry") as mock_reg:
            mock_reg.invoke.side_effect = lambda tool, inp: (
                {"status": "not_found"} if tool == "query_memory"
                else {"status": "success",
                      "task_graph": {"total_scenes": 1, "scenes": [SCENE_TASK_1]}}
                if tool == "get_task_graph"
                else {"status": "success"}
            )
            result = scene_parser_node({**BASE_STATE, "phase1_outputs_dir": str(tmp_path)})

        assert len(result["task_log"]) >= 1
        assert result["task_log"][0]["step"] == "scene_parser"


# ═══════════════════════════════════════════════════════════════════════════════
# 2. voice_synth_node
# ═══════════════════════════════════════════════════════════════════════════════

class TestVoiceSynthNode:

    def _make_state(self, scene_task):
        return {**BASE_STATE, "current_scene_task": scene_task}

    def _mock_tts_success(self, tool, inp):
        if tool == "query_memory":
            return {"status": "not_found"}
        if tool == "voice_cloning_synthesizer":
            return {
                "status": "success",
                "wav_path": f"outputs/audio/scene_{inp['scene_id']:02d}_line_{inp['line_idx']:02d}.wav",
                "duration_seconds": 2.5,
                "engine": "pyttsx3",
            }
        return {"status": "success"}

    def test_generates_one_track_per_dialogue_line(self):
        from agents.voice_synth import voice_synth_node
        state = self._make_state(SCENE_TASK_1)
        with patch("agents.voice_synth.registry") as mock_reg:
            mock_reg.invoke.side_effect = self._mock_tts_success
            result = voice_synth_node(state)

        assert len(result["audio_tracks"]) == 2  # 2 dialogue lines in SCENE_TASK_1

    def test_audio_track_has_required_fields(self):
        from agents.voice_synth import voice_synth_node
        state = self._make_state(SCENE_TASK_1)
        with patch("agents.voice_synth.registry") as mock_reg:
            mock_reg.invoke.side_effect = self._mock_tts_success
            result = voice_synth_node(state)

        track = result["audio_tracks"][0]
        for field in ("scene_id", "line_idx", "character", "dialogue", "wav_path", "duration_seconds"):
            assert field in track, f"Missing field: {field}"

    def test_scene_id_is_correct_in_tracks(self):
        from agents.voice_synth import voice_synth_node
        state = self._make_state(SCENE_TASK_2)
        with patch("agents.voice_synth.registry") as mock_reg:
            mock_reg.invoke.side_effect = self._mock_tts_success
            result = voice_synth_node(state)

        for track in result["audio_tracks"]:
            assert track["scene_id"] == 2

    def test_failed_tts_lines_are_skipped_gracefully(self):
        from agents.voice_synth import voice_synth_node
        state = self._make_state(SCENE_TASK_1)
        with patch("agents.voice_synth.registry") as mock_reg:
            mock_reg.invoke.side_effect = lambda tool, inp: (
                {"status": "not_found"} if tool == "query_memory"
                else {"status": "error", "error": "TTS offline"} if tool == "voice_cloning_synthesizer"
                else {"status": "success"}
            )
            result = voice_synth_node(state)

        # Should return empty tracks, not raise
        assert result["audio_tracks"] == []
        assert "task_log" in result

    def test_calls_commit_memory_for_resumability(self):
        from agents.voice_synth import voice_synth_node
        state = self._make_state(SCENE_TASK_1)
        commit_calls = []
        def mock_invoke(tool, inp):
            if tool == "query_memory":
                return {"status": "not_found"}
            if tool == "commit_memory":
                commit_calls.append(inp)
                return {"status": "success"}
            return {"status": "success", "wav_path": "x.wav", "duration_seconds": 1.0, "engine": "pyttsx3"}

        with patch("agents.voice_synth.registry") as mock_reg:
            mock_reg.invoke.side_effect = mock_invoke
            voice_synth_node(state)

        assert any(c["key"].startswith("audio_scene") for c in commit_calls)


# ═══════════════════════════════════════════════════════════════════════════════
# 3. video_gen_node
# ═══════════════════════════════════════════════════════════════════════════════

class TestVideoGenNode:

    def _mock_footage(self, tool, inp):
        if tool == "query_stock_footage":
            sid = inp["scene_id"]
            return {
                "status": "success",
                "frame_dir": f"outputs/frames/scene_{sid:02d}",
                "frame_paths": [f"outputs/frames/scene_{sid:02d}/frame_{i:04d}.jpg" for i in range(6)],
                "frame_count": 6,
                "fps": 12,
            }
        return {"status": "success"}

    def test_returns_frame_sequence_with_correct_scene_id(self):
        from agents.video_gen import video_gen_node
        state = {**BASE_STATE, "current_scene_task": SCENE_TASK_1}
        with patch("agents.video_gen.registry") as mock_reg:
            mock_reg.invoke.side_effect = self._mock_footage
            result = video_gen_node(state)

        assert len(result["frame_sequences"]) == 1
        assert result["frame_sequences"][0]["scene_id"] == 1

    def test_frame_sequence_has_required_keys(self):
        from agents.video_gen import video_gen_node
        state = {**BASE_STATE, "current_scene_task": SCENE_TASK_1}
        with patch("agents.video_gen.registry") as mock_reg:
            mock_reg.invoke.side_effect = self._mock_footage
            result = video_gen_node(state)

        seq = result["frame_sequences"][0]
        for key in ("scene_id", "frame_dir", "frame_paths", "frame_count", "fps"):
            assert key in seq, f"Missing key: {key}"

    def test_frame_sequence_contains_scene_id(self):
        from agents.video_gen import video_gen_node
        state = {**BASE_STATE, "current_scene_task": SCENE_TASK_1}
        with patch("agents.video_gen.registry") as mock_reg:
            mock_reg.invoke.side_effect = self._mock_footage
            result = video_gen_node(state)

        # current_scene_task is no longer written to global state (parallel-safe)
        assert result.get("current_scene_task") is None
        assert result["frame_sequences"][0]["scene_id"] == 1

    def test_handles_footage_failure_gracefully(self):
        from agents.video_gen import video_gen_node
        state = {**BASE_STATE, "current_scene_task": SCENE_TASK_1}
        with patch("agents.video_gen.registry") as mock_reg:
            mock_reg.invoke.return_value = {"status": "error", "error": "PIL missing"}
            result = video_gen_node(state)

        # No frame_sequences key, or empty; contains task_log with error
        seqs = result.get("frame_sequences", [])
        assert seqs == [] or seqs is None
        log = result.get("task_log", [])
        assert any(e.get("status") == "error" for e in log)


# ═══════════════════════════════════════════════════════════════════════════════
# 4. face_swap_node
# ═══════════════════════════════════════════════════════════════════════════════

class TestFaceSwapNode:

    FRAME_SEQ = {
        "scene_id": 1,
        "frame_dir": "outputs/frames/scene_01",
        "fps": 12,
        "characters": ["Mapmaker", "Child"],
        "character_images": {
            "Mapmaker": "C:/Users/Noor/Desktop/Agentic-03/outputs/images/mapmaker.png",
            "Child":    "C:/Users/Noor/Desktop/Agentic-03/outputs/images/child.png",
        },
    }

    def _mock_swap(self, tool, inp):
        if tool == "identity_validator":
            return {"valid": True, "character_name": inp["character_name"],
                    "image_path": inp["image_path"], "width": 512, "height": 512,
                    "message": "ok"}
        if tool == "face_swapper":
            return {"status": "success", "output_dir": inp["output_dir"],
                    "frame_paths": ["f1.jpg"], "frame_count": 1,
                    "character": inp["character_name"]}
        return {"status": "success"}

    def test_produces_face_swapped_sequence(self):
        from agents.face_swap import face_swap_node
        state = {**BASE_STATE,
                 "current_scene_task": SCENE_TASK_1,
                 "current_frame_sequence": self.FRAME_SEQ}
        with patch("agents.face_swap.registry") as mock_reg:
            mock_reg.invoke.side_effect = self._mock_swap
            result = face_swap_node(state)

        assert len(result["face_swapped_sequences"]) == 1
        assert result["face_swapped_sequences"][0]["scene_id"] == 1

    def test_skips_invalid_character_image(self):
        from agents.face_swap import face_swap_node
        state = {**BASE_STATE,
                 "current_scene_task": SCENE_TASK_1,
                 "current_frame_sequence": self.FRAME_SEQ}
        with patch("agents.face_swap.registry") as mock_reg:
            mock_reg.invoke.side_effect = lambda tool, inp: (
                {"valid": False, "message": "not found"}
                if tool == "identity_validator"
                else {"status": "success"}
            )
            result = face_swap_node(state)

        # Should still return a face_swapped_sequence (using original frames)
        assert len(result["face_swapped_sequences"]) == 1
        seq = result["face_swapped_sequences"][0]
        assert seq["swaps_applied"] == 0

    def test_face_swapped_sequences_contains_scene_id(self):
        from agents.face_swap import face_swap_node
        state = {**BASE_STATE,
                 "current_scene_task": SCENE_TASK_1,
                 "current_frame_sequence": self.FRAME_SEQ}
        with patch("agents.face_swap.registry") as mock_reg:
            mock_reg.invoke.side_effect = self._mock_swap
            result = face_swap_node(state)

        # current_frame_sequence is no longer written to global state (parallel-safe)
        assert result.get("current_frame_sequence") is None
        assert result["face_swapped_sequences"][0]["scene_id"] == 1

    def test_calls_identity_validator_before_face_swapper(self):
        from agents.face_swap import face_swap_node
        call_order = []
        def mock_invoke(tool, inp):
            call_order.append(tool)
            if tool == "identity_validator":
                return {"valid": True, "width": 256, "height": 256, "character_name": inp["character_name"], "message": "ok"}
            if tool == "face_swapper":
                return {"status": "success", "output_dir": inp["output_dir"],
                        "frame_paths": [], "frame_count": 0, "character": inp["character_name"]}
            return {"status": "success"}

        state = {**BASE_STATE,
                 "current_scene_task": {**SCENE_TASK_1, "characters": ["Mapmaker"]},
                 "current_frame_sequence": {**self.FRAME_SEQ, "characters": ["Mapmaker"]}}
        with patch("agents.face_swap.registry") as mock_reg:
            mock_reg.invoke.side_effect = mock_invoke
            face_swap_node(state)

        # validator must appear before swapper
        validators = [i for i, t in enumerate(call_order) if t == "identity_validator"]
        swappers   = [i for i, t in enumerate(call_order) if t == "face_swapper"]
        assert validators and swappers
        assert validators[0] < swappers[0]


# ═══════════════════════════════════════════════════════════════════════════════
# 5. lip_sync_node
# ═══════════════════════════════════════════════════════════════════════════════

class TestLipSyncNode:

    AUDIO_TRACKS = [
        {"scene_id": 1, "line_idx": 0, "character": "Mapmaker",
         "dialogue": "The paths changed.", "wav_path": "outputs/audio/s01_l00.wav",
         "duration_seconds": 2.5},
        {"scene_id": 1, "line_idx": 1, "character": "Child",
         "dialogue": "Mountains whisper.", "wav_path": "outputs/audio/s01_l01.wav",
         "duration_seconds": 2.0},
        # Scene 2 audio — should be ignored by scene 1's lip_sync
        {"scene_id": 2, "line_idx": 0, "character": "Mapmaker",
         "dialogue": "Something hides.", "wav_path": "outputs/audio/s02_l00.wav",
         "duration_seconds": 2.1},
    ]

    FACE_SEQ = {
        "scene_id": 1,
        "frame_dir": "outputs/frames/scene_01_swap_mapmaker",
        "fps": 12,
    }

    def test_filters_audio_by_scene_id(self):
        from agents.lip_sync import lip_sync_node

        call_args = []
        def mock_invoke(tool, inp):
            if tool == "lip_sync_aligner":
                call_args.append(inp)
                return {"status": "success", "mp4_path": "outputs/raw_scenes/scene_01.mp4",
                        "duration_seconds": 5.0}
            return {"status": "success"}

        state = {
            **BASE_STATE,
            "audio_tracks":         self.AUDIO_TRACKS,
            "current_scene_task":   SCENE_TASK_1,
            "current_frame_sequence": self.FACE_SEQ,
        }
        with patch("agents.lip_sync.registry") as mock_reg:
            mock_reg.invoke.side_effect = mock_invoke
            lip_sync_node(state)

        assert call_args, "lip_sync_aligner was not called"
        passed_tracks = call_args[0]["audio_tracks"]
        # Only scene 1 audio should be passed
        assert all(t["scene_id"] == 1 for t in passed_tracks)
        assert len(passed_tracks) == 2

    def test_returns_mp4_path_in_output(self):
        from agents.lip_sync import lip_sync_node
        state = {
            **BASE_STATE,
            "audio_tracks":           self.AUDIO_TRACKS,
            "current_scene_task":     SCENE_TASK_1,
            "current_frame_sequence": self.FACE_SEQ,
        }
        with patch("agents.lip_sync.registry") as mock_reg:
            mock_reg.invoke.side_effect = lambda tool, inp: (
                {"status": "success", "mp4_path": "outputs/raw_scenes/scene_01.mp4",
                 "duration_seconds": 5.0}
                if tool == "lip_sync_aligner"
                else {"status": "success"}
            )
            result = lip_sync_node(state)

        assert result["output_mp4_paths"] == ["outputs/raw_scenes/scene_01.mp4"]
        assert result["completed_scenes"] == [1]

    def test_skips_gracefully_when_no_audio(self):
        from agents.lip_sync import lip_sync_node
        state = {
            **BASE_STATE,
            "audio_tracks":           [],   # empty!
            "current_scene_task":     SCENE_TASK_1,
            "current_frame_sequence": self.FACE_SEQ,
        }
        with patch("agents.lip_sync.registry") as mock_reg:
            mock_reg.invoke.return_value = {"status": "success"}
            result = lip_sync_node(state)

        # Should not crash; no mp4 produced
        assert result.get("output_mp4_paths", []) == []
        log = result.get("task_log", [])
        assert any(e.get("status") == "skipped" for e in log)

    def test_handles_aligner_failure_gracefully(self):
        from agents.lip_sync import lip_sync_node
        state = {
            **BASE_STATE,
            "audio_tracks":           self.AUDIO_TRACKS,
            "current_scene_task":     SCENE_TASK_1,
            "current_frame_sequence": self.FACE_SEQ,
        }
        with patch("agents.lip_sync.registry") as mock_reg:
            mock_reg.invoke.side_effect = lambda tool, inp: (
                {"status": "error", "error": "ffmpeg not found"}
                if tool == "lip_sync_aligner"
                else {"status": "success"}
            )
            result = lip_sync_node(state)

        assert result.get("output_mp4_paths", []) == []
        log = result.get("task_log", [])
        assert any(e.get("status") == "error" for e in log)


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Workflow routing functions
# ═══════════════════════════════════════════════════════════════════════════════

class TestWorkflowRouting:

    def test_dispatch_scenes_produces_2_sends_per_scene(self):
        from workflow import dispatch_scenes
        from langgraph.types import Send

        state = {**BASE_STATE}
        sends = dispatch_scenes(state)

        # 2 scenes × 2 branches = 4 Send objects
        assert len(sends) == 4
        nodes = [s.node for s in sends]
        assert nodes.count("voice_synth_node") == 2
        assert nodes.count("video_gen_node")   == 2

    def test_dispatch_scenes_empty_task_graph(self):
        from workflow import dispatch_scenes
        state = {**BASE_STATE, "task_graph": {"total_scenes": 0, "scenes": []}}
        sends = dispatch_scenes(state)
        assert sends == []

    def test_dispatch_injects_current_scene_task(self):
        from workflow import dispatch_scenes
        from langgraph.types import Send
        state = {**BASE_STATE}
        sends = dispatch_scenes(state)
        for send in sends:
            assert "current_scene_task" in send.arg
            assert send.arg["current_scene_task"] is not None

    def test_route_video_to_faceswap_fans_out_per_scene(self):
        from workflow import route_video_to_faceswap
        from langgraph.types import Send

        frame_seq = {"scene_id": 1, "frame_dir": "outputs/frames/scene_01", "fps": 12}
        # routing reads from frame_sequences + task_graph (no current_scene_task needed)
        state = {**BASE_STATE, "frame_sequences": [frame_seq]}
        sends = route_video_to_faceswap(state)

        assert len(sends) == 1
        assert sends[0].node == "face_swap_node"
        assert sends[0].arg["current_frame_sequence"]["scene_id"] == 1
        assert sends[0].arg["current_scene_task"]["scene_id"] == 1

    def test_route_video_to_faceswap_returns_empty_when_no_frames(self):
        from workflow import route_video_to_faceswap
        state = {**BASE_STATE, "frame_sequences": []}
        sends = route_video_to_faceswap(state)
        assert sends == []

    def test_route_faceswap_to_lipsync_fans_out_per_scene(self):
        from workflow import route_faceswap_to_lipsync
        from langgraph.types import Send

        face_seq = {"scene_id": 1, "frame_dir": "outputs/frames/scene_01_swapped", "fps": 12}
        state = {**BASE_STATE, "face_swapped_sequences": [face_seq]}
        sends = route_faceswap_to_lipsync(state)

        assert len(sends) == 1
        assert sends[0].node == "lip_sync_node"
        assert sends[0].arg["current_scene_task"]["scene_id"] == 1

    def test_route_faceswap_to_lipsync_skips_empty_frame_dir(self):
        from workflow import route_faceswap_to_lipsync
        state = {
            **BASE_STATE,
            "face_swapped_sequences": [{"scene_id": 1, "frame_dir": "", "fps": 12}],
        }
        sends = route_faceswap_to_lipsync(state)
        assert sends == []
