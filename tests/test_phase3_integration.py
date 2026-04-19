"""
Sub-phase 3 Tests — Integration (real PIL · real WAV · real moviepy)

Run all:
    cd C:/Users/Noor/Desktop/agentic-04
    python -m pytest tests/test_phase3_integration.py -v

Run only fast tests (skip the full pipeline):
    python -m pytest tests/test_phase3_integration.py -v -m "not slow"

Run only the full pipeline smoke test:
    python -m pytest tests/test_phase3_integration.py -v -m slow

What's tested here (no heavy mocking — real files on disk):
  1. Enhanced frame generation  — subtitles, speaker highlights, vignette
  2. Frame quality checks       — correct resolution, file format, size
  3. WAV creation helper        — pure-Python silent WAV (no TTS library needed)
  4. lip_sync_aligner           — real moviepy: frames + WAV → MP4
  5. Full 1-scene pipeline      — LangGraph workflow with mocked TTS only
"""

import os
import sys
import json
import wave
import struct

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_silent_wav(path: str, duration: float = 2.0, sample_rate: int = 22050) -> str:
    """
    Create a valid WAV file containing silence.
    Uses only the Python standard library — no TTS, no internet, no API keys.
    """
    n_samples = int(duration * sample_rate)
    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)           # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_samples)
    return path


def make_test_frames(frame_dir: str, count: int = 12,
                     width: int = 1280, height: int = 720) -> list:
    """Generate `count` plain-colour JPEG frames using Pillow."""
    from PIL import Image
    os.makedirs(frame_dir, exist_ok=True)
    paths = []
    for i in range(count):
        col = (30 + i * 15, 80, 120)
        img = Image.new("RGB", (width, height), col)
        p   = os.path.join(frame_dir, f"frame_{i:04d}.jpg")
        img.save(p, quality=85)
        paths.append(p)
    return paths


# ── Sample data ───────────────────────────────────────────────────────────────

DIALOGUE_LINES = [
    {"speaker": "Mapmaker", "line": "The paths have changed overnight.",     "visual_cue": "gestures"},
    {"speaker": "Child",    "line": "The mountains are whispering to me.",  "visual_cue": "looks up"},
]

SCENE_INPUT = {
    "scene_id":           1,
    "location":           "A snow-covered cottage in the mountain village",
    "action_description": "The mapmaker studies her maps with concern.",
    "characters":         ["Mapmaker", "Child"],
    "character_images":   {},          # no real images needed for subtitle tests
    "dialogue_lines":     DIALOGUE_LINES,
    "duration_seconds":   2.0,
    "fps":                6,
}


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Enhanced frame generation
# ═══════════════════════════════════════════════════════════════════════════════

class TestEnhancedFrameGeneration:

    def test_correct_frame_count(self, tmp_path):
        from tool_registry import registry
        inp = {**SCENE_INPUT, "output_dir": str(tmp_path / "frames")}
        result = registry.invoke("query_stock_footage", inp)
        assert result["status"] == "success"
        # fps=6, duration=2 → 12 frames
        assert result["frame_count"] == 12
        assert len(result["frame_paths"]) == 12

    def test_all_frames_exist_on_disk(self, tmp_path):
        from tool_registry import registry
        inp = {**SCENE_INPUT, "output_dir": str(tmp_path / "frames")}
        result = registry.invoke("query_stock_footage", inp)
        for path in result["frame_paths"]:
            assert os.path.exists(path), f"Missing frame: {path}"

    def test_frames_are_jpeg(self, tmp_path):
        from tool_registry import registry
        inp = {**SCENE_INPUT, "fps": 4, "duration_seconds": 1.0,
               "output_dir": str(tmp_path / "frames")}
        result = registry.invoke("query_stock_footage", inp)
        for path in result["frame_paths"]:
            assert path.endswith(".jpg"), f"Not a JPEG: {path}"

    def test_frame_dimensions_are_1280x720(self, tmp_path):
        from PIL import Image
        from tool_registry import registry
        inp = {**SCENE_INPUT, "fps": 2, "duration_seconds": 1.0,
               "output_dir": str(tmp_path / "frames")}
        result = registry.invoke("query_stock_footage", inp)
        img = Image.open(result["frame_paths"][0])
        assert img.size == (1280, 720)

    def test_frames_not_identical_across_dialogue_sections(self, tmp_path):
        """Different subtitle sections should produce visually different frames."""
        from PIL import Image
        import hashlib
        from tool_registry import registry
        inp = {**SCENE_INPUT, "fps": 6, "duration_seconds": 2.0,
               "output_dir": str(tmp_path / "frames")}
        result = registry.invoke("query_stock_footage", inp)
        paths  = result["frame_paths"]
        # First 6 frames = dialogue line 0, next 6 = dialogue line 1
        def md5(p):
            with open(p, "rb") as f:
                return hashlib.md5(f.read()).hexdigest()
        # The two halves should be different (different subtitle text)
        hashes_first = {md5(p) for p in paths[:3]}
        hashes_last  = {md5(p) for p in paths[-3:]}
        assert hashes_first != hashes_last, \
            "Frames in different subtitle sections should differ"

    def test_frames_have_nonzero_size(self, tmp_path):
        from tool_registry import registry
        inp = {**SCENE_INPUT, "fps": 2, "duration_seconds": 1.0,
               "output_dir": str(tmp_path / "frames")}
        result = registry.invoke("query_stock_footage", inp)
        for path in result["frame_paths"]:
            assert os.path.getsize(path) > 5_000, \
                f"Frame file suspiciously small: {path}"

    def test_with_character_image_overlay(self, tmp_path):
        """Frames with a real character image should still render without error."""
        from PIL import Image
        from tool_registry import registry

        char_path = str(tmp_path / "char.png")
        Image.new("RGBA", (512, 512), (180, 100, 60, 255)).save(char_path)

        inp = {
            **SCENE_INPUT,
            "character_images": {"Mapmaker": char_path},
            "fps": 4, "duration_seconds": 1.0,
            "output_dir": str(tmp_path / "frames_with_char"),
        }
        result = registry.invoke("query_stock_footage", inp)
        assert result["status"] == "success"
        assert result["frame_count"] == 4

    def test_no_dialogue_lines_still_renders(self, tmp_path):
        from tool_registry import registry
        inp = {
            **SCENE_INPUT,
            "dialogue_lines": [],
            "fps": 3, "duration_seconds": 1.0,
            "output_dir": str(tmp_path / "frames_no_dlg"),
        }
        result = registry.invoke("query_stock_footage", inp)
        assert result["status"] == "success"
        assert result["frame_count"] == 3


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Silent WAV helper
# ═══════════════════════════════════════════════════════════════════════════════

class TestSilentWavHelper:

    def test_creates_valid_wav_file(self, tmp_path):
        path = make_silent_wav(str(tmp_path / "test.wav"), duration=1.0)
        assert os.path.exists(path)
        assert os.path.getsize(path) > 0

    def test_wav_has_correct_duration(self, tmp_path):
        path = make_silent_wav(str(tmp_path / "test2.wav"), duration=2.5)
        with wave.open(path, "r") as wf:
            frames = wf.getnframes()
            rate   = wf.getframerate()
            duration = frames / rate
        assert abs(duration - 2.5) < 0.05

    def test_wav_is_mono_16bit(self, tmp_path):
        path = make_silent_wav(str(tmp_path / "test3.wav"))
        with wave.open(path, "r") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2


# ═══════════════════════════════════════════════════════════════════════════════
# 3. lip_sync_aligner — real moviepy integration
# ═══════════════════════════════════════════════════════════════════════════════

moviepy = pytest.importorskip("moviepy", reason="moviepy not installed")

class TestLipSyncAlignerIntegration:

    def _setup(self, tmp_path):
        """Create real frames + real WAV files. Returns (frame_dir, audio_tracks)."""
        frame_dir = str(tmp_path / "frames")
        make_test_frames(frame_dir, count=24, width=1280, height=720)

        audio_dir = str(tmp_path / "audio")
        os.makedirs(audio_dir, exist_ok=True)

        tracks = []
        for idx, (speaker, line) in enumerate([
            ("Mapmaker", "The paths have changed overnight."),
            ("Child",    "The mountains are whispering to me."),
        ]):
            wav = make_silent_wav(
                str(tmp_path / "audio" / f"line_{idx}.wav"),
                duration=2.0,
            )
            tracks.append({
                "scene_id":         1,
                "line_idx":         idx,
                "character":        speaker,
                "dialogue":         line,
                "wav_path":         wav,
                "duration_seconds": 2.0,
            })

        return frame_dir, tracks

    def test_produces_mp4_file(self, tmp_path):
        from tool_registry import registry
        frame_dir, tracks = self._setup(tmp_path)
        result = registry.invoke("lip_sync_aligner", {
            "scene_id":     1,
            "audio_tracks": tracks,
            "frame_dir":    frame_dir,
            "fps":          12,
            "output_dir":   str(tmp_path / "raw_scenes"),
        })
        assert result["status"] == "success", result.get("error")
        assert os.path.exists(result["mp4_path"])

    def test_mp4_has_nonzero_size(self, tmp_path):
        from tool_registry import registry
        frame_dir, tracks = self._setup(tmp_path)
        result = registry.invoke("lip_sync_aligner", {
            "scene_id":     1,
            "audio_tracks": tracks,
            "frame_dir":    frame_dir,
            "fps":          12,
            "output_dir":   str(tmp_path / "raw_scenes"),
        })
        size = os.path.getsize(result["mp4_path"])
        assert size > 10_000, f"MP4 suspiciously small: {size} bytes"

    def test_mp4_duration_matches_audio(self, tmp_path):
        from tool_registry import registry
        from moviepy import VideoFileClip
        frame_dir, tracks = self._setup(tmp_path)
        result = registry.invoke("lip_sync_aligner", {
            "scene_id":     1,
            "audio_tracks": tracks,
            "frame_dir":    frame_dir,
            "fps":          12,
            "output_dir":   str(tmp_path / "raw_scenes"),
        })
        clip = VideoFileClip(result["mp4_path"])
        # 2 tracks × 2 s each = ~4 s total
        assert 3.0 <= clip.duration <= 6.0, f"Unexpected duration: {clip.duration}"
        clip.close()

    def test_named_output_file(self, tmp_path):
        from tool_registry import registry
        frame_dir, tracks = self._setup(tmp_path)
        result = registry.invoke("lip_sync_aligner", {
            "scene_id":     3,
            "audio_tracks": [t | {"scene_id": 3} for t in tracks],
            "frame_dir":    frame_dir,
            "fps":          12,
            "output_dir":   str(tmp_path / "raw_scenes"),
        })
        assert "scene_03.mp4" in result["mp4_path"]

    def test_returns_error_when_no_audio(self, tmp_path):
        from tool_registry import registry
        frame_dir = str(tmp_path / "frames")
        make_test_frames(frame_dir, count=6)
        result = registry.invoke("lip_sync_aligner", {
            "scene_id":     1,
            "audio_tracks": [],          # empty
            "frame_dir":    frame_dir,
            "fps":          12,
            "output_dir":   str(tmp_path / "raw_scenes"),
        })
        assert result["status"] == "error"

    def test_returns_error_when_no_frames(self, tmp_path):
        from tool_registry import registry
        wav = make_silent_wav(str(tmp_path / "a.wav"))
        result = registry.invoke("lip_sync_aligner", {
            "scene_id":     1,
            "audio_tracks": [{"wav_path": wav, "scene_id": 1}],
            "frame_dir":    str(tmp_path / "empty_frames"),   # doesn't exist
            "fps":          12,
            "output_dir":   str(tmp_path / "raw_scenes"),
        })
        assert result["status"] == "error"


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Full 1-scene pipeline (LangGraph workflow)  — marked slow
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
class TestFullPipelineOnScene:
    """
    Runs the real LangGraph workflow on a single scene.
    TTS is mocked (returns a pre-made silent WAV).
    PIL frame generation and moviepy video assembly run for real.
    """

    def _build_phase1_dir(self, tmp_path):
        """Create minimal Phase 1 outputs that the pipeline expects."""
        manifest = {
            "scenes": [{
                "scene_id": 1,
                "location": "A snow-covered mountain cottage",
                "characters": ["Mapmaker"],
                "action_description": "The mapmaker studies her maps.",
                "dialogue": [
                    {"speaker": "Mapmaker",
                     "line": "The paths have changed.",
                     "visual_cue": "gestures at maps"},
                ],
            }]
        }
        chardb = {
            "characters": [{
                "name": "Mapmaker",
                "personality_traits": ["determined"],
                "appearance_description": "practical clothing",
                "reference_style": "realistic",
                "image_path": "",
            }]
        }
        (tmp_path / "scene_manifest.json").write_text(json.dumps(manifest))
        (tmp_path / "character_db.json").write_text(json.dumps(chardb))
        (tmp_path / "images").mkdir(exist_ok=True)
        return str(tmp_path)

    def test_pipeline_produces_mp4(self, tmp_path):
        """Full workflow → scene_01.mp4 must exist and be non-empty."""
        from unittest.mock import patch
        import wave as wave_mod

        phase1_dir = self._build_phase1_dir(tmp_path)

        # Pre-create a silent WAV that the mocked TTS will "return"
        wav_dir  = str(tmp_path / "audio")
        os.makedirs(wav_dir, exist_ok=True)
        wav_path = make_silent_wav(
            os.path.join(wav_dir, "scene_01_line_00_mapmaker.wav"),
            duration=2.0,
        )

        def fake_tts(tool, inp):
            if tool == "voice_cloning_synthesizer":
                return {
                    "status": "success",
                    "wav_path": wav_path,
                    "duration_seconds": 2.0,
                    "engine": "mock",
                }
            # All other tools run for real via the actual registry
            from tool_registry.registry import TOOL_REGISTRY
            return TOOL_REGISTRY[tool](inp)

        # Change working directory so relative output paths land in tmp_path
        original_cwd = os.getcwd()
        os.chdir(tmp_path)

        try:
            with patch("agents.voice_synth.registry") as mock_vs:
                mock_vs.invoke.side_effect = fake_tts
                from workflow import run_pipeline
                state = run_pipeline(phase1_dir)
        finally:
            os.chdir(original_cwd)

        mp4s = state.get("output_mp4_paths", [])
        assert mp4s, "No MP4 paths in final state"

        # Accept both absolute and relative paths
        found = any(
            os.path.exists(p) or os.path.exists(os.path.join(str(tmp_path), p))
            for p in mp4s
        )
        assert found, f"MP4 file not found on disk. Reported paths: {mp4s}"

    def test_pipeline_populates_completed_scenes(self, tmp_path):
        """completed_scenes should contain scene 1 after a successful run."""
        from unittest.mock import patch

        phase1_dir = self._build_phase1_dir(tmp_path)
        wav_path   = make_silent_wav(str(tmp_path / "dummy.wav"), duration=1.5)

        def fake_tts(tool, inp):
            if tool == "voice_cloning_synthesizer":
                return {"status": "success", "wav_path": wav_path,
                        "duration_seconds": 1.5, "engine": "mock"}
            from tool_registry.registry import TOOL_REGISTRY
            return TOOL_REGISTRY[tool](inp)

        original_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            with patch("agents.voice_synth.registry") as mock_vs:
                mock_vs.invoke.side_effect = fake_tts
                from workflow import run_pipeline
                state = run_pipeline(phase1_dir)
        finally:
            os.chdir(original_cwd)

        assert 1 in state.get("completed_scenes", [])

    def test_pipeline_audio_tracks_are_populated(self, tmp_path):
        """state.audio_tracks must have at least one entry after a run."""
        from unittest.mock import patch

        phase1_dir = self._build_phase1_dir(tmp_path)
        wav_path   = make_silent_wav(str(tmp_path / "dummy2.wav"), duration=1.5)

        def fake_tts(tool, inp):
            if tool == "voice_cloning_synthesizer":
                return {"status": "success", "wav_path": wav_path,
                        "duration_seconds": 1.5, "engine": "mock"}
            from tool_registry.registry import TOOL_REGISTRY
            return TOOL_REGISTRY[tool](inp)

        original_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            with patch("agents.voice_synth.registry") as mock_vs:
                mock_vs.invoke.side_effect = fake_tts
                from workflow import run_pipeline
                state = run_pipeline(phase1_dir)
        finally:
            os.chdir(original_cwd)

        assert len(state.get("audio_tracks", [])) >= 1
