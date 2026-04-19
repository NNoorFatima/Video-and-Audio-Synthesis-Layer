# PROJECT MONTAGE — Phase 2: The Studio Floor

Creates multimodal audiovisual content, enabling the transition from abstract narrative to perceptual media using a parallel multi-agent execution architecture.

All tools are 100% free / open-source: pyttsx3 · gTTS · Pillow · moviepy · LangGraph

---

## Quick Start

```bash
# Full pipeline (all scenes):
python main.py --phase1-dir "C:/Users/Noor/Desktop/Agentic-03/outputs"

# Quick test — 1 scene only:
python main.py --phase1-dir "C:/Users/Noor/Desktop/Agentic-03/outputs" --scenes 1
```

---

## Sub-Phase 1 — Foundation

Built the skeleton that every other agent plugs into: shared state, all 8 MCP tools, and the CLI entry point.

### Files

| File | Purpose |
|---|---|
| `state.py` | Defines `StudioState` — the shared TypedDict flowing through every LangGraph node. Also defines Pydantic models: `SceneManifest`, `CharacterDB`, `AudioTrack`, `FrameSequence`, `LipSyncedScene`, `TaskGraph` |
| `tool_registry/registry.py` | All 8 MCP tools implemented. Agents call `invoke("tool_name", {...})` — never APIs directly |
| `tool_registry/__init__.py` | Package init exposing `discover_tools()` and `invoke()` |
| `main.py` | CLI entry point with `--phase1-dir` and `--scenes` flags |
| `requirements.txt` | All dependencies (Phase 1 + new: moviepy, gtts, pyttsx3) |
| `.env.example` | Template with `GROQ_API_KEY`, `HF_API_KEY`, `PHASE1_OUTPUTS_DIR` |
| `tests/test_phase1_foundation.py` | 27 tests covering all of the above |

### The 8 MCP Tools

| Tool | Description |
|---|---|
| `get_task_graph` | Parses `scene_manifest.json` → one audio_task + video_task per scene |
| `commit_memory` | Saves any dict to disk as JSON (fault tolerance / resumability) |
| `query_memory` | Reads it back by key |
| `voice_cloning_synthesizer` | pyttsx3 → WAV (offline), falls back to gTTS if offline |
| `query_stock_footage` | PIL-generated animated frames (background color + character image overlay) |
| `identity_validator` | Validates character PNG exists and is ≥ 64×64 before face swap |
| `face_swapper` | Overlays character portrait onto every frame (blocked if identity not validated first) |
| `lip_sync_aligner` | Concatenates WAV tracks + loops frames → final `.mp4` via moviepy |

### Cost Breakdown

| Tool | Cost | How |
|---|---|---|
| pyttsx3 | Free, offline | Windows SAPI 5 voices, no internet |
| gTTS | Free, online | Google Translate endpoint, no API key |
| Pillow | Free | Frame generation |
| moviepy | Free | Video assembly |
| LangGraph | Free, open-source | Orchestration |

---

## Sub-Phase 2 — Agents & Workflow

Implemented all five agent nodes and wired them into the LangGraph parallel pipeline.

### Architecture

```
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
                             outputs/raw_scenes/scene_XX.mp4
```

LangGraph superstep ordering guarantees all `voice_synth_node` calls (superstep 2) finish before any `lip_sync_node` call (superstep 4), so `audio_tracks` are fully populated when lip_sync reads them.

### Agent Nodes

| Agent | Branch | What it does |
|---|---|---|
| `scene_parser_node` | Entry | Loads Phase 1 JSONs → calls `get_task_graph` via MCP → fans out via `dispatch_scenes` |
| `voice_synth_node` | Audio | Iterates dialogue_lines → calls `voice_cloning_synthesizer` per line → appends to `audio_tracks` |
| `video_gen_node` | Video | Resolves character image paths (4-strategy fallback) → calls `query_stock_footage` → returns `frame_sequences` |
| `face_swap_node` | Video | Calls `identity_validator` then `face_swapper` per character → chains frame directories |
| `lip_sync_node` | Fusion | Filters `audio_tracks` by `scene_id` → calls `lip_sync_aligner` → produces `scene_XX.mp4` |

### Workflow Routing Functions

| Function | Trigger | Returns |
|---|---|---|
| `dispatch_scenes` | After `scene_parser_node` | `[Send("voice_synth_node", ...), Send("video_gen_node", ...)]` × N scenes |
| `route_video_to_faceswap` | After `video_gen_node` | `Send("face_swap_node", ...)` with matched `frame_sequence` |
| `route_faceswap_to_lipsync` | After `face_swap_node` | `Send("lip_sync_node", ...)` with updated frame sequence |

### State Design

All list fields use `Annotated[List[...], operator.add]` so parallel branches safely append without overwriting each other:

| Field | Type | Purpose |
|---|---|---|
| `audio_tracks` | `Annotated[List[Dict], operator.add]` | One entry per dialogue line, accumulated from all voice_synth workers |
| `frame_sequences` | `Annotated[List[Dict], operator.add]` | Raw PIL frames per scene |
| `face_swapped_sequences` | `Annotated[List[Dict], operator.add]` | Face-overlaid frames per scene |
| `lip_synced_scenes` | `Annotated[List[Dict], operator.add]` | Metadata after lip sync |
| `output_mp4_paths` | `Annotated[List[str], operator.add]` | Final MP4 file paths |
| `completed_scenes` | `Annotated[List[int], operator.add]` | Scene IDs that finished |
| `current_scene_task` | `Optional[Dict]` | Injected per Send() — gives each parallel node its specific scene |
| `current_frame_sequence` | `Optional[Dict]` | Passed through conditional edges in the video branch |

### Sub-Phase 2 Tests

`tests/test_phase2_agents.py` — 33 tests, all mocked (no disk I/O, no real TTS/moviepy)

| Class | Tests | What it covers |
|---|---|---|
| `TestSceneParserNode` | 4 | Task graph building, error handling when files missing, state output keys |
| `TestVoiceSynthNode` | 5 | Per-line WAV generation, audio_tracks accumulation, fallback behavior |
| `TestVideoGenNode` | 4 | Image path resolution (4 strategies), frame_sequence output structure |
| `TestFaceSwapNode` | 4 | identity_validator gate, face_swapper chaining, skip when invalid |
| `TestLipSyncNode` | 4 | Audio filtering by scene_id, MP4 path output, completed_scenes entry |
| `TestWorkflowRouting` | 7 | dispatch_scenes fan-out count, route_video_to_faceswap matching, route_faceswap_to_lipsync passthrough, empty-scene guard |

---

## Sub-Phase 3 — Visual Quality & Integration Tests

Enhanced the frame generator with cinematic visual effects and added real-file integration tests.

### New Visual Features in `query_stock_footage`

| Feature | What it does |
|---|---|
| Subtitle bar | Black box at bottom — shows Speaker + dialogue text, changes each section |
| Speaker highlight | Active speaker's portrait is 290×290 (vs 230×230 for others), 25% brighter |
| Glow ring | Yellow ellipse around the speaking character's portrait |
| Vignette overlay | Dark elliptical edges on every frame for a cinematic look |
| Text wrapping | Long dialogue lines auto-wrap across up to 3 subtitle lines |
| Section-aware subtitles | Frames divided equally per dialogue line — each section shows a different speaker |

### Changes Made

| Component | File | Change |
|---|---|---|
| Enhanced frame generator | `tool_registry/registry.py` | Rewrote `_query_stock_footage` with all 6 visual effects above; added `_wrap_text()` helper |
| Dialogue pass-through | `agents/video_gen.py` | Added `dialogue_lines` to the MCP `query_stock_footage` call |
| moviepy 2.x compatibility | `tool_registry/registry.py` | Fixed imports: `from moviepy import ...` (removed `moviepy.editor`); changed `.set_duration()` → `.with_duration()`, `.set_audio()` → `.with_audio()` |
| `--scenes` flag fix | `main.py` + `workflow.py` + `agents/scene_parser.py` | Truncated manifest is now passed directly to `run_pipeline()` as a parameter — no tmp files — so image paths always resolve against the original `phase1_outputs_dir` |
| pytest marker registration | `pytest.ini` | Added `slow` marker to silence `PytestUnknownMarkWarning` |
| Integration tests | `tests/test_phase3_integration.py` | 20 tests, real files written to disk |

### Sub-Phase 3 Tests

`tests/test_phase3_integration.py` — 20 tests using real PIL, real moviepy, and real LangGraph

| Class | Type | Tests | What it covers |
|---|---|---|---|
| `TestEnhancedFrameGeneration` | Real PIL | 8 | Frame count, dimensions (1280×720), subtitle section differences between frames, character overlay present |
| `TestSilentWavHelper` | stdlib only | 3 | File creation, correct duration, mono 16-bit WAV format |
| `TestLipSyncAlignerIntegration` | Real moviepy | 6 | MP4 exists on disk, size > 10 KB, duration ~4 s, file named correctly |
| `TestFullPipelineOnScene` | LangGraph (slow) | 3 | MP4 produced end-to-end, `completed_scenes=[1]`, `audio_tracks` populated |

Run the full suite:
```bash
pytest tests/                        # fast tests only (mocked)
pytest tests/ -m slow                # include end-to-end pipeline tests
```
