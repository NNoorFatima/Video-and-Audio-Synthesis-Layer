Creates a multimodal audiovisual content, enabling the transition from abstract narrative to perceptual media using a parallel multi-agent execution architecture.

The skeleton that every other agent in Phase 2 will plug into.

| File               | Purpose                                           |
|-------------------|---------------------------------------------------------|
| state.py          | Defines StudioState — the shared TypedDict that flows through every LangGraph node. Also defines Pydantic models for all data structures (SceneManifest, CharacterDB, AudioTrack, FrameSequence, LipSyncedScene, TaskGraph) |
| tool_registry/registry.py | All 8 MCP tools implemented. Agents call invoke("tool_name", {...}) — never APIs directly |
| tool_registry/__init__.py | Package init exposing discover_tools() and invoke()                                         |
| requirements.txt      | All dependencies (Phase 1 + new: moviepy, gtts, pyttsx3)                                    |
| .env.example      | Template with GROQ_API_KEY, HF_API_KEY, PHASE1_OUTPUTS_DIR                                  |
| tests/test_phase1_foundation.py | 27 tests covering all of the above                                                          |


### The 8 MCP Tools

| Tool            | Description |
|-------------------|---------------------------------------------------------|
| get_task_graph    | Parses scene_manifest.json → one audio_task + video_task per scene |
| commit_memory    | Saves any dict to disk as JSON (fault tolerance / resumability) |
| query_memory    | Reads it back by key |
| voice_cloning_synthesizer | gTTS → WAV, falls back to pyttsx3 if offline |
| query_stock_footage | PIL-generated animated frames (background color + character image overlay) |
| identity_validator | Validates character PNG exists and is ≥ 64×64 before face swap |
| face_swapper    | Overlays character portrait onto every frame (blocked if identity not validated first) |
| lip_sync_aligner | Concatenates WAV tracks + loops frames → final .mp4 via moviepy |

### Cost Breakdown

| Tool    | Cost        | How                  |
|----------|---------------|-------------------------|
| pyttsx3 | Free, offline | Windows SAPI 5 voices, no internet |
| gTTS     | Free, online | Google Translate endpoint, no API key |
| Pillow   | Free           | Frame generation            |
| moviepy | Free           | Video assembly              |
| LangGraph| Free, open-source | Orchestration            |
### Agent Nodes

| Agent       | Branch | What it does                |
|-------------|---------|------------------------------------|
| scene_parser_node | Entry  | Loads Phase 1 JSONs → builds task graph |
| voice_synth_node  | Audio  | pyttsx3/gTTS → one .wav per dialogue line |
| video_gen_node    | Video  | PIL animated frames per scene             |
| face_swap_node    | Video  | identity_validator → PIL face overlay     |
| lip_sync_node     | Fusion | moviepy audio+frames → scene_XX.mp4       |

workflow.py wires them with LangGraph's Send() API — each scene fans out to both branches simultaneously. main.py is the CLI:
```bash
python main.py --phase1-dir <path> 
#or
python main.py --scenes 1 for a quick 1-scene test.
```