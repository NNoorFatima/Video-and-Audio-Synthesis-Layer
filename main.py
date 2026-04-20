"""
main.py — Phase 2 CLI entry point

Usage:
    # Full pipeline (all scenes):
    python main.py --phase1-dir "C:/Users/Noor/Desktop/Agentic-03/outputs"

    # Quick test — 1 scene only:
    python main.py --phase1-dir "C:/Users/Noor/Desktop/Agentic-03/outputs" --scenes 1

All tools are 100 % free / open-source:
  pyttsx3 (offline TTS) · gTTS (online TTS fallback) · Pillow · moviepy · LangGraph
"""

import os
import sys
import json
import argparse

DEFAULT_PHASE1_DIR = os.path.join(
    os.path.expanduser("~"), "Desktop", "Agentic-03", "outputs"
)


def _print_summary(state: dict) -> None:
    mp4s     = state.get("output_mp4_paths", [])
    scenes   = state.get("completed_scenes", [])
    audio    = state.get("audio_tracks", [])
    task_log = state.get("task_log", [])

    print("\n" + "═" * 60)
    print("  PIPELINE COMPLETE")
    print("═" * 60)
    print(f"  Scenes processed : {len(set(scenes))}")
    print(f"  Audio tracks     : {len(audio)}")
    print(f"  MP4 files        : {len(mp4s)}")

    if mp4s:
        print("\n  Output files:")
        for path in mp4s:
            abs_path = os.path.abspath(path)
            size_kb  = os.path.getsize(abs_path) // 1024 if os.path.exists(abs_path) else 0
            print(f"    {abs_path}  ({size_kb} KB)")
        print("\n  Open a file with:")
        print(f"    start \"\" \"{os.path.abspath(mp4s[0])}\"")

    errors = [e for e in task_log if e.get("status") == "error"]
    if errors:
        print(f"\n  Warnings / errors ({len(errors)}):")
        for e in errors:
            print(f"    Scene {e.get('scene_id','?')} [{e.get('step')}]: {e.get('error','')}")

    print("═" * 60 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 2 — The Studio Floor: Video & Audio Synthesis"
    )
    parser.add_argument(
        "--phase1-dir",
        default=DEFAULT_PHASE1_DIR,
        help="Absolute path to Phase 1 outputs folder "
             "(must contain scene_manifest.json, character_db.json, images/)",
    )
    parser.add_argument(
        "--scenes",
        type=int,
        default=None,
        help="Process only the first N scenes (e.g. --scenes 1 for a quick test)",
    )
    args = parser.parse_args()

    phase1_dir = os.path.abspath(args.phase1_dir)

    # ── Pre-flight checks ─────────────────────────────────────────────────────
    for fname in ("scene_manifest.json", "character_db.json"):
        fpath = os.path.join(phase1_dir, fname)
        if not os.path.exists(fpath):
            print(f"ERROR: Required file not found: {fpath}")
            print("Make sure --phase1-dir points to your Phase 1 outputs folder.")
            sys.exit(1)

    print(f"Phase 1 outputs  : {phase1_dir}")
    print(f"Output directory : {os.path.abspath('outputs/raw_scenes')}")

    # ── Optionally truncate manifest (pass directly — avoids tmp-file + image-path issues) ─
    scene_manifest = None
    character_db   = None

    if args.scenes:
        with open(os.path.join(phase1_dir, "scene_manifest.json")) as f:
            full_manifest = json.load(f)
        with open(os.path.join(phase1_dir, "character_db.json")) as f:
            character_db = json.load(f)

        scene_manifest = {
            "scenes": full_manifest["scenes"][: args.scenes]
        }
        print(f"(Running {args.scenes} of {len(full_manifest['scenes'])} scenes)")

    # ── Run pipeline ──────────────────────────────────────────────────────────
    from workflow import run_pipeline
    from tool_registry import registry

    final_state = run_pipeline(
        phase1_dir,
        scene_manifest=scene_manifest,
        character_db=character_db,
    )

    # ── Save task graph logs as a pipeline deliverable ────────────────────────
    registry.invoke("commit_memory", {
        "key":        "task_log",
        "data":       final_state.get("task_log", []),
        "output_dir": "outputs/memory",
    })
    print("Task log saved → outputs/memory/task_log.json")

    _print_summary(final_state)

    if final_state.get("error"):
        print(f"Pipeline error: {final_state['error']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
