"""
main.py — Phase 2 CLI entry point

Usage:
    python main.py
    python main.py --phase1-dir "C:/Users/Noor/Desktop/Agentic-03/outputs"

All tools are 100 % free / open-source:
  • pyttsx3  — offline TTS  (Windows SAPI5, no API key)
  • gTTS     — online TTS fallback  (Google Translate endpoint, no API key)
  • Pillow   — frame generation
  • moviepy  — video assembly + audio conversion
  • LangGraph — orchestration
"""

import os
import sys
import argparse
import json
from pathlib import Path

# ── Default Phase 1 outputs path ─────────────────────────────────────────────
DEFAULT_PHASE1_DIR = str(
    Path.home() / "Desktop" / "Agentic-03" / "outputs"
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
            size_kb = os.path.getsize(path) // 1024 if os.path.exists(path) else 0
            print(f"    {path}  ({size_kb} KB)")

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
        help="Process only the first N scenes (useful for quick testing)",
    )
    args = parser.parse_args()

    phase1_dir = os.path.abspath(args.phase1_dir)

    # ── Pre-flight checks ─────────────────────────────────────────────────────
    for fname in ("scene_manifest.json", "character_db.json"):
        fpath = os.path.join(phase1_dir, fname)
        if not os.path.exists(fpath):
            print(f"ERROR: Required file not found: {fpath}")
            print(f"Make sure --phase1-dir points to the Phase 1 outputs folder.")
            sys.exit(1)

    print(f"Phase 1 outputs  : {phase1_dir}")
    print(f"Output directory : outputs/raw_scenes/")

    # Optionally truncate manifest for quick test runs
    if args.scenes:
        manifest_path = os.path.join(phase1_dir, "scene_manifest.json")
        with open(manifest_path) as f:
            manifest = json.load(f)
        original_count = len(manifest["scenes"])
        manifest["scenes"] = manifest["scenes"][: args.scenes]
        print(f"(Running {args.scenes} of {original_count} scenes)")

        # Write truncated manifest to a temp location
        tmp_dir = "outputs/tmp"
        os.makedirs(tmp_dir, exist_ok=True)
        tmp_manifest = os.path.join(tmp_dir, "scene_manifest.json")
        with open(tmp_manifest, "w") as f:
            json.dump(manifest, f, indent=2)

        # Also copy character_db
        import shutil
        shutil.copy(
            os.path.join(phase1_dir, "character_db.json"),
            os.path.join(tmp_dir, "character_db.json"),
        )
        # Copy images folder reference — images stay in phase1_dir
        phase1_dir = tmp_dir
        # But images are still in original dir; video_gen resolves them

    # ── Run pipeline ──────────────────────────────────────────────────────────
    from workflow import run_pipeline
    final_state = run_pipeline(phase1_dir)

    _print_summary(final_state)

    if final_state.get("error"):
        print(f"Pipeline error: {final_state['error']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
