"""
agents/scene_parser.py — Scene Parser Agent
Reads Phase 1 outputs, builds a task graph, and fans out to parallel branches.
"""

import os
import json
from typing import Dict, Any

from tool_registry import registry


def scene_parser_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Entry node. Loads scene_manifest.json + character_db.json from Phase 1,
    calls get_task_graph via MCP, commits the graph for resumability.
    If scene_manifest / character_db are already populated in state
    (e.g. pre-loaded by main.py --scenes), those values are used directly
    and no files are read — this keeps image paths pointing at the original
    phase1_outputs_dir even when the manifest is truncated.
    """
    print("\n[SceneParser] Loading Phase 1 outputs...")

    phase1_dir    = state.get("phase1_outputs_dir", "")
    scene_manifest = state.get("scene_manifest")
    character_db   = state.get("character_db")

    # ── Load from disk only when not already supplied ─────────────────────────
    if scene_manifest is None:
        manifest_path = os.path.join(phase1_dir, "scene_manifest.json")
        if not os.path.exists(manifest_path):
            return {
                "status": "error",
                "error":  f"scene_manifest.json not found at: {manifest_path}",
                "task_log": [{"step": "scene_parser", "status": "error", "reason": "manifest missing"}],
            }
        with open(manifest_path, "r", encoding="utf-8") as f:
            scene_manifest = json.load(f)

    if character_db is None:
        chardb_path = os.path.join(phase1_dir, "character_db.json")
        if not os.path.exists(chardb_path):
            return {
                "status": "error",
                "error":  f"character_db.json not found at: {chardb_path}",
                "task_log": [{"step": "scene_parser", "status": "error", "reason": "chardb missing"}],
            }
        with open(chardb_path, "r", encoding="utf-8") as f:
            character_db = json.load(f)

    n_scenes = len(scene_manifest['scenes'])
    print(f"  Loaded {n_scenes} scenes, {len(character_db['characters'])} characters.")

    # ── Resumability: cache only applies to full runs (not --scenes subset mode) ──
    # When scene_manifest was pre-loaded (--scenes flag), always rebuild so the
    # task_graph matches the truncated manifest, not a stale full-pipeline cache.
    manifest_was_preloaded = state.get("scene_manifest") is not None
    task_graph = None

    if not manifest_was_preloaded:
        cached = registry.invoke("query_memory", {"key": "task_graph", "output_dir": "outputs/memory"})
        if cached.get("status") == "success":
            cached_graph = cached["data"]
            if cached_graph.get("total_scenes") == n_scenes:
                task_graph = cached_graph
                print(f"  [Resumed] Task graph loaded from cache: {task_graph['total_scenes']} scenes.")

    if task_graph is None:
        # ── Build task graph via MCP ──────────────────────────────────────────
        result = registry.invoke("get_task_graph", {"scene_manifest": scene_manifest})

        if result.get("status") != "success":
            return {
                "status": "error",
                "error":  result.get("error", "get_task_graph failed"),
                "task_log": [{"step": "scene_parser", "status": "error"}],
            }

        task_graph = result["task_graph"]
        print(f"  Task graph built: {task_graph['total_scenes']} scenes → "
              f"{task_graph['total_scenes'] * 2} parallel tasks.")

        if not manifest_was_preloaded:
            registry.invoke("commit_memory", {
                "key":        "task_graph",
                "data":       task_graph,
                "output_dir": "outputs/memory",
            })

    return {
        "scene_manifest":  scene_manifest,
        "character_db":    character_db,
        "task_graph":      task_graph,
        "status":          "parsing_complete",
        "task_log": [{
            "step":   "scene_parser",
            "status": "done",
            "scenes": task_graph["total_scenes"],
        }],
    }
