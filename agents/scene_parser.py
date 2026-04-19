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
    """
    print("\n[SceneParser] Loading Phase 1 outputs...")

    phase1_dir = state.get("phase1_outputs_dir", "")

    # ── Load Phase 1 JSON files ───────────────────────────────────────────────
    manifest_path = os.path.join(phase1_dir, "scene_manifest.json")
    chardb_path   = os.path.join(phase1_dir, "character_db.json")

    if not os.path.exists(manifest_path):
        return {
            "status": "error",
            "error":  f"scene_manifest.json not found at: {manifest_path}",
            "task_log": [{"step": "scene_parser", "status": "error", "reason": "manifest missing"}],
        }

    if not os.path.exists(chardb_path):
        return {
            "status": "error",
            "error":  f"character_db.json not found at: {chardb_path}",
            "task_log": [{"step": "scene_parser", "status": "error", "reason": "chardb missing"}],
        }

    with open(manifest_path, "r", encoding="utf-8") as f:
        scene_manifest = json.load(f)
    with open(chardb_path, "r", encoding="utf-8") as f:
        character_db = json.load(f)

    print(f"  Loaded {len(scene_manifest['scenes'])} scenes, "
          f"{len(character_db['characters'])} characters.")

    # ── Build task graph via MCP ──────────────────────────────────────────────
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

    # ── Commit for fault-tolerant resumability ────────────────────────────────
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
