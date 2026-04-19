"""
agents/face_swap.py — Face Swap Agent  (Video Branch, after VideoGen)
Validates each character's identity image, then overlays it onto every frame.
Receives current_frame_sequence via conditional-edge Send() from video_gen.
"""

from typing import Dict, Any

from tool_registry import registry


def face_swap_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Video branch – second stage. Applies character face overlays to the raw frames
    produced by video_gen_node. identity_validator is always called first;
    face_swapper is skipped for any character whose image fails validation.
    """
    scene_task  = state.get("current_scene_task", {})
    frame_seq   = state.get("current_frame_sequence", {})
    scene_id    = int(scene_task.get("scene_id", 0))
    characters  = scene_task.get("characters", [])
    char_images = frame_seq.get("character_images", {})
    frame_dir   = frame_seq.get("frame_dir", "")
    fps         = frame_seq.get("fps", 12)

    print(f"\n[FaceSwap] Scene {scene_id:02d} — processing {len(characters)} character(s)...")

    # Start from the raw frame directory; apply swaps one character at a time
    current_frame_dir = frame_dir
    applied           = 0

    for char_name in characters:
        img_path = char_images.get(char_name, "")

        # Step 1: identity validation (mandatory before swap)
        val = registry.invoke("identity_validator", {
            "character_name": char_name,
            "image_path":     img_path,
        })

        if not val.get("valid"):
            print(f"  ✗ [{char_name}] identity invalid — {val.get('message')}")
            continue

        print(f"  ✓ [{char_name}] identity validated ({val['width']}×{val['height']})")

        # Step 2: face swap
        out_dir = f"outputs/frames/scene_{scene_id:02d}_swap_{char_name.lower().replace(' ','_')}"
        swap = registry.invoke("face_swapper", {
            "character_name":    char_name,
            "image_path":        img_path,
            "frame_dir":         current_frame_dir,
            "output_dir":        out_dir,
            "identity_validated": True,
        })

        if swap.get("status") == "success":
            current_frame_dir = out_dir   # chain: next char swaps on top
            applied += 1
            print(f"  ✓ [{char_name}] swap applied → {out_dir}")
        else:
            print(f"  ✗ [{char_name}] swap failed: {swap.get('error')}")

    face_swapped_seq = {
        "scene_id":  scene_id,
        "frame_dir": current_frame_dir,
        "fps":       fps,
        "characters": characters,
        "swaps_applied": applied,
    }

    # Commit for resumability
    registry.invoke("commit_memory", {
        "key":        f"faceswap_scene_{scene_id:02d}",
        "data":       face_swapped_seq,
        "output_dir": "outputs/memory",
    })

    print(f"  Scene {scene_id:02d} face-swap done: {applied}/{len(characters)} applied.")

    return {
        "face_swapped_sequences": [face_swapped_seq],
        "current_scene_task":     scene_task,        # carried to lip_sync
        "current_frame_sequence": face_swapped_seq,  # updated for lip_sync
        "task_log": [{
            "step":          "face_swap",
            "scene_id":      scene_id,
            "swaps_applied": applied,
            "frame_dir":     current_frame_dir,
            "status":        "done",
        }],
    }
