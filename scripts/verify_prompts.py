"""Check the original system and user messages against all four LLM archives.

Run after fetch_tocuco.py and build_annotation_packets.py. No model inference.
"""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from colab.task_inference_llm_baseline import llm_lib as baseline
from colab.task_inference_llm_strong import llm_lib as strong

BUNDLES = ((baseline, "llm"), (strong, "llm_strong"))


def prompt_hash(lib, base, packet, condition):
    system = lib.system_prompt(base, condition)
    user = lib.user_prompt(packet.parent, packet.name)
    return hashlib.sha256((system + "\n---\n" + user).encode("utf-8")).hexdigest()


def check():
    roots = {"pilot": ROOT / "annotation", "group_c": ROOT / "benchmark/group_c"}
    expected = {(f"{prefix}{i:03d}", c) for prefix, n in (("I", 56), ("G", 20))
                for i in range(1, n + 1) for c in ("C0", "C1", "C2")}
    messages = {}
    models = set()
    checked = 0
    for lib, result_dir in BUNDLES:
        base = Path(lib.__file__).parent
        config, items = lib.load_bundle(base)
        if len(items) != len(expected) or set(zip(items.instance_id, items.condition)) != expected:
            raise ValueError(f"Incomplete or duplicate prompt index in {base}")
        models.update(config["models"])
        for item in items.itertuples():
            key = item.instance_id, item.condition
            packet = roots[item.group] / item.packet
            if not packet.is_file():
                builder = "build_annotation_packets" if item.group == "pilot" else "build_group_c"
                raise SystemExit(f"Missing {packet}. Run python scripts/{builder}.py first.")
            digest = prompt_hash(lib, base, packet, item.condition)
            if messages.setdefault(key, digest) != digest:
                raise ValueError(f"Prompt differs between model bundles for {key}")
            for model in config["models"]:
                folder = ROOT / "results/systems" / result_dir / lib.model_slug(model)
                path = folder / item.condition / f"{item.instance_id}.json"
                rec = json.loads(path.read_bytes())
                if (rec["model_id"], rec["instance_id"], rec["condition"], rec["prompt_sha256"]) != (
                        model, item.instance_id, item.condition, digest):
                    raise ValueError(f"Prompt mismatch in {path}")
                checked += 1
    if len(models) != 4 or checked != 4 * len(expected):
        raise ValueError("Expected one result per prompt for each of four distinct models")
    print(f"{len(messages)} prompts across {len(models)} models. All {checked} SHA-256 digests match.")


if __name__ == "__main__":
    check()
