"""PCK / NME of Stage 1 keypoints before and after Stage 2 refinement, on the hand-labeled WLASL frames.

Same protocol as models/keypoints/domain_gap/score_domain_gap.py: the 19 labeled points per frame, error divided by the
labeled shoulder width, frames without both shoulders skipped, NME = mean normalized error, PCK@t = share of points with
error < t. The difference is that the model output for a labeled frame is read from the *clip* keypoints, so the
refiner's temporal window can be applied, and every degradation condition is scored.

Ground truth is always the hand label on the CLEAN frame. Under occlusion / missing frames the question is therefore:
how close does the pipeline get to where the point really is, when the pixels no longer show it?

  python models/refinement/score_refined_keypoints.py --keypoint_root runs/pipeline/keypoints \
      --refiner "+Temporal=runs/pipeline/refiner_synthetic/best.pt" \
      --refiner "+Temporal & robust training=runs/pipeline/refiner_degraded/best.pt" \
      --labels domain_gap/domain_gap_labels_*.json --out_dir runs/pipeline/refined_pck
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "keypoints", "domain_gap"))

from label_points import GROUPS, LABEL_POINTS  # noqa: E402
from refiner import TemporalRefiner  # noqa: E402
from windows import make_windows, to_model_space, to_pixel_space  # noqa: E402

PCK_THRESHOLDS = (0.1, 0.2, 0.5)
CONDITIONS = ["clean"] + [f"{d}_{s}" for d in ("occlusion", "blur", "missing") for s in ("mild", "moderate", "severe")]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keypoint_root", required=True, help="folder with clean/, occlusion_mild/, ... (predict_wlasl.py output)")
    parser.add_argument("--refiner", action="append", default=[], help='"Name=path/to/best.pt"; repeat for several refiners')
    parser.add_argument("--label_set_json", default=os.path.join("domain_gap", "label_set.json"))
    parser.add_argument("--labels", nargs="+", required=True, help="exported labels JSON file(s)")
    parser.add_argument("--out_dir", required=True)
    return parser.parse_args()


def merge_labels(paths):
    merged = {}
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            for key, points in json.load(f)["labels"].items():
                merged.setdefault(key, {}).update(points)
    return merged


def load_refiner(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    a = checkpoint["args"]
    model = TemporalRefiner(arch=a["arch"], hidden=a["hidden"], num_layers=a["num_layers"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


@torch.no_grad()
def refine(model, clip, device):
    windows = torch.from_numpy(make_windows(to_model_space(clip))).to(device)
    return to_pixel_space(model(windows).cpu().numpy())


def read_clips(condition_dir):
    with open(os.path.join(condition_dir, "manifest_keypoints.csv"), "r", newline="", encoding="utf-8") as f:
        return {row["video_id"]: row["keypoints_path"] for row in csv.DictReader(f)}


def score(preds, entries, labels):
    """preds: {key: (73, 3)} -> {group: {points, nme, pck@t}} plus counts of scored frames."""
    errors = {group: [] for group in GROUPS}
    scored = 0
    for entry in entries:
        key = entry["key"]
        frame_labels = labels.get(key)
        if not frame_labels or key not in preds:
            continue
        left, right = frame_labels.get("left_shoulder"), frame_labels.get("right_shoulder")
        if not left or not right:
            continue
        shoulder_width = float(np.hypot(left[0] - right[0], left[1] - right[1]))
        if shoulder_width < 5:
            continue
        scored += 1
        for name, group, indices, _hint in LABEL_POINTS:
            point = frame_labels.get(name)
            if not point:
                continue
            for idx in indices:
                err = np.hypot(preds[key][idx, 0] - point[0], preds[key][idx, 1] - point[1])
                errors[group].append(err / shoulder_width)

    out = {"frames_scored": scored}
    everything = np.array([e for values in errors.values() for e in values])
    for group, values in list(errors.items()) + [("all", everything)]:
        values = np.asarray(values)
        if values.size:
            out[group] = {
                "points": int(values.size),
                "nme": float(values.mean()),
                **{f"pck@{t}": float((values < t).mean()) for t in PCK_THRESHOLDS},
            }
    return out


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.label_set_json, "r", encoding="utf-8") as f:
        entries = json.load(f)["frames"]
    labels = merge_labels(args.labels)

    refiners = {}
    for spec in args.refiner:
        name, path = spec.split("=", 1)
        refiners[name] = load_refiner(path, device)
    configs = ["Stage 1 (no refiner)"] + list(refiners)

    results = {config: {} for config in configs}
    for condition in CONDITIONS:
        condition_dir = os.path.join(args.keypoint_root, condition)
        if not os.path.exists(os.path.join(condition_dir, "manifest_keypoints.csv")):
            print(f"skipping {condition}: no manifest_keypoints.csv in {condition_dir}")
            continue
        paths = read_clips(condition_dir)
        raw, refined = {}, {name: {} for name in refiners}
        for entry in entries:
            if entry["video_id"] not in paths:
                continue
            clip = np.load(paths[entry["video_id"]])
            t = min(entry["frame"], clip.shape[0] - 1)
            raw[entry["key"]] = clip[t]
            for name, model in refiners.items():
                refined[name][entry["key"]] = refine(model, clip, device)[t]
        results["Stage 1 (no refiner)"][condition] = score(raw, entries, labels)
        for name in refiners:
            results[name][condition] = score(refined[name], entries, labels)
        print(f"scored {condition}")

    with open(os.path.join(args.out_dir, "refined_pck_nme.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    write_tables(results, configs, args.out_dir)


def write_tables(results, configs, out_dir):
    conditions = [c for c in CONDITIONS if c in results[configs[0]]]
    lines = [
        "Keypoint accuracy on the 100 hand-labeled WLASL frames, before and after Stage 2 refinement.",
        "Error = distance to the hand label on the clean frame / shoulder width. NME = mean error (lower is better);",
        "PCK@t = share of the 19 labeled points with error < t (higher is better).",
        f"Frames scored per condition: {results[configs[0]][conditions[0]]['frames_scored']}.",
        "",
    ]
    for metric, label, fmt in (("nme", "NME", "{:.3f}"), ("pck@0.1", "PCK@0.1 (%)", "{:.1f}"), ("pck@0.2", "PCK@0.2 (%)", "{:.1f}")):
        scale = 1 if metric == "nme" else 100
        lines += [f"### {label}, all 19 points", "", "| Condition | " + " | ".join(configs) + " |", "|---|" + "---|" * len(configs)]
        for c in conditions:
            cells = [fmt.format(results[cfg][c]["all"][metric] * scale) for cfg in configs]
            lines.append(f"| {c} | " + " | ".join(cells) + " |")
        degraded = [c for c in conditions if c != "clean"]
        if degraded:
            cells = [fmt.format(np.mean([results[cfg][c]["all"][metric] for c in degraded]) * scale) for cfg in configs]
            lines.append("| **avg of degraded** | " + " | ".join(f"**{x}**" for x in cells) + " |")
        lines.append("")
    lines += ["### NME by group, average of the degraded conditions", "", "| Group | " + " | ".join(configs) + " |", "|---|" + "---|" * len(configs)]
    degraded = [c for c in conditions if c != "clean"]
    for group in GROUPS:
        cells = [f"{np.mean([results[cfg][c][group]['nme'] for c in degraded]):.3f}" for cfg in configs]
        lines.append(f"| {group} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "refined_pck_nme.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print()
    print(text)


if __name__ == "__main__":
    main()
