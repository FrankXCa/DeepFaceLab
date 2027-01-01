"""Interactive Windows workflows using the same launchers as the command line."""

import json
import os
from pathlib import Path
import subprocess
import sys


def batch(name, *args):
    return (f"launchers\\{name}.bat", *args)


def train(model, *, src_only=False):
    dst = "src" if src_only else "dst"
    return batch("dfl", "train", "--model", model,
                 "--training-data-src-dir", r"workspace\data_src\aligned",
                 "--training-data-dst-dir", f"workspace\\data_{dst}\\aligned",
                 "--model-dir", r"workspace\model")


def face_tools(side):
    aligned = f"workspace\\data_{side}\\aligned"
    tools = [
        ("Extract faces (S3FD)", batch(f"extract-faces-{side}")),
        ("Extract faces manually", batch(f"extract-faces-{side}-manual")),
        ("Choose a sort method", batch("dfl", "sort", "--input-dir", aligned)),
        ("Open aligned faces", Path(aligned)),
        ("Resize faces", batch(f"faces-{side}-resize")),
        ("Recover filenames", batch(f"faces-{side}-recover-filename")),
        ("Pack faceset.pak", batch(f"faces-{side}-pack")),
        ("Unpack faceset.pak", batch(f"faces-{side}-unpack")),
    ]
    if side == "src":
        tools.extend([
            ("Enhance faces", batch("faces-src-enhance")),
            ("Draw landmarks", batch("faces-src-landmarks-debug")),
            ("Save metadata", batch("faces-src-save-metadata")),
            ("Restore metadata", batch("faces-src-restore-metadata")),
        ])
    else:
        tools.extend([
            ("Re-extract automatically, then fix missed faces", batch("extract-faces-dst-manual-fix")),
            ("Re-extract frames with deleted aligned_debug previews", batch("extract-faces-dst-manual-reextract-debug")),
            ("Open detection previews", Path(r"workspace\data_dst\aligned_debug")),
        ])
    return tools


def workflows():
    xseg = [("Train XSeg", train("XSeg"))]
    for side in ("src", "dst"):
        aligned = f"workspace\\data_{side}\\aligned"
        xseg.extend([
            (f"{side} / Edit labels", batch("dfl", "xseg", "editor", "--input-dir", aligned)),
            (f"{side} / Apply trained masks", batch(f"xseg-apply-trained-masks-{side}")),
            (f"{side} / Apply generic masks", batch(f"xseg-apply-generic-masks-{side}")),
            (f"{side} / Fetch labeled faces (answer n to keep originals)", batch(f"xseg-fetch-masks-{side}")),
            (f"{side} / Remove applied masks", batch(f"xseg-remove-applied-masks-{side}")),
            (f"{side} / Delete manual labels", batch(f"xseg-remove-labels-{side}")),
        ])
    for side in ("src", "dst"):
        aligned = f"workspace\\data_{side}\\aligned"
        xseg.append((f"{side} / Generate and review auto masks",
                     batch("dfl", "xseg", "auto", "--input-dir", aligned)))
    models = ("SAEHD", "AMP", "Quick96")
    return {
        "1": ("Prepare workspace and keep existing files", "init"),
        "2": ("Extract source frames", batch("extract-frames-src")),
        "3": ("Extract all destination frames", batch("extract-frames-dst-full-fps")),
        "4": ("Source faces  data_src", face_tools("src")),
        "5": ("Destination faces  data_dst", face_tools("dst")),
        "6": ("Train or resume", [
            *((m, train(m)) for m in models),
            ("AMP source to source", train("AMP", src_only=True)),
        ]),
        "7": ("Merge", [(m, batch("merge-" + m.lower())) for m in models]),
        "8": ("Create result and mask videos", [
            ("MP4", batch("result-video-mp4")),
            ("Lossless MP4", batch("result-video-mp4-lossless")),
            ("Lossless MOV", batch("result-video-mov-lossless")),
            ("AVI", batch("result-video-avi")),
        ]),
        "X": ("XSeg masks and training", xseg),
        "E": ("Export DFM", [(m, batch(f"export-{m.lower()}-dfm")) for m in models[:2]]),
        "V": ("Video tools", [
            ("Cut source video", batch("cut-video", r"workspace\data_src.*")),
            ("Cut destination video", batch("cut-video", r"workspace\data_dst.*")),
            ("Denoise destination frames", batch("denoise-frames-dst")),
        ]),
        "F": ("Open workspace", Path("workspace")),
        "R": ("Verify environment", batch("dfl-envreport", "--verify")),
    }


def prepare_workspace():
    for name in ("data_src/aligned", "data_dst/aligned", "model"):
        (Path("workspace") / name).mkdir(parents=True, exist_ok=True)


def execute(action):
    if action == "init":
        prepare_workspace()
        print(r"workspace\data_src\aligned    workspace\data_dst\aligned    workspace\model")
    elif isinstance(action, Path):
        os.startfile(action)
    else:
        return subprocess.run(action).returncode
    return 0


def run():
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    manifest = Path(sys.executable).with_name("runtime-manifest.json")
    try:
        variant = json.loads(manifest.read_bytes())["canonical"]["variant"]
    except (OSError, ValueError, KeyError):
        variant = "unknown"
    try:
        prepare_workspace()
    except OSError as error:
        print(f"Could not prepare the workspace. Fix the folder and choose 1 to retry.\n{error}", file=sys.stderr)
    menus = workflows()
    status = 0
    while True:
        print(f"\n  DeepFaceLab    {variant}    workspace\\")
        for key, (label, _) in menus.items():
            print(f"  {key}  {label}")
        print("  0  Exit")
        try:
            key = input("\n> ").strip().upper()
            if key in ("0", "Q"):
                return 0
            if key not in menus:
                continue
            label, action = menus[key]
            if isinstance(action, list):
                print("\n  " + label)
                for number, (option, _) in enumerate(action, 1):
                    print(f"  {number:2}  {option}")
                print("   0  Back")
                value = input("\n> ").strip()
                if value not in {str(i) for i in range(1, len(action) + 1)}:
                    continue
                action = action[int(value) - 1][1]
            try:
                status = execute(action)
            except OSError as error:
                print(error, file=sys.stderr)
                status = 1
            print("Exit code", status)
            input("Press Enter to return to the menu")
        except EOFError:
            return status
        except KeyboardInterrupt:
            return 130
