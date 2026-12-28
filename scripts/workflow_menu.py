"""Interactive Windows workflows using the same launchers as the command line."""

import json
import locale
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
        ("自動擷取人臉", "Extract faces (S3FD)", batch(f"extract-faces-{side}")),
        ("手動擷取人臉", "Extract faces manually", batch(f"extract-faces-{side}-manual")),
        ("選擇排序方式", "Choose a sort method", batch("dfl", "sort", "--input-dir", aligned)),
        ("開啟對齊人臉目錄", "Open aligned faces", Path(aligned)),
        ("調整尺寸", "Resize faces", batch(f"faces-{side}-resize")),
        ("還原原始檔名", "Recover filenames", batch(f"faces-{side}-recover-filename")),
        ("合併為 faceset.pak", "Pack faceset.pak", batch(f"faces-{side}-pack")),
        ("解開 faceset.pak", "Unpack faceset.pak", batch(f"faces-{side}-unpack")),
    ]
    if side == "src":
        tools.extend([
            ("增強人臉", "Enhance faces", batch("faces-src-enhance")),
            ("標示特徵點", "Draw landmarks", batch("faces-src-landmarks-debug")),
            ("儲存中繼資料", "Save metadata", batch("faces-src-save-metadata")),
            ("還原中繼資料", "Restore metadata", batch("faces-src-restore-metadata")),
        ])
    else:
        tools.extend([
            ("重新自動擷取，再手動補漏", "Re-extract automatically, then fix missed faces", batch("extract-faces-dst-manual-fix")),
            ("手動重擷取已刪除 aligned_debug 預覽圖的影格", "Re-extract frames with deleted aligned_debug previews", batch("extract-faces-dst-manual-reextract-debug")),
            ("開啟偵測結果目錄", "Open detection previews", Path(r"workspace\data_dst\aligned_debug")),
        ])
    return tools


def workflows():
    xseg = [("訓練 XSeg", "Train XSeg", train("XSeg"))]
    for side, label in (("src", "來源"), ("dst", "目標")):
        aligned = f"workspace\\data_{side}\\aligned"
        xseg.extend([
            (label + "／編輯標註", f"{side} / Edit labels", batch("dfl", "xseg", "editor", "--input-dir", aligned)),
            (label + "／套用已訓練遮罩", f"{side} / Apply trained masks", batch(f"xseg-apply-trained-masks-{side}")),
            (label + "／套用通用遮罩", f"{side} / Apply generic masks", batch(f"xseg-apply-generic-masks-{side}")),
            (label + "／取出已標註人臉（保留原檔請答 n）", f"{side} / Fetch labeled faces (answer n to keep originals)", batch(f"xseg-fetch-masks-{side}")),
            (label + "／移除已套用遮罩", f"{side} / Remove applied masks", batch(f"xseg-remove-applied-masks-{side}")),
            (label + "／刪除手動標註", f"{side} / Delete manual labels", batch(f"xseg-remove-labels-{side}")),
        ])
    models = ("SAEHD", "AMP", "Quick96")
    return {
        "1": ("建立工作目錄，保留現有檔案", "Prepare workspace and keep existing files", "init"),
        "2": ("擷取來源影片影格", "Extract source frames", batch("extract-frames-src")),
        "3": ("擷取目標影片全部影格", "Extract all destination frames", batch("extract-frames-dst-full-fps")),
        "4": ("來源人臉  data_src", "Source faces  data_src", face_tools("src")),
        "5": ("目標人臉  data_dst", "Destination faces  data_dst", face_tools("dst")),
        "6": ("訓練或續訓", "Train or resume", [
            *((m, m, train(m)) for m in models),
            ("AMP 來源對來源", "AMP source to source", train("AMP", src_only=True)),
        ]),
        "7": ("合併", "Merge", [(m, m, batch("merge-" + m.lower())) for m in models]),
        "8": ("輸出影片與遮罩", "Create result and mask videos", [
            ("MP4", "MP4", batch("result-video-mp4")),
            ("MP4 無損", "Lossless MP4", batch("result-video-mp4-lossless")),
            ("MOV 無損", "Lossless MOV", batch("result-video-mov-lossless")),
            ("AVI", "AVI", batch("result-video-avi")),
        ]),
        "X": ("XSeg 遮罩與訓練", "XSeg masks and training", xseg),
        "E": ("匯出 DFM", "Export DFM", [(m, m, batch(f"export-{m.lower()}-dfm")) for m in models[:2]]),
        "V": ("影片剪輯與降噪", "Video tools", [
            ("裁切來源影片", "Cut source video", batch("cut-video", r"workspace\data_src.*")),
            ("裁切目標影片", "Cut destination video", batch("cut-video", r"workspace\data_dst.*")),
            ("目標影格降噪", "Denoise destination frames", batch("denoise-frames-dst")),
        ]),
        "F": ("開啟工作目錄", "Open workspace", Path("workspace")),
        "R": ("檢查執行環境", "Verify environment", batch("dfl-envreport", "--verify")),
    }


def execute(action):
    if action == "init":
        for name in ("data_src", "data_dst", "model"):
            (Path("workspace") / name).mkdir(parents=True, exist_ok=True)
        print(r"workspace\data_src    workspace\data_dst    workspace\model")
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
    language = (locale.getlocale()[0] or "").lower()
    lang = 0 if language.startswith(("zh", "chinese")) else 1
    menus = workflows()
    status = 0
    while True:
        print(f"\n  DeepFaceLab    {variant}    workspace\\")
        for key, row in menus.items():
            print(f"  {key}  {row[lang]}")
        print(("  L  English     0  離開", "  L  繁體中文     0  Exit")[lang])
        try:
            key = input("\n> ").strip().upper()
            if key in ("0", "Q"):
                return 0
            if key == "L":
                lang = 1 - lang
                continue
            if key not in menus:
                continue
            action = menus[key][2]
            if isinstance(action, list):
                print("\n  " + menus[key][lang])
                for number, row in enumerate(action, 1):
                    print(f"  {number:2}  {row[lang]}")
                print(("   0  返回", "   0  Back")[lang])
                value = input("\n> ").strip()
                if value not in {str(i) for i in range(1, len(action) + 1)}:
                    continue
                action = action[int(value) - 1][2]
            try:
                status = execute(action)
            except OSError as error:
                print(error, file=sys.stderr)
                status = 1
            print(("結束代碼", "Exit code")[lang], status)
            input(("按 Enter 返回選單", "Press Enter to return to the menu")[lang])
        except EOFError:
            return status
        except KeyboardInterrupt:
            return 130
