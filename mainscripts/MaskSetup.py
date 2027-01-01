"""Prepare optional mask engines only after the operator confirms the plan."""

from dataclasses import dataclass
from functools import cache
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import unquote
from urllib.request import Request, urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1] / "resources" / "auto_mask"
MODELS = {"selfie": "selfie_multiclass_256x256.tflite",
          "sam31": "sam3.1_multiplex_fp16.safetensors"}
METHODS = {"selfie": ("selfie",), "sam31": ("sam31",), "combined": ("selfie", "sam31")}
LABELS = {"selfie": "SelfieMulticlass", "sam31": "SAM 3.1"}
LITE = ("ai-edge-litert", "backports.strenum")
SAM = ("psutil", "safetensors", "einops", "comfy-aimdo", "comfy-kitchen", "PyYAML")
CORE_FILES = ("comfy/ldm/sam3/detector.py", "comfy/sd1_tokenizer/vocab.json", "folder_paths.py")


@cache
def sources():
    return json.loads(Path(__file__).with_name("MaskSources.json").read_bytes())


def model_path(key):
    return ROOT / "models" / MODELS[key]


def _packages(method):
    engines = METHODS[method]
    if "selfie" in engines:
        yield "lite", LITE
    if "sam31" in engines:
        import torch
        # TorchVision must match the installed Torch build, even for CPU inference.
        tag = "cpu" if torch.version.cuda is None else "cu" + torch.version.cuda.replace(".", "")
        yield "sam", SAM
        yield "torchvision-" + tag, (tag,)


def package_paths(method):
    base = ROOT / "packages"
    return [base / group for group, _ in _packages(method)] + [base]


@dataclass(frozen=True)
class Step:
    title: str
    dest: Path
    keys: tuple
    kind: str = "file"
    local: Path | None = None

    @property
    def size(self):
        return sum(sources()[key]["size"] for key in self.keys)


def _installed(folder, keys):
    # Also recognize a manual installation made with the earlier flat layout.
    for key in keys:
        filename = _filename(key)
        name, version, _ = filename.split("-", 2)
        if not (folder / f"{name}-{version}.dist-info" / "METADATA").is_file():
            return False
        module = {"pyyaml": "yaml", "backports_strenum": "backports/strenum"}.get(name, name)
        if not (folder / module).is_dir():
            return False
    return True


def plan(method, selected, *, copy=False):
    """Describe the changes without network access, imports of extras or writes."""
    steps = []
    models = []
    engines = METHODS[method]
    for key in engines:
        target = model_path(key)
        source = Path(selected[key]) if selected.get(key) else None
        if source and source != target:
            if not source.is_file():
                raise ValueError(f"Choose an existing {LABELS[key]} file or clear its path to download.")
            if not copy or target.exists():
                continue
            if source.stat().st_size != sources()[key]["size"]:
                raise ValueError(f"Only the published {LABELS[key]} version can be copied. "
                                 "Use Generate selected to try a compatible local file in place.")
        else:
            source = None
            if target.is_file():
                if target.stat().st_size != sources()[key]["size"]:
                    raise ValueError(f"Unexpected file size. Move {target.name} aside or browse for another file.")
                continue
        models.append(Step(LABELS[key], target, (key,), local=source))

    for group, keys in _packages(method):
        if any(k not in sources() for k in keys):
            raise ValueError("This Torch build needs a matching manual TorchVision installation.")
        dest = ROOT / "packages" / group
        if _installed(dest, keys) or _installed(dest.parent, keys):
            continue
        label = {"lite": "LiteRT", "sam": "SAM libraries"}.get(group, "TorchVision")
        steps.append(Step(label, dest, keys, "wheels"))

    if "sam31" in engines:
        core = ROOT / "ComfyUI"
        if not all((core / name).is_file() for name in CORE_FILES):
            steps.append(Step("ComfyUI inference core", core, ("core",), "core"))
        license_file = ROOT / "models" / "SAM-LICENSE.txt"
        if any(s.keys == ("sam31",) for s in models) and not license_file.is_file():
            steps.append(Step("SAM license", license_file, ("license",)))

    steps.extend(models)
    for step in steps:
        if step.dest.exists():
            relative = step.dest.relative_to(ROOT).as_posix()
            raise ValueError(f"Move resources/auto_mask/{relative} aside before retrying. Existing files are kept.")
    if steps and (sys.platform != "win32" or sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32):
        raise ValueError("Automatic setup requires the Windows x64 Python 3.12 runtime.")
    if any(step.keys[0] in ("cpu", "cu130") for step in steps):
        import torch
        if torch.__version__.split("+")[0] != "2.14.0":
            raise ValueError("Use the project's PyTorch 2.14.0 runtime or provide a matching TorchVision build.")
    return steps


def _filename(key):
    return unquote(sources()[key]["url"].rsplit("/", 1)[-1])


def _stream(key, local):
    if local:
        return local.open("rb")
    request = Request(sources()[key]["url"], headers={"User-Agent": "DeepFaceLab/MaskSetup"})
    return urlopen(request, timeout=45)


def _transfer(key, local, dest, update):
    spec = sources()[key]
    total = 0
    digest = sha256()
    with _stream(key, local) as src, dest.open("xb") as out:
        while chunk := src.read(1024 * 1024):
            total += len(chunk)
            if total > spec["size"]:
                raise ValueError("File exceeds the expected size.")
            digest.update(chunk)
            out.write(chunk)
            update(total)
    if total != spec["size"] or digest.hexdigest() != spec["sha256"]:
        raise ValueError("File does not match the supported version (SHA-256).")


def _core(archive, target):
    # The application needs the pinned Python core, tokenizer and notices only.
    with ZipFile(archive) as bundle:
        for member in bundle.infolist():
            name = member.filename.partition("/")[2]
            wanted = name.startswith(("comfy/", "comfy_config/")) or name in ("folder_paths.py", "LICENSE")
            if member.is_dir() or not wanted:
                continue
            dest = target / name
            if not dest.resolve().is_relative_to(target):
                raise ValueError("Invalid core archive.")
            dest.parent.mkdir(exist_ok=True, parents=True)
            with bundle.open(member) as stream, dest.open("xb") as out:
                shutil.copyfileobj(stream, out)
    for name in ("LICENSE", *CORE_FILES):
        if not (target / name).is_file():
            raise ValueError("Incomplete SAM core.")


def _wheels(keys, work, target):
    # pip sees only the wheels verified in this directory. Never update the runtime.
    names = [_filename(key).split("-", 1)[0] for key in keys]
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-m", "pip", "--isolated", "install",
         "--no-index", "--no-deps", "--only-binary=:all:", "--no-compile", "--no-cache-dir",
         "--find-links", str(work), "--target", str(target), *names],
        env=dict(os.environ, TEMP=str(work), TMP=str(work), TMPDIR=str(work)),
        capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW, timeout=300,
    )
    if result.returncode or not _installed(target, keys):
        raise ValueError("Unable to install the verified packages. Check disk space and folder permissions.")
    # pip also generates console launchers tied to this exact interpreter path.
    # Keep them in the temporary directory. Inference uses only the libraries.
    for name in ("bin", "Scripts"):
        scripts = target / name
        if scripts.is_dir():
            scripts.rename(work / name)


def install(steps, progress, cancelled):
    """Publish only completed components. Reuse them if a later step is cancelled."""
    total = sum(step.size for step in steps)
    done = 0

    def report(text, count=0):
        if cancelled():
            raise InterruptedError
        progress(int(100 * (done + count) / total), text)

    for step in steps:
        try:
            report("Preparing " + step.title)
            step.dest.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=ROOT, prefix=".setup-") as tmp:
                work = Path(tmp)
                target = work / "ready"
                for key in step.keys:
                    output = work / _filename(key) if step.kind == "wheels" else work / "asset"
                    action = "Copying " if step.local else "Downloading "
                    report(action + step.title)
                    _transfer(key, step.local, output, lambda n: report(action + step.title, n))
                    done += sources()[key]["size"]
                report("Installing " + step.title)
                if step.kind == "core":
                    _core(output, target)
                elif step.kind == "wheels":
                    _wheels(step.keys, work, target)
                else:
                    target = output
                report("Finishing " + step.title)
                if step.dest.exists():
                    raise ValueError("Another installation changed this folder. Retry setup.")
                target.rename(step.dest)
        except InterruptedError:
            raise
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            raise ValueError(f"{step.title} setup failed. {error}") from error
