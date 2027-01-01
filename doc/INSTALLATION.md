# Installation and startup

[Home](../README.md) · [Windows first run](#windows-first-run) · [Switch runtimes](#switch-runtimes) · [Offline setup](#offline-setup) · [FAQ](FAQ.md)

## Windows first run

Use a writable folder on 64-bit Windows. Keep the entire project together,
including `launchers\`, `scripts\` and the runtime lock files. The first
online setup needs internet access and the Microsoft Visual C++ 2015–2022
x64 runtime.

Double-click [DeepFaceLab.bat](../DeepFaceLab.bat) without arguments.

| Key | What happens | When to choose it |
| --- | --- | --- |
| **1** | Install `cuda-gui` with PyTorch for CUDA 13.0. | You have an NVIDIA GPU and a compatible driver. |
| **2** | Install `cpu-gui` with the CPU build of PyTorch. | You want to run on the CPU, including in a VM without CUDA. |
| **0** | Exit before downloading files. | You want to prepare an offline installation or return later. |

You can start without a system Python, a separate CUDA Toolkit, FFmpeg or
FFprobe. Setup leaves the NVIDIA driver and the system `PATH` unchanged.

Keep the window open during download and verification. Checking the files
can take several minutes. When the workflow menu appears, its header shows
the active variant. Choose **R** to verify the environment, then follow the
[first project guide](guides/WORKFLOW.md). Later launches reuse the selected
runtime, so you can work offline with local media and models.

## What setup installs

| Location | Purpose |
| --- | --- |
| `runtime\versions\` | Each verified runtime has its own Python interpreter and dependencies. |
| `runtime\active-runtime.txt` | The launcher reads this file to select the runtime for this project. |
| `tools\ffmpeg\` | Project-local FFmpeg and FFprobe, when needed for online setup. |
| `.cache\portable-runtime\` | Download cache that setup can reuse. |
| `workspace\` | The workflow menu creates `data_src\aligned`, `data_dst\aligned` and `model` on startup. Press **F** to open the workspace or **1** to recreate missing folders. |
| `resources\auto_mask\` | Only the [mask review window](guides/AUTO_MASKS.md#optional-engines) installs optional models and libraries here, after you confirm. |

**Python.** Setup can use an existing CPython 3.11 or newer to build the
runtime. If it cannot find one, Windows PowerShell and `tar.exe` prepare a
temporary interpreter from the [pinned Python download](../runtime-python.json).
DeepFaceLab itself uses the project's Python 3.12.11. The
[runtime lock](../runtime-lock.json) lists the PyTorch builds and dependencies.

**Video tools.** Online setup with `--activate` checks for both `ffmpeg.exe`
and `ffprobe.exe` in `tools\ffmpeg\` and on `PATH`. If neither location has
a complete pair, setup verifies the download of
[Gyan's Windows Essentials build](https://github.com/GyanD/codexffmpeg/releases/tag/9.1)
against the SHA-256 recorded in the [installer](../scripts/build_runtime.py)
and fills in missing local files. It keeps existing files. A complete local
pair takes priority when running video commands.

## Switch runtimes

Close running tasks in this project. Open **Command Prompt** in the project
folder and choose a variant from the table.

| Variant | PyTorch | XSeg label editor |
| --- | --- | --- |
| `cuda-gui` | NVIDIA CUDA | Yes |
| `cpu-gui` | CPU | Yes |
| `cuda-nogui` | NVIDIA CUDA | No |
| `cpu-nogui` | CPU | No |

For example, to switch to CUDA, run the following command and wait for it
to finish. Substitute `cpu-gui` to switch back to CPU.

```bat
launchers\dfl-setup-runtime.bat cuda-gui --activate
```

Activation selects the verified runtime for this copy of DeepFaceLab.
It leaves `workspace\` in place. Use the setup helper for changes and keep
the generated runtime files intact. The `nogui` variants omit the Qt label
editor. Training previews use OpenCV and can still open a window.

### Verify the installation

Run the following commands from the same folder, or choose **R** in the
menu for the environment report.

```bat
DeepFaceLab.bat --self-test
DeepFaceLab.bat envreport --verify
```

Read the verification summary. A CPU installation can pass all required
checks while CUDA checks are unavailable. If a required check fails, see
[setup troubleshooting](FAQ.md#installation).

## Offline setup

Use the same project revision and runtime variant on both machines. This
example prepares `cpu-gui`. Substitute the same variant in every command
and path if you need another one.

1. On a connected computer with CPython 3.11 or newer, open Command Prompt
   in the project folder. Run the following with that Python interpreter.

   ```bat
   python -I -B scripts\build_runtime.py fetch-offline-inputs --variant cpu-gui
   ```

2. Copy the full `offline-inputs\cpu-gui\` directory alongside the same
   project files on the offline computer. Preserve the directory structure.
   For video processing, also supply `ffmpeg.exe` and `ffprobe.exe` in
   `tools\ffmpeg\` or on `PATH`. The offline inputs cover the Python runtime
   and its dependencies. Video tools are separate.
3. From the offline project folder, run the setup helper directly.

   ```bat
   launchers\dfl-setup-runtime.bat cpu-gui --activate --offline --offline-inputs "offline-inputs\cpu-gui"
   ```

4. Double-click `DeepFaceLab.bat` and choose **R**. Offline setup uses the
   supplied Python archive if it needs a temporary interpreter. If inputs
   are missing or fail verification, prepare them again on the connected
   computer.

### Advanced setup options

- Add `--artifact-cache "<cache-directory>"` to the setup command to use a
  different download cache.
- Leave `DFL_SETUP_PYTHON` unset for automatic discovery. An explicit
  override must point to a Python executable. The setup helper needs
  `py -3` or `python` on `PATH` to validate the override.

[Process your first pair of videos](guides/WORKFLOW.md)
