# DeepFaceLab for Windows

**Double-click [DeepFaceLab.bat](DeepFaceLab.bat) in the project folder.** On first launch, press `1` for NVIDIA CUDA, `2` for CPU, or `0` to exit without downloading anything. [First setup](#first-setup) downloads the required files and opens the workflow menu.

Later launches go directly to the menu. Enter a number or letter and press Enter. Use `0` to go back or quit.

## From video to result

| Key | Action |
| --- | --- |
| `1` | Create missing `workspace\data_src`, `workspace\data_dst` and `workspace\model` folders. Existing data stays in place. |
| `F` | Open `workspace` in Explorer. Place one source video and one destination video here, for example `data_src.mp4` and `data_dst.mp4`. Keep just one video per stem. |
| `2`, `3` | Extract source frames and full-rate destination frames. Repeating extraction replaces existing frames with the selected extension. |
| `4`, `5` | Extract and review source and destination faces. Use the submenus for manual corrections, sorting and faceset tools. Aligned faces go into each side's `aligned` folder. |
| `X` | Edit masks, train XSeg or apply masks. XSeg Editor requires a GUI runtime. |
| `6` | Train or resume SAEHD, AMP or Quick96. Choose a model and device at the console. The training preview uses OpenCV. Press S to save or Enter to finish. |
| `7` | Merge with the matching model. Output goes to `workspace\data_dst\merged` and `workspace\data_dst\merged_mask`. |
| `8` | Write the result and mask videos. For MP4 these are `workspace\result.mp4` and `workspace\result_mask.mp4`. |
| `E` | Export SAEHD or AMP to DFM. Quick96 supports training and masked merging only. |
| `V`, `R` | Cut videos or denoise destination frames with `V`. Run environment checks with `R`. |

Keep a backup before sorting, denoising or removing masks. A few menu choices affect existing files.

- `5` → `9` starts another extraction before manual corrections. For selected frames, remove their images from `aligned_debug` and choose `5` → `10`.
- XSeg **Fetch** copies labeled faces into the sibling `aligned_xseg` directory. Fetching labels and packing a training faceset both keep the originals by default. Unpacking a trusted `faceset.pak` replaces matching files and removes the packed copy after extraction.
- Cutting a video creates a file with `_cut` in its name. To use it for extraction, move the original aside and rename the cut file to `data_src` or `data_dst` with its extension.

## Training preview

Click the **Training preview** window to give it keyboard focus. **Space** cycles through the available views. **P** refreshes the current view with the latest samples. The header shows the page number, view name and loss history range. The iteration shown on the graph belongs to that preview. Follow the console for live progress.

| Key | Action | 操作 |
| --- | --- | --- |
| Space | Next view | 切換預覽，例如一般與遮罩畫面 |
| P | Refresh preview | 更新目前預覽 |
| L | Cycle loss history range | 切換損失曲線的顯示範圍 |
| S | Save | 儲存模型 |
| B | Create backup | 建立備份 |
| Enter | Save and exit training | 儲存並結束訓練 |

## First setup

Use 64-bit Windows with the Microsoft Visual C++ 2015–2022 x64 runtime. Choose a writable project folder and connect to the internet for the first installation. Keep the window open until the menu appears. Verifying the installed files can take several minutes.

You can start without Python, FFmpeg or FFprobe installed. Setup uses a suitable Python 3.11+ if available. Otherwise it uses Windows PowerShell and the built-in `tar.exe` to prepare a temporary copy of the project's pinned Python. The application always runs with its own interpreter.

Online setup with `--activate` checks for FFmpeg and FFprobe in `tools\ffmpeg\` and on `PATH`. If neither location provides both tools, it downloads [Gyan's Windows Essentials build](https://github.com/GyanD/codexffmpeg/releases/tag/9.1) using a pinned [SHA-256](https://www.gyan.dev/ffmpeg/builds/packages/ffmpeg-9.1-essentials_build.zip.sha256) and fills in missing tools under `tools\ffmpeg\`. Existing files are kept. A complete local pair takes priority. Setup leaves the system `PATH` unchanged.

Choose one runtime. The CUDA variants also require an NVIDIA GPU and compatible driver.

| Runtime | Torch | XSeg Editor |
| --- | --- | --- |
| `cuda-gui` | CUDA | Yes |
| `cuda-nogui` | CUDA | No |
| `cpu-gui` | CPU | Yes |
| `cpu-nogui` | CPU | No |

For command-line setup or to switch variants, open a Windows command prompt in the project folder. Substitute the variant you want.

```bat
launchers\dfl-setup-runtime.bat cuda-gui --activate
DeepFaceLab.bat --self-test
DeepFaceLab.bat envreport --verify
```

Offline setup uses the pinned Python archive from the prepared inputs when needed. It makes no downloads. To process videos offline, provide both executables in `tools\ffmpeg\` or on `PATH` before using video commands.

```bat
launchers\dfl-setup-runtime.bat cpu-gui --activate --offline --offline-inputs "<input-directory>"
```

Setup also accepts `--artifact-cache "<cache-directory>"`. To override the setup interpreter, set `DFL_SETUP_PYTHON` to a Python executable. The helper needs `py -3` or `python` on `PATH` to validate an explicit override. Leave it unset for automatic setup.

The selected interpreter lives in `runtime\versions`. Activation verifies the runtime and sets `runtime\active-runtime.txt`. Use the setup helper to switch variants. Keep these generated files separate from your data and avoid installing extra packages into a runtime. Normal application commands use only the selected interpreter. ONNX Runtime currently runs inference on the CPU in all four variants.

## Command line

Arguments to `DeepFaceLab.bat` go directly to [the shared launcher](launchers/dfl.bat). It resolves relative paths from the project root and returns the command's exit code. Quote paths containing spaces.

```bat
DeepFaceLab.bat --help
DeepFaceLab.bat train --help
DeepFaceLab.bat xseg editor --input-dir "workspace\data_src\aligned"
DeepFaceLab.bat facesettool enhance --input-dir "workspace\data_src\aligned"
```

[Individual batch files](launchers/) remain available. The fixed training scripts use `--no-preview --silent-start` to resume the most recent model of that type. Initial setup can still prompt. With preview disabled, training saves and exits at the target iteration. Press `Ctrl+C` to save and stop earlier. If the model has already reached its target, raise **Target iteration** or set it to `0` for unlimited training.

The fixed sorting scripts use histogram sorting. Use the menu for interactive training or a choice of sorting method. To cut a different file, drop it on `launchers\cut-video.bat`.

Use `--non-interactive --worker-count 1` to skip the interactive merge window and use one worker. The console can still prompt for the model, device and merge settings. Give the input frames, output images and output masks distinct directories. Basic masked merging leaves super-resolution off. Enabling it uses FaceEnhancer.

## Optional model data

- Ordinary XSeg training uses labeled faces or masks in the aligned folders. Manual editing works without a pretrained model.
- Generic XSeg application uses a compatible `XSeg_256.npy` and optional `XSeg_data.dat` in `resources\xseg_generic_model`. To choose a different directory, use `DeepFaceLab.bat xseg apply --input-dir "<aligned>" --model-dir "<model>"`.
- For SAEHD or XSeg pretraining, use `train` with `--pretraining-data-dir "<directory>"` and enable pretraining in the model options. Supply a top-level `faceset.pak` or flat lowercase `.jpg` DFL face files. Each usable face needs a recognized face type and 68 finite two-dimensional landmarks.
- Quick96 can take initial weights via `--pretrained-model-dir`. AMP has no external dataset-pretraining option.

Keep user media, checkpoints, optional models and machine-specific settings outside Git. The [license](LICENSE) covers the project. Check the terms for any separately obtained tools or model data.
