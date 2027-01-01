# DeepFaceLab (PyTorch fork)

[About](#about) · [Getting Started](#getting-started) · [Usage](#usage) · [Training Preview](#training-preview) · [Compatibility](#compatibility) · [FAQ](doc/FAQ.md) · [Repository Layout](#repository-layout) · [Support](#contact-and-support) · [License](#license)

## About

DeepFaceLab trains a face swap model from two sets of images. The **source**
supplies the identity. The **destination** supplies the scene, motion and
expressions. Merge the trained model into the destination frames to create
a video, or export a supported model for use in DeepFaceLive.

![DeepFaceLab examples showing mask editing, a training loss graph, face previews and a merged frame](doc/DFL_welcome.png)

*Mask editing, training and merging in the original DeepFaceLab project.*

### Why this fork?

This fork of [iperov's DeepFaceLab](https://github.com/iperov/DeepFaceLab)
uses PyTorch for training on Windows. One [batch file](DeepFaceLab.bat)
installs a local CPU or NVIDIA CUDA runtime and opens the workflow menu.
You can keep using the familiar `data_src`, `data_dst` and `model` folders.

## Getting Started

### First setup

1. Clone this branch or extract the full source tree to a writable folder on
   **64-bit Windows**. Install the Microsoft Visual C++ 2015–2022 x64 runtime
   if it is missing.
2. Double-click **`DeepFaceLab.bat`**. Press **1** for an NVIDIA GPU with a
   compatible CUDA driver, **2** for CPU only, or **0** to exit before downloading.
3. Stay online while setup downloads Python, PyTorch and any missing video
   tools. Leave the window open until the workflow menu appears.
4. The workflow menu creates `workspace\` and its folders automatically.
   Enter **R** to check the environment and **F** to open the workspace in Explorer.

Subsequent launches open the workflow menu directly. In this menu, **1**
restores missing folders and keeps existing files. See
[Installation](doc/INSTALLATION.md) to switch runtimes or set up offline.

<p align="right"><a href="#deepfacelab-pytorch-fork">Back to top</a></p>

## Usage

### From video to result

Try **Quick96** with two short clips you have permission to use. Put them
directly in `workspace\` as `data_src.mp4` and `data_dst.mp4`. Keep one video
per name, even if the extensions differ.

Enter each key and press **Enter**. An arrow means the next choice is in
a submenu. Use **0** to go back or exit.

| Step | Menu | What to do |
| --- | --- | --- |
| Extract frames | `2` then `3` | Choose the source frame rate. Extract all destination frames. |
| Find faces | `4` → `1` then `5` → `1` | Run automatic face detection on each set of frames. |
| Review faces | `4` → `4` and `5` → `4` | Check the aligned crops. Move wrong identities and bad detections out of each set. |
| Train | `6` → `3` | Create a Quick96 model, choose a device and watch the iteration count in the console. Press **Enter** in the preview to save and stop. |
| Merge | `7` → `3` | Select the same model and process the destination frames. |
| Make videos | `8` → `1` | Open `workspace\result.mp4` and `workspace\result_mask.mp4`. |

For higher resolutions or DFM export, choose [SAEHD or AMP](doc/MODEL_COMPATIBILITY.md)
before training. The [workflow guide](doc/guides/WORKFLOW.md) covers
manual face correction, XSeg masks, resuming training and merge settings.

### Training preview

Click the **Training preview** window before pressing a key. The graph shows
the iteration at the last preview refresh. The console shows live progress.

In the regular Quick96 view, read each row from left to right. You will see
the source, its reconstruction, the destination, its reconstruction and the
swap. Press **Space** for the masked view.

| Key | Action |
| --- | --- |
| **Space** | Cycle through available views, such as the regular and masked previews. |
| **P** | Refresh the current view with the latest samples. |
| **L** | Change the range of the loss graph. |
| **S** | Save the model and continue training. |
| **B** | Back up the last saved model. Press **S** first to include the latest changes. |
| **Enter** | Save the model and exit training. |

If the console says **Model already trained to target iteration**, see
[how to continue training](doc/FAQ.md#why-is-the-iteration-count-stuck).

### Command line

After first setup, open Command Prompt in the project folder. Arguments
go directly to the [shared launcher](launchers/dfl.bat).

```bat
DeepFaceLab.bat --help
DeepFaceLab.bat train --help
DeepFaceLab.bat envreport --verify
```

See [command-line examples](doc/guides/WORKFLOW.md#command-line-examples)
and the [individual batch files](launchers/).

<p align="right"><a href="#deepfacelab-pytorch-fork">Back to top</a></p>

## Compatibility

| Model | Train or resume | Merge | Export DFM |
| --- | --- | --- | --- |
| SAEHD | `6` → `1` | `7` → `1` | `E` → `1` |
| AMP | `6` → `2` | `7` → `2` | `E` → `2` |
| Quick96 | `6` → `3` | `7` → `3` | Unavailable |

**XSeg** trains and applies segmentation masks from the **X** menu.
To [preview and correct masks before training](doc/guides/AUTO_MASKS.md),
choose **X → 14** for source or **X → 15** for destination. You can
[combine pretrained models](doc/guides/AUTO_MASKS.md#combine-pretrained-models),
[filter possible occlusions](doc/guides/AUTO_MASKS.md#find-possible-occlusions)
and preview lip repairs. Refine individual masks with a brush or color bucket.
On first use, [optional setup](doc/guides/AUTO_MASKS.md#optional-engines)
can download the models or copy supported files you already have.
Both the review window and label editor require a GUI runtime.
See [model compatibility](doc/MODEL_COMPATIBILITY.md)
before reusing an older checkpoint, and [tested configurations](doc/VALIDATION.md)
for the scope of CPU and CUDA verification.

### Optional model data

You can start with your own clips. Generic XSeg weights, pretraining faces
and Quick96 initial weights are optional. See
[where to put optional files](doc/MODEL_COMPATIBILITY.md#optional-model-data).

## Repository Layout

```text
DeepFaceLab.bat    First setup, workflow menu and command line
doc/               User guides and illustrations
launchers/         Individual Windows batch files
mainscripts/       Extraction, training, merging and video commands
models/            Model implementations
runtime/           Local Python runtimes created by setup
tools/ffmpeg/      Local video tools, if downloaded
workspace/         Your clips, faces, checkpoints and results
```

### Workspace

| Path under `workspace\` | Contents |
| --- | --- |
| `data_src.mp4` and `data_dst.mp4` | Input videos |
| `data_src\` and `data_dst\` | Extracted frames, with face crops in each `aligned\` subfolder |
| `model\` | Saved models, training state and DFM exports |
| `data_dst\merged\` and `data_dst\merged_mask\` | Merged frames and their masks |
| `result.mp4` and `result_mask.mp4` | Final video and mask for the MP4 workflow |

Back up the workspace before re-extracting frames or starting a different
project. Keep media, models and local settings out of Git.

## Acknowledgments

Thanks to iperov and the contributors to
[DeepFaceLab](https://github.com/iperov/DeepFaceLab) and
[DeepFaceLive](https://github.com/iperov/DeepFaceLive).

## Contact and Support

### Communication groups

The [original DeepFaceLab project](https://github.com/iperov/DeepFaceLab#communication-groups)
lists a [Discord server](https://discord.gg/rxa7h9M6rH) for English and Russian
speakers. For discussions in Chinese, iperov also lists QQ group **124500433**
on the [DeepFaceLive community page](https://github.com/iperov/DeepFaceLive#communication-groups).

### How can I help the project?

- **Help this fork** by checking the [FAQ](doc/FAQ.md) and reporting bugs
  with the steps to reproduce them, your runtime variant and a short error
  excerpt. Remove usernames, local paths and private media before posting.
- **Support the original author** by starring [iperov's DeepFaceLab repository](https://github.com/iperov/DeepFaceLab).
  For YooMoney and Bitcoin donation details, see
  [iperov's donation section on DeepFaceLive](https://github.com/iperov/DeepFaceLive#how-can-i-help-the-project).

## Disclaimer

Use footage and likenesses with permission. Clearly disclose edited or
synthetic content when sharing your work.

## License

DeepFaceLab is distributed under the [GNU GPL v3](LICENSE). Separately
obtained tools, models and datasets may have their own terms.

<p align="right"><a href="#deepfacelab-pytorch-fork">Back to top</a></p>
