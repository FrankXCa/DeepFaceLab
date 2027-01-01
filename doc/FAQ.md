# Frequently asked questions

[Home](../README.md) · [Installation](#installation) · [Training](#training) · [Faces and masks](#faces-and-masks) · [Merging and export](#merging-and-export)

## Installation

### Why does pressing 1 open the workspace setup?

The first launch asks which runtime to install. Once a runtime is active,
the launcher opens the workflow menu and creates missing workspace folders.
Here **1** repeats that step without replacing any files. Check the variant
in the menu header. To change between CPU and
CUDA, follow [Switch runtimes](INSTALLATION.md#switch-runtimes).

### Do I need Python, FFmpeg or FFprobe first?

The online installer can supply all three. Start with a double-click on
`DeepFaceLab.bat`. Passing command-line arguments skips the setup menu,
so finish the first installation before running `train` or `--help`.
For a disconnected computer, follow [Offline setup](INSTALLATION.md#offline-setup).

### What if setup stops or the selected runtime is missing?

Open Command Prompt in the project folder and run `DeepFaceLab.bat` to
keep the error visible. Check that the full source tree is present, the
folder is writable and the drive has room for downloads and extraction.
For a path length error, try a fresh copy in a shorter writable folder.

If the launcher reports a missing runtime or interpreter, run the
[setup helper](INSTALLATION.md#switch-runtimes) for your variant and verify
the installation. If security software reports a detection, review the
alert and the source of the files before retrying. Keep protection enabled.

### Why is CUDA unavailable?

Check the variant in the menu header. A CPU variant can pass verification
without a CUDA device. For GPU training, use a CUDA variant, a compatible
NVIDIA driver and a GPU visible to PyTorch. Run **R** to check CUDA, then
select the GPU when the training command asks for a device.

A virtual machine that exposes only a virtual display adapter can use the
CPU runtime. To use the host GPU, run on a system where the CUDA check
detects it. ONNX Runtime uses the CPU in all four variants. PyTorch device
selection for training is separate.

### Why do video commands fail under another Windows account?

Run **R** from the affected account. Check that it can read and execute
both video tools and write to `workspace\`. If the tools come from `PATH`,
verify that both are available to that account. Online setup keeps existing
files, so reinstalling over an unreadable local pair can leave the same
permissions in place.

## Training

### Why is the iteration count stuck?

Read the console first. **Model already trained to target iteration** means
the model has reached its saved goal. The preview can stay open with very
little GPU activity. To continue an SAEHD or AMP model, follow these steps.

1. Press **Enter** in the preview to exit.
2. Choose **6** and select the same model type and saved name.
3. In the **console**, press **Enter** during the two-second prompt to
   override model settings.
4. Set **Target iteration** above the current count, or enter `0` for
   unlimited training. Confirm the remaining settings and watch the count
   advance.

If the console count is increasing but the graph is behind, press **P**
in the preview to refresh it.

### Why does Space seem to do nothing?

Click inside **Training preview**. The header shows the current view and
the number of available views. **Space** cycles through them. A single
view such as `[1/1]` has nowhere to cycle. **P** refreshes samples. **L**
changes the loss history range between full history and the last 5,000,
10,000, 50,000 or 100,000 iterations. Short runs can look identical at
several ranges.

For the preview window, start from **6** in the menu. The fixed training
batch files use `--no-preview`. See [all preview keys](../README.md#training-preview).

### How do I save a backup or stop training?

While training, press **S** in the preview and wait for the save to finish.
Press **B** to back up those files, or **Enter** to save and exit. For
training with `--no-preview`, use **Ctrl+C** in the console and wait for
the trainer to close. Keep the full model folder together when moving a
[checkpoint](MODEL_COMPATIBILITY.md#reuse-a-checkpoint).

### What can I change if CUDA runs out of memory?

For SAEHD or AMP, lower the batch size through the settings override.
If the model still does not fit, create a new model at a lower resolution.
Leave the old checkpoint under its original name. A small Quick96 project
can help verify the rest of the workflow.

## Faces and masks

### Why does extraction pick the wrong clip?

Keep one video named `data_src` and one named `data_dst` with their
respective extensions in `workspace\`. A second file with the same base
name can be selected even if the extension differs. To use a trimmed
clip, move the original aside and remove the `_cut` suffix.

### Can I fix just a few missed faces?

Yes. Use the [selected frame workflow](guides/WORKFLOW.md#fix-selected-destination-frames).
Move only the affected debug previews out of `aligned_debug\` and run
`5` → `10`. The `5` → `9` option starts a new automatic pass first.

### How do I edit XSeg labels without pretrained weights?

The label editor needs `cpu-gui` or `cuda-gui`. Choose `X` → `2` for
source or `X` → `8` for destination to draw labels. Applying a generic
model is a different action and requires [XSeg weights](MODEL_COMPATIBILITY.md#generic-xseg-masks).
To apply your own trained XSeg model, use `X` → `3` or `X` → `9`.

## Merging and export

### Why are parts of the destination unchanged?

Check the destination crops and the corresponding `aligned_debug\` previews.
The merger needs aligned faces with the original frame metadata. Restore
the original aligned files if an external editor stripped that information.
Inspect the matching mask frames before encoding.

### Why is the result silent or missing frames?

Keep the original `data_dst` video in `workspace\`. The result can include
audio only when the destination has an audio track. The mask video is
always silent. Check that both merge folders contain the complete PNG
sequence and select `png` when encoding. See [Create the videos](guides/WORKFLOW.md#create-the-videos).

### Can I import a DFM to resume training?

Use the complete saved checkpoint for training. A DFM is an inference
export. SAEHD and AMP can [export a DFM](MODEL_COMPATIBILITY.md#export-a-dfm)
from the **E** menu. Quick96 can train and merge within DeepFaceLab.

[Report a reproducible issue](../README.md#contact-and-support)
