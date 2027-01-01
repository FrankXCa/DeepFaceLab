# From two videos to a finished result

[Home](../../README.md) · [Installation](../INSTALLATION.md) · [Models](../MODEL_COMPATIBILITY.md) · [FAQ](../FAQ.md)

For a first run, choose two short clips with one clearly visible face in
each. Use **Quick96** to check the whole workflow. If you plan to export
a DFM file, start with **SAEHD** or **AMP** instead.

[Prepare clips](#prepare-the-clips) · [Extract frames](#extract-frames) · [Review faces](#extract-and-review-faces) · [XSeg](#add-xseg-masks-if-needed) · [Train](#train-save-and-resume) · [Merge](#merge-the-destination-frames) · [Encode](#create-the-videos) · [Commands](#command-line-examples)

## Prepare the clips

Double-click `DeepFaceLab.bat`. After [first setup](../INSTALLATION.md),
type a menu key and press **Enter**. Return to the menu after each task.
In a sequence like `4` → `1`, choose **4** first, then **1** in the submenu.

The menu creates missing folders at startup. Choose **F** to open `workspace\`.
Place the videos next to the folders with the same names.

```text
workspace/
├── data_src.mp4    Identity to learn
├── data_dst.mp4    Scene, expressions, timing and audio to keep
├── data_src/       Source frames
│   └── aligned/    Extracted source faces
├── data_dst/       Destination frames
│   └── aligned/    Extracted destination faces
└── model/          Training checkpoints
```

Keep only one `data_src.*` and one `data_dst.*` video. The launchers look
up files by name. To start a separate project, close all tasks, move the
previous `workspace\` somewhere safe and choose **1** again.

To trim a clip, choose `V` → `1` for source or `V` → `2` for destination.
The cut file has `_cut` in its name. Move the original aside, then rename
the cut file to `data_src` or `data_dst`, keeping its extension.

## Extract frames

1. Choose **2** for the source. Enter `0` to extract every frame or a
   lower frame rate to sample a long clip. Choose PNG or JPG.
2. Choose **3** for the destination. This extracts every frame so the
   finished result can follow the original timing.
3. Check that both frame folders contain images. Keep the destination
   video in place for the final encoding step.

Repeating extraction replaces frames with the selected extension. Back up
any files you want to keep and avoid mixing frames from different clips.
The optional `V` → `3` denoising command changes destination frames in place.

## Extract and review faces

Run `4` → `1` on the source and `5` → `1` on the destination. The S3FD
detector finds faces and writes aligned crops into each side's `aligned\`
folder. Choose `4` → `4` and `5` → `4` to inspect them in Explorer.

Keep a range of poses and expressions for the intended identity on each
side. Move unrelated faces, false detections and badly aligned crops to a
separate folder. For each destination frame, keep only the crop you intend
to replace. The aligned images contain landmarks and the original frame's
filename. Re-encoding them in an image editor can strip this data.

### Fix selected destination frames

1. Open **`5` → `11`** to inspect `workspace\data_dst\aligned_debug\`.
   The automatic destination pass creates these previews.
2. Move just the preview images for the affected frames out of
   `aligned_debug\`. Keep the original frames in `data_dst\`.
3. Choose **`5` → `10`**. The manual extractor visits frames whose preview
   is missing. Move the mouse to position the box, use the wheel to resize
   it and left-click to lock it. Press **Enter** to accept visible landmarks
   or **Space** to skip a frame.
4. Check the updated crops with `5` → `4` and remove any unwanted duplicates.

Use `5` → `9` for a new automatic extraction followed by manual correction
of missed faces. For a manual pass from the start, use `4` → `2` or `5` → `2`.

### Organize a faceset

Back up the aligned folder before sorting, resizing or unpacking.
Choose **4** for source or **5** for destination, then choose a tool.

| Key | Action |
| --- | --- |
| `3` | Choose a sorting method. Sorting can rename or move images. |
| `5` | Resize aligned faces. |
| `6` | Recover original filenames from face metadata. |
| `7` | Pack faces into `faceset.pak`. Answer **n** to keep the original images. |
| `8` | Unpack a trusted `faceset.pak`. Confirming replaces matching images and removes the pack after extraction. |

Source tools also include enhancement (`4` → `9`), drawing landmarks
(`4` → `10`), saving metadata (`4` → `11`) and restoring it (`4` → `12`).

## Add XSeg masks if needed

Skip this step for a basic first run. Use XSeg when the face boundary
needs more control, for example when hair or a hand covers part of a face.

Open **X**. With a GUI runtime, draw labels on representative aligned faces,
train XSeg with **1**, then apply the trained masks to the desired set.
You can also use [separate generic weights](../MODEL_COMPATIBILITY.md#optional-model-data).

To make drafts without training XSeg, open [auto mask review](AUTO_MASKS.md).
The default [Selfie + SAM 3.1](AUTO_MASKS.md#combine-pretrained-models)
asks before downloading missing components. Choose GrabCut to work
without extra model files.
Choose **Generate new** and inspect the overlays.
Hover over a result in the [Generation column](AUTO_MASKS.md#read-the-generation-column)
for details. **Done** means the generated mask matches the previous draft.
Look for **Applied** under **Status** to confirm a saved mask.
[Filter for possible occlusions](AUTO_MASKS.md#find-possible-occlusions)
to check eyes behind glasses and objects crossing the face. Compare optional
[lip repairs](AUTO_MASKS.md#compare-lip-suggestions) or use the
[brush or color bucket](AUTO_MASKS.md#correct-a-mask) to correct a draft.
Use **Apply ready** for **Batch ready** drafts or **Apply all drafts** to
include **Check first** as well. Both actions span the entire folder.
Use **Apply selected** to confirm one face at a time.
Existing masks and manual labels are protected by default.

| Action in the XSeg menu | Source | Destination |
| --- | --- | --- |
| Edit manual labels | `2` | `8` |
| Apply the XSeg model from `workspace\model\` | `3` | `9` |
| Apply a generic model | `4` | `10` |
| Copy labeled faces to the sibling `aligned_xseg\` folder | `5` | `11` |
| Remove applied masks | `6` | `12` |
| Delete manual labels | `7` | `13` |
| Generate, review, correct and undo masks | `14` | `15` |

Manual labels are your polygons. Applied masks are raster masks stored
in the aligned images. Back up the images before removing either. When
fetching labeled faces, answer **n** to keep the originals.

## Train, save and resume

1. Choose **6**, then **1** for SAEHD, **2** for AMP or **3** for Quick96.
   Create a named model for the first run. Select the device and answer
   the model prompts in the console.
2. Check that the iteration count advances. Early previews may look noisy.
   Use [the preview shortcuts](../../README.md#training-preview) to switch
   views and refresh samples.
3. Press **S** in the preview to save. Once saving finishes, **B** backs
   up the saved files. During training, DeepFaceLab also saves after the
   first iteration and at 25-minute intervals.
4. Press **Enter** in the preview to save and exit. Wait for the command
   to finish before moving or copying model files.
5. To resume, choose **6**, the same model type and the same saved name.
   Check the restored iteration count in the console.

For SAEHD and AMP, **Target iteration** is the total goal across sessions.
If the model is at 10,000 and you want another 2,000 steps, set the target
to 12,000. Set it to `0` to train until you stop. See
[changing a saved target](../FAQ.md#why-is-the-iteration-count-stuck).

## Merge the destination frames

Choose **7** and the same model number and name used for training.
Keep the original destination frames and their aligned faces together.
The merger uses the metadata in those faces to locate each replacement.

- For a first pass, answer **n** to **Use interactive merger?**. Choose
  the merge settings and worker count in the console. Start with one
  worker if memory is limited. Leave super-resolution off for a basic merge.
- For interactive adjustment, answer **y**. At **Use saved session?**,
  choose **y** to keep per-frame settings when the frame paths still match.
  The merger checks the input files and reprocesses changed frames, even
  when their names and sizes are unchanged. Older sessions without input
  checksums need one pass to refresh their results. Choose **n** to start
  with fresh settings. Press **Tab** to switch
  between help and the frame view. In the frame view, use **,** and **.**
  to step backward and forward. **Shift + .** processes remaining frames.
  Wait for processing to finish before leaving with **Esc**.

Check for matching PNG files under `workspace\data_dst\merged\` and
`workspace\data_dst\merged_mask\`. Inspect a few frames near the beginning,
middle and end before encoding.

## Create the videos

Choose **8** and select a format. The menu uses PNG files from
`merged` and `merged_mask`. Keep only the current sequence in both
folders. The filenames must match in order, including capitalization
before the extension. For example, `00042.png` needs a mask named
`00042.png`. If a frame is missing, complete the merge before encoding.
A frame missing from both folders cannot be detected by comparing them.

| Choice | Format | Files under `workspace\` |
| --- | --- | --- |
| `1` | MP4 | `result.mp4` and `result_mask.mp4` |
| `2` | Lossless MP4 | `result.mp4` and `result_mask.mp4` |
| `3` | Lossless MOV | `result.mov` and `result_mask.mov` |
| `4` | AVI | `result.avi` and `result_mask.avi` |

Both videos use the same frame rate from the destination video. Only the
result includes audio when available. MP4 and MOV use AAC. AVI uses
uncompressed PCM to keep sound aligned, which takes more space. The
lossless options and all mask videos use H.264 at CRF 0 after conversion
to YUV 4:2:0. Color conversion can change RGB values.

Both videos are encoded and checked before either previous file is
replaced. Leave space for both new files. If encoding fails, the old
files stay in place. The two MP4 options share filenames, so move an
earlier result aside if you want to keep both versions.

To create a pair from the command line, add `--mask-dir` to
`videoed video-from-sequence`. The silent mask uses the output name with
`_mask` before the extension. Omit `--mask-dir` to create just one video.

For use in DeepFaceLive, you can [export a DFM](../MODEL_COMPATIBILITY.md#export-a-dfm)
directly from a trained SAEHD or AMP model. Merging and encoding are optional
for that workflow.

## Command-line examples

After setup, run these examples from **Command Prompt** in the project
folder. Relative paths resolve from the project root. Quote paths with
spaces. The launcher returns the command's exit code.

Open the source label editor with the first command. The second command
runs the face enhancer on the source set. Run only the command you need.

```bat
DeepFaceLab.bat xseg editor --input-dir "workspace\data_src\aligned"
DeepFaceLab.bat facesettool enhance --input-dir "workspace\data_src\aligned"
```

Train or resume SAEHD with the usual workspace folders.

```bat
DeepFaceLab.bat train --model SAEHD --model-dir "workspace\model" ^
  --training-data-src-dir "workspace\data_src\aligned" ^
  --training-data-dst-dir "workspace\data_dst\aligned"
```

To merge the same model without opening the interactive window, use one
worker and separate directories for input frames, outputs and masks.
The console can still ask for the model, device and merge settings.

```bat
DeepFaceLab.bat merge --model SAEHD --model-dir "workspace\model" ^
  --input-dir "workspace\data_dst" --aligned-dir "workspace\data_dst\aligned" ^
  --output-dir "workspace\data_dst\merged" --output-mask-dir "workspace\data_dst\merged_mask" ^
  --non-interactive --worker-count 1
```

The [individual launchers](../../launchers/) provide shortcuts for fixed
workflows. The training scripts use `--no-preview --silent-start` and select
the most recent model of that type. Initial setup can still prompt. Training
saves and exits at the target. Use **Ctrl+C** to save and stop earlier.
The sorting scripts select histogram sorting. To trim another clip, drop
it on [cut-video.bat](../../launchers/cut-video.bat).
