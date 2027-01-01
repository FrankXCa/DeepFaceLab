# Review automatic masks before training

[Workflow](WORKFLOW.md#add-xseg-masks-if-needed) · [Model compatibility](../MODEL_COMPATIBILITY.md) · [Installation](../INSTALLATION.md)

Use **X → 14** for `data_src\aligned` or **X → 15** for
`data_dst\aligned`. Both commands open the same review window. Start
with a few faces from a trusted working copy. Keep an independent backup.

To use pretrained models without training your own XSeg, try
[Selfie + SAM 3.1](#combine-pretrained-models). You can include a
pretrained Whole Face XSeg model if you already have one.

## Try one face

The workflow menu creates both `aligned` folders automatically. Choose **F**
to open the workspace. To test just one side, prepare only that side.

| Starting material | Source | Destination |
| --- | --- | --- |
| Ordinary photos or frames | Put them in `data_src` and choose **4 → 1** to extract faces. | Put them in `data_dst` and choose **5 → 1**. |
| Aligned DeepFaceLab JPGs with embedded landmarks | Copy them to `data_src\aligned` and choose **X → 14**. | Copy them to `data_dst\aligned` and choose **X → 15**. |

In the review window, **Open folder** opens the selected `aligned` folder.
Click **Refresh** after copying files. Renaming a regular photo to `.jpg`
does not add the landmarks that masks require.

1. Stop training and close other programs editing this folder. Open
   `DeepFaceLab.bat` with a GUI runtime and choose the source or destination
   command. Use loose aligned `.jpg` files. If the folder contains
   `faceset.pak`, unpack a separate copy into an empty folder first.
2. Select a face. Keep the default **Selfie + SAM 3.1** or choose
   **GrabCut** to try a [method](#choose-a-method) without extra files.
   Click **Generate selected**. If anything is missing, review the
   [setup prompt](#optional-engines) before downloading. Generation saves
   a proposal and leaves the JPG unchanged.
3. Compare **Aligned face**, **Current mask** and **Proposed mask**.
   **Masks only** shows included pixels in white and excluded pixels in
   black. Keep visible brows, eyes and lips. Look for hair, glasses,
   hands and faces near the edge of the frame. [Correct a mask](#correct-a-mask)
   if the proposal misses part of the face or covers an object.
4. Choose **Apply selected** and confirm, or use **Skip** to leave the
   face alone. **Unskip** brings the proposal back without running the
   model again. **Undo selected** restores the previous JPG.
5. Start a fresh training process after applying or undoing masks so the
   loader reads the updated samples.

**Current mask** shows the full-face training target before data
augmentation. **Saved in JPG** means the face has an applied mask.
**From landmarks** means training uses the landmark outline.
**Proposed mask** shows the draft. Applying it moves that mask to the
current preview and clears the draft. Manual polygons remain available
for training XSeg.

## Combine pretrained models

1. Choose **Selfie + SAM 3.1**. The window selects **GPU** when a
   compatible GPU is available and **CPU** otherwise. You can switch to
   CPU for this session. The choice also applies to standalone SAM and
   XSeg. Selfie and GrabCut always run on CPU.
   Leave the paths blank to [download missing files](#optional-engines)
   when you generate a draft. You can also choose **Set up…** in advance.
2. Leave **Use XSeg** off to start from Selfie's face mask. To add
   a pretrained 256-pixel **Whole Face** model, check **Use XSeg** and
   select its trusted `XSeg_256.npy`. If you put your own weights in
   `resources\xseg_generic_model\`, the window suggests that file.
   This option keeps XSeg pixels supported by Selfie or SAM.
3. Choose **Generate selected** to check a few examples first. Use
   **Generate new** to process the rest. Both combinations ask SAM
   to exclude hands, hair, glasses frames and beards. A mouth detection
   can keep visible lips where a beard overlaps. Check dark lenses,
   transparent frames and anything covering the mouth.
4. Inspect **Check first** items. To spot-check **Batch ready** items,
   [filter possible occlusions](#find-possible-occlusions) and
   [compare lip suggestions](#compare-lip-suggestions).
   Use **Apply ready** for the automatic selection or **Apply all drafts**
   for both groups.
   You can still edit any applied mask later with **Brush…**.

These models run only while generating drafts. You can close the review
window, reopen the folder and finish reviewing without loading the models.
The face-swap trainer reads the mask stored in each JPG.

## Process a folder

The **Entire folder** controls below the file list include faces hidden
by the current filter. **Regenerate…** shows the counts for both scopes
before you start.

| Button | Scope |
| --- | --- |
| **Generate new** | Create drafts only for **New** faces. Skip existing drafts, applied masks and manual labels. The default landmark outline alone does not count as an applied mask. |
| **Regenerate…** | Try a different method on faces without an applied mask, or on all supported faces. This only generates drafts. |
| **Apply ready** | Write only **Batch ready** drafts to the JPGs. Leave **Check first** drafts pending. |
| **Apply all drafts** | Write both **Batch ready** and **Check first** drafts after one confirmation. Exclude skipped and failed faces. |
| **Undo all** | Restore the previous JPG for each face with an available backup, including faces changed in earlier runs. |

**Batch ready** is an automatic assessment. Viewing a face leaves the
classification unchanged. **Apply selected** on one face writes its
proposal directly after confirmation, even when it says **Check first**.

For example, with 6 **Batch ready** and 10 **Check first**, choose
**Apply all drafts (16)** and confirm **Apply 16 masks** to use all
proposals. If you choose **Apply ready (6)** first, **Apply all drafts (10)**
will cover the remaining ten. Use **Skip** before applying to leave
individual drafts out.

**Apply all drafts** includes pending proposals from earlier runs, edited
drafts and drafts that replace existing masks. The confirmation shows
how many saved masks are affected and how many drafts are outside the
current filter. Manual labels stay intact. Stop training and close other
editors before writing the JPGs.

### Compare methods

**Generate new (0)** means there are no new faces. Changing methods
alone leaves drafts untouched. Choose a method and click **Regenerate…**.

- **Unapplied only** includes new faces and drafts without a mask stored
  in the JPG. It skips applied masks even when the face has a newer draft.
- **All faces** also creates drafts for faces with applied masks.
  Compare **Current mask** with **Proposed mask**. These replacements
  are marked **Check first**.

Both choices keep JPGs, manual labels and applied masks unchanged. Skipped
faces stay skipped. Faces with manual labels are marked **Check first**.
A successful prediction replaces the previous draft, including
brush and lip edits. **Undo** restores applied JPGs only. Keep a separate
copy of the aligned folder and its review database to retain both drafts.

For one face, use **Generate selected** below the previews and confirm
replacement. With multiple faces selected, this button only processes
**New** faces in the selection.

### Read the Generation column

**Status** shows whether a face has a pending draft or an applied mask.
**Generation** shows what happened to that face the last time you generated
drafts. Hover over a result for details. Pixel comparisons use the
**previous draft** for that face.

| Generation | Meaning |
| --- | --- |
| **Done** | Generation finished. The mask pixels match the previous draft. |
| **Done · Changed** | The new mask pixels differ from the previous draft. |
| **Done · New** | The face had no pending draft. It may already have a saved mask. |
| **Done · Replaced** | A new draft replaced an unreadable one. No pixel comparison was possible. |
| **—** | The face was outside the selected scope or generation ended before reaching it. |
| **Queued** | The face is waiting for a result. |
| **Failed** | Generation failed. Select the face for details. |

For example, choose **Regenerate… → Unapplied only** after applying
six masks. Those six rows show **Applied** under **Status** and **—**
under **Generation**. Their saved masks remain in use.

Applying drafts updates **Status**. The generation results stay visible
when you apply masks or change filters. **Refresh** or reopening the
window clears the column until you generate again. Drafts stay on disk.

## Find possible occlusions

Select **Possible occlusions** above the file list to find drafts and
accepted masks with signs of an obstruction or a gap inside the face.
Narrow the list by choosing a region. The same face can appear in several filters.

| Filter | What to check |
| --- | --- |
| **Eyes / glasses** | Keep eyes visible through clear lenses. Exclude opaque frames, dark lenses that hide the eyes and other objects in front of them. |
| **Hands** | Check fingers crossing the face, including the spaces between them. |
| **Hair / beard** | Check hair crossing the face, especially near brows and lips. |
| **Mouth gaps** | Check whether the gap is a real obstruction. Use **Lip suggestions** to find drafts with an optional repair. |

The combined methods reuse SAM detections. They check for hands up to
the cheek and jaw edges and look for hair and glasses farther inside the face.
Detecting a pair of glasses flags the image for inspection. Only the frame
detection removes pixels, so check dark lenses and reflections yourself.
All methods also flag large gaps around an eye, the mouth or the inner
face. Filters can miss thin frames or flag a correctly excluded object.
Spot-check some unflagged drafts.

After applying, return to a region filter and open an applied
mask with **Brush…** to refine it. The original inspection tags stay in
the local review database with each saved version, even after a brush
edit. **Undo selected** restores the previous version and its tags.
Older proposals have no region tags.

Filtering leaves the mask and its **Batch ready** or **Check first** status unchanged.
**Apply ready** and **Apply all drafts** both work across the entire folder.
To work only on visible rows, select them and use **Apply selected**.
Choose one **Check first** item at a time.

## Compare lip suggestions

Rows marked **Lips** have an optional repair. Filter by **Lip suggestions**
to see the largest changes first. The count is in 256 × 256 mask pixels.
Select one face and choose **Lip repair…** to see the original mouth, the draft and the
proposed addition side by side. Gold marks the added area.
The suggestion is limited to the outer lip contour and a small
margin. It needs face or mouth evidence from SAM and respects the same
object exclusions as the draft. A missed object can still get through.

- **Cancel** keeps your current choice. **Use repair** updates the
  proposal only. Open the comparison again and choose **Remove repair**
  to go back. A changed proposal is marked **Check first**.
- For a partial correction, choose the closer version and open **Brush…**.
  Saving a brush edit replaces the proposal and clears its lip suggestion.
- **Apply selected** and **Apply all drafts** write the version shown in
  **Proposed mask**. **Apply ready** skips drafts with a chosen repair.
  Applying a draft discards unused suggestions. **Undo selected**
  restores the previous JPG.

Keep visible lips, teeth, tongue and natural shadows inside an open mouth.
Exclude foreground objects such as a finger, straw or microphone. If the
source mostly shows closed mouths, include clear speaking and smiling
frames of that same person. Fixing a mask cannot supply missing expressions.

## Correct a mask

Select **one face** and click **Brush…**. The editor starts with the
pending proposal. If there is none, it uses the applied mask or the
landmark outline. You can start this way without an XSeg model.
To start from manual include and exclude polygons instead, click
**From labels…**. This previews a raster at the aligned image size
and keeps the polygons available for XSeg training.

Green marks the included part of the face. Use the same rule for both
sets. For example, keep visible skin behind clear lenses and erase the
opaque frames. Keep visible eyebrows. A hand covering an eye should
remain outside the mask.

| Control | Action |
| --- | --- |
| **Add** (`A`) or **Erase** (`E`) | Drag with the left button. Right drag always erases. Shift-click joins the previous stroke of the same kind with a straight line. |
| **Bucket** (`B`) | Hover to preview a connected area of similar photo colors. Left-click to include a yellow area. Right-click to remove a pink area. |
| `[` and `]` | Change brush size or bucket tolerance. Smaller values give finer control. |
| Wheel, middle drag, `0` | Zoom around the pointer, pan and fit the image. |
| **Overlay**, **Original**, **Mask** | Change the view. Original is read-only. Hold Space on the canvas to see the photo temporarily. |
| `Ctrl+Z`, `Ctrl+Y` or `Ctrl+Shift+Z` | Undo one stroke or fill, or redo it. **Reset** returns to the opening mask and can itself be undone. |

The bucket compares each pixel with the clicked color. It stops at
an existing mask boundary. Similar colors can connect across a shadow
or a thin frame. If the preview spills over, reduce the tolerance or
draw the boundary with the brush first.

**Save proposal** replaces the pending draft for this face. It does
not write to the JPG. Review the result in the main window and choose
**Apply selected** to use it for training. **Cancel** discards the
current edits. After applying, **Undo selected** restores the previous
JPG. Restart training to reload the changed files.

## Review a folder

- Use Ctrl or Shift to select multiple rows. **Generate selected** works
  on new faces in that selection. **Generate new** processes the entire
  folder and leaves previous proposals, skipped faces and protected files alone.
- Filter by **Batch ready** or **Check first**. Spot-check eligible drafts,
  especially glasses, hands and facial hair. The checks flag unusual coverage,
  large gaps around eyes or lips and some uncertain edges. A gap can be
  a real obstruction. Edited proposals are marked **Check first**.
- **Apply selected** on multiple rows accepts only **Batch ready** proposals.
  Use **Apply selected** on one face to approve a flagged draft separately.
  Choose **Apply all drafts** to include every pending flagged draft.
- **Stop** finishes the current face. Reopen the folder and continue
  with **Generate new**, **Apply ready**, **Apply all drafts** or **Undo all**. Each undo goes
  back one accepted version per matching file. An undo discards pending
  proposals for that version.
- Use **Failed** for details and **Refresh** after correcting the problem.
  A file or proposal changed elsewhere must be reviewed again. Lossy
  mask compression and metadata that cannot fit in the JPEG are rejected.

The file `.aligned.mask-review.sqlite3` beside `aligned` contains proposals
and original photos for undo. Treat it and the temporary `-wal` and `-shm`
files as private face data. Use a local disk. Close the window before
moving the folder and keep the database with it. Renaming or editing a
JPG can break the match. Removing the database loses pending reviews
and undo history. The older direct XSeg actions do not use this history.

## Choose a method

The window opens with **Selfie + SAM 3.1** selected, even if you have a
local XSeg model. The menu lists methods in order of average face mask
overlap in a portrait comparison using generic Whole Face weights for
XSeg. Results can vary with the photos and the XSeg model you use.

| Method | Setup | What to check |
| --- | --- | --- |
| [Selfie + SAM 3.1](#combine-pretrained-models) | Install both optional engines. **Use XSeg** adds a pretrained Whole Face model. | Inspect the object boundaries and compare suggested lip repairs. |
| XSeg 256 | Browse to trusted `XSeg_256.npy` weights. Choose CPU or GPU and set **Model crop** to the crop used to train the model. | Choose **Whole face** for WF weights. **Match input** assumes the model and aligned face use the same crop. Conversion requires source landmarks. |
| SAM 3.1 | Optional local core and compatible multiplex `.safetensors` weights. CPU or GPU. | Queries the face and mouth, and uses eyes only when their presence is sufficiently confident. Check lips, glasses and any nearby faces. |
| Selfie | Optional [SelfieMulticlass model](#selfie) with LiteRT on CPU. | Uses the face-skin class. Inspect eyes, mouth and hair. |
| GrabCut | Included, CPU only. Starts from facial landmarks and separates the face from the background using image colors. | A hand close to skin tone can blend into the face. Check glasses frames and the hairline. |

Select **XSeg 256** to use `workspace\model\XSeg_256.npy` when present.
The methods produce a 256 × 256 mask in the original alignment. A larger
aligned JPG keeps its original image resolution. A failed prediction
leaves the original alone.

## Optional engines

Use a [Windows x64 GUI runtime](../INSTALLATION.md). Opening the window,
switching methods and reviewing drafts work offline. GrabCut is included.
XSeg uses weights you provide. The other methods offer two ways to start.

| What you have | What to do |
| --- | --- |
| No model files | Select a face and choose **Generate selected**. Check the files, download size and terms. **Set up and generate** installs the missing components and creates a draft. |
| A supported model on disk | Choose **Browse…** for each file you have. Choose **Set up…** and confirm to copy those models into the project and download the missing components. The source files stay in place. |

**Set up…** also works with an empty folder. To use a local file in place
for this session, browse to it and choose **Generate selected** directly.
You still get a prompt if libraries are missing. Choose **Cancel** to
leave setup unchanged. Generating a draft leaves the aligned JPG untouched
until you choose **Apply selected**, **Apply ready** or **Apply all drafts**.

Allow about 36 MB of downloads for Selfie or 1.9 GB for both engines on a
fresh CUDA setup. Copying both supported models reduces the download to
about 131 MB. Allow extra disk space for installation. Downloads start
only after confirmation. Setup uses public sources and never sends images.

The [file list](../../mainscripts/MaskSources.json) pins download locations,
sizes and SHA-256 checksums. Setup verifies each download and model copy.
It keeps models in `resources\auto_mask\models\`, optional Python libraries
in `packages\` and the SAM core in `ComfyUI\` under the same parent.
These files stay separate from the runtime and are ignored by Git.
The next session finds them automatically. Switching between CPU and CUDA
builds may require a matching TorchVision download.

Use **Stop** to interrupt setup. A pending transfer or installation can
take a moment to stop. Completed components stay available. Choose **Set up…**
again to retry. If an existing file or folder conflicts with setup, close
the window and move just the named item aside before retrying.
Keep any files you supplied yourself.

### Selfie

Choose **Selfie** and click **Set up…** to install LiteRT and Google's
`selfie_multiclass_256x256.tflite`. If you already have the model,
select it with **Browse…** before starting setup.
The [model guide](https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter)
describes the six output classes. This method uses the face-skin class.

### SAM 3.1

Setup uses the [Comfy-Org conversion](https://huggingface.co/Comfy-Org/sam3.1)
named `sam3.1_multiplex_fp16.safetensors`. Review
[Meta's SAM license](https://github.com/facebookresearch/sam3/blob/8a0d491a3db545df8ef4a72893a01dbb5de8a33d/LICENSE).
The reader uses the `detector.` tensors and skips the tracker. Renaming
a `.pt` file does not convert it. Other compatible multiplex weights can
be used in place. Setup only copies files matching the pinned version.

The adapter imports a [specific ComfyUI core](https://github.com/Comfy-Org/ComfyUI/tree/0df3a9ad36e5b8edd36cda568a3a2475a9b3f7fd)
locally. It does not start a server, load custom nodes or change a separate
ComfyUI installation. Use only trusted local code and weights.

## Command line

Use `--status` to read folder counts without opening the window.
Omit it to review a trusted folder interactively.

```bat
DeepFaceLab.bat xseg auto --input-dir "workspace\data_src\aligned" --status
DeepFaceLab.bat xseg auto --input-dir "workspace\data_dst\aligned"
```
