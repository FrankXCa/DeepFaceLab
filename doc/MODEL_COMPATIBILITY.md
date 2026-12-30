# Model compatibility

[Home](../README.md) · [Workflow](guides/WORKFLOW.md) · [Validation](VALIDATION.md) · [FAQ](FAQ.md)

## Choose a model

| Goal | Model | Train | Merge | Export DFM |
| --- | --- | --- | --- | --- |
| Try the complete video workflow at 96 × 96 | Quick96 | `6` → `3` | `7` → `3` | Unavailable |
| Choose the resolution, face coverage and autoencoder architecture | SAEHD | `6` → `1` | `7` → `1` | `E` → `1` |
| Adjust how strongly the source identity appears during merging | AMP | `6` → `2` | `7` → `2` | `E` → `2` |
| Learn a mask from labeled faces | XSeg | `X` → `1` | [Apply masks](guides/WORKFLOW.md#add-xseg-masks-if-needed) | Unavailable |

**Quick96** is a convenient way to check extraction, training and masked
merging before investing in a larger model. To move to SAEHD or AMP, reuse
the aligned faces and start a new model.

**SAEHD** offers `df` and `liae` architectures, including `df-ud` and
`liae-ud`. Choose resolution and architecture when you create the model.
Higher resolutions require more memory. Use a new name if you want to try
a different architecture while keeping your checkpoint.

**AMP** has two separate morph controls. The training setting ranges from
`0.1` to `0.5`. The merge setting ranges from `0` to `1`. Higher merge
values use more of the source identity. The additional `6` → `4` option
uses the source aligned folder for both sides. For two different clips,
choose `6` → `2`.

**XSeg** learns which pixels belong inside a mask. Training uses manually
labeled faces when available and falls back to applied masks if no manual
labels exist. You can draw labels without pretrained weights using a GUI
runtime. For full head coverage in SAEHD or AMP, prepare XSeg masks for
both sets of faces.

## Where SAEHD and AMP use memory

Choose the training device when you start the model. Under **Running On**,
the training summary shows where the primary weights, optimizer state and
learning rate dropout masks live. For example, `cuda:0` means the first
CUDA device. A mask value of `off` means dropout is disabled.

- **GPU placement preference** (`models_opt_on_gpu`) is saved for older
  checkpoints. Choosing `n` leaves the weights and optimizer on the selected
  device. To reduce GPU memory use, try a smaller batch size.
- **Learning rate dropout** (`lr_dropout`) accepts `n` for off and `y` for on.
  The legacy value `cpu` works like `y`. Both generate masks on the device
  holding the weights. SAEHD disables dropout during pretraining.

## Reuse a checkpoint

A **checkpoint** contains the files needed to keep training. A **DFM**
contains an inference model for a compatible face swap application.
Keep the checkpoint after exporting.

1. Close the trainer and back up the entire `workspace\model\` folder.
   Work on a copy when trying a model from an older DeepFaceLab version.
   Only open model files from a source you trust.
2. Keep the files from the same save together. For a model named `demo`,
   the SAEHD set includes `demo_SAEHD_data.dat`, component files such as
   `demo_SAEHD_encoder.npy` and the matching optimizer state.
3. Open **6** and choose the original model type and saved name. Check
   the loaded iteration, resolution and architecture in the console.
4. Run a short session on the copy, save, then reopen it. Confirm that
   the iteration count advanced and the preview still looks as expected.

Compatibility with older TensorFlow checkpoints depends on the exact
architecture, options and saved components. If a component is missing or
incompatible, restore a complete matching save. Keep the original files
until you have verified both training and merging on the copy.

## Export a DFM

Save and exit training. In the workflow menu, choose **E**, choose the model
type and select the saved model by name. For a model named `demo`, look in
`workspace\model\` for the following files.

| Model | Exported file | Inputs |
| --- | --- | --- |
| SAEHD | `demo_SAEHD_model.dfm` | Aligned face (`in_face:0`) |
| AMP | `demo_AMP_model.dfm` | Aligned face (`in_face:0`) and morph value (`morph_value:0`) |

In a compatible DeepFaceLive installation, copy the exported file into
`userdata\dfm_models\` before startup. Select the model in **Face swap (DFM)**.
For AMP, use a version that supports the **Morph factor** control. Check the
result on a short clip in the application you intend to use.

## Optional model data

### Generic XSeg masks

Choose `X` → `4` for source or `X` → `10` for destination. Supply the files
below yourself. If the face type is missing, the command asks for it.

| File under `resources\xseg_generic_model\` | Purpose |
| --- | --- |
| `XSeg_256.npy` | Required weights |
| `XSeg_data.dat` | Optional face type metadata |

To select a model directory explicitly, run this command from the project
folder. Change the paths to suit your project.

```bat
DeepFaceLab.bat xseg apply --input-dir "workspace\data_src\aligned" --model-dir "resources\xseg_generic_model"
```

For your own trained XSeg model in `workspace\model\`, use `X` → `3` or
`X` → `9`. Applying a model writes masks into the aligned files.

### Pretraining data and initial weights

- **SAEHD and XSeg** accept `--pretraining-data-dir "<directory>"` on the
  [train command](guides/WORKFLOW.md#command-line-examples). Enable pretraining
  in the model options. Supply a top-level `faceset.pak` or a flat folder
  of DeepFaceLab faces with the lowercase `.jpg` extension. Each usable
  sample needs a recognized face type and 68 finite pairs of landmark
  coordinates.
- **Quick96** accepts `--pretrained-model-dir "<directory>"` for initial
  component weights on a new model. Resuming loads the saved components.
- **AMP** has no external pretraining dataset option.

Keep any optional weights and datasets outside Git. Check their terms
before use.
