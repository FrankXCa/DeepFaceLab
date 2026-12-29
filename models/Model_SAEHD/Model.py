"""SAEHD — official DeepFaceLab SAEHD model on the torch foundation
(Phase 6A: structural skeleton, wiring, compatibility foundation;
Phase 6B: single-device training semantics — the official loss
stack, train closures, update routing and preview rendering).

The official TF source is preserved verbatim in ``Model_tf.py`` (dead
reference, never imported — project convention, like
``ModelBase_tf.py`` / ``discriminators_tf.py``).

Official behavior preserved (structure/wiring layer):
- ``on_initialize_options``: the complete official option set and the
  official first-run/override prompts (resolution/face_type/archi
  validation loop with the official ``u``/``d``/``t``/``c`` modifier
  rules, the official dimension clipping + even rounding, pretrain
  coupling, ``gan_model_changed`` / ``pretrain_just_disabled``
  detection) — unchanged;
- ``on_initialize``: the official structural portion — device/data
  format, archi parsing, component construction through the Phase 3F
  ``nn.DeepFakeArchi`` factory (official Encoder/Inter/Decoder
  constructors and names), the official ``nn.CodeDiscriminator`` /
  ``nn.UNetPatchDiscriminator`` (Phase 3F) creation rules, the
  official three-optimizer construction (AdaBelief/RMSprop, Phase
  3E2) with the official ``lr=5e-5`` / ``lr_dropout``-``lr_cos=500``
  coupling / ``clipgrad`` -> clipnorm rules and the official
  ``src_dst_trainable_weights`` architecture/random-warp rules, the
  official ``model_filename_list`` (official ``.npy`` filenames,
  ``[model, file]`` pairs for components and ``(opt, file)`` tuples
  for optimizers), the official 637-657 component load/init loop
  (official ``pretrain_just_disabled`` inter re-init rule and
  ``gan_model_changed`` D_src re-init rule kept), and the official
  sample-generator wiring (migrated samplelib);
- ``AE_merge`` / ``AE_view``: the official inference functions. The
  official TF session-run graph is replaced by an eager
  ``torch.no_grad`` forward pass over the same component chain (the
  official inference boundary — no gradient bookkeeping; NumPy in
  ``model_data_format``, NumPy out, exactly like the official
  ``tf_sess.run`` caller contract used by ``predictor_func`` / the
  merger);
- Phase 6B training semantics (official behavior preserved):
  ``onTrainOneIter`` (the official L767-782 driver: sample fetch,
  the always-run src_dst step, the code-D step iff
  true_face_power != 0 and not pretrain, the D_src step iff
  gan_power != 0, the official two-scalar loss return = the per-
  sample vector means), the train closures (``_src_dst_train`` /
  ``_D_train`` / ``_D_src_dst_train`` = the official L574-605
  closures) with the complete official loss stack (blur_out_mask
  target rewrite, the softened loss masks incl. the official dead-
  code style-mask override, the DSSIM/MSE/mask-head/eyes-mouth
  terms, the face-style moments term, the background-style
  dssim+MSE content term, the true-face generator term, the GAN
  generator terms, the masked-training TV + bg-anti-MSE terms,
  the code-D and D_src discriminator losses), the official
  per-optimizer gradient ownership (src_dst_trainable_weights /
  code_discriminator / D_src) and update order;
  ``onGetPreview`` (the official L785-855 preview layout);
- ``predictor_func`` / ``get_MergerConfig``: official, unchanged
  (the ``merger`` package is importable under the torch foundation);
- ``get_model_filename_list`` / ``onSave`` / ``should_save_preview_
  history``: official, unchanged (component saves go through the
  Phase 4 Saveable engine — official raw pickle protocol-4
  ``.npy`` streams);
- the official top-level lifecycle (Phase 5 ``models/ModelBase.py``)
  is used unchanged: data.dat-gated resume, the two distinct
  iteration counters, the 24-slot autobackup ring.

Documented torch adaptations (Phase 6A):
- no TF placeholders / session graph: the eight official
  placeholders (warped_src/dst, target_src/dst, target_srcm/dstm,
  _em) are removed — the torch foundation feeds tensors directly and
  executes eagerly on ``nn.device`` (the Phase 2 device model);
- the official ``tf.device`` placement contexts (models on GPU /
  optimizer vars on CPU) are replaced by the Phase 2 co-location
  semantics: everything lives on ``nn.device``. The official
  ``models_opt_on_gpu`` option is kept and the official
  ``optimizer_vars_on_cpu`` computation is preserved as a
  signature-parity kwarg to the Phase 3E2
  ``initialize_variables`` (documented placement deviation,
  numerics unchanged — Phase 3E2/4/5 pattern);
- the official archi validation is an interactive re-prompt loop in
  ``on_initialize_options``; a headless torch run has no re-prompt,
  so ``on_initialize`` additionally VALIDATES the stored archi
  string explicitly (invalid base / modifier / empty opts / >2
  parts -> ``ValueError``). This hardening cannot change the
  behavior of any valid official configuration;
- the official silent re-initialization on a MISSING component file
  (``do_init = not model.load_weights(...)``) is replaced by the
  Phase 4/5 strict policy: a missing required file on resume fails
  with an explicit ``FileNotFoundError`` (all-or-nothing; a corrupt
  file already fails strictly in the Phase 4 engine). The OFFICIAL
  intentional re-init rules (``pretrain_just_disabled`` -> inter(s),
  ``gan_model_changed`` -> D_src) are preserved exactly;
- ``export_dfm`` (DFM/ONNX via tf2onnx) is Phase 11 — the method
  exists and fails explicitly;
- Phase 6B training translation: the official per-GPU TF graph
  (the loss stack, nn.gradients, the src_dst_train / D_train /
  D_src_dst_train session closures) becomes native eager torch —
  the migrated ops (nn.dssim / nn.gaussian_blur / nn.style_loss /
  nn.total_variation_mse / nn.sigmoid_cross_entropy) with the
  official per-sample (N,) loss vectors; the multi-GPU
  average_gv_list gradient averaging is the identity for the
  single-device port; the official per-closure fresh gradients are
  made explicit by zeroing each optimizer group's .grad before
  every backward (no stale accumulation); the D closures detach
  the generator-produced inputs (code / pred), exactly reproducing
  the official nn.gradients(loss, D_weights)-only variable sets —
  the D steps update no generator weight; the official update
  order (src_dst step first, then the D steps on the post-update
  weights) is preserved.

Phase 12 Commit 4 — official multi-GPU (multi-replica) training
semantics, restored for both SAEHD architecture families (df +
liae):

- Official semantics (the official ``Model_tf.py`` multi-GPU graph
  is the semantic authority; INDEPENDENT_REIMPLEMENTATION — no code
  copied from the dead TF reference or any external port): the
  official global-batch rounding already present in
  ``on_initialize`` (``b = max(1, floor(B/N))``,
  ``effective = N*b`` — the sample generators are constructed after
  it and see the adjusted global batch); equal contiguous CPU shards
  ``[r*b, (r+1)*b)`` of EVERY per-sample input tensor (the official
  "slice on CPU" semantics — no reordering); replica 0 (the primary
  ``nn.device`` replica) computes on the CANONICAL modules while
  replicas r > 0 compute on the Commit-2 disposable mirrors (built
  after the checkpoint load/init loop, initial-synced before the
  first replica forward); per-replica per-sample loss vectors are
  CONCATENATED in shard/replica order into the adjusted global
  vector (the official per-GPU ``concat`` display contract — the
  history mean is the mean of the concatenated vector, never a mean
  of per-replica means); per-replica batch-SUM gradients are
  reduced by the official per-variable MEAN across replicas
  (``nn.average_gv_list``, identity at N == 1) and installed on the
  canonical parameters; exactly ONE canonical ``src_dst_opt`` step
  per global iteration through the Commit-3 one-global-
  precision-plan / one-global-GradScaler lifecycle (Class A
  nonfinite forward/loss = hard ``FloatingPointError`` per replica,
  never retried; Class B scaled-grad overflow = skipped step +
  bounded clean retry on the SAME fetched samples); the true-face
  code-D step and the GAN D_src step run AFTER the generator update
  (the official order — the D steps see the post-G weights, the
  mirrors having been synced after the successful G step), each per
  replica, entirely in FP32 (no autocast, no GradScaler), with the
  same official masked-tensor/loss structure, per-replica batch-SUM
  grads, the Commit-1 replica mean, exactly ONE canonical
  ``D_code_opt`` / ``D_src_dst_opt`` step on the single shared
  optimizer state, and a mirror sync after the successful step;
  mirrors are runtime-only state: preview / merge / DFM+ONNX export
  / checkpoints stay canonical / primary-device only (the mirrors
  never enter ``model_filename_list``, Saveable naming or
  checkpoint keys), and the replica plan is disposed in
  ``finalize`` (canonical modules intact, no stale references).
- N == 1 invariance: with one replica the plan carries NO
  components and NO mirrors, and every training closure takes the
  byte-identical Phase 6B/7/8 single-device body (the official
  single-tower path — ``average_gv_list`` over one replica is the
  identity), so single-GPU runs are unchanged.
- Local validation status: on the single-GPU (1x RTX 4090) machine
  the multi-replica rows are SIMULATED_MULTI_REPLICA (two or three
  LOGICAL replicas on the one physical ``cuda:0`` through the
  tested ``ReplicaPlan.from_torch_devices`` Level-B abstraction);
  physical 2-GPU acceptance is PENDING_ENVIRONMENTALLY /
  NOT_VERIFIED and FP16 physical multi-GPU is EXPERIMENTAL /
  NOT_VERIFIED.

No TensorFlow import appears on this path; no direct CUDA-backend
calls or CUDA device-string literals (device handling through the
Phase 2 abstraction); components/discriminators/optimizers come from
the migrated Phases 3F/3E2 foundations (nothing duplicated here).
"""

import multiprocessing
import os

import numpy as np
import onnx
import torch

from core import mathlib
from core.interact import interact as io
from core.leras import nn
from core.leras.checkpoint import CheckpointLoadError
from facelib import FaceType
from models import ModelBase
from models.ModelBase import SkippedGeneratorStep
from samplelib import *


class SAEHDModel(ModelBase):
    optional_backup_pairs = (('GAN.npy', 'GAN_opt.npy'),
                             ('code_discriminator.npy', 'D_code_opt.npy'))

    #override
    def on_initialize_options(self):
        saved_options = self.options.copy()
        device_config = nn.getCurrentDeviceConfig()

        lowest_vram = 2
        if len(device_config.devices) != 0:
            lowest_vram = device_config.devices.get_worst_device().total_mem_gb

        if lowest_vram >= 4:
            suggest_batch_size = 8
        else:
            suggest_batch_size = 4

        yn_str = {True:'y',False:'n'}
        min_res = 64
        max_res = 640

        #default_usefp16            = self.options['use_fp16']           = self.load_or_def_option('use_fp16', False)
        default_resolution         = self.options['resolution']         = self.load_or_def_option('resolution', 128)
        default_face_type          = self.options['face_type']          = self.load_or_def_option('face_type', 'f')
        default_models_opt_on_gpu  = self.options['models_opt_on_gpu']  = self.load_or_def_option('models_opt_on_gpu', True)

        default_archi              = self.options['archi']              = self.load_or_def_option('archi', 'liae-ud')

        default_ae_dims            = self.options['ae_dims']            = self.load_or_def_option('ae_dims', 256)
        default_e_dims             = self.options['e_dims']             = self.load_or_def_option('e_dims', 64)
        default_d_dims             = self.options['d_dims']             = self.options.get('d_dims', None)
        default_d_mask_dims        = self.options['d_mask_dims']        = self.options.get('d_mask_dims', None)
        default_masked_training    = self.options['masked_training']    = self.load_or_def_option('masked_training', True)
        default_eyes_mouth_prio    = self.options['eyes_mouth_prio']    = self.load_or_def_option('eyes_mouth_prio', False)
        default_uniform_yaw        = self.options['uniform_yaw']        = self.load_or_def_option('uniform_yaw', False)
        default_blur_out_mask      = self.options['blur_out_mask']      = self.load_or_def_option('blur_out_mask', False)

        default_adabelief          = self.options['adabelief']          = self.load_or_def_option('adabelief', True)

        lr_dropout = self.load_or_def_option('lr_dropout', 'n')
        lr_dropout = {True:'y', False:'n'}.get(lr_dropout, lr_dropout) #backward comp
        default_lr_dropout         = self.options['lr_dropout'] = lr_dropout

        default_random_warp        = self.options['random_warp']        = self.load_or_def_option('random_warp', True)
        default_random_hsv_power   = self.options['random_hsv_power']   = self.load_or_def_option('random_hsv_power', 0.0)
        default_true_face_power    = self.options['true_face_power']    = self.load_or_def_option('true_face_power', 0.0)
        default_face_style_power   = self.options['face_style_power']   = self.load_or_def_option('face_style_power', 0.0)
        default_bg_style_power     = self.options['bg_style_power']     = self.load_or_def_option('bg_style_power', 0.0)
        default_ct_mode            = self.options['ct_mode']            = self.load_or_def_option('ct_mode', 'none')
        default_clipgrad           = self.options['clipgrad']           = self.load_or_def_option('clipgrad', False)
        default_pretrain           = self.options['pretrain']           = self.load_or_def_option('pretrain', False)

        ask_override = self.ask_override()
        self._resume_options = saved_options if ask_override else {}
        if self.is_first_run() or ask_override:
            self.ask_autobackup_hour()
            self.ask_write_preview_history()
            self.ask_target_iter()
            self.ask_random_src_flip()
            self.ask_random_dst_flip()
            self.ask_batch_size(suggest_batch_size)
            #self.options['use_fp16'] = io.input_bool ("Use fp16", default_usefp16, help_message='Increases training/inference speed, reduces model size. Model may crash. Enable it after 1-5k iters.')

        if self.is_first_run():
            resolution = io.input_int("Resolution", default_resolution, add_info="64-640", help_message="More resolution requires more VRAM and time to train. Value will be adjusted to multiple of 16 and 32 for -d archi.")
            resolution = np.clip ( (resolution // 16) * 16, min_res, max_res)
            self.options['resolution'] = resolution



            self.options['face_type'] = io.input_str ("Face type", default_face_type, ['h','mf','f','wf','head'], help_message="Half / mid face / full face / whole face / head. Half face has better resolution, but covers less area of cheeks. Mid face is 30% wider than half face. 'Whole face' covers full area of face include forehead. 'head' covers full head, but requires XSeg for src and dst faceset.").lower()

            while True:
                archi = io.input_str ("AE architecture", default_archi, help_message=\
"""
'df' keeps more identity-preserved face.
'liae' can fix overly different face shapes.
'-u' increased likeness of the face.
'-d' (experimental) doubling the resolution using the same computation cost.
Examples: df, liae, df-d, df-ud, liae-ud, ...
""").lower()

                archi_split = archi.split('-')

                if len(archi_split) == 2:
                    archi_type, archi_opts = archi_split
                elif len(archi_split) == 1:
                    archi_type, archi_opts = archi_split[0], None
                else:
                    continue

                if archi_type not in ['df', 'liae']:
                    continue

                if archi_opts is not None:
                    if len(archi_opts) == 0:
                        continue
                    if len([ 1 for opt in archi_opts if opt not in ['u','d','t','c'] ]) != 0:
                        continue

                    if 'd' in archi_opts:
                        self.options['resolution'] = np.clip ( (self.options['resolution'] // 32) * 32, min_res, max_res)

                break
            self.options['archi'] = archi

        default_d_dims             = self.options['d_dims']             = self.load_or_def_option('d_dims', 64)

        default_d_mask_dims        = default_d_dims // 3
        default_d_mask_dims        += default_d_mask_dims % 2
        default_d_mask_dims        = self.options['d_mask_dims']        = self.load_or_def_option('d_mask_dims', default_d_mask_dims)

        if self.is_first_run():
            self.options['ae_dims'] = np.clip ( io.input_int("AutoEncoder dimensions", default_ae_dims, add_info="32-1024", help_message="All face information will packed to AE dims. If amount of AE dims are not enough, then for example closed eyes will not be recognized. More dims are better, but require more VRAM. You can fine-tune model size to fit your GPU." ), 32, 1024 )

            e_dims = np.clip ( io.input_int("Encoder dimensions", default_e_dims, add_info="16-256", help_message="More dims help to recognize more facial features and achieve sharper result, but require more VRAM. You can fine-tune model size to fit your GPU." ), 16, 256 )
            self.options['e_dims'] = e_dims + e_dims % 2

            d_dims = np.clip ( io.input_int("Decoder dimensions", default_d_dims, add_info="16-256", help_message="More dims help to recognize more facial features and achieve sharper result, but require more VRAM. You can fine-tune model size to fit your GPU." ), 16, 256 )
            self.options['d_dims'] = d_dims + d_dims % 2

            d_mask_dims = np.clip ( io.input_int("Decoder mask dimensions", default_d_mask_dims, add_info="16-256", help_message="Typical mask dimensions = decoder dimensions / 3. If you manually cut out obstacles from the dst mask, you can increase this parameter to achieve better quality." ), 16, 256 )
            self.options['d_mask_dims'] = d_mask_dims + d_mask_dims % 2

        if self.is_first_run() or ask_override:
            if self.options['face_type'] == 'wf' or self.options['face_type'] == 'head':
                self.options['masked_training']  = io.input_bool ("Masked training", default_masked_training, help_message="This option is available only for 'whole_face' or 'head' type. Masked training clips training area to full_face mask or XSeg mask, thus network will train the faces properly.")

            self.options['eyes_mouth_prio'] = io.input_bool ("Eyes and mouth priority", default_eyes_mouth_prio, help_message='Helps to fix eye problems during training like "alien eyes" and wrong eyes direction. Also makes the detail of the teeth higher.')
            self.options['uniform_yaw'] = io.input_bool ("Uniform yaw distribution of samples", default_uniform_yaw, help_message='Helps to fix blurry side faces due to small amount of them in the faceset.')
            self.options['blur_out_mask'] = io.input_bool ("Blur out mask", default_blur_out_mask, help_message='Blurs nearby area outside of applied face mask of training samples. The result is the background near the face is smoothed and less noticeable on swapped face. The exact xseg mask in src and dst faceset is required.')

        default_gan_power          = self.options['gan_power']          = self.load_or_def_option('gan_power', 0.0)
        default_gan_patch_size     = self.options['gan_patch_size']     = self.load_or_def_option('gan_patch_size', self.options['resolution'] // 8)
        default_gan_dims           = self.options['gan_dims']           = self.load_or_def_option('gan_dims', 16)

        if self.is_first_run() or ask_override:
            self.options['models_opt_on_gpu'] = io.input_bool ("Place models and optimizer on GPU", default_models_opt_on_gpu, help_message="When you train on one GPU, by default model and optimizer weights are placed on GPU to accelerate the process. You can place they on CPU to free up extra VRAM, thus set bigger dimensions.")

            self.options['adabelief'] = io.input_bool ("Use AdaBelief optimizer?", default_adabelief, help_message="Use AdaBelief optimizer. It requires more VRAM, but the accuracy and the generalization of the model is higher.")

            self.options['lr_dropout']  = io.input_str (f"Use learning rate dropout", default_lr_dropout, ['n','y','cpu'], help_message="When the face is trained enough, you can enable this option to get extra sharpness and reduce subpixel shake for less amount of iterations. Enabled it before `disable random warp` and before GAN. \nn - disabled.\ny - enabled\ncpu - enabled on CPU. This allows not to use extra VRAM, sacrificing 20% time of iteration.")

            self.options['random_warp'] = io.input_bool ("Enable random warp of samples", default_random_warp, help_message="Random warp is required to generalize facial expressions of both faces. When the face is trained enough, you can disable it to get extra sharpness and reduce subpixel shake for less amount of iterations.")

            self.options['random_hsv_power'] = np.clip ( io.input_number ("Random hue/saturation/light intensity", default_random_hsv_power, add_info="0.0-0.3", help_message="Adds random hue/saturation/light value intensity. Good to increase dataset diversity. If too high, it can make skin look weird or even change skin tone." ), 0.0, 0.3 )

            # Official Model_tf.py L158-178 prompt order (part of the
            # official interactive override flow): gan_power (with the
            # conditional gan_patch_size / gan_dims prompts) first, then
            # the true-face / style prompts, ct_mode, clipgrad, and
            # finally the pretrain prompt.
            self.options['gan_power'] = np.clip ( io.input_number ("GAN power", default_gan_power, add_info="0.0-5.0", help_message="If enabled, can improve skin and eyes quality a lot. It requires more VRAM, time and iterations to train. Enable it after at least 20k iters of training without GAN. If it makes your model worse, disable it back." ), 0.0, 5.0 )
            if self.options['gan_power'] != 0.0:
                self.options['gan_patch_size'] = np.clip ( io.input_int("GAN patch size", default_gan_patch_size, add_info="3-640", help_message="Patch size for GAN discriminator." ), 3, 640 )
                self.options['gan_dims'] = np.clip ( io.input_int("GAN dimensions", default_gan_dims, add_info="4-512", help_message="More dims help to recognize more facial features and achieve sharper result, but require more VRAM. You can fine-tune model size to fit your GPU." ), 4, 512 )

            self.options['true_face_power'] = np.clip ( io.input_number ("Train true face recognition", default_true_face_power, add_info="0.0-1.0", help_message="Trains face recognition network to preserve identity better. If it doesn't help your model, then turn it off." ), 0.0, 1.0 )
            if self.options['true_face_power'] != 0.0 and 'df' not in self.options['archi']:
                io.log_info("Warning: true face recognition is available only for 'df' architecture. Setting it to 0.0.")
                self.options['true_face_power'] = 0.0

            self.options['face_style_power'] = np.clip ( io.input_number ("Face style loss power", default_face_style_power, add_info="0-100", help_message="Trains the model to keep the dst face style (skin texture, face color) in the swapped face. If it doesn't help your model, then turn it off."), 0.0, 100.0 )

            self.options['bg_style_power'] = np.clip ( io.input_number ("Background style loss power", default_bg_style_power, add_info="0-100", help_message="Trains the model to keep the dst background style in the swapped face. If it doesn't help your model, then turn it off."), 0.0, 100.0 )

            # official Model_tf.py L175 prompt identity: label, the valid
            # list ['none','rct','lct','mkl','idt','sot'] (input_str falls
            # back to the default for a value outside the list) and help
            # text — the migrated color_transfer implements all five
            # non-'none' modes
            self.options['ct_mode'] = io.input_str ("Color transfer for src faceset", default_ct_mode, ['none','rct','lct','mkl','idt','sot'], help_message="Change color distribution of src samples close to dst samples. Try all modes to find the best.")

            self.options['clipgrad'] = io.input_bool ("Clip gradient", default_clipgrad, help_message="This option clips the gradient to prevent the optimizer from taking too big steps. It can help to stabilize training, but it can also slow it down.")

            # official Model_tf.py L178 — missing in the original port:
            # without this prompt the pretrain_just_disabled detection
            # (official L185) can never trigger on the override path
            self.options['pretrain'] = io.input_bool ("Enable pretraining mode", default_pretrain, help_message="Pretrain the model with large amount of various faces. After that, model can be used to train the fakes more quickly. Forces random_warp=N, random_flips=Y, gan_power=0.0, lr_dropout=N, styles=0.0, uniform_yaw=Y")

        # official Model_tf.py L180-185 semantics: the two detection flags
        # remain UNCONDITIONAL booleans (the official code never leaves
        # pretrain_just_disabled unset — on_initialize references both
        # flags on every resume path). Phase 13 extends the official
        # None-only data-path guard with typed external-resource validation:
        #   gan_model_changed — D_src archi (patch size / dims) differs
        #     from the stored defaults -> the official 637-657 loop
        #     re-initializes D_src;
        #   pretrain_just_disabled — pretrain was on in the stored
        #     defaults and is now off -> the official re-init rule for
        #     the inter components + set_iter(0).
        if self.options['pretrain']:
            self.validate_pretraining_data()

        self.gan_model_changed = (default_gan_patch_size != self.options['gan_patch_size']) or (default_gan_dims != self.options['gan_dims'])
        if (self.options['pretrain'] and self.gan_model_changed and ask_override
                and os.path.lexists(self.get_strpath_storage_for_file('GAN.npy'))):
            # Pretraining never saves GAN weights. Keep their stored dimensions
            # so a later resume can load the existing discriminator.
            self.options['gan_patch_size'] = default_gan_patch_size
            self.options['gan_dims'] = default_gan_dims
            self.gan_model_changed = False
            io.log_info("Keeping the saved GAN dimensions during pretraining. "
                        "Change them when you disable pretraining.")

        self.pretrain_just_disabled = (default_pretrain == True and self.options['pretrain'] == False)

        self.pretrain = self.options['pretrain']

    #override
    def on_initialize(self):
        device_config = nn.getCurrentDeviceConfig()
        devices = device_config.devices
        self.model_data_format = "NCHW" if len(devices) != 0 and not self.is_debug() else "NHWC"
        nn.initialize(data_format=self.model_data_format)
        # torch (Phase 6A): the official `tf = nn.tf` import, the TF
        # placeholders and the `tf.device` placement contexts are
        # removed — the torch foundation executes eagerly on nn.device
        # (Phase 2 device model; the official models_on_gpu / CPU
        # optimizer-vars placement branches are documented co-location
        # semantics, kept below as initialize_variables kwargs).

        self.resolution = resolution = self.options['resolution']
        self.face_type = {'h'  : FaceType.HALF,
                          'mf' : FaceType.MID_FULL,
                          'f'  : FaceType.FULL,
                          'wf' : FaceType.WHOLE_FACE,
                          'head' : FaceType.HEAD}[ self.options['face_type'] ]

        if 'eyes_prio' in self.options:
            self.options.pop('eyes_prio')

        eyes_mouth_prio = self.options['eyes_mouth_prio']

        # torch (Phase 6A, documented hardening): the official code
        # validates the archi string only through the interactive
        # re-prompt loop above; a headless torch run has no re-prompt,
        # so a malformed stored archi must fail explicitly here.
        archi = self.options['archi']
        archi_split = archi.split('-')
        if len(archi_split) == 2:
            archi_type, archi_opts = archi_split
        elif len(archi_split) == 1:
            archi_type, archi_opts = archi_split[0], None
        else:
            raise ValueError(
                f"invalid SAEHD archi {archi!r}: expected 'df' or 'liae' "
                "with an optional '-<opts>' suffix (subset of u/d/t/c)")
        if archi_type not in ('df', 'liae'):
            raise ValueError(
                f"invalid SAEHD archi {archi!r}: base must be 'df' or 'liae'")
        if archi_opts is not None:
            if len(archi_opts) == 0:
                raise ValueError(
                    f"invalid SAEHD archi {archi!r}: empty modifier list")
            if len([1 for opt in archi_opts if opt not in ('u','d','t','c')]) != 0:
                raise ValueError(
                    f"invalid SAEHD archi {archi!r}: modifiers must be a "
                    "subset of u/d/t/c")

        self.archi_type = archi_type

        ae_dims = self.options['ae_dims']
        e_dims = self.options['e_dims']
        d_dims = self.options['d_dims']
        d_mask_dims = self.options['d_mask_dims']
        self.pretrain = self.options['pretrain']
        # Ending pretraining resets the iteration, but the other checkpoint
        # components still belong to a resume and must load strictly.
        first_run = self.is_first_run()
        initialize = set()
        retained_optimizers = {}

        def load_required(component, filename):
            path = self.get_strpath_storage_for_file(filename)
            if not component.load_weights(path):
                raise FileNotFoundError(f"required component file missing on resume: {path}")

        if self.pretrain_just_disabled:
            self.set_iter(0)
            initialize.update(('inter.npy',) if 'df' in archi_type else ('inter_AB.npy', 'inter_B.npy'))

        adabelief = self.options['adabelief']

        use_fp16 = False
        if self.is_exporting:
            use_fp16 = io.input_bool ("Export quantized?", False, help_message='Makes the exported model faster. If you have problems, disable this option.')

        self.gan_power = gan_power = 0.0 if self.pretrain else self.options['gan_power']
        random_warp = False if self.pretrain else self.options['random_warp']
        random_src_flip = self.random_src_flip if not self.pretrain else True
        random_dst_flip = self.random_dst_flip if not self.pretrain else True
        random_hsv_power = self.options['random_hsv_power'] if not self.pretrain else 0.0
        blur_out_mask = self.options['blur_out_mask']

        if self.pretrain:
            self.options_show_override['lr_dropout'] = 'n'
            self.options_show_override['random_warp'] = False
            self.options_show_override['gan_power'] = 0.0
            self.options_show_override['random_hsv_power'] = 0.0
            self.options_show_override['face_style_power'] = 0.0
            self.options_show_override['bg_style_power'] = 0.0
            self.options_show_override['uniform_yaw'] = True

        masked_training = self.options['masked_training']
        ct_mode = self.options['ct_mode']
        if ct_mode == 'none':
            ct_mode = None


        # torch (Phase 6A, backend-neutral device model): the official
        # selection (Model_tf.py L252-254: models_opt_device =
        # tf_default_device_name if models_opt_on_gpu and is_training
        # else '/CPU:0') is expressed through the Phase 2 device config —
        # optimizer vars live on the selected (GPU) device only when a
        # device is selected, models_opt_on_gpu is set and this is a
        # training run; otherwise on CPU. The boolean is kept as the
        # Phase 3E2 initialize_variables signature-parity kwarg (torch
        # co-locates optimizer state with its parameters on nn.device —
        # documented placement deviation, numerics unchanged).
        models_opt_on_gpu = False if len(devices) == 0 else self.options['models_opt_on_gpu']
        optimizer_vars_on_cpu = not (len(devices) != 0 and models_opt_on_gpu and self.is_training)

        input_ch=3
        bgr_shape = self.bgr_shape = nn.get4Dshape(resolution,resolution,input_ch)
        mask_shape = nn.get4Dshape(resolution,resolution,1)

        # torch (Phase 6A): the official eight CPU placeholders
        # (warped_src/dst, target_src/dst, target_srcm/dstm, _em) are
        # removed — the torch foundation passes tensors directly to the
        # eager forward paths (training: Phase 6B; inference: the
        # no-grad AE_merge/AE_view below).

        self.model_filename_list = []

        # Initializing model classes (Phase 3F torch archi factory — the
        # official DeepFakeArchi contract: same constructors, names,
        # u/d/t/c modifier semantics, R-R-C depth_to_space)
        model_archi = nn.DeepFakeArchi(resolution, use_fp16=use_fp16, opts=archi_opts)

        if 'df' in archi_type:
            self.encoder = model_archi.Encoder(in_ch=input_ch, e_ch=e_dims, name='encoder')
            if self.precision == 'fp16' and hasattr(self.encoder, 'res5'):
                self.encoder.res5.fp16_fp32_island = True
            encoder_out_ch = self.encoder.get_out_ch()*self.encoder.get_out_res(resolution)**2

            self.inter = model_archi.Inter (in_ch=encoder_out_ch, ae_ch=ae_dims, ae_out_ch=ae_dims, name='inter')
            inter_out_ch = self.inter.get_out_ch()

            self.decoder_src = model_archi.Decoder(in_ch=inter_out_ch, d_ch=d_dims, d_mask_ch=d_mask_dims, name='decoder_src')
            self.decoder_dst = model_archi.Decoder(in_ch=inter_out_ch, d_ch=d_dims, d_mask_ch=d_mask_dims, name='decoder_dst')

            self.model_filename_list += [ [self.encoder,     'encoder.npy'    ],
                                          [self.inter,       'inter.npy'      ],
                                          [self.decoder_src, 'decoder_src.npy'],
                                          [self.decoder_dst, 'decoder_dst.npy']  ]

            if self.is_training:
                if self.options['true_face_power'] != 0:
                    self.code_discriminator = nn.CodeDiscriminator(ae_dims, code_res=self.inter.get_out_res(), name='dis' )
                    self.model_filename_list += [ [self.code_discriminator, 'code_discriminator.npy'] ]

        elif 'liae' in archi_type:
            self.encoder = model_archi.Encoder(in_ch=input_ch, e_ch=e_dims, name='encoder')
            if self.precision == 'fp16' and hasattr(self.encoder, 'res5'):
                self.encoder.res5.fp16_fp32_island = True
            encoder_out_ch = self.encoder.get_out_ch()*self.encoder.get_out_res(resolution)**2

            self.inter_AB = model_archi.Inter(in_ch=encoder_out_ch, ae_ch=ae_dims, ae_out_ch=ae_dims*2, name='inter_AB')
            self.inter_B  = model_archi.Inter(in_ch=encoder_out_ch, ae_ch=ae_dims, ae_out_ch=ae_dims*2, name='inter_B')

            inter_out_ch = self.inter_AB.get_out_ch()
            inters_out_ch = inter_out_ch*2
            self.decoder = model_archi.Decoder(in_ch=inters_out_ch, d_ch=d_dims, d_mask_ch=d_mask_dims, name='decoder')

            self.model_filename_list += [ [self.encoder,  'encoder.npy'],
                                          [self.inter_AB, 'inter_AB.npy'],
                                          [self.inter_B , 'inter_B.npy'],
                                          [self.decoder , 'decoder.npy'] ]

        if self.is_training:
            if gan_power != 0:
                self.D_src = nn.UNetPatchDiscriminator(patch_size=self.options['gan_patch_size'], in_ch=input_ch, base_ch=self.options['gan_dims'], name="D_src")
                self.model_filename_list += [ [self.D_src, 'GAN.npy'] ]

            # Initialize optimizers (Phase 3E2 torch optimizers — the
            # official AdaBelief/RMSprop semantics: lr_cos/lr_dropout
            # coupling, clipnorm, iters state)
            lr=5e-5
            if self.options['lr_dropout'] in ['y','cpu'] and not self.pretrain:
                lr_cos = 500
                lr_dropout = 0.3
            else:
                lr_cos = 0
                lr_dropout = 1.0
            OptimizerClass = nn.AdaBelief if adabelief else nn.RMSprop
            clipnorm = 1.0 if self.options['clipgrad'] else 0.0

            if 'df' in archi_type:
                self.src_dst_saveable_weights = self.encoder.get_weights() + self.inter.get_weights() + self.decoder_src.get_weights() + self.decoder_dst.get_weights()
                self.src_dst_trainable_weights = self.src_dst_saveable_weights
            elif 'liae' in archi_type:
                self.src_dst_saveable_weights = self.encoder.get_weights() + self.inter_AB.get_weights() + self.inter_B.get_weights() + self.decoder.get_weights()
                if random_warp:
                    self.src_dst_trainable_weights = self.src_dst_saveable_weights
                else:
                    self.src_dst_trainable_weights = self.encoder.get_weights() + self.inter_B.get_weights() + self.decoder.get_weights()

            # torch (Phase 6A, official optimizer-state naming): the
            # official DFL optimizer names its per-parameter state after
            # the trained variables ('ms_<full_varname>_0:0' /
            # 'vs_<full_varname>_0:0', where <full_varname> =
            # '<component>/<sub_name>:0', e.g.
            # 'ms_encoder/down1/conv1/weight_0:0'). The Phase 3E2
            # OptimizerBase emits exactly that naming from a per-
            # parameter binding (param._dfl_name; Tensor.name is
            # reserved/read-only in torch), so BEFORE
            # initialize_variables — which registers the state keys —
            # every optimized parameter is bound to its full official
            # DFL variable name: the component's checkpoint scope
            # (component.name) + the official sub-name from its weight
            # enumeration, e.g. 'encoder/down1/conv1/weight:0'.
            def _bind_official_names(component):
                # the owning leaf layer per parameter (the module whose
                # DIRECT registrations include it) — the optimizer-state
                # layout hooks delegate a state tensor to this layer's
                # official layout rule (a state tensor has the layout of
                # the variable it tracks; OptimizerBase module
                # docstring, 'State LAYOUT')
                owners = {}
                for module in component.modules():
                    for p in module.parameters(recurse=False):
                        owners[id(p)] = module
                for sub_name, param in component._iter_official_weights():
                    param._dfl_name = f"{component.name}/{sub_name}"
                    owner = owners.get(id(param))
                    if owner is not None:
                        param._dfl_owner_layer = owner

            if 'df' in archi_type:
                for _component in (self.encoder, self.inter,
                                   self.decoder_src, self.decoder_dst):
                    _bind_official_names(_component)
            else:
                for _component in (self.encoder, self.inter_AB,
                                   self.inter_B, self.decoder):
                    _bind_official_names(_component)
            if self.options['true_face_power'] != 0:
                _bind_official_names(self.code_discriminator)
            if gan_power != 0:
                _bind_official_names(self.D_src)

            previous = getattr(self, '_resume_options', {})

            def reactivate(discriminator, weights, optimizer):
                pair = (weights, optimizer)
                present = [os.path.lexists(self.get_strpath_storage_for_file(f)) for f in pair]
                if not any(present):
                    initialize.update(pair)
                elif all(present):
                    # The optimizer selection may have changed while this
                    # discriminator was disabled. Its own file is authoritative.
                    retained_optimizers[optimizer] = discriminator
                else:
                    missing = self.get_strpath_storage_for_file(pair[present.index(False)])
                    raise FileNotFoundError(f"required component file missing on resume: {missing}")

            if gan_power != 0:
                if self.gan_model_changed:
                    initialize.update(('GAN.npy', 'GAN_opt.npy'))
                elif previous.get('gan_power') == 0 or previous.get('pretrain'):
                    reactivate(self.D_src, 'GAN.npy', 'GAN_opt.npy')
            if self.options['true_face_power'] != 0 and previous.get('true_face_power') == 0:
                reactivate(self.code_discriminator, 'code_discriminator.npy', 'D_code_opt.npy')

            old_adabelief = previous.get('adabelief')
            switch_optimizer = old_adabelief in (True, False) and old_adabelief != adabelief

            def validate_other_optimizer(name, weights):
                other = nn.RMSprop if adabelief else nn.AdaBelief
                saved = other(name=name)
                saved.initialize_variables(weights)
                load_required(saved, name + '.npy')
                io.log_info(f"{name}: verified saved {other.__name__} state. "
                            f"Starting fresh {OptimizerClass.__name__} optimizer state.")

            def make_optimizer(name, weights):
                filename = name + '.npy'
                if switch_optimizer and filename not in initialize and filename not in retained_optimizers:
                    # The two algorithms use incompatible slots. Validate
                    # the previous state before allocating the replacement.
                    validate_other_optimizer(name, weights)
                    initialize.add(filename)
                opt = OptimizerClass(lr=lr, lr_dropout=lr_dropout, lr_cos=lr_cos, clipnorm=clipnorm, name=name)
                opt.initialize_variables(weights, vars_on_cpu=optimizer_vars_on_cpu,
                                         lr_dropout_on_cpu=self.options['lr_dropout']=='cpu')
                self.model_filename_list.append((opt, filename))
                return opt

            self.src_dst_opt = make_optimizer('src_dst_opt', self.src_dst_saveable_weights)
            if self.options['true_face_power'] != 0:
                self.D_code_opt = make_optimizer('D_code_opt', self.code_discriminator.get_weights())
            if gan_power != 0:
                self.D_src_dst_opt = make_optimizer('GAN_opt', self.D_src.get_weights())

        if self.is_training:
            # Adjust batch size for multiple GPU
            gpu_count = max(1, len(devices) )
            bs_per_gpu = max(1, self.get_batch_size() // gpu_count)
            self.set_batch_size( gpu_count*bs_per_gpu)

        # torch (Phase 6A): the official per-GPU TF graph (loss stack,
        # nn.gradients, nn.average_gv_list, the src_dst_train /
        # D_train / D_src_dst_train session closures) is Phase 6B —
        # native torch autograd with the official reduction semantics.
        # The inference closures (AE_view / AE_merge) are implemented
        # below as no-grad eager forward passes over the same component
        # chain (the official inference boundary).

        # --- inference closures (official AE_view / AE_merge) ---------

        def _to_tensor_device(x, device):
            # official feed_dict placement semantics: to the GIVEN
            # device in the declared floatx (NumPy or tensor in).
            # Phase 12 Commit 4: the replica closures place each
            # replica's CPU shard on ITS replica device (the official
            # per-GPU placement contexts, torch flavor).
            if not isinstance(x, torch.Tensor):
                x = torch.from_numpy(np.ascontiguousarray(x))
            x = x.to(device=device, dtype=nn.floatx)
            if x.dim() == 3:
                x = x[None, ...]
            return x

        def _to_tensor(x):
            # the single-device placement (Phase 6B): the primary
            # nn.device — replica 0 of every replica plan is the
            # primary, so the N == 1 / replica-0 behavior is
            # unchanged
            return _to_tensor_device(x, nn.device)

        def _to_numpy(x):
            # official caller contract: TF session outputs were NumPy
            # (in the graph's data format — model_data_format here)
            return x.detach().cpu().numpy()

        if self.is_training:
            def AE_view(warped_src, warped_dst):
                warped_src = _to_tensor(warped_src)
                warped_dst = _to_tensor(warped_dst)
                with torch.no_grad():
                    if 'df' in archi_type:
                        src_code = self.inter(self.encoder(warped_src))
                        dst_code = self.inter(self.encoder(warped_dst))
                        pred_src_src, pred_src_srcm = self.decoder_src(src_code)
                        pred_dst_dst, pred_dst_dstm = self.decoder_dst(dst_code)
                        pred_src_dst, pred_src_dstm = self.decoder_src(dst_code)
                    elif 'liae' in archi_type:
                        src_code = self.encoder(warped_src)
                        src_inter_AB_code = self.inter_AB(src_code)
                        src_code = torch.concat([src_inter_AB_code, src_inter_AB_code], dim=nn.conv2d_ch_axis)
                        dst_code = self.encoder(warped_dst)
                        dst_inter_B_code = self.inter_B(dst_code)
                        dst_inter_AB_code = self.inter_AB(dst_code)
                        dst_code = torch.concat([dst_inter_B_code, dst_inter_AB_code], dim=nn.conv2d_ch_axis)
                        src_dst_code = torch.concat([dst_inter_AB_code, dst_inter_AB_code], dim=nn.conv2d_ch_axis)

                        pred_src_src, pred_src_srcm = self.decoder(src_code)
                        pred_dst_dst, pred_dst_dstm = self.decoder(dst_code)
                        pred_src_dst, pred_src_dstm = self.decoder(src_dst_code)

                    return [ _to_numpy(x) for x in
                             (pred_src_src, pred_dst_dst, pred_dst_dstm, pred_src_dst, pred_src_dstm) ]
                # torch: the official nn.tf_sess.run([...], feed_dict=...)
                # inference boundary — no gradient bookkeeping
            self.AE_view = AE_view
        else:
            # Initializing merge function (official non-training branch)
            def AE_merge(warped_dst):
                warped_dst = _to_tensor(warped_dst)
                with torch.no_grad():
                    if 'df' in archi_type:
                        dst_code = self.inter(self.encoder(warped_dst))
                        pred_src_dst, pred_src_dstm = self.decoder_src(dst_code)
                        _, pred_dst_dstm = self.decoder_dst(dst_code)

                    elif 'liae' in archi_type:
                        dst_code = self.encoder(warped_dst)
                        dst_inter_B_code = self.inter_B(dst_code)
                        dst_inter_AB_code = self.inter_AB(dst_code)
                        dst_code = torch.concat([dst_inter_B_code, dst_inter_AB_code], dim=nn.conv2d_ch_axis)
                        src_dst_code = torch.concat([dst_inter_AB_code, dst_inter_AB_code], dim=nn.conv2d_ch_axis)

                        pred_src_dst, pred_src_dstm = self.decoder(src_dst_code)
                        _, pred_dst_dstm = self.decoder(dst_code)

                    return [ _to_numpy(x) for x in
                             (pred_src_dst, pred_dst_dstm, pred_src_dstm) ]
                # torch: the official nn.tf_sess.run([...], feed_dict=...)
                # inference boundary — no gradient bookkeeping

            self.AE_merge = AE_merge

        # --- training closures (official loss stack + update ops) -----
        # torch (Phase 6B): the official per-GPU TF graph — the loss
        # stack (Model_tf.py L388-547), the per-closure
        # nn.gradients calls and the get_update_op update ops — is
        # reproduced as native eager torch with identical semantics:
        # the same tensor ops (the migrated nn.dssim /
        # nn.gaussian_blur / nn.style_loss / nn.total_variation_mse /
        # nn.sigmoid_cross_entropy), the same per-sample (N,) loss
        # vectors, the same per-optimizer gradient sets (official
        # nn.gradients(loss, vars) -> loss.backward() + the group's
        # (grad, param) pairs), the same update order (src_dst first,
        # then the D steps with the post-src_dst-step weights) and the
        # single-tower translation of the multi-GPU graph (one
        # device, average_gv_list over one tower is the identity —
        # official ops_tf.py L76-77).

        if self.is_training:
            def AE_forward(warped_src, warped_dst, replica=None):
                # the official per-tower forward (L405-427), grad-
                # capable: returns the code tensors (code-D inputs),
                # the decoder-input codes and the five prediction
                # tensors. Callers wrap it in torch.no_grad() where
                # the official D closures re-feed the placeholders
                # (post-update recompute).
                # Phase 12 Commit 4: ``replica=None`` (the default,
                # the N == 1 / single-device path) runs the EXACT
                # Phase 6B body below on the canonical modules on
                # nn.device; ``replica=r`` runs the same chain on
                # replica r's modules (canonical for r == 0, the
                # Commit-2 mirror for r > 0) with the inputs placed
                # on replica r's device.
                if replica is not None:
                    device = self.replica_plan.replica_devices[replica]
                    warped_src = _to_tensor_device(warped_src, device)
                    warped_dst = _to_tensor_device(warped_dst, device)
                    if replica > 0:
                        # the official per-GPU graph shares the
                        # canonical variables; the torch flavor
                        # computes replicas r > 0 on the disposable
                        # mirrors (bit-exact with the canonical
                        # between syncs)
                        enc = _replica_module(self.encoder, replica)
                        if 'df' in archi_type:
                            it = _replica_module(self.inter, replica)
                            dec_src = _replica_module(self.decoder_src, replica)
                            dec_dst = _replica_module(self.decoder_dst, replica)
                            src_code = it(enc(warped_src))
                            dst_code = it(enc(warped_dst))
                            pred_src_src, pred_src_srcm = dec_src(src_code)
                            pred_dst_dst, pred_dst_dstm = dec_dst(dst_code)
                            pred_src_dst, pred_src_dstm = dec_src(dst_code)
                            pred_src_dst_no_code_grad, _ = dec_src(dst_code.detach())
                        else:
                            enc = _replica_module(self.encoder, replica)
                            it_ab = _replica_module(self.inter_AB, replica)
                            it_b = _replica_module(self.inter_B, replica)
                            dec = _replica_module(self.decoder, replica)
                            src_code = enc(warped_src)
                            src_inter_AB_code = it_ab(src_code)
                            src_code_dec = torch.concat([src_inter_AB_code, src_inter_AB_code], dim=nn.conv2d_ch_axis)
                            dst_code = enc(warped_dst)
                            dst_inter_B_code = it_b(dst_code)
                            dst_inter_AB_code = it_ab(dst_code)
                            dst_code_dec = torch.concat([dst_inter_B_code, dst_inter_AB_code], dim=nn.conv2d_ch_axis)
                            src_dst_code = torch.concat([dst_inter_AB_code, dst_inter_AB_code], dim=nn.conv2d_ch_axis)
                            pred_src_src, pred_src_srcm = dec(src_code_dec)
                            pred_dst_dst, pred_dst_dstm = dec(dst_code_dec)
                            pred_src_dst, pred_src_dstm = dec(src_dst_code)
                            pred_src_dst_no_code_grad, _ = dec(src_dst_code.detach())
                    else:
                        # replica 0: the canonical modules on the
                        # primary device — the same chain as the
                        # single-device body, with the inputs on
                        # replica r's device
                        if 'df' in archi_type:
                            src_code = self.inter(self.encoder(warped_src))
                            dst_code = self.inter(self.encoder(warped_dst))
                            pred_src_src, pred_src_srcm = self.decoder_src(src_code)
                            pred_dst_dst, pred_dst_dstm = self.decoder_dst(dst_code)
                            pred_src_dst, pred_src_dstm = self.decoder_src(dst_code)
                            pred_src_dst_no_code_grad, _ = self.decoder_src(dst_code.detach())
                        else:
                            src_code = self.encoder(warped_src)
                            src_inter_AB_code = self.inter_AB(src_code)
                            src_code_dec = torch.concat([src_inter_AB_code, src_inter_AB_code], dim=nn.conv2d_ch_axis)
                            dst_code = self.encoder(warped_dst)
                            dst_inter_B_code = self.inter_B(dst_code)
                            dst_inter_AB_code = self.inter_AB(dst_code)
                            dst_code_dec = torch.concat([dst_inter_B_code, dst_inter_AB_code], dim=nn.conv2d_ch_axis)
                            src_dst_code = torch.concat([dst_inter_AB_code, dst_inter_AB_code], dim=nn.conv2d_ch_axis)
                            pred_src_src, pred_src_srcm = self.decoder(src_code_dec)
                            pred_dst_dst, pred_dst_dstm = self.decoder(dst_code_dec)
                            pred_src_dst, pred_src_dstm = self.decoder(src_dst_code)
                            pred_src_dst_no_code_grad, _ = self.decoder(src_dst_code.detach())
                    return {
                        'src_code': src_code,
                        'dst_code': dst_code,
                        'pred_src_src': pred_src_src,
                        'pred_src_srcm': pred_src_srcm,
                        'pred_dst_dst': pred_dst_dst,
                        'pred_dst_dstm': pred_dst_dstm,
                        'pred_src_dst': pred_src_dst,
                        'pred_src_dstm': pred_src_dstm,
                        'pred_src_dst_no_code_grad': pred_src_dst_no_code_grad,
                    }
                warped_src = _to_tensor(warped_src)
                warped_dst = _to_tensor(warped_dst)
                if 'df' in archi_type:
                    src_code = self.inter(self.encoder(warped_src))
                    dst_code = self.inter(self.encoder(warped_dst))
                    pred_src_src, pred_src_srcm = self.decoder_src(src_code)
                    pred_dst_dst, pred_dst_dstm = self.decoder_dst(dst_code)
                    pred_src_dst, pred_src_dstm = self.decoder_src(dst_code)
                    # official L412: the code gradient is stopped, the
                    # decoder itself still trains
                    pred_src_dst_no_code_grad, _ = self.decoder_src(dst_code.detach())
                elif 'liae' in archi_type:
                    src_code = self.encoder(warped_src)
                    src_inter_AB_code = self.inter_AB(src_code)
                    src_code_dec = torch.concat([src_inter_AB_code, src_inter_AB_code], dim=nn.conv2d_ch_axis)
                    dst_code = self.encoder(warped_dst)
                    dst_inter_B_code = self.inter_B(dst_code)
                    dst_inter_AB_code = self.inter_AB(dst_code)
                    dst_code_dec = torch.concat([dst_inter_B_code, dst_inter_AB_code], dim=nn.conv2d_ch_axis)
                    src_dst_code = torch.concat([dst_inter_AB_code, dst_inter_AB_code], dim=nn.conv2d_ch_axis)

                    pred_src_src, pred_src_srcm = self.decoder(src_code_dec)
                    pred_dst_dst, pred_dst_dstm = self.decoder(dst_code_dec)
                    pred_src_dst, pred_src_dstm = self.decoder(src_dst_code)
                    pred_src_dst_no_code_grad, _ = self.decoder(src_dst_code.detach())

                return {
                    'src_code': src_code,
                    'dst_code': dst_code,
                    'pred_src_src': pred_src_src,
                    'pred_src_srcm': pred_src_srcm,
                    'pred_dst_dst': pred_dst_dst,
                    'pred_dst_dstm': pred_dst_dstm,
                    'pred_src_dst': pred_src_dst,
                    'pred_src_dstm': pred_src_dstm,
                    'pred_src_dst_no_code_grad': pred_src_dst_no_code_grad,
                }

            def _zero_grads(param_groups):
                # torch has no tf session boundary: the official
                # fresh nn.gradients per session.run means no .grad
                # may accumulate across update ops / iterations —
                # make that explicit per group.
                for group in param_groups:
                    for p in group:
                        p.grad = None

            def _dssim_term(t, p):
                # official L458-463 / L482-487: res<256 -> the 10x
                # dssim term; res>=256 -> the 5x + 5x two-scale
                # (filter_size int(res/11.6) and int(res/23.2),
                # truncating int, max_val=1.0). nn.dssim returns the
                # (N, C) per-sample channel vector in both data
                # formats; the official axis=[1] = torch dim=1.
                if resolution < 256:
                    return torch.mean( 10*nn.dssim(t, p, max_val=1.0, filter_size=int(resolution/11.6)), dim=1)
                loss = torch.mean( 5*nn.dssim(t, p, max_val=1.0, filter_size=int(resolution/11.6)), dim=1)
                loss = loss + torch.mean( 5*nn.dssim(t, p, max_val=1.0, filter_size=int(resolution/23.2)), dim=1)
                return loss

            def _DLoss(labels, logits):
                # official L499-500: the per-sample sigmoid BCE
                # (mean over axes [1,2,3]) — the migrated
                # nn.sigmoid_cross_entropy is the verbatim formula.
                return nn.sigmoid_cross_entropy(labels, logits)

            def _prepare_targets(warped_src, target_src, target_srcm, target_srcm_em,
                                 warped_dst, target_dst, target_dstm, target_dstm_em,
                                 device=None):
                # the official per-tower input preparation (L374-451):
                # the blur_out_mask target rewrite (L391-402), the
                # softened loss masks (L437-446, incl. the dead-code
                # style-mask override) and the masked/anti-masked
                # tensor set (L448-456).
                # Phase 12 Commit 4: ``device=None`` (the default, the
                # N == 1 path) places on the primary nn.device exactly
                # like the Phase 6B code; a replica closure passes its
                # replica's device (the input shards are already the
                # CPU-side per-replica slices).
                if device is None:
                    device = nn.device
                warped_src = _to_tensor_device(warped_src, device)
                target_src = _to_tensor_device(target_src, device)
                target_srcm = _to_tensor_device(target_srcm, device)
                target_srcm_em = _to_tensor_device(target_srcm_em, device)
                warped_dst = _to_tensor_device(warped_dst, device)
                target_dst = _to_tensor_device(target_dst, device)
                target_dstm = _to_tensor_device(target_dstm, device)
                target_dstm_em = _to_tensor_device(target_dstm_em, device)

                target_srcm_anti = 1-target_srcm
                target_dstm_anti = 1-target_dstm

                if blur_out_mask:
                    # official L391-402: the div-zero guard
                    # tf.where(tf.equal(y, 0), ones, y) is ELEMENT-
                    # WISE (y == 0, not torch.equal's whole-tensor
                    # comparison)
                    sigma = resolution / 128

                    x = nn.gaussian_blur(target_src*target_srcm_anti, sigma)
                    y = 1-nn.gaussian_blur(target_srcm, sigma)
                    y = torch.where(y == 0, torch.ones_like(y), y)
                    target_src = target_src*target_srcm + (x/y)*target_srcm_anti

                    x = nn.gaussian_blur(target_dst*target_dstm_anti, sigma)
                    y = 1-nn.gaussian_blur(target_dstm, sigma)
                    y = torch.where(y == 0, torch.ones_like(y), y)
                    target_dst = target_dst*target_dstm + (x/y)*target_dstm_anti

                target_srcm_blur = nn.gaussian_blur(target_srcm,  max(1, resolution // 32) )
                target_srcm_blur = torch.clip(target_srcm_blur, 0, 0.5) * 2
                target_srcm_anti_blur = 1.0-target_srcm_blur

                target_dstm_blur = nn.gaussian_blur(target_dstm,  max(1, resolution // 32) )
                target_dstm_blur = torch.clip(target_dstm_blur, 0, 0.5) * 2

                # official L444-446: the predicted-mask product blur
                # (from pred_src_dstm*pred_dst_dstm after the
                # forward) is DEAD CODE — L445 immediately
                # overwrites it, so only the override is live: the
                # bg anti-mask is the stop-grad complement of the
                # SRC-side face mask, applied to DST-side tensors.
                # The dead blur is omitted (its value is discarded —
                # no observable difference).
                style_mask_blur = torch.clip(target_srcm_blur, 0, 1.0).detach()
                style_mask_anti_blur = 1.0 - style_mask_blur

                target_dst_masked = target_dst*target_dstm_blur

                target_src_anti_masked = target_src*target_srcm_anti_blur

                target_src_masked_opt  = target_src*target_srcm_blur if masked_training else target_src
                target_dst_masked_opt  = target_dst_masked if masked_training else target_dst
                return {
                    'warped_src': warped_src, 'target_src': target_src,
                    'target_srcm': target_srcm, 'target_srcm_em': target_srcm_em,
                    'warped_dst': warped_dst, 'target_dst': target_dst,
                    'target_dstm': target_dstm, 'target_dstm_em': target_dstm_em,
                    'target_srcm_blur': target_srcm_blur,
                    'target_srcm_anti_blur': target_srcm_anti_blur,
                    'target_dstm_blur': target_dstm_blur,
                    'target_dst_masked': target_dst_masked,
                    'target_src_anti_masked': target_src_anti_masked,
                    'style_mask_anti_blur': style_mask_anti_blur,
                    'target_src_masked_opt': target_src_masked_opt,
                    'target_dst_masked_opt': target_dst_masked_opt,
                }

            def _src_dst_train(warped_src, target_src, target_srcm, target_srcm_em,
                               warped_dst, target_dst, target_dstm, target_dstm_em):
                # official src_dst_train (L574-586): the full
                # generator loss stack (L458-545) -> backward ->
                # ONE src_dst_opt step over src_dst_trainable_weights
                # (official nn.gradients(gpu_G_loss,
                # src_dst_trainable_weights) + get_update_op, L547/
                # L564; the single tower makes average_gv_list the
                # identity). Returns the per-sample (src, dst) loss
                # vectors — the only closure returning values.
                # Phase 12 Commit 4: the multi-replica plan (N > 1)
                # routes to the official per-GPU attempt lifecycle;
                # N == 1 falls through to the single-device body
                # below (byte-identical Phase 6B/7/8 path).
                if self.replica_plan is not None and self.replica_plan.is_multi:
                    return _src_dst_train_multi(warped_src, target_src, target_srcm, target_srcm_em,
                                                warped_dst, target_dst, target_dstm, target_dstm_em)
                t = _prepare_targets(warped_src, target_src, target_srcm, target_srcm_em,
                                     warped_dst, target_dst, target_dstm, target_dstm_em)

                # Phase 8: the AE forward runs under this plan's
                # autocast (in 'off' mode: nullcontext -> the exact
                # Phase 7 fp32 path); the boundary cast starts the
                # FP32 loss island — the loss stack, the GAN
                # forwards and the backward all see fp32 (in 'off'
                # mode .to is a no-op)
                with self._mp_autocast():
                    f = AE_forward(t['warped_src'], t['warped_dst'])
                f = { k: v.to(nn.floatx) for k, v in f.items() }
                if self._mp_scaler is not None and any(
                        not bool(torch.isfinite(v).all()) for v in f.values()):
                    raise FloatingPointError('nonfinite SAEHD FP16 generator forward')
                pred_src_src = f['pred_src_src']
                pred_src_srcm = f['pred_src_srcm']
                pred_dst_dst = f['pred_dst_dst']
                pred_dst_dstm = f['pred_dst_dstm']
                pred_src_dst = f['pred_src_dst']
                pred_src_dstm = f['pred_src_dstm']
                pred_src_dst_no_code_grad = f['pred_src_dst_no_code_grad']

                pred_src_src_masked_opt = pred_src_src*t['target_srcm_blur'] if masked_training else pred_src_src
                pred_dst_dst_masked_opt = pred_dst_dst*t['target_dstm_blur'] if masked_training else pred_dst_dst
                pred_src_src_anti_masked = pred_src_src*t['target_srcm_anti_blur']

                target_src = t['target_src']
                target_dst = t['target_dst']
                target_srcm = t['target_srcm']
                target_srcm_em = t['target_srcm_em']
                target_dstm = t['target_dstm']
                target_dstm_em = t['target_dstm_em']

                # --- src loss (official L458-480) ---
                src_loss = _dssim_term(t['target_src_masked_opt'], pred_src_src_masked_opt)
                src_loss = src_loss + torch.mean( 10*torch.square( t['target_src_masked_opt'] - pred_src_src_masked_opt ), dim=(1,2,3))

                if eyes_mouth_prio:
                    src_loss = src_loss + torch.mean( 300*torch.abs( target_src*target_srcm_em - pred_src_src*target_srcm_em ), dim=(1,2,3))

                src_loss = src_loss + torch.mean( 10*torch.square( target_srcm - pred_src_srcm ), dim=(1,2,3) )

                face_style_power = self.options['face_style_power'] / 100.0
                if face_style_power != 0 and not self.pretrain:
                    src_loss = src_loss + nn.style_loss(
                        pred_src_dst_no_code_grad*pred_src_dstm.detach(),
                        (pred_dst_dst*pred_dst_dstm).detach(),
                        gaussian_blur_radius=resolution//8,
                        loss_weight=10000*face_style_power)

                bg_style_power = self.options['bg_style_power'] / 100.0
                if bg_style_power != 0 and not self.pretrain:
                    target_dst_style_anti_masked = target_dst*t['style_mask_anti_blur']
                    psd_style_anti_masked = pred_src_dst*t['style_mask_anti_blur']

                    src_loss = src_loss + torch.mean( (10*bg_style_power)*nn.dssim( psd_style_anti_masked, target_dst_style_anti_masked, max_val=1.0, filter_size=int(resolution/11.6)), dim=1)
                    src_loss = src_loss + torch.mean( (10*bg_style_power)*torch.square(psd_style_anti_masked - target_dst_style_anti_masked), dim=(1,2,3) )

                # --- dst loss (official L482-492) ---
                dst_loss = _dssim_term(t['target_dst_masked_opt'], pred_dst_dst_masked_opt)
                dst_loss = dst_loss + torch.mean( 10*torch.square( t['target_dst_masked_opt']-pred_dst_dst_masked_opt ), dim=(1,2,3))

                if eyes_mouth_prio:
                    dst_loss = dst_loss + torch.mean( 300*torch.abs( target_dst*target_dstm_em - pred_dst_dst*target_dstm_em ), dim=(1,2,3))

                dst_loss = dst_loss + torch.mean( 10*torch.square( target_dstm - pred_dst_dstm ), dim=(1,2,3) )

                # --- the combined generator loss (official L497-545) ---
                G_loss = src_loss + dst_loss

                if self.options['true_face_power'] != 0:
                    # official L502-509: the code-D prediction on the
                    # SRC code with the ones label -> into G loss
                    src_code_d = self.code_discriminator(f['src_code'])
                    G_loss = G_loss + self.options['true_face_power']*_DLoss(torch.ones_like(src_code_d), src_code_d)

                if gan_power != 0:
                    # official L539-540: D_src on the pred (the
                    # target-D_src forward belongs to the D closure's
                    # own graph branch — not part of G loss)
                    pred_src_src_d, pred_src_src_d2 = self.D_src(pred_src_src_masked_opt)
                    G_loss = G_loss + gan_power*(_DLoss(torch.ones_like(pred_src_src_d), pred_src_src_d)  + \
                                                 _DLoss(torch.ones_like(pred_src_src_d2), pred_src_src_d2))

                    if masked_training:
                        # official L542-545 (nested under the gan
                        # block): minimal src-src-bg rec to suppress
                        # random bright dots from the GAN
                        G_loss = G_loss + 0.000001*nn.total_variation_mse(pred_src_src)
                        G_loss = G_loss + 0.02*torch.mean(torch.square(pred_src_src_anti_masked-t['target_src_anti_masked']), dim=(1,2,3) )

                # the official update op consumes the grads of the
                # TRAINABLE set (liae without random_warp excludes
                # inter_AB — its weights never update and its state
                # stays zero, official); the remaining generator
                # grads (e.g. inter_AB via the dst path) are dropped,
                # exactly as nn.gradients(loss, trainable) computes
                # only the listed variables' gradients
                if self._mp_scaler is not None and not bool(torch.isfinite(G_loss).all()):
                    raise FloatingPointError('nonfinite SAEHD FP16 generator loss')
                _zero_grads([self.src_dst_saveable_weights])
                # official nn.gradients(G_loss, vars) = the batch SUM
                # over the per-sample (N,) loss vector — reproduced as
                # backward with ones_like (a bare .backward() is only
                # legal for numel()==1 and crashes for batch > 1,
                # which the official model suggests: batch 4-8).
                # Phase 8: via the ModelBase helpers this is the
                # scaled/FP32 explicit-grad backward + the native
                # fp16 unscale + overflow-aware update of the
                # official update op (in 'off' mode: the exact
                # Phase 7 code path — plain backward + direct
                # update op)
                self._mp_backward(G_loss)
                self._mp_unscale_opt(self.src_dst_opt, self.src_dst_trainable_weights)
                stepped = self._mp_opt_step(
                    self.src_dst_opt,
                    [ (p.grad, p) for p in self.src_dst_trainable_weights ])
                self._mp_scaler_update()
                if not stepped:
                    raise SkippedGeneratorStep('SAEHD FP16 G gradients overflowed')

                return src_loss, dst_loss

            # ------------------------------------------------------------------
            # Phase 12 Commit 4 — the multi-replica (N > 1) attempt
            # closures: the official per-GPU loop structure (equal
            # contiguous CPU shards, per-GPU forward/loss, per-GPU
            # batch-SUM gradients, average_gv_list, ONE canonical
            # update op, D steps after the G step) through the
            # Commit-1/2/3 foundation. Every closure here runs only
            # when the active plan is multi-replica; the N == 1 runs
            # use the single-device closures above, byte-identical.
            # ------------------------------------------------------------------

            def _replica_module(module, replica):
                # replica 0 -> the canonical module itself; replica > 0
                # -> its Commit-2 mirror (disposable runtime state,
                # bit-exact with the canonical between the plan's
                # syncs)
                if replica == 0:
                    return module
                for cset in self.replica_plan.components:
                    if cset.canonical is module:
                        return cset.mirrors[replica - 1]
                raise ValueError(
                    f"replica {replica} references the unregistered "
                    f"component {getattr(module, 'name', repr(module))} — "
                    "every active SAEHD component is registered in the "
                    "replica plan in on_initialize")

            def _mp_autocast_replica(replica):
                # the ONE run-wide PrecisionPlan's per-replica autocast
                # region (Commit-3 contract: the plan's device_type is
                # the primary's; each replica's safe-forward region
                # pins ITS OWN device type; 'off' mode -> nullcontext)
                self._mp_ensure_resolved()
                device_type = self.replica_plan.replica_devices[replica].type
                return self._mp_plan.autocast_context(device_type=device_type)

            def _src_dst_train_multi(warped_src, target_src, target_srcm, target_srcm_em,
                                     warped_dst, target_dst, target_dstm, target_dstm_em):
                # Phase 12 Commit 4 — the official multi-GPU generator
                # step (official per-GPU loop + CPU-side slicing +
                # per-GPU nn.gradients + average_gv_list + ONE
                # get_update_op, Model_tf.py L374-564): per replica,
                # an equal contiguous CPU shard [r*b, (r+1)*b) of EVERY
                # per-sample input tensor -> per-replica forward/loss
                # on replica r's modules (canonical for r == 0,
                # Commit-2 mirror for r > 0) -> per-replica batch-SUM
                # backward through the ONE global precision plan/
                # scaler (the model layer's _mp_backward) ->
                # canonicalization + the official per-variable replica
                # MEAN (nn.average_gv_list) -> canonical .grad install
                # -> exactly ONE canonical src_dst_opt step through the
                # Commit-3 precision lifecycle (exactly one
                # unscale/step/update per attempt; Class A nonfinite
                # forward/loss on ANY replica = the hard
                # FloatingPointError, never retried / never
                # scaler-recorded; Class B scaled-grad overflow =
                # skipped step + one scaler update + bounded clean
                # retry on the SAME fetched samples) -> mirror sync
                # after the successful step ONLY. Returns the
                # per-replica per-sample (src, dst) loss vectors
                # CONCATENATED in shard/replica order — the official
                # per-GPU concat display contract (history mean = the
                # mean of the concatenated vector).
                plan = self.replica_plan
                n = plan.num_replicas
                # the official per-replica size b = max(1, floor(B/N))
                # with B = the batch the generators actually produced
                # (in production the on_initialize adjustment makes the
                # fetched batch exactly N*b; deriving it from the
                # fetched batch keeps the shards exact in both cases)
                bs_per_gpu = max(1, len(warped_src) // n)
                self._mp_ensure_resolved()
                nn.clear_replica_grads(plan)   # attempt start (every retry too)
                src_vecs, dst_vecs = [], []
                per_replica_gvs = []
                param_lists = nn.replica_param_lists(plan, self.src_dst_trainable_weights)
                # the per-replica shard sources are sliced from the
                # ORIGINAL fetched arrays BEFORE the loop: the loop
                # body below rebinds the target_* parameter names to
                # each replica's prepared tensors (the official
                # variable-reuse style, harmless in the official
                # per-GPU-queue fetch but fatal here where ONE fetched
                # batch is re-sliced per replica) — slicing inside
                # the loop would feed replica r > 0 replica r-1's
                # prepared tensors instead of the fetched batch
                # (silent shard misalignment: dropped samples /
                # empty shards)
                shard_sources = [
                    (warped_src[sl], target_src[sl], target_srcm[sl], target_srcm_em[sl],
                     warped_dst[sl], target_dst[sl], target_dstm[sl], target_dstm_em[sl])
                    for sl in (slice(r * bs_per_gpu, (r + 1) * bs_per_gpu)
                               for r in range(n))
                ]
                for r in range(n):
                    (ws, ts, tsm, tsme, wd, td, tdm, tdme) = shard_sources[r]
                    t = _prepare_targets(ws, ts, tsm, tsme, wd, td, tdm, tdme,
                                         device=plan.replica_devices[r])
                    with _mp_autocast_replica(r):
                        f = AE_forward(t['warped_src'], t['warped_dst'], replica=r)
                    f = { k: v.to(nn.floatx) for k, v in f.items() }
                    if self._mp_scaler is not None and any(
                            not bool(torch.isfinite(v).all()) for v in f.values()):
                        nn.clear_replica_grads(plan)
                        raise FloatingPointError('nonfinite SAEHD FP16 generator forward')
                    pred_src_src = f['pred_src_src']
                    pred_src_srcm = f['pred_src_srcm']
                    pred_dst_dst = f['pred_dst_dst']
                    pred_dst_dstm = f['pred_dst_dstm']
                    pred_src_dst = f['pred_src_dst']
                    pred_src_dstm = f['pred_src_dstm']
                    pred_src_dst_no_code_grad = f['pred_src_dst_no_code_grad']

                    pred_src_src_masked_opt = pred_src_src*t['target_srcm_blur'] if masked_training else pred_src_src
                    pred_dst_dst_masked_opt = pred_dst_dst*t['target_dstm_blur'] if masked_training else pred_dst_dst
                    pred_src_src_anti_masked = pred_src_src*t['target_srcm_anti_blur']

                    target_src = t['target_src']
                    target_dst = t['target_dst']
                    target_srcm = t['target_srcm']
                    target_srcm_em = t['target_srcm_em']
                    target_dstm = t['target_dstm']
                    target_dstm_em = t['target_dstm_em']

                    # --- src loss (official L458-480, replica shard) ---
                    src_loss = _dssim_term(t['target_src_masked_opt'], pred_src_src_masked_opt)
                    src_loss = src_loss + torch.mean( 10*torch.square( t['target_src_masked_opt'] - pred_src_src_masked_opt ), dim=(1,2,3))

                    if eyes_mouth_prio:
                        src_loss = src_loss + torch.mean( 300*torch.abs( target_src*target_srcm_em - pred_src_src*target_srcm_em ), dim=(1,2,3))

                    src_loss = src_loss + torch.mean( 10*torch.square( target_srcm - pred_src_srcm ), dim=(1,2,3) )

                    face_style_power = self.options['face_style_power'] / 100.0
                    if face_style_power != 0 and not self.pretrain:
                        src_loss = src_loss + nn.style_loss(
                            pred_src_dst_no_code_grad*pred_src_dstm.detach(),
                            (pred_dst_dst*pred_dst_dstm).detach(),
                            gaussian_blur_radius=resolution//8,
                            loss_weight=10000*face_style_power)

                    bg_style_power = self.options['bg_style_power'] / 100.0
                    if bg_style_power != 0 and not self.pretrain:
                        target_dst_style_anti_masked = target_dst*t['style_mask_anti_blur']
                        psd_style_anti_masked = pred_src_dst*t['style_mask_anti_blur']

                        src_loss = src_loss + torch.mean( (10*bg_style_power)*nn.dssim( psd_style_anti_masked, target_dst_style_anti_masked, max_val=1.0, filter_size=int(resolution/11.6)), dim=1)
                        src_loss = src_loss + torch.mean( (10*bg_style_power)*torch.square(psd_style_anti_masked - target_dst_style_anti_masked), dim=(1,2,3) )

                    # --- dst loss (official L482-492, replica shard) ---
                    dst_loss = _dssim_term(t['target_dst_masked_opt'], pred_dst_dst_masked_opt)
                    dst_loss = dst_loss + torch.mean( 10*torch.square( t['target_dst_masked_opt']-pred_dst_dst_masked_opt ), dim=(1,2,3))

                    if eyes_mouth_prio:
                        dst_loss = dst_loss + torch.mean( 300*torch.abs( target_dst*target_dstm_em - pred_dst_dst*target_dstm_em ), dim=(1,2,3))

                    dst_loss = dst_loss + torch.mean( 10*torch.square( target_dstm - pred_dst_dstm ), dim=(1,2,3) )

                    # --- the combined generator loss (official L497-545,
                    #     replica shard; the D-side modules are this
                    #     replica's own (canonical r == 0 / mirror r > 0))
                    G_loss = src_loss + dst_loss

                    if self.options['true_face_power'] != 0:
                        code_d = _replica_module(self.code_discriminator, r)
                        src_code_d = code_d(f['src_code'])
                        G_loss = G_loss + self.options['true_face_power']*_DLoss(torch.ones_like(src_code_d), src_code_d)

                    if gan_power != 0:
                        d_src = _replica_module(self.D_src, r)
                        pred_src_src_d, pred_src_src_d2 = d_src(pred_src_src_masked_opt)
                        G_loss = G_loss + gan_power*(_DLoss(torch.ones_like(pred_src_src_d), pred_src_src_d)  + \
                                                     _DLoss(torch.ones_like(pred_src_src_d2), pred_src_src_d2))

                        if masked_training:
                            G_loss = G_loss + 0.000001*nn.total_variation_mse(pred_src_src)
                            G_loss = G_loss + 0.02*torch.mean(torch.square(pred_src_src_anti_masked-t['target_src_anti_masked']), dim=(1,2,3) )

                    # official nn.gradients(gpu_G_loss,
                    # src_dst_trainable_weights) = the per-replica batch
                    # SUM over the shard's per-sample (b,) loss vector —
                    # the per-replica (scaled, under fp16) backward on
                    # this replica's own parameter set (canonical for
                    # r == 0, the Commit-2 mirror for r > 0)
                    if self._mp_scaler is not None and not bool(torch.isfinite(G_loss).all()):
                        nn.clear_replica_grads(plan)
                        raise FloatingPointError('nonfinite SAEHD FP16 generator loss')
                    self._mp_backward(G_loss)
                    params_r = param_lists[r]
                    per_replica_gvs.append([(p.grad, p) for p in params_r])
                    src_vecs.append(src_loss.to(plan.primary_device, copy=False))
                    dst_vecs.append(dst_loss.to(plan.primary_device, copy=False))

                # the official CPU-side reduce: canonicalize (mirror
                # grads -> canonical association + device), the official
                # per-variable replica MEAN, canonical install, and
                # exactly ONE canonical precision step per attempt
                # (Commit-3 foundation through the model-layer _mp_*
                # hooks; Class B cleanup is owned by the foundation)
                stepped = nn.run_replica_precision_step(
                    plan, self._mp_plan, self._mp_scaler, self.src_dst_opt,
                    per_replica_gvs, self.src_dst_trainable_weights,
                    self._mp_unscale_opt, self._mp_opt_step, self._mp_scaler_update)
                if not stepped:
                    raise SkippedGeneratorStep('SAEHD FP16 G gradients overflowed')
                plan.sync_from_canonical()   # mirrors AFTER the successful step only
                return torch.cat(src_vecs, dim=0), torch.cat(dst_vecs, dim=0)

            def _D_train_multi(warped_src, warped_dst):
                # Phase 12 Commit 4 — the official multi-GPU code-D
                # step (Model_tf.py L590-592 per-GPU flavor): the D
                # step runs AFTER the generator update, per replica,
                # re-feeding THIS replica's shard and recomputing the
                # codes with the post-G weights (canonical generator
                # updated, mirrors synced by the successful G step) —
                # entirely FP32 (the official D steps never receive an
                # fp16 treatment; no autocast, no GradScaler);
                # per-replica batch-SUM grads over the code-D weights
                # (this replica's own code-D module) -> canonicalize +
                # the Commit-1 replica mean -> canonical install ->
                # exactly ONE canonical D_code_opt step on the single
                # shared optimizer state -> mirror sync after the
                # successful step.
                plan = self.replica_plan
                n = plan.num_replicas
                # the official per-replica size b = max(1, floor(B/N))
                # with B = the batch the generators actually produced
                # (in production the on_initialize adjustment makes the
                # fetched batch exactly N*b; deriving it from the
                # fetched batch keeps the shards exact in both cases)
                bs_per_gpu = max(1, len(warped_src) // n)
                per_replica_gvs = []
                param_lists = nn.replica_param_lists(plan, self.code_discriminator.get_weights())
                for r in range(n):
                    sl = slice(r*bs_per_gpu, (r+1)*bs_per_gpu)
                    with torch.no_grad():
                        f = AE_forward(warped_src[sl], warped_dst[sl], replica=r)
                    code_d = _replica_module(self.code_discriminator, r)
                    dst_code_d = code_d(f['dst_code'])
                    src_code_d = code_d(f['src_code'])
                    D_code_loss = (_DLoss(torch.ones_like(dst_code_d), dst_code_d) + \
                                   _DLoss(torch.zeros_like(src_code_d), src_code_d) ) * 0.5
                    # the G step left stale code-D grads on this
                    # replica's code-D parameters (the G-loss backward
                    # flows through the true-face term) — drop them
                    # before this replica's D-code backward, exactly
                    # like the single-device closure's group zeroing
                    for p in param_lists[r]:
                        p.grad = None
                    # official nn.gradients(D_code_loss, code-D vars) =
                    # the per-replica batch SUM over the shard's
                    # per-sample (b,) vector
                    torch.autograd.backward(D_code_loss, torch.ones_like(D_code_loss))
                    per_replica_gvs.append([(p.grad, p) for p in param_lists[r]])
                canonicalized = plan.canonicalize_grads(per_replica_gvs)
                agged = nn.average_gv_list(canonicalized)
                for g, p in agged:
                    p.grad = g
                self.D_code_opt.get_update_op(agged)()
                plan.sync_from_canonical()   # after the successful D-code step

            def _D_src_dst_train_multi(warped_src, target_src, target_srcm, target_srcm_em,
                                       warped_dst, target_dst, target_dstm, target_dstm_em):
                # Phase 12 Commit 4 — the official multi-GPU D_src
                # (GAN) step (Model_tf.py L595-605 per-GPU flavor):
                # runs AFTER the generator update (and after the
                # code-D step when applicable), per replica, with the
                # SAME official masked tensors/loss structure (real =
                # the prepared target, fake = the pred, both the
                # masked_opt tensors) recomputed with the post-G
                # weights; per-replica batch-SUM grads over the D_src
                # weights (this replica's own D_src module) ->
                # canonicalize + the Commit-1 replica mean ->
                # canonical install -> exactly ONE canonical
                # D_src_dst_opt step on the single shared optimizer
                # state (entirely FP32 — no autocast, no GradScaler)
                # -> mirror sync after the successful step.
                plan = self.replica_plan
                n = plan.num_replicas
                # the official per-replica size b = max(1, floor(B/N))
                # with B = the batch the generators actually produced
                # (in production the on_initialize adjustment makes the
                # fetched batch exactly N*b; deriving it from the
                # fetched batch keeps the shards exact in both cases)
                bs_per_gpu = max(1, len(warped_src) // n)
                per_replica_gvs = []
                param_lists = nn.replica_param_lists(plan, self.D_src.get_weights())
                for r in range(n):
                    sl = slice(r*bs_per_gpu, (r+1)*bs_per_gpu)
                    t = _prepare_targets(warped_src[sl], target_src[sl], target_srcm[sl], target_srcm_em[sl],
                                         warped_dst[sl], target_dst[sl], target_dstm[sl], target_dstm_em[sl],
                                         device=plan.replica_devices[r])
                    with torch.no_grad():
                        f = AE_forward(t['warped_src'], t['warped_dst'], replica=r)
                    pred_src_src = f['pred_src_src']
                    pred_src_src_masked_opt = pred_src_src*t['target_srcm_blur'] if masked_training else pred_src_src
                    d_src = _replica_module(self.D_src, r)
                    pred_src_src_d, pred_src_src_d2 = d_src(pred_src_src_masked_opt)
                    target_src_d, target_src_d2 = d_src(t['target_src_masked_opt'])
                    D_src_dst_loss = (_DLoss(torch.ones_like(target_src_d), target_src_d) + \
                                      _DLoss(torch.zeros_like(pred_src_src_d), pred_src_src_d) ) * 0.5 + \
                                     (_DLoss(torch.ones_like(target_src_d2), target_src_d2) + \
                                      _DLoss(torch.zeros_like(pred_src_src_d2), pred_src_src_d2) ) * 0.5
                    # the G step left stale D_src grads on this
                    # replica's D_src parameters (the G-loss GAN term)
                    # — drop them before this replica's D_src backward
                    for p in param_lists[r]:
                        p.grad = None
                    # official nn.gradients(D_src_dst_loss, D_src
                    # vars) = the per-replica batch SUM over the
                    # shard's per-sample (b,) vector
                    torch.autograd.backward(D_src_dst_loss, torch.ones_like(D_src_dst_loss))
                    per_replica_gvs.append([(p.grad, p) for p in param_lists[r]])
                canonicalized = plan.canonicalize_grads(per_replica_gvs)
                agged = nn.average_gv_list(canonicalized)
                for g, p in agged:
                    p.grad = g
                self.D_src_dst_opt.get_update_op(agged)()
                plan.sync_from_canonical()   # after the successful D_src step

            def _D_train(warped_src, warped_dst):
                # official D_train (L590-592): the code-D loss
                # 0.5*(DLoss(ones, D(dst_code)) + DLoss(zeros,
                # D(src_code))) (L511-512) — the closure re-feeds
                # the warped tensors and recomputes the codes with
                # the post-src_dst-step weights (the official graph
                # shares the same variable copies); the gradients
                # are taken wrt the code-discriminator weights only
                # (L514), so the recompute is gradient-free and the
                # code-D step touches no generator weight.
                # Phase 8: the D step is ENTIRELY fp32 in every
                # precision mode (the official D steps never receive
                # an fp16 treatment) — no autocast region here and
                # its backward/update never touch the shared fp16
                # scaler.
                # Phase 12 Commit 4: the multi-replica plan (N > 1)
                # routes to the per-replica code-D step (post-G
                # weights, official replica mean, ONE canonical
                # D_code_opt step); N == 1 keeps the single-device
                # body below.
                if self.replica_plan is not None and self.replica_plan.is_multi:
                    return _D_train_multi(warped_src, warped_dst)
                with torch.no_grad():
                    f = AE_forward(warped_src, warped_dst)

                dst_code_d = self.code_discriminator(f['dst_code'])
                src_code_d = self.code_discriminator(f['src_code'])

                D_code_loss = (_DLoss(torch.ones_like(dst_code_d), dst_code_d) + \
                               _DLoss(torch.zeros_like(src_code_d), src_code_d) ) * 0.5

                _zero_grads([self.code_discriminator.get_weights()])
                # official nn.gradients(D_code_loss, code-D vars) =
                # batch SUM over the per-sample (N,) vector — see the
                # G-step note (a bare .backward() crashes for N > 1).
                torch.autograd.backward(D_code_loss, torch.ones_like(D_code_loss))
                self.D_code_opt.get_update_op(
                    [ (p.grad, p) for p in self.code_discriminator.get_weights() ])()

            def _D_src_dst_train(warped_src, target_src, target_srcm, target_srcm_em,
                                 warped_dst, target_dst, target_dstm, target_dstm_em):
                # official D_src_dst_train (L595-605): the D_src loss
                # over full + patch outputs (L532-535) — real = the
                # (prepared) TARGET, fake = the pred, both the
                # masked_opt tensors; the closure re-feeds all eight
                # inputs and recomputes with the post-src_dst-step
                # weights; gradients wrt D_src weights only (L537)
                # -> D_src_dst_opt (the official 'GAN_opt').
                # Phase 8: the D step is ENTIRELY fp32 in every
                # precision mode (the official D steps never receive
                # an fp16 treatment) — no autocast region here and
                # its backward/update never touch the shared fp16
                # scaler.
                # Phase 12 Commit 4: the multi-replica plan (N > 1)
                # routes to the per-replica D_src step (post-G
                # weights, the same official masked-tensor/loss
                # structure, official replica mean, ONE canonical
                # D_src_dst_opt step); N == 1 keeps the single-device
                # body below.
                if self.replica_plan is not None and self.replica_plan.is_multi:
                    return _D_src_dst_train_multi(warped_src, target_src, target_srcm, target_srcm_em,
                                                  warped_dst, target_dst, target_dstm, target_dstm_em)
                t = _prepare_targets(warped_src, target_src, target_srcm, target_srcm_em,
                                     warped_dst, target_dst, target_dstm, target_dstm_em)

                with torch.no_grad():
                    f = AE_forward(t['warped_src'], t['warped_dst'])

                pred_src_src = f['pred_src_src']
                pred_src_src_masked_opt = pred_src_src*t['target_srcm_blur'] if masked_training else pred_src_src

                pred_src_src_d, pred_src_src_d2 = self.D_src(pred_src_src_masked_opt)
                target_src_d, target_src_d2 = self.D_src(t['target_src_masked_opt'])

                D_src_dst_loss = (_DLoss(torch.ones_like(target_src_d), target_src_d) + \
                                  _DLoss(torch.zeros_like(pred_src_src_d), pred_src_src_d) ) * 0.5 + \
                                 (_DLoss(torch.ones_like(target_src_d2), target_src_d2) + \
                                  _DLoss(torch.zeros_like(pred_src_src_d2), pred_src_src_d2) ) * 0.5

                _zero_grads([self.D_src.get_weights()])
                # official nn.gradients(D_src_dst_loss, D_src vars) =
                # batch SUM over the per-sample (N,) vector — see the
                # G-step note (a bare .backward() crashes for N > 1).
                torch.autograd.backward(D_src_dst_loss, torch.ones_like(D_src_dst_loss))
                self.D_src_dst_opt.get_update_op(
                    [ (p.grad, p) for p in self.D_src.get_weights() ])()

            self._src_dst_train = _src_dst_train
            self._D_train = _D_train
            self._D_src_dst_train = _D_src_dst_train
            self._prepare_targets = _prepare_targets

        # Only the declared option transitions above may introduce fresh
        # components on resume. All remaining files must still be valid.
        for model, filename in io.progress_bar_generator(self.model_filename_list, "Initializing models"):
            if first_run or filename in initialize:
                model.init_weights()
            elif filename in retained_optimizers:
                # Saveable validates all keys, dtypes and shapes before
                # copying any tensors. Try the other layout only for an
                # explicitly reactivated pair, after loading its weights.
                try:
                    load_required(model, filename)
                except CheckpointLoadError:
                    pass
                else:
                    continue
                validate_other_optimizer(model.name, retained_optimizers[filename].get_weights())
                model.init_weights()
            else:
                load_required(model, filename)

        ###############

        # Phase 12 Commit 4: the ordered replica device plan (replica
        # 0 = the primary nn.device replica; replicas r > 0 own the
        # disposable Commit-2 mirrors). The plan OBJECT created here
        # is the device TOPOLOGY only — it carries no mirrors until
        # add_component (independent-review round 1: the §10.1.1
        # binding order). It is created AFTER the checkpoint
        # load/init loop above; the MIRROR phase (add_component +
        # initial_sync) is DEFERRED to the end of on_initialize,
        # below the sample-generator block (the §10.1.1 sequence:
        # canonical modules -> checkpoint load -> ALL canonical
        # init — sample generators and, for N > 1, the Commit-3
        # all-device precision resolution triggered right here ->
        # mirrors built from the FINAL canonical weights -> initial
        # sync -> first replica forward). For N > 1 the ONE global
        # precision plan/scaler (Commit-3 all-device resolution) is
        # resolved HERE — before any mirror is constructed — by
        # calling the SAME one-shot _mp_ensure_resolved the lazy
        # lifecycle would call later (its guard makes those later
        # calls no-ops: exactly one plan + one scaler per run, never
        # a second scaler, no duplicated PrecisionPlan logic). N ==
        # 1 gets NO early call — the exact Phase 8 lazy
        # primary-device resolution is preserved. Only the ACTIVE
        # components are mirrored (the optional code-D / D_src
        # components exist only when their powers are non-zero);
        # mirrors are runtime-only state — they never enter the
        # checkpoint / Saveable / optimizer state built above. With
        # one replica the plan carries NO components and NO mirrors
        # — the training closures (call-time is_multi dispatch)
        # take the byte-identical single-device path, so N == 1
        # runs are unchanged.
        if self.is_training:
            self.replica_plan = nn.ReplicaPlan.from_device_config(device_config)
            if self.replica_plan.is_multi:
                # §10.1.1: the multi-device precision resolution
                # completes BEFORE any mirror is constructed
                # (one-shot; the deferred mirror phase below runs
                # after the sample generators)
                self._mp_ensure_resolved()
        else:
            self.replica_plan = None

        # initializing sample generators
        if self.is_training:
            training_data_src_path = self.training_data_src_path if not self.pretrain else self.get_pretraining_data_path()
            training_data_dst_path = self.training_data_dst_path if not self.pretrain else self.get_pretraining_data_path()

            random_ct_samples_path=training_data_dst_path if ct_mode is not None and not self.pretrain else None

            cpu_count = multiprocessing.cpu_count()
            src_generators_count = cpu_count // 2
            dst_generators_count = cpu_count // 2
            if ct_mode is not None:
                src_generators_count = int(src_generators_count * 1.5)

            self.set_training_data_generators ([
                    SampleGeneratorFace(training_data_src_path, random_ct_samples_path=random_ct_samples_path, debug=self.is_debug(), batch_size=self.get_batch_size(),
                        sample_process_options=SampleProcessor.Options(scale_range=[-0.15, 0.15], random_flip=random_src_flip),
                        output_sample_types = [ {'sample_type': SampleProcessor.SampleType.FACE_IMAGE,'warp':random_warp, 'transform':True, 'channel_type' : SampleProcessor.ChannelType.BGR, 'ct_mode': ct_mode,   'random_hsv_shift_amount' : random_hsv_power,                                        'face_type':self.face_type, 'data_format':nn.data_format, 'resolution': resolution},
                                                {'sample_type': SampleProcessor.SampleType.FACE_IMAGE,'warp':False                      , 'transform':True, 'channel_type' : SampleProcessor.ChannelType.BGR, 'ct_mode': ct_mode,                           'face_type':self.face_type, 'data_format':nn.data_format, 'resolution': resolution},
                                                {'sample_type': SampleProcessor.SampleType.FACE_MASK, 'warp':False                      , 'transform':True, 'channel_type' : SampleProcessor.ChannelType.G,   'face_mask_type' : SampleProcessor.FaceMaskType.FULL_FACE, 'face_type':self.face_type, 'data_format':nn.data_format, 'resolution': resolution},
                                                {'sample_type': SampleProcessor.SampleType.FACE_MASK, 'warp':False                      , 'transform':True, 'channel_type' : SampleProcessor.ChannelType.G,   'face_mask_type' : SampleProcessor.FaceMaskType.EYES_MOUTH, 'face_type':self.face_type, 'data_format':nn.data_format, 'resolution': resolution},
                                              ],
                        uniform_yaw_distribution=self.options['uniform_yaw'] or self.pretrain,
                        generators_count=src_generators_count ),

                    SampleGeneratorFace(training_data_dst_path, debug=self.is_debug(), batch_size=self.get_batch_size(),
                        sample_process_options=SampleProcessor.Options(scale_range=[-0.15, 0.15], random_flip=random_dst_flip),
                        output_sample_types = [ {'sample_type': SampleProcessor.SampleType.FACE_IMAGE,'warp':random_warp, 'transform':True, 'channel_type' : SampleProcessor.ChannelType.BGR,                                                                'face_type':self.face_type, 'data_format':nn.data_format, 'resolution': resolution},
                                                {'sample_type': SampleProcessor.SampleType.FACE_IMAGE,'warp':False                      , 'transform':True, 'channel_type' : SampleProcessor.ChannelType.BGR,                                                'face_type':self.face_type, 'data_format':nn.data_format, 'resolution': resolution},
                                                {'sample_type': SampleProcessor.SampleType.FACE_MASK, 'warp':False                      , 'transform':True, 'channel_type' : SampleProcessor.ChannelType.G,   'face_mask_type' : SampleProcessor.FaceMaskType.FULL_FACE, 'face_type':self.face_type, 'data_format':nn.data_format, 'resolution': resolution},
                                                {'sample_type': SampleProcessor.SampleType.FACE_MASK, 'warp':False                      , 'transform':True, 'channel_type' : SampleProcessor.ChannelType.G,   'face_mask_type' : SampleProcessor.FaceMaskType.EYES_MOUTH, 'face_type':self.face_type, 'data_format':nn.data_format, 'resolution': resolution},
                                              ],
                        uniform_yaw_distribution=self.options['uniform_yaw'] or self.pretrain,
                        generators_count=dst_generators_count ),
                ])

            # Phase 12 Commit 4 (independent-review round 1): the
            # §10.1.1 MIRROR phase — executed ONLY now, after the
            # checkpoint load/init, the sample generators above,
            # and (N > 1) the all-device precision resolution at
            # plan creation: mirrors are built from the FINAL
            # canonical weights and initial-synced before the first
            # replica forward. N == 1: the plan holds no components
            # and no mirrors — this block is skipped.
            if self.replica_plan is not None and self.replica_plan.is_multi:
                if 'df' in archi_type:
                    mirror_components = [self.encoder, self.inter,
                                         self.decoder_src, self.decoder_dst]
                else:
                    mirror_components = [self.encoder, self.inter_AB,
                                         self.inter_B, self.decoder]
                if self.options['true_face_power'] != 0:
                    mirror_components.append(self.code_discriminator)
                if gan_power != 0:
                    mirror_components.append(self.D_src)
                for comp in mirror_components:
                    self.replica_plan.add_component(comp)
                self.replica_plan.initial_sync()

        ###############

    #override
    def _mp_ensure_resolved(self):
        # Phase 12 Commit 4: the multi-replica run resolves the ONE
        # global PrecisionPlan against EVERY selected replica device
        # (the Commit-3 all-device capability check — Milestone E:
        # an unsupported mode on ANY selected device fails training
        # start explicitly, never a silent per-device downgrade);
        # the returned plan/scaler remain the ONE global pair of the
        # run (each replica's autocast region pins its own device
        # type through PrecisionPlan.autocast_context). The
        # single-replica (N == 1) run keeps the EXACT Phase 8
        # primary-device resolution (the unchanged official
        # single-device path).
        if self._mp_plan is not None:
            return
        plan = self.replica_plan
        if plan is not None and plan.is_multi:
            from core.leras import mixed_precision as mp
            self._mp_plan = mp.resolve_precision_devices(self.precision, plan.replica_devices)
            self._mp_scaler = self._mp_plan.make_scaler()
            if self.is_training:
                io.log_info (f"Training precision: {self._mp_plan.describe()}")
        else:
            super()._mp_ensure_resolved()

    #override
    def finalize(self):
        # Phase 12 Commit 4: dispose the disposable replica mirrors
        # (Commit-2 plan lifecycle: the mirror module references and
        # the plan's bookkeeping are released; the canonical
        # modules/parameters/buffers and ALL checkpoint-owned state
        # stay intact, and no stale mirror reference survives into a
        # later model lifecycle) before the official ModelBase
        # teardown.
        plan = getattr(self, 'replica_plan', None)
        if plan is not None:
            plan.dispose()
            self.replica_plan = None
        super().finalize()

    #override
    def onTrainOneIter(self):
        # torch (Phase 6B): the official onTrainOneIter (Model_tf.py
        # L767-782) — the sample fetch, the src_dst_train step
        # (generator + src_dst_opt update), the code-D step and the
        # D_src step (the official order: the D steps run AFTER the
        # generator step, on the post-update weights), and the
        # official two-value loss return (the per-sample vector
        # means). The train closures are built in on_initialize
        # (above), mirroring the official graph-construction
        # location.
        if self.get_iter() == 0 and not self.pretrain and not self.pretrain_just_disabled:
            io.log_info('You are training the model from scratch. It is strongly recommended to use a pretrained model to speed up the training and improve the quality.\n')

        ( (warped_src, target_src, target_srcm, target_srcm_em), \
          (warped_dst, target_dst, target_dstm, target_dstm_em) ) = self.generate_next_samples()

        # gradient hygiene: the official fresh nn.gradients per
        # session.run means no .grad may survive into this
        # iteration — zero every optimizer group before the first
        # backward (the D closures additionally zero their own
        # groups before their backdrops, discarding the stale
        # code-D / D_src grads accumulated by the G-loss backward).
        # Phase 12 Commit 4: the multi-replica plan extends the
        # cleanup to the disposable MIRROR parameters as well
        # (complete canonical + all-mirror grad cleanup — the
        # Commit-3 §6.1 attempt-start hygiene); N == 1 keeps the
        # canonical-only zeroing above.
        if self.replica_plan is not None and self.replica_plan.is_multi:
            nn.clear_replica_grads(self.replica_plan)
        else:
            grad_groups = [self.src_dst_saveable_weights]
            if self.options['true_face_power'] != 0:
                grad_groups.append(self.code_discriminator.get_weights())
            if self.gan_power != 0:
                grad_groups.append(self.D_src.get_weights())
            for group in grad_groups:
                for p in group:
                    p.grad = None

        src_loss, dst_loss = self._mp_run_generator(
            self._src_dst_train, warped_src, target_src, target_srcm, target_srcm_em,
            warped_dst, target_dst, target_dstm, target_dstm_em)

        if self.options['true_face_power'] != 0 and not self.pretrain:
            self._D_train (warped_src, warped_dst)

        if self.gan_power != 0:
            self._D_src_dst_train (warped_src, target_src, target_srcm, target_srcm_em, warped_dst, target_dst, target_dstm, target_dstm_em)

        # the official returns the per-sample means as plain floats
        # (np.mean of numpy vectors); .detach() first — same values,
        # no torch grad-conversion warning
        return ( ('src_loss', float(src_loss.mean().detach()) ),
                 ('dst_loss', float(dst_loss.mean().detach()) ), )

    #override
    def onGetPreview(self, samples, for_history=False):
        # torch (Phase 6B): the official onGetPreview (Model_tf.py
        # L785-855) — AE_view fed with the UNWARPED targets, the
        # NHWC preview strips, and the official layouts:
        # resolution <= 256 -> two previews ('SAEHD': S, SS, D, DD,
        # SD and 'SAEHD masked' with SD_mask = DDM*SDM for face_type
        # < HEAD else SDM); resolution > 256 -> the six previews
        # (src-src, dst-dst, pred + the masked variants).
        ( (warped_src, target_src, target_srcm, target_srcm_em),
          (warped_dst, target_dst, target_dstm, target_dstm_em) ) = samples

        S, D, SS, DD, DDM, SD, SDM = [ np.clip( nn.to_data_format(x,"NHWC", self.model_data_format), 0.0, 1.0) for x in ([target_src,target_dst] + self.AE_view (target_src, target_dst) ) ]
        DDM, SDM = [ np.repeat (x, (3,), -1) for x in [DDM, SDM] ]

        target_srcm, target_dstm = [ nn.to_data_format(x,"NHWC", self.model_data_format) for x in ([target_srcm, target_dstm] ) ]

        n_samples = min(4, self.get_batch_size(), 800 // self.resolution, len(S), len(D))

        if self.resolution <= 256:
            result = []

            st = []
            for i in range(n_samples):
                ar = S[i], SS[i], D[i], DD[i], SD[i]
                st.append ( np.concatenate ( ar, axis=1) )
            result += [ ('SAEHD', np.concatenate (st, axis=0)), ]

            st_m = []
            for i in range(n_samples):
                SD_mask = DDM[i]*SDM[i] if self.face_type < FaceType.HEAD else SDM[i]

                ar = S[i]*target_srcm[i], SS[i], D[i]*target_dstm[i], DD[i]*DDM[i], SD[i]*SD_mask
                st_m.append ( np.concatenate ( ar, axis=1) )

            result += [ ('SAEHD masked', np.concatenate (st_m, axis=0)), ]
        else:
            result = []

            st = []
            for i in range(n_samples):
                ar = S[i], SS[i]
                st.append ( np.concatenate ( ar, axis=1) )
            result += [ ('SAEHD src-src', np.concatenate (st, axis=0)), ]

            st = []
            for i in range(n_samples):
                ar = D[i], DD[i]
                st.append ( np.concatenate ( ar, axis=1) )
            result += [ ('SAEHD dst-dst', np.concatenate (st, axis=0)), ]

            st = []
            for i in range(n_samples):
                ar = D[i], SD[i]
                st.append ( np.concatenate ( ar, axis=1) )
            result += [ ('SAEHD pred', np.concatenate (st, axis=0)), ]

            st_m = []
            for i in range(n_samples):
                ar = S[i]*target_srcm[i], SS[i]
                st_m.append ( np.concatenate ( ar, axis=1) )
            result += [ ('SAEHD masked src-src', np.concatenate (st_m, axis=0)), ]

            st_m = []
            for i in range(n_samples):
                ar = D[i]*target_dstm[i], DD[i]*DDM[i]
                st_m.append ( np.concatenate ( ar, axis=1) )
            result += [ ('SAEHD masked dst-dst', np.concatenate (st_m, axis=0)), ]

            st_m = []
            for i in range(n_samples):
                SD_mask = DDM[i]*SDM[i] if self.face_type < FaceType.HEAD else SDM[i]
                ar = D[i]*target_dstm[i], SD[i]*SD_mask
                st_m.append ( np.concatenate ( ar, axis=1) )
            result += [ ('SAEHD masked pred', np.concatenate (st_m, axis=0)), ]

        return result

    # Phase 11 (DFM/ONNX): the official tf2onnx export
    # (Model_tf.py L700-750 — the in_face:0 (None,res,res,3) NHWC ->
    # out_face_mask:0 / out_celeb_face:0 / out_celeb_face_mask:0 NHWC
    # opset-12 contract, name='SAEHD') on the torch foundation.
    def export_dfm (self):
        output_path = self.get_strpath_storage_for_file('model.dfm')
        io.log_info(f'Dumping .dfm to {output_path}')

        # Official L706: the export graph is NCHW.  The model's own
        # data-format rule (on_initialize, the official L191 rule — no
        # is_exporting clause) is overridden for the export only; the
        # production ExportDFM process exits right after this call, so
        # the switch is harmless there (the test harness restores it).
        nn.set_data_format ('NCHW')

        # torch replacement for the official placeholder graph: the
        # official 'in_face' NHWC placeholder is transposed to NCHW,
        # the official non-training inference chain (the AE_merge code
        # chain, official L709-730 — the df and liae branches) runs,
        # and the three heads are transposed back to NHWC under the
        # official names.  The torch exporter is the legacy TorchScript
        # ONNX exporter (dynamo=False): torch 2.14's dynamo path
        # requires onnxscript (deliberately not installed — the Phase
        # 10E dependency decision in PHASE10_STATE.md), and the legacy
        # path reproduces the official tf2onnx name-based contract
        # (dynamic_axes + opset_version + input/output names) exactly.
        class _DFMWrapper (torch.nn.Module):
            def __init__ (self, model):
                super().__init__()
                # register only the archi sub-models (the exported
                # graph); the discriminators / optimizers / sample
                # state are training-side and never traced
                if 'df' in model.archi_type:
                    self.encoder = model.encoder
                    self.inter = model.inter
                    self.decoder_src = model.decoder_src
                    self.decoder_dst = model.decoder_dst
                    self.is_df = True
                else:
                    self.encoder = model.encoder
                    self.inter_B = model.inter_B
                    self.inter_AB = model.inter_AB
                    self.decoder = model.decoder
                    self.is_df = False

            def forward (self, in_face):
                # in_face: NHWC float32 [0..1] (the official
                # placeholder layout)
                x = in_face.permute (0, 3, 1, 2).contiguous()

                if self.is_df:
                    dst_code = self.inter ( self.encoder (x) )
                    pred_src_dst, pred_src_dstm = self.decoder_src (dst_code)
                    _, pred_dst_dstm = self.decoder_dst (dst_code)
                else:
                    code = self.encoder (x)
                    dst_inter_B_code = self.inter_B (code)
                    dst_inter_AB_code = self.inter_AB (code)
                    dst_code = torch.cat ( [dst_inter_B_code, dst_inter_AB_code], dim=nn.conv2d_ch_axis )
                    src_dst_code = torch.cat ( [dst_inter_AB_code, dst_inter_AB_code], dim=nn.conv2d_ch_axis )

                    pred_src_dst, pred_src_dstm = self.decoder (src_dst_code)
                    _, pred_dst_dstm = self.decoder (dst_code)

                # the use_fp16 export knob: the archi boundary casts
                # already return fp32 heads (the official decoder
                # casts x/m back to float32) — the explicit casts keep
                # the ONNX output dtype contract (float32) explicit
                # for both precisions
                pred_dst_dstm = pred_dst_dstm.to(torch.float32)
                pred_src_dst = pred_src_dst.to(torch.float32)
                pred_src_dstm = pred_src_dstm.to(torch.float32)

                # official output order: out_face_mask (the DST
                # learned mask), out_celeb_face, out_celeb_face_mask
                return ( pred_dst_dstm.permute (0, 2, 3, 1),
                         pred_src_dst.permute (0, 2, 3, 1),
                         pred_src_dstm.permute (0, 2, 3, 1) )

        wrapper = _DFMWrapper(self)
        example = torch.zeros(1, self.resolution, self.resolution, 3,
                              dtype=torch.float32, device=next(wrapper.parameters()).device)

        torch.onnx.export(
            wrapper, (example,),
            f=output_path,
            input_names=['in_face:0'],
            output_names=['out_face_mask:0', 'out_celeb_face:0',
                          'out_celeb_face_mask:0'],
            opset_version=12,
            dynamo=False,
            dynamic_axes={'in_face:0': {0: 'batch'},
                          'out_face_mask:0': {0: 'batch'},
                          'out_celeb_face:0': {0: 'batch'},
                          'out_celeb_face_mask:0': {0: 'batch'}},
            do_constant_folding=True,
        )

        # The TorchScript exporter can leave the output H/W
        # annotations symbolic although the executed outputs are
        # always (N,res,res,C) — align the annotation with the
        # contract (the Phase 10E XSeg pattern).
        model = onnx.load(output_path)
        for out in model.graph.output:
            if out.name in ('out_face_mask:0', 'out_celeb_face:0',
                            'out_celeb_face_mask:0'):
                dims = out.type.tensor_type.shape.dim
                dims[1].dim_value = self.resolution
                dims[2].dim_value = self.resolution
        onnx.save(model, output_path)

    #override
    def get_model_filename_list(self):
        return self.model_filename_list

    #override
    def onSave(self):
        for model, filename in io.progress_bar_generator(self.get_model_filename_list(), "Saving", leave=False):
            model.save_weights ( self.get_strpath_storage_for_file(filename) )

    #override
    def should_save_preview_history(self):
        return (not io.is_colab() and self.iter % ( 10*(max(1,self.resolution // 64)) ) == 0) or \
               (io.is_colab() and self.iter % 100 == 0)

    def predictor_func (self, face=None):
        face = nn.to_data_format(face[None,...], self.model_data_format, "NHWC")

        bgr, mask_dst_dstm, mask_src_dstm = [ nn.to_data_format(x,"NHWC", self.model_data_format).astype(np.float32) for x in self.AE_merge (face) ]

        return bgr[0], mask_src_dstm[0][...,0], mask_dst_dstm[0][...,0]

    #override
    def get_MergerConfig(self):
        import merger
        return self.predictor_func, (self.options['resolution'], self.options['resolution'], 3), merger.MergerConfigMasked(face_type=self.face_type, default_mode = 'overlay')

Model = SAEHDModel
