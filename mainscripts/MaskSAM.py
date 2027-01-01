"""Optional SAM 3.1 still-image proposals. No server, custom nodes or tracker."""

import json
import sys

import torch
import torch.nn.functional as F


def _weights(path, utils):
    from safetensors import safe_open

    text, vision = {}, {}
    with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
        if "detector.backbone.vision_backbone.propagation_convs.0.conv_1x1.weight" not in checkpoint.keys():
            raise ValueError("Choose SAM 3.1 multiplex detector weights in safetensors format.")
        language = "detector.backbone.language_backbone."
        for key in checkpoint.keys():
            if key.startswith(language + "encoder."):
                text[key[len(language):]] = checkpoint.get_tensor(key)
            elif key.startswith("detector."):
                name = key.removeprefix("detector.")
                tensor = checkpoint.get_tensor(key)
                if name.endswith((".in_proj_weight", ".in_proj_bias")):
                    layer, kind = name.rsplit(".in_proj_", 1)
                    for qkv, part in zip("qkv", tensor.chunk(3), strict=True):
                        vision[f"{layer}.{qkv}_proj.{kind}"] = part
                else:
                    vision[name] = tensor
        return utils.transformers_convert(text, "encoder.", "", 32), vision


class SAM31:
    label = "SAM 3.1 / face + mouth + eyes"
    prompts = ("face", "mouth", "eyes")
    objects = ("hair", "hand", "glasses frame", "beard", "glasses")

    @torch.inference_mode()
    def __init__(self, core, weights, device, *, prompts=None):
        if not (core / "comfy/ldm/sam3/detector.py").is_file():
            raise ValueError("Install the optional SAM core as described in doc/guides/AUTO_MASKS.md.")
        if str(core) not in sys.path:
            sys.path.append(str(core))
        from comfy.cli_args import args

        args.cpu = device.type == "cpu"
        args.disable_dynamic_vram = args.force_fp32 = args.use_pytorch_cross_attention = True
        from comfy import clip_model, ops, utils
        from comfy.ldm.sam3.detector import SAM3Detector

        self.device = device
        settings = dict(device=device, dtype=torch.float32, operations=ops.disable_weight_init)
        text, vision = _weights(weights, utils)
        # Each word in these fixed phrases has one whole-word CLIP token.
        if prompts is not None:
            self.prompts = prompts
        vocab = json.loads((core / "comfy/sd1_tokenizer/vocab.json").read_text(encoding="utf-8"))
        ids = torch.zeros(len(self.prompts), 32, device=device, dtype=torch.long)
        for i, phrase in enumerate(self.prompts):
            tokens = [49406] + [vocab[word + "</w>"] for word in phrase.split()] + [49407]
            ids[i, :len(tokens)] = torch.tensor(tokens, device=device)
        self.mask = ids.ne(0)
        config = dict(hidden_act="gelu", hidden_size=1024, intermediate_size=4096,
                      num_attention_heads=16, num_hidden_layers=24, max_position_embeddings=32,
                      projection_dim=512, vocab_size=49408, layer_norm_eps=1e-5, eos_token_id=49407)
        encoder = clip_model.CLIPTextModel_(config, **settings).eval()
        encoder.load_state_dict(text, strict=True)
        embedded, _, _ = encoder(ids, attention_mask=self.mask)
        del encoder, text
        self.net = SAM3Detector(image_model="SAM31", **settings).eval()
        self.net.load_state_dict(vision, strict=True)
        self.queries = self.net.backbone.language_backbone.resizer(embedded)

    @torch.inference_mode()
    def parts(self, img, *, require_face=False):
        """Share one image encoding across face features and optional object queries."""
        rgb = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1)[None].float() / 255
        image = F.interpolate(rgb.to(self.device), (1008, 1008), mode="bilinear", align_corners=False)
        features, positions, _, _ = self.net.backbone.vision_backbone(image)
        note = ""
        parts = {}
        for i, word in enumerate(self.prompts):
            _, scores, masks, out = self.net._detect(
                features, positions, self.queries[i:i + 1], self.mask[i:i + 1]
            )
            if not (torch.isfinite(scores).all() and torch.isfinite(masks).all()
                    and torch.isfinite(out["presence"]).all()):
                raise ValueError("Invalid SAM scores. Check the image and model.")
            probs = scores[0].sigmoid()
            prob, best = probs.max(dim=0)
            present = probs * out["presence"].sigmoid().item() > 0.5
            if word == "face":
                if prob <= 0.5:
                    if require_face:
                        raise ValueError("No confident face. Try another method.")
                    note = "No confident SAM face. Check the draft."
                elif not present[best] or (scores[0] > 0).sum() > 1:
                    note = "Check which face was selected."
            if word in self.objects:
                # More than one hand or strand of hair can cross the same face.
                selected = masks[:, present]
            elif prob > 0.5 and (word != "eyes" or present[best]):
                selected = masks[:, best:best + 1]
            else:
                selected = masks[:, :0]
            if selected.shape[1]:
                logits = F.interpolate(selected, (256, 256), mode="bilinear", align_corners=False)
                pixels = (logits[0] > 0).any(dim=0)
            else:
                pixels = torch.zeros((256, 256), dtype=torch.bool, device=self.device)
            parts[word] = pixels.cpu().numpy()
        return parts, note

    def __call__(self, face, img):
        parts, note = self.parts(img, require_face=True)
        return parts["face"] | parts["mouth"] | parts["eyes"], note
