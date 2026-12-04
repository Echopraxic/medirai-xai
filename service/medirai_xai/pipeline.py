"""Image -> every number the explanation needs, reproducing the research pipeline step by step.

  preprocess   EXIF orientation applied, RGB, longest side 768 px (LANCZOS) and a JPEG quality-95 round trip: the
               cache every model was trained and evaluated on (tools/cache_images.py)
  classifier   ResNet50 + melanoma head (kdv8f_mel s3); 224 px, MEDIR normalisation; mean over the 8 dihedral
               views of the logit margin and of p(melanoma) (eval/final_model_report.tta_logits); p = sigmoid(m / T)
  outline      clinical UNet with flip TTA (segmentation/predict_unet), largest component (postprocess.clean_mask);
               SAM ViT-B centre-point mask (segmentation/sam_masks); flag = postprocess.quality_flag_v1
  features     handcrafted A/B/C/T/S features on the 768 px image and mask (features/extract.extract)
  concepts     MONET image embedding vs precomputed concept text embeddings (concepts/monet_concepts)
  scope/tone   DINOv2-L CLS embedding -> scope distance and darker-skin rule (interpret/explanation_features)
  heatmap      Grad-CAM of the malignant logit at the last ResNet50 block (optional)
No research code is copied: each step imports the function the evaluated pipeline used.
"""
import base64
import io
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn

from .config import REPO

for sub in ("features", "segmentation", "concepts", "interpret", "explain", "trees"):
    sys.path.insert(0, str(REPO / sub))

MAX_SIDE = 768
INPUT_SIZE = 224
MEDIR_STATS = ([0.6689, 0.5090, 0.4417], [0.1336, 0.1352, 0.1486])   # classifier/train_sprint.MEDIR_STATS
MONET_TO_FEATURE = {"M_dark_pigment": "C_monet_dark_pigment", "M_vessels": "C_monet_vessels",
                    "M_ulceration_crust": "T_monet_ulceration_crust"}   # features/add_monet.MONET_FEATURES
DIHEDRAL = [lambda x: x, lambda x: x.flip(-1), lambda x: x.flip(-2), lambda x: x.flip(-1).flip(-2),
            lambda x: x.transpose(-1, -2), lambda x: x.transpose(-1, -2).flip(-1),
            lambda x: x.transpose(-1, -2).flip(-2), lambda x: x.transpose(-1, -2).flip(-1).flip(-2)]


class ImageError(ValueError):
    """The upload is not a usable photograph (unreadable, too small)."""


def preprocess(data: bytes, min_side=128) -> Image.Image:
    try:
        im = Image.open(io.BytesIO(data))
        im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception as err:
        raise ImageError(f"not a readable image ({type(err).__name__})") from err
    if min(im.size) < min_side:
        raise ImageError(f"image too small: {im.size[0]}x{im.size[1]} px, need at least {min_side} px per side")
    scale = MAX_SIDE / max(im.size)
    if scale < 1:
        im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
    buf = io.BytesIO()          # every cached image was re-encoded once, resized or not

    im.save(buf, format="JPEG", quality=95)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class Classifier(nn.Module):
    """The research ResNetBinary layout (net.model = torchvision ResNet50 with the uncertaintyNet head; mel_head on
    the 2048-d penultimate), built without downloading ImageNet weights; the checkpoint is loaded strictly."""
    def __init__(self):
        super().__init__()
        import torchvision.models as tvm
        self.net = nn.Module()
        self.net.model = tvm.resnet50(weights=None)
        self.net.model.fc = nn.Sequential(nn.BatchNorm1d(2048), nn.Linear(2048, 256), nn.ReLU6(), nn.Linear(256, 2))
        self.mel_head = nn.Linear(2048, 1)

    def forward(self, x):
        feats = []
        h = self.net.model.avgpool.register_forward_hook(lambda m, i, o: feats.append(o.flatten(1)))
        try:
            logits = self.net.model(x)
        finally:
            h.remove()
        return logits, feats[0]


class Vision:
    def __init__(self, bundle, device="auto", tta_views=8):
        import json
        from pathlib import Path
        from torchvision import transforms
        self.b = Path(bundle)
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                                   else ("cpu" if device == "auto" else device))
        self.views = DIHEDRAL[:tta_views]
        self.op = json.loads((self.b / "operating_point.json").read_text())

        self.clf = Classifier()
        state = torch.load(self.b / "classifier/checkpoint_best_val.pth.tar", map_location="cpu", weights_only=False)
        self.clf.load_state_dict(state.get("network_state_dict", state), strict=True)
        self.clf.to(self.device).eval()
        self.tf = transforms.Compose([transforms.Resize((INPUT_SIZE, INPUT_SIZE)), transforms.ToTensor(),
                                      transforms.Normalize(*MEDIR_STATS)])

        from unet_resnet import ResNetUNet
        ck = torch.load(self.b / "segmentation/unet_clinical.pt", map_location="cpu", weights_only=False)
        self.unet = ResNetUNet(pretrained=False)
        self.unet.load_state_dict(ck["state_dict"])
        self.unet.to(self.device).eval()
        self.unet_size = ck["size"]

        from segment_anything import SamPredictor, sam_model_registry
        sam = sam_model_registry["vit_b"](checkpoint=str(self.b / "segmentation/sam_vit_b.pth"))
        self.sam = SamPredictor(sam.to(self.device).eval())

        from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
        self.dino = AutoModel.from_pretrained(self.b / "hf/dinov2-large", local_files_only=True).to(self.device).eval()
        self.dino_proc = AutoImageProcessor.from_pretrained(self.b / "hf/dinov2-large", local_files_only=True)
        self.monet = CLIPModel.from_pretrained(self.b / "hf/monet", local_files_only=True).to(self.device).eval()
        self.monet_proc = CLIPProcessor.from_pretrained(self.b / "hf/monet", local_files_only=True).image_processor
        t = np.load(self.b / "monet_text.npz")
        self.monet_names, self.monet_text, self.monet_ref = list(t["names"]), t["emb"], t["ref"]

    # ------------------------------------------------------------------------------------------------ steps
    @torch.no_grad()
    def classify(self, img):
        x = self.tf(img)[None].to(self.device)
        margins, mels = [], []
        for v in self.views:
            logits, f = self.clf(v(x))
            margins.append(float(logits[0, 1] - logits[0, 0]))
            mels.append(float(torch.sigmoid(self.clf.mel_head(f).squeeze())))
        margin = float(np.mean(margins))
        p = 1 / (1 + np.exp(-margin / self.op["temperature"]))
        return {"margin": margin, "p_malignant": float(p), "p_melanoma": float(np.mean(mels)),
                "p_raw": float(1 / (1 + np.exp(-margin)))}

    @torch.no_grad()
    def outline(self, img):
        from postprocess import border_touch_fraction, clean_mask, dice, quality_flag_v1
        from predict_unet import predict_prob
        from sam_masks import centre_point_mask
        prob = predict_prob(self.unet, img, self.unet_size, self.device)
        mask, _ = clean_mask(prob > 0.5)
        arr = np.asarray(img)
        sam_mask, _ = centre_point_mask(self.sam, arr)
        sam_mask, _ = clean_mask(sam_mask)   # as segmentation/sam_masks.py saves it
        area = int(mask.sum())
        mean_prob = float(prob[mask].mean()) if area else 0.0
        flag = quality_flag_v1(area / mask.size, border_touch_fraction(mask), dice(mask, sam_mask), mean_prob)
        return mask, flag

    def features(self, img, mask):
        from extract import extract
        return extract(np.asarray(img), mask)

    @torch.no_grad()
    def embeddings(self, img):
        px = self.dino_proc(images=[img], return_tensors="pt")["pixel_values"].to(self.device)
        dino = self.dino(pixel_values=px).last_hidden_state[:, 0].float().cpu().numpy()[0]
        px = self.monet_proc(images=[img], return_tensors="pt")["pixel_values"].to(self.device)
        out = self.monet.get_image_features(pixel_values=px)
        m = (out if torch.is_tensor(out) else out.pooler_output).float().cpu().numpy()[0]
        m = m / np.linalg.norm(m)
        concepts = {n: float(m @ e - m @ self.monet_ref) for n, e in zip(self.monet_names, self.monet_text)}
        return dino, concepts

    def gradcam(self, img, cls=1):
        """Grad-CAM of the class logit at layer4 (single view), as a PNG overlay on the 768 px image."""
        x = self.tf(img)[None].to(self.device).requires_grad_(False)
        acts, grads = [], []
        layer = self.clf.net.model.layer4[-1]
        h1 = layer.register_forward_hook(lambda m, i, o: acts.append(o))
        h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
        try:
            with torch.enable_grad():
                logits, _ = self.clf(x)
                self.clf.zero_grad()
                logits[0, cls].backward()
        finally:
            h1.remove()
            h2.remove()
        w = grads[0].mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * acts[0]).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(img.height, img.width), mode="bilinear", align_corners=False)[0, 0]
        cam = (cam / (cam.max() + 1e-8)).detach().cpu().numpy()
        return overlay_png(img, cam)

    # ------------------------------------------------------------------------------------------------ all
    def run(self, img, heatmap=False):
        t, times = time.perf_counter(), {}

        def lap(name):
            nonlocal t
            now = time.perf_counter()
            times[name] = round((now - t) * 1000, 1)
            t = now
        cls = self.classify(img)
        lap("classifier")
        mask, flag = self.outline(img)
        lap("outline")
        try:
            feats = self.features(img, mask)
        except ValueError:          # no usable outline: features cannot be measured
            feats, flag = None, "fail"
        lap("features")
        dino, monet = self.embeddings(img)
        lap("embeddings")
        if feats is not None:
            feats.update({MONET_TO_FEATURE[k]: monet[k] for k in MONET_TO_FEATURE})
        cam = self.gradcam(img) if heatmap else None
        if heatmap:
            lap("heatmap")
        return {"classifier": cls, "mask_quality": flag, "features": feats, "dinov2": dino, "monet": monet,
                "heatmap_png": cam, "timings_ms": times}


def overlay_png(img, cam, alpha=0.45):
    """Warm colormap over the photograph, no colour bar; returned as base64 PNG."""
    import matplotlib
    rgba = matplotlib.colormaps["inferno"](cam)[..., :3]
    base = np.asarray(img).astype(np.float32) / 255
    a = (alpha * cam)[..., None]
    out = (base * (1 - a) + rgba * a)
    buf = io.BytesIO()
    Image.fromarray((out * 255).clip(0, 255).astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()
