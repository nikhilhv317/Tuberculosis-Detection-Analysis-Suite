"""
TB Chest X-Ray Analysis — Streamlit App
========================================
Pipeline A  (Healthy / Sick):
    Upload → CLAHE → U-Net LungMasker (soft) → EfficientNet-B2 → 3-class softmax
    Shows: Input | Lung Segmentation Overlay | Classification Results | Grad-CAM

Pipeline B  (TB):
    Same classification → if TB → DenseNet-121 FPN Faster R-CNN → bbox detection
    Shows: Input | Lung Segmentation Overlay | Detection Boxes + Scores | Grad-CAM

Required files (same folder as app.py):
    classify_best_soft.pth   — EfficientNet-B2 classifier checkpoint
    unet_lung_best.pth       — U-Net EfficientNet-B2 lung segmentation checkpoint
    tb_det_densenet_best.pth — Faster R-CNN DenseNet FPN detection checkpoint
"""

import warnings
warnings.filterwarnings("ignore")

import io
import base64
import streamlit as st
import streamlit.components.v1 as components
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms.functional as TF
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter

# ── third-party ───────────────────────────────────────────────────────────────
try:
    import segmentation_models_pytorch as smp
    SMP_OK = True
except ImportError:
    SMP_OK = False

try:
    import timm
    TIMM_OK = True
except ImportError:
    TIMM_OK = False

try:
    import torchxrayvision as xrv
    XRV_OK = True
except ImportError:
    XRV_OK = False

from torchvision.ops import FeaturePyramidNetwork
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator


# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════════
CLF_CKPT    = "classify_best_soft.pth"
UNET_CKPT   = "unet_lung_best.pth"
DET_CKPT    = "tb_det_densenet_best.pth"

IMG_SIZE        = 224
CLF_CLASSES     = ["Healthy", "Sick", "TB"]
MASKING         = "soft"
DET_CONF_THRESH = 0.50
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ANCHOR_SIZES  = ((16,), (32,), (64,), (128,), (256,))
ANCHOR_RATIOS = ((0.5, 1.0, 2.0),) * 5
FPN_OUT_CH    = 256

CLASS_BGR = {
    "Healthy": (34,  197,  94),
    "Sick":    (36,  191, 251),
    "TB":      (68,   68, 239),
}
DET_BOX_COLOURS = {
    "ActiveTuberculosis":            (0,  50, 255),
    "ObsoletePulmonaryTuberculosis": (0, 200, 255),
}
DET_DEFAULT_COL = (0, 140, 255)

FIXED_IMG_HEIGHT = 260   # px — all four panels use this exact height


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG & CSS  (File 1 UI — white uploader, light cards)
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="TB X-Ray Analysis",
    page_icon="🫁",
    layout="wide",
)

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Space+Grotesk:wght@500;700&display=swap');

    header.stAppHeader, #MainMenu, footer {{ visibility: hidden; }}

    html, body, [class*="css"] {{
        font-family: 'IBM Plex Mono', monospace;
        background-color: #080d14;
        color: #c9d1d9;
    }}
    .block-container {{
        padding-top: 1rem !important;
        padding-bottom: 1rem !important;
        max-width: 1440px !important;
    }}

    /* ── Centered title ── */
    .app-title {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        color: #000000 !important;
        letter-spacing: -0.025em;
        margin-bottom: 0;
        line-height: 1.2;
        text-align: center;
    }}
    .app-sub {{
        font-size: 0.80rem;
        color: #000000;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
        text-align: center;
    }}

    /* ── Static top bar for upload + controls ── */
    .sticky-bar {{
        position: sticky;
        top: 0;
        z-index: 999;
        background: #080d14;
        border-bottom: 1px solid #161b22;
        padding: 8px 0 10px 0;
        margin-bottom: 10px;
    }}

    .panel-tag {{
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #000000 !important;
        border-bottom: 2px solid #000000;
        padding-bottom: 5px;
        margin-bottom: 8px;
    }}

    /* ── Panel 04 title override: black text ── */
    .panel-tag-gcam {{
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #000000 !important;
        border-bottom: 2px solid #000000;
        padding-bottom: 5px;
        margin-bottom: 8px;
    }}

    /* ── Analyse button ── */
    .stButton > button {{
        background: #1f6feb !important;
        color: #fff !important;
        border: none !important;
        border-radius: 6px !important;
        padding: 0.4rem 1.6rem !important;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.85rem !important;
        letter-spacing: 0.04em !important;
        margin-top: 6px;
    }}
    .stButton > button:hover {{ background: #388bfd !important; }}

    /* ── File uploader: white background, visible text ── */
    div[data-testid="stFileUploader"] label {{ display: none; }}
    div[data-testid="stFileUploader"] section {{
        border: 1.5px dashed #adb5bd !important;
        border-radius: 8px !important;
        background: #ffffff !important;
        padding: 0.5rem !important;
    }}
    div[data-testid="stFileUploader"] section * {{
        color: #1a1a2e !important;
    }}
    div[data-testid="stFileUploader"] section p,
    div[data-testid="stFileUploader"] section span,
    div[data-testid="stFileUploader"] section small {{
        color: #333333 !important;
    }}
    div[data-testid="stFileUploader"] section button {{
        background: #1f6feb !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 5px !important;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.80rem !important;
    }}
    div[data-testid="stFileUploader"] section button:hover {{
        background: #388bfd !important;
    }}
    div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {{
        background: #f0f4ff !important;
        border: 1px solid #c9d1d9 !important;
        border-radius: 5px !important;
        color: #1a1a2e !important;
    }}
    div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] span,
    div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] p {{
        color: #1a1a2e !important;
    }}

    /* ── Fixed-size image containers ── */
    .fixed-img-wrap {{
        width: 100%;
        height: {FIXED_IMG_HEIGHT}px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: #0d1117;
        border: 1px solid #161b22;
        border-radius: 6px;
        overflow: hidden;
        cursor: pointer;
        position: relative;
        transition: border-color 0.2s ease;
    }}
    .fixed-img-wrap:hover {{
        border-color: #388bfd;
    }}
    .fixed-img-wrap img {{
        max-width: 100%;
        max-height: {FIXED_IMG_HEIGHT}px;
        object-fit: contain;
        display: block;
    }}
    .stImage img {{
        border-radius: 6px;
        border: 1px solid #161b22;
        height: {FIXED_IMG_HEIGHT}px !important;
        max-height: {FIXED_IMG_HEIGHT}px !important;
        object-fit: contain !important;
        width: 100% !important;
    }}

    /* ── Hint badge on image hover ── */
    .fixed-img-wrap::after {{
        content: "⊕ double-click to enlarge";
        position: absolute;
        bottom: 6px;
        left: 50%;
        transform: translateX(-50%);
        background: rgba(0,0,0,0.72);
        color: #8b949e;
        font-size: 0.62rem;
        letter-spacing: 0.06em;
        padding: 3px 10px;
        border-radius: 20px;
        white-space: nowrap;
        opacity: 0;
        transition: opacity 0.2s;
        pointer-events: none;
    }}
    .fixed-img-wrap:hover::after {{
        opacity: 1;
    }}

    hr {{ border-color: #161b22 !important; margin: 6px 0 !important; }}

    .info-label {{ font-size: 0.82rem !important; color: #8b949e; }}
    .info-val   {{ font-size: 0.82rem !important; color: #e6edf3; font-weight: 600; }}
    .clf-big    {{ font-size: 2rem !important; font-weight: 700; letter-spacing: -0.03em; }}
    .badge-txt  {{ font-size: 0.72rem !important; }}
    .bar-label  {{ font-size: 0.80rem !important; }}
    .bar-pct    {{ font-size: 0.80rem !important; }}
</style>

<!-- Lightbox HTML -->
<div id="lightbox-overlay" style="
    display:none;position:fixed;inset:0;background:rgba(0,0,0,0.92);
    z-index:9999;align-items:center;justify-content:center;
    flex-direction:column;gap:18px;">
  <button id="lightbox-close" onclick="closeLightbox()" style="
      position:fixed;top:20px;right:24px;display:flex;align-items:center;gap:6px;
      background:#21262d;border:1px solid #444c56;border-radius:8px;
      color:#e6edf3;font-family:'IBM Plex Mono',monospace;font-size:0.85rem;
      font-weight:600;padding:9px 18px;cursor:pointer;z-index:10000;
      letter-spacing:0.04em;transition:background 0.15s,border-color 0.15s;">✕ &nbsp;Close</button>
  <img id="lightbox-img" src="" alt="enlarged view" style="
      max-width:88vw;max-height:74vh;object-fit:contain;border-radius:8px;
      border:1px solid #30363d;box-shadow:0 0 80px rgba(0,0,0,0.9);"/>
  <div id="lightbox-caption" style="
      color:#c9d1d9;font-family:'IBM Plex Mono',monospace;font-size:0.88rem;
      text-align:center;max-width:640px;line-height:1.6;padding:0 16px;"></div>
</div>
<script>
function openLightbox(src, caption) {{
    document.getElementById('lightbox-img').src = src;
    document.getElementById('lightbox-caption').innerHTML = caption;
    var el = document.getElementById('lightbox-overlay');
    el.style.display = 'flex';
}}
function closeLightbox() {{
    document.getElementById('lightbox-overlay').style.display = 'none';
    document.getElementById('lightbox-img').src = '';
}}
document.getElementById('lightbox-overlay').addEventListener('click', function(e) {{
    if (e.target === this) closeLightbox();
}});
document.addEventListener('keydown', function(e) {{
    if (e.key === 'Escape') closeLightbox();
}});
var btn = document.getElementById('lightbox-close');
if (btn) {{
    btn.addEventListener('mouseover', function() {{
        this.style.background = '#f85149';
        this.style.borderColor = '#f85149';
    }});
    btn.addEventListener('mouseout', function() {{
        this.style.background = '#21262d';
        this.style.borderColor = '#444c56';
    }});
}}
</script>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════

class LungMasker:
    def __init__(self, weights_path: str, strategy: str = "soft"):
        self.strategy = strategy
        self.unet = smp.Unet(
            encoder_name="efficientnet-b2",
            encoder_weights=None,
            in_channels=1, classes=1, activation=None,
        ).to(DEVICE)
        state = torch.load(weights_path, map_location=DEVICE, weights_only=True)
        self.unet.load_state_dict(state, strict=True)
        self.unet.eval()
        for p in self.unet.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, imgs):
        logits = self.unet(imgs)
        probs  = torch.sigmoid(logits)
        if self.strategy == "soft":
            return imgs * probs + (-1.0) * (1.0 - probs)
        elif self.strategy == "hard":
            binary = (probs > 0.5).float()
            return imgs * binary + (-1.0) * (1.0 - binary)
        else:
            binary = (probs > 0.5).squeeze(1)
            return torch.stack([self._crop(imgs[i], binary[i])
                                for i in range(imgs.shape[0])])

    def _crop(self, img, mask):
        H, W = mask.shape
        rows = mask.any(dim=1).nonzero(as_tuple=False)
        cols = mask.any(dim=0).nonzero(as_tuple=False)
        if rows.numel() == 0 or cols.numel() == 0:
            return TF.resize(img, [IMG_SIZE, IMG_SIZE],
                             interpolation=TF.InterpolationMode.BILINEAR,
                             antialias=True)
        r0, r1 = int(rows[0].item()), int(rows[-1].item())
        c0, c1 = int(cols[0].item()), int(cols[-1].item())
        pad_r = max(int((r1 - r0) * 0.05), 4)
        pad_c = max(int((c1 - c0) * 0.05), 4)
        r0, r1 = max(r0-pad_r, 0), min(r1+pad_r, H-1)
        c0, c1 = max(c0-pad_c, 0), min(c1+pad_c, W-1)
        return TF.resize(img[:, r0:r1+1, c0:c1+1], [IMG_SIZE, IMG_SIZE],
                         interpolation=TF.InterpolationMode.BILINEAR,
                         antialias=True)

    def get_mask_prob(self, imgs):
        return torch.sigmoid(self.unet(imgs))


class LungClassifier(nn.Module):
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b2", pretrained=False,
            num_classes=0, global_pool="",
        )
        old = self.backbone.conv_stem
        new = nn.Conv2d(1, old.out_channels,
                        kernel_size=old.kernel_size, stride=old.stride,
                        padding=old.padding, bias=False)
        with torch.no_grad():
            new.weight.data = old.weight.data.mean(dim=1, keepdim=True)
        self.backbone.conv_stem = new
        feat_dim = self.backbone.num_features
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Dropout(p=0.4),
            nn.Linear(feat_dim, 512), nn.GELU(),
            nn.Dropout(p=0.25), nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.head(self.pool(self.backbone.forward_features(x)))


class DenseNetFPN(nn.Module):
    _IN_CHANNELS = {"C1": 128, "C2": 256, "C3": 512, "C4": 1024}

    def __init__(self, weights="densenet121-res224-all",
                 out_channels=FPN_OUT_CH, freeze_bn=True):
        super().__init__()
        densenet = xrv.models.DenseNet(weights=weights)
        feat = densenet.features
        self.stem        = nn.Sequential(feat.conv0, feat.norm0,
                                         feat.relu0, feat.pool0)
        self.denseblock1 = feat.denseblock1
        self.transition1 = feat.transition1
        self.denseblock2 = feat.denseblock2
        self.transition2 = feat.transition2
        self.denseblock3 = feat.denseblock3
        self.transition3 = feat.transition3
        self.denseblock4 = feat.denseblock4
        self.norm5       = feat.norm5
        self.relu5       = nn.ReLU(inplace=True)
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=list(self._IN_CHANNELS.values()),
            out_channels=out_channels,
            extra_blocks=LastLevelMaxPool(),
        )
        self.out_channels = out_channels
        if freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
                    for p in m.parameters():
                        p.requires_grad_(False)

    def forward(self, x):
        x  = self.stem(x)
        x  = self.denseblock1(x)
        c1 = self.transition1(x)
        x  = self.denseblock2(c1)
        c2 = self.transition2(x)
        x  = self.denseblock3(c2)
        c3 = self.transition3(x)
        c4 = self.denseblock4(c3)
        c4 = self.relu5(self.norm5(c4))
        return self.fpn({"C1": c1, "C2": c2, "C3": c3, "C4": c4})


# ══════════════════════════════════════════════════════════════════════════════
#  GRAD-CAM++  — masked to the lung segmentation region
# ══════════════════════════════════════════════════════════════════════════════

from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


class MaskedGradCAMPlusPlus:
    """
    Grad-CAM++ + Lung Mask for LungClassifier (EfficientNet-B2).
    Targets the last EfficientNet block, then zeroes out any activation
    outside the U-Net lung mask so the heatmap stays inside the lungs —
    mirroring the same lung-only masking already used for classification.
    """

    def __init__(self, model: LungClassifier):
        self.model = model
        self.target_layers = [model.backbone.blocks[-1]]
        self.cam = GradCAMPlusPlus(model=model, target_layers=self.target_layers)

    def __call__(self, input_tensor, class_idx, lung_mask_prob=None, smooth_sigma=3.0):
        """
        input_tensor: masked image tensor
        lung_mask_prob: probability mask from the U-Net (torch tensor)
        Returns: (H, W) heatmap in [0, 1]
        """
        targets = [ClassifierOutputTarget(class_idx)]

        # Generate Grad-CAM++
        grayscale_cam = self.cam(input_tensor=input_tensor, targets=targets)[0]

        # Apply lung mask (most important step) — zero out background
        if lung_mask_prob is not None:
            mask = lung_mask_prob.squeeze().cpu().numpy()
            mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
            grayscale_cam = grayscale_cam * mask

        # Smooth & normalize
        grayscale_cam = gaussian_filter(grayscale_cam, sigma=smooth_sigma)
        if grayscale_cam.max() > 0:
            grayscale_cam = grayscale_cam / grayscale_cam.max()

        return grayscale_cam

    def release(self):
        self.cam.activations_and_grads.release()


def _base_gray_bgr(image_pil):
    """Grayscale BGR base at the image's NATIVE aspect ratio (no forced
    square resize) — this must match the coordinate space the detection
    boxes are drawn in, or the heatmap and boxes will appear shifted
    relative to each other even when the underlying models agree."""
    gray = np.array(image_pil.convert("L"))
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def make_gradcam_overlay(image_pil, cam_np, alpha=0.55):
    """INFERNO heatmap blended over the X-ray (blend toggle ON)."""
    base    = _base_gray_bgr(image_pil)
    h, w    = base.shape[:2]
    cam_r   = cv2.resize(cam_np, (w, h), interpolation=cv2.INTER_LINEAR)
    heat_u8  = (cam_r * 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)
    overlay  = cv2.addWeighted(base, 1.0 - alpha, heat_bgr, alpha, 0)
    thresh_val  = float(np.percentile(cam_r, 70))
    thresh_u8   = ((cam_r >= thresh_val).astype(np.uint8) * 255)
    contours, _ = cv2.findContours(thresh_u8, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 255, 255), 1)
    return Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))


def make_gradcam_pure(image_pil, cam_np):
    """TURBO colormap at 75% over the greyscale X-ray (blend toggle OFF)."""
    base    = _base_gray_bgr(image_pil)
    h, w    = base.shape[:2]
    cam_r   = cv2.resize(cam_np, (w, h), interpolation=cv2.INTER_LINEAR)
    heat_u8  = (cam_r * 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
    overlay  = cv2.addWeighted(base, 0.25, heat_bgr, 0.75, 0)
    return Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL LOADERS
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_clf_pipeline():
    errors = []
    if not SMP_OK:  errors.append("segmentation_models_pytorch not installed")
    if not TIMM_OK: errors.append("timm not installed")
    if not Path(UNET_CKPT).exists():  errors.append(f"{UNET_CKPT} not found")
    if not Path(CLF_CKPT).exists():   errors.append(f"{CLF_CKPT} not found")
    if errors:
        return None, None, errors
    masker = LungMasker(UNET_CKPT, strategy=MASKING)
    ckpt   = torch.load(CLF_CKPT, map_location=DEVICE, weights_only=False)
    model  = LungClassifier(num_classes=3).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return masker, model, []


@st.cache_resource
def load_det_model():
    if not XRV_OK:
        return None, None, "torchxrayvision not installed"
    if not Path(DET_CKPT).exists():
        return None, None, f"{DET_CKPT} not found"
    try:
        ckpt       = torch.load(DET_CKPT, map_location=DEVICE, weights_only=False)
        num_cls    = ckpt.get("num_classes", 3)
        state_dict = ckpt["model_state"]
        backbone   = DenseNetFPN(weights="densenet121-res224-all",
                                  out_channels=FPN_OUT_CH, freeze_bn=True)
        anchor_gen = AnchorGenerator(sizes=ANCHOR_SIZES,
                                      aspect_ratios=ANCHOR_RATIOS)
        roi_pool   = torchvision.ops.MultiScaleRoIAlign(
            featmap_names=["C1","C2","C3","C4","pool"],
            output_size=7, sampling_ratio=2)
        det_model  = FasterRCNN(
            backbone=backbone, num_classes=num_cls,
            rpn_anchor_generator=anchor_gen, box_roi_pool=roi_pool,
            rpn_pre_nms_top_n_train=2000, rpn_pre_nms_top_n_test=1000,
            rpn_post_nms_top_n_train=1000, rpn_post_nms_top_n_test=500,
            rpn_nms_thresh=0.7,
            rpn_fg_iou_thresh=0.7, rpn_bg_iou_thresh=0.3,
            rpn_batch_size_per_image=256, rpn_positive_fraction=0.5,
            box_score_thresh=0.05, box_nms_thresh=0.4,
            box_detections_per_img=100,
            box_fg_iou_thresh=0.5, box_bg_iou_thresh=0.4,
            box_batch_size_per_image=512, box_positive_fraction=0.25,
            image_mean=[0.0], image_std=[1.0],
            min_size=448, max_size=512,
        )
        det_model.load_state_dict(state_dict, strict=False)
        det_model.to(DEVICE).eval()
        label_map = ckpt.get("label_to_name", {
            1: "ActiveTuberculosis",
            2: "ObsoletePulmonaryTuberculosis",
        })
        return det_model, label_map, None
    except Exception as e:
        return None, None, str(e)


# ══════════════════════════════════════════════════════════════════════════════
#  PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════
def preprocess_for_clf(image_pil):
    arr   = np.array(image_pil.convert("L"))
    arr   = cv2.equalizeHist(arr)
    arr_r = cv2.resize(arr, (IMG_SIZE, IMG_SIZE))
    norm  = arr_r.astype(np.float32) / 255.0 * 2.0 - 1.0
    return arr_r, torch.from_numpy(norm).unsqueeze(0).unsqueeze(0).float().to(DEVICE)


def preprocess_for_det(image_pil):
    arr  = np.array(image_pil.convert("L")).astype(np.float32)
    norm = (arr / 255.0 * 2.0 - 1.0) * 1024.0
    return torch.from_numpy(norm).unsqueeze(0).float().to(DEVICE)


# ══════════════════════════════════════════════════════════════════════════════
#  VISUALISATION HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def make_seg_overlay(image_pil, mask_prob_np, alpha=0.45):
    gray      = np.array(image_pil.convert("L"))
    base      = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    h, w      = base.shape[:2]
    mask_r    = cv2.resize(mask_prob_np, (w, h), interpolation=cv2.INTER_LINEAR)
    heat      = (mask_r * 255).astype(np.uint8)
    coloured  = cv2.applyColorMap(heat, cv2.COLORMAP_OCEAN)
    mask_bool = mask_r > 0.3
    overlay   = base.copy()
    overlay[mask_bool] = cv2.addWeighted(base, 1-alpha,
                                          coloured, alpha, 0)[mask_bool]
    contour_mask = ((mask_r > 0.5).astype(np.uint8) * 255)
    contours, _  = cv2.findContours(contour_mask, cv2.RETR_EXTERNAL,
                                     cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 210, 160), 1)
    return Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))


def make_clf_annotated(image_pil, cls_name, confidence):
    img  = cv2.resize(cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR),
                      (420, 420))
    col  = CLASS_BGR.get(cls_name, (200, 200, 200))
    bar  = img.copy()
    cv2.rectangle(bar, (0, 0), (420, 52), (12, 12, 12), -1)
    cv2.addWeighted(bar, 0.6, img, 0.4, 0, img)
    cv2.putText(img, cls_name,         (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, col, 2, cv2.LINE_AA)
    cv2.putText(img, f"{confidence:.1f}%", (12, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68, (180, 180, 180), 1, cv2.LINE_AA)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def make_det_annotated(image_pil, boxes, labels, scores, label_map):
    img    = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
    H, W   = img.shape[:2]
    count  = 0
    for box, lbl, sc in zip(boxes, labels, scores):
        if sc < DET_CONF_THRESH:
            continue
        count   += 1
        cls_name = label_map.get(int(lbl), f"cls{lbl}")
        col      = DET_BOX_COLOURS.get(cls_name, DET_DEFAULT_COL)
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        short = (cls_name.replace("Pulmonary","Pulm.")
                          .replace("Tuberculosis","TB")
                          .replace("Active","Active ")
                          .replace("Obsolete","Obsolete "))
        txt = f"{short}  {sc*100:.0f}%"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ty = max(y1-4, th+6)
        cv2.rectangle(img, (x1, ty-th-4), (x1+tw+6, ty+2), col, -1)
        cv2.putText(img, txt, (x1+3, ty-2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255,255,255), 1, cv2.LINE_AA)
    cv2.putText(img,
                f"{count} lesion{'s' if count!=1 else ''} detected"
                f"  (conf >= {DET_CONF_THRESH:.0%})",
                (10, H-10), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (130,130,130), 1, cv2.LINE_AA)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), count


def pil_to_b64(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


DISPLAY_MAX_DIM = 900  # px — panels are CSS-capped to ~260px tall and the lightbox
                        # tops out around 88vw/74vh, so encoding anything beyond this
                        # just burns CPU on PNG encoding and bloats the page payload
                        # with no visible gain (chest X-rays are often 2000px+).


def _downscale_for_display(img: Image.Image, max_dim: int = DISPLAY_MAX_DIM) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_dim:
        return img
    scale = max_dim / max(w, h)
    return img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)


def clickable_image_html(pil_img: Image.Image, panel_id: str,
                          caption: str, height: int = FIXED_IMG_HEIGHT) -> str:
    src = pil_to_b64(_downscale_for_display(pil_img))
    safe_caption = caption.replace('"', '&quot;').replace('\n', '<br>')
    return f"""
    <div class="fixed-img-wrap" id="{panel_id}"
         ondblclick="openLightbox('{src}', '{safe_caption}')"
         title="Double-click to enlarge">
      <img src="{src}" alt="{panel_id}"/>
    </div>
    """


def classify_boxes_by_side(boxes, labels, scores, img_w, label_map):
    mid   = img_w / 2
    left  = []
    right = []
    for box, lbl, sc in zip(boxes, labels, scores):
        if sc < DET_CONF_THRESH:
            continue
        cx    = (box[0] + box[2]) / 2
        name  = label_map.get(int(lbl), f"cls{lbl}")
        short = (name.replace("Pulmonary", "Pulm.")
                     .replace("Tuberculosis", "TB")
                     .replace("Active", "Active ")
                     .replace("Obsolete", "Obsolete "))
        entry = (short, float(sc), box)
        if cx < mid:
            left.append(entry)
        else:
            right.append(entry)
    return left, right


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════
for key, default in [
    ("pred_ready",     False),
    ("overlay_toggle", False),
    ("gcam_blend",     False),
    ("results",        {}),
    ("active_file",    None),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ══════════════════════════════════════════════════════════════════════════════
#  HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="app-title">🫁 TB Chest X-Ray Analysis</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="app-sub">Classification · Lung Segmentation · Lesion Detection · Grad-CAM</div>',
    unsafe_allow_html=True)

masker, clf_model, clf_errors = load_clf_pipeline()
det_model, det_label_map, det_error = load_det_model()

if clf_errors:
    for e in clf_errors:
        st.error(f"Classification pipeline: {e}")


# ══════════════════════════════════════════════════════════════════════════════
#  STICKY TOP BAR  — upload + toggles + analyse button
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="sticky-bar">', unsafe_allow_html=True)

ub_col, tog1, tog2, btn_col = st.columns([3, 1, 1, 1])

with ub_col:
    uploaded_files = st.file_uploader(
        "Upload chest X-rays",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

with tog1:
    st.toggle("🫁 Lung Overlay",
              help="Toggle lung segmentation mask",
              key="overlay_toggle")
with tog2:
    st.toggle("🔥 Grad-CAM Blend",
              help="INFERNO blend (on) vs TURBO high-contrast (off)",
              key="gcam_blend")
with btn_col:
    analyse_btn = st.button("⟶  Analyse", type="primary")

st.markdown('</div>', unsafe_allow_html=True)

# ── nothing uploaded ──────────────────────────────────────────────────────────
if not uploaded_files:
    st.session_state["pred_ready"]  = False
    st.session_state["results"]     = {}
    st.session_state["active_file"] = None
    st.markdown(
        '<p style="color:#484f58;font-size:0.80rem;margin-top:14px;text-align:center;">'
        'Upload one or more chest X-ray images (.jpg / .png) to begin analysis.</p>',
        unsafe_allow_html=True)
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
#  MULTI-IMAGE THUMBNAIL SELECTOR
#  Thumbnails are clickable images. A visually-hidden st.radio handles the
#  actual Streamlit state + rerun — JS clicks the right hidden radio input.
# ══════════════════════════════════════════════════════════════════════════════
file_names = [f.name for f in uploaded_files]

if st.session_state["active_file"] not in file_names:
    st.session_state["active_file"] = file_names[0]

if len(uploaded_files) > 1:
    st.markdown(
        '<div style="font-size:0.72rem;color:#484f58;letter-spacing:0.1em;'
        'text-transform:uppercase;margin-bottom:4px;">Select Image</div>',
        unsafe_allow_html=True)

    # ── Hidden radio — Streamlit owns the state & triggers rerun ─────────────
    st.markdown("""
    <style>
      /* Visually hide the radio widget completely while keeping it in the
         DOM and clickable, so the JS-driven thumbnail clicks still work. */
      div[data-testid="stRadio"] {
        position: absolute !important;
        width: 1px !important;
        height: 1px !important;
        padding: 0 !important;
        margin: 0 !important;
        overflow: hidden !important;
        clip: rect(0, 0, 0, 0) !important;
        white-space: nowrap !important;
        border: 0 !important;
      }
    </style>
    """, unsafe_allow_html=True)

    selected = st.radio(
        "img-selector",
        options=file_names,
        index=file_names.index(st.session_state["active_file"]),
        horizontal=True,
        label_visibility="collapsed",
        key="image_radio",
    )
    # Sync session state from radio (handles keyboard / accessibility too)
    if selected != st.session_state["active_file"]:
        st.session_state["active_file"] = selected
        st.rerun()

    # ── Visible thumbnail strip ───────────────────────────────────────────────
    @st.cache_data(show_spinner=False)
    def _cached_thumb_b64(file_bytes: bytes, max_dim: int = 240) -> str:
        """Decode + downscale + base64-encode a thumbnail once; cached by file
        bytes so flipping a toggle or switching images doesn't redo this for
        every uploaded file on every rerun."""
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        img.thumbnail((max_dim, max_dim), Image.BILINEAR)
        return pil_to_b64(img)

    thumb_items = []
    for idx, uf in enumerate(uploaded_files):
        is_active  = (uf.name == st.session_state["active_file"])
        border_col = "#388bfd" if is_active else "#30363d"
        label_col  = "#e6edf3" if is_active else "#8b949e"
        b64        = _cached_thumb_b64(uf.getvalue())
        display_name = uf.name if len(uf.name) <= 14 else uf.name[:13] + "…"
        thumb_items.append(f"""
          <div class="thumb-item"
               onclick="selectThumb({idx})"
               title="{uf.name}">
            <div class="thumb-img-wrap" id="twrap-{idx}"
                 style="border-color:{border_col};
                        {'box-shadow:0 0 0 3px rgba(56,139,253,0.25);' if is_active else ''}">
              <img src="{b64}" alt="{display_name}"/>
            </div>
            <div class="thumb-label" style="color:{label_col};">{display_name}</div>
          </div>
        """)

    thumb_html = f"""
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; }}
      body {{ background: transparent; font-family: 'IBM Plex Mono', monospace; }}
      .thumb-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        align-items: flex-start;
        padding: 2px 0;
      }}
      .thumb-item {{
        cursor: pointer;
        text-align: center;
        min-width: 110px;
        max-width: 150px;
        flex-shrink: 0;
        user-select: none;
      }}
      .thumb-img-wrap {{
        border: 2px solid #30363d;
        border-radius: 8px;
        overflow: hidden;
        height: 120px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: #0d1117;
        transition: border-color 0.15s, box-shadow 0.15s, transform 0.1s;
      }}
      .thumb-item:hover .thumb-img-wrap {{
        border-color: #388bfd;
        transform: translateY(-1px);
      }}
      .thumb-img-wrap img {{
        max-width: 100%;
        max-height: 120px;
        object-fit: contain;
        display: block;
        pointer-events: none;
      }}
      .thumb-label {{
        font-size: 0.68rem;
        margin-top: 4px;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        max-width: 150px;
      }}
    </style>
    <div class="thumb-row">
      {''.join(thumb_items)}
    </div>
    <script>
      function selectThumb(idx) {{
        // Find the hidden radio inputs rendered by Streamlit in the parent doc
        var radios = window.parent.document.querySelectorAll(
          'div[data-testid="stRadio"] input[type="radio"]'
        );
        if (radios && radios[idx]) {{
          // Simulate a real user click so React/Streamlit picks it up
          radios[idx].click();
        }}
      }}
    </script>
    """
    components.html(thumb_html, height=170, scrolling=False)


# ── resolve active upload ─────────────────────────────────────────────────────
active_upload = next(f for f in uploaded_files
                     if f.name == st.session_state["active_file"])
image_pil = Image.open(active_upload).convert("RGB")
fname     = active_upload.name


# ══════════════════════════════════════════════════════════════════════════════
#  INFERENCE
# ══════════════════════════════════════════════════════════════════════════════
if analyse_btn:
    if masker is None or clf_model is None:
        st.error("Classification pipeline failed to load.")
        st.stop()

    for uf in uploaded_files:
        img = Image.open(uf).convert("RGB")

        with st.spinner(f"Analysing {uf.name} …"):
            _, clf_tensor = preprocess_for_clf(img)
            with torch.no_grad():
                mask_prob     = masker.get_mask_prob(clf_tensor)
                mask_np       = mask_prob.squeeze().cpu().numpy()
                masked_tensor = masker(clf_tensor)

            logits = clf_model(masked_tensor)
            probs  = torch.softmax(logits[0], dim=0)
            pred_i = int(torch.argmax(probs).item())
            conf   = probs[pred_i].item() * 100

        predicted_class = CLF_CLASSES[pred_i]
        p_vals          = [probs[i].item() * 100 for i in range(3)]

        # ── GradCAM: only computed for TB predictions ──────────────────────────
        gcam_np = None
        if predicted_class == "TB":
            try:
                gcam    = MaskedGradCAMPlusPlus(clf_model)
                gcam_np = gcam(masked_tensor.detach(), class_idx=pred_i,
                               lung_mask_prob=mask_prob)
                gcam.release()
            except Exception:
                pass

        det_boxes = det_labels = det_scores = None
        if predicted_class == "TB" and det_model is not None:
            det_tensor = preprocess_for_det(img)
            with torch.no_grad():
                outputs = det_model([det_tensor])
            out        = outputs[0]
            det_boxes  = out["boxes"].cpu().numpy()
            det_labels = out["labels"].cpu().numpy()
            det_scores = out["scores"].cpu().numpy()

        st.session_state["results"][uf.name] = {
            "image_pil":       img,
            "mask_np":         mask_np,
            "gcam_np":         gcam_np,
            "predicted_class": predicted_class,
            "conf":            conf,
            "p_vals":          p_vals,
            "det_boxes":       det_boxes,
            "det_labels":      det_labels,
            "det_scores":      det_scores,
        }

    st.session_state["pred_ready"] = True


# ══════════════════════════════════════════════════════════════════════════════
#  FOUR-PANEL DISPLAY
# ══════════════════════════════════════════════════════════════════════════════
res = st.session_state["results"].get(fname)

col1, col2, col3, col4 = st.columns(4, gap="small")

# ── col1: raw input ───────────────────────────────────────────────────────────
with col1:
    st.markdown('<div class="panel-tag">01 · Input Image</div>',
                unsafe_allow_html=True)
    st.markdown(
        clickable_image_html(image_pil, "panel-input", f"Input Image — {fname}"),
        unsafe_allow_html=True,
    )

# ── col2: segmentation + classification card ──────────────────────────────────
with col2:
    st.markdown('<div class="panel-tag">02 · Lung Segmentation</div>',
                unsafe_allow_html=True)

    if res:
        predicted_class = res["predicted_class"]
        conf            = res["conf"]
        p_vals          = res["p_vals"]
        mask_np         = res["mask_np"]

        seg_img = (make_seg_overlay(image_pil, mask_np)
                   if st.session_state["overlay_toggle"]
                   else make_clf_annotated(image_pil, predicted_class, conf))
        st.markdown(
            clickable_image_html(
                seg_img, "panel-seg",
                f"Lung Segmentation — {predicted_class} ({conf:.1f}%)",
            ),
            unsafe_allow_html=True,
        )

        label_css  = f"cls-{predicted_class.lower()}"
        badge_cls  = "badge-h" if conf >= 80 else "badge-m" if conf >= 60 else "badge-l"
        badge_txt  = "High"    if conf >= 80 else "Moderate" if conf >= 60 else "Low"
        bar_cols   = {"Healthy": "#1a7f37", "Sick": "#b35900", "TB": "#cf222e"}

        bar_rows = "".join(
            f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;">'
            f'<div style="width:64px;color:#57606a;font-size:0.82rem;">{n}</div>'
            f'<div style="flex:1;background:#eaeef2;border-radius:3px;height:9px;">'
            f'<div style="width:{pv:.1f}%;background:{bar_cols[n]};height:9px;border-radius:3px;"></div>'
            f'</div>'
            f'<div style="width:48px;text-align:right;color:#57606a;font-size:0.80rem;">{pv:.1f}%</div>'
            f'</div>'
            for n, pv in zip(CLF_CLASSES, p_vals)
        )
        components.html(f"""
        <style>
          body{{margin:0;padding:0;background:transparent;}}
          .rc{{background:#ffffff;border:1px solid #d0d7de;border-radius:8px;
               padding:14px 16px;font-family:'IBM Plex Mono',monospace;}}
          .rt{{font-size:0.72rem;font-weight:700;letter-spacing:0.12em;
               text-transform:uppercase;color:#000000;margin-bottom:10px;}}
          .cls-healthy{{color:#1a7f37;}}.cls-sick{{color:#b35900;}}.cls-tb{{color:#cf222e;}}
          .cb{{font-family:sans-serif;font-size:2rem;font-weight:700;letter-spacing:-0.03em;}}
          .bg{{display:inline-block;font-size:0.72rem;padding:2px 9px;border-radius:20px;
               margin-left:8px;vertical-align:middle;}}
          .badge-h{{background:#dafbe1;color:#1a7f37;}}
          .badge-m{{background:#fff8c5;color:#7d4e00;}}
          .badge-l{{background:#ffebe9;color:#cf222e;}}
          hr{{border:none;border-top:1px solid #d0d7de;margin:10px 0;}}
        </style>
        <div class="rc">
          <div class="rt">Classification Result</div>
          <div><span class="cb {label_css}">{predicted_class}</span>
               <span class="bg {badge_cls}">{badge_txt} &middot; {conf:.1f}%</span></div>
          <hr>{bar_rows}
        </div>
        """, height=220, scrolling=False)
    else:
        st.markdown(
            clickable_image_html(image_pil, "panel-seg-pre",
                                 "Run Analyse to see segmentation"),
            unsafe_allow_html=True,
        )

# ── col3: detection ───────────────────────────────────────────────────────────
with col3:
    st.markdown('<div class="panel-tag">03 · TB Lesion Detection</div>',
                unsafe_allow_html=True)

    if not res:
        st.markdown(
            clickable_image_html(image_pil, "panel-det-pre",
                                 "Run Analyse to see detection"),
            unsafe_allow_html=True,
        )
    elif res["predicted_class"] != "TB":
        predicted_class = res["predicted_class"]
        conf            = res["conf"]
        grey_pil = Image.fromarray(
            cv2.cvtColor(np.array(image_pil.convert("L").resize((420, 420))),
                         cv2.COLOR_GRAY2RGB))
        st.markdown(
            clickable_image_html(grey_pil, "panel-det-skip",
                                 f"{predicted_class} — detection skipped"),
            unsafe_allow_html=True,
        )
        icon = "✅" if predicted_class == "Healthy" else "⚠️"
        components.html(f"""
        <style>body{{margin:0;background:transparent;}}
        .c{{background:#ffffff;border:1px solid #d0d7de;border-radius:8px;
             padding:18px;text-align:center;font-family:monospace;}}</style>
        <div class="c">
          <div style="font-size:1.8rem;margin-bottom:6px;">{icon}</div>
          <div style="font-family:sans-serif;font-size:1.3rem;font-weight:700;
                      color:{'#1a7f37' if predicted_class=='Healthy' else '#b35900'};">
            {predicted_class}</div>
          <div style="color:#57606a;font-size:0.82rem;margin-top:8px;line-height:1.6;">
            {predicted_class} ({conf:.1f}%) — lesion detection skipped.</div>
        </div>
        """, height=170, scrolling=False)

    elif det_model is None:
        st.markdown(
            clickable_image_html(image_pil, "panel-det-na",
                                 "Detection model unavailable"),
            unsafe_allow_html=True,
        )
        components.html(f"""
        <style>body{{margin:0;background:transparent;}}
        .c{{background:#ffffff;border:1px solid #d0d7de;border-radius:8px;
             padding:14px 16px;font-family:monospace;}}</style>
        <div class="c">
          <div style="color:#cf222e;font-size:0.80rem;font-weight:700;
                      text-transform:uppercase;margin-bottom:8px;">Detection Unavailable</div>
          <div style="color:#57606a;font-size:0.80rem;">{det_error}</div>
        </div>
        """, height=110, scrolling=False)

    else:
        boxes  = res["det_boxes"]
        labels = res["det_labels"]
        scores = res["det_scores"]
        conf   = res["conf"]

        if boxes is not None:
            det_img, n_det = make_det_annotated(
                image_pil, boxes, labels, scores, det_label_map)

            img_w = image_pil.width
            left_items, right_items = classify_boxes_by_side(
                boxes, labels, scores, img_w, det_label_map)

            def side_summary(items, side_name):
                if not items:
                    return f"{side_name}: No lesions detected"
                lines = [f"{side_name}: {len(items)} lesion(s)"]
                for name, sc, _ in items:
                    lines.append(f"  • {name} {sc*100:.0f}%")
                return "\\n".join(lines)

            caption = (f"TB Detection — {n_det} lesion(s) above {DET_CONF_THRESH:.0%}\\n"
                       f"{side_summary(left_items, 'Right Lung (viewer left)')}\\n"
                       f"{side_summary(right_items, 'Left Lung (viewer right)')}")

            st.markdown(
                clickable_image_html(det_img, "panel-det", caption),
                unsafe_allow_html=True,
            )

            if n_det == 0:
                components.html(f"""
                <style>body{{margin:0;background:transparent;}}
                .c{{background:#ffffff;border:1px solid #d0d7de;border-radius:8px;
                     padding:14px 16px;font-family:monospace;}}</style>
                <div class="c">
                  <div style="color:#b35900;font-size:0.80rem;font-weight:700;
                              text-transform:uppercase;margin-bottom:8px;">
                    No Lesions Above Threshold</div>
                  <div style="color:#57606a;font-size:0.80rem;line-height:1.6;">
                    TB flagged ({conf:.1f}%) but no boxes >= {DET_CONF_THRESH:.0%}.</div>
                </div>
                """, height=110, scrolling=False)
            else:
                det_rows = "".join(
                    f'<div style="display:flex;justify-content:space-between;align-items:center;'
                    f'padding:8px 0;border-bottom:1px solid #d0d7de;font-size:0.80rem;">'
                    f'<span style="color:#24292f;">'
                    f'{det_label_map.get(int(lbl),"?").replace("Pulmonary","Pulm.").replace("Tuberculosis","TB")}'
                    f'</span>'
                    f'<span style="color:#57606a;font-size:0.74rem;">'
                    f'{int(box[2]-box[0])}&times;{int(box[3]-box[1])}px</span>'
                    f'<span style="color:#cf222e;font-weight:700;font-size:0.80rem;">{sc*100:.1f}%</span>'
                    f'</div>'
                    for box, lbl, sc in zip(boxes, labels, scores)
                    if sc >= DET_CONF_THRESH
                )
                left_html = "".join(
                    f'<div style="font-size:0.78rem;color:#57606a;padding:3px 0;">'
                    f'<span style="color:#0969da;">▸</span> {name} &nbsp;'
                    f'<span style="color:#cf222e;font-weight:600;">{sc*100:.0f}%</span></div>'
                    for name, sc, _ in left_items
                ) or '<div style="font-size:0.78rem;color:#57606a;">No lesions</div>'

                right_html = "".join(
                    f'<div style="font-size:0.78rem;color:#57606a;padding:3px 0;">'
                    f'<span style="color:#b35900;">▸</span> {name} &nbsp;'
                    f'<span style="color:#cf222e;font-weight:600;">{sc*100:.0f}%</span></div>'
                    for name, sc, _ in right_items
                ) or '<div style="font-size:0.78rem;color:#57606a;">No lesions</div>'

                components.html(f"""
                <style>body{{margin:0;background:transparent;}}
                .c{{background:#ffffff;border:1px solid #d0d7de;border-radius:8px;
                     padding:14px 16px;font-family:'IBM Plex Mono',monospace;}}
                .side-head{{font-size:0.72rem;font-weight:600;letter-spacing:0.10em;
                            text-transform:uppercase;margin-bottom:4px;}}
                .lung-l{{color:#0969da;}}.lung-r{{color:#b35900;}}
                </style>
                <div class="c">
                  <div style="font-size:0.72rem;font-weight:600;letter-spacing:0.12em;
                              text-transform:uppercase;color:#57606a;margin-bottom:8px;">
                    {n_det} Lesion Region{'s' if n_det!=1 else ''} Detected</div>
                  <div style="margin-bottom:10px;">
                    <span style="font-family:sans-serif;font-size:1.6rem;font-weight:700;
                                 color:#cf222e;">TB</span>
                    <span style="display:inline-block;background:#ffebe9;color:#cf222e;
                                 font-size:0.72rem;padding:2px 9px;border-radius:20px;
                                 margin-left:8px;">Conf &ge; {DET_CONF_THRESH:.0%}</span>
                  </div>
                  <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;
                               border-top:1px solid #d0d7de;padding-top:10px;margin-bottom:8px;">
                    <div>
                      <div class="side-head lung-l">◀ Right Lung</div>
                      {left_html}
                    </div>
                    <div>
                      <div class="side-head lung-r">Left Lung ▶</div>
                      {right_html}
                    </div>
                  </div>
                  <div style="border-top:1px solid #d0d7de;">{det_rows}</div>
                  <div style="color:#57606a;font-size:0.72rem;margin-top:10px;line-height:1.6;">
                    DenseNet-121 FPN Faster R&#8209;CNN &nbsp;&middot;&nbsp;
                    NMS 0.40 &nbsp;&middot;&nbsp; Score &ge; {DET_CONF_THRESH:.0%}
                  </div>
                </div>
                """, height=200 + n_det * 38, scrolling=False)
        else:
            st.markdown(
                clickable_image_html(image_pil, "panel-det-wait",
                                     "Detection pending"),
                unsafe_allow_html=True,
            )

# ── col4: Grad-CAM Analysis — only shown for TB ───────────────────────────────
with col4:
    st.markdown('<div class="panel-tag-gcam">04 · Grad-CAM Analysis</div>',
                unsafe_allow_html=True)

    # ── Pre-analysis or no result yet ────────────────────────────────────────
    if not res:
        grey_pil = Image.fromarray(
            cv2.cvtColor(
                cv2.resize(np.array(image_pil.convert("L")),
                           (IMG_SIZE, IMG_SIZE)),
                cv2.COLOR_GRAY2RGB))
        st.markdown(
            clickable_image_html(grey_pil, "panel-gcam-na",
                                 "Grad-CAM not available"),
            unsafe_allow_html=True,
        )
        components.html("""
        <style>body{margin:0;background:transparent;}
        .c{background:#ffffff;border:1px solid #d0d7de;border-radius:8px;
           padding:14px 16px;font-family:monospace;}</style>
        <div class="c">
          <div style="color:#57606a;font-size:0.80rem;line-height:1.6;">
            Grad-CAM unavailable — run Analyse first.</div>
        </div>
        """, height=80, scrolling=False)

    # ── Healthy or Sick: Grad-CAM not applicable ──────────────────────────────
    elif res["predicted_class"] in ("Healthy", "Sick"):
        predicted_class = res["predicted_class"]
        conf            = res["conf"]
        is_healthy      = predicted_class == "Healthy"
        icon            = "✅" if is_healthy else "⚠️"
        accent_col      = "#1a7f37" if is_healthy else "#b35900"
        bg_col          = "#dafbe1" if is_healthy else "#fff8c5"

        # Show a greyscale version of the image as a placeholder
        grey_pil = Image.fromarray(
            cv2.cvtColor(
                cv2.resize(np.array(image_pil.convert("L")),
                           (IMG_SIZE, IMG_SIZE)),
                cv2.COLOR_GRAY2RGB))
        st.markdown(
            clickable_image_html(grey_pil, "panel-gcam-skip",
                                 f"Grad-CAM — not applicable for {predicted_class}"),
            unsafe_allow_html=True,
        )
        components.html(f"""
        <style>
          body{{margin:0;background:transparent;}}
          .c{{background:#ffffff;border:1px solid #d0d7de;border-radius:8px;
               padding:16px;text-align:center;font-family:'IBM Plex Mono',monospace;}}
        </style>
        <div class="c">
          <div style="font-size:1.6rem;margin-bottom:6px;">{icon}</div>
          <div style="font-family:sans-serif;font-size:1.2rem;font-weight:700;
                      color:{accent_col};margin-bottom:6px;">{predicted_class}</div>
          <div style="display:inline-block;background:{bg_col};color:{accent_col};
                      font-size:0.72rem;padding:2px 10px;border-radius:20px;
                      margin-bottom:10px;">{conf:.1f}% confidence</div>
          <div style="color:#57606a;font-size:0.78rem;line-height:1.6;">
            Grad-CAM is only generated for <strong>TB</strong> predictions.<br>
            No activation map needed for this result.
          </div>
        </div>
        """, height=190, scrolling=False)

    # ── TB but GradCAM computation failed ────────────────────────────────────
    elif res["gcam_np"] is None:
        grey_pil = Image.fromarray(
            cv2.cvtColor(
                cv2.resize(np.array(image_pil.convert("L")),
                           (IMG_SIZE, IMG_SIZE)),
                cv2.COLOR_GRAY2RGB))
        st.markdown(
            clickable_image_html(grey_pil, "panel-gcam-err",
                                 "Grad-CAM computation failed"),
            unsafe_allow_html=True,
        )
        components.html("""
        <style>body{margin:0;background:transparent;}
        .c{background:#ffffff;border:1px solid #d0d7de;border-radius:8px;
           padding:14px 16px;font-family:monospace;}</style>
        <div class="c">
          <div style="color:#cf222e;font-size:0.80rem;font-weight:700;
                      text-transform:uppercase;margin-bottom:6px;">Grad-CAM Error</div>
          <div style="color:#57606a;font-size:0.78rem;line-height:1.6;">
            TB detected but Grad-CAM computation failed.</div>
        </div>
        """, height=100, scrolling=False)

    # ── TB with valid GradCAM ─────────────────────────────────────────────────
    else:
        gcam_np         = res["gcam_np"]
        predicted_class = res["predicted_class"]
        conf            = res["conf"]

        gcam_disp = (make_gradcam_overlay(image_pil, gcam_np, alpha=0.55)
                     if st.session_state["gcam_blend"]
                     else make_gradcam_pure(image_pil, gcam_np))

        cmap_name = "INFERNO" if st.session_state["gcam_blend"] else "TURBO"
        caption   = f"Grad-CAM Analysis ({cmap_name}) — {predicted_class} ({conf:.1f}%)"
        st.markdown(
            clickable_image_html(gcam_disp, "panel-gcam", caption),
            unsafe_allow_html=True,
        )

        peak_rc    = np.unravel_index(gcam_np.argmax(), gcam_np.shape)
        peak_y_pct = int(peak_rc[0] / IMG_SIZE * 100)
        peak_x_pct = int(peak_rc[1] / IMG_SIZE * 100)
        hot_frac   = float((gcam_np >= 0.5).mean()) * 100
        gcam_mean  = float(gcam_np.mean())

        grad_css = (
            "linear-gradient(to right,#000004,#3b0f70,#8c2981,#de4968,#fe9f6d,#fcfdbf)"
            if st.session_state["gcam_blend"] else
            "linear-gradient(to right,#30123b,#4257c9,#1cada2,#49fb25,#f9c62a,#f0030e)"
        )
        label_css = f"cls-{predicted_class.lower()}"
        components.html(f"""
        <style>
          body{{margin:0;padding:0;background:transparent;}}
          .c{{background:#ffffff;border:1px solid #d0d7de;border-radius:8px;
               padding:14px 16px;font-family:'IBM Plex Mono',monospace;}}
          .ct{{font-size:0.72rem;font-weight:600;letter-spacing:0.12em;
               text-transform:uppercase;color:#57606a;margin-bottom:10px;}}
          .row{{display:flex;justify-content:space-between;align-items:center;
                padding:6px 0;border-bottom:1px solid #d0d7de;font-size:0.80rem;}}
          .row:last-child{{border-bottom:none;}}
          .lbl{{color:#57606a;}} .val{{color:#24292f;font-weight:600;}}
          .cls-healthy{{color:#1a7f37;}}.cls-sick{{color:#b35900;}}.cls-tb{{color:#cf222e;}}
          .gbar{{width:100%;height:8px;border-radius:3px;margin:10px 0 2px;
                 background:{grad_css};}}
          .leg{{display:flex;justify-content:space-between;font-size:0.72rem;color:#57606a;}}
        </style>
        <div class="c">
          <div class="ct">Grad-CAM · {cmap_name} · <span class="{label_css}">{predicted_class}</span></div>
          <div class="row">
            <span class="lbl">Target class</span>
            <span class="val {label_css}">{predicted_class} ({conf:.1f}%)</span>
          </div>
          <div class="row">
            <span class="lbl">Peak location</span>
            <span class="val">x={peak_x_pct}% y={peak_y_pct}%</span>
          </div>
          <div class="row">
            <span class="lbl">Mean activation</span>
            <span class="val">{gcam_mean:.3f}</span>
          </div>
          <div class="row">
            <span class="lbl">Hot region (&ge;0.5)</span>
            <span class="val">{hot_frac:.1f}% of image</span>
          </div>
          <div class="row">
            <span class="lbl">Method</span>
            <span class="val">Grad-CAM++ (block &minus;1)</span>
          </div>
          <div class="row">
            <span class="lbl">Lung masked</span>
            <span class="val">Yes &mdash; zeroed outside mask</span>
          </div>
          <div class="row">
            <span class="lbl">Smoothing</span>
            <span class="val">Gaussian filter</span>
          </div>
          <div class="gbar"></div>
          <div class="leg"><span>Low activation</span><span>High activation</span></div>
        </div>
        """, height=300, scrolling=False)