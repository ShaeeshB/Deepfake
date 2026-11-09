"""CLIP ViT-L/14 frame embedder, identical preprocessing to scripts/extract_features.py."""
import numpy as np
import torch

_state = {}


def embed(frames: np.ndarray, device: str = "cuda") -> np.ndarray:
    if "m" not in _state:
        import open_clip
        m, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
        _state["m"] = m.half().to(device).eval()
        _state["mean"] = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        _state["std"] = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)
    x = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float() / 255
    x = torch.nn.functional.interpolate(x, size=224, mode="bicubic", antialias=True, align_corners=False)
    with torch.no_grad():
        e = _state["m"].encode_image(((x - _state["mean"]) / _state["std"]).half()).float().cpu().numpy()
    return (e / (np.linalg.norm(e, axis=-1, keepdims=True) + 1e-8)).astype(np.float32)


def embed_dino(frames: np.ndarray, device: str = "cuda") -> np.ndarray:
    """DINOv2-B/14 CLS embeddings, identical preprocessing to scripts/extract_features2.py."""
    if "d" not in _state:
        import timm
        _state["d"] = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).half().to(device).eval()
        _state["dm"] = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        _state["ds"] = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    x = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float() / 255
    x = torch.nn.functional.interpolate(x, size=224, mode="bicubic", antialias=True, align_corners=False)
    with torch.no_grad():
        e = _state["d"](((x - _state["dm"]) / _state["ds"]).half()).float().cpu().numpy()
    return (e / (np.linalg.norm(e, axis=-1, keepdims=True) + 1e-8)).astype(np.float32)


ML_LAYERS = [7, 11, 15, 19, 23]


def embed_clip_ml(frames: np.ndarray, device: str = "cuda"):
    """One CLIP ViT-L/14 forward pass -> (final L2-normalised embedding (n,768), multi-layer CLS features (n,5120)); identical
    preprocessing to scripts/extract_features.py and scripts/extract_ml.py."""
    embed(frames[:1], device)                                   # make sure the model is loaded
    m = _state["m"]
    if "hooks" not in _state:
        _state["grab"] = {}
        for L in ML_LAYERS:
            m.visual.transformer.resblocks[L].register_forward_hook(lambda mod, i, o, L=L: _state["grab"].__setitem__(L, o))
        _state["hooks"] = True
    x = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float() / 255
    x = torch.nn.functional.interpolate(x, size=224, mode="bicubic", antialias=True, align_corners=False)
    with torch.no_grad():
        e = m.encode_image(((x - _state["mean"]) / _state["std"]).half()).float().cpu().numpy()
        cls = [_state["grab"][L][:, 0].float() for L in ML_LAYERS]
        ml = torch.stack(cls, 1)                                  # (n, 5, 1024)
        ml = (ml / (ml.norm(dim=-1, keepdim=True) + 1e-8)).flatten(1).cpu().numpy()
    return (e / (np.linalg.norm(e, axis=-1, keepdims=True) + 1e-8)).astype(np.float32), ml.astype(np.float32)
