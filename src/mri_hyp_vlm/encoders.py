### encoders.py: frozen image encoder and embedding pooling ###

import os
import numpy as np
import torch
import torch.nn.functional as F

from torch import nn
from dynamic_network_architectures.architectures.primus import Primus
from huggingface_hub import hf_hub_download


                                        # optional encoder settings in the checkpoint's arch_kwargs 
_OPTIONAL_KWARGS = {
    "use_rot_pos_emb": "use_rot_pos_emb",
    "use_abs_pos_emb": "use_abs_pos_embed",
    "mlp_ratio": "mlp_ratio",
    "rope_kwargs": "rope_kwargs",
}


class NNFoundationViT(nn.Module):
    """
    Encoder half (patch embedding + EVA transformer) of nnFoundationViT

    Input: (B, 1, 192, 192, 192), z-scored, axes (z, y, x) as read by SimpleITK
    Output: {layer: (B, 1056, 24, 24, 24)}, every layer passed through the final norm
    """

    def __init__(self, checkpoint: str = "MIC-DKFZ/nnFoundationViT", cache_dir: str | None = None):
        super().__init__()

        if not os.path.isfile(checkpoint):
            checkpoint = hf_hub_download(checkpoint, "checkpoint_final.pth", cache_dir=cache_dir)

        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        plan = ckpt["nnssl_adaptation_plan"]
        kw = plan["architecture_plans"]["arch_kwargs"]

        assert not kw.get("num_register_tokens"), "registration tokens not supported"
        assert not plan["architecture_plans"].get("arch_kwargs_requiring_import"), "custom classes not supported"

        network = Primus(
            input_channels=1,
            num_classes=1,
            embed_dim=kw["embed_dim"],
            patch_embed_size=tuple(kw["patch_embed_size"]),
            input_shape=tuple(kw["input_shape"]),
            eva_depth=kw["encoder_eva_depth"],
            eva_numheads=kw["encoder_eva_numheads"],
            init_values=kw["init_values"],
            scale_attn_inner=kw["scale_attn_inner"],
            **{dst: kw[src] for src, dst in _OPTIONAL_KWARGS.items() if src in kw},
        )

        weights = {k.removeprefix("_orig_mod.").removeprefix("module."): v for k, v in ckpt["network_weights"].items()}
        weights = {k: v for k, v in weights.items() if k.startswith(("down_projection.", "eva."))}

        result = network.load_state_dict(weights, strict=False)
        missing = [k for k in result.missing_keys if k.startswith(("down_projection.", "eva."))]
        assert not missing, f"Encoder weights missing: {missing[:5]}"
        assert not result.unexpected_keys, f"Unexpected encoder weights: {result.unexpected_keys[:5]}"

        cfg = plan["pretrain_plan"]["configurations"]
        print(f"[encoder] pretraining normalisation: { {n: (c.get('normalization_schemes'), c.get('use_mask_for_norm')) for n, c in cfg.items()} }, "
              f"reader: {plan['pretrain_plan'].get('image_reader_writer')}")

        self.checkpoint = checkpoint    # resolved local path, for fingerprinting
        self.stem = network.down_projection
        self.eva = network.eva
        self.input_shape = tuple(kw["input_shape"])
        self.depth = kw["encoder_eva_depth"]
        self.requires_grad_(False).eval()

    def forward(self, x: torch.Tensor, layers=None) -> dict:
        """Token maps of the given blocks (1-based, default: last), each through the final norm"""
        layers = set(layers or [self.depth])
        assert layers <= set(range(1, self.depth + 1)), f"layers must be in 1..{self.depth}"

        t = self.stem(x)                # (B, C, d, h, w)
        B, C, *grid = t.shape
        t, rope, _ = self.eva._pos_embed(t.flatten(2).transpose(1, 2))
                                        # (B, d*h*w, C)
        out = {}
        for i, blk in enumerate(self.eva.blocks, start=1):
            t = blk(t, rope=rope)
            if i in layers:
                out[i] = self.eva.norm(t).transpose(1, 2).reshape(B, C, *grid)
            if i == max(layers):
                break

        return out


ENCODERS = {"nnfoundation_vit": NNFoundationViT}


def pool(fmap: torch.Tensor, poolings, weight: torch.Tensor) -> dict:
    """Average the token map into cells^3 regions per pooling: {name: (B, cells^3, C)} + brain-weighted average """
    fmap = fmap.float()
    out = {}
    for name, cells in poolings.items():
        out[name] = F.adaptive_avg_pool3d(fmap, cells).flatten(2).transpose(1, 2)
        num = F.adaptive_avg_pool3d(fmap * weight, cells)
        den = F.adaptive_avg_pool3d(weight, cells)
        out[f"brain_{name}"] = (num / den.clamp_min(1e-6)).flatten(2).transpose(1, 2)
    return out


def brain_weights(brain: np.ndarray, grid, poolings) -> tuple:
    """Fraction of brain per token (1, 1, *grid) and per pooling cell {name: (cells^3,)}"""
    w = F.adaptive_avg_pool3d(torch.from_numpy(brain).float()[None, None], tuple(grid))
    return w, {name: F.adaptive_avg_pool3d(w, cells).flatten().numpy() for name, cells in poolings.items()}


@torch.no_grad()
def embed(model: nn.Module, volumes: np.ndarray, brain: np.ndarray, cfg, device: torch.device) -> tuple:
    """Encode (K, D, H, W) volumes in chunks of cfg.batch_size."""
    grid = [s // p for s, p in zip(volumes.shape[1:], model.stem.proj.kernel_size)]
    weight, brain_frac = brain_weights(brain, grid, cfg.poolings)
    weight = weight.to(device)

    out = []
    for i in range(0, len(volumes), cfg.batch_size):
        x = torch.from_numpy(volumes[i : i + cfg.batch_size]).unsqueeze(1).to(device)

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.amp and device.type == "cuda"):
            fmaps = model(x, cfg.layers)
            out.append({f"L{l}/{k}": v for l, fmap in fmaps.items() for k, v in pool(fmap, cfg.poolings, weight).items()})

    embs = {k: torch.cat([o[k] for o in out]).cpu().numpy().astype(cfg.dtype) for k in out[0]}
    return embs, brain_frac