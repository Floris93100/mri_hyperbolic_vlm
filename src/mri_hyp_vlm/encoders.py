import os
import numpy as np
import torch
import torch.nn.functional as F

from torch import nn
from dynamic_network_architectures.architectures.primus import Primus
from huggingface_hub import hf_hub_download

ENCODERS = {"nnfoundation_vit": NNFoundationViT}

class NNFoundationViT(nn.Module):
    """
    Encoder half (patch embedding + EVA transformer) of nnFoundationViT
    
    Input: (B, 1, 192, 192, 192), z-scored
    Output: (B, 1056, 24, 24, 24)
    """
    
    def __init__(self, checkpoint: str = "MIC-DKFZ/nnFoundationViT", cache_dir: str | None = None):
        super().__init__()
        
        if not os.path.isfile(checkpoint):
            checkpoint = hf_hub_download(checkpoint, "checkpoint_final.pth", cache_dir=cache_dir)
        
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        kw = ckpt["nnssl_adaptation_plan"]["architecture_plans"]["arch_kwargs"]
        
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
        )
        
        weights = {k.removeprefix("_orig_mod.").removeprefix("module."): v for k, v in ckpt["network_weights"].items()}
        weights = {k: v for k, v in weights.items() if k.startswith(("down_projection.", "eva."))}
        
        missing = [k for k in network.load_state_dict(weights, strict=False).missing_keys if k.startswith(("down_projection.", "eva."))]
        assert not missing, f"Encoder weights missing: {missing[:5]}"
        
        self.stem = network.down_projection
        self.eva = network.eva
        self.input_shape = tuple(kw["input_shape"])
        self.requires_grad_(False).eval()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.stem(x)                # (B, C, d, h, w)
        B, C, *grid = t.shape
        t, _ = self.eva(t.flatten(2).transpose(1, 2))  
                                        # (B, d*h*w, C)
        
        return t.transpose(1, 2).reshape(B, C, *grid)
    
    
def pool(fmap: torch.Tensor, poolings) -> dict:
    """Average the token map into cells^3 regions per pooling: {name, (B, cells^3, C)}"""
    return {name: F.adaptive_avg_pool3d(fmap.float(), cells).flatten(2).transpose(1, 2) for name, cells in poolings.items()}


@torch.no_grad()
def embed(model: nn.Module, volumes: np.ndarray, cfg, device: torch.device) -> dict:
    """Encode (K, D, H, W) volumes in chunks of cfg.batch_size; {pooling: (K, cells^3, C)}"""
    out = []
    for i in range(0, len(volumes), cfg.batch_size):
        x = torch.from_numpy(volumes[i : i + cfg.batch_size]).unsqueeze(1).to(device)
        
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.amp and device.type == "cuda"):
            fmap = model(x)
            out.append(pool(fmap, cfg.poolings))
            
    return {k: torch.cat([o[k] for o in out]).cpu().numpy().astype(cfg.dtype) for k in cfg.poolings}