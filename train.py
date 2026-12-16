### train.py: training loop ###

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from transformers import BertTokenizerFast

from mri_hyp_vlm.dataset import make_loader
from mri_hyp_vlm.geometry import origin_distance
from mri_hyp_vlm.losses import contrastive_loss, entailment_loss
from mri_hyp_vlm.model import VLM
from mri_hyp_vlm.metrics import group_auroc



def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def make_optimizer(model, cfg):
    """AdamW: head lr for the heads, text_lr for BERT"""
    groups = {}
    for name, p in model.named_parameters():
        lr = cfg.optim.text_lr if name.startswith("text.bert") else cfg.optim.lr
        decay = 0.0 if p.ndim < 2 else cfg.optim.weight_decay
        groups.setdefault((lr, decay), []).append(p)
    return torch.optim.AdamW([{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()],
                             betas=(cfg.optim.adam_b1, cfg.optim.adam_b2))
    

def make_schedule(optimizer, warmup, total):
    """Linear warm-up, then cosine decay to 0"""
    def factor(step):
        if step < warmup:
            return step / warmup        # eta_t = eta * t / W
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))   
                                        # eta_t = eta * 1/2(1 + cos(pi (t−W)/(T−W)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train(cfg, out: Path):
    assert not (cfg.model.geometry == "sphere" and cfg.loss.entail_weight > 0), "no entailment cones on the sphere"
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    tokenizer = BertTokenizerFast.from_pretrained(cfg.model.text_encoder, do_lower_case=True)  
    train_loader = make_loader(cfg, "train", tokenizer, train=True)
    val_loader = make_loader(cfg, "val", tokenizer, train=False)
    
    model = VLM(cfg).to(device)
    optimizer = make_optimizer(model, cfg)
    schedule = make_schedule(optimizer, cfg.optim.warmup_steps, cfg.optim.epochs * len(train_loader))
    writer = SummaryWriter(out)
    ent_loss_weight = cfg.loss.entail_weight
    
    val_auc, per_group = group_auroc(model, tokenizer, val_loader, cfg, device)   
                                        # before training (epoch 0)
    writer.add_scalar("val/macro_auroc_pp7", val_auc, 0)
    print(f"before training: val macro AUROC {val_auc:.4f}", flush=True)
    
    step = 0
    for epoch in range(cfg.optim.epochs):
        model.train()
        
        for x, m, tokens in train_loader:
            x, m, tokens = x.to(device), m.to(device), tokens.to(device)
            
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.optim.amp):
                u_i, u_t = model.image(x, m), model.text(tokens)                 
            
            z_i, z_t = model.embed_image(u_i.float()), model.embed_text(u_t.float())  
            
            l_con = contrastive_loss(model.similarity(z_i, z_t), model.tau)
            l_ent = entailment_loss(z_t, z_i, model.geometry, model.c, cfg.loss.K) if ent_loss_weight > 0 else torch.zeros((), device=device)
            loss = l_con + ent_loss_weight * l_ent     
                                        # L = L_con + lambda * L_ent

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            model.clamp_scalars()
            
            if step % 50 == 0:
                logs = {
                    "loss/total": loss, 
                    "loss/contrastive": l_con, 
                    "loss/entailment": l_ent,
                    "scalar/tau": model.tau, 
                    "scalar/c": model.c,
                    "scalar/alpha_img": model.log_alpha_img.exp(), 
                    "scalar/alpha_txt": model.log_alpha_txt.exp(),
                    "radius/image": origin_distance(z_i, model.geometry, model.c).mean(),
                    "radius/text": origin_distance(z_t, model.geometry, model.c).mean()
                    }
                for key, value in logs.items():
                    writer.add_scalar(key, value.item(), step)
            
            step += 1
            
        val_auc, per_group = group_auroc(model, tokenizer, val_loader, cfg, device)
        writer.add_scalar("val/macro_auroc_pp7", val_auc, epoch)
        print(f"epoch {epoch}: loss {loss.item():.4f}, val macro AUROC (7 PP groups) {val_auc:.4f}")

    torch.save(model.state_dict(), out / "last.pt")   
                                        # last checkpoint, no early stopping
    json.dump({"val_macro_auroc": val_auc, **per_group}, open(out / "metrics.json", "w"), indent=2)