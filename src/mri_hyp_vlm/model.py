### model.py: image/text encoders and sequence fusion ###

import torch
import torch.nn as nn
import math
from transformers import BertModel

from mri_hyp_vlm.geometry import embed, similarity



def masked_mean(h, m):
    """u = sum(m_s * h_s) / sum(m_s), over present slots. h: (B, S, d), m: (B, S) bool."""
    w = m.unsqueeze(-1).to(h.dtype)
    return (w * h).sum(dim=1) / w.sum(dim=1).clamp_min(1)


class GatedAttention(nn.Module):
    """Gated attention pooling"""

    def __init__(self, dim, hidden=128):
        super().__init__()
        self.V = nn.Linear(dim, hidden, bias=False)
        self.U = nn.Linear(dim, hidden, bias=False)
        self.w = nn.Linear(hidden, 1, bias=False)
        nn.init.zeros_(self.w.weight)   # all scores 0 -> a_s uniform -> starts as the masked mean

    def forward(self, h, m):
        score = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
                                        # w^T (tanh(V h_s) * sigm(U h_s))  (B, S)
        score = score.masked_fill(~m, float("-inf"))
        a = score.softmax(dim=1)        # softmax over present slots only
        u_I = (a.unsqueeze(-1) * h).sum(dim=1) 
                                        # u_I = sum_s a_s h_s  (B, d)
        return u_I


class SelfAttention(nn.Module):
    """One pre-LN transformer layer over the slots, then masked mean"""

    def __init__(self, dim, heads=8):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(dim, heads, dim_feedforward=4 * dim, dropout=0.0,
                                                activation="gelu", batch_first=True, norm_first=True)
        for lin in (self.layer.self_attn.out_proj, self.layer.linear2):
            nn.init.zeros_(lin.weight)  # zero last layer of each residual branch:
            nn.init.zeros_(lin.bias)    # H'' = H at init -> starts as the masked mean

    def forward(self, h, m):
        h = self.layer(h, src_key_padding_mask=~m)   
                                        # missing slots are masked as keys
        return masked_mean(h, m)


class ImageHead(nn.Module):
    """Shared projection per sequence + sequence-type embedding, then fusion over present slots"""

    def __init__(self, in_dim=1056, dim=512, n_slots=5, fusion="mean", hidden=128, heads=8):
        super().__init__()
        self.proj = nn.Linear(in_dim, dim, bias=False)                     
                                        # W_I, shared over sequences
        self.slot_emb = nn.Parameter(0.02 * torch.randn(n_slots, dim))     
                                        # e_s
        self.fusion = fusion
        if fusion == "attention":
            self.pool = GatedAttention(dim, hidden)
        elif fusion == "selfattention":
            self.pool = SelfAttention(dim, heads)
        elif fusion != "mean":
            raise ValueError(f"unknown fusion: {fusion}")

    def forward(self, x, m):
        m = m.bool()
        h = self.proj(x) + self.slot_emb                      
                                        # h_s = W_I x~_s + e_s  (B, 5, d)
        if self.fusion == "mean":
            return masked_mean(h, m)                                       
                                        # u_I (B, d)
        return self.pool(h, m)

                                    
class TextEncoder(nn.Module): 
    """Pretrained BERT, [CLS] output, linear projection to d."""

    def __init__(self, name, dim=512):
        super().__init__()
        self.bert = BertModel.from_pretrained(name, add_pooling_layer=False)
                                        # as in MR-RATE's mr_rate.py, pooler unused (CLS from last_hidden_state)
        self.bert.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                                        # recompute activations in backward: B=256 x 512 tokens does not fit on A100 otherwise
        self.proj = nn.Linear(self.bert.config.hidden_size, dim, bias=False)   
                                        # W_T
                                        
    def forward(self, tokens):
        out = self.bert(input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"])
        u_T = self.proj(out.last_hidden_state[:, 0])
                                        # u_T = W_T * CLS(tokens) (B, tokens, d)
        return u_T
    

class VLM(nn.Module):
    """Image head + text encoder + geometry head; the run type is set by cfg.model.geometry."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.model.dim
        self.mcfg = cfg.model
        self.geometry = cfg.model.geometry
        self.image = ImageHead(
            dim=d, 
            fusion=cfg.model.fusion, 
            hidden=cfg.model.fusion_hidden, 
            heads=cfg.model.fusion_heads
        )
        self.text = TextEncoder(cfg.model.text_encoder, d)
        self.log_inv_tau = nn.Parameter(torch.tensor(math.log(1 / cfg.model.tau)))     
        self.log_alpha_img = nn.Parameter(torch.tensor(-0.5 * math.log(d)))   
                                        # alpha_I = 1/sqrt(d)
        self.log_alpha_txt = nn.Parameter(torch.tensor(-0.5 * math.log(d)))   
                                        # alpha_T = 1/sqrt(d)
        self.log_c = nn.Parameter(torch.tensor(cfg.model.c))                          
                                        # c: curvature in L, c_a in E
        
    @property
    def tau(self):
        return 1 / self.log_inv_tau.exp()

    @property
    def c(self):
        return self.log_c.exp()
    
    def clamp_scalars(self):
        """The clamps, called after every optimizer step."""
        cfg = self.mcfg
        with torch.no_grad():
            self.log_inv_tau.clamp_(max=math.log(cfg.inv_tau_max))                                
            self.log_alpha_img.clamp_(max=cfg.alpha_img_max)                                   
            self.log_alpha_txt.clamp_(max=cfg.alpha_txt_max)
            self.log_c.clamp_(math.log(cfg.c_min), math.log(cfg.c_max))                    
            
    def embed_image(self, u):
        return embed(u, self.geometry, self.log_alpha_img.exp(), self.c)

    def embed_text(self, u):
        return embed(u, self.geometry, self.log_alpha_txt.exp(), self.c)

    def similarity(self, zi, zt):
        return similarity(zi, zt, self.geometry, self.c)