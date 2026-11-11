import torch
import torch.nn as nn
import math
from transformers import BertModel

from mri_hyp_vlm.geometry import embed, similarity



class ImageHead(nn.Module):
    """Shared projection per sequence + sequence-type embedding, masked mean over present slots."""

    def __init__(self, in_dim=1056, dim=512, n_slots=5):
        super().__init__()
        self.proj = nn.Linear(in_dim, dim, bias=False)           
                                        # W_I, shared over sequences
        self.slot_emb = nn.Parameter(0.02 * torch.randn(n_slots, dim))     
                                        # e_s
                                        
    def forward(self, x, m):
        h = self.proj(x) + self.slot_emb
                                        # h_s = W_I*x~_s + e_s (B, 5, d)
        w = m.unsqueeze(-1).float()
        u_I = (w * h).sum(dim=1) / w.sum(dim=1).clamp_min(1)
                                        # u_I = sum(m_s * h_s) / sum(m_s) (B, d)
        return u_I

                                    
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
        self.image = ImageHead(dim=d)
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