### dataset.py: training dataset ###

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

SLOTS = ["T1w", "T2w", "FLAIR", "SWI", "T1wC"]


def load_reports(reports_dir) -> pd.Series:
    """Report text per study: impression first, then findings."""
    reports = pd.concat(pd.read_csv(p) for p in sorted(Path(reports_dir).glob("*_reports.csv")))
    reports = reports.drop_duplicates("study_uid").set_index("study_uid")
    return reports.impression.fillna("") + " " + reports.findings.fillna("")    
                                        # t = impression + findings
                                    
                                    
class Studies(Dataset):
    """One item per study of one split: features (5, 1056), mask (5, ), report text"""
    
    def __init__(self, dataset_dir, reports_dir, split, slot_dropout=0.0):
        studies = pd.read_csv(Path(dataset_dir) / "studies.csv", index_col="study_uid")
        text = load_reports(reports_dir).reindex(studies.index).fillna("")
        rows = np.flatnonzero((studies.split == split).to_numpy() & (text.str.strip() != "").to_numpy())
        
        features = np.load(Path(dataset_dir) / "features.npz")
        self.x = np.stack([features[s][rows] for s in SLOTS], axis=1)    
                                        # x~_s per study, (N, 5, 1056)
        self.m = studies[SLOTS].to_numpy(bool)[rows]                     
                                        # m_s per study, (N, 5)
        self.text = text.to_numpy()[rows]
        self.uids = studies.index[rows]
        self.slot_dropout = slot_dropout
        
    def __len__(self):
        return len(self.uids)
    
    def __getitem__(self, i):
        m = torch.from_numpy(self.m[i].copy())
        if self.slot_dropout > 0:
            keep = torch.rand(len(m)) >= self.slot_dropout              
                                        # b_s ~ Bernoulli(1 - p)
            if (m & keep).any():                                        
                                        # always keep at least one slot
                m = m & keep                                            
                                        # m~_s = m_s * b_s
        return torch.from_numpy(self.x[i].astype(np.float32)), m, self.text[i]
    
    
def collate(batch, tokenizer, max_tokens):
    """Stack features and masks, tokenize the reports, padded to the longest in the batch"""
    x, m, text = zip(*batch)
    tokens = tokenizer(list(text), padding=True, truncation=True, max_length=max_tokens, return_tensors="pt")
    return torch.stack(x), torch.stack(m), tokens


def make_loader(cfg, split, tokenizer, train):
    """Train: shuffled, sequence dropout, full batches only. Val/test: fixed order, no dropout"""
    data = Studies(cfg.paths.dataset, cfg.paths.reports, split, cfg.data.slot_dropout if train else 0.0)
    return DataLoader(
            data, 
            batch_size=cfg.optim.batch_size, 
            shuffle=train, 
            drop_last=train,
            num_workers=cfg.data.num_workers,
            collate_fn=partial(collate, tokenizer=tokenizer, max_tokens=cfg.data.max_tokens)
        )