"""
DermAI — Multi-Task Learning System
Four simultaneous tasks: disease (24), attributes (7), segmentation, Fitzpatrick (6).
Handles missing annotations via per-sample loss masking.
"""

from __future__ import annotations
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Union

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("dermai.training.multitask")

ATTRIBUTE_NAMES = [
    "asymmetry", "border_irregular", "multi_color", "large_diameter",
    "elevated", "rough_texture", "widespread",
]
FITZPATRICK_TYPES = ["I", "II", "III", "IV", "V", "VI"]

# Disease → expected attribute profile (weak supervision)
DISEASE_ATTRIBUTE_PROFILES: dict[str, list[float]] = {
    "melanoma":              [1,1,1,1,.5,.5,0], "basal_cell_carcinoma": [.5,1,.5,.5,1,.5,0],
    "squamous_cell_carcinoma":[.5,1,.5,.5,1,1,0], "actinic_keratosis":  [0,.5,0,0,0,1,.5],
    "benign_keratosis":      [0,0,0,0,.5,.5,0], "dermatofibroma":      [0,0,0,0,1,.5,0],
    "melanocytic_nevus":     [0,0,0,0,0,0,0],   "vascular_lesion":     [0,0,1,0,0,0,0],
    "psoriasis":             [0,0,0,.5,0,1,1],  "eczema":              [0,0,0,.5,0,1,1],
    "acne":                  [0,0,0,0,1,1,1],   "rosacea":             [0,0,1,0,0,0,.5],
    "vitiligo":              [0,0,0,1,0,0,1],   "tinea":               [0,1,0,.5,0,1,.5],
    "warts":                 [0,0,0,0,1,1,.5],  "herpes":              [0,0,0,0,1,.5,.5],
    "seborrheic_dermatitis": [0,0,0,.5,0,1,1],  "alopecia":            [0,0,0,1,0,0,0],
    "urticaria":             [0,0,0,.5,1,0,1],  "lupus_skin":          [0,1,1,.5,0,.5,.5],
    "cellulitis":            [0,1,1,1,1,0,0],   "impetigo":            [0,1,.5,0,0,1,.5],
    "lichen_planus":         [0,0,.5,0,1,.5,.5],"molluscum":           [0,0,0,0,1,0,.5],
}


class MultiTaskDataset(torch.utils.data.Dataset):
    """Dataset for multi-task learning with missing-data masking."""

    def __init__(self, csv_path, image_root="", mask_dir=None, label_to_idx=None,
                 attribute_csv_path=None, transform=None, use_pseudo_attributes=True, img_size=224):
        self.csv_path, self.image_root = Path(csv_path), Path(image_root) if image_root else Path()
        self.mask_dir = Path(mask_dir) if mask_dir else None
        self.transform, self.use_pseudo_attributes, self.img_size = transform, use_pseudo_attributes, img_size
        self.df = pd.read_csv(self.csv_path)
        self.label_to_idx = label_to_idx or {l:i for i,l in enumerate(sorted(self.df["label"].dropna().unique()))}
        self.idx_to_label = {v:k for k,v in self.label_to_idx.items()}
        self.num_classes = len(self.label_to_idx)
        self.tone_to_idx = {t:i for i,t in enumerate(FITZPATRICK_TYPES)}
        self.attribute_df = None
        if attribute_csv_path and Path(attribute_csv_path).exists():
            self.attribute_df = pd.read_csv(attribute_csv_path, index_col=0)
        self._has_inline_attrs = all(f"attr_{a}" in self.df.columns for a in ATTRIBUTE_NAMES)

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self.image_root / row["image_path"]
        image = self._load_image(str(img_path))
        if image is None:
            image = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)

        seg_mask, seg_available = None, False
        if self.mask_dir:
            mp = self.mask_dir / Path(row["image_path"]).with_suffix(".png").name
            if mp.exists():
                sm = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if sm is not None:
                    seg_mask = (cv2.resize(sm, (self.img_size, self.img_size)) > 127).astype(np.float32)
                    seg_available = True

        if self.transform:
            try:
                t = self.transform(image=image, mask=seg_mask) if seg_mask is not None else self.transform(image=image)
                image = t["image"]; seg_mask = t.get("mask", seg_mask)
            except TypeError:
                image = self.transform(image)

        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image.astype(np.float32)/255.0).permute(2,0,1)

        label_str = str(row.get("label",""))
        attr_labels, attr_real = self._get_attributes(idx, label_str)

        if seg_mask is not None:
            seg_mask = torch.from_numpy(seg_mask).unsqueeze(0).float() if isinstance(seg_mask, np.ndarray) else seg_mask
            if seg_mask.ndim == 2: seg_mask = seg_mask.unsqueeze(0)

        tone_str = str(row.get("skin_tone",""))
        tone_idx = self.tone_to_idx.get(tone_str, -1)

        return {"image": image, "disease_label": self.label_to_idx.get(label_str,-1),
                "attribute_labels": attr_labels, "attribute_mask": attr_real,
                "seg_mask": seg_mask, "seg_mask_available": seg_available,
                "tone_label": tone_idx, "tone_mask": tone_idx >= 0,
                "metadata": {"original_path": str(row.get("image_path","")), "index": idx}}

    def _load_image(self, path):
        try:
            from PIL import Image as PILImage
            return np.array(PILImage.open(path).convert("RGB").resize((self.img_size, self.img_size)))
        except Exception: pass
        try:
            img = cv2.imread(path)
            if img is not None: return cv2.cvtColor(cv2.resize(img,(self.img_size,self.img_size)), cv2.COLOR_BGR2RGB)
        except Exception: pass
        return None

    def _get_attributes(self, idx, disease_label):
        if self.attribute_df is not None:
            key = str(self.df.iloc[idx].get("image_path",""))
            if key in self.attribute_df.index:
                return torch.tensor([float(self.attribute_df.loc[key].get(a,0)) for a in ATTRIBUTE_NAMES], dtype=torch.float32), True
        if self._has_inline_attrs:
            row = self.df.iloc[idx]
            vals = [float(row.get(f"attr_{a}",0)) for a in ATTRIBUTE_NAMES]
            if any(v!=0 for v in vals): return torch.tensor(vals, dtype=torch.float32), True
        if self.use_pseudo_attributes:
            p = DISEASE_ATTRIBUTE_PROFILES.get(disease_label.lower())
            if p: return torch.tensor([float(np.random.random()>.5) if v==.5 else float(v) for v in p], dtype=torch.float32), False
        return None, False


class MultiTaskLossWithMasking(nn.Module):
    """Multi-task loss with per-sample masking and Kendall uncertainty weighting."""
    def __init__(self, num_classes=24, focal_gamma=2.0):
        super().__init__()
        self.log_vars = nn.ParameterDict({k: nn.Parameter(torch.zeros(1)) for k in ["disease","attribute","segmentation","tone"]})
        from src.training.losses import FocalLoss, DiceLoss
        self.disease_loss, self.attribute_loss = FocalLoss(gamma=focal_gamma), nn.BCEWithLogitsLoss(reduction="none")
        self.seg_loss, self.tone_loss = DiceLoss(), nn.CrossEntropyLoss(ignore_index=-1)

    def forward(self, outputs, labels):
        device, breakdown = outputs["disease"].device, {}
        total = torch.tensor(0.0, device=device, requires_grad=True)
        l = self.disease_loss(outputs["disease"], labels["disease"])
        total = total + self._uw(l,"disease"); breakdown["loss_disease"] = l.item()
        if "attributes" in outputs and labels.get("attribute_labels") is not None:
            pl = self.attribute_loss(outputs["attributes"], labels["attribute_labels"])
            m = labels.get("attribute_masks")
            la = (pl * m.float().unsqueeze(1)).sum() / m.sum().clamp(min=1) / 7 if m is not None else pl.mean()
            total = total + self._uw(la,"attribute"); breakdown["loss_attribute"] = la.item()
        if "segmentation" in outputs and labels.get("seg_masks") is not None:
            sa = labels.get("seg_available")
            if sa is not None and sa.any():
                v = sa.bool(); ls = self.seg_loss(outputs["segmentation"][v], labels["seg_masks"][v])
                total = total + self._uw(ls,"segmentation"); breakdown["loss_segmentation"] = ls.item()
        if "fitzpatrick" in outputs and labels.get("tone_labels") is not None:
            tm = labels.get("tone_masks")
            if tm is not None and tm.any():
                v = tm.bool(); lt = self.tone_loss(outputs["fitzpatrick"][v], labels["tone_labels"][v])
                total = total + self._uw(lt,"tone"); breakdown["loss_tone"] = lt.item()
        breakdown["loss_total"] = total.item()
        for k,p in self.log_vars.items(): breakdown[f"sigma_{k}"] = torch.exp(.5*p).item()
        return total, breakdown

    def _uw(self, loss, task):
        lv = self.log_vars[task]; return .5*torch.exp(-lv)*loss + .5*lv


def multitask_collate_fn(batch):
    """Custom collate handling None masks/attributes."""
    r = {"image": torch.stack([b["image"] for b in batch]),
         "disease_label": torch.tensor([b["disease_label"] for b in batch], dtype=torch.long)}
    al = [b["attribute_labels"] for b in batch]
    if any(a is not None for a in al):
        r["attribute_labels"] = torch.stack([a if a is not None else torch.zeros(7) for a in al])
        r["attribute_masks"] = torch.tensor([b["attribute_mask"] for b in batch], dtype=torch.bool)
    else: r["attribute_labels"] = r["attribute_masks"] = None
    sl = [b["seg_mask"] for b in batch]; H = batch[0]["image"].shape[-1]
    if any(s is not None for s in sl):
        r["seg_masks"] = torch.stack([s if s is not None else torch.zeros(1,H,H) for s in sl])
        r["seg_available"] = torch.tensor([b["seg_mask_available"] for b in batch], dtype=torch.bool)
    else: r["seg_masks"] = r["seg_available"] = None
    r["tone_labels"] = torch.tensor([b["tone_label"] for b in batch], dtype=torch.long)
    r["tone_masks"] = torch.tensor([b["tone_mask"] for b in batch], dtype=torch.bool)
    r["metadata"] = [b["metadata"] for b in batch]
    return r


class MultiTaskEvaluator:
    """Comprehensive multi-task evaluation across all 4 tasks."""
    def __init__(self, num_classes=24, class_names=None):
        self.num_classes, self.class_names = num_classes, class_names or [f"class_{i}" for i in range(num_classes)]

    @torch.no_grad()
    def evaluate_all_tasks(self, model, dataloader, device="cpu"):
        model.eval(); model.to(device)
        dp, dl, ap, al, am, sd, si, tp, tl, tm = [],[],[],[],[],[],[],[],[],[]
        for batch in dataloader:
            images = batch["image"].to(device)
            out = model(images)
            d_log = out[0] if isinstance(out,tuple) else out.get("disease",out) if isinstance(out,dict) else out
            dp.append(d_log.cpu()); dl.append(batch["disease_label"])
            a_log = out[1] if isinstance(out,tuple) and len(out)>1 else out.get("attributes") if isinstance(out,dict) else None
            if a_log is not None and batch.get("attribute_labels") is not None:
                ap.append(torch.sigmoid(a_log).cpu()); al.append(batch["attribute_labels"])
                if batch.get("attribute_masks") is not None: am.append(batch["attribute_masks"])
            if isinstance(out,dict) and "segmentation" in out and batch.get("seg_masks") is not None:
                sp,sg,sa = out["segmentation"].cpu(), batch["seg_masks"], batch.get("seg_available")
                if sa is not None:
                    for j in range(len(sp)):
                        if sa[j]:
                            pf=(sp[j]>.5).float().view(-1); tf=sg[j].float().view(-1)
                            inter=(pf*tf).sum(); sd.append(float((2*inter+1)/(pf.sum()+tf.sum()+1)))
                            si.append(float((inter+1)/(pf.sum()+tf.sum()-inter+1)))
            if isinstance(out,dict) and "fitzpatrick" in out:
                tp.append(out["fitzpatrick"].cpu()); tl.append(batch["tone_labels"])
                if batch.get("tone_masks") is not None: tm.append(batch["tone_masks"])

        results = {}
        adp,adl = torch.cat(dp), torch.cat(dl)
        preds=adp.argmax(1); v=adl>=0; results["disease"] = {"accuracy": round(float((preds[v]==adl[v]).float().mean()),4)}
        pc={}
        for i,n in enumerate(self.class_names):
            m=adl==i
            if m.sum()==0: continue
            tp_=((preds==i)&m).sum().item(); fp_=((preds==i)&~m).sum().item(); fn_=((preds!=i)&m).sum().item()
            p=tp_/max(tp_+fp_,1); r=tp_/max(tp_+fn_,1); f=2*p*r/max(p+r,1e-8)
            pc[n]={"precision":round(p,4),"recall":round(r,4),"f1":round(f,4),"support":int(m.sum())}
        results["disease"]["per_class"]=pc
        fs=[v["f1"] for v in pc.values()]; results["disease"]["macro_f1"]=round(float(np.mean(fs)),4) if fs else 0
        if ap:
            aap,aal = torch.cat(ap), torch.cat(al); aam = torch.cat(am) if am else None
            if aam is not None: v=aam.bool(); aap,aal = aap[v],aal[v]
            if len(aap)>0:
                bp=(aap>.5).float(); pa={n:round(float((bp[:,i]==aal[:,i]).float().mean()),4) for i,n in enumerate(ATTRIBUTE_NAMES)}
                results["attributes"]={"mean_accuracy":round(float(np.mean(list(pa.values()))),4),"per_attribute":pa}
        if sd: results["segmentation"]={"mean_dice":round(float(np.mean(sd)),4),"mean_iou":round(float(np.mean(si)),4)}
        if tp:
            atp,atl = torch.cat(tp), torch.cat(tl); atm = torch.cat(tm) if tm else None
            if atm is not None: v=atm.bool(); atp,atl = atp[v],atl[v]
            v2=atl>=0; atp,atl = atp[v2],atl[v2]
            if len(atp)>0:
                tpreds=atp.argmax(1); pt={n:round(float((tpreds[atl==i]==atl[atl==i]).float().mean()),4) for i,n in enumerate(FITZPATRICK_TYPES) if (atl==i).sum()>0}
                acs=list(pt.values()); disp=max(acs)-min(acs) if len(acs)>=2 else 0
                results["fitzpatrick"]={"accuracy":round(float((tpreds==atl).float().mean()),4),"per_type":pt,"disparity":round(disp,4)}
        return results
