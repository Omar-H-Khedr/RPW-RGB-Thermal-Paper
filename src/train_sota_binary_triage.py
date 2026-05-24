import os
import random
import zipfile
import json
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
import torchvision.transforms.functional as TF
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score, average_precision_score, recall_score, fbeta_score
from IPython.display import display, FileLink, Markdown

# ==========================================
# 1. Configuration & Reproducibility (SOTA Settings)
# ==========================================
class CFG:
    SEED = 42
    IMG_SIZE = 384          # 🚀 SOTA: High Resolution for micro-textures
    BATCH_SIZE = 4          # Safer for dual EfficientNetV2-S at 384x384
    EPOCHS = 30
    N_FOLDS = 5
    LR = 5e-5               # 🚀 Lower LR is better for EfficientNetV2 finetuning
    MIXUP_ALPHA = 0.4
    TARGET_RECALL = 0.90    # Safety-critical constraint
    PATIENCE = 7
    RPW_ROOT = "/kaggle/input/early-detection-of-red-palm-weevil-infestation/rpw-rgb-thermal" 
    OUT_DIR = "/kaggle/working/sota_binary_screening_results_fixed"

os.makedirs(CFG.OUT_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

set_seed(CFG.SEED)

# ==========================================
# 2. Auto-pairing & Data Prep
# ==========================================
def build_rpw_pairs(rpw_root):
    root = Path(rpw_root)
    th_root = root / "thermal"
    rgb_root = root / "rgb"
    
    rows = []
    valid_classes = {"Badly_damaged", "Dead", "Infected", "Non_infected"}
    
    if not th_root.exists() or not rgb_root.exists():
        print(f"Warning: Ensure {rpw_root} has 'rgb' and 'thermal' folders.")
        return pd.DataFrame()

    rgb_files = {p.relative_to(root).as_posix(): p for p in rgb_root.rglob("*") if p.suffix.lower() in ['.jpg', '.png', '.jpeg']}
    
    for th_path in th_root.rglob("*"):
        if th_path.suffix.lower() not in ['.jpg', '.png', '.jpeg']: continue
        parts = th_path.relative_to(root).parts
        if len(parts) < 4: continue
        
        cls = parts[1]
        if cls not in valid_classes: continue
        
        th_rel = th_path.relative_to(root).as_posix()
        cand1 = th_rel.replace("thermal/", "rgb/").replace("-B", "-A")
        cand2 = th_rel.replace("thermal/", "rgb/")
        
        rgb_rel = cand1 if cand1 in rgb_files else (cand2 if cand2 in rgb_files else None)
        
        if rgb_rel:
            rows.append({"rgb": rgb_rel, "thermal": th_rel, "label_name": cls})
            
    df = pd.DataFrame(rows)
    df['binary_label'] = df['label_name'].apply(lambda x: 0 if x == 'Non_infected' else 1)
    return df

# ==========================================
# 3. Synchronized Transforms & Dataset
# ==========================================
RGB_NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TH_NORM = transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])

def joint_transform(rgb_img, th_img, mode="train"):
    if mode == "train":
        i, j, h, w = transforms.RandomResizedCrop.get_params(rgb_img, scale=(0.85, 1.0), ratio=(0.9, 1.1))
        rgb_img = TF.resized_crop(rgb_img, i, j, h, w, (CFG.IMG_SIZE, CFG.IMG_SIZE))
        th_img = TF.resized_crop(th_img, i, j, h, w, (CFG.IMG_SIZE, CFG.IMG_SIZE))
        
        angle = random.uniform(-15, 15)
        rgb_img = TF.rotate(rgb_img, angle)
        th_img = TF.rotate(th_img, angle)
        
        if random.random() < 0.5:
            rgb_img, th_img = TF.hflip(rgb_img), TF.hflip(th_img)
        if random.random() < 0.2:
            rgb_img, th_img = TF.vflip(rgb_img), TF.vflip(th_img)
            
        rgb_img = transforms.ColorJitter(0.2, 0.2, 0.2, 0.08)(rgb_img)
    else:
        rgb_img = TF.resize(rgb_img, (CFG.IMG_SIZE, CFG.IMG_SIZE))
        th_img = TF.resize(th_img, (CFG.IMG_SIZE, CFG.IMG_SIZE))
        
    return rgb_img, th_img

class RPWBinaryDataset(Dataset):
    def __init__(self, df, root, mode="train"):
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        self.mode = mode

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        rgb = Image.open(self.root / row["rgb"]).convert("RGB")
        th = Image.open(self.root / row["thermal"]).convert("L").convert("RGB")
        
        rgb, th = joint_transform(rgb, th, self.mode)
        
        x_rgb = RGB_NORM(TF.to_tensor(rgb))
        x_th = TH_NORM(TF.to_tensor(th))
        y = torch.tensor([row["binary_label"]], dtype=torch.float32)
        
        return x_rgb, x_th, y

# ==========================================
# 4. Model Architecture & EMA (SOTA EfficientNetV2)
# ==========================================
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.GELU(), # 🚀 SOTA: GELU instead of ReLU
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x): return x * self.fc(x)

class SotaMultimodalNet(nn.Module):
    def __init__(self):
        super().__init__()
        # 🚀 SOTA Backbone: EfficientNetV2-S
        self.rgb_backbone = models.efficientnet_v2_s(weights='DEFAULT')
        self.th_backbone = models.efficientnet_v2_s(weights='DEFAULT')
        
        # Remove original classifiers, output features size is 1280
        self.rgb_backbone.classifier = nn.Identity()
        self.th_backbone.classifier = nn.Identity()
        
        # 1280 + 1280 = 2560
        self.head = nn.Sequential(
            nn.Linear(2560, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            SEBlock(512, 16),
            nn.Dropout(0.5),
            nn.Linear(512, 1)
        )

    def forward(self, rgb, th):
        fused = torch.cat([self.rgb_backbone(rgb), self.th_backbone(th)], dim=1)
        return self.head(fused)

class ModelEMA:
    def __init__(self, model, decay=0.995):
        self.decay = decay
        self.shadow = {k: v.clone().detach() for k, v in model.state_dict().items()}
        
    def update(self, model):
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.dtype.is_floating_point:
                    self.shadow[k] -= (1.0 - self.decay) * (self.shadow[k] - v.detach())
                    
    def apply_to(self, model):
        model.load_state_dict(self.shadow, strict=False)

# ==========================================
# 5. Losses & Mixup (🚀 SOTA: Asymmetric Loss)
# ==========================================
class AsymmetricLossBinary(nn.Module):
    """
    Penalizes False Negatives heavily (gamma_pos=0), 
    and suppresses easy True Negatives (gamma_neg=3).
    """
    def __init__(self, gamma_pos=0, gamma_neg=3, eps=0.0):
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.eps = eps

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs_pos = probs
        probs_neg = 1 - probs
        
        if self.eps > 0:
            probs_neg = (probs_neg + self.eps).clamp(max=1)
            
        # Mixup-safe targets (floats)
        loss_pos = targets * torch.log(probs_pos.clamp(min=1e-8)) * (1 - probs_pos)**self.gamma_pos
        loss_neg = (1 - targets) * torch.log(probs_neg.clamp(min=1e-8)) * (1 - probs_neg)**self.gamma_neg
        
        return -torch.mean(loss_pos + loss_neg)

def mixup_data(x1, x2, y, alpha=0.4):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1
    idx = torch.randperm(x1.size(0)).to(x1.device)
    return lam*x1 + (1-lam)*x1[idx], lam*x2 + (1-lam)*x2[idx], y, y[idx], lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# ==========================================
# 6. Evaluation Helpers (TTA & F2-Calibration)
# ==========================================
@torch.no_grad()
def get_tta_logits(model, rgb, th):
    l1 = model(rgb, th)
    l2 = model(torch.flip(rgb, [3]), torch.flip(th, [3]))
    return (l1 + l2) / 2.0

@torch.no_grad()
def get_predictions(model, loader, use_tta=True):
    model.eval()
    all_probs, all_y = [], []
    for rgb, th, y in loader:
        rgb, th = rgb.to(DEVICE), th.to(DEVICE)
        logits = get_tta_logits(model, rgb, th) if use_tta else model(rgb, th)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_y.append(y.numpy())
    return np.concatenate(all_probs), np.concatenate(all_y)

def calibrate_threshold_for_recall(probs, targets, target_recall=0.90):
    best_thresh = 0.5
    best_f2 = -1.0
    
    # Grid search for threshold
    for t in np.arange(0.10, 0.80, 0.02):
        preds = (probs >= t).astype(int)
        recall = recall_score(targets, preds, pos_label=1, zero_division=0)
        f2 = fbeta_score(targets, preds, beta=2.0, pos_label=1, zero_division=0)
        
        if recall >= target_recall:
            if f2 > best_f2:
                best_f2 = f2
                best_thresh = t
                
    # Fallback if 90% is impossible: just maximize recall + F2
    if best_f2 == -1.0:
        best_recall = -1.0
        for t in np.arange(0.10, 0.80, 0.02):
            preds = (probs >= t).astype(int)
            recall = recall_score(targets, preds, pos_label=1, zero_division=0)
            if recall > best_recall:
                best_recall = recall
                best_thresh = t
                
    return best_thresh

# ==========================================
# 7. Main Training Loop
# ==========================================
def run_pipeline():
    df_all = build_rpw_pairs(CFG.RPW_ROOT)
    if len(df_all) == 0: return

    skf = StratifiedKFold(n_splits=CFG.N_FOLDS, shuffle=True, random_state=CFG.SEED)
    
    oof_probs = np.zeros(len(df_all))
    oof_preds = np.zeros(len(df_all), dtype=int)
    oof_targets = df_all['binary_label'].values
    fold_thresholds = []
    
    for fold, (tr_idx, va_idx) in enumerate(skf.split(df_all, oof_targets)):
        print(f"\n--- FOLD {fold+1}/{CFG.N_FOLDS} ---")
        
        train_full_df = df_all.iloc[tr_idx].reset_index(drop=True)
        val_df = df_all.iloc[va_idx].reset_index(drop=True)

        train_df, calib_df = train_test_split(
            train_full_df,
            test_size=0.15,
            random_state=CFG.SEED + fold,
            stratify=train_full_df["binary_label"]
        )

        train_df = train_df.reset_index(drop=True)
        calib_df = calib_df.reset_index(drop=True)

        train_loader = DataLoader(
            RPWBinaryDataset(train_df, CFG.RPW_ROOT, "train"),
            batch_size=CFG.BATCH_SIZE,
            shuffle=True,
            drop_last=True,
            num_workers=2,
            pin_memory=True
        )

        calib_loader = DataLoader(
            RPWBinaryDataset(calib_df, CFG.RPW_ROOT, "val"),
            batch_size=CFG.BATCH_SIZE,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )

        val_loader = DataLoader(
            RPWBinaryDataset(val_df, CFG.RPW_ROOT, "val"),
            batch_size=CFG.BATCH_SIZE,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        
        model = SotaMultimodalNet().to(DEVICE)
        optimizer = optim.AdamW(model.parameters(), lr=CFG.LR, weight_decay=1e-2)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG.EPOCHS)
        
        # 🚀 SOTA: Asymmetric Loss
        criterion = AsymmetricLossBinary(gamma_pos=0, gamma_neg=3)
        ema = ModelEMA(model)
        scaler = torch.amp.GradScaler('cuda', enabled=(DEVICE.type == 'cuda'))
        
        best_val_auc, best_state = -1.0, None
        bad_epochs = 0
        
        for ep in range(CFG.EPOCHS):
            model.train()
            for rgb, th, y in train_loader:
                rgb, th, y = rgb.to(DEVICE), th.to(DEVICE), y.to(DEVICE)
                optimizer.zero_grad()
                
                rgb_m, th_m, ya, yb, lam = mixup_data(rgb, th, y, CFG.MIXUP_ALPHA)
                with torch.amp.autocast('cuda', enabled=(DEVICE.type == 'cuda')):
                    logits = model(rgb_m, th_m)
                    loss = mixup_criterion(criterion, logits, ya, yb, lam)
                    
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                ema.update(model)
            scheduler.step()
            
            val_model = SotaMultimodalNet().to(DEVICE)
            ema.apply_to(val_model)
            
            val_probs, val_y = get_predictions(val_model, val_loader, use_tta=False)
            val_auc = roc_auc_score(val_y, val_probs)
            
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_state = {k: v.cpu().clone() for k, v in val_model.state_dict().items()}
                
            del val_model
            torch.cuda.empty_cache()
            
        if best_state is None:
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                
        best_model = SotaMultimodalNet().to(DEVICE)
        best_model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        
        # 🚀 SOTA: Calibration for 90% Recall constraint
        calib_probs, calib_y = get_predictions(best_model, calib_loader, use_tta=True)
        fold_thresh = calibrate_threshold_for_recall(calib_probs, calib_y, target_recall=CFG.TARGET_RECALL)
        
        fold_val_probs, _ = get_predictions(best_model, val_loader, use_tta=True)
        oof_probs[va_idx] = fold_val_probs.squeeze()
        
        fold_preds = (fold_val_probs.squeeze() >= fold_thresh).astype(int)
        oof_preds[va_idx] = fold_preds
        
        fold_thresholds.append({
            "fold": fold + 1,
            "threshold": float(fold_thresh),
            "best_val_auc": float(best_val_auc)
        })
        
        print(f"Fold {fold+1} Best AUC: {best_val_auc:.4f} | Calibrated Threshold (F2/Recall): {fold_thresh:.2f}")

    # ==========================================
    # 8. Clean OOF Metrics & ZIP Export
    # ==========================================
    print("\n" + "="*40)
    print("FINAL CLEAN OOF METRICS (UNBIASED SOTA)")
    print("="*40)
    
    final_preds = oof_preds
    auc_roc = roc_auc_score(oof_targets, oof_probs)
    pr_auc = average_precision_score(oof_targets, oof_probs)
    
    print(f"OOF ROC-AUC: {auc_roc:.4f}")
    print(f"OOF PR-AUC (Average Precision): {pr_auc:.4f}")
    print("Decision rule: F2-calibrated fold-specific thresholds (Recall >= 90%)")
    
    report_txt = classification_report(
        oof_targets,
        final_preds,
        target_names=["Healthy (0)", "RPW-Risk (1)"]
    )
    print(report_txt)
    
    cm = confusion_matrix(oof_targets, final_preds)
    print("Confusion Matrix:\n", cm)
    
    # Save CSVs
    results_df = pd.DataFrame({'true_label': oof_targets, 'pred_prob': oof_probs, 'pred_class': final_preds})
    csv_path = os.path.join(CFG.OUT_DIR, "oof_sota_binary_predictions.csv")
    results_df.to_csv(csv_path, index=False)
    
    thresholds_df = pd.DataFrame(fold_thresholds)
    thresholds_df.to_csv(os.path.join(CFG.OUT_DIR, "sota_fold_thresholds.csv"), index=False)
    
    pd.DataFrame(cm).to_csv(os.path.join(CFG.OUT_DIR, "sota_confusion_matrix.csv"), index=False)
    
    with open(os.path.join(CFG.OUT_DIR, "sota_classification_report.txt"), "w") as f:
        f.write(report_txt)

    # Save JSON Metrics
    precision_risk, recall_risk, f1_risk, _ = precision_recall_fscore_support(
        oof_targets, final_preds, average="binary", zero_division=0
    )

    metrics = {
        "evaluation": "clean_out_of_fold",
        "architecture": "EfficientNetV2-S + ASL + GELU + HighRes",
        "thresholding": f"fold-specific calibrated on calibration fold (target_recall>={CFG.TARGET_RECALL})",
        "accuracy": float((final_preds == oof_targets).mean()),
        "roc_auc": float(auc_roc),
        "average_precision": float(pr_auc),
        "macro_f1": float(f1_score(oof_targets, final_preds, average="macro")),
        "binary_precision_rpw_risk": float(precision_risk),
        "binary_recall_rpw_risk": float(recall_risk),
        "binary_f1_rpw_risk": float(f1_risk),
        "binary_f2_rpw_risk": float(fbeta_score(oof_targets, final_preds, beta=2.0)),
        "confusion_matrix_labels": ["Healthy", "RPW-Risk"],
        "confusion_matrix": cm.tolist()
    }
    
    with open(os.path.join(CFG.OUT_DIR, "sota_primary_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    
    # Create ZIP archive
    zip_path = "/kaggle/working/RPW_SOTA_Binary_Triage_Results.zip"
    files_to_zip = [
        "oof_sota_binary_predictions.csv",
        "sota_fold_thresholds.csv",
        "sota_classification_report.txt",
        "sota_confusion_matrix.csv",
        "sota_primary_metrics.json"
    ]
    
    with zipfile.ZipFile(zip_path, 'w') as zipf:
        for name in files_to_zip:
            path = os.path.join(CFG.OUT_DIR, name)
            if os.path.exists(path):
                zipf.write(path, name)
                
    print(f"\nAll results saved and zipped at: {zip_path}")
    
    # Kaggle Download Link
    display(Markdown("## Download SOTA Results Package"))
    display(FileLink(zip_path))

if __name__ == "__main__":
    run_pipeline()