"""
Leakage-aware benchmark for ColonCancerCT-2025 (fixes: no baselines, no patient-level split, test reuse).

 1. Pools ALL images (train/val/test folders), removes exact duplicates (SHA-256).
 2. Assigns every image to a GROUP (patient id parsed from path; fallback: appearance clusters).
 3. Outer loop: GroupKFold -> no group ever appears in both train and test of a fold.
 4. Inner split (grouped): validation groups used ONLY for epoch selection and threshold selection.
 5. Test fold is scored exactly once per method per fold.
 6. Methods: custom_cnn, resnet18, efficientnet_b0, hog_logreg  (select with --methods).
Outputs: results_table.tex, per_fold.csv, summary.csv, predictions.csv, group_report.txt

Step 0 (recommended):  python run_cv.py --data <folder> --inspect
Run:                   python run_cv.py --data <folder> --folds 5 --epochs 10
If paths contain no patient id:  add  --group-mode cluster --k 40   (pseudo-patient clusters; state this in the paper)
"""
import argparse, re, sys, time, copy, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-3, help="custom CNN")
ap.add_argument("--lr-pretrained", type=float, default=1e-4)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--methods", default="custom_cnn,resnet18,efficientnet_b0,hog_logreg")
ap.add_argument("--patient-regex", default=r"(?i)(?:patient|pt|pat|case)[_\-\s]?(\d+)")
ap.add_argument("--group-mode", choices=["regex", "cluster"], default="regex")
ap.add_argument("--k", type=int, default=40, help="clusters for --group-mode cluster")
ap.add_argument("--inspect", action="store_true")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
root = Path(a.data)
EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
files = sorted(p for p in root.rglob("*") if p.suffix.lower() in EXT)
if not files: sys.exit("No images found under --data")
rel = [p.relative_to(root).as_posix() for p in files]
if a.inspect:
    print(f"{len(files)} images. Sample relative paths:")
    for r in rel[:: max(1, len(rel)//15)][:15]: print("  ", r)
    m = [bool(re.search(a.patient_regex, r)) for r in rel]
    print(f"regex matches {sum(m)}/{len(m)} paths. Adjust --patient-regex or use --group-mode cluster.")
    sys.exit()

def label_of(r):
    parts = [x.lower() for x in r.split("/")[:-1]]
    if any(x.startswith("non") for x in parts): return 0
    if any("cancer" in x for x in parts): return 1
    sys.exit(f"Cannot infer label from path: {r}")

# ---- load, hash, dedup ----
seen, keep = {}, []
for i, p in enumerate(files):
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h not in seen: seen[h] = i; keep.append(i)
print(f"{len(files)} files, {len(files)-len(keep)} exact duplicates removed, {len(keep)} kept")
files = [files[i] for i in keep]; rel = [rel[i] for i in keep]
y = np.array([label_of(r) for r in rel])
X = np.stack([np.asarray(Image.open(p).convert("L").resize((224, 224)), dtype=np.uint8) for p in files])

# ---- groups ----
if a.group_mode == "regex":
    gs = [re.search(a.patient_regex, r) for r in rel]
    bad = [r for r, m in zip(rel, gs) if m is None]
    if bad: sys.exit(f"{len(bad)} paths without a patient id, e.g. {bad[:5]}. Use --inspect / --patient-regex / --group-mode cluster")
    groups = np.array([m.group(1) for m in gs]); unit = "patient identifiers parsed from file paths"
else:
    from torchvision import models as _m
    from sklearn.cluster import KMeans
    net = _m.resnet18(weights="DEFAULT"); net.fc = nn.Identity(); net.eval().to(dev); E = []
    with torch.no_grad():
        for i in range(0, len(X), 64):
            b = torch.from_numpy(X[i:i+64]).float().div(255).sub(0.5).div(0.5).unsqueeze(1).repeat(1, 3, 1, 1)
            E.append(net(b.to(dev)).cpu().numpy())
    groups = KMeans(a.k, n_init=5, random_state=a.seed).fit_predict(np.concatenate(E)).astype(str)
    unit = f"{a.k} appearance clusters (pseudo-patients)"
ug = np.unique(groups)
with open("group_report.txt", "w") as f:
    f.write(f"grouping unit: {unit}\nimages: {len(y)}  groups: {len(ug)}\n")
    f.write(f"cancer images: {int(y.sum())}  non-cancer: {int((1-y).sum())}\n")
    sz = pd.Series(groups).value_counts(); f.write(f"images per group: min {sz.min()} median {int(sz.median())} max {sz.max()}\n")
print(open("group_report.txt").read())

# ---- models ----
class Custom(nn.Module):
    def __init__(s):
        super().__init__(); ch = [1, 32, 64, 128, 256]; L = []
        for i in range(4): L += [nn.Conv2d(ch[i], ch[i+1], 3, padding=1), nn.BatchNorm2d(ch[i+1]), nn.ReLU(), nn.MaxPool2d(2)]
        s.features = nn.Sequential(*L); s.pool = nn.AdaptiveAvgPool2d(1)
        s.cls = nn.Sequential(nn.Flatten(), nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, 2))
    def forward(s, x): return s.cls(s.pool(s.features(x)))
class Rep3(nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x): return s.m(x.repeat(1, 3, 1, 1))
def build(n):
    from torchvision import models
    if n == "custom_cnn": return Custom()
    if n == "resnet18": m = models.resnet18(weights="DEFAULT"); m.fc = nn.Linear(512, 2)
    if n == "efficientnet_b0": m = models.efficientnet_b0(weights="DEFAULT"); m.classifier[1] = nn.Linear(1280, 2)
    return Rep3(m)

def T(idx): return torch.from_numpy(X[idx]).float().div(255).sub(0.5).div(0.5).unsqueeze(1)
@torch.no_grad()
def probs(model, idx, loss=False):
    model.eval(); P, L = [], 0.0
    for i in range(0, len(idx), 128):
        b = idx[i:i+128]; o = model(T(b).to(dev))
        P.append(torch.softmax(o, 1)[:, 1].cpu().numpy())
        if loss: L += nn.functional.cross_entropy(o, torch.from_numpy(y[b]).to(dev), reduction="sum").item()
    return (np.concatenate(P), L / len(idx)) if loss else np.concatenate(P)

def train_nn(name, tr, va, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = build(name).to(dev); lr = a.lr if name == "custom_cnn" else a.lr_pretrained
    opt = torch.optim.Adam(model.parameters(), lr=lr); best, state = 1e9, None
    for ep in range(a.epochs):
        model.train(); perm = np.random.permutation(tr)
        for i in range(0, len(perm), a.bs):
            b = perm[i:i+a.bs]
            if len(b) < 2: continue
            opt.zero_grad()
            nn.functional.cross_entropy(model(T(b).to(dev)), torch.from_numpy(y[b]).to(dev)).backward(); opt.step()
        _, vl = probs(model, va, loss=True)
        if vl < best: best, state = vl, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    x = torch.randn(1, 1, 224, 224, device=dev); model.eval()
    with torch.no_grad():
        for _ in range(5): model(x)
        if dev.type == "cuda": torch.cuda.synchronize()
        t = time.time()
        for _ in range(50): model(x)
        if dev.type == "cuda": torch.cuda.synchronize()
    return model, sum(p.numel() for p in model.parameters()), (time.time() - t) * 20

_hog = None
def hog_all():
    global _hog
    if _hog is None:
        from skimage.feature import hog
        _hog = np.array([hog(np.asarray(Image.fromarray(im).resize((128, 128)), dtype=np.float32) / 255,
                             orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2)) for im in X])
    return _hog

def run_hog(tr, va, te):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    H = hog_all(); sc = StandardScaler().fit(H[tr]); clf = LogisticRegression(max_iter=3000).fit(sc.transform(H[tr]), y[tr])
    f = lambda i: clf.predict_proba(sc.transform(H[i]))[:, 1]
    return f(va), f(te), H.shape[1] + 1, float("nan")

def youden(yv, pv):
    fpr, tpr, thr = roc_curve(yv, pv); return float(thr[np.argmax(tpr - fpr)])
def metrics(yt, p, thr):
    pr = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(yt, pr, labels=[0, 1]).ravel()
    return dict(acc=100*accuracy_score(yt, pr), prec=100*precision_score(yt, pr, zero_division=0),
                rec=100*recall_score(yt, pr), spec=100*tn/(tn+fp), f1=100*f1_score(yt, pr),
                auc=roc_auc_score(yt, p), tp=tp, fp=fp, fn=fn, tn=tn)

# ---- grouped CV ----
rows, preds = [], []
methods = a.methods.split(",")
for fold, (trall, te) in enumerate(GroupKFold(a.folds).split(X, y, groups)):
    assert not set(groups[trall]) & set(groups[te]), "group leakage between train and test!"
    gss = GroupShuffleSplit(1, test_size=0.15, random_state=a.seed + fold)
    i1, i2 = next(gss.split(trall, y[trall], groups[trall])); tr, va = trall[i1], trall[i2]
    assert not set(groups[tr]) & set(groups[va])
    print(f"fold {fold+1}/{a.folds}: train {len(tr)} val {len(va)} test {len(te)}")
    for m in methods:
        if m == "hog_logreg": pv, pt, npar, lat = run_hog(tr, va, te)
        else:
            model, npar, lat = train_nn(m, tr, va, a.seed + fold); pv, pt = probs(model, va), probs(model, te)
        thr = youden(y[va], pv)
        r = dict(method=m, fold=fold+1, thr=thr, params=npar, latency_ms=lat, **metrics(y[te], pt, thr))
        r["acc_at_0.5"] = metrics(y[te], pt, 0.5)["acc"]; rows.append(r)
        preds.append(pd.DataFrame(dict(method=m, fold=fold+1, path=np.array(rel)[te], group=groups[te], y=y[te], prob=pt)))
        print(f"  {m:16s} AUC {r['auc']:.4f} acc {r['acc']:.2f} rec {r['rec']:.2f} spec {r['spec']:.2f} thr {thr:.3f}")

df = pd.DataFrame(rows); df.to_csv("per_fold.csv", index=False)
pd.concat(preds).to_csv("predictions.csv", index=False)
cols = ["acc", "prec", "rec", "spec", "f1", "auc"]
S = df.groupby("method")[cols + ["params", "latency_ms"]].agg(["mean", "std"]); S.to_csv("summary.csv")
names = dict(custom_cnn="Custom CNN", resnet18="ResNet-18", efficientnet_b0="EfficientNet-B0", hog_logreg="HOG + LogReg")
def pm(m, c, d): return f"{S.loc[m,(c,'mean')]:.{d}f} $\\pm$ {S.loc[m,(c,'std')]:.{d}f}"
L = ["\\begin{tabular}{lrrrrrrrr}", "\\toprule",
     "Method & Acc (\\%) & Prec (\\%) & Rec (\\%) & Spec (\\%) & F$_1$ (\\%) & ROC-AUC & Params & Latency (ms)\\\\", "\\midrule"]
for m in methods:
    lat = "--" if np.isnan(S.loc[m, ("latency_ms", "mean")]) else f"{S.loc[m,('latency_ms','mean')]:.2f}"
    L.append(f"{names[m]} & " + " & ".join(pm(m, c, 4 if c == 'auc' else 2) for c in cols) +
             f" & {int(S.loc[m,('params','mean')]):,} & {lat}\\\\".replace(",", "{,}"))
L += ["\\bottomrule", "\\end{tabular}"]
open("results_table.tex", "w").write("\n".join(L))
print(S[[(c, "mean") for c in cols]].round(3).to_string())