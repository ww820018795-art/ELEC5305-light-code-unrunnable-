# -*- coding: utf-8 -*-
"""
AST FastCV — 5-fold CV only, outputs aligned with traditional baseline.

- Auto dataset discovery: data/* with audio/ + *.csv
- Or manual: --dataset esc50,urban8k
- Robust CSV parsing: filename / label / fold with heuristics
- Feature cache: results/ast_<dataset>/features_ast.npz  (X: [N, 527])
- Classifier: auto (N>20k -> logreg; else linear_svm) / logreg / linear_svm / rbf_svm
- Folds: official 'fold' if exists; else stratified folds
- Exclude: --exclude esc50,tau2022 ; always exclude {'fsd50k'}

Outputs for each dataset:
    results/ast_<dataset>/
        features_ast.npz         # AST Feature Cache
        confusion_5fold.png      # 5-fold total confusion matrix
        metrics_5fold.xlsx       # Each fold + mean/variance

Usage:
  python code/run_ast_fastcv.py
  python code/run_ast_fastcv.py --dataset esc50,urban8k
"""

import os, glob, argparse, random
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
from tqdm import tqdm
import librosa
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC, SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

import matplotlib.pyplot as plt

MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"

# ---------------- Dataset helpers ----------------
FNAME_COL_PRIORITY = ("fname", "filename", "slice_file_name",
                      "path", "file", "wav", "wav_path")
LABEL_COL_PRIORITY = ("scene_label", "event_label", "labels",
                      "category", "label", "class", "target",
                      "Class", "classID")
FOLD_COL_PRIORITY  = ("fold", "Fold", "cv_fold", "kfold")


def discover_datasets(data_root: Path) -> Dict[str, Dict[str, Path]]:
    """Scan data/*/audio + a csv to form a dataset list."""
    found = {}
    for sub in sorted([p for p in data_root.iterdir() if p.is_dir()]):
        audio_dir = sub / "audio"
        if not audio_dir.is_dir():
            continue

        preferred = sub / f"{sub.name}.csv"
        if preferred.is_file():
            csv_path = preferred
        else:
            csvs = list(sub.glob("*.csv"))
            if not csvs:
                continue
            if len(csvs) == 1:
                csv_path = csvs[0]
            else:
                csv_path = None
                for cand in [f"{sub.name}.csv", "esc50.csv", "UrbanSound8K.csv",
                             "TAU2022.csv", "fsd50k.csv", "urban8k.csv"]:
                    if (sub / cand).is_file():
                        csv_path = sub / cand
                        break
                if csv_path is None:
                    csv_path = csvs[0]

        found[sub.name] = {"audio_dir": audio_dir, "csv_path": csv_path}
    return found


def read_csv_dataset(audio_dir: str, csv_path: str):
    """
    Read dataset CSV and return:
        files:   list of absolute paths
        y:       int labels
        classes: list of class names
        folds:   np.ndarray or None
    """
    T = pd.read_csv(csv_path)

    # filename column
    fname_col = next((c for c in FNAME_COL_PRIORITY if c in T.columns), None)
    if fname_col is None:
        fname_col = T.columns[0]

    # label column（启发式兜底）
    label_col = next((c for c in LABEL_COL_PRIORITY if c in T.columns), None)
    if label_col is None:
        cand = [
            c for c in T.columns
            if any(k in c.lower() for k in ["label", "class", "scene"])
        ]
        if not cand:
            raise ValueError(
                f"No suitable label column found in {csv_path}. "
                f"Columns: {list(T.columns)}"
            )
        cand.sort(
            key=lambda c: pd.Series(T[c].astype(str), dtype="object").nunique(),
            reverse=True,
        )
        label_col = cand[0]

    # fold column（可选）
    fold_col = next((c for c in FOLD_COL_PRIORITY if c in T.columns), None)

    # resolve audio paths（自动补 .wav，递归查找）
    files = []
    for fn in T[fname_col].astype(str):
        if not any(fn.lower().endswith(ext) for ext in [".wav", ".flac", ".mp3"]):
            cand = os.path.join(audio_dir, fn + ".wav")
            if os.path.isfile(cand):
                fn = fn + ".wav"
        p = os.path.join(audio_dir, fn)
        if os.path.isfile(p):
            files.append(p)
            continue
        hits = glob.glob(os.path.join(audio_dir, "**", Path(fn).name), recursive=True)
        if not hits:
            raise FileNotFoundError(f"Audio not found relative to {audio_dir}: {fn}")
        files.append(hits[0])

    # labels -> ids
    y_text = T[label_col].astype(str).tolist()
    classes = sorted(pd.Series(y_text, dtype="object").unique().tolist())
    if len(classes) < 2:
        raise ValueError(f"Label column '{label_col}' has only one class in {csv_path}.")
    cls2id = {c: i for i, c in enumerate(classes)}
    y = np.array([cls2id[c] for c in y_text], dtype=np.int32)

    folds = None
    if fold_col is not None:
        folds = np.array(T[fold_col].astype(int).values, dtype=np.int64)

    return files, y, classes, folds


def resolve_paths(name: str, project_root: Path):
    """Return (audio_dir, csv_path, out_dir) for dataset <name>."""
    data_root = project_root / "data" / name
    audio_dir = data_root / "audio"
    csv_path = data_root / f"{name}.csv"
    if not csv_path.is_file():
        csvs = list(data_root.glob("*.csv"))
        if not csvs:
            raise FileNotFoundError(f"No CSV found in {data_root}")
        csv_path = csvs[0]
    out_dir = project_root / f"results/ast_{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return audio_dir, csv_path, out_dir


# ---------------- Audio -> AST logits (527-d) ----------------
def load_wav_16k_mono(path, target_sr=16000):
    y, _ = librosa.load(path, sr=target_sr, mono=True)
    return y.astype(np.float32)


@torch.no_grad()
def ast_logits_for_clip(x_16k: np.ndarray, extractor, model, device: str) -> np.ndarray:
    inputs = extractor(
        x_16k,
        sampling_rate=16000,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    out = model(**inputs)
    logits = out.logits.squeeze(0).detach().cpu().numpy()
    return logits.astype(np.float32)


def build_ast_features(files, extractor, model, device: str) -> np.ndarray:
    feats = []
    for p in tqdm(files, desc="AST logits"):
        x = load_wav_16k_mono(p, 16000)
        feats.append(ast_logits_for_clip(x, extractor, model, device))
    return np.vstack(feats)


# ---------------- Folds ----------------
def longtail_safe_folds(y: np.ndarray, n_splits: int, seed: int = 5305):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [te for _, te in skf.split(np.zeros_like(y), y)]


def official_or_stratified_folds(
    y: np.ndarray, folds_col: np.ndarray | None, n_splits=5, seed=5305
):
    if folds_col is not None:
        uniq = sorted(np.unique(folds_col))
        return [np.where(folds_col == u)[0] for u in uniq]
    return longtail_safe_folds(y, n_splits=n_splits, seed=seed)


# ---------------- Classifier factory ----------------
def make_clf(mode: str, pca_dim: int, n_samples: int, n_features: int):
    steps = [("scaler", StandardScaler())]

    # 可选 PCA（默认关闭）
    if pca_dim and pca_dim > 0:
        upper = max(1, min(n_samples, n_features) - 1)
        use_dim = min(pca_dim, upper)
        if use_dim > 0:
            steps.append(
                ("pca", PCA(n_components=use_dim, whiten=True, random_state=5305))
            )

    if mode == "auto":
        mode = "logreg" if n_samples > 20000 else "linear_svm"

    if mode == "logreg":
        steps.append(
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    solver="saga",
                    n_jobs=-1,
                    C=2.0,
                    multi_class="multinomial",
                ),
            )
        )
    elif mode == "linear_svm":
        steps.append(("clf", LinearSVC(C=1.0)))
    elif mode == "rbf_svm":
        steps.append(("svm", SVC(C=10.0, kernel="rbf", gamma="scale")))
    else:
        raise ValueError(f"Unknown clf mode: {mode}")

    return Pipeline(steps)


# ---------------- 5-fold: confusion_5fold.png + metrics_5fold.xlsx ----------------
def plot_confusion(cm: np.ndarray, classes: List[str], png_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fig.tight_layout()
    fig.savefig(png_path, dpi=200)
    plt.close(fig)
    print(f"[INFO] 5-fold confusion figure saved to: {png_path.name}")


def run_cv(
    X: np.ndarray,
    y: np.ndarray,
    classes: List[str],
    out_dir: Path,
    folds_idx,
    clf_mode: str,
    pca_dim: int,
):
    n = len(y)
    clf = make_clf(clf_mode, pca_dim, n_samples=n, n_features=X.shape[1])

    idx_all = np.arange(n)
    accs, f1s = [], []
    cm_sum = np.zeros((len(classes), len(classes)), dtype=np.int64)

    for k, te in enumerate(folds_idx, 1):
        tr = np.setdiff1d(idx_all, te)
        if len(te) == 0 or len(tr) == 0:
            print(f"[WARN] Fold {k} skipped (empty).")
            continue

        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])

        acc = accuracy_score(y[te], pred)
        f1 = f1_score(y[te], pred, average="macro")
        cm = confusion_matrix(y[te], pred, labels=np.arange(len(classes)))
        cm_sum += cm
        accs.append(acc)
        f1s.append(f1)

        print(f"[Fold {k}] Acc={acc:.4f}  MacroF1={f1:.4f}")

    # 1) 总混淆矩阵图
    png_path = out_dir / "confusion_5fold.png"
    plot_confusion(cm_sum, classes, png_path, title="Confusion Matrix (5-fold sum)")

    # 2) 准确率表（和 traditional 一样格式）
    results_df = pd.DataFrame(
        {"Fold": list(range(1, len(accs) + 1)), "Accuracy": accs, "Macro-F1": f1s}
    )
    summary_df = pd.DataFrame(
        {
            "Metric": ["Mean", "Std"],
            "Accuracy": [float(np.mean(accs)), float(np.std(accs))],
            "Macro-F1": [float(np.mean(f1s)), float(np.std(f1s))],
        }
    )
    xlsx_path = out_dir / "metrics_5fold.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        results_df.to_excel(writer, index=False, sheet_name="PerFold")
        summary_df.to_excel(writer, index=False, sheet_name="Summary")
    print(f"[INFO] 5-fold metrics saved to: {xlsx_path.name}")


# ---------------- Orchestration / CLI ----------------
def main():
    parser = argparse.ArgumentParser("AST FastCV (5-fold only)")
    parser.add_argument(
        "--dataset",
        type=str,
        default="auto",
        help="auto or comma list, e.g., esc50,urban8k",
    )
    parser.add_argument("--cache_npz", type=str, default="features_ast.npz")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--pca_dim", type=int, default=0, help="Optional PCA dims (default 0=off)"
    )
    parser.add_argument(
        "--clf",
        type=str,
        default="auto",
        choices=["auto", "logreg", "linear_svm", "rbf_svm"],
    )
    parser.add_argument(
        "--subsample_per_class",
        type=int,
        default=0,
        help="Optional per-class subsampling (0 = off)",
    )
    parser.add_argument(
        "--exclude",
        type=str,
        default="",
        help="Comma list to exclude datasets, e.g. esc50,tau2022",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    data_root = project_root / "data"

    # collect datasets
    if args.dataset.strip().lower() == "auto":
        discovered = discover_datasets(data_root)
        if not discovered:
            raise RuntimeError(f"No valid datasets found under {data_root}")
        dataset_list = list(discovered.keys())
    else:
        dataset_list = [s.strip() for s in args.dataset.split(",") if s.strip()]

    # exclude list + 强制排除 fsd50k
    ex_list = {s.strip().lower() for s in args.exclude.split(",") if s.strip()}
    auto_excludes = {"fsd50k"}
    dataset_list = [
        d for d in dataset_list if d.lower() not in ex_list.union(auto_excludes)
    ]

    print(f"[INFO] Filtered datasets: {dataset_list}")

    # device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")

    # load AST once
    print("[INFO] Loading AST model & extractor ...")
    extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    model = AutoModelForAudioClassification.from_pretrained(MODEL_ID)
    model.to(device)
    model.eval()

    for name in dataset_list:
        try:
            audio_dir, csv_path, out_dir = resolve_paths(name, project_root)
            cache_path = out_dir / args.cache_npz

            print("\n" + "=" * 70)
            print(f"[INFO] DATASET : {name}")
            print(f"[INFO] Audio   : {audio_dir.relative_to(project_root)}")
            print(f"[INFO] CSV     : {csv_path.relative_to(project_root)}")
            print("=" * 70)

            files, y, classes, folds_col = read_csv_dataset(
                str(audio_dir), str(csv_path)
            )

            # optional subsample
            if args.subsample_per_class and args.subsample_per_class > 0:
                N = args.subsample_per_class
                rng = np.random.default_rng(5305)
                keep = []
                for cid in range(len(classes)):
                    idxs = np.where(y == cid)[0]
                    if len(idxs) > N:
                        idxs = rng.choice(idxs, size=N, replace=False)
                    keep.append(idxs)
                keep = np.sort(np.concatenate(keep))
                files = [files[i] for i in keep]
                y = y[keep]
                print(f"[INFO] Subsampled per class to {N}: total {len(files)}")

            # load or build AST features
            X = None
            if cache_path.is_file():
                try:
                    X = np.load(cache_path, mmap_mode="r")["X"]
                    if X.shape[0] != len(files):
                        print(
                            "[WARN] Cache size mismatch, rebuilding AST features ..."
                        )
                        X = None
                    else:
                        print(
                            f"[INFO] Loaded cached features: "
                            f"{cache_path.relative_to(project_root)}  shape={X.shape}"
                        )
                except Exception as e:
                    print(f"[WARN] Failed to read cache ({e}), rebuilding ...")
                    X = None

            if X is None:
                X = build_ast_features(files, extractor, model, device)
                np.savez_compressed(cache_path, X=X.astype(np.float32))
                print(
                    f"[INFO] Saved feature cache to: "
                    f"{cache_path.relative_to(project_root)}  shape={X.shape}"
                )

            # folds
            folds_idx = official_or_stratified_folds(
                y, folds_col, n_splits=args.folds, seed=5305
            )

            # classifier mode
            clf_mode = (
                args.clf
                if args.clf != "auto"
                else ("logreg" if len(y) > 20000 else "linear_svm")
            )

            # run 5-fold CV
            run_cv(
                X,
                y,
                classes,
                out_dir=out_dir,
                folds_idx=folds_idx,
                clf_mode=clf_mode,
                pca_dim=args.pca_dim,
            )

        except Exception as e:
            print(f"[ERROR] Dataset {name} failed: {e}")


if __name__ == "__main__":
    np.random.seed(5305)
    random.seed(5305)
    torch.manual_seed(5305)
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    main()
