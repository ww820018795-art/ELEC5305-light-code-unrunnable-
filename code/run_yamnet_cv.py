# -*- coding: utf-8 -*-
"""
YAMNet FastCV — 5-fold cross-validation on pretrained embeddings (ESC-50 / urban8k / etc.)

Features:
- Auto dataset discovery (data/* with audio/ + *.csv) or manual comma list
- Robust CSV parsing:
    * filename column priority: ["fname","filename","slice_file_name","path","file","wav","wav_path"]
    * label   column priority:  ["scene_label","event_label","labels","category","label","class","target","Class","classID"]
- Audio → YAMNet (16 kHz mono) → frame embeddings (1024-d) → clip-level [mean | std] (2048-d)
- Feature cache: results/yamnet_<dataset>/features_yamnet.npz
- Classifier: auto (N > 20k → logistic regression; otherwise linear SVM)
              or explicit: logreg / linear_svm / rbf_svm
- Optional PCA with automatic cap to <= min(n_samples, n_features) - 1
- Long-tail-safe folds (no tiny-class deletion)
- Optional per-class subsampling (for quick sanity runs)

Outputs for each dataset <name>:
    results/yamnet_<name>/
        features_yamnet.npz   # cached YAMNet features
        confusion_5fold.png   # 5-fold summed confusion matrix
        metrics_5fold.xlsx    # per-fold metrics + mean/std

Usage:
    python code/run_yamnet_fastcv.py
    python code/run_yamnet_fastcv.py --dataset esc50,urban8k
"""

import os
import glob
import argparse
import random
from pathlib import Path
from typing import List, Tuple, Dict
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm

# Audio & YAMNet
import librosa
import tensorflow as tf
import tensorflow_hub as hub

# ML
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC, SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# Plotting
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# Dataset helpers
# ------------------------------------------------------------
FNAME_COL_PRIORITY = (
    "fname", "filename", "slice_file_name",
    "path", "file", "wav", "wav_path"
)
LABEL_COL_PRIORITY = (
    "scene_label", "event_label", "labels", "category", "label",
    "class", "target", "Class", "classID"
)


def discover_datasets(data_root: Path) -> Dict[str, Dict[str, Path]]:
    """
    Discover datasets under data/* that have an audio/ subdir and at least one CSV.
    """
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
            if len(csvs) == 0:
                continue
            elif len(csvs) == 1:
                csv_path = csvs[0]
            else:
                csv_path = None
                for cand in [
                    f"{sub.name}.csv",
                    "esc50.csv",
                    "UrbanSound8K.csv",
                    "TAU2022.csv",
                    "fsd50k.csv",
                    "urban8k.csv",
                ]:
                    if (sub / cand).is_file():
                        csv_path = sub / cand
                        break
                if csv_path is None:
                    csv_path = csvs[0]

        found[sub.name] = {"audio_dir": audio_dir, "csv_path": csv_path}
    return found


def read_csv_dataset(audio_dir: str, csv_path: str) -> Tuple[List[str], np.ndarray, List[str]]:
    """
    Parse a CSV and resolve audio paths + labels.

    Returns:
        files:   list of audio file paths (absolute)
        y:       integer labels, shape [N]
        classes: list of class names in index order
    """
    T = pd.read_csv(csv_path)

    # filename column
    fname_col = next((c for c in FNAME_COL_PRIORITY if c in T.columns), None)
    if fname_col is None:
        fname_col = T.columns[0]

    # label column (priority list + heuristic fallback)
    label_col = next((c for c in LABEL_COL_PRIORITY if c in T.columns), None)
    if label_col is None:
        cand = [
            c
            for c in T.columns
            if any(k in c.lower() for k in ["label", "class", "scene"])
            and 2
            <= pd.Series(T[c].astype(str), dtype="object").nunique()
            <= min(len(T) - 1, 1000)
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

    # resolve audio paths (auto-complete .wav + recursive search)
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
    nuniq = pd.Series(y_text, dtype="object").nunique()
    if nuniq < 2:
        raise ValueError(
            f"Label column '{label_col}' has only one class in {csv_path}."
        )

    classes = sorted(pd.Series(y_text, dtype="object").unique().tolist())
    cls2id = {c: i for i, c in enumerate(classes)}
    y = np.array([cls2id[c] for c in y_text], dtype=np.int32)

    return files, y, classes


# ------------------------------------------------------------
# YAMNet feature extraction
# ------------------------------------------------------------
@tf.function(jit_compile=False)
def _yamnet_forward(model, wav_1d):
    """Call YAMNet once. Returns (scores, embeddings, spectrogram)."""
    return model(wav_1d)


def load_wav_16k_mono(path: str, target_sr: int = 16000) -> np.ndarray:
    """Load audio as mono 16 kHz float32."""
    y, _ = librosa.load(path, sr=target_sr, mono=True)
    return y.astype(np.float32)


def yamnet_clip_feature(waveform: np.ndarray, model) -> np.ndarray:
    """
    Convert a 1D mono waveform into a 2048-D clip embedding:
      [mean(embeddings) || std(embeddings)]
    """
    if not isinstance(waveform, tf.Tensor):
        waveform = tf.convert_to_tensor(waveform, dtype=tf.float32)
    scores, embeddings, _ = _yamnet_forward(model, waveform)
    E = embeddings.numpy()  # [T, 1024]
    feat = np.hstack([E.mean(axis=0), E.std(axis=0)]).astype(np.float32)
    return feat


def build_yamnet_features(files: List[str], model) -> np.ndarray:
    feats = []
    for p in tqdm(files, desc="YAMNet embeddings"):
        wav = load_wav_16k_mono(p, 16000)
        feats.append(yamnet_clip_feature(wav, model))
    return np.vstack(feats)


# ------------------------------------------------------------
# Folds: long-tail-safe stratified CV
# ------------------------------------------------------------
def longtail_safe_folds(y: np.ndarray, n_splits: int, seed: int = 5305):
    """
    Long-tail-safe stratified folds:
    - Large classes: standard StratifiedKFold
    - Very small classes: put all samples in a single fold (no deletion)
    """
    random.seed(seed)
    np.random.seed(seed)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    cls2idx = defaultdict(list)
    for i, c in enumerate(y):
        cls2idx[c].append(i)

    folds = [set() for _ in range(n_splits)]
    for idxs in cls2idx.values():
        idxs = np.array(idxs)
        if len(idxs) >= n_splits:
            for k, (_, te) in enumerate(
                skf.split(np.zeros(len(idxs)), np.zeros(len(idxs))
            )):
                folds[k].update(idxs[te])
        else:
            k = random.randint(0, n_splits - 1)
            folds[k].update(idxs)

    return [np.array(sorted(list(s))) for s in folds]


# ------------------------------------------------------------
# Classifier factory
# ------------------------------------------------------------
def make_clf(mode: str, pca_dim: int, n_samples: int, n_features: int) -> Pipeline:
    """
    Build a sklearn Pipeline:
        StandardScaler -> (optional PCA) -> classifier
    """
    steps = [("scaler", StandardScaler())]

    # auto-cap PCA to a legal range
    pca_eff = 0
    if pca_dim and pca_dim > 0:
        upper = max(1, min(n_samples, n_features) - 1)
        pca_eff = min(pca_dim, upper)
    if pca_eff > 0:
        print(
            f"[INFO] PCA using n_components={pca_eff} "
            f"(requested {pca_dim}, features={n_features}, samples={n_samples})"
        )
        steps.append(
            ("pca", PCA(n_components=pca_eff, whiten=True, random_state=5305))
        )
    elif pca_dim and pca_dim > 0:
        print("[INFO] PCA disabled (requested > min(n,f)-1).")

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


# ------------------------------------------------------------
# 5-fold CV: confusion_5fold.png + metrics_5fold.xlsx
# ------------------------------------------------------------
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
    n_folds: int,
    clf_mode: str,
    pca_dim: int,
):
    """
    Run long-tail-safe stratified K-fold CV on YAMNet features.
    """
    n = len(y)
    folds_idx = longtail_safe_folds(y, n_splits=n_folds, seed=5305)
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

        print(f"[Fold {k}] Acc={acc:.4f}  Macro-F1={f1:.4f}")

    # 1) summed confusion matrix figure
    png_path = out_dir / "confusion_5fold.png"
    plot_confusion(cm_sum, classes, png_path, title="Confusion Matrix (5-fold sum)")

    # 2) per-fold metrics + summary (same format as traditional/AST)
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


# ------------------------------------------------------------
# Orchestration / CLI
# ------------------------------------------------------------
def resolve_paths(name: str, project_root: Path) -> Tuple[Path, Path, Path]:
    """
    Map a dataset name to (audio_dir, csv_path, out_dir).
    """
    data_root = project_root / "data" / name
    audio_dir = data_root / "audio"
    csv_path = data_root / f"{name}.csv"
    if not csv_path.is_file():
        csvs = list(data_root.glob("*.csv"))
        if not csvs:
            raise FileNotFoundError(f"No CSV found in {data_root}")
        csv_path = csvs[0]
    out_dir = project_root / f"results/yamnet_{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return audio_dir, csv_path, out_dir


def main():
    parser = argparse.ArgumentParser("YAMNet FastCV (5-fold only)")
    parser.add_argument(
        "--dataset",
        type=str,
        default="auto",
        help="auto or comma list, e.g., esc50,urban8k",
    )
    parser.add_argument(
        "--cache_npz",
        type=str,
        default="features_yamnet.npz",
        help="Feature cache filename inside each result folder.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Number of CV folds (default: 5).",
    )
    parser.add_argument(
        "--pca_dim",
        type=int,
        default=64,
        help="Optional PCA dimension (0 = off, default: 64).",
    )
    parser.add_argument(
        "--clf",
        type=str,
        default="auto",
        choices=["auto", "logreg", "linear_svm", "rbf_svm"],
        help="Classifier type (default: auto).",
    )
    parser.add_argument(
        "--subsample_per_class",
        type=int,
        default=0,
        help="Optional per-class subsampling (0 = off).",
    )
    parser.add_argument(
        "--exclude",
        type=str,
        default="",
        help="Comma list of dataset names to exclude, e.g. fsd50k,tau2022",
    )
    args = parser.parse_args()

    # Optional: keep TF oneDNN behaviour explicit
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "1")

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

    # exclude list + always skip some heavy ones if desired
    ex_list = {s.strip().lower() for s in args.exclude.split(",") if s.strip()}
    auto_excludes = {"fsd50k", "tau2022"}
    all_ex = ex_list.union(auto_excludes)
    dataset_list = [d for d in dataset_list if d.lower() not in all_ex]

    print(f"[INFO] Filtered datasets: {dataset_list}")

    # load YAMNet once
    print("[INFO] Loading YAMNet from TF-Hub ...")
    yamnet = hub.load("https://tfhub.dev/google/yamnet/1")

    for name in dataset_list:
        try:
            audio_dir, csv_path, out_dir = resolve_paths(name, project_root)
            cache_path = out_dir / args.cache_npz

            print("\n" + "=" * 70)
            print(f"[INFO] DATASET : {name}")
            print(f"[INFO] Audio   : {audio_dir.relative_to(project_root)}")
            print(f"[INFO] CSV     : {csv_path.relative_to(project_root)}")
            print("=" * 70)

            files, y, classes = read_csv_dataset(str(audio_dir), str(csv_path))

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

            # load or build feature cache
            X = None
            if cache_path.is_file():
                try:
                    X = np.load(cache_path, mmap_mode="r")["X"]
                    if X.shape[0] != len(files):
                        print(
                            "[WARN] Cache size mismatch, rebuilding YAMNet features ..."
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
                X = build_yamnet_features(files, yamnet)
                np.savez_compressed(cache_path, X=X.astype(np.float32))
                print(
                    f"[INFO] Saved feature cache to: "
                    f"{cache_path.relative_to(project_root)}  shape={X.shape}"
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
                n_folds=args.folds,
                clf_mode=clf_mode,
                pca_dim=args.pca_dim,
            )

        except Exception as e:
            print(f"[ERROR] Dataset {name} failed: {e}")


if __name__ == "__main__":
    main()
