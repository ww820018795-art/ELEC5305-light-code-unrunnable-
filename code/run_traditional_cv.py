# -*- coding: utf-8 -*-
"""
Traditional feature baseline (ESC-50 + urban8k only).

- Feature: MFCC(Δ/Δ²) + ZCR + Spectral Centroid + Spectral Rolloff
- Classifier: SVM (RBF) + StandardScaler
- Evaluation:
    1) Stratified 5-fold CV
       -> confusion_5fold.png (Confusion Matrix)
       -> metrics_5fold.xlsx  (Per fold + mean/variance)
    2) Random subset evaluation
       -> subset_eval/confusion_subset_report.xlsx
       -> subset_eval/train_subset_predictions.csv
"""

import os
import glob
import argparse
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# Excel 报表
from openpyxl import Workbook
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.styles import Font, Alignment
from openpyxl.formatting.rule import ColorScaleRule

# 画图
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Feature extraction
# ------------------------------------------------------------
def extract_features(
    path: str,
    sr: int = 16000,
    n_mfcc: int = 20,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    roll_percent: float = 0.95,
) -> np.ndarray:
    """Return clip-level feature vector (mean+std of frame features)."""
    y, fs = librosa.load(path, sr=sr, mono=True)
    hop = int(hop_ms / 1000 * sr)
    win = int(frame_ms / 1000 * sr)

    # ===== MFCC =====
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=n_mfcc,
        hop_length=hop, n_fft=win
    )

    # ===== 动态设置 delta 的 width，避免 width > 帧数 =====
    T = mfcc.shape[1]  # 帧数
    if T >= 3:
        # 取不超过 T 的最大奇数，且最多 9
        width = min(9, T if T % 2 == 1 else T - 1)
        # 再保险一下，至少 3
        width = max(3, width)

        mfcc_delta = librosa.feature.delta(
            mfcc, order=1, width=width, mode="interp"
        )
        mfcc_delta2 = librosa.feature.delta(
            mfcc, order=2, width=width, mode="interp"
        )
    else:
        # 帧数太少，delta 本来也不可靠，直接用 0 占位
        mfcc_delta = np.zeros_like(mfcc)
        mfcc_delta2 = np.zeros_like(mfcc)

    mfcc_mu, mfcc_sd = mfcc.mean(axis=1), mfcc.std(axis=1)
    d1_mu, d1_sd = mfcc_delta.mean(axis=1), mfcc_delta.std(axis=1)
    d2_mu, d2_sd = mfcc_delta2.mean(axis=1), mfcc_delta2.std(axis=1)

    # ===== 其他谱特征 =====
    zcr = librosa.feature.zero_crossing_rate(
        y, frame_length=win, hop_length=hop
    )[0]
    spec_cent = librosa.feature.spectral_centroid(
        y=y, sr=sr, hop_length=hop, n_fft=win
    )[0]
    spec_roll = librosa.feature.spectral_rolloff(
        y=y, sr=sr, roll_percent=roll_percent,
        hop_length=hop, n_fft=win
    )[0]

    feat = np.hstack([
        mfcc_mu, mfcc_sd,
        d1_mu, d1_sd,
        d2_mu, d2_sd,
        zcr.mean(), zcr.std(),
        spec_cent.mean(), spec_cent.std(),
        spec_roll.mean(), spec_roll.std(),
    ])
    return feat.astype(np.float32)


# ------------------------------------------------------------
# Dataset helpers
# ------------------------------------------------------------
FNAME_COL_PRIORITY = (
    "fname", "filename", "slice_file_name",
    "path", "file", "wav", "wav_path"
)
LABEL_COL_PRIORITY = (
    "labels", "category", "label",
    "class", "target", "Class", "classID"
)


def read_csv_dataset(audio_dir: str, csv_path: str) -> Tuple[List[str], np.ndarray, List[str]]:
    """
    Read dataset CSV and return file list, integer labels, and class names.
    Accepts diverse column names for filename/label.
    """
    T = pd.read_csv(csv_path)

    # filename column
    fname_col = None
    for c in FNAME_COL_PRIORITY:
        if c in T.columns:
            fname_col = c
            break
    if fname_col is None:
        fname_col = T.columns[0]

    # label column
    label_col = None
    for c in LABEL_COL_PRIORITY:
        if c in T.columns:
            label_col = c
            break
    if label_col is None:
        raise ValueError(f"No label-like column found in {csv_path}.")

    # resolve paths
    files = []
    for fn in T[fname_col].astype(str):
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
    classes = sorted(pd.unique(y_text).tolist())
    cls2id = {c: i for i, c in enumerate(classes)}
    y = np.array([cls2id[c] for c in y_text], dtype=np.int32)
    return files, y, classes


def resolve_dataset_paths(name: str, project_root: Path) -> Tuple[Path, Path, Path]:
    """
    Return (audio_dir, csv_path, out_dir) for 'esc50' or 'urban8k'.
    """
    key = name.lower()
    if key == "esc50":
        folder = "esc50"
    elif key in ("urban8k", "bdli", "urban8k2"):   # 防止你手滑拼写
        folder = "urban8k"
    else:
        raise ValueError(f"Unsupported dataset: {name}. Only esc50 / urban8k allowed.")

    data_root = project_root / "data" / folder
    audio_dir = data_root / "audio"

    csv_path = data_root / f"{folder}.csv"
    if not csv_path.is_file():
        csvs = list(data_root.glob("*.csv"))
        if not csvs:
            raise FileNotFoundError(f"No CSV found in {data_root}")
        csv_path = csvs[0]

    out_dir = project_root / f"results/traditional_{folder}"
    return audio_dir, csv_path, out_dir


# ------------------------------------------------------------
# Excel helpers (for subset confusion)
# ------------------------------------------------------------
def _autofit_and_freeze(ws, n_header_rows=1, n_header_cols=1):
    ws.freeze_panes = ws.cell(row=n_header_rows + 1, column=n_header_cols + 1)
    for col in ws.columns:
        max_len = 0
        col_letter = col[0].column_letter
        for cell in col:
            val = str(cell.value) if cell.value is not None else ""
            max_len = max(max_len, len(val))
        ws.column_dimensions[col_letter].width = min(max(10, max_len + 2), 40)


def _write_df(ws, df: pd.DataFrame, title: str):
    ws["A1"] = title
    ws["A1"].font = Font(bold=True)
    ws["A1"].alignment = Alignment(horizontal="left", vertical="center")
    start_row = 3
    for r_idx, row in enumerate(
        dataframe_to_rows(df.reset_index().rename(columns={"index": ""}),
                          index=False, header=True),
        start=start_row,
    ):
        for c_idx, value in enumerate(row, start=1):
            ws.cell(row=r_idx, column=c_idx, value=value)
    for cell in ws[start_row]:
        cell.font = Font(bold=True)
    for r in range(start_row, ws.max_row + 1):
        ws.cell(row=r, column=1).font = Font(bold=True)
    _autofit_and_freeze(ws, n_header_rows=2, n_header_cols=1)


def _add_colorscale(ws):
    if ws.max_row < 4 or ws.max_column < 3:
        return
    first_data_row = 4
    first_data_col = 2
    coord = (
        f"{ws.cell(first_data_row, first_data_col).coordinate}:"
        f"{ws.cell(ws.max_row, ws.max_column).coordinate}"
    )
    rule = ColorScaleRule(
        start_type="min",
        start_color="F5F5F5",
        mid_type="percentile",
        mid_value=50,
        mid_color="FFE599",
        end_type="max",
        end_color="63BE7B",
    )
    ws.conditional_formatting.add(coord, rule)


def save_subset_confusion_report(cm: np.ndarray, classes: list, xlsx_path: Path):
    """
    只给 subset evaluation 用的 Excel：
    confusion_subset_report.xlsx
    """
    cm_df = pd.DataFrame(cm, index=classes, columns=classes)
    colsum = cm_df.sum(axis=0).replace(0, np.nan)
    pct_df = cm_df.divide(colsum, axis=1) * 100.0
    pct_df = pct_df.fillna(0.0).round(1)

    wb = Workbook()
    ws1 = wb.active
    ws1.title = "Counts"
    _write_df(ws1, cm_df, title="Confusion Matrix (Counts)")
    _add_colorscale(ws1)

    ws2 = wb.create_sheet("Percent_by_col")
    _write_df(ws2, pct_df, title="Confusion Matrix (Column-wise %)")
    _add_colorscale(ws2)

    wb.save(xlsx_path)
    print(f"[INFO] Subset Excel report saved to: {xlsx_path.name}")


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


def stratified_5fold_eval(
    X: np.ndarray,
    y: np.ndarray,
    classes: List[str],
    out_dir: Path,
    random_state: int = 5305,
):
    """
    Stratified 5-fold CV.
    输出:
        - confusion_5fold.png
        - metrics_5fold.xlsx
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    accs, f1s = [], []
    cm_sum = np.zeros((len(classes), len(classes)), dtype=np.int64)

    for fold, (tr, te) in enumerate(skf.split(X, y), 1):
        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("svm", SVC(C=10.0, kernel="rbf", gamma="scale")),
            ]
        )
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])

        acc = accuracy_score(y[te], pred)
        f1 = f1_score(y[te], pred, average="macro")
        cm = confusion_matrix(y[te], pred, labels=np.arange(len(classes)))
        cm_sum += cm
        accs.append(acc)
        f1s.append(f1)

        print(f"[Fold {fold}] Acc={acc:.4f}  MacroF1={f1:.4f}")

    # 混淆矩阵图
    png_path = out_dir / "confusion_5fold.png"
    plot_confusion(cm_sum, classes, png_path, title="Confusion Matrix (5-fold sum)")

    # 准确率表
    results_df = pd.DataFrame(
        {"Fold": list(range(1, 6)), "Accuracy": accs, "Macro-F1": f1s}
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
# Subset evaluation (outputs kept)
# ------------------------------------------------------------
def subset_evaluation(
    X: np.ndarray,
    y: np.ndarray,
    classes: List[str],
    files: List[str],
    out_dir: Path,
    dataset_name: str,
    subset_classes: int = 10,
    subset_clips_per_class: int = 5,
    subset_repeats: int = 10,
    random_state: int = 5305,
):
    """
    子集评估:
      - 在全数据上训练一个 SVM
      - 多次随机抽若干类别 + 每类若干条做评估

    输出:
      - subset_eval/confusion_subset_report.xlsx
      - subset_eval/train_subset_predictions.csv
    """
    rng = np.random.default_rng(random_state)

    # train SVM on all clips
    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", SVC(C=10.0, kernel="rbf", gamma="scale")),
        ]
    )
    clf.fit(X, y)
    print("[INFO] Full-dataset SVM trained for subset evaluation.")

    n_classes = len(classes)
    K = min(subset_classes, n_classes)

    all_true, all_pred = [], []
    pred_rows = []

    for sid in range(1, subset_repeats + 1):
        chosen_cls = rng.choice(n_classes, size=K, replace=False)
        for cls_idx in chosen_cls:
            idxs = np.where(y == cls_idx)[0]
            if len(idxs) == 0:
                continue
            n_pick = min(subset_clips_per_class, len(idxs))
            sample_idxs = rng.choice(idxs, size=n_pick, replace=False)
            for i in sample_idxs:
                xi = X[i : i + 1]
                yi = int(y[i])
                yhat = int(clf.predict(xi)[0])

                all_true.append(yi)
                all_pred.append(yhat)

                pred_rows.append(
                    {
                        "subset_id": sid,
                        "dataset": dataset_name,
                        "file": os.path.basename(files[i]),
                        "true_label": classes[yi],
                        "pred_label": classes[yhat],
                        "correct": int(yi == yhat),
                    }
                )

    if not all_true:
        print("[WARN] No samples collected in subset evaluation; skipping.")
        return

    subset_dir = out_dir / "subset_eval"
    subset_dir.mkdir(parents=True, exist_ok=True)

    used_classes = sorted(set(all_true) | set(all_pred))
    used_names = [classes[i] for i in used_classes]
    cm = confusion_matrix(all_true, all_pred, labels=used_classes)

    # Excel confusion
    xlsx_path = subset_dir / "confusion_subset_report.xlsx"
    save_subset_confusion_report(cm, used_names, xlsx_path)

    # per-clip predictions
    pred_df = pd.DataFrame(pred_rows)
    csv_path = subset_dir / "train_subset_predictions.csv"
    pred_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    acc = float(np.mean(pred_df["correct"]))
    print(f"[INFO] Subset evaluation accuracy = {acc:.4f}")
    print(f"[INFO] Subset predictions saved to: {csv_path.name}")


# ------------------------------------------------------------
# Main CLI
# ------------------------------------------------------------
def build_features(files: List[str], feat_kwargs: dict) -> np.ndarray:
    feats = []
    for p in tqdm(files, desc="Extracting features"):
        feats.append(extract_features(p, **feat_kwargs))
    return np.vstack(feats)


def run_one_dataset(name: str, args, feat_kwargs):
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    audio_dir, csv_path, out_dir = resolve_dataset_paths(name, project_root)

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / args.cache_npz

    print("\n" + "=" * 70)
    print(f"[INFO] DATASET : {name}")
    print(f"[INFO] Audio   : {audio_dir.relative_to(project_root)}")
    print(f"[INFO] CSV     : {csv_path.relative_to(project_root)}")
    print("=" * 70)

    files, y, classes = read_csv_dataset(str(audio_dir), str(csv_path))

    # build or load features
    X = None
    if cache_path.is_file():
        try:
            X = np.load(cache_path)["X"]
            if X.shape[0] != len(files):
                print("[WARN] Cache size mismatch with file list, rebuilding features ...")
                X = None
        except Exception as e:
            print(f"[WARN] Failed to load cache ({e}), rebuilding ...")
            X = None
    if X is None:
        X = build_features(files, feat_kwargs)
        np.savez_compressed(cache_path, X=X)
        print(f"[INFO] Saved feature cache to: {cache_path.relative_to(project_root)}")

    # 1) 5-fold CV
    stratified_5fold_eval(X, y, classes, out_dir=out_dir, random_state=args.random_seed)

    # 2) subset evaluation
    subset_evaluation(
        X,
        y,
        classes,
        files,
        out_dir=out_dir,
        dataset_name=name,
        subset_classes=args.subset_classes,
        subset_clips_per_class=args.subset_clips_per_class,
        subset_repeats=args.subset_repeats,
        random_state=args.random_seed,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Traditional baseline (ESC-50 + urban8k) "
        "with 5-fold CV + random subset evaluation."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="esc50,urban8k",
        help="Comma list: esc50,urban8k (default: both).",
    )
    parser.add_argument(
        "--cache_npz",
        type=str,
        default="features_traditional.npz",
        help="Feature cache filename inside each result folder.",
    )
    # feature knobs
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--n_mfcc", type=int, default=20)
    parser.add_argument("--frame_ms", type=float, default=25.0)
    parser.add_argument("--hop_ms", type=float, default=10.0)
    parser.add_argument("--roll_percent", type=float, default=0.95)

    # subset evaluation knobs
    parser.add_argument(
        "--subset_classes",
        type=int,
        default=10,
        help="Number of classes per random subset (default: 10)",
    )
    parser.add_argument(
        "--subset_clips_per_class",
        type=int,
        default=5,
        help="Clips per class in each subset (default: 5)",
    )
    parser.add_argument(
        "--subset_repeats",
        type=int,
        default=10,
        help="How many random subsets to draw (default: 10)",
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        default=5305,
        help="Random seed (default: 5305)",
    )

    args = parser.parse_args()

    # 解析数据集列表，只允许 esc50 / urban8k
    user_list = [s.strip() for s in args.dataset.split(",") if s.strip()]
    dataset_list = []
    for name in user_list:
        key = name.lower()
        if key == "esc50":
            dataset_list.append("esc50")
        elif key in ("urban8k", "bdli"):
            dataset_list.append("urban8k")
        else:
            raise ValueError(
                f"Unsupported dataset '{name}'. Only 'esc50' and 'urban8k' are allowed."
            )

    print(f"[INFO] Will run datasets: {dataset_list}")

    feat_kwargs = dict(
        sr=args.sr,
        n_mfcc=args.n_mfcc,
        frame_ms=args.frame_ms,
        hop_ms=args.hop_ms,
        roll_percent=args.roll_percent,
    )

    for name in dataset_list:
        run_one_dataset(name, args, feat_kwargs)


if __name__ == "__main__":
    main()
