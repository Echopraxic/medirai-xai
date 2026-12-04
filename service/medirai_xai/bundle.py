"""Deployment bundle: every file the service loads, in one folder with a SHA-256 manifest.

    python -m medirai_xai.bundle build --out service/bundle      # from the research repo (run once per model release)
    python -m medirai_xai.bundle verify --bundle /models/bundle  # before deploying; the service also verifies at start

What goes in (and what never does):
  classifier/        kdv8f_mel seed 3 run config + weights (ResNet50 + melanoma head)
  operating_point.json  temperature, standard threshold, melanoma-head threshold (eval/output/stage_c/final_kdv8f_mel_s3)
  segmentation/      clinical fine-tuned UNet + SAM ViT-B (mask-quality flag v1 needs UNet/SAM agreement)
  hf/                pinned snapshots of facebook/dinov2-large (scope, darker-skin rule) and chanwkim/monet (concepts)
  monet_text.npz     MONET text embeddings of the concept prompts, precomputed
  trees/             binary surrogate + ground-truth XGBoost trees and their feature list
  benign_reference.npz  sorted feature values of benign training lesions (no ids), for "higher than most benign"
  explainer.json     strength tertiles, entropy threshold (recomputed for calibrated 8-view probabilities), cite rule
  phrase_bank.csv    phrase bank v3 (feature id -> validation status)
  explanation_features/  faithfulness filter, concept-share model, scope model, darker-skin tone model
NEVER included: the similar-case retrieval banks (training ids and diagnoses), feature tables, splits, images.
"""
import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import REPO

RUN = "narval_stageb_kdv8f_mel_s3_20261030"
MODEL_ID = "kdv8f_mel_s3"
TREES = "trees/output_v1.1_kdv8f_mel_s3"
FEATURES = "features/output/feature_table_v1.1.parquet"
FEATURE_VERSION = "feature_table_v1.1"
PHRASE_BANK = "concepts/output/phrase_bank_v3.csv"
FINAL_REPORT = "eval/output/stage_c/final_kdv8f_mel_s3/final_model_report.json"
UNET = "segmentation/output/unet_r18_clinical/best.pt"
SAM = "uncertaintyNet-main/datasets/sam/sam_vit_b_01ec64.pth"
TONE = "eval/output/interpretability/skin_tone/tone_model_scin_domain.npz"
HF_MODELS = {"dinov2-large": "facebook/dinov2-large", "monet": "chanwkim/monet"}
UNCERTAIN_QUANTILE = 0.75     # C6 operating point: 25% of validation cases are "uncertain"


def sha256(path, n=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n] if n else h.hexdigest()


def binary_entropy(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def entropy_threshold(tta_scores, temperature):
    """Validation 75th percentile of the entropy of the probability the service computes (8-view TTA margin / T).
    The research trees used single-view probabilities (threshold 0.634 there); applied to calibrated TTA
    probabilities that cut-off would call only 9% of validation cases uncertain instead of 25%."""
    z = np.load(tta_scores, allow_pickle=True)
    p = 1 / (1 + np.exp(-z["v2_val_margin"] / temperature))
    return float(np.quantile(binary_entropy(p), UNCERTAIN_QUANTILE))


def hf_snapshot(repo_id):
    base = Path.home() / ".cache/huggingface/hub" / ("models--" + repo_id.replace("/", "--"))
    ref = (base / "refs/main").read_text().strip()
    return base / "snapshots" / ref, ref


def monet_text_embeddings(monet_dir):
    import torch
    from transformers import AutoProcessor, CLIPModel
    sys.path.insert(0, str(REPO / "concepts"))
    from monet_concepts import CONCEPTS, REFERENCE, text_embedding
    model = CLIPModel.from_pretrained(monet_dir).eval()
    proc = AutoProcessor.from_pretrained(monet_dir)
    with torch.no_grad():
        names = [k for k, (_, qa) in CONCEPTS.items() if not qa]
        emb = np.stack([text_embedding(model, proc, CONCEPTS[k][0]) for k in names])
        ref = text_embedding(model, proc, REFERENCE)
    return names, emb, ref


def build(out):
    import pandas as pd
    out = Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists; remove it first (bundles are immutable)")
    run = REPO / "uncertaintyNet-main/output" / RUN / "run"
    (out / "classifier").mkdir(parents=True)
    for f in ("config.json", "checkpoint_best_val.pth.tar"):
        shutil.copy2(run / f, out / "classifier" / f)

    rep = json.loads((REPO / FINAL_REPORT).read_text())
    op = {"id": f"{MODEL_ID}/T{rep['temperature']:.4f}/std{rep['threshold_standard']:.4f}"
                f"/mel{rep['threshold_melanoma_head']:.4f}",
          "temperature": rep["temperature"], "threshold_standard": rep["threshold_standard"],
          "threshold_melanoma_head": rep["threshold_melanoma_head"], "tta_views": 8,
          "rule_standard": "p = sigmoid(mean 8-view logit margin / T); malignant if p >= threshold_standard "
                           "(sensitivity 0.90 on split-v2 validation)",
          "rule_melanoma_sensitive": "also malignant if p(melanoma) >= threshold_melanoma_head "
                                     "(melanoma recall >= 0.65 on split-v2 validation)",
          "source": FINAL_REPORT}
    (out / "operating_point.json").write_text(json.dumps(op, indent=1))

    (out / "segmentation").mkdir()
    shutil.copy2(REPO / UNET, out / "segmentation/unet_clinical.pt")
    shutil.copy2(REPO / SAM, out / "segmentation/sam_vit_b.pth")

    revisions = {}
    for name, repo_id in HF_MODELS.items():
        snap, rev = hf_snapshot(repo_id)
        shutil.copytree(snap, out / "hf" / name, symlinks=False)
        revisions[repo_id] = rev
    names, emb, ref = monet_text_embeddings(out / "hf/monet")
    np.savez(out / "monet_text.npz", names=np.array(names), emb=emb.astype(np.float32), ref=ref.astype(np.float32))

    trees = REPO / TREES
    (out / "trees").mkdir()
    for f in ("binary_surrogate.json", "binary_gt.json", "features_used.json"):
        shutil.copy2(trees / f, out / "trees" / f)
    feats = json.loads((trees / "features_used.json").read_text())
    table = pd.read_parquet(REPO / FEATURES)
    benign = table[(table.split == "train") & (table.label == 0)]
    np.savez(out / "benign_reference.npz", **{f: np.sort(benign[f].dropna().to_numpy()) for f in feats})

    sys.path.insert(0, str(REPO / "explain"))
    from module import CITE_RULE, MODULE_VERSION
    thr = entropy_threshold(run / "tta_scores.npz", rep["temperature"])
    (out / "explainer.json").write_text(json.dumps({
        "strength_thresholds_val": json.loads((trees / "treeshap_summary.json").read_text())["strength_thresholds_val"],
        "entropy_threshold": thr,
        "entropy_basis": "validation 75th percentile of the entropy of calibrated 8-view probabilities "
                         f"({RUN}/tta_scores.npz, T from {FINAL_REPORT})",
        "cite_rule": CITE_RULE, "module": MODULE_VERSION}, indent=1))
    shutil.copy2(REPO / PHRASE_BANK, out / "phrase_bank.csv")

    art = REPO / "eval/output/interpretability" / RUN / "artifacts"
    (out / "explanation_features").mkdir()
    for f in ("not_cited.json", "concept_model.json", "scope_model.npz"):
        shutil.copy2(art / f, out / "explanation_features" / f)
    shutil.copy2(REPO / TONE, out / "explanation_features/tone_model.npz")

    created = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    weights = sha256(out / "classifier/checkpoint_best_val.pth.tar")
    meta = {"bundle_id": f"{MODEL_ID}-{created}-{weights[:8]}", "created": created, "model_id": MODEL_ID,
            "run": RUN, "weights_sha256": weights, "feature_version": FEATURE_VERSION,
            "phrase_bank": Path(PHRASE_BANK).stem, "hf_revisions": revisions, "trees": TREES,
            "licence_note": "Research model; licences and commercial terms are handled by MedirAI."}
    (out / "BUNDLE.json").write_text(json.dumps(meta, indent=1))
    write_manifest(out)
    print(f"bundle {meta['bundle_id']} -> {out}")
    return meta


def write_manifest(out):
    files = sorted(p for p in Path(out).rglob("*") if p.is_file() and p.name != "MANIFEST.json")
    manifest = {p.relative_to(out).as_posix(): sha256(p) for p in files}
    (Path(out) / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))


def verify(bundle):
    """Raise if any file is missing, extra or changed since the bundle was built."""
    b = Path(bundle)
    manifest = json.loads((b / "MANIFEST.json").read_text())
    present = {p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file() and p.name != "MANIFEST.json"}
    missing, extra = set(manifest) - present, present - set(manifest)
    changed = [k for k in manifest if k in present and sha256(b / k) != manifest[k]]
    if missing or extra or changed:
        raise RuntimeError(f"bundle {b} fails verification: missing {sorted(missing)[:5]}, extra {sorted(extra)[:5]}, "
                           f"changed {changed[:5]}")
    return json.loads((b / "BUNDLE.json").read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").add_argument("--out", required=True)
    sub.add_parser("verify").add_argument("--bundle", required=True)
    a = ap.parse_args()
    build(a.out) if a.cmd == "build" else print(json.dumps(verify(a.bundle), indent=1))
