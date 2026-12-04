"""Turn the store into a training-ready split (a NEW split version; never merged into split v2's val or test).

    python -m medirai_xai.export --store /data/medirai_xai --out /exports/app_v1 --test_from 2027-07-01

Rules:
  - only predictions with consent_training (which implies consent_storage) and a stored image;
  - the label comes ONLY from a linked outcome (histopathology preferred over clinical follow-up), never from the
    model's prediction or a clinician's feedback, so the model is never trained on its own output;
  - one row per image; cases with conflicting outcomes are dropped and counted;
  - grouping by patient (hashed patient_ref), else lesion, else the single image, so one patient never sits in two
    splits;
  - every group with an image captured on or after --test_from is the prospective test set ("test_prospective"):
    fix that date before anyone looks at the data, and score it once per final model (as the locked sets);
  - the rest is split 85/15 train/val by a hash of the group (stable when the export is re-run with more data).
Output: <out>/app_split.csv (columns as splits/*.csv: isic_id, label, split, source, ...), <out>/images/<isic_id>.jpg,
<out>/export_report.json. The folder must not exist (exports are immutable versions).
"""
import argparse
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

import pandas as pd

VAL_SHARE = 0.15


def group_split(group, val_share=VAL_SHARE):
    h = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if h < val_share else "train"


def labelled(db):
    preds = pd.read_sql("SELECT request_id, created_at, captured_at, image_path, patient_key, lesion_key, fitzpatrick,"
                        " device, body_site, photo_type, bundle_id FROM predictions WHERE consent_training=1 AND "
                        "image_path IS NOT NULL", db)
    outs = pd.read_sql("SELECT request_id, lesion_key, malignant, category, source FROM outcomes", db)
    by_req = outs[outs.request_id.notna()].drop(columns="lesion_key")
    by_les = outs[outs.lesion_key.notna()].drop(columns="request_id")
    a = preds.merge(by_req, on="request_id", how="inner")
    b = preds.merge(by_les, on="lesion_key", how="inner")
    m = pd.concat([a, b], ignore_index=True)
    m["rank"] = (m.source != "histopathology").astype(int)          # histopathology first
    top = m[m["rank"] == m.groupby("request_id")["rank"].transform("min")]
    bad = set(top.groupby("request_id").malignant.nunique().loc[lambda s: s > 1].index)
    first = top.drop_duplicates("request_id")
    return first[~first.request_id.isin(bad)].reset_index(drop=True), len(bad), len(preds)


def export(store, out, test_from):
    store, out = Path(store), Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists; exports are immutable, choose a new version folder")
    db = sqlite3.connect(store / "medirai_xai.sqlite3")
    rows, n_conflict, n_consented = labelled(db)
    rows["group_id"] = rows.patient_key.fillna(rows.lesion_key).fillna("img_" + rows.request_id)
    when = pd.to_datetime(rows.captured_at.fillna(rows.created_at), utc=True, format="ISO8601")
    prospective = set(rows.loc[when >= pd.Timestamp(test_from, tz="UTC"), "group_id"])
    rows["split"] = [("test_prospective" if g in prospective else group_split(g)) for g in rows.group_id]
    rows["isic_id"] = "APP_" + rows.request_id
    rows["label"] = rows.malignant.astype(int)
    rows["source"] = "app"
    rows["diagnosis_3"] = rows.category
    cols = ["isic_id", "label", "split", "source", "group_id", "diagnosis_3", "fitzpatrick", "device", "body_site",
            "photo_type", "created_at", "captured_at", "bundle_id"]
    (out / "images").mkdir(parents=True)
    for r in rows.itertuples():
        shutil.copy2(store / r.image_path, out / "images" / f"{r.isic_id}.jpg")
    rows[cols].to_csv(out / "app_split.csv", index=False)
    report = {"consented_with_image": n_consented, "exported": len(rows), "dropped_conflicting_outcomes": n_conflict,
              "test_from": str(test_from), "by_split": rows.split.value_counts().to_dict(),
              "malignant_by_split": rows.groupby("split").label.sum().to_dict(),
              "fitzpatrick_by_split": rows.groupby(["split", "fitzpatrick"]).size().rename(
                  lambda t: f"{t[0]}|{t[1]}").to_dict()}
    (out / "export_report.json").write_text(json.dumps(report, indent=1, default=int))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test_from", required=True, help="ISO date; groups with images on/after it are the prospective "
                                                       "test set. Fix it before looking at the data.")
    a = ap.parse_args()
    print(json.dumps(export(a.store, a.out, a.test_from), indent=1, default=int))
