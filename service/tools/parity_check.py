"""Parity of the service pipeline with the research outputs, on split-v2 TEST images (never a locked set).

The cached 768 px images are the research pipeline's input, so they go to Vision.run directly (preprocess is the
step that produced them). Compared per image:
  8-view logit margin       vs <run>/tta_scores.npz v2_test_margin           (tolerance 0.05)
  handcrafted features      vs features/output/feature_table_v1.1.parquet    (relative 2%, ignoring tiny values)
  MONET concept features    vs the same table                                (absolute 0.005; embeddings were float16)
  mask-quality flag         vs the table's mask_quality
  top-3 concept feature ids vs trees/<...>/explanation_inputs.jsonl          (research decision rule: p >= 0.5)

    python service/tools/parity_check.py --images uncertaintyNet-main/datasets_768/ISIC_clinical --n 8
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from medirai_xai.config import REPO  # noqa: E402
from medirai_xai.pipeline import Vision  # noqa: E402

RUN = REPO / "uncertaintyNet-main/output/narval_stageb_kdv8f_mel_s3_20261030/run"
TREES = REPO / "trees/output_v1.1_kdv8f_mel_s3"


def main(opts):
    bundle = Path(opts.bundle)
    tta = np.load(RUN / "tta_scores.npz", allow_pickle=True)
    margin = dict(zip(tta["v2_test_ids"], tta["v2_test_margin"]))
    table = pd.read_parquet(REPO / "features/output/feature_table_v1.1.parquet").set_index("isic_id")
    inputs = {}
    for line in open(TREES / "explanation_inputs.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["split"] == "test":
            inputs[r["isic_id"]] = r
    feats = json.loads((TREES / "features_used.json").read_text())
    ids = [i for i in margin if i in table.index and i in inputs][: opts.n]
    vision = Vision(bundle, opts.device)
    sys.path.insert(0, str(REPO / "explain"))
    from module import Explainer
    ex = Explainer.from_bundle(bundle)
    rows = []
    for i in ids:
        img = Image.open(Path(opts.images) / f"{i}.jpg").convert("RGB")
        v = vision.run(img)
        hand = [f for f in feats if not f.split("_")[1] == "monet"]
        rel = []
        if v["features"]:
            for f in hand:
                a, b = v["features"][f], table.loc[i, f]
                if abs(b) > 1e-3:
                    rel.append(abs(a - b) / abs(b))
        monet = [abs(v["features"][f] - table.loc[i, f]) for f in feats if "monet" in f] if v["features"] else []
        research = inputs[i]["llm_input"]["top_concepts"]
        p_single = inputs[i]["llm_input"]["probability_malignant"]
        top = []
        if v["features"]:
            pay = ex.payload(v["features"], {"p_malignant": p_single, "entropy_of_expected": 0.0})
            top = [c["feature_id"] for c in pay["top_concepts"]]
        rows.append({"isic_id": i, "margin_diff": abs(v["classifier"]["margin"] - margin[i]),
                     "feature_rel_diff_max": max(rel) if rel else None,
                     "feature_rel_diff_median": float(np.median(rel)) if rel else None,
                     "monet_abs_diff_max": max(monet) if monet else None,
                     "mask_flag": v["mask_quality"], "mask_flag_research": table.loc[i, "mask_quality"],
                     "top3_same": top == [c["feature_id"] for c in research]})
    df = pd.DataFrame(rows)
    print(df.to_string())
    ok = {"margin": bool((df.margin_diff < 0.05).all()),
          "features": bool((df.feature_rel_diff_median.fillna(0) < 0.02).all()),
          "monet": bool((df.monet_abs_diff_max.fillna(0) < 0.005).all()),
          "mask_flag": bool((df.mask_flag == df.mask_flag_research).all()),
          "top3": bool(df.top3_same.all())}
    print(json.dumps(ok))
    out = REPO / "service/data/parity_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"checks": ok, "rows": rows}, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--bundle", default=str(REPO / "service/bundle"))
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--device", default="auto")
    main(ap.parse_args())
