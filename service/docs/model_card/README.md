# Model card: MedirAI explainable lesion assessment (bundle `kdv8f_mel_s3`)

Version: service 1.0.0, contract 1.0.0, bundle `kdv8f_mel_s3-20261204T180138Z-1eb12ddd`. Prepared 2026-12-04 at the
end of the Mitacs research internship ("Explainable AI for Enhancing Deep Learning-Enabled Skin Cancer Detection",
Polytechnique Montréal with MedirAI).

## What it is

From one clinical photograph of a skin lesion, the service gives:

1. **A decision:** refer or biopsy recommended (`malignant`) or not flagged (`benign`), at a fixed operating point.
2. **Up to three reasons**, written as clinical phrases. Each says whether it supports or argues against the
   decision.
3. **Review flags:** the model is uncertain, the skin is likely darker than the model is validated on, the photo is
   unlike the training photos, the outline failed, or the reasons fit the decision poorly.
4. **Optionally, a Grad-CAM heatmap.**

## Intended use

- **For:** a clinician (dermatologist or general practitioner) deciding whether a lesion needs referral or biopsy,
  as a second opinion with stated reasons.
- **Not for:** diagnosis; use by patients without a clinician; dermoscopic images; lesions on Fitzpatrick V–VI skin
  (the service flags these); mucosal, nail or scalp lesions; children (not studied).
- **Research model.** It has not been through clinical validation or regulatory clearance. MedirAI handles
  licensing, regulatory status and commercial terms.

## How it works

| Stage | Component |
|---|---|
| Classifier | ResNet50 distilled from a 12-model ensemble, with a melanoma head. Input is 224 px, averaged over 8 flips and rotations, with temperature scaling (T = 0.379) fitted on validation data |
| Operating points | `standard`: malignant if p ≥ 0.633 (sensitivity 0.90 on validation). `melanoma_sensitive`: also malignant if p(melanoma) ≥ 0.658 (melanoma recall ≥ 0.65 on validation) |
| Lesion outline | Clinical UNet, cross-checked by SAM (ViT-B); a quality flag says whether the outline can be trusted |
| Features | Handcrafted asymmetry, border, colour and texture measures, plus three MONET concepts that passed validation |
| Reasons | One-vs-all gradient-boosted trees on the features are a surrogate for the ResNet50. TreeSHAP picks the top 3, grouped by concept, and each becomes a phrase from a validated phrase bank |
| Wording | A language model (default Qwen3-32B) writes the text from the phrases only. A rule verifier checks every claim against its feature (direction, strength, no invented concepts, uncertainty kept); text that fails is replaced by the verified template |
| Scope checks | DINOv2-L embedding: distance from the training data (out-of-scope cut at the validation 95th percentile) and a darker-skin detector trained on SCIN |

**Training data:**

- ISIC Archive clinical close-ups (MILK10k and PAD-UFES-20; MSKCC excluded);
- MRA-MIDAS phone photos;
- Derm7pt clinical photos and the Asan/SNU sets (more melanomas);
- Fitzpatrick17k-C, types I–IV only.

Splits are grouped by lesion and patient. The thresholds and temperature were fitted on validation data only.

## Performance

Source: the final-model report of the research project, fitted and scored 2026-11-13. External sets were scored
**once**, under a pre-registered protocol. AUROC = ranking quality (0.5 = chance, 1 = perfect). ECE = calibration
error.

| Set | Images | AUROC | ECE | Sensitivity / specificity (standard) | Melanoma recall (standard / melanoma-sensitive) |
|---|---|---|---|---|---|
| ISIC clinical close-ups, validation | 673 | 0.924 | 0.020 | 0.90 / 0.80 | 0.51 / 0.71 |
| ISIC clinical close-ups, test | 1,341 | 0.908 | 0.026 | 0.89 / 0.73 | 0.45 / 0.66 |
| MIDAS phone photos, dev-test | 336 | 0.798 | 0.055 | 0.63 / 0.86 | 0.39 / 0.46 |
| ISIC clinical overview (external) | n/a | 0.878 [0.84, 0.91] | 0.051 | n/a | n/a |
| MCR-SL (external) | n/a | 0.803 [0.71, 0.89] | 0.031 | n/a | n/a |
| DDI, all skin types (external) | n/a | 0.694 [0.65, 0.74] | 0.178 | n/a | n/a |
| DDI-2, Asian patients (external) | n/a | 0.755 [0.69, 0.81] | 0.085 | n/a | n/a |

- **Darker skin (DDI by skin type):** AUROC 0.72 on Fitzpatrick I–II, 0.79 on III–IV, **0.54 on V–VI**.
- **Deferral:** sending the 30% least certain cases to a clinician raises accuracy on the rest to 0.935 (ISIC test)
  and 0.796 (MIDAS dev-test).

**Explanations** (ISIC test, 1,341 cases, unless noted):

- **Surrogate fidelity:** the tree surrogate agrees with the ResNet50 on 86.8% of cases (benign 80.7%, malignant
  89.3%). On cases the ResNet50 gets wrong it agrees on 69.9%. When it disagrees, the response says so
  (`surrogate_disagrees`).
- **Validated reasons:** 65.4% of cited reasons use validated concepts and 10.9% partially validated ones. Concepts
  that failed validation are never cited.
- **Verifier pass rate** (measured on the research pipeline, which worded explanations for a 0.5 decision cut and an
  earlier uncertainty cut; the service words them for its own decision and flags, and verifies every response):
  - Qwen3-32B with `hybrid_v1p`: 100% (on the 1,495-case set of its last run).
  - Qwen2.5-7B with `hybrid_fs_v1`: 99.0%.
  - Template: 100%.
- **Independent check:** a 70B judge model (Llama 3.3) rated 85.8% (Qwen3-32B) and 94.4% (template) of explanations
  as fully supported by their inputs. The judge itself wrongly flags about a quarter of known-clean explanations
  (specificity 0.74), so these figures understate support.
- **Wrong predictions:**
  - The model's uncertainty separates right from wrong predictions with AUROC 0.81.
  - Grad-CAM signals do no better than 0.60.
  - About a third of wrong predictions (74 of 216 on the test set) are made confidently. Their explanations read as
    confident too, so the uncertainty flag does not catch them.

## Known limitations and failure modes

- **Darker skin:**
  - Performance on Fitzpatrick V–VI is close to chance (DDI AUROC 0.54).
  - The darker-skin detector catches 82–86% of dark-skin images, and then recommends review by default.
  - It also flags about 23% of the ISIC test images. On an African field-photo set (PASSION) it flagged over 90% of
    type III–IV photos too, so it is cautious, not precise.
- **Phone photos:** wider phone photos score much lower than close-ups (AUROC 0.80 vs 0.91, sensitivity 0.63 vs
  0.89). Capture guidance matters.
- **Melanoma:** standard mode misses about half of melanomas on internal data, which is why `melanoma_sensitive`
  exists.
- **No acral melanomas** in the test data, so performance on palms and soles is unknown.
- **Size and change are not available:** there is no mm calibration in a single photo, so "D" is relative. "E"
  (evolution) needs earlier photos.
- **The reasons explain a surrogate.** The reasons come from an interpretable model of the image classifier, not
  from the classifier itself. Most of a decision can come from image patterns without a clinical name; the response
  then says so (`independent_check_weak`).
- **Heatmaps show location only.** They are weak at signalling errors, so show them only with their caption.
- **The decision threshold is fixed.** It was chosen on research data with a malignant share far above a typical
  clinic's, so positive predictive value in practice will be lower than the specificity figures suggest. Re-check on
  prospective app data (see the operator guide's export) before changing it.

## Privacy and the language model

The language model receives only the number-free concept phrases, for example "Border irregularity: high; supports
the malignant prediction". It never receives the image, scores, capture metadata or patient references, and a test
enforces this. Outside providers (for example Claude through the Anthropic API) can be enabled in configuration;
the same rule applies. Patient and lesion references are stored only as salted hashes. Photos are stored only with
consent and without metadata.

## Maintenance

- **Retraining labels** come only from linked biopsy or follow-up outcomes, never from the model's own output (see
  the operator guide).
- **Prospective test set:** fix the date before looking at the data, and score each new model on it once.
- **Re-check fairness by skin type** after every retrain: the tone-unvalidated rate, and the AUROC by
  clinician-recorded Fitzpatrick type.
