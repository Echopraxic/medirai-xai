# Integration guide for app developers

This guide covers how the MedirAI app calls the explainable lesion service and what to show clinicians from the
response. The machine-readable contract is `GET /openapi.json` and the JSON Schemas in [`service/schema/`](../../schema).
This page explains how to use them.

The app never calls the service directly: requests go through MedirAI's API gateway, which authenticates the user.
Paths below are relative to wherever the gateway routes them.

## The contract and how it changes

- Everything is under `/v1`. Every response carries `contract_version` (semver, now `1.0.0`).
- Within `/v1`, changes are **additive only**: fields and enum values may be added. Nothing is renamed, removed or
  given a new meaning.
- **Ignore fields you don't know.** If an enum value is unknown (for example a new review reason), show the text and
  treat the case as review recommended.
- A breaking change is served under `/v2`, and `/v1` keeps running next to it.
- Requests are strict: an unknown field in `options` is rejected with `422`, so typos fail loudly.
- The model can change without the contract changing. `versions.bundle_id` identifies the model behind each answer.
  Store it with your record.

## Assess a photograph: `POST /v1/predict`

Multipart form with two parts:

- `image` (required): JPEG or PNG, at most 20 MB, shorter side at least 128 px. A close-up photograph of one lesion,
  centred. Rotation from the phone's EXIF tag is applied, then all metadata is dropped.
- `options` (optional): a JSON string.

```bash
curl -X POST https://<gateway>/xai/v1/predict \
  -F image=@lesion.jpg \
  --form-string 'options={
    "mode": "standard",
    "language": "en",
    "audience": "general_practitioner",
    "include": ["heatmap"],
    "client_request_id": "app-7f3c",
    "capture": {
      "consent_storage": true, "consent_training": true,
      "fitzpatrick": 3, "device": "Pixel 8", "body_site": "back",
      "photo_type": "clinical_closeup",
      "patient_ref": "<your opaque patient id>", "lesion_ref": "<your opaque lesion id>",
      "captured_at": "2027-03-02T14:05:00Z"
    }}'
```

| Option | Values | Default |
|---|---|---|
| `mode` | `standard` (refers at 90% sensitivity on validation data), `melanoma_sensitive` (also refers when the melanoma score is high; catches more melanomas, refers more benign lesions) | the service's configured default (`standard`) |
| `language` | `en`, `fr` (French explanations come from the verified template only) | `en` |
| `audience` | `dermatologist`, `general_practitioner` (wording and glossary depth) | `dermatologist` |
| `include` | `["heatmap"]` to get the attention map | `[]` |
| `client_request_id` | your own id, echoed back | none |
| `capture.consent_storage` | patient agreed that MedirAI may keep the photo | `false`: the photo is not kept |
| `capture.consent_training` | patient agreed to its use in improving the model (needs `consent_storage`) | `false` |
| `capture.fitzpatrick` | clinician-assessed skin type, 1–6 | none |
| `capture.patient_ref`, `lesion_ref` | your opaque ids. The service stores only a salted hash, which links later photos and biopsy results of the same lesion. Never send names, health-card numbers or dates of birth | none |
| other `capture` fields | `device`, `body_site`, `photo_type`, `captured_at` | none |

Capture metadata is stored with the audit record, and it is **never** sent to a language model.

### Response (abridged)

```json
{
  "contract_version": "1.0.0",
  "request_id": "824862baf4504ed7bb95ac91b3aae9fb",
  "client_request_id": "app-7f3c",
  "created_at": "2026-12-04T18:06:22+00:00",
  "prediction": {
    "label": "malignant",
    "confidence_band": "high",
    "mode": "standard",
    "operating_point_id": "kdv8f_mel_s3/T0.3793/std0.6332/mel0.6580",
    "flagged_by": ["malignancy_score"]
  },
  "review": {"recommended": true, "reasons": ["out_of_scope", "independent_check_weak"]},
  "scope": {"in_scope": false, "tone_unvalidated": false, "outline_reliable": true, "mask_quality": "ok"},
  "explanation": {
    "language": "en",
    "audience": "general_practitioner",
    "summary": "The model predicts malignant with high confidence. The evidence is mixed. ...",
    "uncertainty_note": "This image differs from the images the model was trained on, so ... it should be reviewed by a clinician. ...",
    "reasons": [
      {"feature_id": "T_monet_ulceration_crust", "concept": "texture/surface", "direction": "supports",
       "strength": "strong", "evidence": "validated",
       "text": "Amount of ulceration or crust is high (much higher than in most benign lesions); this strongly supports the malignant prediction."},
      {"feature_id": "C_frac_black", "concept": "color", "direction": "argues_against",
       "strength": "weak", "evidence": "validated",
       "text": "Share of black areas is low (much lower than in most benign lesions); this weakly argues against the malignant prediction."}
    ],
    "limitations": "Features are measured from an automatic lesion outline on a single clinical photograph. ...",
    "glossary": ["Texture: how uniform the surface of the lesion looks in the photograph; ..."],
    "text": "<the whole explanation as plain display text>",
    "verified": true,
    "generator": {"backend": "openai", "model": "Qwen/Qwen3-32B", "prompt_version": "hybrid_v1p",
                  "evaluated": true, "fallback_used": false, "attempts": []}
  },
  "heatmap": {"png_base64": "iVBORw0KGgo...",
              "caption": "Where the image model looked most. It shows location, not a reason; it is not an outline of the lesion."},
  "versions": {"bundle_id": "kdv8f_mel_s3-20261204T180138Z-1eb12ddd", "...": "..."},
  "audit": {"p_malignant": 0.9111, "entropy": 0.3001, "...": "..."},
  "data": {"image_stored": true, "eligible_for_training": true}
}
```

### Display rules

These rules come from what the research found. They are part of the integration, not just style.

1. **Show the decision as words.**
   - `prediction.label`: `malignant` means "referral or biopsy recommended". `benign` means "not flagged", which is
     not a diagnosis of benign.
   - Show `confidence_band` (low / moderate / high) as words.
   - **Never show a percentage or probability.** The `audit` block is for logging and quality assurance only. Never
     display it.
2. **Show the darker-skin warning first.** If `scope.tone_unvalidated` is true, put a visible warning *above* the
   decision and the reasons. The model is not validated on Fitzpatrick V–VI skin and performs close to chance there.
   The explanation's `uncertainty_note` repeats this in words.
3. **Make review prominent.** If `review.recommended` is true, show that the case should be reviewed by a clinician
   before anyone acts on it. `review.reasons` lists every signal present, including ones that did not trigger review
   under the current policy:

   | Reason | Meaning | Suggested wording |
   |---|---|---|
   | `uncertain` | The model is unsure (high entropy) | "The model is uncertain about this lesion." |
   | `tone_unvalidated` | Likely darker skin, where the model is not validated | "Not validated for darker skin types." |
   | `out_of_scope` | The photo is unlike the training photos (framing, body area, not a lesion close-up) | "This photo differs from the photos the model was trained on." |
   | `outline_unreliable` | The automatic lesion outline may be inaccurate (`scope.mask_quality` is `review` or `fail`; about 60% of research test photos), so outline-based reasons such as asymmetry and border are less reliable. In the rare case that no outline could be made at all, no reasons are given and review is always recommended | "The lesion outline is approximate; shape and border reasons are less certain." When there are no reasons: "The lesion could not be outlined; retake the photo, centred and closer." |
   | `surrogate_disagrees` | The interpretable model that produces the reasons disagrees with the image model | "The reasons may not reflect this decision." |
   | `independent_check_weak` | The reasons account for little of the decision | "Most of this decision comes from image patterns without a clinical name." |

4. **Show reasons with their direction.**
   - Each reason either `supports` or `argues_against` the decision. Show both kinds; the ones that argue against are
     useful. Use `text` as given.
   - Optionally mark `evidence`. `validated` and `partial` mean the feature's clinical meaning was checked against
     expert labels. `unvalidated` and `image_property` mean it was not, or that it describes the photo rather than a
     clinical sign.
   - When `reasons` is empty (no outline could be made), show `explanation.summary`, which says why.
5. **Keep the heatmap secondary.**
   - It is off unless requested. Always show `heatmap.caption` with it.
   - The heatmap shows *where* the model looked, not *why*. In the research, heatmap-based signals were weak at
     picking out wrong predictions (error-detection AUROC 0.46–0.60, against 0.81 for the model's own uncertainty).
6. **Show the limitations and glossary.** `explanation.limitations` should be reachable from the result screen, for
   example behind a "limitations" link. `glossary` defines the terms used.
7. **Use `explanation.text`** if you want one block of display text: it is summary, note, reasons, limitations and
   glossary, in that order.
8. **French:** `language: "fr"` returns the verified French template. `explanation.verified` is `null` for French,
   because the rule verifier runs on English only. The template it comes from is verified.

`generator.fallback_used: true` means the language model was unavailable, or its text failed a check, so the
verified template text was used. The content is still checked. Don't show this field to users; it is for MedirAI's
monitoring.

## Clinician feedback: `POST /v1/feedback`

Send this when the clinician rates the reasons or records a decision. It can be sent more than once for the same
request.

```json
{
  "request_id": "824862baf4504ed7bb95ac91b3aae9fb",
  "reasons": [{"feature_id": "T_monet_ulceration_crust", "rating": "agree"},
              {"feature_id": "C_frac_black", "rating": "disagree"}],
  "explanation_helpful": true,
  "clinician_decision": "biopsy",
  "clinician_impression": "malignant",
  "comment": "free text, no patient identifiers"
}
```

`rating`: `agree`, `disagree` or `unsure`. `clinician_decision`: `biopsy`, `excision`, `refer`, `monitor`,
`reassure` or `other`. Response: `{"ok": true, "linked_predictions": 1}`. An unknown `request_id` gives
`404 unknown_request_id`.

Feedback is used to judge the explanations. It is **never** used as a training label.

## Biopsy outcome: `POST /v1/outcome`

Send this when histopathology (or a clinical follow-up result) comes back. Link it either to one prediction by
`request_id`, or to every photo of the lesion by `lesion_ref`. Outcomes are the only source of training labels.

```json
{
  "lesion_ref": "<the same opaque lesion id sent at capture>",
  "malignant": true,
  "category": "bcc",
  "diagnosis_text": "nodular basal cell carcinoma",
  "source": "histopathology",
  "report_date": "2027-03-20"
}
```

`category`: `melanoma`, `bcc`, `scc`, `other_malignant`, `nevus`, `seborrheic_keratosis` or `other_benign`.
`source`: `histopathology` (default) or `clinical_follow_up`. Response: `{"ok": true, "linked_predictions": 2}`.
`404 not_found` means no prediction matches.

## Health: `GET /v1/health`

`200` with `"status": "ok"` when the service is ready. `503` with `"status": "loading"` for the first minutes after a
start, or `"status": "error"` if the models failed to load.

## Errors

Errors raised by the service have one shape: `{"error": {"code": "...", "message": "..."}}`. The exception is a malformed JSON body on `/v1/feedback` or `/v1/outcome`, which gets FastAPI's standard `422` body (`{"detail": [...]}`).

| HTTP | `code` | When | What the app should do |
|---|---|---|---|
| 400 | `invalid_image` | Not a decodable image, or smaller than 128 px | Ask for a new photo |
| 400 | `invalid_request` | A reference was sent but the service has no salt configured; an outcome without `request_id` or `lesion_ref` | Fix the request; tell MedirAI operations |
| 404 | `unknown_request_id`, `not_found` | Feedback or outcome for a prediction that doesn't exist | Check the id |
| 413 | `image_too_large` | Over 20 MB | Downscale before upload (longest side ≥ 768 px is enough) |
| 415 | `unsupported_media_type` | The upload is not `image/*` | Send JPEG or PNG |
| 422 | `invalid_options` (predict), or FastAPI's validation body (feedback, outcome) | Unknown field or invalid value | Fix the request |
| 503 | `not_ready` | Models still loading or failed | Retry with backoff; show "assessment unavailable" |

## Photo guidance for the capture screen

The model was trained on clinical close-ups. It is noticeably weaker on wider phone photos (see the model card).
Tell users to:

- take the photo with the lesion centred and filling about a third of the frame;
- keep it in focus;
- use even light and no flash glare;
- take one lesion per photo;
- not take dermoscopic photos (the model was not trained on them).
