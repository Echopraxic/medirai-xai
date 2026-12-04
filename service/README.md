# MedirAI explainable lesion service: operator guide

This service takes one photograph of a skin lesion and returns four things:

- a refer/not-flagged decision;
- a short explanation that has been checked against the model's inputs;
- review flags that say when a clinician should look before anyone acts;
- an optional heatmap.

It also records clinician feedback and biopsy outcomes, so consented cases can become training data later.

App developers should read the [integration guide](docs/integration/README.md). The [model card](docs/model_card/README.md) covers what the model can and cannot do.

> **There is no authentication in this service.** MedirAI's API gateway must authenticate every caller. Bind the
> service to a private address (the compose file binds `127.0.0.1:8080`), and never expose it to the internet or to
> the app directly.

## What runs

| Container | What it does | GPU memory (approx.) |
|---|---|---|
| `xai` | Image pipeline: classifier (ResNet50, 8-view test-time augmentation), lesion outline (UNet + SAM), image features, MONET concepts, DINOv2 scope and skin-tone checks, tree explainer, verifier, template, store | ~3.5 GB of weights; reserve 6 GB+ |
| `llm-primary` (profile `qwen32b`) | vLLM OpenAI-compatible server for Qwen3-32B in bf16 (writes the explanation text) | ~65 GB weights: needs an 80 GB GPU |
| `llm-secondary` (profile `qwen7b`) | vLLM server for Qwen2.5-7B-Instruct in bf16 | ~15 GB weights: fits a 24–48 GB GPU |

One VM runs the vision service and **one** local model, chosen by profile to fit its GPU. The configured chain lists
both models. The one not running shows `"status": "unreachable"` in `/v1/health` and is skipped, so requests do not
wait on it.

A request walks the language-model chain in order. If a model is down, times out, or writes text that fails the
rule verifier, the next model is tried. The verified template is always the last resort, so the service gives an
explanation even with no language model running. French explanations always come from the template.

## Deploy

1. **Build the model bundle** (once per model version, on a machine with the research repository and its outputs):

   ```bash
   cd service
   python -m medirai_xai.bundle build --out /srv/medirai/bundle
   python -m medirai_xai.bundle verify --bundle /srv/medirai/bundle     # SHA-256 of every file against MANIFEST.json
   ```

   The bundle (~3.3 GB) holds:

   - classifier weights;
   - the operating point;
   - the trees;
   - the outline models;
   - DINOv2 and MONET weights, pinned by revision;
   - the phrase bank;
   - the explanation artefacts.

   It holds no images and no training-case embeddings. Copy the folder to the VM as it is. The service verifies the
   manifest at start-up and refuses to start if anything changed.

2. **Check parity** on a few images where the research outputs are known (optional, recommended after a rebuild):

   ```bash
   python service/tools/parity_check.py --images <folder of split-v2 test images> --bundle /srv/medirai/bundle
   ```

   All checks should report `true`:

   - the classifier margin matches to within 0.0005;
   - the features are identical;
   - the MONET concepts and mask flags match;
   - the top-3 reasons are the same.

3. **Download the language models** into the Hugging Face cache that the vLLM containers mount (`HF_CACHE`, default
   `/srv/medirai/hf`). The containers run offline.

4. **Prepare the data folder.** The container runs as uid 10001 and must be able to write to the store:

   ```bash
   sudo mkdir -p /srv/medirai/data && sudo chown 10001:10001 /srv/medirai/data
   ```

5. **Set the environment and start** with the profile that fits the GPU:

   ```bash
   export MEDIRAI_XAI_REF_SALT='<long random secret>'   # required; see "Patient and lesion references"
   export BUNDLE_DIR=/srv/medirai/bundle DATA_DIR=/srv/medirai/data CONFIG_FILE=/srv/medirai/config.yaml
   docker compose -f service/docker-compose.yml --profile qwen32b up -d --build   # 80 GB GPU
   # or: --profile qwen7b (24-48 GB GPU), or no profile (template only / outside provider)
   ```

6. **Wait for readiness.** The models take 1–3 minutes to load. `GET /v1/health` returns 503 with
   `"status": "loading"` until they are ready, then 200 with the bundle id and the language-model chain. If loading
   fails, it returns 503 with `"status": "error"` and the reason in `detail`. Point the gateway's health check here.
   Each `llm_chain` entry carries a `status`:

   - `ok`: the endpoint serves exactly the configured model id;
   - `model_not_served`: a different model is loaded there;
   - `unreachable`: the endpoint is down or not started;
   - `not_checked`: an outside provider, which is not probed.

   The service stays `ok` without a language model, because the template still answers. Alert on
   `model_not_served` and `unreachable` for the model you meant to run.

Run without Docker (development):

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r service/requirements.txt -c service/constraints.txt
cd service && MEDIRAI_XAI_CONFIG=config.yaml uvicorn medirai_xai.app:app --port 8080 --workers 1
```

Run one worker per GPU: each worker loads every model. Within a worker, requests share the GPU one image at a
time; language-model calls run concurrently. To scale, run more VMs behind the gateway. Their stores must
then share one database (see "Store"), or be exported separately.

## Configuration

One YAML file (`MEDIRAI_XAI_CONFIG`, mounted at `/config/config.yaml`); start from
[config.example.yaml](config.example.yaml). Secrets are never written in it.

| Key | Default | Meaning |
|---|---|---|
| `bundle` | `/models/bundle` | Model bundle folder |
| `device` | `auto` | `cuda`, `cpu` or `auto` |
| `default_mode` | `standard` | Operating point when a request does not choose one: `standard` or `melanoma_sensitive` |
| `tta_views` | `8` | Test-time views. The published operating points assume 8; do not change |
| `max_image_bytes`, `min_image_side` | 20 MB, 128 px | Upload limits |
| `allow_external_llm` | `true` | `false` skips every chain entry marked `external` (a quick switch to keep all text generation on the VM) |
| `llm` | Qwen3-32B, then Qwen2.5-7B | Ordered language-model chain (below) |
| `review.defer_on` | `uncertain`, `tone_unvalidated`, `out_of_scope` | Signals that set `review.recommended`. An unreliable lesion outline always does |
| `store.path` | `/data/medirai_xai` | Audit store and consented images |
| `store.keep_images_with_consent` | `true` | `false` never keeps images, even with consent |

### Changing the language model

Each `llm` entry has the following fields:

- `name`;
- `backend`: `openai` (any OpenAI-compatible server: vLLM, a hosted provider), `anthropic` (Claude through the
  Anthropic API), `vllm` (in-process; needs vLLM installed in the image) or `template`;
- `model`;
- `base_url`;
- `api_key_env`: the *name* of the environment variable that holds the key;
- `timeout_s`;
- `external`;
- `enabled`;
- `prompt`;
- `options`.

Two model and prompt pairs were evaluated on the research test set: Qwen3-32B with `hybrid_v1p` (100% of
explanations passed the rule verifier) and Qwen2.5-7B-Instruct with `hybrid_fs_v1` (99.0%). Both were in bf16. A
quantised or otherwise different build is a different model: serve it under its own id (never
`--served-model-name` with an evaluated name), add that id to the chain, and it will be marked
`"evaluated": false`. Leave `prompt` unset and the
service picks the evaluated prompt for those two models. Any other model runs `hybrid_v1p`, and responses mark it
`"evaluated": false`. Its text is still verified claim by claim, and text that fails falls back to the template, but
how often that happens has not been measured. Measure it before relying on it.

Sending to an outside provider: only the number-free concept phrases go out, for example "Border irregularity:
high". Images, capture metadata, patient or lesion references and model scores never leave the VM. A test enforces
this.

To use Claude, set `enabled: true` on the example entry and put the key in the container's environment. The
key must not go in the YAML. The compose file passes `ANTHROPIC_API_KEY` through.

### Patient and lesion references

`patient_ref` and `lesion_ref` are kept only as an HMAC-SHA256 under `MEDIRAI_XAI_REF_SALT`. The hash lets outcomes
link to every photo of a lesion, and lets the export keep each patient in one split, without storing the app's
identifiers. Generate the salt once, keep it in MedirAI's secret manager, and **never change it**: a new salt breaks
every existing link. If the salt is not set, requests that carry a reference fail with `400 invalid_request`.

## Store

`store.path` contains:

- `medirai_xai.sqlite3`, with three tables:
  - `predictions`: one row per request. It holds the full response, the capture metadata, the hashed references,
    a SHA-256 of the upload, the consent flags and the bundle id.
  - `feedback`
  - `outcomes`
- `images/<request_id>.jpg`, written **only** when the request had `consent_storage: true`. The file is re-encoded
  from pixels, so it carries no EXIF, GPS or device metadata.

Back up the folder daily. It may sit on a GCS FUSE mount or a persistent disk. SQLite needs a filesystem with
working locks, so with several VMs either give each one its own store (and export each) or keep one store on a
persistent disk. Retention and deletion requests are MedirAI's policy. To delete a patient's data, find the rows by
the hashed `patient_key` (compute it with `Store.ref_key`), then delete them and their images.

## Turning app data into training data

```bash
python -m medirai_xai.export --store /srv/medirai/data --out /exports/app_v1 --test_from 2027-07-01
```

The export writes:

- `app_split.csv`, in the same columns as the research split files;
- `images/`;
- `export_report.json`.

It applies these rules:

- **Consent:** only cases with `consent_training` and a stored image.
- **Labels:** taken only from a linked outcome, with histopathology preferred over follow-up. Labels never come from
  the model's prediction or from clinician feedback, so the model is never retrained on its own output.
- **Conflicts:** cases whose outcomes disagree are dropped and counted.
- **Grouping:** by patient, else lesion, so no patient is in two splits.
- **Prospective test set:** every group with a photo on or after `--test_from`. Fix that date *before* anyone looks
  at the data, and score each final model on it once.
- **Train/val:** the rest is split 85/15 by a stable hash.

Each export goes to a new, immutable folder, and becomes a new split version next to the research splits. It is
never merged into their validation or test sets.

## Monitoring

Watch:

- **The `/v1/health` status.**
- **The fallback rate:** the share of responses with `explanation.generator.fallback_used` (rising means the
  language model is unhealthy or drifting).
- **Review rate:** the share of `review.recommended`, and the mix of `review.reasons`. On research data about 25% of
  cases are `uncertain` by construction. A jump in `out_of_scope` or `tone_unvalidated` means the photos differ from
  the training data.
- **The flagged share:** `prediction.label == "malignant"`. About 70% on the research close-up sets at the standard
  point. It was lower, about 40%, on phone photos.
- **Latency:** `audit.timings_ms`, per stage. On the 4 GB development laptop GPU, which cannot hold every model, the
  image pipeline took about 8.5 s, 7 s of it in the SAM outline step. SAM alone took 0.6 s on the same GPU. On a
  GPU with at least 16 GB free for the `xai` container, expect roughly 1–2 s. On CPU only, a request took about 24 s. Measure it on the target VM before
  setting the gateway timeout. The language model adds its own time on top: up to `timeout_s` per chain entry.

All of these are in the stored response JSON, so the store answers them without extra logging.

## Updating the model

A new model or retrain means:

1. a new bundle (`bundle build`) with a new `bundle_id`;
2. the parity check;
3. a new operating point, fitted on validation data only.

Every response carries `versions.bundle_id`, so old and new predictions stay separable. The API contract does not
change with the model. A breaking API change is served under `/v2` next to `/v1` (see the integration guide).

## Files

| Path | What |
|---|---|
| `medirai_xai/` | The service package: `app.py` (HTTP), `engine.py` (one request end to end), `pipeline.py` (image models), `llm.py` (chain backends), `store.py`, `export.py`, `bundle.py`, `schemas.py` (the contract), `config.py` |
| `schema/` | Generated JSON Schemas and `openapi.json` (regenerate with `python service/tools/export_schema.py`; a test fails if they drift) |
| `tools/parity_check.py` | Service vs research pipeline on known images |
| `Dockerfile` (+ `Dockerfile.dockerignore`, the build-context allowlist), `docker-compose.yml`, `requirements.txt`, `config.example.yaml` | Deployment. Build from the repository root: `docker build -f service/Dockerfile -t medirai-xai:1.0.0 .` |

Tests: `python -m pytest tests/test_service.py -q`. They use stub models and the template backend, so they run on a
CPU and need no bundle or network.
