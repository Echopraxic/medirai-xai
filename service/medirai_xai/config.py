"""Service configuration: one YAML file (MEDIRAI_XAI_CONFIG) plus environment variables for secrets.

Secrets are never in the file: an LLM entry names the environment variable that holds its key (api_key_env), and the
salt that pseudonymises patient and lesion references comes from MEDIRAI_XAI_REF_SALT.
"""
import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

REPO = Path(os.environ.get("MEDIRAI_XAI_REPO", Path(__file__).resolve().parents[2]))

# Measured on our evaluation (RESULTS.md, verifier pass-all, greedy decoding): the prompt each model is shipped with.
# A model not listed runs DEFAULT_PROMPT and is reported as unevaluated in every response.
EVALUATED_PROMPTS = {
    "Qwen/Qwen3-32B": "hybrid_v1p",              # 100.0% pass-all (d5_20261124)
    "Qwen/Qwen2.5-7B-Instruct": "hybrid_fs_v1",  # 99.0% pass-all (output_v1.1_kdv8f_mel_s3)
}
DEFAULT_PROMPT = "hybrid_v1p"


class LLMEntry(BaseModel):
    """One language model in the chain. Entries are tried in order; the template is always the last resort."""
    name: str
    backend: Literal["openai", "anthropic", "vllm", "template"]
    model: str = ""
    prompt: str | None = None            # None = EVALUATED_PROMPTS[model] or DEFAULT_PROMPT
    base_url: str | None = None          # openai backend: e.g. http://llm-primary:8000/v1
    api_key_env: str | None = None       # name of the environment variable holding the key (never the key)
    timeout_s: float = 30.0
    external: bool = False               # True = a provider outside MedirAI's infrastructure
    enabled: bool = True
    options: dict = Field(default_factory=dict)   # backend-specific (e.g. anthropic effort, fallbacks)


class ReviewPolicy(BaseModel):
    """Which signals set review.recommended (the app should route the case to a clinician before acting on it).
    Every signal is reported in review.reasons either way."""
    defer_on: list[str] = Field(default_factory=lambda: ["uncertain", "tone_unvalidated", "out_of_scope"])


class StoreConfig(BaseModel):
    path: str = "/data/medirai_xai"      # SQLite audit/feedback/outcome database and consented images
    keep_images_with_consent: bool = True


class Settings(BaseModel):
    bundle: str = "/models/bundle"
    device: str = "auto"                 # auto | cuda | cpu
    default_mode: Literal["standard", "melanoma_sensitive"] = "standard"
    tta_views: int = 8                   # the evaluated operating points assume 8; lowering it is unevaluated
    max_image_bytes: int = 20 * 1024 * 1024
    min_image_side: int = 128
    allow_external_llm: bool = True      # decision 2026-12-04: outside providers allowed by default
    llm: list[LLMEntry] = Field(default_factory=lambda: [
        LLMEntry(name="primary", backend="openai", model="Qwen/Qwen3-32B", base_url="http://llm-primary:8000/v1"),
        LLMEntry(name="secondary", backend="openai", model="Qwen/Qwen2.5-7B-Instruct",
                 base_url="http://llm-secondary:8000/v1"),
    ])
    review: ReviewPolicy = Field(default_factory=ReviewPolicy)
    store: StoreConfig = Field(default_factory=StoreConfig)
    auth: Literal["none"] = "none"       # MedirAI's gateway authenticates callers (decision 2026-12-04)


def load_settings(path: str | None = None) -> Settings:
    path = path or os.environ.get("MEDIRAI_XAI_CONFIG")
    if not path:
        return Settings()
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    s = Settings(**data)
    s.bundle = str(Path(s.bundle).resolve())          # absolute, whatever the working directory
    s.store.path = str(Path(s.store.path).resolve())
    return s
