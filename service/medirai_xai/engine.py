"""One request: image -> vision pipeline -> operating point -> explanation -> review policy -> /v1 response.

Decision rules (bundle operating_point.json, fit on split-v2 validation; eval/final_model_report.py):
  standard            malignant if p >= threshold_standard                       (sensitivity 0.90 on validation)
  melanoma_sensitive  ... or p(melanoma) >= threshold_melanoma_head              (melanoma recall >= 0.65 on validation)
The explanation argues for the decided label (Explainer.explain(decision=...)), so it never contradicts the verdict.
"""
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import CONTRACT_VERSION, SERVICE_VERSION
from .config import REPO
from .llm import describe
from .pipeline import preprocess

EVIDENCE = {"validated": "validated", "partial": "partial", "untested": "unvalidated", "failed": "unvalidated",
            "untestable": "image_property"}
HEATMAP_CAPTION = {
    "en": "Where the image model looked most. It shows location, not a reason; it is not an outline of the lesion.",
    "fr": "Les zones que le modèle d'image a le plus regardées. La carte montre un emplacement, pas une raison; "
          "ce n'est pas le contour de la lésion."}
NO_OUTLINE = {
    "en": ("The lesion outline could not be found in this photograph, so no measured reasons can be given. "
           "Retake a sharp close-up with the lesion in the centre, or review the case clinically."),
    "fr": ("Le contour de la lésion n'a pas pu être trouvé sur cette photo; aucune raison mesurée ne peut être "
           "donnée. Reprenez une photo nette et rapprochée, lésion au centre, ou évaluez le cas cliniquement.")}
TEMPLATE_SPEC = {"version": "template_v1", "sha256_16": "n/a"}


def entropy(p):
    p = float(np.clip(p, 1e-7, 1 - 1e-7))
    return float(-(p * np.log(p) + (1 - p) * np.log(1 - p)))


class Engine:
    def __init__(self, settings, vision, explainer, chain, store, bundle_meta):
        self.s, self.vision, self.ex, self.chain, self.store, self.meta = (settings, vision, explainer, chain, store,
                                                                            bundle_meta)
        self.op = json.loads((Path(settings.bundle) / "operating_point.json").read_text())
        self.gpu_lock = threading.Lock()
        self.evaluated = {getattr(b, "name", ""): ev for b, _, ev, _ in chain}
        self.evaluated["template"] = True
        self.kind = {}                      # model id -> backend type, first entry wins
        for b, _, _, e in chain:
            self.kind.setdefault(getattr(b, "name", ""), getattr(e, "backend", "template"))

    @classmethod
    def from_settings(cls, settings, store=None):
        import sys
        from .bundle import verify
        from .llm import build_chain
        from .pipeline import Vision
        from .store import Store
        meta = verify(settings.bundle)
        sys.path.insert(0, str(REPO / "explain"))
        from module import Explainer
        explainer = Explainer.from_bundle(settings.bundle)
        vision = Vision(settings.bundle, settings.device, settings.tta_views)
        chain = build_chain(settings.llm, settings.allow_external_llm)
        store = store or Store(settings.store.path, settings.store.keep_images_with_consent)
        return cls(settings, vision, explainer, chain, store, meta)

    # ------------------------------------------------------------------------------------------------ predict
    def decide(self, cls, mode):
        flagged = []
        if cls["p_malignant"] >= self.op["threshold_standard"]:
            flagged.append("malignancy_score")
        if mode == "melanoma_sensitive" and cls["p_melanoma"] >= self.op["threshold_melanoma_head"]:
            flagged.append("melanoma_head")
        return bool(flagged), flagged

    def predict(self, raw: bytes, opts):
        img = preprocess(raw, self.s.min_image_side)
        mode = opts.mode or self.s.default_mode
        with self.gpu_lock:   # one image at a time through the GPU models (Grad-CAM hooks are shared state)
            v = self.vision.run(img, heatmap="heatmap" in opts.include)
        cls = v["classifier"]
        malignant, flagged = self.decide(cls, mode)
        ent = entropy(cls["p_malignant"])
        lang, aud = opts.language, opts.audience

        if v["features"] is not None:
            case = {"concepts": {**v["features"], **v["monet"]}, "dinov2_emb": v["dinov2"]}
            llm = [(b, s) for b, s, _, _ in self.chain] or [(self.ex.backend, TEMPLATE_SPEC)]
            out = self.ex.explain(v["features"], {"p_malignant": cls["p_malignant"], "entropy_of_expected": ent},
                                  v["mask_quality"], audience=aud, language=lang, case=case, decision=malignant,
                                  llm=llm, share_p=cls["p_raw"])
            explanation, signals, extra = self.explanation(out, lang, aud)
        else:
            explanation, signals, extra = self.no_outline(v, cls, lang, aud)

        reasons = [r for r in ("uncertain", "tone_unvalidated", "out_of_scope", "outline_unreliable",
                               "surrogate_disagrees", "independent_check_weak") if signals.get(r)]
        defer_on = set(self.s.review.defer_on) | {"outline_unreliable"} if v["features"] is None \
            else set(self.s.review.defer_on)
        p_side = (cls["p_malignant"] >= 0.5) == malignant
        band = extra.get("confidence") if p_side else "low"
        rid = uuid.uuid4().hex
        resp = {
            "contract_version": CONTRACT_VERSION, "request_id": rid, "client_request_id": opts.client_request_id,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "prediction": {"label": "malignant" if malignant else "benign", "confidence_band": band or "low",
                           "mode": mode, "operating_point_id": self.op["id"], "flagged_by": flagged},
            "review": {"recommended": any(r in defer_on for r in reasons), "reasons": reasons},
            "scope": {"in_scope": not signals.get("out_of_scope"), "tone_unvalidated": bool(signals.get("tone_unvalidated")),
                      "outline_reliable": v["mask_quality"] == "ok", "mask_quality": v["mask_quality"]},
            "explanation": explanation,
            "heatmap": ({"png_base64": v["heatmap_png"], "caption": HEATMAP_CAPTION[lang]}
                        if v.get("heatmap_png") else None),
            "versions": self.versions(),
            "audit": {"p_malignant": round(cls["p_malignant"], 4), "p_melanoma": round(cls["p_melanoma"], 4),
                      "entropy": round(ent, 4), "surrogate_agrees": not signals.get("surrogate_disagrees"),
                      "concept_share_band": extra.get("share_band"), "timings_ms": v["timings_ms"]},
        }
        resp["data"] = self.store.save_prediction(resp, opts.capture.model_dump(), raw, img) if self.store else \
            {"image_stored": False, "eligible_for_training": False}
        return resp

    # ------------------------------------------------------------------------------------------------ pieces
    def explanation(self, out, lang, aud):
        inp, st, prov = out["llm_input"], out["structured"], out["provenance"]
        by_id = {r["feature_id"]: r for r in out["top_concepts"]}
        status = self.ex.status or {}
        reasons = []
        for r in st["reasons"]:
            fid = r.get("feature_id")
            tc = by_id.get(fid, {})
            reasons.append({"feature_id": fid, "concept": tc.get("concept", ""),
                            "direction": r.get("direction", tc.get("direction", "supports")),
                            "strength": tc.get("strength"), "evidence": EVIDENCE.get(status.get(fid)),
                            "text": r["text"]})
        backend = prov["backend"]
        fallback = backend in ("template (fallback)",)
        is_template = backend.startswith("template")
        gen = {"backend": "template" if is_template else self.kind.get(backend, "unknown"),
               "model": "template" if is_template else backend,
               "prompt_version": prov["prompt_version"],
               "evaluated": is_template or bool(self.evaluated.get(backend)),
               "fallback_used": fallback, "attempts": prov.get("llm_attempts", [])}
        exp = {"language": lang, "audience": aud, "summary": st["summary"],
               "uncertainty_note": st.get("uncertainty_note") or None, "reasons": reasons,
               "limitations": st["limitations"], "glossary": out["glossary"], "text": out["text"],
               "verified": out["verification"]["pass_all"] if out["verification"] else None, "generator": gen}
        signals = {"uncertain": inp["uncertain"], "tone_unvalidated": inp.get("tone_unvalidated", False),
                   "out_of_scope": inp.get("in_scope") is False, "outline_unreliable": not inp["segmentation_reliable"],
                   "surrogate_disagrees": not inp["surrogate_agrees"],
                   "independent_check_weak": inp.get("independent_check_weak", False)}
        return exp, signals, {"confidence": inp["confidence"], "share_band": prov.get("concept_share_band")}

    def no_outline(self, v, cls, lang, aud):
        ex = getattr(self.ex, "extras", None)
        tone = scope = None
        if ex is not None:
            scope, _ = ex.in_scope(v["dinov2"])
            tone, _ = ex.tone_scope(v["dinov2"])
        text = NO_OUTLINE[lang]
        exp = {"language": lang, "audience": aud, "summary": text, "uncertainty_note": None, "reasons": [],
               "limitations": "", "glossary": [], "text": text, "verified": None,
               "generator": {"backend": "none", "model": "none", "prompt_version": "none", "evaluated": True,
                             "fallback_used": False, "attempts": []}}
        signals = {"uncertain": entropy(cls["p_malignant"]) > self.ex.entropy_threshold,
                   "tone_unvalidated": bool(tone), "out_of_scope": scope is False, "outline_unreliable": True}
        import sys
        sys.path.insert(0, str(REPO / "explain"))
        import llm_input as li
        return exp, signals, {"confidence": li.confidence(cls["p_malignant"]), "share_band": None}

    def versions(self):
        import llm_input as li
        from module import MODULE_VERSION
        m = self.meta
        return {"service": SERVICE_VERSION, "contract": CONTRACT_VERSION, "bundle_id": m["bundle_id"],
                "model_id": m["model_id"], "weights_sha256_16": m["weights_sha256"][:16],
                "feature_version": m["feature_version"], "phrase_bank": m["phrase_bank"],
                "llm_input": li.LLM_INPUT_VERSION, "explanation_module": MODULE_VERSION,
                "operating_point": {k: self.op[k] for k in ("id", "temperature", "threshold_standard",
                                                            "threshold_melanoma_head", "tta_views")}}

    def health(self):
        return {"status": "ok", "contract_version": CONTRACT_VERSION, "service_version": SERVICE_VERSION,
                "bundle_id": self.meta["bundle_id"], "device": str(getattr(self.vision, "device", "n/a")),
                "llm_chain": describe(self.chain, probe=True)}
