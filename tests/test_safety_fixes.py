"""Clinician review 2026-12 safety fixes: darker skin not assessed, red-flag note, no re-photograph or interval advice,
review headline whenever the body carries a caveat, absence of a malignant sign capped at weak evidence."""
import re
import sys

import numpy as np
import pytest

from conftest import ROOT, STUBBED

sys.path.insert(0, str(ROOT / "explain"))
import lang_fr as F  # noqa: E402
import llm_input as li  # noqa: E402
from template import NOT_ASSESSED_SUMMARY, RED_FLAG_NOTE, REVIEW_HEADLINE, render_llm_input  # noqa: E402
from verifier import failed_rules, verify  # noqa: E402


def payload(prediction="benign", directions=("supports", "supports", "supports"), agrees=True, **extra):
    feats = [("texture/surface", "T", "T_monet_ulceration_crust", 10.0), ("color", "C", "C_monet_vessels", 50.0),
             ("border", "B", "B_radial_cv", 20.0)]
    return {"prediction": prediction, "probability_malignant": 0.1 if prediction == "benign" else 0.9,
            "uncertainty": {"entropy_of_expected": 0.1}, "surrogate_agrees": agrees, "audience": "dermatologist",
            "top_concepts": [{"concept": c, "group": g, "feature_id": f, "direction": d, "strength": "strong",
                              "grouped_shap": 1.0, "feature_value": 0.1, "benign_percentile": p}
                             for (c, g, f, p), d in zip(feats, directions)], **extra}


def build(**kw):
    return li.build(payload(**kw), "ok", entropy_threshold=0.5)


# 1. darker skin outside the validated range: no verdict, no reasons

@pytest.mark.parametrize("render,lang", [(render_llm_input, "en"), (F.render_llm_input_fr, "fr")])
def test_darker_skin_gives_no_verdict_and_no_reasons(render, lang):
    out = render(build(tone_unvalidated=True))
    text = " ".join([out["summary"], out["uncertainty_note"]])
    assert out["reasons"] == []
    assert not re.search(r"\b(benign|malignan|bénigne|maligne)", text, re.I)
    if lang == "en":
        assert out["summary"] == NOT_ASSESSED_SUMMARY and verify(build(tone_unvalidated=True), out)["pass_all"]


def test_verifier_rejects_a_verdict_on_darker_skin():
    inp = build(tone_unvalidated=True)
    verdict = render_llm_input({**inp, "tone_unvalidated": False})   # the old behaviour: verdict + reasons
    res = verify(inp, verdict)
    assert not res["pass_all"] and failed_rules(res) == ["not_assessed"]


# 2. red flag stated whatever the prediction, and the headline asks for review

def test_red_flag_note_and_review_headline_on_a_benign_call():
    inp = build(red_flag=True)
    out = render_llm_input(inp)
    assert RED_FLAG_NOTE in out["uncertainty_note"] and out["summary"].startswith(REVIEW_HEADLINE)
    assert verify(inp, out)["pass_all"]
    dropped = {**out, "uncertainty_note": ""}
    assert "uncertainty" in failed_rules(verify(inp, dropped))


# 3. no re-photograph / interval advice, no technical fix offered

@pytest.mark.parametrize("advice", ["Re-photograph the lesion in a month.", "A second photo with a clearer outline "
                                    "would change this.", "Recheck in a few weeks."])
def test_verifier_blocks_rephotograph_and_interval_advice(advice):
    inp = build()
    out = render_llm_input(inp)
    out["uncertainty_note"] = (out["uncertainty_note"] + " " + advice).strip()
    assert "advice" in failed_rules(verify(inp, out))


# 4. the headline matches the body

def test_mixed_evidence_headline_is_uncertain_review():
    inp = build(directions=("supports", "supports", "argues_against"))
    out = render_llm_input(inp)
    assert out["summary"].startswith(REVIEW_HEADLINE) and "confidence" not in out["summary"]
    assert F.render_llm_input_fr(inp)["summary"].startswith("Incertain, à revoir.")
    reassuring = {**out, "summary": "The model predicts benign with high confidence. The evidence is mixed."}
    assert "headline" in failed_rules(verify(inp, reassuring))


def test_clean_case_keeps_the_plain_headline():
    out = render_llm_input(build())
    assert out["summary"].startswith("The model predicts benign") and verify(build(), out)["pass_all"]


# 5. an absent malignant sign is weak evidence

def test_absent_ulceration_and_typical_vessels_are_capped_at_weak():
    ev = {e["feature_id"]: e for e in build()["evidence"]}
    assert ev["T_monet_ulceration_crust"]["strength"] == "weak"    # low ulceration, supports benign
    assert ev["C_monet_vessels"]["strength"] == "weak"             # typical vessels, supports benign
    assert ev["B_radial_cv"]["strength"] == "strong"               # not an absence feature: unchanged
    mal = {e["feature_id"]: e for e in build(prediction="malignant",
                                             directions=("argues_against", "supports", "supports"))["evidence"]}
    assert mal["T_monet_ulceration_crust"]["strength"] == "weak"   # argues against malignant = towards benign
    assert mal["C_monet_vessels"]["strength"] == "strong"          # supports malignant: not capped


# module: red flag from the feature value, darker skin hides reasons and the similar-case panel

FEATS = ["B_radial_cv", "C_darkness_vs_skin", "T_monet_ulceration_crust"]


class Extras:
    not_cited = set()

    def __init__(self, dark):
        self.dark = dark

    def in_scope(self, emb):
        return True, 0.1

    def tone_scope(self, emb):
        return self.dark, 0.9 if self.dark else 0.1

    def concept_share(self, concepts, p):
        return 0.8, "most"

    def similar_cases(self, emb, space):
        return [{"label": 0, "diagnosis": "Nevus"}]


@pytest.fixture(scope="module")
def models():
    if "shap" in STUBBED:
        pytest.skip("needs shap")
    import pandas as pd
    import xgboost as xgb
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, len(FEATS))), columns=FEATS)
    y = ((X.B_radial_cv + X.C_darkness_vs_skin > 0)).astype(int)
    ms = [xgb.XGBClassifier(n_estimators=20, max_depth=3, random_state=s).fit(X, y) for s in (0, 1)]
    ref = {f: np.sort(X.loc[y == 0, f].to_numpy()) for f in FEATS}
    return ms, ref


def explainer(models, extras=None):
    from module import Explainer
    (sur, gt), ref = models
    return Explainer(sur, gt, FEATS, ref, (0.1, 0.5), entropy_threshold=0.5, extras=extras)


def test_module_raises_red_flag_from_the_feature_value(models):
    case = {"B_radial_cv": -2.0, "C_darkness_vs_skin": -2.0, "T_monet_ulceration_crust": 5.0}
    out = explainer(models).explain(case, {"p_malignant": 0.1, "entropy_of_expected": 0.1}, "ok")
    assert out["llm_input"].get("red_flag") and RED_FLAG_NOTE in out["text"]
    assert out["text"].startswith(REVIEW_HEADLINE) and out["verification"]["pass_all"]
    calm = explainer(models).explain({**case, "T_monet_ulceration_crust": -2.0},
                                     {"p_malignant": 0.1, "entropy_of_expected": 0.1}, "ok")
    assert not calm["llm_input"].get("red_flag")


@pytest.mark.parametrize("language", ["en", "fr"])
def test_module_darker_skin_case_is_not_assessed(models, language):
    case = {"B_radial_cv": -2.0, "C_darkness_vs_skin": -2.0, "T_monet_ulceration_crust": -2.0}
    out = explainer(models, Extras(dark=True)).explain(
        case, {"p_malignant": 0.1, "entropy_of_expected": 0.1}, "ok", language=language,
        case={"dinov2_emb": np.zeros(4), "concepts": {}}, case_panel=True)
    assert out["assessed"] is False and out["top_concepts"] == [] and out["similar_cases"] == []
    assert out["structured"]["reasons"] == [] and out["provenance"]["backend"] == "not_assessed"
    assert "Reasons" not in out["text"] and "Raisons" not in out["text"]
    if language == "en":
        assert out["text"].startswith(NOT_ASSESSED_SUMMARY) and out["verification"]["pass_all"]
