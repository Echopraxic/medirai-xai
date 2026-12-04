"""Deployment service (service/medirai_xai): contract, operating point, LLM chain, privacy of what a language model is
sent, data store and training export. CPU only, no bundle and no network: the vision pipeline and every language
model are stubs (the real pipeline's parity with the research outputs is service/tools/parity_check.py)."""
import io
import json
import re
import sqlite3
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from conftest import ROOT, STUBBED

pytestmark = pytest.mark.skipif("shap" in STUBBED, reason="needs shap")
pytest.importorskip("fastapi")

sys.path.insert(0, str(ROOT / "service"))
sys.path.insert(0, str(ROOT / "explain"))
sys.path.insert(0, str(ROOT / "trees"))

FEATS = ["A_shape_asym_major", "B_radial_cv", "C_darkness_vs_skin", "T_glcm_contrast", "S_hu3"]
CASE = {"A_shape_asym_major": 0.2, "B_radial_cv": 2.0, "C_darkness_vs_skin": 1.5, "T_glcm_contrast": 0.0, "S_hu3": -0.1}
OP = {"id": "test-op", "temperature": 0.38, "threshold_standard": 0.6332, "threshold_melanoma_head": 0.658,
      "tta_views": 8}
META = {"bundle_id": "test-bundle", "model_id": "kdv8f_mel_s3", "weights_sha256": "ab" * 32,
        "feature_version": "feature_table_v1.1", "phrase_bank": "phrase_bank_v3"}
PRIVATE = {"patient_ref": "PATIENT-7731", "lesion_ref": "LESION-0042", "device": "PhoneModelXYZ",
           "body_site": "left-forearm-site"}


@pytest.fixture(scope="module")
def explainer():
    import xgboost as xgb
    from module import Explainer
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, len(FEATS))), columns=FEATS)
    y = ((X.B_radial_cv + X.C_darkness_vs_skin + 0.3 * rng.normal(size=400)) > 0).astype(int)
    models = [xgb.XGBClassifier(n_estimators=30, max_depth=3, random_state=s).fit(X, y) for s in (0, 1)]
    ref = {f: np.sort(X.loc[y == 0, f].to_numpy()) for f in FEATS}
    return Explainer(models[0], models[1], FEATS, ref, (0.1, 0.5), entropy_threshold=0.5)


def jpeg(size=(256, 200), exif=False):
    im = Image.new("RGB", size, (180, 120, 100))
    buf = io.BytesIO()
    if exif:
        ex = Image.Exif()
        ex[0x010F] = "SecretCameraMaker"
        im.save(buf, format="JPEG", exif=ex.tobytes())
    else:
        im.save(buf, format="JPEG")
    return buf.getvalue()


class StubVision:
    device = "cpu"

    def __init__(self, p=0.9, p_mel=0.1, features=CASE, mask="ok"):
        self.p, self.p_mel, self.features, self.mask = p, p_mel, features, mask

    def run(self, img, heatmap=False):
        return {"classifier": {"margin": 1.0, "p_malignant": self.p, "p_melanoma": self.p_mel, "p_raw": self.p},
                "mask_quality": self.mask, "features": dict(self.features) if self.features else None,
                "dinov2": np.zeros(4), "monet": {}, "heatmap_png": "aGk=" if heatmap else None,
                "timings_ms": {"classifier": 1.0}}


class Recording:
    """A language-model backend that records exactly what it is sent and answers with the template reasons."""
    def __init__(self, name="rec", fail=None):
        self.name, self.revision, self.sent, self.fail = name, "test", [], fail

    def generate(self, batch_msgs, batch_inputs):
        self.sent.append(json.dumps(batch_msgs))
        if self.fail == "raise":
            raise ConnectionError("endpoint down")
        if self.fail == "garbage":
            return ['{"reasons": [{"feature_id": "X_invented", "direction": "supports", "text": "made up"}]}']
        from template import render_llm_input
        return [json.dumps({"reasons": render_llm_input(i)["reasons"]}) for i in batch_inputs]


def make_engine(tmp_path, explainer, vision=None, chain=None, store=True, defer_on=None):
    from medirai_xai.config import Settings
    from medirai_xai.engine import Engine
    from medirai_xai.store import Store
    from llm_generate import load_prompt
    b = tmp_path / "bundle"
    b.mkdir(exist_ok=True)
    (b / "operating_point.json").write_text(json.dumps(OP))
    s = Settings(bundle=str(b), llm=[])
    if defer_on is not None:
        s.review.defer_on = defer_on
    spec = load_prompt("hybrid_v1p")
    chain = chain if chain is not None else [(Recording(), spec, True, SimpleNamespace(name="rec", backend="openai",
                                                                                         model="rec", external=False))]
    st = Store(tmp_path / "store") if store else None
    return Engine(s, vision or StubVision(), explainer, chain, st, META)


def opts(**kw):
    from medirai_xai.schemas import PredictOptions
    return PredictOptions(**kw)


# ------------------------------------------------------------------------------------------------ decision rule
def test_standard_mode_uses_the_calibrated_threshold_not_one_half(tmp_path, explainer, monkeypatch):
    monkeypatch.setenv("MEDIRAI_XAI_REF_SALT", "s")
    e = make_engine(tmp_path, explainer, StubVision(p=0.60))
    r = e.predict(jpeg(), opts())
    assert r["prediction"]["label"] == "benign" and r["prediction"]["flagged_by"] == []
    assert "predicts benign" in r["explanation"]["summary"]          # the text argues for the verdict, not p >= 0.5
    assert r["prediction"]["confidence_band"] == "low"                # decided against the 0.5 side


def test_melanoma_mode_flags_on_the_melanoma_head_and_explains_malignant(tmp_path, explainer):
    e = make_engine(tmp_path, explainer, StubVision(p=0.30, p_mel=0.70))
    std = e.predict(jpeg(), opts(mode="standard"))
    mel = e.predict(jpeg(), opts(mode="melanoma_sensitive"))
    assert std["prediction"]["label"] == "benign"
    assert mel["prediction"]["label"] == "malignant" and mel["prediction"]["flagged_by"] == ["melanoma_head"]
    assert "predicts malignant" in mel["explanation"]["summary"] and "low confidence" in mel["explanation"]["summary"]


def test_explainer_decision_defaults_to_the_research_rule(explainer):
    """decision=None must reproduce the research behaviour exactly (p >= 0.5), so research runs are unchanged."""
    pred = {"p_malignant": 0.55, "entropy_of_expected": 0.1}
    assert explainer.payload(CASE, pred)["prediction"] == "malignant"
    assert explainer.payload(CASE, pred)["probability_malignant"] == 0.55
    forced = explainer.payload(CASE, pred, decision=False)
    assert forced["prediction"] == "benign" and forced["probability_malignant"] == 0.5


def test_response_validates_against_the_contract(tmp_path, explainer):
    from medirai_xai.schemas import PredictResponse
    e = make_engine(tmp_path, explainer)
    r = e.predict(jpeg(), opts(include=["heatmap"], language="fr", audience="general_practitioner"))
    PredictResponse(**r)
    assert r["heatmap"]["caption"] and r["explanation"]["verified"] is None      # French is template-only
    assert r["versions"]["operating_point"]["threshold_standard"] == OP["threshold_standard"]


def test_review_policy_is_configuration(tmp_path, explainer):
    unsure = StubVision(p=0.7)                                        # entropy above the test threshold of 0.5
    r = make_engine(tmp_path, explainer, unsure).predict(jpeg(), opts())
    assert "uncertain" in r["review"]["reasons"] and r["review"]["recommended"]
    r = make_engine(tmp_path, explainer, unsure, defer_on=[]).predict(jpeg(), opts())
    assert "uncertain" in r["review"]["reasons"] and not r["review"]["recommended"]


def test_no_outline_gives_no_reasons_and_always_recommends_review(tmp_path, explainer):
    r = make_engine(tmp_path, explainer, StubVision(features=None, mask="fail"), defer_on=[]).predict(jpeg(), opts())
    assert r["explanation"]["reasons"] == [] and r["review"]["recommended"]
    assert "outline_unreliable" in r["review"]["reasons"]


# ------------------------------------------------------------------------------------------------ LLM chain
def test_chain_moves_on_after_an_error_and_a_failed_verification(tmp_path, explainer):
    from llm_generate import load_prompt
    spec = load_prompt("hybrid_v1p")
    ent = SimpleNamespace(name="x", backend="openai", model="m", external=False)
    down, bad, good = Recording("down", "raise"), Recording("bad", "garbage"), Recording("good")
    r = make_engine(tmp_path, explainer, chain=[(down, spec, True, ent), (bad, spec, True, ent),
                                                (good, spec, True, ent)]).predict(jpeg(), opts())
    g = r["explanation"]["generator"]
    assert (g["backend"], g["model"]) == ("openai", "good") and not g["fallback_used"] and r["explanation"]["verified"]
    assert [a["backend"] for a in g["attempts"]] == ["down", "bad"]
    r = make_engine(tmp_path, explainer, chain=[(down, spec, True, ent), (bad, spec, True, ent)]).predict(jpeg(),
                                                                                                        opts())
    assert r["explanation"]["generator"]["fallback_used"] and r["explanation"]["verified"]


def test_a_language_model_never_receives_identifiers_metadata_or_numbers(tmp_path, explainer, monkeypatch):
    monkeypatch.setenv("MEDIRAI_XAI_REF_SALT", "s")
    rec = Recording()
    from llm_generate import load_prompt
    ent = SimpleNamespace(name="x", backend="openai", model="m", external=True)
    e = make_engine(tmp_path, explainer, chain=[(rec, load_prompt("hybrid_v1p"), True, ent)])
    r = e.predict(jpeg(exif=True), opts(client_request_id="CLIENT-99", capture={
        **PRIVATE, "consent_storage": True, "consent_training": True, "fitzpatrick": 5, "photo_type": "dermoscopic"}))
    sent = "".join(rec.sent)
    assert sent
    for secret in [*PRIVATE.values(), "CLIENT-99", r["request_id"], "SecretCameraMaker", "dermoscopic", "fitzpatrick"]:
        assert secret not in sent
    assert not re.search(r"\d\.\d", sent)                             # no probability or feature value
    for v in CASE.values():
        assert str(v) not in sent or v in (0.0,)


# ------------------------------------------------------------------------------------------------ store
def test_image_kept_only_with_consent_and_references_only_hashed(tmp_path, explainer, monkeypatch):
    monkeypatch.setenv("MEDIRAI_XAI_REF_SALT", "s")
    e = make_engine(tmp_path, explainer)
    no = e.predict(jpeg(exif=True), opts(capture={"patient_ref": PRIVATE["patient_ref"]}))
    yes = e.predict(jpeg(exif=True), opts(capture={"consent_storage": True, "lesion_ref": PRIVATE["lesion_ref"]}))
    assert no["data"] == {"image_stored": False, "eligible_for_training": False}
    assert yes["data"] == {"image_stored": True, "eligible_for_training": False}      # training needs its own consent
    saved = list((tmp_path / "store/images").glob("*.jpg"))
    assert [p.stem for p in saved] == [yes["request_id"]]
    assert "SecretCameraMaker" not in saved[0].read_bytes().decode("latin-1")         # EXIF stripped
    db = (tmp_path / "store/medirai_xai.sqlite3").read_bytes().decode("latin-1")
    assert PRIVATE["patient_ref"] not in db and PRIVATE["lesion_ref"] not in db


def test_references_without_a_salt_are_refused(tmp_path, explainer, monkeypatch):
    monkeypatch.delenv("MEDIRAI_XAI_REF_SALT", raising=False)
    with pytest.raises(ValueError):
        make_engine(tmp_path, explainer).predict(jpeg(), opts(capture={"patient_ref": "P"}))


# ------------------------------------------------------------------------------------------------ HTTP
@pytest.fixture()
def client(tmp_path, explainer, monkeypatch):
    from fastapi.testclient import TestClient
    from medirai_xai.app import create_app
    from medirai_xai.config import Settings
    monkeypatch.setenv("MEDIRAI_XAI_REF_SALT", "s")
    engine = make_engine(tmp_path, explainer)
    with TestClient(create_app(engine_factory=lambda s: engine, settings=Settings(llm=[]))) as c:
        for _ in range(100):
            if c.get("/v1/health").status_code == 200:
                break
        yield c


def test_http_predict_feedback_and_outcome(client):
    r = client.post("/v1/predict", files={"image": ("a.jpg", jpeg(), "image/jpeg")},
                    data={"options": json.dumps({"capture": {"lesion_ref": "L1", "consent_storage": True}})})
    assert r.status_code == 200
    rid = r.json()["request_id"]
    fb = client.post("/v1/feedback", json={"request_id": rid, "reasons": [{"feature_id": "B_radial_cv",
                                                                           "rating": "disagree"}]})
    assert fb.json() == {"ok": True, "linked_predictions": 1}
    assert client.post("/v1/feedback", json={"request_id": "nope"}).status_code == 404
    oc = client.post("/v1/outcome", json={"lesion_ref": "L1", "malignant": False, "category": "nevus"})
    assert oc.json() == {"ok": True, "linked_predictions": 1}


@pytest.mark.parametrize("files,data,status,code", [
    ({"image": ("a.jpg", b"not an image", "image/jpeg")}, None, 400, "invalid_image"),
    ({"image": ("a.txt", b"x", "text/plain")}, None, 415, "unsupported_media_type"),
    ({"image": ("a.jpg", b"x", "image/jpeg")}, {"options": "{bad json"}, 422, "invalid_options"),
    ({"image": ("a.jpg", b"x", "image/jpeg")}, {"options": json.dumps({"unknown": 1})}, 422, "invalid_options"),
])
def test_http_errors_are_explicit(client, files, data, status, code):
    r = client.post("/v1/predict", files=files, data=data)
    assert r.status_code == status and r.json()["error"]["code"] == code


def test_health_answers_while_a_prediction_is_running(tmp_path, explainer, monkeypatch):
    """Regression: predict ran on the event loop, so health checks timed out during every assessment."""
    import threading
    import time
    from fastapi.testclient import TestClient
    from medirai_xai.app import create_app
    from medirai_xai.config import Settings
    engine = make_engine(tmp_path, explainer)
    real = engine.predict
    started = threading.Event()

    def slow(raw, o):
        started.set()
        time.sleep(2.0)
        return real(raw, o)
    engine.predict = slow
    with TestClient(create_app(engine_factory=lambda s: engine, settings=Settings(llm=[]))) as c:
        for _ in range(100):
            if c.get("/v1/health").status_code == 200:
                break
        out = {}
        t = threading.Thread(target=lambda: out.update(r=c.post(
            "/v1/predict", files={"image": ("a.jpg", jpeg(), "image/jpeg")})))
        t.start()
        assert started.wait(5)
        t0 = time.perf_counter()
        assert c.get("/v1/health").status_code == 200
        assert time.perf_counter() - t0 < 1.0
        t.join()
        assert out["r"].status_code == 200


def test_tiny_image_is_rejected(client):
    r = client.post("/v1/predict", files={"image": ("a.jpg", jpeg((60, 60)), "image/jpeg")})
    assert r.status_code == 400 and "too small" in r.json()["error"]["message"]


# ------------------------------------------------------------------------------------------------ export
def test_export_uses_outcome_labels_consent_groups_and_a_prospective_test_set(tmp_path, explainer, monkeypatch):
    from medirai_xai.export import export
    monkeypatch.setenv("MEDIRAI_XAI_REF_SALT", "s")
    e = make_engine(tmp_path, explainer)
    cap = lambda **k: opts(capture={"consent_storage": True, "consent_training": True, **k})  # noqa: E731
    a = e.predict(jpeg(), cap(patient_ref="P1", lesion_ref="L1", captured_at="2027-01-05T10:00:00Z"))
    b = e.predict(jpeg(), cap(patient_ref="P1", lesion_ref="L2", captured_at="2027-08-01T10:00:00Z"))
    c = e.predict(jpeg(), cap(patient_ref="P2", lesion_ref="L3", captured_at="2027-01-06T10:00:00Z"))
    d = e.predict(jpeg(), opts(capture={"consent_storage": True, "lesion_ref": "L4"}))       # no training consent
    x = e.predict(jpeg(), cap(patient_ref="P3", captured_at="2027-01-07T10:00:00Z"))         # conflicting outcomes
    for rid, mal, cat in ((a["request_id"], True, "bcc"), (b["request_id"], False, "nevus"),
                          (c["request_id"], False, "seborrheic_keratosis"), (d["request_id"], True, "melanoma"),
                          (x["request_id"], True, "scc"), (x["request_id"], False, "nevus")):
        e.store.save_outcome({"request_id": rid, "malignant": mal, "category": cat, "source": "histopathology"})
    rep = export(tmp_path / "store", tmp_path / "export_v1", "2027-07-01")
    df = pd.read_csv(tmp_path / "export_v1/app_split.csv")
    assert rep["exported"] == 3 and rep["dropped_conflicting_outcomes"] == 1
    assert set(df.isic_id) == {"APP_" + r["request_id"] for r in (a, b, c)}
    assert dict(zip(df.isic_id, df.label))["APP_" + a["request_id"]] == 1
    # P1 has an image after the cut-off, so all of P1 is prospective test; P2 is train or val
    assert set(df[df.isic_id.isin(["APP_" + a["request_id"], "APP_" + b["request_id"]])].split) == {"test_prospective"}
    assert df.loc[df.isic_id == "APP_" + c["request_id"], "split"].item() in ("train", "val")
    assert all((tmp_path / "export_v1/images" / f"{i}.jpg").exists() for i in df.isic_id)
    with pytest.raises(SystemExit):
        export(tmp_path / "store", tmp_path / "export_v1", "2027-07-01")                    # immutable


# ------------------------------------------------------------------------------------------------ bundle + backends
def test_bundle_verification_catches_a_changed_file(tmp_path):
    from medirai_xai.bundle import verify, write_manifest
    b = tmp_path / "b"
    (b / "trees").mkdir(parents=True)
    (b / "BUNDLE.json").write_text(json.dumps(META))
    (b / "trees/x.json").write_text("{}")
    write_manifest(b)
    assert verify(b)["bundle_id"] == "test-bundle"
    (b / "trees/x.json").write_text('{"changed": 1}')
    with pytest.raises(RuntimeError, match="changed"):
        verify(b)


def test_entropy_threshold_is_the_75th_percentile_of_calibrated_tta_entropy(tmp_path):
    from medirai_xai.bundle import binary_entropy, entropy_threshold
    m = np.linspace(-3, 3, 101)
    np.savez(tmp_path / "t.npz", v2_val_margin=m)
    p = 1 / (1 + np.exp(-m / 0.5))
    assert entropy_threshold(tmp_path / "t.npz", 0.5) == pytest.approx(np.quantile(binary_entropy(p), 0.75))


def test_openai_compatible_request_is_greedy_schema_bound_and_turns_qwen3_thinking_off():
    import httpx
    from llm_generate import load_prompt
    from medirai_xai.config import LLMEntry
    from medirai_xai.llm import OpenAICompatible
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"reasons": []}'}}]})
    be = OpenAICompatible(LLMEntry(name="p", backend="openai", model="Qwen/Qwen3-32B", base_url="http://x/v1"),
                          load_prompt("hybrid_v1p"))
    be.client = httpx.Client(base_url="http://x/v1", transport=httpx.MockTransport(handler))
    assert be.generate([[{"role": "user", "content": "hi"}]], [None]) == ['{"reasons": []}']
    assert seen["temperature"] == 0.0 and seen["seed"] == 0
    assert seen["response_format"]["type"] == "json_schema"
    assert seen["chat_template_kwargs"] == {"enable_thinking": False}


def test_probe_reports_whether_the_configured_model_is_actually_served():
    """A quantised build served under its own id must show up as model_not_served, not silently fall back."""
    import httpx
    from llm_generate import load_prompt
    from medirai_xai.config import LLMEntry
    from medirai_xai.llm import OpenAICompatible
    be = OpenAICompatible(LLMEntry(name="p", backend="openai", model="Qwen/Qwen3-32B", base_url="http://x/v1"),
                          load_prompt("hybrid_v1p"))

    def serving(ids):
        return httpx.MockTransport(lambda req: httpx.Response(200, json={"data": [{"id": i} for i in ids]}))
    be.client = httpx.Client(base_url="http://x/v1", transport=serving(["Qwen/Qwen3-32B"]))
    assert be.probe() == "ok"
    be.client = httpx.Client(base_url="http://x/v1", transport=serving(["Qwen/Qwen3-32B-AWQ"]))
    assert be.probe() == "model_not_served"
    be.client = httpx.Client(base_url="http://x/v1", transport=httpx.MockTransport(
        lambda req: (_ for _ in ()).throw(httpx.ConnectError("down"))))
    assert be.probe() == "unreachable"


def test_anthropic_backend_sends_system_and_schema_and_treats_refusal_as_failure(monkeypatch):
    from llm_generate import load_prompt
    from medirai_xai.config import LLMEntry
    calls = []

    class Msgs:
        def __init__(self, stop):
            self.stop = stop

        def create(self, **kw):
            calls.append(kw)
            return SimpleNamespace(stop_reason=self.stop, content=[SimpleNamespace(type="text", text='{"reasons":[]}')])

    def fake_module(stop):
        client = SimpleNamespace(messages=Msgs(stop), beta=SimpleNamespace(messages=Msgs(stop)))
        return SimpleNamespace(Anthropic=lambda **kw: client)
    from medirai_xai import llm
    monkeypatch.setitem(sys.modules, "anthropic", fake_module("end_turn"))
    be = llm.AnthropicBackend(LLMEntry(name="c", backend="anthropic", model="claude-opus-5-5"),
                              load_prompt("hybrid_v1p"))
    out = be.generate([[{"role": "system", "content": "SYS"}, {"role": "user", "content": "U"}]], [None])
    assert out == ['{"reasons":[]}']
    kw = calls[-1]
    assert kw["system"] == "SYS" and kw["messages"] == [{"role": "user", "content": "U"}]
    assert kw["output_config"]["format"]["type"] == "json_schema" and kw["fallbacks"] == "default"
    assert "minItems" not in json.dumps(kw["output_config"]["format"]["schema"])
    monkeypatch.setitem(sys.modules, "anthropic", fake_module("refusal"))
    be = llm.AnthropicBackend(LLMEntry(name="c", backend="anthropic", model="claude-opus-5-5"),
                              load_prompt("hybrid_v1p"))
    with pytest.raises(RuntimeError, match="refused"):
        be.generate([[{"role": "user", "content": "U"}]], [None])


def test_contract_schema_file_matches_the_code():
    """service/schema/openapi.json is generated (service/tools/export_schema.py); regenerate after any change."""
    from medirai_xai.app import create_app
    from medirai_xai.config import Settings
    committed = json.loads((ROOT / "service/schema/openapi.json").read_text(encoding="utf-8"))
    assert committed == json.loads(json.dumps(create_app(settings=Settings(llm=[])).openapi()))
