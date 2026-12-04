"""Language-model backends for the reason sentences, tried in order with the template as the last resort.

Every backend receives exactly the same thing: the prompt built by explain/llm_generate.messages from the number-free
LLM input (concept names, words such as "higher than most benign lesions", direction and strength). No image, no
identifier, no capture metadata and no feature value ever reaches a model (tests/test_service.py checks the bytes).
Whatever a model returns passes the rule verifier (explain/verifier.py) before it is shown; a failure or an error
moves on to the next backend.

  vllm       model loaded inside this process (needs the GPU memory next to the vision models)
  openai     any OpenAI-compatible chat endpoint: a vLLM/TGI server on MedirAI's infrastructure, or a provider
  anthropic  Claude through the Anthropic Messages API (official SDK)
  template   no model: the verified template sentences
"""
import json
import os
import sys

from .config import DEFAULT_PROMPT, EVALUATED_PROMPTS, REPO, LLMEntry

sys.path.insert(0, str(REPO / "explain"))
import llm_input as li  # noqa: E402
from llm_generate import DECODING, TemplateBackend, load_prompt, thinking_model  # noqa: E402


def schema_for(spec):
    return li.REASONS_SCHEMA if spec.get("mode") == "reasons_only" else li.OUTPUT_SCHEMA


def relaxed(schema):
    """Copy without array length bounds (not every provider's JSON-schema mode accepts them; the verifier checks
    the number of reasons anyway)."""
    if isinstance(schema, dict):
        return {k: relaxed(v) for k, v in schema.items() if k not in ("minItems", "maxItems")}
    if isinstance(schema, list):
        return [relaxed(v) for v in schema]
    return schema


class OpenAICompatible:
    """POST {base_url}/chat/completions with greedy, seeded decoding and a JSON-schema response format."""
    def __init__(self, entry: LLMEntry, spec):
        import httpx
        self.name, self.revision, self.entry = entry.model, entry.options.get("revision", "endpoint"), entry
        key = os.environ.get(entry.api_key_env, "") if entry.api_key_env else ""
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.client = httpx.Client(base_url=entry.base_url.rstrip("/"), headers=headers, timeout=entry.timeout_s)
        self.schema = schema_for(spec)

    def payload(self, msgs):
        body = {"model": self.entry.model, "messages": msgs, "temperature": 0.0, "seed": DECODING["seed"],
                "max_tokens": DECODING["max_new_tokens"],
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "explanation", "schema": self.schema, "strict": True}}}
        if thinking_model(self.entry.model):   # Qwen3: thinking off, as in every evaluated run
            body["chat_template_kwargs"] = {"enable_thinking": False}
        body.update(self.entry.options.get("extra_body", {}))
        return body

    def probe(self):
        """'ok' if the endpoint serves exactly this model id, else 'model_not_served' or 'unreachable'."""
        try:
            r = self.client.get("/models", timeout=2.0)
            r.raise_for_status()
            ids = {m.get("id") for m in r.json().get("data", [])}
        except Exception:   # noqa: BLE001 - any failure means the entry cannot be used right now
            return "unreachable"
        return "ok" if self.entry.model in ids else "model_not_served"

    def generate(self, batch_msgs, batch_inputs):
        out = []
        for msgs in batch_msgs:
            r = self.client.post("/chat/completions", json=self.payload(msgs))
            r.raise_for_status()
            out.append(r.json()["choices"][0]["message"]["content"])
        return out


class AnthropicBackend:
    """Claude via the official SDK: system prompt + user turn, JSON-schema structured output. Default model
    claude-opus-5-5 at low effort (short constrained output). Server-side refusal fallback on by default."""
    def __init__(self, entry: LLMEntry, spec):
        import anthropic
        self.anthropic = anthropic
        key = os.environ.get(entry.api_key_env) if entry.api_key_env else None
        self.client = anthropic.Anthropic(api_key=key, timeout=entry.timeout_s, max_retries=1) if key \
            else anthropic.Anthropic(timeout=entry.timeout_s, max_retries=1)
        self.name, self.revision, self.entry = entry.model or "claude-opus-5-5", "api", entry
        self.schema = relaxed(schema_for(spec))

    def generate(self, batch_msgs, batch_inputs):
        out = []
        opts = self.entry.options
        for msgs in batch_msgs:
            system = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
            turns = [m for m in msgs if m["role"] != "system"]
            kwargs = dict(model=self.name, max_tokens=opts.get("max_tokens", 2000), system=system, messages=turns,
                          output_config={"effort": opts.get("effort", "low"),
                                         "format": {"type": "json_schema", "schema": self.schema}})
            if opts.get("fallbacks", "default"):
                resp = self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"],
                                                        fallbacks=opts.get("fallbacks", "default"), **kwargs)
            else:
                resp = self.client.messages.create(**kwargs)
            if resp.stop_reason == "refusal":
                raise RuntimeError("model refused")
            if resp.stop_reason == "max_tokens":
                raise RuntimeError("output truncated")
            out.append(next(b.text for b in resp.content if b.type == "text"))
        return out


class InProcessVLLM:
    def __init__(self, entry: LLMEntry, spec):
        from llm_generate import VLLMBackend
        self.inner = VLLMBackend(entry.model, True, schema_for(spec))
        self.name, self.revision = entry.model, self.inner.revision

    def generate(self, batch_msgs, batch_inputs):
        return self.inner.generate(batch_msgs, batch_inputs)


BACKENDS = {"openai": OpenAICompatible, "anthropic": AnthropicBackend, "vllm": InProcessVLLM}


def prompt_for(entry: LLMEntry):
    version = entry.prompt or EVALUATED_PROMPTS.get(entry.model, DEFAULT_PROMPT)
    evaluated = EVALUATED_PROMPTS.get(entry.model) == version
    return load_prompt(version), evaluated


def build_chain(entries, allow_external=True):
    """[(backend, spec, evaluated, entry)] for the enabled entries; external providers only if allowed."""
    chain = []
    for e in entries:
        if not e.enabled or (e.external and not allow_external):
            continue
        if e.backend == "template":
            chain.append((TemplateBackend(), {"version": "template_v1", "sha256_16": "n/a"}, True, e))
            continue
        spec, evaluated = prompt_for(e)
        chain.append((BACKENDS[e.backend](e, spec), spec, evaluated, e))
    return chain


def describe(chain, probe=False):
    """The chain as /v1/health reports it. probe=True adds 'status' for OpenAI-compatible endpoints (is the configured
    model id actually served there?); other backends report 'not_checked'."""
    out = []
    for b, s, ev, e in chain:
        row = {"name": e.name, "backend": e.backend, "model": getattr(b, "name", e.model), "prompt": s["version"],
               "evaluated": ev, "external": e.external}
        if probe:
            row["status"] = b.probe() if hasattr(b, "probe") else ("ok" if e.backend == "template" else "not_checked")
        out.append(row)
    return out


def outbound_text(spec, inp):
    """Exactly what a backend is sent for one case (used by the privacy test and the audit log)."""
    from llm_generate import messages
    return json.dumps(messages(spec, inp), ensure_ascii=False)
