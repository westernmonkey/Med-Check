from itertools import combinations
import os
import re
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from google import genai as google_genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel

# Load medcheck/.env first and override shell vars so GEMINI_API_KEY in .env wins.
_ENV_FILE = Path(__file__).resolve().parent / ".env"
load_dotenv(_ENV_FILE, override=True)

app = Flask(__name__)
_openai = None  # lazy: OpenAI client type
_gemini: google_genai.Client | None = None
_cached_gemini_key: str | None = None

MAX_DRUGS = 5
FDA_LABEL_URL = "https://api.fda.gov/drug/label.json"


def _env_strip(name: str) -> str:
    v = os.environ.get(name)
    if v is None:
        return ""
    s = str(v).strip()
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        s = s[1:-1].strip()
    return s


def _ai_provider() -> str:
    raw = _env_strip("AI_PROVIDER").lower()
    if raw == "openai":
        return "openai"
    if raw in ("gemini", "google"):
        return "gemini"
    if _env_strip("GEMINI_API_KEY") or _env_strip("GOOGLE_API_KEY"):
        return "gemini"
    if _env_strip("OPENAI_API_KEY"):
        return "openai"
    # This app targets Gemini by default when AI_PROVIDER is unset.
    return "gemini"


def _openai_client():
    global _openai
    from openai import OpenAI

    key = _env_strip("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not configured")
    if _openai is None:
        _openai = OpenAI(api_key=key)
    return _openai


def _gemini_client() -> google_genai.Client:
    global _gemini, _cached_gemini_key
    # Prefer GEMINI_API_KEY; GOOGLE_API_KEY only if Gemini not set (SDK convention).
    key = _env_strip("GEMINI_API_KEY") or _env_strip("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Create a key at https://aistudio.google.com/apikey "
            "and add it to medcheck/.env"
        )
    if _gemini is None or _cached_gemini_key != key:
        # vertexai=False: do not use Vertex / GOOGLE_GENAI_USE_VERTEXAI even if set in the shell.
        _gemini = google_genai.Client(vertexai=False, api_key=key)
        _cached_gemini_key = key
    return _gemini


def _sanitize_drug_query(name: str) -> str:
    """Avoid breaking OpenFDA query syntax from stray quotes."""
    return re.sub(r'["\\]', " ", name).strip()


def _strip_html(text: str) -> str:
    """Remove HTML/XML tags and collapse whitespace so table data becomes readable."""
    cleaned = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


# Fields in the FDA label JSON that may contain interaction-relevant information.
_INTERACTION_FIELDS: list[str] = [
    "drug_interactions",
    "drug_interactions_table",
    "warnings_and_precautions",
    "warnings",
    "precautions",
    "contraindications",
    "information_for_patients",
    "adverse_reactions",
]

# Common aliases / class names so "aspirin" also matches "salicylate", etc.
_DRUG_ALIASES: dict[str, list[str]] = {
    "aspirin": ["salicylate", "salicylates", "salicylic", "antiplatelet"],
    "ibuprofen": ["nsaid", "nsaids", "non-steroidal anti-inflammatory"],
    "naproxen": ["nsaid", "nsaids", "non-steroidal anti-inflammatory"],
    "warfarin": ["anticoagulant", "anticoagulants", "coumarin", "blood thinner"],
    "heparin": ["anticoagulant", "anticoagulants"],
    "clopidogrel": ["antiplatelet"],
    "acetaminophen": ["tylenol"],
    "metformin": ["biguanide"],
}


def _search_terms_for(drug_name: str) -> list[str]:
    """Return the drug name + any known aliases, all lowercased."""
    name = drug_name.lower().strip()
    terms = [name]
    for key, aliases in _DRUG_ALIASES.items():
        if key in name or name in key:
            terms.extend(aliases)
    return list(set(terms))


# ---------- label data is now stored as a dict of field -> list[str] ----------

LabelData = dict[str, list[str]]  # field_name -> list of cleaned text chunks


def get_drug_label(drug_name: str) -> LabelData | None:
    """Fetch the FDA label and return all interaction-relevant fields as parsed text chunks."""
    q = _sanitize_drug_query(drug_name)
    if not q:
        return None
    params = {
        "search": f'openfda.brand_name:"{q}" OR openfda.generic_name:"{q}"',
        "limit": 1,
    }
    fda_key = _env_strip("OPENFDA_API_KEY")
    if fda_key:
        params["api_key"] = fda_key
    try:
        response = requests.get(FDA_LABEL_URL, params=params, timeout=30)
    except requests.RequestException:
        return None
    if response.status_code != 200:
        return None
    data = response.json()
    results = data.get("results", [])
    if not results:
        return None
    label = results[0]

    parsed: LabelData = {}
    for field in _INTERACTION_FIELDS:
        raw = label.get(field)
        if not raw:
            continue
        chunks: list[str] = []
        items = raw if isinstance(raw, list) else [raw]
        for item in items:
            text = _strip_html(str(item)) if "<" in str(item) else str(item).strip()
            if text:
                chunks.append(text)
        if chunks:
            parsed[field] = chunks

    return parsed if parsed else None


def _filter_label_for_other_drug(label: LabelData, other_drug: str) -> str:
    """Extract only sentences/paragraphs from *label* that mention *other_drug* or its class.

    Returns a compact string with [field_name] headers, ready to paste into the prompt.
    If nothing matches, returns the drug_interactions field (first 1500 chars) as fallback.
    """
    terms = _search_terms_for(other_drug)
    hits: list[str] = []

    for field, chunks in label.items():
        for chunk in chunks:
            # Split into sentences (rough: period/semicolon followed by space + uppercase or end)
            sentences = re.split(r"(?<=[.;])\s+", chunk)
            matched = []
            for sent in sentences:
                sent_lower = sent.lower()
                if any(t in sent_lower for t in terms):
                    matched.append(sent.strip())
            if matched:
                hits.append(f"[{field}] " + " ".join(matched))

    if hits:
        return "\n".join(hits)

    # Fallback: if no direct mention found, return the drug_interactions field raw (truncated)
    di = label.get("drug_interactions", [])
    if di:
        return f"[drug_interactions] {di[0][:1500]}"

    # Last resort: return the first available field truncated
    for field, chunks in label.items():
        return f"[{field}] {chunks[0][:1500]}"

    return "No FDA interaction data available."


class InteractionResult(BaseModel):
    drug_a: str
    drug_b: str
    severity: str  # "Major", "Moderate", "Minor", or "Unknown"
    summary: str
    mechanism: str
    symptoms_to_watch: list[str]
    recommendation: str
    fda_sourced: bool


def _build_pair_prompt(drug_a: str, drug_b: str, text_a: str, text_b: str) -> str:
    return f"""
You are a clinical pharmacist. Below are FDA drug label excerpts that specifically mention the other drug or its drug class.

Mentions of {drug_b} found in {drug_a}'s FDA label:
{text_a[:3000]}

Mentions of {drug_a} found in {drug_b}'s FDA label:
{text_b[:3000]}

Task: Based on the FDA excerpts above, analyze the interaction between {drug_a} and {drug_b}.
- Set drug_a to exactly "{drug_a}" and drug_b to exactly "{drug_b}".
- Set severity to "Major", "Moderate", "Minor", or "Unknown".
- Set fda_sourced to true if the excerpts contain relevant interaction info; false if they don't.
- Write the summary for a patient (non-medical language), about two sentences.
- Explain the mechanism in one plain sentence.
- List exactly 3 symptoms the patient should watch for (short phrases).
- Give one clear recommendation.
"""


def analyze_pair_openai(drug_a: str, drug_b: str, text_a: str, text_b: str) -> InteractionResult:
    prompt = _build_pair_prompt(drug_a, drug_b, text_a, text_b)
    response = _openai_client().beta.chat.completions.parse(
        model="gpt-4o-2024-08-06",
        messages=[{"role": "user", "content": prompt}],
        response_format=InteractionResult,
    )
    parsed = response.choices[0].message.parsed
    if parsed is None:
        raise RuntimeError("Model returned no parsed result")
    return parsed


def _gemini_key_hint_on_auth_error(exc: BaseException) -> str:
    msg = str(exc)
    if "API_KEY_INVALID" in msg or "API key" in msg or "API Key not found" in msg:
        return (
            f"{msg} "
            "If the key works in Google AI Studio, check: (1) no quotes/spaces around the key in .env, "
            "(2) Google Cloud Console → APIs & Services → Credentials → this key → "
            "Application restrictions = None (or IP) for server use, not Android/iOS only; "
            "(3) Generative Language API enabled for the key’s project. "
            "Restart the Flask app after changing .env."
        )
    return msg


def _gemini_retry_after_seconds(exc: BaseException) -> float | None:
    m = re.search(r"Please retry in ([\d.]+)\s*s", str(exc), re.IGNORECASE)
    if m:
        return min(float(m.group(1)), 120.0)
    return None


def _gemini_model_chain() -> list[str]:
    """Primary + fallbacks; free-tier quotas are per-model so fallbacks avoid 429 on one model."""
    primary = _env_strip("GEMINI_MODEL") or "gemini-2.5-flash"
    raw = _env_strip("GEMINI_MODEL_FALLBACKS")
    if raw:
        fallbacks = [x.strip() for x in raw.split(",") if x.strip()]
    else:
        fallbacks = ["gemini-2.5-flash-lite"]
    chain: list[str] = []
    for m in [primary] + fallbacks:
        if m and m not in chain:
            chain.append(m)
    return chain


def _gemini_inter_pair_delay_sec() -> float:
    try:
        return max(0.0, float(_env_strip("GEMINI_INTER_PAIR_DELAY_SEC") or "1.0"))
    except ValueError:
        return 1.0


def _gemini_generate_parsed(client: google_genai.Client, model: str, prompt: str) -> InteractionResult:
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=genai_types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=InteractionResult,
        ),
    )
    text = (response.text or "").strip()
    if not text:
        raise RuntimeError("Gemini returned empty response")
    return InteractionResult.model_validate_json(text)


def analyze_pair_gemini(drug_a: str, drug_b: str, text_a: str, text_b: str) -> InteractionResult:
    prompt = _build_pair_prompt(drug_a, drug_b, text_a, text_b)
    client = _gemini_client()
    models = _gemini_model_chain()
    last: BaseException | None = None
    for idx, model in enumerate(models):
        try:
            return _gemini_generate_parsed(client, model, prompt)
        except genai_errors.ClientError as e:
            last = e
            code = getattr(e, "code", None)
            # 429 = quota; 404 = bad model id; 503 = overload — try next candidate in the chain.
            if code not in (429, 404, 503):
                raise RuntimeError(_gemini_key_hint_on_auth_error(e)) from e
            if idx == len(models) - 1:
                break
            continue
        except genai_errors.ServerError as e:
            raise RuntimeError(str(e)) from e
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(_gemini_key_hint_on_auth_error(e)) from e

    delay = _gemini_retry_after_seconds(last) if last else None
    if delay is not None and last and getattr(last, "code", None) == 429 and models:
        time.sleep(min(delay, 30.0))
        try:
            return _gemini_generate_parsed(client, models[0], prompt)
        except genai_errors.ClientError as e2:
            last = e2
        except Exception as e2:  # noqa: BLE001
            raise RuntimeError(_gemini_key_hint_on_auth_error(e2)) from e2

    tail = (
        " Gemini free-tier limits are separate per model. "
        "In medcheck/.env try GEMINI_MODEL=gemini-2.5-flash and "
        "GEMINI_MODEL_FALLBACKS=gemini-2.5-flash-lite (comma-separated). "
        "See https://ai.google.dev/gemini-api/docs/rate-limits and https://ai.google.dev/pricing "
        f"Tried: {', '.join(models)}."
    )
    raise RuntimeError((str(last) if last else "RESOURCE_EXHAUSTED (429)") + tail)


def analyze_pair(drug_a: str, drug_b: str, text_a: str, text_b: str) -> InteractionResult:
    p = _ai_provider()
    if p == "gemini":
        return analyze_pair_gemini(drug_a, drug_b, text_a, text_b)
    return analyze_pair_openai(drug_a, drug_b, text_a, text_b)


def _check_ai_config() -> str | None:
    p = _ai_provider()
    if p == "gemini":
        if not (_env_strip("GEMINI_API_KEY") or _env_strip("GOOGLE_API_KEY")):
            return "GEMINI_API_KEY is not configured. Add it to medcheck/.env (see .env.example)."
        return None
    if not _env_strip("OPENAI_API_KEY"):
        return "OPENAI_API_KEY is not configured."
    return None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    err = _check_ai_config()
    if err:
        return jsonify({"error": err}), 500

    data = request.get_json(silent=True) or {}
    raw_drugs = data.get("drugs", [])
    drugs = []
    for d in raw_drugs:
        if isinstance(d, str):
            s = d.strip()
            if s:
                drugs.append(s)
    if len(drugs) < 2:
        return jsonify({"error": "Enter at least 2 drugs"}), 400
    if len(drugs) > MAX_DRUGS:
        return jsonify({"error": f"Enter at most {MAX_DRUGS} drugs"}), 400

    labels: dict[str, LabelData] = {}
    not_found: list[str] = []
    for drug in drugs:
        label = get_drug_label(drug)
        if label:
            labels[drug] = label
        else:
            not_found.append(drug)

    pairs = list(combinations(drugs, 2))
    results: list[dict] = []
    errors: list[dict] = []
    use_gemini = _ai_provider() == "gemini"

    for i, (drug_a, drug_b) in enumerate(pairs):
        if use_gemini and i > 0:
            time.sleep(_gemini_inter_pair_delay_sec())

        # Filter each label to only sentences mentioning the OTHER drug
        label_a = labels.get(drug_a)
        label_b = labels.get(drug_b)
        text_a = _filter_label_for_other_drug(label_a, drug_b) if label_a else "No FDA data found for this product."
        text_b = _filter_label_for_other_drug(label_b, drug_a) if label_b else "No FDA data found for this product."

        try:
            result = analyze_pair(drug_a, drug_b, text_a, text_b)
            results.append(result.model_dump())
        except Exception as e:  # noqa: BLE001 — surface model/API failures to client
            errors.append(
                {
                    "drug_a": drug_a,
                    "drug_b": drug_b,
                    "error": str(e),
                }
            )

    return jsonify(
        {
            "results": results,
            "errors": errors,
            "not_found": not_found,
            "total_pairs": len(pairs),
            "ai_provider": _ai_provider(),
        }
    )


if __name__ == "__main__":
    app.run(debug=True)
