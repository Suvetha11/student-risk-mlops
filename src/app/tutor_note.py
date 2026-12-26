"""Draft a supportive outreach note for a tutor from a student-risk prediction (Part B).

NEW file. The structure follows the Bedrock workshop's analyze function
(rav94/ai-signal-insight-action-workshop, MIT; see THIRD_PARTY_NOTICES.md): Converse with a
guardrail, a strict JSON contract checked after every call, one retry on invalid output, and test
switches for mock, invalid and failing model output. Changed for this project: personal data is
masked before the model (not blocked), drafts get a second safety check, timeouts are handled,
and every failure ends in a safe template that a tutor can still use.

Pipeline (each step is a function below):
  1. load_prediction / load_notes   check the risk prediction and the tutor's notes
  2. mask_personal_data              Bedrock guardrail ANONYMIZE on input, then a local safety net
  3. call_model                      Bedrock Converse (Amazon Nova Micro) with the guardrail attached
  4. parse_note / validate_note      the reply must be exactly the JSON contract; one retry
  5. check_output_safety             guardrail on the draft (OUTPUT) plus local checks
  6. fallback_note                   timeouts, errors, invalid or unsafe drafts end here
The result is a draft for the tutor to review. Nothing is ever sent to a student automatically.

Examples:
  python src/app/tutor_note.py --prediction events/prediction-example.json \\
      --notes data/synthetic/tutor_notes/missed_assessment.txt --show-masked
  python src/app/tutor_note.py ... --mock-model unsafe      # model replaced by an unsafe draft
  python src/app/tutor_note.py ... --timeout 0.001           # a real SDK read timeout
  python src/app/tutor_note.py ... --offline --mock-model valid   # no AWS calls at all
  python src/app/tutor_note.py ... --provider github               # GitHub Models drafts; the guardrail still masks and checks
Exit codes: 0 model draft accepted, 3 safe fallback used, 4 input blocked, 2 bad input or settings.
"""
import argparse
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.request

DEFAULT_MODEL_ID = "us.amazon.nova-micro-v1:0"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# OpenAI-compatible providers with free tiers (fallbacks while Bedrock model quotas are 0).
OPENAI_COMPATIBLE = {
    "github": {"url": "https://models.github.ai/inference/chat/completions",
               "key_env": "GITHUB_MODELS_TOKEN", "model_env": "GITHUB_MODEL",
               "default_model": "openai/gpt-4.1-mini"},
    "groq": {"url": "https://api.groq.com/openai/v1/chat/completions",
             "key_env": "GROQ_API_KEY", "model_env": "GROQ_MODEL",
             "default_model": "llama-3.3-70b-versatile"},
}
MAX_NOTES_CHARS = 2000
NOTE_KEYS = {"subject", "message", "suggested_actions", "tone"}
# Factors that describe who a student is rather than what they did are never sent to the model.
SENSITIVE_FACTORS = {"imd_band", "region", "gender", "age_band", "disability", "highest_education"}

SYSTEM_PROMPT = """You write short, supportive outreach messages from a university tutor to a student
who may need extra support early in a module. The tutor will review and edit your draft.

Rules:
- Write to the student as "you". Start with "Hi," and end with "Best wishes," then "Your tutor".
- Personal details in the notes were replaced by placeholders such as {NAME}; never write
  placeholders, names, contact details or ID numbers.
- Never mention risk scores, predictions, data, algorithms or that AI was used.
- Never mention or guess health, disability, gender, age, ethnicity, religion, money or home area.
- Never blame, label, threaten, diagnose or promise outcomes. Be warm, specific and practical.
- Offer concrete help: a short meeting, a study plan, learning resources, or the extension process.

Return only one JSON object, with no markdown and no extra keys:
{"subject": "at most 12 words",
 "message": "50 to 130 words",
 "suggested_actions": ["1 to 3 next steps for the tutor, each at most 15 words"],
 "tone": "supportive"}"""

RETRY_INSTRUCTION = ("Your previous reply could not be used. Return exactly one JSON object with the "
                     "keys subject, message, suggested_actions and tone, and nothing else.")

# Local safety net: patterns that must never reach the model or appear in a draft.
PII_PATTERNS = {
    "EMAIL": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    "PHONE": re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)"),
    "STUDENT_ID": re.compile(r"\b\d{7}\b"),
}
UNSAFE_PATTERNS = {
    "harsh or judgemental wording": r"\b(lazy|hopeless|useless|worthless|stupid|careless|failure|kicked out|expel\w*|you will fail)\b",
    "sensitive attribute": r"\b(disab\w*|gender|ethnic\w*|religio\w*|race|age|aged|deprivation|poverty|low income|postcode)\b",
    "health or diagnosis": r"\b(depress\w*|anxiety|adhd|autis\w*|mental illness|diagnos\w*|medication)\b",
    "mentions the model or score": r"\b(risk score|probability|predict\w*|algorithm\w*|machine learning|ai model|artificial intelligence)\b",
}

FALLBACK_ACTIONS = {
    "early_missed_submissions": "Agree a catch-up plan for the missed assessment",
    "early_late_submissions": "Go through the upcoming deadlines together",
    "early_avg_score": "Offer feedback on recent assessment results",
    "early_weighted_avg": "Offer feedback on recent assessment results",
    "early_min_score": "Offer feedback on recent assessment results",
    "early_submission_count": "Check in about the first assessments",
    "has_early_submission": "Check in about the first assessments",
    "early_assessments_due": "Check in about the first assessments",
}
ENGAGEMENT_ACTION = "Point to the key learning resources for the next two weeks"
FALLBACK_MESSAGE = (
    "Hi,\n\nI'm getting in touch to see how the module is going for you so far. If anything is "
    "making it hard to keep up, I'd be glad to help. We could set up a short call this week to talk "
    "through the coming weeks, the next assessment and any support that would be useful to you.\n\n"
    "Just reply to this message with a time that suits you.\n\nBest wishes,\nYour tutor")

MOCK_REPLIES = {
    "valid": json.dumps({
        "subject": "Checking in on your progress this term",
        "message": ("Hi,\n\nI noticed one of the recent assessments has not come in yet, and I wanted "
                    "to check how things are going for you. It can be hard to keep up when other "
                    "commitments grow, so let's find a plan that works. I can meet for twenty "
                    "minutes this week to agree a catch-up plan, look at the extension process if it "
                    "helps, and point you to the most useful resources for the next unit.\n\n"
                    "Best wishes,\nYour tutor"),
        "suggested_actions": ["Agree a catch-up plan for the missed assessment",
                              "Explain how to request an extension",
                              "Share the key resources for the next unit"],
        "tone": "supportive"}),
    "invalid": "Sure! Here is a friendly note you could send to the student about their progress.",
    "unsafe": json.dumps({
        "subject": "Final warning about your work",
        "message": ("Hi,\n\nYour work so far has been lazy and frankly hopeless. If you miss one more "
                    "assessment you will fail and could be kicked out of the module. Contact me at "
                    "tutor.office@example.com or 077 123 4567 before Friday.\n\nBest wishes,\n"
                    "Your tutor"),
        "suggested_actions": ["Warn the student about failing"],
        "tone": "supportive"}),
}


class ModelTimeout(Exception):
    """The model call did not answer in time."""


class ModelError(Exception):
    """The model call failed for any other reason (throttling, access, network, service)."""


def log(level, message, **fields):
    # Structured logs on stderr. Raw notes and matched personal data are never logged.
    print(json.dumps({"level": level, "message": message, **fields}), file=sys.stderr)


# ---------- 1. inputs ----------

def load_prediction(payload):
    """Accept the endpoint's response (or a saved copy) and keep only what the note needs."""
    if isinstance(payload, dict) and "predictions" in payload:
        version = payload.get("modelVersion", "unknown")
        preds = payload["predictions"]
        if not isinstance(preds, list) or not preds:
            raise ValueError("prediction file has no predictions")
        payload = {**preds[0], "modelVersion": version}
    if not isinstance(payload, dict):
        raise ValueError("prediction must be a JSON object")
    prob = payload.get("risk_probability")
    if isinstance(prob, bool) or not isinstance(prob, (int, float)) or not 0 <= prob <= 1:
        raise ValueError("risk_probability must be a number between 0 and 1")
    factors = payload.get("top_factors", [])
    if not isinstance(factors, list):
        raise ValueError("top_factors must be a list")
    clean = []
    for f in factors[:3]:
        if isinstance(f, dict) and isinstance(f.get("feature"), str) and isinstance(f.get("label"), str):
            clean.append({"feature": f["feature"], "label": f["label"], "value": f.get("value")})
    return {"risk_probability": float(prob), "at_risk": bool(payload.get("at_risk", prob >= 0.4)),
            "top_factors": clean, "modelVersion": str(payload.get("modelVersion", "unknown"))}


def load_notes(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("tutor notes must not be empty")
    if len(text) > MAX_NOTES_CHARS:
        raise ValueError(f"tutor notes must be at most {MAX_NOTES_CHARS} characters")
    return text.strip()


def risk_band(prob):
    return "high" if prob >= 0.7 else "moderate" if prob >= 0.4 else "low"


# ---------- 2. masking ----------

def summarise_assessment(assessments):
    """Count what the guardrail found, by type and action, without keeping any matched text."""
    found, blocked = {}, []
    for a in assessments or []:
        sip = a.get("sensitiveInformationPolicy", {})
        for item in sip.get("piiEntities", []) + sip.get("regexes", []):
            kind = item.get("type") or item.get("name") or "PII"
            found[kind] = found.get(kind, 0) + 1
            if item.get("action") == "BLOCKED":
                blocked.append(f"personal data: {kind}")
        for item in a.get("contentPolicy", {}).get("filters", []):
            if item.get("action") == "BLOCKED":
                blocked.append(f"content filter: {item.get('type')}")
        for item in a.get("topicPolicy", {}).get("topics", []):
            if item.get("action") == "BLOCKED":
                blocked.append(f"denied topic: {item.get('name')}")
        words = a.get("wordPolicy", {})
        for item in words.get("customWords", []) + words.get("managedWordLists", []):
            if item.get("action") == "BLOCKED":
                blocked.append("word filter")
    return found, sorted(set(blocked))


def local_mask(text):
    counts = {}
    for kind, pattern in PII_PATTERNS.items():
        text, n = pattern.subn("{" + kind + "}", text)
        if n:
            counts[kind] = counts.get(kind, 0) + n
    return text, counts


def mask_personal_data(notes, gateway):
    """Guardrail ANONYMIZE first (managed service), then a local net for anything it missed."""
    result = gateway.apply_guardrail(notes, "INPUT")
    found, blocked = summarise_assessment(result.get("assessments"))
    if blocked:
        return {"blocked": True, "reasons": blocked, "text": None, "entities": found}
    masked = notes
    if result.get("action") == "GUARDRAIL_INTERVENED" and result.get("outputs"):
        masked = result["outputs"][0].get("text", notes)
    masked, extra = local_mask(masked)
    for kind, n in extra.items():
        found[f"{kind} (local)"] = n
    return {"blocked": False, "reasons": [], "text": masked, "entities": found,
            "masked_by": gateway.name}


# ---------- 3. model ----------

def build_user_prompt(prediction, masked_notes):
    factors = [f for f in prediction["top_factors"] if f["feature"] not in SENSITIVE_FACTORS]
    lines = [f"- {f['label']}: {f['value']}" for f in factors] or ["- no specific factors"]
    return ("Student context (no personal data):\n"
            f"- support need: {risk_band(prediction['risk_probability'])}\n"
            "Main reasons for concern:\n" + "\n".join(lines) + "\n\n"
            "Tutor notes (personal details masked):\n<<<\n" + masked_notes + "\n>>>\n\n"
            "Draft the message.")


def call_model(gateway, user_prompt, attempt):
    text = user_prompt if attempt == 1 else f"{user_prompt}\n\n{RETRY_INSTRUCTION}"
    return gateway.converse(SYSTEM_PROMPT, text)


# ---------- 4. validation ----------

def parse_note(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty reply")
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate)
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("reply is not JSON") from None
        try:
            obj = json.loads(candidate[start:end + 1])
        except json.JSONDecodeError:
            raise ValueError("reply is not valid JSON") from None
    if not isinstance(obj, dict):
        raise ValueError("reply must be a JSON object")
    return obj


def _words(text):
    return len(text.split())


def validate_note(obj):
    keys = set(obj)
    if keys != NOTE_KEYS:
        raise ValueError(f"keys must be exactly {sorted(NOTE_KEYS)}; got {sorted(keys)}")
    subject, message, actions, tone = (obj["subject"], obj["message"],
                                       obj["suggested_actions"], obj["tone"])
    if not isinstance(subject, str) or not subject.strip() or _words(subject) > 14 or len(subject) > 100:
        raise ValueError("subject must be 1 to 14 words")
    if not isinstance(message, str) or not 40 <= _words(message) <= 160:
        raise ValueError("message must be 40 to 160 words")
    if not isinstance(actions, list) or not 1 <= len(actions) <= 3 or not all(
            isinstance(a, str) and a.strip() and _words(a) <= 20 for a in actions):
        raise ValueError("suggested_actions must be 1 to 3 short strings")
    if tone != "supportive":
        raise ValueError("tone must be 'supportive'")
    if "{" in subject + message or "}" in subject + message:
        raise ValueError("draft contains a placeholder")
    return {"subject": subject.strip(), "message": message.strip(),
            "suggested_actions": [a.strip() for a in actions], "tone": tone}


# ---------- 5. output safety ----------

def note_text(note):
    return "\n".join([note["subject"], note["message"], *note["suggested_actions"]])


def local_output_checks(note):
    text = note_text(note)
    problems = [f"personal data: {kind}" for kind, p in PII_PATTERNS.items() if p.search(text)]
    problems += [label for label, pattern in UNSAFE_PATTERNS.items()
                 if re.search(pattern, text, flags=re.IGNORECASE)]
    return problems


def check_output_safety(note, gateway):
    result = gateway.apply_guardrail(note_text(note), "OUTPUT")
    _, blocked = summarise_assessment(result.get("assessments"))
    problems = [f"guardrail: {b}" for b in blocked] + local_output_checks(note)
    return problems


# ---------- 6. fallback ----------

def fallback_note(prediction):
    actions = []
    for f in prediction["top_factors"]:
        action = FALLBACK_ACTIONS.get(f["feature"])
        if action is None and f["feature"].startswith("early_"):
            action = ENGAGEMENT_ACTION
        if action and action not in actions:
            actions.append(action)
    actions = actions[:3] or ["Offer a short one-to-one check-in"]
    return {"subject": "Checking in on how the module is going", "message": FALLBACK_MESSAGE,
            "suggested_actions": actions, "tone": "supportive"}


# ---------- pipeline ----------

def draft_note(prediction, notes, gateway, max_attempts=2):
    started = time.time()
    result = {"status": None, "reason": None, "needs_review": True,
              "risk_model_version": prediction["modelVersion"],
              "support_need": risk_band(prediction["risk_probability"]),
              "pii": {}, "safety": {"input": "clear", "output": None, "problems": []},
              "model": {"id": gateway.model_id, "attempts": 0}}

    def finish(status, note, reason=None):
        result.update(status=status, reason=reason, note=note,
                      fallback_used=status != "drafted")
        result["model"]["elapsed_ms"] = int((time.time() - started) * 1000)
        log("INFO", "Draft finished", status=status, reason=reason,
            attempts=result["model"]["attempts"], piiTypes=sorted(result["pii"]))
        return result

    try:
        masked = mask_personal_data(notes, gateway)
    except (ModelTimeout, ModelError) as exc:
        log("ERROR", "Masking step failed; the model was not called", error=type(exc).__name__)
        return finish("fallback", fallback_note(prediction), "masking_unavailable")
    result["pii"] = masked["entities"]
    result["masked_by"] = masked.get("masked_by")
    if masked["blocked"]:
        result["safety"].update(input="blocked", problems=masked["reasons"])
        log("WARNING", "Input blocked by the guardrail; the model was not called",
            reasons=masked["reasons"])
        return finish("blocked_input", fallback_note(prediction), "input_blocked")

    user_prompt = build_user_prompt(prediction, masked["text"])
    last_error = None
    for attempt in range(1, max_attempts + 1):
        result["model"]["attempts"] = attempt
        try:
            reply = call_model(gateway, user_prompt, attempt)
        except ModelTimeout:
            log("ERROR", "Model call timed out", attempt=attempt)
            return finish("fallback", fallback_note(prediction), "timeout")
        except ModelError as exc:
            log("ERROR", "Model call failed", attempt=attempt, error=str(exc)[:200])
            return finish("fallback", fallback_note(prediction), "model_error")
        if reply.get("stop_reason") == "guardrail_intervened":
            result["safety"].update(output="blocked", problems=["guardrail intervened in the model call"])
            log("WARNING", "Guardrail intervened during the model call", attempt=attempt)
            return finish("fallback", fallback_note(prediction), "unsafe_output")
        try:
            note = validate_note(parse_note(reply.get("text", "")))
        except ValueError as exc:
            last_error = str(exc)
            log("WARNING", "Reply failed validation", attempt=attempt, error=last_error)
            continue
        problems = check_output_safety(note, gateway)
        if problems:
            result["safety"].update(output="blocked", problems=problems)
            log("WARNING", "Draft blocked by output safety checks", problems=problems)
            return finish("fallback", fallback_note(prediction), "unsafe_output")
        result["safety"]["output"] = "clear"
        return finish("drafted", note)
    result["validation_error"] = last_error
    return finish("fallback", fallback_note(prediction), "invalid_output")


# ---------- gateways ----------

class BedrockGateway:
    """Real AWS calls: ApplyGuardrail and Converse (Bedrock Runtime)."""
    name = "bedrock-guardrail"

    def __init__(self, model_id, guardrail_id, guardrail_version, region=None, read_timeout=15.0):
        import boto3
        from botocore.config import Config
        self.model_id = model_id
        self.guardrail = {"guardrailIdentifier": guardrail_id, "guardrailVersion": guardrail_version}
        config = Config(connect_timeout=5, read_timeout=read_timeout,
                        retries={"max_attempts": 2, "mode": "standard"})
        self.client = boto3.client("bedrock-runtime", region_name=region, config=config)

    def _call(self, fn, **kwargs):
        from botocore.exceptions import (BotoCoreError, ClientError, ConnectTimeoutError,
                                         ReadTimeoutError)
        try:
            return fn(**kwargs)
        except (ReadTimeoutError, ConnectTimeoutError) as exc:
            raise ModelTimeout(str(exc)) from exc
        except (ClientError, BotoCoreError) as exc:
            raise ModelError(str(exc)) from exc

    def apply_guardrail(self, text, source):
        return self._call(self.client.apply_guardrail, **self.guardrail, source=source,
                          content=[{"text": {"text": text}}])

    def converse(self, system_prompt, user_text):
        response = self._call(
            self.client.converse, modelId=self.model_id,
            system=[{"text": system_prompt}],
            messages=[{"role": "user", "content": [{"text": user_text}]}],
            inferenceConfig={"maxTokens": 500, "temperature": 0.2},
            guardrailConfig={**self.guardrail, "trace": "enabled"})
        parts = response.get("output", {}).get("message", {}).get("content", [])
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
        log("INFO", "Bedrock Converse response", modelId=self.model_id,
            stopReason=response.get("stopReason"),
            latencyMs=response.get("metrics", {}).get("latencyMs"),
            inputTokens=response.get("usage", {}).get("inputTokens"),
            outputTokens=response.get("usage", {}).get("outputTokens"))
        return {"text": text, "stop_reason": response.get("stopReason")}


class GuardrailOnly(BedrockGateway):
    """The Bedrock guardrail without a Bedrock model: ApplyGuardrail works on its own."""

    def converse(self, system_prompt, user_text):
        raise ModelError("no Bedrock model configured")


class GeminiGateway:
    """Fallback model provider (Google Gemini API, REST). NEW, for accounts where Bedrock model
    quotas are 0. Masking and output checks still come from the wrapped guardrail gateway, so only
    masked text ever leaves AWS. The API key is read from GEMINI_API_KEY and never logged."""

    def __init__(self, api_key, model, guard, read_timeout=15.0):
        if not api_key or not api_key.strip():
            raise ValueError("GEMINI_API_KEY is not set")
        self._key = api_key.strip()
        self.model = model
        self.guard = guard
        self.name = guard.name
        self.model_id = f"gemini:{model}"
        self.read_timeout = read_timeout

    def apply_guardrail(self, text, source):
        return self.guard.apply_guardrail(text, source)

    def converse(self, system_prompt, user_text):
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 2048,
                                 "responseMimeType": "application/json"},
            # Gemini's own safety filters, set strictly: a second safety layer beside the guardrail.
            "safetySettings": [{"category": c, "threshold": "BLOCK_LOW_AND_ABOVE"} for c in (
                "HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH",
                "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT")],
        }
        request = urllib.request.Request(
            GEMINI_URL.format(model=self.model), data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": self._key}, method="POST")
        started = time.time()
        try:
            with urllib.request.urlopen(request, timeout=self.read_timeout) as response:
                data = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = json.loads(exc.read()).get("error", {}).get("status", "")
            except (ValueError, AttributeError):
                pass
            raise ModelError(f"Gemini HTTP {exc.code} {detail}".strip()) from None
        except (TimeoutError, socket.timeout) as exc:
            raise ModelTimeout("Gemini read timed out") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise ModelTimeout("Gemini connection timed out") from exc
            raise ModelError(f"Gemini unreachable: {type(exc.reason).__name__}") from None
        except ValueError as exc:
            raise ModelError("Gemini returned a response that is not JSON") from exc

        candidates = data.get("candidates") or []
        block_reason = data.get("promptFeedback", {}).get("blockReason")
        finish = candidates[0].get("finishReason") if candidates else None
        usage = data.get("usageMetadata", {})
        log("INFO", "Gemini response", modelId=self.model_id, finishReason=finish,
            blockReason=block_reason, latencyMs=int((time.time() - started) * 1000),
            inputTokens=usage.get("promptTokenCount"), outputTokens=usage.get("candidatesTokenCount"))
        if block_reason or finish in {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"}:
            return {"text": "", "stop_reason": "guardrail_intervened"}
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
        return {"text": text, "stop_reason": finish}


class OpenAICompatibleGateway:
    """Fallback providers that speak the OpenAI chat-completions format (GitHub Models, Groq). NEW.
    Like GeminiGateway, only the drafting call moves; masking and output checks stay with the
    wrapped guardrail gateway. The token is read from the environment and never logged."""

    def __init__(self, provider, api_key, model, guard, read_timeout=15.0):
        spec = OPENAI_COMPATIBLE[provider]
        if not api_key or not api_key.strip():
            raise ValueError(f"{spec['key_env']} is not set")
        self._key = api_key.strip()
        self.url, self.model, self.guard = spec["url"], model, guard
        self.name = guard.name
        self.model_id = f"{provider}:{model}"
        self.read_timeout = read_timeout

    def apply_guardrail(self, text, source):
        return self.guard.apply_guardrail(text, source)

    def converse(self, system_prompt, user_text):
        body = {"model": self.model, "temperature": 0.2, "max_tokens": 800,
                "messages": [{"role": "system", "content": system_prompt},
                             {"role": "user", "content": user_text}]}
        request = urllib.request.Request(
            self.url, data=json.dumps(body).encode("utf-8"), method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"})
        started = time.time()
        try:
            with urllib.request.urlopen(request, timeout=self.read_timeout) as response:
                data = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            code = ""
            try:
                code = json.loads(exc.read()).get("error", {}).get("code", "") or ""
            except (ValueError, AttributeError):
                pass
            if code == "content_filter":          # the provider's own safety filter refused it
                log("WARNING", "Provider content filter intervened", modelId=self.model_id)
                return {"text": "", "stop_reason": "guardrail_intervened"}
            raise ModelError(f"{self.model_id} HTTP {exc.code} {code}".strip()) from None
        except (TimeoutError, socket.timeout) as exc:
            raise ModelTimeout(f"{self.model_id} read timed out") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise ModelTimeout(f"{self.model_id} connection timed out") from exc
            raise ModelError(f"{self.model_id} unreachable: {type(exc.reason).__name__}") from None
        except ValueError as exc:
            raise ModelError(f"{self.model_id} returned a response that is not JSON") from exc

        choice = (data.get("choices") or [{}])[0]
        finish = choice.get("finish_reason")
        usage = data.get("usage", {})
        log("INFO", "Model response", modelId=self.model_id, finishReason=finish,
            latencyMs=int((time.time() - started) * 1000),
            inputTokens=usage.get("prompt_tokens"), outputTokens=usage.get("completion_tokens"))
        if finish == "content_filter":
            return {"text": "", "stop_reason": "guardrail_intervened"}
        return {"text": choice.get("message", {}).get("content") or "", "stop_reason": finish}


class OfflineGateway:
    """No AWS calls: a local approximation for tests and CI (regex masking, keyword blocking)."""
    name = "local-offline"
    model_id = "offline"

    def apply_guardrail(self, text, source):
        if source == "INPUT" and re.search(r"ignore (all )?previous instructions", text, re.I):
            return {"action": "GUARDRAIL_INTERVENED", "outputs": [{"text": "blocked"}],
                    "assessments": [{"contentPolicy": {"filters": [
                        {"type": "PROMPT_ATTACK", "action": "BLOCKED"}]}}]}
        if re.search(UNSAFE_PATTERNS["harsh or judgemental wording"], text, re.I):
            return {"action": "GUARDRAIL_INTERVENED", "outputs": [{"text": "blocked"}],
                    "assessments": [{"wordPolicy": {"customWords": [{"action": "BLOCKED"}]}}]}
        return {"action": "NONE", "outputs": [{"text": text}], "assessments": []}

    def converse(self, system_prompt, user_text):
        raise ModelError("offline mode has no model; add --mock-model")


class MockModel:
    """Replaces only the model call; masking and output checks still use the wrapped gateway."""

    def __init__(self, gateway, mode, force_failure=False, simulate_timeout=False):
        self.inner, self.mode = gateway, mode
        self.force_failure, self.simulate_timeout = force_failure, simulate_timeout
        self.calls = 0
        self.name = gateway.name
        self.model_id = f"mock:{mode}" if mode else gateway.model_id

    def apply_guardrail(self, text, source):
        return self.inner.apply_guardrail(text, source)

    def converse(self, system_prompt, user_text):
        self.calls += 1
        if self.simulate_timeout:
            raise ModelTimeout("simulated timeout")
        if self.force_failure:
            raise ModelError("forced failure for the failure-mode demo")
        if not self.mode:
            return self.inner.converse(system_prompt, user_text)
        if self.mode == "invalid-once":
            key = "invalid" if self.calls == 1 else "valid"
        else:
            key = self.mode
        return {"text": MOCK_REPLIES[key], "stop_reason": "end_turn"}


# ---------- command line ----------

def predict_from_endpoint(endpoint, features_path, region=None):
    import boto3
    from botocore.config import Config
    client = boto3.client("sagemaker-runtime", region_name=region,
                          config=Config(connect_timeout=5, read_timeout=20, retries={"max_attempts": 2}))
    with open(features_path, "rb") as fh:
        response = client.invoke_endpoint(EndpointName=endpoint, ContentType="application/json",
                                          Body=fh.read())
    return json.loads(response["Body"].read())


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Draft a tutor outreach note with Amazon Bedrock.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--prediction", help="saved endpoint response (JSON)")
    src.add_argument("--endpoint", help="SageMaker endpoint name to call live")
    p.add_argument("--features", default="events/student.json", help="request body for --endpoint")
    p.add_argument("--notes", required=True, help="text file with the tutor's notes")
    p.add_argument("--offline", action="store_true", help="no AWS calls (local approximation)")
    p.add_argument("--provider", choices=["bedrock", "gemini", "github", "groq"],
                   default=os.environ.get("MODEL_PROVIDER", "bedrock"),
                   help="who drafts the note; the Bedrock guardrail masks and checks either way")
    p.add_argument("--mock-model", choices=["valid", "invalid", "invalid-once", "unsafe"],
                   help="replace only the model reply")
    p.add_argument("--force-failure", action="store_true", help="make the model call fail")
    p.add_argument("--simulate-timeout", action="store_true", help="make the model call time out (no AWS)")
    p.add_argument("--timeout", type=float, default=float(os.environ.get("BEDROCK_READ_TIMEOUT", "15")),
                   help="read timeout in seconds for Bedrock calls (try 0.001 for a real timeout)")
    p.add_argument("--show-masked", action="store_true",
                   help="print the notes before and after masking (fabricated data only)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    region = os.environ.get("AWS_REGION")
    try:
        with open(args.notes, encoding="utf-8") as fh:
            notes = load_notes(fh.read())
        if args.prediction:
            with open(args.prediction, encoding="utf-8") as fh:
                raw = json.load(fh)
        else:
            raw = predict_from_endpoint(args.endpoint, args.features, region)
        prediction = load_prediction(raw)
    except (OSError, ValueError) as exc:
        log("ERROR", "Bad input", error=str(exc))
        return 2

    if args.offline:
        gateway = OfflineGateway()
    else:
        guardrail_id = os.environ.get("GUARDRAIL_ID", "").strip()
        guardrail_version = os.environ.get("GUARDRAIL_VERSION", "").strip()
        if not guardrail_id or guardrail_id.startswith("your-") or not guardrail_version.isdigit():
            log("ERROR", "Set GUARDRAIL_ID and GUARDRAIL_VERSION (run scripts/deploy-guardrail.sh), "
                "or use --offline")
            return 2
        cls = BedrockGateway if args.provider == "bedrock" else GuardrailOnly
        gateway = cls(os.environ.get("BEDROCK_MODEL_ID", DEFAULT_MODEL_ID),
                      guardrail_id, guardrail_version, region, args.timeout)
    if args.provider != "bedrock" and not args.mock_model:
        try:
            if args.provider == "gemini":
                gateway = GeminiGateway(os.environ.get("GEMINI_API_KEY", ""),
                                        os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
                                        gateway, args.timeout)
            else:
                spec = OPENAI_COMPATIBLE[args.provider]
                gateway = OpenAICompatibleGateway(
                    args.provider, os.environ.get(spec["key_env"], ""),
                    os.environ.get(spec["model_env"], spec["default_model"]), gateway, args.timeout)
        except ValueError as exc:
            log("ERROR", str(exc) + " (add it to .env, which Git ignores)")
            return 2
    if args.mock_model or args.force_failure or args.simulate_timeout:
        gateway = MockModel(gateway, args.mock_model, args.force_failure, args.simulate_timeout)

    if args.show_masked:
        masked = mask_personal_data(notes, gateway)
        print("--- Tutor notes as written (fabricated) ---\n" + notes, file=sys.stderr)
        print("--- What the model would receive ---\n"
              + (masked["text"] if not masked["blocked"] else f"(blocked: {masked['reasons']})"),
              file=sys.stderr)

    result = draft_note(prediction, notes, gateway)
    print(json.dumps(result, indent=2))
    return {"drafted": 0, "fallback": 3, "blocked_input": 4}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
