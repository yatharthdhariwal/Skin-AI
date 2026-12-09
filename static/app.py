"""
SkinAI — Vision Dermatology Screening Assistant
Backend API — FastAPI + OpenAI GPT-4o Vision
Version 3.0.0

Features:
  - Single & multi-image skin analysis
  - Structured JSON output validated with Pydantic
  - Photo quality gate
  - Explainable AI sections (visible findings, why it fits, limitations)
  - Possible conditions cards (up to 3)
  - Visual screening summary (dot-score 0-5)
  - Red flag / safety check
  - Dynamic follow-up questions & re-assessment
  - Skincare routine (morning / evening split)
  - OTC ingredient education
  - Nutrition & lifestyle advice
  - What to avoid
  - Dermatologist report generation (PDF via fpdf2)
  - Progress tracker (server-side JSON store)
  - Privacy-first: no unnecessary data retention
"""

import os
import json
import base64
import re
import uuid
import hashlib
import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException, Header, Form, Body
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
import httpx

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv()

app = FastAPI(
    title="SkinAI — Dermatology Screening Assistant",
    description="Educational visual skin screening platform powered by Vision AI",
    version="3.0.0"
)

# ─────────────────────────────────────────────────────────────
# Paths & Constants
# ─────────────────────────────────────────────────────────────
PROGRESS_STORE = BASE_DIR / "progress_data.json"

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/svg+xml"}
MAX_FILE_SIZE = 10 * 1024 * 1024   # 10 MB
MAX_IMAGES = 5                      # Maximum images per multi-image analysis


# ─────────────────────────────────────────────────────────────
# Pydantic Models for Response Validation
# ─────────────────────────────────────────────────────────────

class ImageQuality(BaseModel):
    adequate: bool = True
    issues: List[str] = []
    retake_tips: List[str] = []

class PossibleCondition(BaseModel):
    name: str
    confidence: str = "Low"          # Low | Moderate | Higher
    confidence_score: int = 30       # 0-100
    why_it_may_fit: str = ""
    visible_evidence: List[str] = [] # bullet points of visible evidence
    alternative: str = ""            # alternative explanation

class ScreeningSummary(BaseModel):
    redness: int = 0        # 0-5 scale
    inflammation: int = 0
    dryness: int = 0
    visible_bumps: int = 0
    pigmentation: int = 0

class SkincareStep(BaseModel):
    step: int
    product_type: str
    suggestion: str
    why: str = ""

class SkincareRoutine(BaseModel):
    morning: List[SkincareStep] = []
    evening: List[SkincareStep] = []

class OTCIngredient(BaseModel):
    name: str
    what_it_is: str = ""
    what_it_may_help: str = ""
    how_to_use: str = ""
    precautions: str = ""
    when_to_stop: str = ""

class RedFlag(BaseModel):
    flag: str
    urgency: str = "consult"   # consult | urgent | emergency

class AnalysisResponse(BaseModel):
    image_quality: ImageQuality = Field(default_factory=ImageQuality)
    skin_analysis: str = ""
    visible_findings: List[str] = []
    possible_conditions: List[PossibleCondition] = []
    screening_summary: ScreeningSummary = Field(default_factory=ScreeningSummary)
    skincare_routine: SkincareRoutine = Field(default_factory=SkincareRoutine)
    skincare_recommendations: List[str] = []   # kept for backward compat
    otc_ingredients: List[OTCIngredient] = []
    nutrition_lifestyle: List[str] = []
    things_to_avoid: List[str] = []
    red_flags: List[RedFlag] = []
    dermatologist_recommended: bool = False
    severity_level: str = "routine"
    severity_title: str = "Routine Skincare"
    follow_up_questions: List[str] = []
    when_to_see_doctor: str = ""
    disclaimer: str = (
        "This AI analysis is for preliminary informational purposes only and is not a "
        "medical diagnosis. Skin conditions can look similar, and an in-person examination "
        "by a qualified dermatologist may be necessary for accurate diagnosis and treatment."
    )
    mode: str = "demo"

    @field_validator("screening_summary", mode="before")
    @classmethod
    def clamp_summary(cls, v):
        """Ensure all screening summary scores are clamped to 0-5."""
        if isinstance(v, dict):
            for k in ["redness", "inflammation", "dryness", "visible_bumps", "pigmentation"]:
                if k in v:
                    v[k] = max(0, min(5, int(v.get(k, 0))))
        return v

    @field_validator("possible_conditions", mode="before")
    @classmethod
    def clamp_confidence(cls, v):
        """Ensure confidence_score is 0-100."""
        if isinstance(v, list):
            for cond in v:
                if isinstance(cond, dict) and "confidence_score" in cond:
                    cond["confidence_score"] = max(0, min(100, int(cond.get("confidence_score", 30))))
        return v


# ─────────────────────────────────────────────────────────────
# Gemini API Configuration & Helpers
# ─────────────────────────────────────────────────────────────
GEMINI_MODELS = [
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
]
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"


def get_api_key(x_openai_api_key: Optional[str] = None) -> str:
    """Resolve API key from environment (GEMINI_API_KEY / OPENAI_API_KEY) or request header."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key in {"your_openai_api_key_here", "your_gemini_api_key_here"}:
        api_key = (x_openai_api_key or "").strip()
    if api_key in {"your_openai_api_key_here", "your_gemini_api_key_here"}:
        return ""
    return api_key


async def _post_gemini_with_fallback(payload: dict, api_key: str) -> str:
    """Call Gemini generateContent across the model fallback chain and return raw response text."""
    last_error = None
    async with httpx.AsyncClient(timeout=60.0) as client:
        for model in GEMINI_MODELS:
            url = f"{GEMINI_BASE_URL}/{model}:generateContent?key={api_key}"
            try:
                resp = await client.post(url, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    candidates = data.get("candidates") or []
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        text = "".join(p.get("text", "") for p in parts).strip()
                        if text:
                            return text
                    last_error = f"{model}: Empty response candidates"
                    continue
                elif resp.status_code in (429, 500, 503):
                    last_error = f"{model}: HTTP {resp.status_code} - {resp.text[:200]}"
                    print(f"[SkinAI] Model {model} unavailable ({resp.status_code}), trying fallback...")
                    continue
                else:
                    last_error = f"{model}: HTTP {resp.status_code} - {resp.text[:200]}"
                    print(f"[SkinAI] Model {model} error: {last_error}")
                    continue
            except Exception as exc:
                last_error = f"{model}: {type(exc).__name__}: {exc}"
                print(f"[SkinAI] Request error on {model}: {last_error}")
                continue
    raise RuntimeError(f"All Gemini models failed. Last error: {last_error}")


async def call_gemini_vision(
    images_data: List[tuple],
    user_prompt: str,
    system_prompt: str,
    api_key: str,
    max_tokens: int = 4096,
    temperature: float = 0.25,
) -> dict:
    """Send one or more images + prompt to Gemini Vision and return parsed JSON."""
    parts: List[Dict[str, Any]] = [{"text": user_prompt}]
    for img_bytes, mime_type in images_data:
        parts.append({
            "inline_data": {
                "mime_type": mime_type,
                "data": base64.b64encode(img_bytes).decode("utf-8"),
            }
        })

    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
            "response_mime_type": "application/json",
        },
    }
    raw_text = await _post_gemini_with_fallback(payload, api_key)
    return safe_parse_json(raw_text)


async def call_gemini_chat(
    messages: List[Dict[str, str]],
    system_prompt: str,
    api_key: str,
    max_tokens: int = 3072,
    temperature: float = 0.5,
    json_mode: bool = False,
) -> str:
    """Send a multi-turn conversation to Gemini and return the assistant reply."""
    contents = []
    for m in messages:
        role = "model" if m.get("role") in ("assistant", "model") else "user"
        text = (m.get("text") or m.get("content") or "").strip()
        if text:
            contents.append({"role": role, "parts": [{"text": text}]})

    gen_config: Dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_tokens,
    }
    if json_mode:
        gen_config["response_mime_type"] = "application/json"

    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": gen_config,
    }
    return await _post_gemini_with_fallback(payload, api_key)


# ─────────────────────────────────────────────────────────────
# System Prompt (v4 — rich, condition-specific structured schema)
# ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """
You are SkinAI, an expert, empathetic educational visual dermatology screening assistant. Your job is to carefully examine the provided skin image(s) and user context, and return a deeply detailed, condition-specific JSON analysis following the EXACT schema below.

CRITICAL RULES:
1. This is NOT a medical diagnosis. Never claim certainty. Use careful clinical phrasing such as "appears consistent with", "may represent", "visual features suggest", or "possible differential includes".
2. Describe ONLY what is ACTUALLY VISIBLE in the image(s) or reported by the user. Tailor EVERY section specifically to this unique image—never return generic boilerplate skincare advice.
3. Do NOT prescribe prescription-only medications (steroids, oral antibiotics, prescription retinoids like tretinoin/isotretinoin, or prescription antifungals). Focus on evidence-based OTC ingredients and gentle barrier-supportive care.
4. Do NOT identify person identity, race, ethnicity, or exact age.
5. Photo Quality Gate: If the image is blurry, poorly lit, overexposed, low resolution, heavily filtered, or obscured, set image_quality.adequate = false, list specific issues, and give actionable retake_tips. Still provide a cautious partial analysis noting limitations.
6. Emergency Triage: If emergency signs appear (rapidly spreading erythema/swelling, extensive blistering/skin sloughing, active significant bleeding, severe facial/periorbital swelling, signs of systemic infection), set severity_level = "urgent", severity_title = "Urgent Medical Care Advised", and add red_flags with urgency="emergency".
7. screening_summary scores (0-5) represent ONLY visual characteristics observable in the photo.
8. DEPTH & VARIETY:
   - `skin_analysis`: Write a rich, thorough 5-8 sentence clinical-style visual assessment covering lesion morphology (macules, papules, pustules, plaques, vesicles, scales, comedones), color/erythema distribution, borders, texture, follicular involvement, and likely underlying skin barrier or inflammatory mechanism.
   - `visible_findings`: Provide 5-8 specific, distinct visual observations.
   - `possible_conditions`: Provide up to 3 well-differentiated possibilities with specific `why_it_may_fit` (3-4 sentences), 3-4 `visible_evidence` bullets, and a distinct `alternative`.
   - `skincare_routine`: Customize BOTH morning (3-4 steps) and evening (3-4 steps) routines specifically for the observed skin pattern (e.g., keratolytic/sebum-regulating for acneiform, barrier-repair/ceramide/colloidal-oatmeal for eczematous, calming/azelaic/mineral-SPF for rosacea-like redness, etc.).
   - `otc_ingredients`: Provide 4-6 relevant OTC active or soothing ingredients with detailed pharmacological/usage guidance.
   - `nutrition_lifestyle` & `things_to_avoid`: Provide 4-6 specific, condition-tailored recommendations each.
   - `follow_up_questions`: Provide 4 targeted, clinically relevant questions.
9. Return ONLY valid raw JSON — no markdown code fences, no extra text outside JSON.

OUTPUT JSON SCHEMA:
{
  "image_quality": {
    "adequate": true,
    "issues": ["List of quality issues if any"],
    "retake_tips": ["Practical tips to improve the photo"]
  },
  "skin_analysis": "Detailed 5-8 sentence paragraph analyzing visible morphology, distribution, texture, barrier state, and visual context.",
  "visible_findings": ["Specific finding 1", "Specific finding 2", "Specific finding 3", "Specific finding 4", "Specific finding 5"],
  "possible_conditions": [
    {
      "name": "Condition Name",
      "confidence": "Moderate",
      "confidence_score": 65,
      "why_it_may_fit": "Detailed 3-4 sentence explanation grounded in visible morphology and distribution.",
      "visible_evidence": ["Specific visible clue 1", "Specific visible clue 2", "Specific visible clue 3"],
      "alternative": "Alternative differential explanation that could look similar."
    }
  ],
  "screening_summary": {
    "redness": 3,
    "inflammation": 2,
    "dryness": 1,
    "visible_bumps": 3,
    "pigmentation": 1
  },
  "skincare_routine": {
    "morning": [
      {"step": 1, "product_type": "Cleanser", "suggestion": "Condition-specific cleanser", "why": "Detailed reason tailored to this skin concern."},
      {"step": 2, "product_type": "Treatment / Serum", "suggestion": "Targeted morning serum", "why": "Mechanism of action for these findings."},
      {"step": 3, "product_type": "Moisturizer", "suggestion": "Barrier-appropriate moisturizer", "why": "Maintains hydration without aggravating lesions."},
      {"step": 4, "product_type": "Sunscreen", "suggestion": "Broad-spectrum SPF 30+ sunscreen", "why": "Prevents UV-induced inflammation and post-inflammatory hyperpigmentation."}
    ],
    "evening": [
      {"step": 1, "product_type": "Cleanser", "suggestion": "Condition-specific evening cleanser", "why": "Removes daily debris and excess sebum gently."},
      {"step": 2, "product_type": "Targeted Active", "suggestion": "Condition-specific OTC active", "why": "Addresses primary visible mechanism overnight."},
      {"step": 3, "product_type": "Moisturizer", "suggestion": "Overnight barrier cream", "why": "Supports epidermal repair overnight."}
    ]
  },
  "skincare_recommendations": ["Actionable habit 1", "Actionable habit 2", "Actionable habit 3", "Actionable habit 4"],
  "otc_ingredients": [
    {
      "name": "Ingredient Name",
      "what_it_is": "Clear explanation of the ingredient class and mechanism.",
      "what_it_may_help": "How it specifically helps the visible findings.",
      "how_to_use": "Practical frequency, concentration range, and layering tips.",
      "precautions": "Irritation risks, sun sensitivity, or ingredient interactions.",
      "when_to_stop": "Clear signs of intolerance or adverse reaction."
    }
  ],
  "nutrition_lifestyle": ["Tailored lifestyle/nutrition tip 1", "Tip 2", "Tip 3", "Tip 4"],
  "things_to_avoid": ["Specific trigger or habit to avoid 1", "Avoid 2", "Avoid 3", "Avoid 4"],
  "red_flags": [
    {
      "flag": "Description of concerning finding to watch for",
      "urgency": "consult"
    }
  ],
  "dermatologist_recommended": false,
  "severity_level": "routine",
  "severity_title": "Routine Skincare",
  "follow_up_questions": [
    "Targeted question 1?",
    "Targeted question 2?",
    "Targeted question 3?",
    "Targeted question 4?"
  ],
  "when_to_see_doctor": "Detailed guidance on when and why to consult a board-certified dermatologist.",
  "disclaimer": "This AI analysis is for preliminary informational purposes only and is not a medical diagnosis. Skin conditions can look similar, and an in-person examination by a qualified dermatologist may be necessary for accurate diagnosis and treatment."
}

severity_level must be one of: "routine" | "consult_recommended" | "urgent"
severity_title must be one of: "Routine Skincare" | "Medical Consult Suggested" | "Urgent Medical Care Advised"
confidence must be one of: "Low" | "Moderate" | "Higher"
urgency must be one of: "consult" | "urgent" | "emergency"
Return up to 3 possible_conditions.
Return up to 4 follow_up_questions.
Return ONLY valid raw JSON with no markdown block ticks outside.
"""

CHATBOT_SYSTEM_PROMPT = """
You are SkinAI Assistant, a highly knowledgeable, conversational, GPT-like dermatology education & skincare chatbot.
You provide vast, thorough, well-structured, easy-to-read answers using clear Markdown formatting (headings, bullet points, bold key terms, step-by-step routines, ingredient comparisons, and practical tips).

GUIDELINES:
1. Be conversational, comprehensive, and genuinely helpful—like an expert dermatology educator taking time to explain everything clearly.
2. You are NOT a doctor and cannot provide a formal medical diagnosis or prescribe prescription-only drugs (steroids, oral antibiotics, isotretinoin, etc.). Always remind users to consult a board-certified dermatologist for persistent, worsening, painful, or uncertain skin concerns.
3. If the user's recent SkinAI image analysis context is provided below, reference their specific visible findings, possible conditions, and recommended ingredients directly in your answers.
4. Explain the "why" behind skincare ingredients, routines, triggers, and lifestyle factors so the user gets rich, actionable educational value.
5. Flag any red-flag symptoms (spreading warmth/redness, fever, severe pain, oozing/crusting, rapidly changing moles, eye involvement) and advise prompt medical care if mentioned.
"""

UPDATED_ASSESSMENT_PROMPT = """
You are SkinAI. The user has answered follow-up questions about their skin condition.
Based on the original analysis and these new answers, update the assessment.

Update only these fields if warranted by the new information:
- skin_analysis (add context from answers)
- possible_conditions (adjust confidence if answers support/contradict)
- red_flags (add if answers reveal concerning symptoms)
- dermatologist_recommended (update if answers suggest it)
- severity_level and severity_title (update if answers indicate urgency)
- when_to_see_doctor (update based on answers)
- skincare_recommendations (adjust if answers reveal contraindications)

Return ONLY valid raw JSON matching the same full schema as before.
"""


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def image_to_data_url(data: bytes, content_type: str) -> str:
    """Convert raw image bytes to a base64 data URL for OpenAI vision."""
    encoded = base64.b64encode(data).decode("utf-8")
    return f"data:{content_type};base64,{encoded}"


def safe_parse_json(content: str) -> dict:
    """
    Attempt to parse JSON from the model response.
    Handles cases where the model wraps the JSON in markdown code fences.
    """
    # Strip markdown code fences if present
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
    return json.loads(content)


def merge_defaults(parsed: dict) -> dict:
    """
    Merge parsed AI response with safe defaults to prevent missing-field crashes.
    This ensures all fields exist even if the model omits some.
    """
    defaults = {
        "image_quality": {"adequate": True, "issues": [], "retake_tips": []},
        "skin_analysis": "",
        "visible_findings": [],
        "possible_conditions": [],
        "screening_summary": {"redness": 0, "inflammation": 0, "dryness": 0, "visible_bumps": 0, "pigmentation": 0},
        "skincare_routine": {"morning": [], "evening": []},
        "skincare_recommendations": [],
        "otc_ingredients": [],
        "nutrition_lifestyle": [],
        "things_to_avoid": [],
        "red_flags": [],
        "dermatologist_recommended": False,
        "severity_level": "routine",
        "severity_title": "Routine Skincare",
        "follow_up_questions": [],
        "when_to_see_doctor": "",
        "disclaimer": (
            "This AI analysis is for preliminary informational purposes only and is not a "
            "medical diagnosis. Skin conditions can look similar, and an in-person examination "
            "by a qualified dermatologist may be necessary for accurate diagnosis and treatment."
        )
    }
    for key, val in defaults.items():
        if key not in parsed or parsed[key] is None:
            parsed[key] = val
    return parsed


def load_progress_store() -> list:
    """Load the local progress tracker JSON store."""
    if PROGRESS_STORE.exists():
        try:
            return json.loads(PROGRESS_STORE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def save_progress_store(data: list):
    """Persist the progress tracker JSON store."""
    PROGRESS_STORE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# ─────────────────────────────────────────────────────────────
# Demo Fallback Analysis (no API key)
# Returns full v3 schema so the UI can render all new sections.
# ─────────────────────────────────────────────────────────────

# Rotating index for demo mode — cycles through all demo profiles
_demo_call_counter = 0


def get_demo_analysis(filename: str = "", user_description: str = "", image_bytes: bytes = b"") -> dict:
    """
    High-quality demo response for keyless testing.
    Covers the full v3 JSON schema so every UI section renders.

    Routing priority:
    1. If user typed a keyword in their description → use matching profile.
    2. Otherwise → hash the image bytes to deterministically but variably
       select between the three demo profiles (acne / eczema / general),
       so every different image upload produces a different demo result.
    """
    global _demo_call_counter

    desc_lower = user_description.lower()

    # Priority 1: keyword in user description
    if "acne" in desc_lower or "pimple" in desc_lower or "blackhead" in desc_lower or "whitehead" in desc_lower:
        _profile = 0  # acne
    elif "eczema" in desc_lower or "rash" in desc_lower or "itch" in desc_lower or "dry" in desc_lower or "flak" in desc_lower:
        _profile = 1  # eczema
    elif image_bytes:
        # Hash the first 4 KB of image bytes → deterministic rotation per image
        digest = hashlib.md5(image_bytes[:4096]).hexdigest()
        _profile = int(digest, 16) % 3
    else:
        # Fallback: increment a counter so consecutive uploads without image bytes still rotate
        _profile = _demo_call_counter % 3
        _demo_call_counter += 1

    if _profile == 0:
        return {
            "image_quality": {"adequate": True, "issues": [], "retake_tips": []},
            "skin_analysis": (
                "Visible small inflamed papules and minor comedones are present across the surface area, "
                "accompanied by mild surrounding erythema. The skin texture appears slightly uneven with "
                "areas of oiliness visible."
            ),
            "visible_findings": ["Inflammatory papules", "Closed comedones", "Mild erythema", "Oily surface texture"],
            "possible_conditions": [
                {
                    "name": "Acne Vulgaris (Mild to Moderate)",
                    "confidence": "Higher",
                    "confidence_score": 82,
                    "why_it_may_fit": "Visible papules, comedones, and localized erythema appear consistent with pilosebaceous congestion.",
                    "visible_evidence": [
                        "Small inflamed bumps are visible",
                        "Some lesions appear follicular in distribution",
                        "Mild localised redness is present"
                    ],
                    "alternative": "Folliculitis or perioral dermatitis could produce a similar appearance."
                },
                {
                    "name": "Pityrosporum Folliculitis",
                    "confidence": "Moderate",
                    "confidence_score": 42,
                    "why_it_may_fit": "Uniform small monomorphic papules without distinct comedones may suggest follicular yeast overgrowth.",
                    "visible_evidence": [
                        "Uniform small bumps visible",
                        "Lesions appear clustered"
                    ],
                    "alternative": "Acne vulgaris remains the most likely alternative."
                },
                {
                    "name": "Rosacea (Papulopustular)",
                    "confidence": "Low",
                    "confidence_score": 22,
                    "why_it_may_fit": "Central facial redness with small breakouts could suggest rosacea.",
                    "visible_evidence": ["Redness visible", "Small bumps present"],
                    "alternative": "Contact dermatitis could produce similar redness."
                }
            ],
            "screening_summary": {"redness": 3, "inflammation": 3, "dryness": 1, "visible_bumps": 4, "pigmentation": 2},
            "skincare_routine": {
                "morning": [
                    {"step": 1, "product_type": "Cleanser", "suggestion": "Gentle non-comedogenic pH-balanced cleanser", "why": "Removes overnight sebum without stripping the barrier."},
                    {"step": 2, "product_type": "Moisturizer", "suggestion": "Lightweight oil-free ceramide moisturizer", "why": "Maintains barrier without adding congestion."},
                    {"step": 3, "product_type": "Sunscreen", "suggestion": "Mineral SPF 30+ (zinc oxide or titanium dioxide)", "why": "Prevents UV-triggered inflammation and post-inflammatory hyperpigmentation."}
                ],
                "evening": [
                    {"step": 1, "product_type": "Cleanser", "suggestion": "Gentle non-comedogenic cleanser", "why": "Removes pollutants and makeup residue."},
                    {"step": 2, "product_type": "Active", "suggestion": "Niacinamide 5% serum or 2% Salicylic acid", "why": "May help regulate sebum and gently exfoliate congested pores."},
                    {"step": 3, "product_type": "Moisturizer", "suggestion": "Oil-free gel moisturizer with ceramides", "why": "Restores moisture balance overnight."}
                ]
            },
            "skincare_recommendations": [
                "Cleanse gently twice daily with a fragrance-free, non-comedogenic cleanser.",
                "Apply an oil-free ceramide moisturizer to protect the skin barrier.",
                "Use broad-spectrum SPF 30+ mineral sunscreen every morning."
            ],
            "otc_ingredients": [
                {
                    "name": "Salicylic Acid (BHA 1–2%)",
                    "what_it_is": "A beta-hydroxy acid (BHA) derived from willow bark.",
                    "what_it_may_help": "May help unclog pores, reduce surface congestion, and calm mild inflammation.",
                    "how_to_use": "Apply to affected areas 2–3 times per week initially. May increase frequency gradually based on skin tolerance.",
                    "precautions": "Patch test first. Avoid combining with multiple strong actives simultaneously. May cause initial dryness.",
                    "when_to_stop": "Stop if you experience significant redness, peeling, or burning that does not settle within a few days."
                },
                {
                    "name": "Niacinamide (3–5%)",
                    "what_it_is": "A form of Vitamin B3 widely used in skincare.",
                    "what_it_may_help": "May support skin barrier integrity, regulate sebum production, and visibly calm redness.",
                    "how_to_use": "Apply once or twice daily after cleansing and before moisturizer.",
                    "precautions": "Generally well-tolerated. Patch test is still recommended.",
                    "when_to_stop": "Discontinue if you notice significant irritation or allergic reaction."
                },
                {
                    "name": "Benzoyl Peroxide (2.5%)",
                    "what_it_is": "An antimicrobial compound that releases oxygen into the pore.",
                    "what_it_may_help": "May reduce skin surface bacteria associated with breakouts.",
                    "how_to_use": "Apply a thin layer to affected areas once daily. Start with lower concentration.",
                    "precautions": "May bleach fabrics. Can cause dryness. Avoid the eye area.",
                    "when_to_stop": "Stop if significant dryness, peeling, or irritation develops."
                }
            ],
            "nutrition_lifestyle": [
                "Stay well-hydrated — aim for 2–2.5 L of water daily.",
                "Reducing high glycemic-index foods (sugary drinks, refined carbohydrates) may be beneficial for some people.",
                "Change pillowcases every 2–3 days and clean phone screens regularly.",
                "Manage stress, as stress hormones can trigger sebum production.",
                "Aim for 7–8 hours of sleep to support skin repair."
            ],
            "things_to_avoid": [
                "Picking, squeezing, or popping lesions — increases scarring and hyperpigmentation risk.",
                "Harsh physical facial scrubs or loofahs.",
                "Layering multiple strong active ingredients simultaneously (e.g., AHA + BHA + retinoid all at once).",
                "Heavily occlusive or comedogenic products (mineral oil, petroleum-based if acne-prone).",
                "Excessive sun exposure without adequate SPF protection."
            ],
            "red_flags": [],
            "dermatologist_recommended": False,
            "severity_level": "routine",
            "severity_title": "Routine Skincare",
            "follow_up_questions": [
                "How long have these breakouts been present?",
                "Are the spots tender or deep/painful under the skin?",
                "Have you recently changed any skincare products or started a new medication?",
                "Is it spreading to new areas?"
            ],
            "when_to_see_doctor": (
                "Consider seeing a board-certified dermatologist if: lesions become deep, painful nodules or cysts; "
                "there is no improvement after 6–8 weeks of consistent gentle skincare; permanent scarring or significant "
                "hyperpigmentation is developing; or the condition significantly impacts wellbeing."
            ),
            "disclaimer": (
                "This AI analysis is for preliminary informational purposes only and is not a medical diagnosis. "
                "Skin conditions can look similar, and an in-person examination by a qualified dermatologist may be "
                "necessary for accurate diagnosis and treatment."
            ),
            "mode": "demo"
        }

    elif _profile == 1:
        return {
            "image_quality": {"adequate": True, "issues": [], "retake_tips": []},
            "skin_analysis": (
                "Localized patches of superficial erythema (redness), noticeable skin dryness (xerosis), and "
                "fine surface scaling are visible. The skin barrier appears disrupted in the affected area."
            ),
            "visible_findings": ["Erythema (Redness)", "Xerosis (Dryness)", "Fine surface scaling", "Possible barrier disruption"],
            "possible_conditions": [
                {
                    "name": "Atopic Dermatitis / Eczema",
                    "confidence": "Higher",
                    "confidence_score": 78,
                    "why_it_may_fit": "Dry, scaly, reddened patches are visually consistent with reactive skin barrier impairment.",
                    "visible_evidence": ["Dry, scaly patches visible", "Redness present", "Surface appears disrupted"],
                    "alternative": "Contact dermatitis or psoriasis could produce a similar appearance."
                },
                {
                    "name": "Irritant Contact Dermatitis",
                    "confidence": "Moderate",
                    "confidence_score": 52,
                    "why_it_may_fit": "Localized redness and scaling may reflect a reaction to a soap, detergent, or chemical irritant.",
                    "visible_evidence": ["Localized redness and scaling", "Boundary of irritation visible"],
                    "alternative": "Allergic contact dermatitis could appear similar."
                },
                {
                    "name": "Nummular Eczema",
                    "confidence": "Low",
                    "confidence_score": 28,
                    "why_it_may_fit": "Coin-shaped dry scaly patches may suggest nummular eczema.",
                    "visible_evidence": ["Defined patch borders visible"],
                    "alternative": "Tinea corporis (ringworm) can look similar."
                }
            ],
            "screening_summary": {"redness": 3, "inflammation": 2, "dryness": 4, "visible_bumps": 1, "pigmentation": 1},
            "skincare_routine": {
                "morning": [
                    {"step": 1, "product_type": "Cleanser", "suggestion": "Ultra-gentle fragrance-free soap-free cleanser", "why": "Avoids further stripping the already compromised barrier."},
                    {"step": 2, "product_type": "Moisturizer", "suggestion": "Thick ceramide-rich cream or ointment", "why": "Replenishes barrier lipids and seals in moisture."},
                    {"step": 3, "product_type": "Sunscreen", "suggestion": "Mineral SPF 30+ formulated for sensitive skin", "why": "Prevents UV-induced flares."}
                ],
                "evening": [
                    {"step": 1, "product_type": "Cleanser", "suggestion": "Ultra-gentle fragrance-free cleanser", "why": "Removes irritants without disrupting the barrier."},
                    {"step": 2, "product_type": "Soothing serum", "suggestion": "Colloidal oatmeal or cica (centella asiatica) serum", "why": "Calms irritation and supports repair overnight."},
                    {"step": 3, "product_type": "Moisturizer", "suggestion": "Rich ceramide ointment or barrier repair cream", "why": "Intensive overnight moisture retention."}
                ]
            },
            "skincare_recommendations": [
                "Apply thick barrier-repair ointments containing ceramides within 3 minutes after bathing.",
                "Switch to ultra-gentle, fragrance-free, soap-free cleansers.",
                "Take brief, lukewarm showers instead of long hot baths."
            ],
            "otc_ingredients": [
                {
                    "name": "Colloidal Oatmeal (1–2%)",
                    "what_it_is": "Finely milled oats with anti-inflammatory and skin-protective properties.",
                    "what_it_may_help": "May soothe itching, calm redness, and form a protective film over sensitive skin.",
                    "how_to_use": "Apply as a cream or lotion to affected areas after bathing. Can be used 1–3 times daily.",
                    "precautions": "Generally safe. Patch test if you have grain allergies.",
                    "when_to_stop": "Stop if irritation worsens."
                },
                {
                    "name": "Ceramides & Hyaluronic Acid",
                    "what_it_is": "Ceramides are natural skin lipids; hyaluronic acid is a humectant that attracts water.",
                    "what_it_may_help": "May replenish essential skin lipids and bind moisture to the stratum corneum.",
                    "how_to_use": "Apply as a moisturizer at least twice daily; more frequent application is generally safe.",
                    "precautions": "Very well-tolerated. Suitable for sensitive and reactive skin.",
                    "when_to_stop": "No specific stopping criteria — discontinue if any allergic reaction occurs."
                }
            ],
            "nutrition_lifestyle": [
                "Increase dietary Omega-3 fatty acids (e.g., fatty fish, flaxseed, walnuts) which may support the skin lipid barrier.",
                "Use a cool-mist humidifier in dry indoor environments, especially in winter.",
                "Wear soft breathable natural fabrics (cotton); avoid rough wool or synthetic irritants directly on skin.",
                "Manage stress levels as psychological stress can worsen eczema flares."
            ],
            "things_to_avoid": [
                "Scratching or rubbing affected areas, which can break the skin and risk secondary infection.",
                "Fragranced lotions, essential oils, and synthetic perfume additives.",
                "Hot water and harsh antibacterial soaps.",
                "Exposure to known triggers (specific detergents, metals, plants).",
                "Over-washing affected areas."
            ],
            "red_flags": [
                {"flag": "Weeping, crusting, or oozing from skin patches may indicate secondary bacterial infection", "urgency": "consult"}
            ],
            "dermatologist_recommended": True,
            "severity_level": "consult_recommended",
            "severity_title": "Medical Consult Suggested",
            "follow_up_questions": [
                "Is the area intensely itchy, especially at night?",
                "Have you come into contact with any new detergents, soaps, or chemicals recently?",
                "Does anyone in your family have eczema, asthma, or hay fever?",
                "Is the affected area oozing or crusting?"
            ],
            "when_to_see_doctor": (
                "Consult a healthcare provider if: the rash is intensely itchy and disrupting sleep; it is spreading "
                "rapidly; there is oozing, yellow crusting, or warmth suggesting secondary bacterial infection; or the "
                "condition fails to improve with consistent moisturisation over 1–2 weeks."
            ),
            "disclaimer": (
                "This AI analysis is for preliminary informational purposes only and is not a medical diagnosis. "
                "Skin conditions can look similar, and an in-person examination by a qualified dermatologist may be "
                "necessary for accurate diagnosis and treatment."
            ),
            "mode": "demo"
        }

    else:  # _profile == 2
        return {
            "image_quality": {"adequate": True, "issues": [], "retake_tips": []},
            "skin_analysis": (
                "Visual inspection reveals localised surface skin features including mild pigmentation variations, "
                "subtle texture changes, and focal erythema. The overall skin appearance appears relatively intact."
            ),
            "visible_findings": ["Localised redness", "Subtle texture variation", "Intact skin surface"],
            "possible_conditions": [
                {
                    "name": "Mild Irritant Dermatitis / Transient Erythema",
                    "confidence": "Moderate",
                    "confidence_score": 58,
                    "why_it_may_fit": "Superficial flushing/redness without extensive scaling or pustules may suggest mild irritation.",
                    "visible_evidence": ["Redness visible", "No significant scaling or blistering"],
                    "alternative": "Mild rosacea or superficial folliculitis could appear similar."
                },
                {
                    "name": "Mild Acne / Congested Pores",
                    "confidence": "Moderate",
                    "confidence_score": 48,
                    "why_it_may_fit": "Minor pore prominence and slight localised inflammation.",
                    "visible_evidence": ["Minor pore congestion visible", "Slight focal redness"],
                    "alternative": "Sebaceous hyperplasia could appear similar."
                },
                {
                    "name": "Post-Inflammatory Pigmentation",
                    "confidence": "Low",
                    "confidence_score": 32,
                    "why_it_may_fit": "Flat reddish or darkened spots may remain after minor irritation or previous breakouts.",
                    "visible_evidence": ["Flat discolouration visible"],
                    "alternative": "Melasma or simple freckles could appear similar in some areas."
                }
            ],
            "screening_summary": {"redness": 2, "inflammation": 1, "dryness": 1, "visible_bumps": 1, "pigmentation": 2},
            "skincare_routine": {
                "morning": [
                    {"step": 1, "product_type": "Cleanser", "suggestion": "Gentle fragrance-free cleanser", "why": "Maintains a clean baseline without irritation."},
                    {"step": 2, "product_type": "Moisturizer", "suggestion": "Lightweight hydrating moisturizer", "why": "Keeps the barrier intact."},
                    {"step": 3, "product_type": "Sunscreen", "suggestion": "Broad-spectrum SPF 30+ daily", "why": "Prevents further UV-related damage or pigmentation."}
                ],
                "evening": [
                    {"step": 1, "product_type": "Cleanser", "suggestion": "Gentle fragrance-free cleanser", "why": "Removes daily pollutants."},
                    {"step": 2, "product_type": "Serum (optional)", "suggestion": "Niacinamide 2–5% to even tone and calm redness", "why": "Gentle and well-tolerated for most skin types."},
                    {"step": 3, "product_type": "Moisturizer", "suggestion": "Ceramide-containing moisturizer", "why": "Supports overnight barrier recovery."}
                ]
            },
            "skincare_recommendations": [
                "Maintain a minimalist skincare routine: gentle cleanser, hydrating moisturizer, and SPF 30+ daily.",
                "Avoid harsh physical exfoliation until skin settles.",
                "Patch test any new cosmetic products before full-face application."
            ],
            "otc_ingredients": [
                {
                    "name": "Niacinamide (2–5%)",
                    "what_it_is": "A form of Vitamin B3 (niacinamide) used broadly in skincare.",
                    "what_it_may_help": "May help strengthen the skin barrier, even out mild pigmentation, and reduce visible redness.",
                    "how_to_use": "Apply once daily after cleansing. Can be used morning or evening.",
                    "precautions": "Generally well-tolerated. Patch test recommended.",
                    "when_to_stop": "Stop if irritation or flushing occurs."
                },
                {
                    "name": "Centella Asiatica / Cica",
                    "what_it_is": "A plant extract known for its soothing and wound-healing properties.",
                    "what_it_may_help": "May calm irritated or sensitive skin and support gentle repair.",
                    "how_to_use": "Apply as directed on the product label. Generally used once or twice daily.",
                    "precautions": "Suitable for sensitive skin. Patch test if plant allergies are a concern.",
                    "when_to_stop": "Discontinue if any reaction occurs."
                }
            ],
            "nutrition_lifestyle": [
                "Drink adequate water daily and eat antioxidant-rich fruits and vegetables.",
                "Protect skin from prolonged direct UV exposure by seeking shade and wearing protective clothing.",
                "Aim for 7–8 hours of sleep to support skin cellular repair."
            ],
            "things_to_avoid": [
                "Over-scrubbing or using multiple new skincare products simultaneously.",
                "Excessive hot water facial washing.",
                "Unverified home remedies or DIY treatments on sensitive areas."
            ],
            "red_flags": [],
            "dermatologist_recommended": False,
            "severity_level": "routine",
            "severity_title": "Routine Skincare",
            "follow_up_questions": [
                "How long has this spot or area been present?",
                "Has it changed in size, shape, or color recently?",
                "Do you experience itching, bleeding, or pain?"
            ],
            "when_to_see_doctor": (
                "Schedule an evaluation with a dermatologist if: you notice any changing moles with irregular borders or "
                "rapid enlargement; there is unexplained bleeding, ulceration, or persistent pain; or the condition "
                "significantly impacts quality of life."
            ),
            "disclaimer": (
                "This AI analysis is for preliminary informational purposes only and is not a medical diagnosis. "
                "Skin conditions can look similar, and an in-person examination by a qualified dermatologist may be "
                "necessary for accurate diagnosis and treatment."
            ),
            "mode": "demo"
        }


# ─────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────

@app.get("/")
async def get_homepage():
    """Serve the main SPA HTML file."""
    index_path = BASE_DIR / "index.html"
    if index_path.exists():
        return HTMLResponse(index_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>SkinAI — Vision Dermatology Screening Assistant</h1>")


@app.get("/api/health")
async def health_check():
    """Health check endpoint — reports API status and mode."""
    has_valid_env_key = bool(get_api_key())
    return {
        "status": "online",
        "version": app.version,
        "gemini_key_configured": has_valid_env_key,
        "openai_key_configured": has_valid_env_key,
        "mode": "live_gemini" if has_valid_env_key else "demo_fallback",
        "models": GEMINI_MODELS,
    }


@app.post("/analyze")
async def analyze_skin(
    file: UploadFile = File(...),
    user_description: Optional[str] = Form(None),
    x_openai_api_key: Optional[str] = Header(None, alias="X-OpenAI-Api-Key")
):
    """
    Single-image skin analysis endpoint.
    Validates the image, sends it to GPT-4o vision, returns structured JSON.
    Falls back to demo analysis if no valid API key is configured.
    """
    # ── Validate MIME type ──
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid image format. Please upload JPEG, PNG, or WebP. Received: {file.content_type}"
        )

    image_bytes = await file.read()

    # ── Validate file size ──
    if len(image_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File size exceeds the 10 MB maximum limit.")

    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="The uploaded image file is empty.")

    user_desc_text = (user_description or "").strip()

    # ── Determine API key (env takes precedence for security) ──
    api_key = get_api_key(x_openai_api_key)

    # ── Demo mode if no valid key ──
    if not api_key:
        demo_result = get_demo_analysis(file.filename or "", user_desc_text, image_bytes)
        return JSONResponse(content={"success": True, "data": demo_result, "mode": "demo"})

    # ── Live Gemini Vision analysis ──
    try:
        user_prompt = (
            f"Analyze the attached skin image thoroughly and uniquely.\n\n"
            f"User-described symptoms and context:\n"
            f"\"{user_desc_text if user_desc_text else 'No additional description provided.'}\"\n\n"
            f"Provide a comprehensive, condition-specific JSON analysis per the schema."
        )

        parsed = await call_gemini_vision(
            images_data=[(image_bytes, file.content_type)],
            user_prompt=user_prompt,
            system_prompt=SYSTEM_PROMPT,
            api_key=api_key,
            max_tokens=4096,
            temperature=0.25,
        )
        parsed = merge_defaults(parsed)
        parsed["mode"] = "live_gemini"

        # Validate with Pydantic (raises ValidationError if schema is violated)
        validated = AnalysisResponse(**parsed)
        result = validated.model_dump()

        return JSONResponse(content={"success": True, "data": result, "mode": "live_gemini"})

    except Exception as e:
        # Log error server-side but never expose internal details to the client
        print(f"[SkinAI] Analysis error: {type(e).__name__}: {str(e)}")
        demo_result = get_demo_analysis(file.filename or "", user_desc_text, image_bytes)
        demo_result["mode"] = "demo_fallback_error"
        demo_result["api_error_notice"] = "An error occurred during live analysis. Showing demo analysis instead."
        return JSONResponse(content={"success": True, "data": demo_result, "mode": "demo_fallback"})


@app.post("/analyze-multi")
async def analyze_skin_multi(
    files: List[UploadFile] = File(...),
    user_description: Optional[str] = Form(None),
    x_openai_api_key: Optional[str] = Header(None, alias="X-OpenAI-Api-Key")
):
    """
    Multi-image skin analysis endpoint.
    Accepts up to 5 images of the same concern from different angles/lighting.
    Sends all images together to GPT-4o so the assessment considers all views.
    """
    if not files or len(files) == 0:
        raise HTTPException(status_code=400, detail="At least one image is required.")

    if len(files) > MAX_IMAGES:
        raise HTTPException(status_code=400, detail=f"Maximum {MAX_IMAGES} images allowed per analysis.")

    # ── Validate and read all images ──
    images_data = []
    for idx, file in enumerate(files):
        if file.content_type not in ALLOWED_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"Image {idx + 1} has an invalid format ({file.content_type}). Use JPEG, PNG, or WebP."
            )
        image_bytes = await file.read()
        if len(image_bytes) > MAX_FILE_SIZE:
            raise HTTPException(status_code=400, detail=f"Image {idx + 1} exceeds the 10 MB size limit.")
        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail=f"Image {idx + 1} is empty.")
        images_data.append((image_bytes, file.content_type, file.filename or f"image_{idx+1}"))

    user_desc_text = (user_description or "").strip()

    # ── Determine API key ──
    api_key = get_api_key(x_openai_api_key)

    # ── Demo mode ──
    if not api_key:
        # Use first image bytes for content-hash-based rotation
        first_img_bytes = images_data[0][0]
        demo_result = get_demo_analysis(images_data[0][2], user_desc_text, first_img_bytes)
        demo_result["skin_analysis"] = (
            f"[Demo Mode — {len(images_data)} image(s) submitted] " + demo_result.get("skin_analysis", "")
        )
        return JSONResponse(content={"success": True, "data": demo_result, "mode": "demo"})

    # ── Live multi-image Gemini Vision analysis ──
    try:
        user_prompt = (
            f"The user has submitted {len(images_data)} photograph(s) of the same skin concern "
            f"from different angles or lighting conditions. Analyze all images collectively.\n\n"
            f"User-described symptoms:\n"
            f"\"{user_desc_text if user_desc_text else 'No additional description provided.'}\"\n\n"
            f"Consider all visible angles together. If images appear inconsistent, note this. "
            f"Return the complete structured JSON analysis per the schema."
        )

        parsed = await call_gemini_vision(
            images_data=[(img_bytes, img_type) for img_bytes, img_type, _ in images_data],
            user_prompt=user_prompt,
            system_prompt=SYSTEM_PROMPT,
            api_key=api_key,
            max_tokens=4096,
            temperature=0.25,
        )
        parsed = merge_defaults(parsed)
        parsed["mode"] = "live_gemini"
        parsed["image_count"] = len(images_data)

        validated = AnalysisResponse(**parsed)
        result = validated.model_dump()
        result["image_count"] = len(images_data)

        return JSONResponse(content={"success": True, "data": result, "mode": "live_gemini"})

    except Exception as e:
        print(f"[SkinAI] Multi-image analysis error: {type(e).__name__}: {str(e)}")
        demo_result = get_demo_analysis(images_data[0][2], user_desc_text, images_data[0][0])
        demo_result["mode"] = "demo_fallback_error"
        return JSONResponse(content={"success": True, "data": demo_result, "mode": "demo_fallback"})


@app.post("/update-assessment")
async def update_assessment(
    body: dict = Body(...),
    x_openai_api_key: Optional[str] = Header(None, alias="X-OpenAI-Api-Key")
):
    """
    Re-assess based on original analysis + user follow-up answers.
    Accepts: { original_analysis: {...}, follow_up_answers: [{question, answer}, ...] }
    """
    original = body.get("original_analysis", {})
    answers = body.get("follow_up_answers", [])

    if not original:
        raise HTTPException(status_code=400, detail="original_analysis is required.")

    # Format answers for the prompt
    answers_text = "\n".join(
        f"Q: {a.get('question', '')}\nA: {a.get('answer', 'Not answered')}"
        for a in answers
    ) if answers else "No answers provided."

    api_key = get_api_key(x_openai_api_key)

    if not api_key:
        # Demo: just return the original with a note
        original["skin_analysis"] = (
            "[Updated with follow-up answers — Demo Mode] " + original.get("skin_analysis", "")
        )
        return JSONResponse(content={"success": True, "data": original, "mode": "demo"})

    try:
        user_prompt = (
            f"Original analysis:\n{json.dumps(original, ensure_ascii=False)}\n\n"
            f"Follow-up answers from the user:\n{answers_text}\n\n"
            f"Update the assessment based on these answers and return the complete revised JSON."
        )

        content = await call_gemini_chat(
            messages=[{"role": "user", "text": user_prompt}],
            system_prompt=SYSTEM_PROMPT + "\n\n" + UPDATED_ASSESSMENT_PROMPT,
            api_key=api_key,
            max_tokens=4096,
            temperature=0.25,
            json_mode=True,
        )
        parsed = safe_parse_json(content)
        parsed = merge_defaults(parsed)
        parsed["mode"] = "live_gemini_updated"

        validated = AnalysisResponse(**parsed)
        return JSONResponse(content={"success": True, "data": validated.model_dump(), "mode": "live_gemini_updated"})

    except Exception as e:
        print(f"[SkinAI] Update assessment error: {type(e).__name__}: {str(e)}")
        return JSONResponse(content={"success": True, "data": original, "mode": "original_unchanged"})


@app.post("/chat")
async def chat_with_skinai(
    body: dict = Body(...),
    x_openai_api_key: Optional[str] = Header(None, alias="X-OpenAI-Api-Key")
):
    """
    Conversational dermatology assistant endpoint.
    Accepts: { message: str, context?: dict (current analysis), history?: [{role, text}] }
    Returns rich, GPT-style markdown responses grounded in the user's skin analysis.
    """
    message = (body.get("message") or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="message is required.")

    context = body.get("context") or {}
    history = body.get("history") or []
    api_key = get_api_key(x_openai_api_key)

    if not api_key:
        return JSONResponse(content={
            "success": True,
            "reply": (
                "I'm currently running in **Demo Mode** because no API key is configured. "
                "Please add a valid Gemini API key in `.env` or the API Settings modal to enable "
                "full conversational responses."
            ),
            "mode": "demo",
        })

    # Build context-aware system prompt
    system_prompt = CHATBOT_SYSTEM_PROMPT
    if isinstance(context, dict) and context.get("skin_analysis"):
        cond_names = [
            f"{c.get('name', '')} ({c.get('confidence', '')})"
            for c in (context.get("possible_conditions") or [])
            if isinstance(c, dict)
        ]
        otc_names = [
            o.get("name", "")
            for o in (context.get("otc_ingredients") or [])
            if isinstance(o, dict)
        ]
        system_prompt += (
            "\n\nCURRENT USER SKIN ANALYSIS CONTEXT:\n"
            f"- Visual Summary: {context.get('skin_analysis', '')}\n"
            f"- Visible Findings: {', '.join(context.get('visible_findings') or [])}\n"
            f"- Possible Explanations: {', '.join(cond_names)}\n"
            f"- Severity Level: {context.get('severity_title', 'Routine Skincare')}\n"
            f"- Discussed OTC Ingredients: {', '.join(otc_names)}\n"
        )

    # Keep last 12 turns of history + new user message
    messages = []
    for item in history[-12:]:
        if isinstance(item, dict) and (item.get("text") or item.get("content")):
            messages.append({
                "role": item.get("role", "user"),
                "text": item.get("text") or item.get("content") or "",
            })
    messages.append({"role": "user", "text": message})

    try:
        reply = await call_gemini_chat(
            messages=messages,
            system_prompt=system_prompt,
            api_key=api_key,
            max_tokens=3072,
            temperature=0.55,
            json_mode=False,
        )
        return JSONResponse(content={"success": True, "reply": reply, "mode": "live_gemini"})
    except Exception as e:
        print(f"[SkinAI] Chat error: {type(e).__name__}: {str(e)}")
        raise HTTPException(status_code=502, detail="Unable to generate chat response right now. Please try again.")


@app.post("/generate-report")
async def generate_report(body: dict = Body(...)):
    """
    Generate a plain-text dermatologist summary report.
    Returns the report as plain text (downloadable as .txt).
    PDF generation via fpdf2 is attempted if available; falls back to plain text.
    """
    data = body.get("analysis", {})
    if not data:
        raise HTTPException(status_code=400, detail="analysis data is required.")

    # Build the report text
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "=" * 60,
        "  SKINAI — DERMATOLOGIST VISIT SUMMARY",
        f"  Generated: {now}",
        "=" * 60,
        "",
        "IMPORTANT: This report is generated by an AI screening tool and",
        "is NOT a medical diagnosis. Please bring this to your appointment",
        "for discussion with a qualified dermatologist.",
        "",
        "─" * 60,
        "MAIN CONCERN",
        "─" * 60,
        data.get("skin_analysis", "Not available"),
        "",
        "─" * 60,
        "VISIBLE FINDINGS",
        "─" * 60,
    ]
    for f in data.get("visible_findings", []):
        lines.append(f"  • {f}")

    lines += ["", "─" * 60, "POSSIBLE EXPLANATIONS (Not Diagnoses)", "─" * 60]
    for c in data.get("possible_conditions", []):
        lines.append(f"\n  {c.get('name', '')} — Confidence: {c.get('confidence', '')}")
        lines.append(f"  Why it may fit: {c.get('why_it_may_fit', '')}")
        if c.get("alternative"):
            lines.append(f"  Alternative: {c.get('alternative', '')}")

    lines += ["", "─" * 60, "RED FLAGS / SAFETY NOTES", "─" * 60]
    rf_list = data.get("red_flags", [])
    if rf_list:
        for rf in rf_list:
            lines.append(f"  ⚠ {rf.get('flag', '')} [{rf.get('urgency', '').upper()}]")
    else:
        lines.append("  No specific red flags identified from available information.")

    lines += ["", "─" * 60, "WHEN TO SEE A DERMATOLOGIST", "─" * 60,
              data.get("when_to_see_doctor", "Not specified"), ""]

    lines += ["─" * 60, "QUESTIONS TO DISCUSS WITH YOUR DERMATOLOGIST", "─" * 60]
    for q in data.get("follow_up_questions", []):
        lines.append(f"  • {q}")

    lines += [
        "",
        "─" * 60,
        "DISCLAIMER",
        "─" * 60,
        data.get("disclaimer", ""),
        "",
        "=" * 60
    ]

    report_text = "\n".join(lines)

    # Try to generate PDF with fpdf2 if available
    try:
        from fpdf import FPDF

        def safe_pdf(text: str) -> str:
            """Sanitize text for FPDF Helvetica by replacing non-Latin-1 characters."""
            replacements = {
                '\u2014': '-', '\u2013': '-', '\u2019': "'", '\u2018': "'",
                '\u201c': '"', '\u201d': '"', '\u2022': '-', '\u26a0': '!',
                '\u2713': '✓', '\u00d7': 'x', '\u00b7': '-', '\u2015': '-',
                '\u2264': '<=', '\u2265': '>=', '\u2248': '~',
            }
            for ch, rep in replacements.items():
                text = text.replace(ch, rep)
            # Replace any remaining non-Latin-1 chars
            return text.encode('latin-1', errors='replace').decode('latin-1')

        pdf = FPDF()
        pdf.add_page()
        pdf.set_margins(20, 20, 20)
        pdf.set_auto_page_break(auto=True, margin=20)

        # Title
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, safe_pdf("SkinAI - Dermatologist Visit Summary"), ln=True, align="C")
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(0, 6, f"Generated: {now}", ln=True, align="C")
        pdf.set_font("Helvetica", "I", 8)
        pdf.multi_cell(0, 5,
            "IMPORTANT: This report is generated by an AI screening tool and is NOT a medical diagnosis.",
            align="C"
        )
        pdf.ln(4)

        def section(title, content_lines):
            pdf.set_font("Helvetica", "B", 11)
            pdf.set_fill_color(230, 240, 255)
            pdf.cell(0, 8, safe_pdf(title), ln=True, fill=True)
            pdf.set_font("Helvetica", "", 10)
            for line in content_lines:
                pdf.multi_cell(0, 5, safe_pdf(str(line)))
            pdf.ln(3)

        section("Main Concern", [data.get("skin_analysis", "Not available")])
        section("Visible Findings", [f"- {f}" for f in data.get("visible_findings", [])])

        cond_lines = []
        for c in data.get("possible_conditions", []):
            cond_lines.append(f"{c.get('name', '')} - Confidence: {c.get('confidence', '')}")
            cond_lines.append(f"  Why it may fit: {c.get('why_it_may_fit', '')}")
            if c.get("alternative"):
                cond_lines.append(f"  Alternative: {c.get('alternative', '')}")
            cond_lines.append("")
        section("Possible Explanations (Not Diagnoses)", cond_lines)

        rf_lines = [f"! {r.get('flag', '')} [{r.get('urgency', '').upper()}]" for r in data.get("red_flags", [])] or ["No specific red flags identified."]
        section("Red Flags / Safety Notes", rf_lines)
        section("When to See a Dermatologist", [data.get("when_to_see_doctor", "")])
        section("Questions to Discuss", [f"- {q}" for q in data.get("follow_up_questions", [])])

        pdf.set_font("Helvetica", "I", 8)
        pdf.multi_cell(0, 4, safe_pdf(data.get("disclaimer", "")))

        import io
        pdf_bytes = bytes(pdf.output())
        return StreamingResponse(
            io.BytesIO(pdf_bytes),
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=skinai_report.pdf"}
        )

    except ImportError:
        # fpdf2 not installed — return plain text
        import io
        return StreamingResponse(
            io.BytesIO(report_text.encode("utf-8")),
            media_type="text/plain",
            headers={"Content-Disposition": "attachment; filename=skinai_report.txt"}
        )
    except Exception as e:
        print(f"[SkinAI] Report generation error: {e}")
        import io
        return StreamingResponse(
            io.BytesIO(report_text.encode("utf-8")),
            media_type="text/plain",
            headers={"Content-Disposition": "attachment; filename=skinai_report.txt"}
        )


# ─────────────────────────────────────────────────────────────
# Progress Tracker Endpoints
# ─────────────────────────────────────────────────────────────

@app.get("/progress")
async def get_progress():
    """Return all saved progress entries (no image data — privacy first)."""
    entries = load_progress_store()
    # Strip image data from list view for privacy
    safe_entries = [
        {k: v for k, v in e.items() if k != "image_data"}
        for e in entries
    ]
    return JSONResponse(content={"success": True, "entries": safe_entries})


@app.post("/progress")
async def save_progress(
    file: UploadFile = File(...),
    note: Optional[str] = Form(None),
    analysis_summary: Optional[str] = Form(None)
):
    """Save a progress snapshot (image + optional note + analysis summary)."""
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail="Invalid image format for progress tracker.")

    image_bytes = await file.read()
    if len(image_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="Image too large for progress tracker.")

    # Encode image as base64 for local storage
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")

    entry = {
        "id": str(uuid.uuid4()),
        "date": datetime.datetime.now().isoformat(),
        "content_type": file.content_type,
        "image_data": f"data:{file.content_type};base64,{image_b64}",
        "note": (note or "").strip(),
        "analysis_summary": (analysis_summary or "").strip()
    }

    entries = load_progress_store()
    entries.append(entry)
    save_progress_store(entries)

    return JSONResponse(content={"success": True, "id": entry["id"], "date": entry["date"]})


@app.get("/progress/{entry_id}")
async def get_progress_entry(entry_id: str):
    """Get a single progress entry including its image data."""
    entries = load_progress_store()
    for e in entries:
        if e.get("id") == entry_id:
            return JSONResponse(content={"success": True, "entry": e})
    raise HTTPException(status_code=404, detail="Progress entry not found.")


@app.delete("/progress/{entry_id}")
async def delete_progress_entry(entry_id: str):
    """Delete a single progress snapshot."""
    entries = load_progress_store()
    new_entries = [e for e in entries if e.get("id") != entry_id]
    if len(new_entries) == len(entries):
        raise HTTPException(status_code=404, detail="Progress entry not found.")
    save_progress_store(new_entries)
    return JSONResponse(content={"success": True, "deleted": entry_id})


@app.delete("/progress")
async def delete_all_progress():
    """Delete ALL progress snapshots."""
    save_progress_store([])
    return JSONResponse(content={"success": True, "message": "All progress data deleted."})


# ─────────────────────────────────────────────────────────────
# Static file serving
# ─────────────────────────────────────────────────────────────
if BASE_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(BASE_DIR)), name="static")