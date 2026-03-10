"""
Core Text Analysis Engine
Multi-layer: ML Pipeline (v2) + Rule-Based Red Flag Detection + Text Quality Assessment
"""

import re
import os
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_PATH   = os.path.join(BASE_DIR, 'pipeline.pkl')
MODEL_PATH      = os.path.join(BASE_DIR, 'classifier.pkl')
VECTORIZER_PATH = os.path.join(BASE_DIR, 'vectorizer.pkl')

# Loaded components
_bundle  = None   # new v2 pipeline bundle
_clf     = None   # fallback: old classifier
_vec     = None   # fallback: old vectorizer
_model_version = None

def _load_model():
    global _bundle, _clf, _vec, _model_version
    # Try new pipeline bundle first
    if os.path.exists(PIPELINE_PATH):
        try:
            _bundle = joblib.load(PIPELINE_PATH)
            _model_version = _bundle.get('version', '2.0')
            print(f'[Analyzer] Loaded ML pipeline v{_model_version}')
            return
        except Exception as e:
            print(f'[Analyzer] pipeline.pkl load failed: {e}')
    # Fallback: old simple model
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        _clf = joblib.load(MODEL_PATH)
        _vec = joblib.load(VECTORIZER_PATH)
        _model_version = '1.0'
        print('[Analyzer] Loaded legacy ML model v1.0')

_load_model()

# ─────────────────────────────────────────────────────────────────────────────
# RED FLAG RULES
# ─────────────────────────────────────────────────────────────────────────────

RED_FLAG_RULES = [
    {
        "id": "fee_demand",
        "name": "Registration / Fee Demand",
        "severity": "CRITICAL",
        "description": "Legitimate internships never ask for upfront payment.",
        "patterns": [
            r'registr\w*\s*fee', r'registration\s*charge', r'security\s*deposit',
            r'training\s*fee', r'processing\s*fee', r'joining\s*fee',
            r'pay\s*[₹$]\s*\d+', r'deposit\s*[₹$]', r'₹\d+\s*(?:to\s*confirm|to\s*join|to\s*start)',
            r'refundable\s*(?:deposit|fee|amount)', r'paytm\s*\d{10}',
            r'upi\s*(?:id|transfer)', r'pay.*?to\s*confirm', r'amount\s*required'
        ]
    },
    {
        "id": "whatsapp_only",
        "name": "WhatsApp / Telegram Only Contact",
        "severity": "HIGH",
        "description": "Real companies use official email or portals, not personal WhatsApp/Telegram.",
        "patterns": [
            r'whatsapp\s*(?:only|now|us|me|:-?)', r'whatsapp\s*(?:your\s*)?(?:cv|resume)',
            r'whatsapp\s*[+]?91[-\s]?\d{10}', r'telegram\s*(?:only|us|channel)',
            r'message\s*(?:on|via)\s*whatsapp', r'contact\s*(?:on|via|through)\s*whatsapp'
        ]
    },
    {
        "id": "no_experience_high_pay",
        "name": "No Experience + High Salary Claim",
        "severity": "HIGH",
        "description": "Promising high pay with zero requirements is a classic scam pattern.",
        "patterns": [
            r'no\s*experience\s*(?:needed|required|necessary)',
            r'no\s*qualification\s*(?:needed|required)',
            r'any\s*(?:background|graduate|degree)\s*can\s*apply',
            r'without\s*experience',
            r'freshers?\s*(?:welcome|preferred|only)',
            r'no\s*interview',
            r'direct\s*joining'
        ]
    },
    {
        "id": "urgency_pressure",
        "name": "Urgency / Pressure Language",
        "severity": "MEDIUM",
        "description": "Scammers create artificial urgency to prevent careful thinking.",
        "patterns": [
            r'limited\s*seats?\s*(?:only|available|left)',
            r'urgent(?:ly)?\s*(?:hiring|required|needed)',
            r'apply\s*(?:now|today|immediately|fast)',
            r'hurry\s*up', r'don[\'t]*\s*miss',
            r'seats?\s*(?:are\s*)?filling\s*fast',
            r'last\s*(?:day|chance|opportunity)',
            r'this\s*week\s*only', r'today\s*only',
            r'offer\s*(?:valid|ends)\s*(?:today|tonight)'
        ]
    },
    {
        "id": "excessive_caps",
        "name": "Excessive Capitalization",
        "severity": "MEDIUM",
        "description": "Excessive caps and exclamation marks indicate low-quality, unprofessional posts.",
        "is_quality_check": True
    },
    {
        "id": "personal_email",
        "name": "Personal Email as Company Contact",
        "severity": "MEDIUM",
        "description": "A genuine company uses its official domain email, not Gmail/Yahoo.",
        "patterns": [
            r'contact\s*(?:us\s*)?(?:at|on|:)?\s*\w+@(?:gmail|yahoo|hotmail|outlook|rediffmail)\.com',
            r'(?:send|mail|email)\s*(?:cv|resume)\s*(?:to|at|on)\s*\w+@(?:gmail|yahoo|hotmail|outlook)',
            r'(?:hr|hiring)\s*@(?:gmail|yahoo|hotmail)\.com'
        ]
    },
    {
        "id": "unrealistic_salary",
        "name": "Unrealistic Intern Salary",
        "severity": "HIGH",
        "description": "Promising internship salaries above ₹25,000/month is a red flag.",
        "is_salary_check": True
    },
    {
        "id": "guaranteed_job",
        "name": "Job Guarantee Language",
        "severity": "HIGH",
        "description": "No legitimate organization guarantees job placement — it's a bait tactic.",
        "patterns": [
            r'100%\s*(?:job|placement)\s*guarantee',
            r'guaranteed\s*(?:job|placement|offer|salary)',
            r'assured\s*(?:job|placement|joining)',
            r'job\s*guarantee\s*after',
            r'you\s*will\s*be\s*hired',
            r'confirmed\s*placement'
        ]
    },
    {
        "id": "vague_description",
        "name": "Vague / Missing Job Description",
        "severity": "MEDIUM",
        "description": "Real internships clearly describe the role and responsibilities.",
        "is_length_check": True
    },
    {
        "id": "work_from_home_high_pay",
        "name": "Remote Work + High Pay Combo",
        "severity": "MEDIUM",
        "description": "High-paying remote internships with no real company backing are suspicious.",
        "patterns": [
            r'(?:work|job)\s*from\s*home.*?(?:₹|rs\.?)\s*\d{4,5}',
            r'(?:₹|rs\.?)\s*\d{4,5}.*?work(?:ing)?\s*from\s*home',
            r'online\s*work.*?earn.*?(?:₹|rs\.?)\s*\d{4,5}',
            r'earn.*?from\s*home.*?(?:₹|rs\.?)\s*\d{4,5}'
        ]
    },
    {
        "id": "suspicious_phrases",
        "name": "Suspicious / Scam Phrases",
        "severity": "HIGH",
        "description": "These phrases are common in known internship scam templates.",
        "patterns": [
            r'earn\s*(?:money|income|cash)\s*(?:from|at)\s*home',
            r'passive\s*income', r'easy\s*money',
            r'be\s*your\s*own\s*boss',
            r'financial\s*freedom',
            r'make\s*money\s*(?:online|fast)',
            r'no\s*target', r'no\s*pressure',
            r'part\s*time\s*full\s*time',
            r'anyone\s*can\s*do',
            r'selected\s*candidates?\s*will\s*get',
            r'you\s*have\s*been\s*(?:selected|chosen)'
        ]
    },
    {
        "id": "missing_company",
        "name": "No Verifiable Company Name",
        "severity": "MEDIUM",
        "description": "Vague company names like 'Global Solutions' with no registration info are suspicious.",
        "is_company_check": True
    }
]

POSITIVE_SIGNAL_RULES = [
    {"id": "has_portal", "name": "Official Application Portal", "patterns": [r'(?:careers|jobs)\.\w+\.com', r'(?:internshala|linkedin|unstop|naukri)\.com', r'apply\s*(?:at|via|on)\s*(?:our\s*)?(?:website|portal|link)']},
    {"id": "has_official_email", "name": "Official Company Email", "patterns": [r'\w+@(?!gmail|yahoo|hotmail|outlook)\w+\.\w+']},
    {"id": "has_location", "name": "Specific Office Location", "patterns": [r'(?:bangalore|hyderabad|pune|mumbai|chennai|delhi|noida|gurgaon|kolkata|bengaluru),?\s*(?:karnataka|telangana|maharashtra|tamil\s*nadu|up|haryana|west\s*bengal)']},
    {"id": "has_duration", "name": "Clear Internship Duration", "patterns": [r'\d+\s*(?:months?|weeks?)', r'(?:june|july|august|may|april|january|february|march|september|october|november|december)\s*(?:to|–|-)\s*(?:june|july|august|may|april|january|february|march|september|october|november|december)']},
    {"id": "has_deadline", "name": "Application Deadline Mentioned", "patterns": [r'(?:last\s*date|deadline|apply\s*by|before)\s*:?\s*\w+\s+\d{1,2},?\s*\d{4}', r'deadline\s*:', r'last\s*date\s*(?:to\s*apply|of\s*application)']},
    {"id": "has_stipend_range", "name": "Reasonable Stipend Range", "patterns": [r'(?:stipend|salary)\s*:?\s*₹\s*\d{4,5}\s*(?:/|per)\s*month']},
    {"id": "no_fee", "name": "No Fee Required Stated", "patterns": [r'no\s*(?:fee|charge|payment|cost)\s*required', r'free\s*(?:of\s*charge|internship)', r'completely\s*free']},
]

# ─────────────────────────────────────────────────────────────────────────────
# ANALYSIS FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def check_red_flags(text):
    text_lower = text.lower()
    flags = []

    for rule in RED_FLAG_RULES:
        triggered = False
        excerpt = ""

        if rule.get("is_quality_check"):
            # Excessive caps check
            words = text.split()
            if len(words) > 5:
                caps_words = [w for w in words if w.isupper() and len(w) > 2]
                exclaim_count = text.count('!')
                if len(caps_words) / max(len(words), 1) > 0.2 or exclaim_count >= 3:
                    triggered = True
                    excerpt = f"{len(caps_words)} ALL-CAPS words, {exclaim_count} exclamation marks"

        elif rule.get("is_salary_check"):
            salary_match = re.search(r'(?:₹|rs\.?)\s*(\d[\d,]*)\s*(?:\/|per)\s*month', text_lower)
            if salary_match:
                amount_str = salary_match.group(1).replace(',', '')
                try:
                    amount = int(amount_str)
                    if amount >= 30000:
                        no_exp = any(re.search(p, text_lower) for p in [
                            r'no\s*experience', r'any\s*graduate', r'fresher', r'no\s*qualification'
                        ])
                        if no_exp:
                            triggered = True
                            excerpt = f"Claims ₹{amount:,}/month with no experience required"
                except:
                    pass

        elif rule.get("is_length_check"):
            word_count = len(text.split())
            if word_count < 40:
                triggered = True
                excerpt = f"Only {word_count} words — real internship postings are far more detailed"

        elif rule.get("is_company_check"):
            suspicious_names = ['global solutions', 'future corp', 'dream jobs', 'career hub',
                                 'online works', 'digiearners', 'work from home india', 'easy earn',
                                 'quick earn', 'fast earn', 'earn money online']
            for name in suspicious_names:
                if name in text_lower:
                    triggered = True
                    excerpt = f"Company name '{name}' is a common scam template name"
                    break

        elif "patterns" in rule:
            for pattern in rule["patterns"]:
                match = re.search(pattern, text_lower)
                if match:
                    triggered = True
                    start = max(0, match.start() - 20)
                    end = min(len(text), match.end() + 40)
                    excerpt = "..." + text[start:end].strip() + "..."
                    break

        if triggered:
            flags.append({
                "id": rule["id"],
                "name": rule["name"],
                "severity": rule["severity"],
                "description": rule["description"],
                "excerpt": excerpt
            })

    return flags

def check_positive_signals(text):
    text_lower = text.lower()
    signals = []

    for rule in POSITIVE_SIGNAL_RULES:
        for pattern in rule["patterns"]:
            if re.search(pattern, text_lower):
                signals.append({"id": rule["id"], "name": rule["name"]})
                break

    return signals

def assess_text_quality(text):
    issues = []
    score = 100

    words = text.split()
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 5]

    # Caps ratio
    if len(words) > 5:
        caps_ratio = sum(1 for w in words if w.isupper() and len(w) > 2) / max(len(words), 1)
        if caps_ratio > 0.25:
            issues.append("Excessive capitalization")
            score -= 25
        elif caps_ratio > 0.10:
            issues.append("High capitalization ratio")
            score -= 10

    # Exclamation marks
    exclaim = text.count('!')
    if exclaim >= 5:
        issues.append(f"Overuse of exclamation marks ({exclaim})")
        score -= 20
    elif exclaim >= 3:
        issues.append(f"Multiple exclamation marks ({exclaim})")
        score -= 10

    # Emoji/symbol overuse
    emoji_count = len(re.findall(r'[\U0001F300-\U0001FFFF🔥🚨⚡💰🌟⭐✅❌]', text))
    if emoji_count > 4:
        issues.append(f"Excessive emoji use ({emoji_count})")
        score -= 15
    elif emoji_count > 2:
        issues.append("Uses emojis (uncommon in professional postings)")
        score -= 5

    # Short sentences (hallmark of scam posts)
    if sentences:
        avg_len = sum(len(s.split()) for s in sentences) / len(sentences)
        if avg_len < 6:
            issues.append("Very short, fragmented sentences")
            score -= 15

    # Word count
    if len(words) < 30:
        issues.append("Very short posting (lacks detail)")
        score -= 20

    # Grammar issues (simple heuristics)
    if re.search(r'\b(?:ur|u r|dem|wid|plz|pls|msg|asap)\b', text.lower()):
        issues.append("Informal/SMS language used")
        score -= 10

    return {"score": max(0, score), "issues": issues}

def get_ml_score(text):
    """Run the full v2 pipeline bundle OR fall back to v1 simple model."""
    # ── v2: full pipeline bundle ──────────────────────────────────────────
    if _bundle is not None:
        try:
            # Build a single-row DataFrame matching training schema
            df = pd.DataFrame([{
                'full_text': text,
                'has_company_logo': 0,   # unknown at inference time
                'has_questions':    0,
                'telecommuting':    0,
            }])
            b = _bundle
            tw = b['tfidf_word'].transform(df)
            tc = b['tfidf_char'].transform(df)
            st = b['stat_extractor'].transform(df)
            bn = b['bin_extractor'].transform(df)
            X  = hstack([tw, tc, csr_matrix(st), csr_matrix(bn)])
            proba = b['classifier'].predict_proba(X.toarray())[0]
            return float(proba[1])
        except Exception as e:
            print(f'[Analyzer] v2 inference error: {e}')
            return 0.5

    # ── v1 fallback ───────────────────────────────────────────────────────
    if _clf is not None and _vec is not None:
        try:
            vec = _vec.transform([text])
            return float(_clf.predict_proba(vec)[0][1])
        except Exception:
            return 0.5

    return 0.5  # no model available

def compute_rule_score(red_flags, positive_signals):
    severity_weights = {"CRITICAL": 30, "HIGH": 20, "MEDIUM": 10}
    positive_weight = 8

    raw_score = sum(severity_weights.get(f["severity"], 5) for f in red_flags)
    positive_reduction = len(positive_signals) * positive_weight
    net = max(0, raw_score - positive_reduction)

    # Normalize to 0-1
    score = min(1.0, net / 80)
    return round(score, 3)

def generate_summary(verdict, red_flags, positive_signals, confidence):
    critical = [f for f in red_flags if f["severity"] == "CRITICAL"]
    high = [f for f in red_flags if f["severity"] == "HIGH"]
    med = [f for f in red_flags if f["severity"] == "MEDIUM"]

    if verdict == "FAKE":
        parts = [f"This internship posting shows {len(red_flags)} red flag{'s' if len(red_flags)!=1 else ''} and has a {confidence}% probability of being fraudulent."]
        if critical:
            parts.append(f"A critical concern is the detection of '{critical[0]['name']}', which is a near-certain indicator of a scam.")
        if high:
            parts.append(f"Additionally, {len(high)} high-severity issue{'s were' if len(high)>1 else ' was'} found including {high[0]['name']}.")
        parts.append("Do not pay any fees or share personal banking details with this poster.")
    elif verdict == "SUSPICIOUS":
        parts = [f"This posting has {confidence}% suspicious characteristics and warrants careful verification before proceeding."]
        if red_flags:
            parts.append(f"{len(red_flags)} concern{'s were' if len(red_flags)>1 else ' was'} detected. Key issue: {red_flags[0]['name']}.")
        if positive_signals:
            parts.append(f"However, {len(positive_signals)} positive signal{'s were' if len(positive_signals)>1 else ' was'} found, such as {positive_signals[0]['name']}.")
        parts.append("Research the company independently before engaging.")
    else:
        parts = [f"This posting appears to be a legitimate internship opportunity with {confidence}% confidence."]
        if positive_signals:
            parts.append(f"Key trust signals include: {', '.join(s['name'] for s in positive_signals[:3])}.")
        if red_flags:
            parts.append(f"Minor concerns: {red_flags[0]['name']}. Always verify the company independently.")
        else:
            parts.append("No significant red flags were detected.")

    return " ".join(parts)

# ─────────────────────────────────────────────────────────────────────────────
# MAIN ANALYZE FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def analyze(text):
    if not text or len(text.strip()) < 10:
        return {"error": "Text too short to analyze"}

    text = text.strip()
    red_flags = check_red_flags(text)
    positive_signals = check_positive_signals(text)
    text_quality = assess_text_quality(text)
    ml_score = get_ml_score(text)
    rule_score = compute_rule_score(red_flags, positive_signals)

    # Weighted final score (higher = more likely fake)
    if _clf is not None:
        final_score = (ml_score * 0.40) + (rule_score * 0.45) + ((1 - text_quality["score"] / 100) * 0.15)
    else:
        final_score = (rule_score * 0.75) + ((1 - text_quality["score"] / 100) * 0.25)

    final_score = min(1.0, max(0.0, final_score))
    confidence_fake = round(final_score * 100)

    if confidence_fake >= 65:
        verdict = "FAKE"
        risk_level = "HIGH" if confidence_fake >= 80 else "MEDIUM"
        confidence = confidence_fake
    elif confidence_fake >= 40:
        verdict = "SUSPICIOUS"
        risk_level = "MEDIUM"
        confidence = confidence_fake
    else:
        verdict = "LIKELY REAL"
        risk_level = "LOW"
        confidence = 100 - confidence_fake

    summary = generate_summary(verdict, red_flags, positive_signals, confidence)

    return {
        "verdict": verdict,
        "confidence": confidence,
        "risk_level": risk_level,
        "red_flags": red_flags,
        "positive_signals": positive_signals,
        "text_quality": text_quality,
        "scores": {
            "ml": round(ml_score * 100),
            "rules": round(rule_score * 100),
            "text_quality": text_quality["score"]
        },
        "model_loaded": (_bundle is not None or _clf is not None),
        "model_version": _model_version or 'none',
        "word_count": len(text.split()),
        "summary": summary
    }
