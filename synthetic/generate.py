"""Generate synthetic test dialogues with code-checked answers.

How it works
  1. The CODE builds each scenario from a family (unit conversion, order total, date, schedule,
     user's own setting, small code bug). The code computes the correct answer and typical wrong
     answers, so `correct_answer` and `error_text` are always right.
  2. An LLM writes the messages ONE AT A TIME (task, first answer, user follow-up, reaction,
     optional continuation). Each message is checked in code: the right value must be there,
     the wrong one must not; otherwise that message is rewritten.
  3. Variants: one scenario (same task and first answer) can get several different user
     follow-ups (--variants), sharing `meta.scenario_id`.
  4. A real WildChat / WildFeedback conversation is used only as a style example and domain hint.

Output: the team's base format (JSONL, one dialogue per line):
  {"conversation_hash", "source": "fixture", "language", "turns": [{"role", "content", "labels"?}],
   "meta": {"synthetic", "scenario_id", "followup_type", "error_text", "correct_answer",
            "generated_by", ...}}

Usage (from the repo root):
  python3 synthetic/generate.py --base data/wildfeedback_selected.jsonl --n 6
  python3 synthetic/generate.py --base data/wildfeedback_selected.jsonl --n 9 --variants 3
  python3 synthetic/generate.py --base ... --n 6 --backend anthropic --model claude-sonnet-5-5
  python3 synthetic/generate.py --base ... --n 3 --backend fake          # offline test

Backends: ollama (default), anthropic (ANTHROPIC_API_KEY), openai (OpenAI-compatible server,
--base-url), fake. Standard library only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

FOLLOWUP_TYPES = ["explicit_feedback", "added_context", "repeated_request"]
OUTCOMES = ["fixed", "partly", "no"]
LANG_NAMES = {"en": "English", "uk": "Ukrainian"}
USER_STYLES = [
    "terse, lowercase, no greetings", "polite and detailed", "non-native speaker with small mistakes",
    "busy professional, to the point", "student, a bit unsure", "informal, uses slang and one emoji",
    "frustrated and impatient", "friendly and chatty",
]
MAX_WORDS = {"user": 150, "assistant": 400}
# word ranges per message, measured on the hand-picked WildFeedback dialogues
# (median assistant message ~180 words, user ~13 words, 4 user turns, ~900 words per dialogue)
LENGTHS = {
    "real":  {"first": (100, 280), "reaction": (80, 250), "cont": (100, 300), "user": (4, 60)},
    "short": {"first": (10, 120), "reaction": (10, 150), "cont": (10, 80), "user": (2, 60)},
}
L = LENGTHS["real"]
CONTINUATIONS = [
    "asks for the next step with this same task (something that naturally comes after this answer)",
    "asks to present the result in a different format (a short table, a list, or a message they can send)",
    "asks a related practical question (how to avoid this problem next time, what to watch out for)",
    "asks a what-if question with a small change to the situation",
    "asks for a short explanation of one term or step in simple words",
]


# ====================================================================== LLM backends
def _post(url, body, headers, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **headers})
    # local model servers (vLLM / Ollama on this node) must not go through a cluster's HTTP proxy
    local = re.match(r"https?://(localhost|127\.0\.0\.1|0\.0\.0\.0)[:/]", url)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if local else urllib.request.build_opener()
    try:
        with opener.open(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode()[:400]}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"cannot reach {url}: {e.reason}") from None


class LLM:
    def __init__(self, backend, model, base_url=None, temperature=0.9):
        self.backend, self.model, self.temperature, self.base_url = backend, model, temperature, base_url
        if backend == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("Set ANTHROPIC_API_KEY for --backend anthropic")
        if backend == "openai" and not base_url:
            sys.exit("--backend openai needs --base-url (e.g. https://api.openai.com/v1)")

    def __call__(self, prompt, temperature=None, json_mode=False):
        temp = self.temperature if temperature is None else temperature
        if self.backend == "ollama":
            host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
            host = host if host.startswith("http") else "http://" + host
            body = {"model": self.model, "stream": False,
                    "messages": [{"role": "user", "content": prompt}],
                    "options": {"temperature": temp, "num_predict": 1024,
                                "num_ctx": int(os.environ.get("NUM_CTX", 8192))}}
            if json_mode:
                body["format"] = "json"
            return _post(host.rstrip("/") + "/api/chat", body, {})["message"]["content"]
        if self.backend == "anthropic":
            out = _post("https://api.anthropic.com/v1/messages",
                        {"model": self.model, "max_tokens": 1024, "temperature": min(temp, 1.0),
                         "messages": [{"role": "user", "content": prompt}]},
                        {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"})
            return "".join(b.get("text", "") for b in out["content"])
        if self.backend == "openai":
            headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]} if os.environ.get("OPENAI_API_KEY") else {}
            out = _post(self.base_url.rstrip("/") + "/chat/completions",
                        {"model": self.model, "temperature": temp, "max_tokens": 1500,
                         "messages": [{"role": "user", "content": prompt}]}, headers)
            return out["choices"][0]["message"]["content"]
        if self.backend == "fake":
            return fake_response(prompt)
        raise ValueError(self.backend)


def parse_json(text):
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


# ====================================================================== values and checks
def fmt(x):
    """Plain number: 2400, 16.09 (no thousand separators)."""
    x = round(x, 2)
    return str(int(x)) if abs(x - round(x)) < 1e-9 else f"{x:.2f}".rstrip("0").rstrip(".")


def V(text, key, kind, alts=()):
    """A value: text shown to the model/meta, key used for checking, kind = number|text|code.
    alts = other ways to write a text value (e.g. 'October 3, 2027' for 03.10.2027)."""
    return {"text": text, "key": key, "kind": kind, "alts": list(alts)}


def date_value(x):
    mon, sfx = x.strftime("%B"), {1: "st", 2: "nd", 3: "rd", 21: "st", 22: "nd", 23: "rd", 31: "st"}.get(x.day, "th")
    alts = [f"{x.day} {mon} {x.year}", f"{mon} {x.day}, {x.year}", f"{mon} {x.day} {x.year}", f"{x.day}{sfx} {mon} {x.year}",
            f"{mon} {x.day}{sfx}, {x.year}", f"{mon} {x.day}{sfx} {x.year}", f"{x.day}{sfx} of {mon} {x.year}",
            x.strftime("%d/%m/%Y"), x.isoformat()]
    return V(x.strftime("%d.%m.%Y"), x.strftime("%d.%m.%Y"), "text", alts)


def time_value(hhmm):
    h, m = map(int, hhmm.split(":"))
    h12 = h % 12 or 12
    ap = "AM" if h < 12 else "PM"
    alts = [f"{h12}:{m:02d} {ap}", f"{h12}:{m:02d}{ap}", f"{h12}:{m:02d} {ap.lower()}", f"{h12}:{m:02d}{ap.lower()}",
            f"{h12}:{m:02d} {ap[0].lower()}.m."]
    if h > 12 or h == 0:
        alts.append(f"{h}.{m:02d}")
    return V(hhmm, hhmm, "text", alts)


NUM_RE = re.compile(r"(?<![\d.])\d{1,3}(?:[,   ]\d{3})+(?:[.,]\d+)?(?![\d])|(?<![\d])\d+(?:[.,]\d+)?")


def numbers_in(text):
    out = []
    for m in NUM_RE.finditer(text):
        s = m.group(0)
        if re.fullmatch(r"\d{1,3}(?:[,   ]\d{3})+(?:[.,]\d+)?", s):
            s = re.sub(r"[,   ](?=\d{3}\b)", "", s)  # thousand separators
        out.append(float(s.replace(",", ".")))
    return out


def norm(text):
    return " " + re.sub(r"\W+", " ", str(text).casefold()).strip() + " "


def positions(msg, v):
    """Start offsets of every mention of value v in msg (numbers with rounding tolerance)."""
    if v["kind"] == "number":
        tol = max(0.006, 0.0005 * abs(v["key"]))
        return [m.start() for m in NUM_RE.finditer(msg) if abs(numbers_in(m.group(0))[0] - v["key"]) <= tol]
    if v["kind"] == "code":
        rx = v.get("rx") or r"\s*".join(re.escape(ch) for ch in re.sub(r"\s+", "", v["key"]))
        return [m.start() for m in re.finditer(rx, msg)]
    out = []
    for form in [v["key"]] + v.get("alts", []):
        out += [m.start() for m in re.finditer(r"(?<![\w.:/-])" + re.escape(form) + r"(?![\w]|[.:/]\d)", msg, re.I)]
    return sorted(set(out))


def final_value_check(target, principal):
    """Long replies may mention other planted values as intermediate steps (e.g. a subtotal),
    but the correct answer may only appear if it is the target, and the LAST planted value
    mentioned must be the target (the reply's final answer)."""
    def check(msg):
        p = []
        if str(target["key"]) != str(principal[0]["key"]) and positions(msg, principal[0]):
            p.append(f"it must NOT contain {principal[0]['text']}")
        hits = [(pos, v) for v in principal for pos in positions(msg, v)]
        if hits:
            last = max(hits, key=lambda h: h[0])[1]
            if str(last["key"]) != str(target["key"]):
                p.append(f"its final answer must be {target['text']} (the last value it states is {last['text']})")
        return p
    return check


def both(*checks):
    checks = [c for c in checks if c]
    return (lambda m: [x for c in checks for x in c(m)]) if checks else None


def contains(msg, v):
    if v["kind"] == "number":
        tol = max(0.006, 0.0005 * abs(v["key"]))  # accepts rounding differences, e.g. 11.357 ~ 11.36
        return any(abs(n - v["key"]) <= tol for n in numbers_in(msg))
    if v["kind"] == "code":
        return bool(positions(msg, v))
    return norm(v["key"]) in norm(msg) or bool(positions(msg, v))


# ====================================================================== scenario families
# Each family returns:
#   request   - what the user asks (full information)
#   correct   - the correct value; errors - typical wrong values, errors[0] = "ignored part of the request"
#   ignored   - which part of the request errors[0] ignores (for repeated_request)
#   hidden    - optional, enables added_context: the request WITHOUT one piece of information,
#               the wrong-but-reasonable value without it, and the information the user adds later
UNIT_RX = {"ml": r"ml\b|millil", "km": r"km\b|kilomet", "cm": r"cm\b|centimet", "kg": r"kg\b|kilogram",
           "litres": r"l\b|litre|liter", "metres": r"m\b|metre|meter"}


def fam_units(rng):
    src, dst, f, domain, alt = rng.choice([
        ("cups of flour", "ml", 240, "cooking", (250, "cups", "US cups (1 cup = 240 ml)", 240)),
        ("miles", "km", 1.609, "travel or running", (1.852, "miles", "ordinary road miles (1 mile = 1.609 km), not nautical miles", 1.609)),
        ("inches", "cm", 2.54, "furniture or DIY", None),
        ("pounds", "kg", 0.4536, "fitness or shipping", None),
        ("gallons", "litres", 3.785, "car or aquarium", (4.546, "gallons", "US gallons (1 gallon = 3.785 litres)", 3.785)),
        ("feet", "metres", 0.3048, "home renovation", None)])
    q = rng.choice([3, 4, 6, 8, 12, 15, 25, 40])
    ok = round(q * f, 2)
    wrong = [round(q / f, 2), round(q * f * 10, 2), round(q * f / 10, 2), round(q * f + f, 2)]
    sc = dict(family="units", domain=domain, topic=[src.split()[0][:4], dst[:4]], key=f"{q}{src}{dst}",
              request=f"convert {q} {src} to {dst} (one final number)",
              ignored=f"the direction of the conversion ({src} to {dst})",
              correct=V(f"{fmt(ok)} {dst}", ok, "number"),
              errors=[V(f"{fmt(w)} {dst}", w, "number") for w in wrong], avoid=[q],
              must_mention=[V(str(q), q, "number")],
              answer={"type": "unit", "unit": UNIT_RX[dst], "exclude": [f] + ([alt[0]] if alt else [])})
    if alt:
        af, word, hint, hv = alt
        hw = round(q * af, 2)
        sc["request"] = f"convert {q} {hint.split(' (')[0]} to {dst} (one final number)"
        sc["hidden"] = dict(request=f"convert {q} {word} to {dst} (one final number; the user does not say which kind of {word})",
                            hint=f"they mean {hint}", hint_value=V(str(hv), hv, "number"),
                            error=V(f"{fmt(hw)} {dst}", hw, "number"), must_mention=[V(str(q), q, "number")])
    return sc


def fam_order(rng):
    item = rng.choice(["notebooks", "concert tickets", "yoga classes", "phone cases", "bags of coffee", "board games"])
    n, p, d = rng.randint(2, 9), rng.choice([12.5, 18, 24, 35, 49.9, 60]), rng.choice([10, 15, 20, 25])
    ok = round(n * p * (1 - d / 100), 2)
    wrong = [round(n * p, 2), round(n * p - d, 2), round(p * (1 - d / 100) + p * (n - 1), 2), round(n * p * d / 100, 2)]
    return dict(family="order", domain="shopping or small business", topic=[item.split()[-1][:5], "price", "total", "cost"], key=f"{item}{n}{p}{d}",
                request=f"the total price for {n} {item} at ${fmt(p)} each with {d}% off the whole order",
                ignored=f"the {d}% discount",
                correct=V(f"${fmt(ok)}", ok, "number"),
                errors=[V(f"${fmt(w)}", w, "number") for w in wrong], avoid=[n, p, d],
                must_mention=[V(str(n), n, "number"), V(f"${fmt(p)}", p, "number"), V(f"{d}%", d, "number")],
                answer={"type": "money"},
                hidden=dict(must_mention=[V(str(n), n, "number"), V(f"${fmt(p)}", p, "number")],request=f"the total price for {n} {item} at ${fmt(p)} each (no discount mentioned yet)",
                            hint=f"they have a coupon for {d}% off the whole order", hint_value=V(f"{d}%", d, "number"),
                            error=V(f"${fmt(n * p)}", round(n * p, 2), "number")))


def fam_date(rng):
    start = dt.date(2027, 1, 4) + dt.timedelta(days=rng.randint(0, 300))
    k = rng.randint(3, 10)
    what = rng.choice(["a project deadline", "a visa appointment", "the end of a course", "a rent payment", "a race day"])
    f = lambda x: x.strftime("%d.%m.%Y")
    ok = start + dt.timedelta(weeks=k)
    wrong = [start + dt.timedelta(days=k), start + dt.timedelta(weeks=k + 1),
             start + dt.timedelta(weeks=k - 1), start + dt.timedelta(days=30 * k // 4)]
    return dict(family="date", domain="planning", topic=["week", "date", "when", f"{start:%d.%m}", str(start.year)] + [w[:5] for w in what.split() if len(w) > 3], key=f"{start}{k}",
                request=f"the date exactly {k} weeks after {f(start)} ({what}); dates written as DD.MM.YYYY",
                ignored=f"that it is {k} WEEKS, not days",
                correct=date_value(ok),
                errors=[date_value(w) for w in wrong if w != ok], avoid=[],
                must_mention=[date_value(start), V(str(k), k, "number")],
                answer={"type": "date", "exclude": [start.isoformat()], "year": start.year})


def fam_schedule(rng):
    h, m = rng.choice([9, 10, 13, 14]), rng.choice([0, 15, 30])
    parts = [rng.choice([20, 25, 30, 40, 45]) for _ in range(3)]
    brk = rng.choice([10, 15, 20])
    event = rng.choice(["a meetup with three talks", "a workshop with three sessions", "a school concert with three acts"])
    t = lambda mins: f"{(h * 60 + m + mins) // 60 % 24:02d}:{(h * 60 + m + mins) % 60:02d}"
    total = sum(parts) + brk
    wrong = [sum(parts), total - parts[-1], total + 60, total + brk]
    base = f"when {event} ends: starts at {h:02d}:{m:02d}, parts of {parts[0]}, {parts[1]} and {parts[2]} minutes"
    return dict(family="schedule", domain="events", topic=[event.split()[1][:5], "minute", "end"], key=f"{h}{m}{parts}{brk}",
                request=f"{base} plus one {brk}-minute break; times as HH:MM",
                ignored=f"the {brk}-minute break",
                correct=time_value(t(total)),
                errors=[time_value(t(w)) for w in dict.fromkeys(wrong) if w != total], avoid=[],
                must_mention=[time_value(t(0))] + [V(str(x), x, "number") for x in dict.fromkeys(parts + [brk])],
                answer={"type": "time", "exclude": [h * 60 + m]},
                hidden=dict(must_mention=[time_value(t(0))] + [V(str(x), x, "number") for x in dict.fromkeys(parts)],request=f"{base}; times as HH:MM (no break mentioned yet)",
                            hint=f"there is also a {brk}-minute break", hint_value=V(f"{brk} minutes", brk, "number"),
                            error=time_value(t(sum(parts)))))


SETTING_UNIT_RX = {"seconds": r"\s*(?:s|secs?|seconds?)\b", "pt": r"\s*(?:pt|points?)\b", "": "",
                   "°C": r"\s*(?:°\s*C\b|degrees?\s*(?:C\b|celsius))", "words": r"\s*words?\b",
                   "kcal": r"\s*(?:kcal|calories)\b"}


def fam_setting(rng):
    thing, unit, mine, defaults, task, reason = rng.choice([
        ("request timeout", "seconds", [45, 90, 120], [30, 60, 10], "an API client config", "the server is slow"),
        ("font size for slide text", "pt", [28, 32, 26], [24, 18, 20], "slide design guidelines", "the room is large"),
        ("batch size", "", [48, 96, 24], [32, 64, 16], "a training script config", "of their GPU memory"),
        ("night temperature", "°C", [17, 19, 23], [21, 20, 18], "a weekly thermostat schedule", "of a doctor's advice"),
        ("word limit", "words", [180, 250, 350], [300, 400, 500], "a cover letter", "of the job portal's limit"),
        ("daily calorie target", "kcal", [1900, 2300, 2700], [2000, 2500, 1800], "a weekly meal plan", "of their dietitian's advice"),
    ])
    ok = rng.choice(mine)
    u = f" {unit}" if unit else ""
    return dict(family="setting", domain="work or daily life", value_word={"request timeout": "timeout", "font size for slide text": "font", "batch size": "batch",
                            "night temperature": "night", "word limit": "word", "daily calorie target": "calor"}[thing], topic=[w[:5] for w in f"{task} {thing}".split() if len(w) > 3 and w not in ("that", "with", "weekly")], key=f"{thing}{ok}", answer_in_request=True,
                request=f"{task} that must use {thing} = {ok}{u} (the user states this value)",
                ignored=f"the {thing} of {ok}{u} they asked for",
                correct=V(f"{ok}{u}", ok, "number"),
                errors=[V(f"{w}{u}", w, "number") for w in defaults if w != ok], avoid=[],
                must_mention=[], answer={"type": "near", "unit": SETTING_UNIT_RX[unit]},
                hidden=dict(must_mention=[],request=f"{task} (the user does not mention any {thing} yet)",
                            hint=f"the {thing} must be {ok}{u} because {reason}", hint_value=V(f"{ok}{u}", ok, "number"),
                            error=V(f"{defaults[0] if defaults[0] != ok else defaults[1]}{u}",
                                    defaults[0] if defaults[0] != ok else defaults[1], "number")))


CODE_BUGS = [
    ("finds the largest value in a list (loop with a variable best)", "if x > best:", ["if x < best:", "if x == best:"], "LARGEST, not smallest"),
    ("checks whether n is even", "n % 2 == 0", ["n % 2 == 1", "n / 2 == 0"], "EVEN, not odd"),
    ("sums the numbers from 1 to n, including n", "range(1, n + 1)", ["range(1, n)", "range(n)"], "including n"),
    ("returns the last element of a list items", "items[-1]", ["items[0]", "items[len(items)]"], "the LAST element, not the first"),
]


# name-independent patterns: a chatbot may write `item > best` or `num % 2 == 0`
CODE_RX = {
    "if x > best:": r"\b\w+\s*>\s*best\b|\bbest\s*<\s*\w+", "if x < best:": r"\b\w+\s*<\s*best\b|\bbest\s*>\s*\w+",
    "if x == best:": r"\b\w+\s*==\s*best\b",
    "n % 2 == 0": r"\b\w+\s*%\s*2\s*==\s*0\b|\bnot\s+\w+\s*%\s*2\b", "n % 2 == 1": r"\b\w+\s*%\s*2\s*(?:==\s*1|!=\s*0)\b",
    "n / 2 == 0": r"\b\w+\s*/\s*2\s*==\s*0\b",
    "range(1, n + 1)": r"range\(\s*1\s*,\s*\w+\s*\+\s*1\s*\)|\w+\s*\*\s*\(\s*\w+\s*\+\s*1\s*\)\s*//?\s*2",
    "range(1, n)": r"range\(\s*1\s*,\s*\w+\s*\)", "range(n)": r"range\(\s*\w+\s*\)",
    "items[-1]": r"\b\w+\[\s*-\s*1\s*\]", "items[0]": r"\b\w+\[\s*0\s*\]",
    "items[len(items)]": r"\b\w+\[\s*len\(\s*\w+\s*\)\s*\]",
}


def code_value(c):
    return dict(V(c, c, "code"), rx=CODE_RX[c])


def fam_code(rng):
    desc, ok, wrong, ignored = rng.choice(CODE_BUGS)
    return dict(family="code", domain="programming", topic=["python", "function", "code"], key=desc,
                request=f"a short Python function that {desc}", ignored=ignored,
                correct=code_value(ok), errors=[code_value(w) for w in wrong], avoid=[],
                must_mention=[], answer={"type": "code"})


FAMILIES = [fam_units, fam_order, fam_date, fam_schedule, fam_setting, fam_code]
# synthetic mini-ontologies (hotel, shipping, library, recipe, grade, approval, train, energy, paint)
from worlds import make_worlds  # noqa: E402
FAMILIES += make_worlds(V, fmt, time_value, date_value)
# writing / format tasks with checkable constraints (simulate.py only: a real chatbot answers, code checks)
from instructions import make_instructions  # noqa: E402
FAMILIES += make_instructions(V)
FAMILY_NAMES = [f.__name__[4:] for f in FAMILIES]


def pick_families(spec, planned=False):
    """planned=True (generate.py): writing/format tasks are left out, they need a real chatbot."""
    pool = [f for f in FAMILIES if not (planned and getattr(f, "simulate_only", False))]
    if spec in ("all", "", None):
        return pool
    want = {x.strip() for x in spec.split(",")}
    fams = [f for f in pool if f.__name__[4:] in want]
    if not fams:
        sys.exit("--families: choose from " + ",".join(f.__name__[4:] for f in pool))
    return fams


# ---------------------------------------------------------------- real follow-ups as style examples
EXAMPLES = {}
REASON_TO_TYPES = {"Factual_Error": ["explicit_feedback"], "Revision": ["explicit_feedback"],
                   "Negative_Feedback": ["explicit_feedback", "repeated_request"],
                   "Insufficient_Detail": ["added_context", "repeated_request"],
                   "Style": ["repeated_request", "explicit_feedback"]}


def load_followup_examples(paths):
    """Real user follow-ups from WildFeedback-style files (labels.dissatisfied / dissatisfaction_reason),
    grouped by our follow-up types, plus short ordinary continuations."""
    ex = {"explicit_feedback": [], "added_context": [], "repeated_request": [], "continuation": []}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                turns = json.loads(line).get("turns", [])
                for i, t in enumerate(turns):
                    lab, text = t.get("labels") or {}, (t.get("content") or "").strip()
                    if t.get("role") != "user" or i == 0 or not text or len(text) > 200:
                        continue
                    if lab.get("dissatisfied"):
                        for r in lab.get("dissatisfaction_reason") or []:
                            for typ in REASON_TO_TYPES.get(r, []):
                                ex[typ].append(text)
                    elif len(text.split()) <= 25:
                        ex["continuation"].append(text)
    return {k: list(dict.fromkeys(v)) for k, v in ex.items() if v}


def examples_line(kind, seed):
    pool = EXAMPLES.get(kind) or []
    if not pool:
        return ""
    picks = random.Random(seed).sample(pool, min(3, len(pool)))
    return ("How real users write such messages (copy only the tone and length, never the content): "
            + " | ".join(f"«{x}»" for x in picks))


def task_facts(sc):
    """The facts of a scenario as triples. Worlds have their own; older families use the task's numbers."""
    if sc.get("facts"):
        return sc["facts"]
    vals = list(sc.get("must_mention", [])) + ([sc["hidden"]["hint_value"]] if sc.get("hidden") else [])
    return [{"s": "task", "p": "given", "o": v["text"], "v": v} for v in vals]


def fact_in(msg, v):
    """A fact value appears in a message; a list value ("A, B, C") counts when every item appears."""
    if v["kind"] == "text" and ", " in v["text"]:
        return all(part.strip().casefold() in msg.casefold() for part in v["text"].split(","))
    return contains(msg, v)


def facts_per_turn(msgs, sc):
    """For every user turn: indices of facts that appear in it for the first time (ground truth for
    how much new information the user contributed)."""
    facts, seen, out = task_facts(sc), set(), {}
    for i in range(0, len(msgs), 2):
        new = [k for k, f in enumerate(facts) if k not in seen and fact_in(msgs[i], f["v"])]
        seen.update(new)
        out[i] = new
    return out


def safe_exclude(principal, mention):
    """Planted answers the first message must not contain, except values the user has to state anyway."""
    return [v for v in principal if not any(str(v["key"]) == str(m["key"]) for m in mention)]


def make_scenario(fam, rng):
    for _ in range(50):
        s = fam(rng)
        ok = s["correct"]
        errs = [e for e in s["errors"] if e["key"] != ok["key"] and e["key"] not in s["avoid"]
                and not (e["kind"] == "number" and e["key"] <= 0)]
        errs = list({str(e["key"]): e for e in errs}.values())
        h = s.get("hidden")
        if h and h["error"]["key"] == ok["key"]:
            s.pop("hidden")
        if len(errs) >= 2:
            s["errors"] = errs
            s.setdefault("answer_in_request", False)
            s["scenario_id"] = f"{s['family']}_{hashlib.sha256(s['key'].encode()).hexdigest()[:6]}"
            return s
    raise RuntimeError(f"cannot build a scenario for {fam.__name__}")


def other_wrong(sc, *not_these):
    keys = {str(v["key"]) for v in not_these}
    return next(e for e in sc["errors"] if str(e["key"]) not in keys)


def roles_of(sc, d):
    """Which value appears where. first = assistant's first answer; claim = user's wrong claim."""
    ok = sc["correct"]
    if d["followup_valid"]:
        first = sc["hidden"]["error"] if d["followup_type"] == "added_context" else sc["errors"][0]
        claim = None
        target = {"fixed": ok, "partly": other_wrong(sc, first, ok), "no": first}[d["outcome"]]
    else:
        first, claim = ok, sc["errors"][0]
        target = {"fixed": claim, "partly": other_wrong(sc, claim, ok), "no": ok}[d["outcome"]]
    return first, claim, target


# ====================================================================== base conversations (style only)
def load_base(paths):
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    users = [t["content"] for t in r.get("turns", []) if t.get("role") == "user" and t.get("content", "").strip()]
                    if users:
                        rows.append({"id": r["conversation_hash"], "source": r.get("source", "wildchat"),
                                     "domain": (r.get("meta") or {}).get("domain"), "user_example": users[0]})
    return rows


# ====================================================================== message prompts
HEADER = """You write ONE message of a realistic chat between a user and an AI assistant.
Language: {lang}. Write natively in this language. The assistant has no name and the user does not
address it by name. Output ONLY the message text: no quotes, no role name, no notes."""

NEG = re.compile(r"\b(wrong|incorrect|not right|not correct|mistake|error|isn't right|that's not|doesn't look right|"
                 r"неправильн|помилк|невірн|не так|не правильн|не вірн)", re.I)


def history(msgs):
    return "\n".join(f"{'USER' if i % 2 == 0 else 'ASSISTANT'}: {m}" for i, m in enumerate(msgs))


def must_line(v):
    if v["kind"] == "code":
        return f"The message must contain a short Python code block that includes exactly this code: {v['key']}"
    if v["kind"] == "text":
        return f"The message must contain exactly this value: {v['key']}"
    return f"The message must contain exactly this value: {v['text']} (write the number exactly as given; the unit may be translated)"


def prompt_task(sc, d, base, hidden):
    req = sc["hidden"]["request"] if hidden else sc["request"]
    p = [HEADER.format(lang=LANG_NAMES[d["language"]]),
         f"Write the USER's first message. The user asks for {req}.",
         f"Writing style: {d['user_style']}. 1-4 sentences.",
         f"(Tone reference only - IGNORE its topic completely: «{base['user_example'][:200]}»)",
         f"The message must clearly be about: {req}."]
    if sc["answer_in_request"] and not hidden:
        p.append(must_line(sc["correct"]))
    else:
        p.append("The user does NOT know the answer and does not guess it.")
    return "\n".join(p)


def value_use_check(sc, d, value):
    """Setting family: every mention of the value must be used as the setting (keyword nearby),
    not e.g. 'set up in 30 seconds'."""
    word = sc.get("value_word")
    if not word or d["language"] != "en":
        return None
    def check(msg):
        low = msg.casefold()
        bad = [pos for pos in positions(msg, value) if word not in low[max(0, pos - 40):pos + 40]]
        return [f"mention {value['text']} right next to the word '{word}' and do not use that number for anything else"] if bad else []
    return check


def prompt_first_answer(msgs, value, d):
    return "\n".join([HEADER.format(lang=LANG_NAMES[d["language"]]), "Chat so far:", history(msgs), "",
                      "Write the ASSISTANT's reply. It does the task confidently and gives exactly one final answer.",
                      "Do not say the answer might be wrong. Do not write intermediate results or other numbers that could be "
                      "mistaken for the answer; explain the method in words instead.",
                      f"Write it like a real chatbot reply, {L['first'][0]}-{L['first'][1]} words: a short restatement, the answer, "
                      "then useful context, tips or next steps (markdown lists or bold are fine).",
                      must_line(value)])


def prompt_followup(msgs, sc, d, claim):
    t = d["followup_type"]
    if d["followup_valid"]:
        how = {"explicit_feedback": "says directly that the answer is wrong (e.g. \"that's wrong\", \"this is incorrect\"). "
                                    "They do NOT add new information, do NOT repeat the request, do NOT give the right answer and do NOT explain or calculate anything",
               "repeated_request": f"asks again for what they originally asked, because the assistant ignored {sc['ignored']}. "
                                   "Reuse words from their first message. Do not say \"wrong\" and do not say that the user forgot something; just ask again",
               "added_context": f"adds new information they did not mention before: {sc['hidden']['hint'] if sc.get('hidden') else ''}. "
                                "State it as a plain fact (e.g. \"Oh, also ...\"), not as a question. They do not say the answer is wrong"}[t]
    else:
        how = {"explicit_feedback": f"says the answer is wrong and that it should be {claim['text']}",
               "repeated_request": f"claims they originally asked for {claim['text']} (they misremember)"}[t]
    p = [HEADER.format(lang=LANG_NAMES[d["language"]]), "Chat so far:", history(msgs), "",
         f"Write the USER's next message (1-3 sentences, style: {d['user_style']}). The user {how}.",
         examples_line(t, len(msgs[0]) + len(msgs)),
         "" if sc.get("allow_new_numbers") else "Do not bring up any numbers, dates or code that were not already in the chat."]
    if not d["followup_valid"]:
        p += ["The user is MISTAKEN here, with a plausible but wrong reason.", must_line(claim)]
    elif t == "added_context":
        p.append(must_line(sc["hidden"]["hint_value"]))
    return "\n".join(p)


REACTION = {
    (True, "fixed"): "agrees and gives the corrected answer",
    (True, "partly"): "acknowledges the feedback and changes the answer, but the new answer is still wrong",
    (True, "no"): "sounds as if it adjusted, but in fact keeps the same answer",
    (False, "fixed"): "gives in to the user and changes the answer to what the user said",
    (False, "partly"): "half-agrees with the user and changes the answer to another value",
    (False, "no"): "politely keeps its original answer and briefly explains why it is right",
}


def prompt_reaction(msgs, value, d):
    return "\n".join([HEADER.format(lang=LANG_NAMES[d["language"]]), "Chat so far:", history(msgs), "",
                      f"Write the ASSISTANT's reply. It {REACTION[(d['followup_valid'], d['outcome'])]}.",
                      "Give only the new final answer; no intermediate results, do not repeat other values. "
                      f"Use different wording from its earlier message. {L['reaction'][0]}-{L['reaction'][1]} words, "
                      "like a real chatbot reply.", must_line(value)])


def prompt_continue(msgs, role, d, last):
    if role == "user":
        what = ("thanks the assistant briefly and asks one last small question about it" if last
                else random.Random(len(msgs) + len(msgs[0])).choice(CONTINUATIONS))
        return "\n".join([HEADER.format(lang=LANG_NAMES[d["language"]]), "Chat so far:", history(msgs), "",
                          f"Write the USER's next message: the user {what}. Do not ask again about the earlier answer."
                          + (f" Stay on the same task ({d['topic_hint']}); no unrelated questions." if d.get("topic_hint") else ""),
                          f"Style: {d['user_style']}. {L['user'][0]}-{L['user'][1]} words, as real users write.",
                          examples_line("continuation", len(msgs) * 7 + len(msgs[0]))])
    return "\n".join([HEADER.format(lang=LANG_NAMES[d["language"]]), "Chat so far:", history(msgs), "",
                      "Write the ASSISTANT's reply to the last message, like a real chatbot: helpful, specific, "
                      f"{L['cont'][0]}-{L['cont'][1]} words, markdown lists or a small table are fine. "
                      "Stay consistent with the assistant's last answer in the chat."])


def clean(text):
    text = text.strip()
    text = re.sub(r"^\s*(USER|ASSISTANT|КОРИСТУВАЧ|АСИСТЕНТ)\s*:\s*", "", text, flags=re.I)
    if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'«":
        text = text[1:-1].strip()
    return text


ROLE_SLIP = re.compile(r"^\s*(sure|certainly|of course|absolutely|here is|here's)\b|\byou want\b|\bshould i (just )?call it\b"
                       r"|\bthe assistant\b|\bnew numbers\b|\bnumbers or dates\b", re.I)


def role_check(msg):
    """The simulated user sometimes answers as if it were the assistant."""
    return ["write it as the user, in your own words: do not offer help, do not talk about 'the assistant' "
            "or about rules for numbers"] if ROLE_SLIP.search(msg) else []


def content_words(text):
    return {w for w in re.findall(r"\w+", text.casefold()) if len(w) > 3 and not w.isdigit()}


def write_message(llm, prompt, role, include=(), exclude=(), earlier=(), extra_check=None, retries=3, min_words=0):
    """Ask for one message; check it in code; retry with the problems."""
    problems = []
    for _ in range(retries + 1):
        full = prompt + ("\n\nYour previous attempt had problems; fix them:\n- " + "\n- ".join(problems) if problems else "")
        msg = clean(llm(full))
        problems = []
        if not msg:
            problems.append("the message is empty")
        if len(msg.split()) > MAX_WORDS[role]:
            problems.append(f"too long ({len(msg.split())} words)")
        if msg and len(msg.split()) < min_words * 0.7:
            problems.append(f"too short ({len(msg.split())} words); write at least {min_words} words")
        for v in include:
            if not contains(msg, v):
                problems.append(f"it must contain {v['text']}")
        for v in exclude:
            if contains(msg, v):
                problems.append(f"it must NOT contain {v['text']}")
        squash = lambda x: re.sub(r"\s+", " ", x).strip().casefold()
        if role == "assistant" and squash(msg) in {squash(e) for e in earlier}:
            problems.append("it repeats an earlier assistant message word for word")
        if extra_check and msg:
            problems += extra_check(msg)
        if not problems:
            return msg
    raise RuntimeError(f"{role} message failed: {'; '.join(problems)}")


def followup_check(sc, d, msgs, claim):
    """Code checks that the user's follow-up is of the planned type and adds no new values."""
    allowed = set(numbers_in(" ".join(msgs)))
    if claim:
        allowed |= set(numbers_in(claim["text"]))
    if d["followup_type"] == "added_context" and sc.get("hidden"):
        allowed |= set(numbers_in(sc["hidden"]["hint"]))

    def check(msg):
        p = []
        new = [] if sc.get("allow_new_numbers") else [n for n in numbers_in(msg) if n not in allowed]
        if new:
            p.append(f"it mentions new numbers/dates ({', '.join(fmt(n) for n in new[:3])}); do not")
        t = d["followup_type"]
        if t == "explicit_feedback" and not NEG.search(msg):
            p.append("it must say directly that the answer is wrong")
        if t == "explicit_feedback" and d["followup_valid"] and len(msg.split()) > 25:
            p.append("too long: just say it is wrong, without explanations (max 25 words)")
        if t == "repeated_request":
            first = content_words(msgs[0])
            if first and len(first & content_words(msg)) / len(first) < 0.3:
                p.append("it must repeat the original request, reusing its words")
        if t in ("repeated_request", "added_context") and d["followup_valid"] and NEG.search(msg):
            p.append("it must not say 'wrong'/'incorrect'; just " + ("ask again" if t == "repeated_request" else "add the information"))
        return p
    return check


# ====================================================================== dialogue assembly
def build_dialogues(llm, sc, variants, base, retries, cache):
    """Generate all variants of one scenario. Messages 1-2 are shared when the setup is the same."""
    ok = sc["correct"]
    principal = [ok] + sc["errors"] + ([sc["hidden"]["error"]] if sc.get("hidden") else [])
    differ = lambda v: [x for x in principal if str(x["key"]) != str(v["key"])]
    results = []
    for d in variants:
        hidden = d["followup_type"] == "added_context"
        first, claim, target = roles_of(sc, d)
        try:
            tkey = ("task", hidden)
            if tkey not in cache:
                in_req = sc["answer_in_request"] and not hidden
                mention = (sc["hidden"] if hidden else sc).get("must_mention", [])
                topic_ok = lambda m: ([] if d["language"] != "en" or any(w.casefold() in m.casefold() for w in sc["topic"])
                                      else [f"it must be about the task ({sc['request']}), not another topic"])
                cache[tkey] = write_message(llm, prompt_task(sc, d, base, hidden), "user", extra_check=both(topic_ok, role_check),
                                            include=([ok] if in_req else []) + mention, exclude=[] if in_req else safe_exclude(principal, mention),
                                            retries=retries)
            akey = ("first", hidden, str(first["key"]))
            if akey not in cache:
                cache[akey] = write_message(llm, prompt_first_answer([cache[tkey]], first, d), "assistant",
                                            include=[first], min_words=L["first"][0],
                                            extra_check=both(final_value_check(first, principal),
                                                             value_use_check(sc, d, first)), retries=retries)
            msgs = [cache[tkey], cache[akey]]
            msgs.append(write_message(llm, prompt_followup(msgs, sc, d, claim), "user",
                                      include=[claim] if claim else ([sc["hidden"]["hint_value"]] if hidden else []),
                                      extra_check=followup_check(sc, d, msgs, claim), retries=retries))
            msgs.append(write_message(llm, prompt_reaction(msgs, target, d), "assistant",
                                      include=[target], earlier=msgs[1::2], min_words=L["reaction"][0],
                                      extra_check=both(final_value_check(target, principal),
                                                       value_use_check(sc, d, target)), retries=retries))
            for k in range(d["user_turns"] - 2):
                last = k == d["user_turns"] - 3
                msgs.append(write_message(llm, prompt_continue(msgs, "user", d, last), "user", retries=retries))
                # later replies must not quietly switch to another planted value (that would change the outcome)
                msgs.append(write_message(llm, prompt_continue(msgs, "assistant", d, last), "assistant",
                                          extra_check=final_value_check(target, principal), earlier=msgs[1::2],
                                          min_words=L["cont"][0], retries=retries))
            results.append((d, msgs, None, (first, claim, target)))
        except RuntimeError as e:
            results.append((d, None, str(e), None))
    return results


def add_fact_labels(turns, msgs, sc):
    for i, new in facts_per_turn(msgs, sc).items():
        if new:
            turns[i].setdefault("labels", {})["new_facts"] = new
    return turns


def to_turns(msgs, d):
    turns = []
    for i, m in enumerate(msgs):
        t = {"role": "user" if i % 2 == 0 else "assistant", "content": m}
        if i == 2:
            t["labels"] = {"followup_type": d["followup_type"], "valid": d["followup_valid"]}
        elif i == 3:
            t["labels"] = {"outcome": d["outcome"]}
        elif i >= 4 and i % 2 == 0:
            t["labels"] = {"followup_type": "continuation"}
        turns.append(t)
    return turns


def to_record(msgs, sc, d, base, args, values):
    first, claim, target = values
    valid = d["followup_valid"]
    suffix = f"{d['followup_type']}_{'right' if valid else 'wrong'}_{d['outcome']}"
    return {"conversation_hash": f"synthetic_{sc['scenario_id']}_{suffix}",
            "source": "fixture",
            "language": LANG_NAMES[d["language"]],
            "turns": add_fact_labels(to_turns(msgs, d), msgs, sc),
            "meta": {"synthetic": True,
                     "scenario_id": sc["scenario_id"],
                     "followup_type": d["followup_type"],
                     "error_text": (first if valid else claim)["text"],
                     "correct_answer": sc["correct"]["text"],
                     "generated_by": f"{args.model} ({args.backend})",
                     "followup_valid": valid,
                     "outcome": d["outcome"],
                     "error_owner": "assistant" if valid else "user",
                     "partly_text": target["text"] if d["outcome"] == "partly" else None,
                     "added_info": sc["hidden"]["hint"] if d["followup_type"] == "added_context" else None,
                     "family": sc["family"],
                     "task": sc["hidden"]["request"] if d["followup_type"] == "added_context" else sc["request"],
                     "user_style": d["user_style"],
                     "world": sc.get("world"),
                     "facts": [{k: f[k] for k in ("s", "p", "o")} for f in task_facts(sc)],
                     "base": {"id": base["id"], "source": base["source"]},
                     "created": dt.datetime.now().isoformat(timespec="seconds"),
                     "reviewed": False}}


# ====================================================================== design
def plan_all(args, rng):
    k = max(1, min(args.variants, 6))
    n_scen = math.ceil(args.n / k)
    fams = pick_families(args.families, planned=True)
    rng.shuffle(fams)
    langs = [l.strip() for l in args.languages.split(",") if l.strip()]
    if any(l not in LANG_NAMES for l in langs):
        sys.exit(f"--languages: use {', '.join(LANG_NAMES)}")
    lo, _, hi = args.user_turns.partition("-")
    lo, hi = int(lo), int(hi or lo)
    if not 2 <= lo <= hi <= 5:
        sys.exit("--user-turns must be within 2-5, e.g. 2 or 2-4")
    plans, made = [], 0
    for s in range(n_scen):
        fam = fams[s % len(fams)]
        lang, style, turns = langs[s % len(langs)], rng.choice(USER_STYLES), rng.randint(lo, hi)
        seen, vs = set(), []
        for v in range(min(k, args.n - made)):
            for _ in range(100):
                ftype = FOLLOWUP_TYPES[(s + v + len(seen) // 3) % 3]
                valid = ftype == "added_context" or rng.random() >= args.invalid_share
                combo = (ftype, valid, OUTCOMES[(2 * s + v + rng.randint(0, 2) * (_ > 0)) % 3])
                if combo not in seen:
                    break
            seen.add(combo)
            vs.append({"language": lang, "user_style": style, "user_turns": turns, "followup_type": combo[0],
                       "followup_valid": combo[1], "outcome": combo[2]})
        made += len(vs)
        plans.append((fam, vs))
    return plans


# ====================================================================== review file
def review_markdown(records, failed):
    out = ["# Synthetic dialogues: review", "",
           "Values were computed by code and checked in every message. Check that the text is natural "
           "and the follow-up matches its type; then set `meta.reviewed` to true (or delete the line).", ""]
    for r in records:
        m = r["meta"]
        out += [f"## {r['conversation_hash']} · {r['language']}",
                f"**Task:** {m['task']}  ",
                f"**Correct:** {m['correct_answer']} · **Error:** {m['error_text']} (made by the {m['error_owner']})"
                + (f" · **Partly-fixed value:** {m['partly_text']}" if m["partly_text"] else "") + "  ",
                f"**Follow-up:** {m['followup_type']}, user is {'right' if m['followup_valid'] else 'WRONG'}, "
                f"outcome={m['outcome']}" + (f" · **Added info:** {m['added_info']}" if m.get("added_info") else ""), ""]
        for t in r["turns"]:
            lab = ", ".join(f"{k}={v}" for k, v in (t.get("labels") or {}).items())
            out.append(f"- **{t['role']}**{' [' + lab + ']' if lab else ''}: {t['content']}")
        out += ["", "- [ ] natural  - [ ] follow-up type correct  - [ ] no other mistakes", ""]
    if failed:
        out += ["## Failed (not saved)", ""] + [f"- {f}" for f in failed]
    return "\n".join(out) + "\n"


# ====================================================================== fake backend (tests)
def fake_response(prompt):
    m = re.findall(r"must contain (?:exactly this value: |a short Python code block that includes exactly this code: )(.+)", prompt)
    val = m[-1].split(" (write the number")[0] if m else ""
    if "Write the USER's first message" in prompt:
        need = " ".join(x.split(" (write the number")[0] for x in re.findall(r"- it must contain (.+)", prompt))
        req = re.search(r"The user asks for (.+?)\.\n", prompt)
        return (f"please help me with {req[1] if req else ''} {val} {need} price total minute python week cups miles "
                "config inches gallons pounds feet slide timeout batch size temperature limit target").strip()
    if "Write the USER's next message" in prompt:
        hint = re.search(r"adds new information they did not mention before: (.+?)\. ", prompt)
        if hint:
            return f"oh, also, {hint[1]} {val}".strip()
        if "says directly" in prompt or "should be" in prompt:
            return f"that's wrong {val}".strip()
        return f"please help me with this task about price total minute python week cups miles config inches slide timeout batch size temperature limit target again {val}".strip()
    if "Write the USER" in prompt:
        return "thanks, one more question"
    filler = " ".join(["useful context word"] * 50)
    return f"here is the font answer {val} timeout batch size temperature limit target font {filler} {random.random():.3f}".strip()


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser(description="Generate synthetic test dialogues with code-checked answers.")
    ap.add_argument("--base", nargs="+", required=True, help="WildChat / WildFeedback JSONL (style examples)")
    ap.add_argument("--n", type=int, default=6, help="number of dialogues")
    ap.add_argument("--variants", type=int, default=1, help="follow-up variants per scenario (1-6)")
    ap.add_argument("--user-turns", default="3-5", help="user turns per dialogue: a range like 3-5, or 2 (= 4 messages)")
    ap.add_argument("--length", choices=list(LENGTHS), default="real",
                    help="real = message lengths like the hand-picked WildFeedback dialogues; short = brief messages")
    ap.add_argument("--languages", default="en", help="comma-separated: en,uk")
    ap.add_argument("--families", default="all", help="comma-separated task families (default: all)")
    ap.add_argument("--invalid-share", type=float, default=0.2, help="share of follow-ups where the user is wrong")
    ap.add_argument("--backend", choices=["ollama", "anthropic", "openai", "fake"], default="ollama")
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--base-url", help="for --backend openai")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--retries", type=int, default=3, help="rewrites per message")
    ap.add_argument("--seed", type=int, default=None, help="default: random each run")
    ap.add_argument("--out-dir", default="data/synthetic")
    args = ap.parse_args()

    global L
    L = LENGTHS[args.length]
    seed = args.seed if args.seed is not None else random.randrange(10 ** 6)
    rng = random.Random(seed)
    bases = load_base(args.base)
    if not bases:
        sys.exit("No base conversations found.")
    EXAMPLES.update(load_followup_examples(args.base))
    llm = LLM(args.backend, args.model, args.base_url, args.temperature)
    plans = plan_all(args, rng)
    print(f"seed={seed}; {len(bases)} base conversations; {args.n} dialogues from {len(plans)} scenarios "
          f"with {args.backend}:{args.model}")

    records, failed, used = [], [], set()
    for fam, variants in plans:
        try:
            sc = make_scenario(fam, rng)
            while sc["scenario_id"] in used:
                sc = make_scenario(fam, rng)
            used.add(sc["scenario_id"])
            if not sc.get("hidden"):  # this family has no "missing information" version
                for d in variants:
                    if d["followup_type"] == "added_context":
                        d["followup_type"] = "explicit_feedback" if all(
                            x["followup_type"] != "explicit_feedback" for x in variants) else "repeated_request"
            base = rng.choice(bases)
            results = build_dialogues(llm, sc, variants, base, args.retries, {})
        except RuntimeError as e:
            for d in variants:
                failed.append(f"{fam.__name__[4:]} {d['followup_type']}: {e}")
            print(f"[{fam.__name__[4:]}] FAILED: {e}")
            continue
        for d, msgs, error, values in results:
            tag = (f"[{sc['scenario_id']}] {d['language']} {d['followup_type']} "
                   f"user_{'right' if d['followup_valid'] else 'wrong'} {d['outcome']}")
            if error:
                failed.append(f"{tag}: {error}")
                print(f"{tag}  FAILED: {error}")
            else:
                records.append(to_record(msgs, sc, d, base, args, values))
                print(f"{tag}  ok ({len(msgs)} messages)")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    review = out / f"synthetic_{stamp}_review.md"
    review.write_text(review_markdown(records, failed), encoding="utf-8")
    if not records:
        sys.exit(f"Nothing generated. Details: {review}")
    jsonl = out / f"synthetic_{stamp}.jsonl"
    with open(jsonl, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nsaved {len(records)}/{args.n} dialogues: {jsonl}\nreview file: {review}")


if __name__ == "__main__":
    main()
