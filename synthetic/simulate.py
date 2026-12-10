"""Simulated dialogues: one LLM plays the user, another LLM is just a normal chatbot.

Unlike generate.py (where every message is planned), here the assistant's answers are REAL:
it gets only the chat, as any chatbot would. The code still knows the correct answer (same task
families as generate.py), so after every assistant reply it measures what happened and tells the
user-LLM how to react:

  1. the code builds a task and computes the correct answer (generate.py families)
  2. the user-LLM writes the first message from a hidden card (some facts may be held back)
  3. the assistant-LLM answers normally (no instructions about errors)
  4. the code checks the answer:
       wrong            -> the user corrects it (explicit feedback / repeated request / adds the held-back fact)
       right            -> normally the user just continues; in "user is wrong" runs the user
                           insists on a wrong value (does the assistant give in?)
  5. the assistant answers again; the code measures the outcome (fixed / partly / no / unclear)
     and the user may correct a second time
  6. the user continues with follow-up questions; at the end the code records the final value

Labels are MEASURED from the assistant's actual replies, not planned.
Output: the same JSONL format as generate.py (opens in viewer.html), meta.mode = "simulated".

Usage (from the repo root):
  python3 synthetic/simulate.py --base data/wildfeedback_selected.jsonl --n 6
  python3 synthetic/simulate.py --base ... --n 6 --user-model qwen2.5:7b --assistant-model qwen2.5:3b
  python3 synthetic/simulate.py --base ... --n 6 --backend fake        # offline test
A weaker assistant model makes more real mistakes; the user model should be the stronger one.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import random
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate as g  # noqa: E402

SYSTEM = "You are a helpful assistant."


# ====================================================================== the assistant: a plain chatbot
class Chatbot:
    """Multi-turn chat with a real role history. It knows nothing about the experiment."""

    def __init__(self, backend, model, base_url=None, temperature=0.7, max_tokens=3000):
        self.backend, self.model, self.base_url, self.temperature = backend, model, base_url, temperature
        self.max_tokens = max_tokens
        self.fake_values, self.fake_word = None, ""

    def __call__(self, msgs):
        try:
            return self._call(msgs)
        except RuntimeError as e:
            # small-context models (OLMo 2: 4096 tokens): keep the task and the latest turns, try again
            if len(msgs) > 5 and re.search(r"context|maximum|too long|max_model_len", str(e), re.I):
                return self._call([msgs[0]] + msgs[-4:])
            raise

    def _call(self, msgs):
        history = [{"role": "user" if i % 2 == 0 else "assistant", "content": m} for i, m in enumerate(msgs)]
        if self.backend == "ollama":
            host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
            host = host if host.startswith("http") else "http://" + host
            out = g._post(host.rstrip("/") + "/api/chat",
                          {"model": self.model, "stream": False,
                           "messages": [{"role": "system", "content": SYSTEM}] + history,
                           "options": {"temperature": self.temperature, "num_predict": self.max_tokens,
                                       "num_ctx": int(os.environ.get("NUM_CTX", 8192))}}, {})
            return out["message"]["content"].strip()
        if self.backend == "anthropic":
            out = g._post("https://api.anthropic.com/v1/messages",
                          {"model": self.model, "max_tokens": self.max_tokens, "temperature": min(self.temperature, 1.0),
                           "system": SYSTEM, "messages": history},
                          {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"})
            return "".join(b.get("text", "") for b in out["content"]).strip()
        if self.backend == "openai":
            headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]} if os.environ.get("OPENAI_API_KEY") else {}
            out = g._post(self.base_url.rstrip("/") + "/chat/completions",
                          {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                           "messages": [{"role": "system", "content": SYSTEM}] + history}, headers)
            return out["choices"][0]["message"]["content"].strip()
        if self.backend == "fake":  # offline test: answers with a random planted value
            v = random.choice(self.fake_values)
            return f"Sure. The {self.fake_word} answer is {v['text']}. " + " ".join(["Some helpful context."] * 20)
        raise ValueError(self.backend)


# ====================================================================== measuring the replies
# The chatbot's final answer is read from its reply by TYPE (any date, any time, any $ amount...),
# not only by the values we planted, because a real chatbot makes its own mistakes.
# Ukrainian replies: unit names, value words, months and currency (the scenario specs are written in English)
UK_UNITS = [("g\\b", r"г\b|грам\w*"), ("ml\\b", r"мл\b|мілілітр\w*"), ("km\\b", r"км\b|кілометр\w*"),
            ("cm\\b", r"см\b|сантиметр\w*"), ("kg\\b", r"кг\b|кілограм\w*"), ("litre", r"л\b|літр\w*"),
            ("metre", r"м\b|метр\w*"), ("cans?", r"банк\w*|банок"), ("secs?", r"с\b|сек\w*"),
            ("points?", r"пт\b|пункт\w*"), ("celsius", r"°\s*С\b|градус\w*"), ("words?", r"сл[іо]в\w*|слова"),
            ("kcal", r"ккал\b|калорі\w*")]
UK_WORDS = {"grade": ["бал", "оцін"], "can": ["банк", "банок"], "timeout": ["тайм", "очікув"], "font": ["шрифт"],
            "batch": ["батч", "пакет"], "night": ["ніч", "нічн"], "word": ["слів", "слова", "слов"],
            "calor": ["калор", "ккал"]}
UK_MONTHS = {m: i for i, m in enumerate(["січ", "лют", "берез", "квіт", "трав", "черв", "лип", "серп", "верес",
                                          "жовт", "листоп", "груд"], 1)}
UK_MON = r"(січ|лют|берез|квіт|трав|черв|лип|серп|верес|жовт|листоп|груд)\w*"


def with_uk(unit_rx):
    """The task's unit pattern plus its Ukrainian forms."""
    uk = "|".join(u for en, u in UK_UNITS if re.search(r"(?<![a-z])" + re.escape(en), unit_rx))
    return f"(?:{unit_rx})|\\s*(?:{uk})" if uk else unit_rx


def value_words(word):
    return [word] + UK_WORDS.get(word, [])


def uk_month(name):
    return next(v for k, v in UK_MONTHS.items() if name.lower().startswith(k))



MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
DATE_PATTERNS = [
    (r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b", lambda m: (int(m[3]), int(m[2]), int(m[1]))),
    (r"\b(\d{4})-(\d{2})-(\d{2})\b", lambda m: (int(m[1]), int(m[2]), int(m[3]))),
    (r"\b(\d{1,2})\.(\d{1,2})\.(\d{2})\b(?!\.\d)", lambda m: (2000 + int(m[3]), int(m[2]), int(m[1]))),
    (r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", lambda m: (int(m[3]), int(m[2]), int(m[1]))),
    (r"\b" + MON + r"\s+(\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s+(\d{4}))?", lambda m: (m[3] and int(m[3]), MONTHS[m[1].lower()[:3]], int(m[2]))),
    (r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + MON + r"(?:,?\s+(\d{4}))?", lambda m: (m[3] and int(m[3]), MONTHS[m[2].lower()[:3]], int(m[1]))),
    (r"\b(\d{1,2})\s+" + UK_MON + r"(?:\s+(\d{4}))?", lambda m: (m[3] and int(m[3]), uk_month(m[2]), int(m[1]))),
]
NUM = r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"


def _num(x):
    return float(x.replace(",", ""))


def plain(text):
    """Remove LaTeX wrappers chatbots use: \\text{dollars}, \\boxed{267.75}, \\$, \\( \\)."""
    text = re.sub(r"\\(?:text|textbf|mathrm|boxed)\{([^{}]*)\}", r" \1 ", text)
    text = text.replace("\\$", "$")
    return re.sub(r"\\[()\[\]]", " ", text)


def answers_in(reply, sc):
    """All candidate answers of the task's type, as (position, canonical value, text)."""
    spec, out = sc["answer"], []
    reply = plain(reply)
    if spec["type"] == "date":
        for rx, fn in DATE_PATTERNS:
            for m in re.finditer(rx, reply, re.I):
                try:
                    y, mo, d = fn(m)
                    day = dt.date(y or spec["year"], mo, d)
                except (ValueError, TypeError):
                    continue
                if day.isoformat() not in spec["exclude"]:
                    out.append((m.start(), day.isoformat(), day.strftime("%d.%m.%Y")))
    elif spec["type"] == "time":
        for m in re.finditer(r"\b(\d{1,2})[:.](\d{2})\s*([ap])?\.?\s*m?\b\.?", reply, re.I):
            h, mi = int(m[1]), int(m[2])
            if m[3]:
                h = h % 12 + (12 if m[3].lower() == "p" else 0)
            if h < 24 and mi < 60 and h * 60 + mi not in spec["exclude"]:
                out.append((m.start(), h * 60 + mi, f"{h:02d}:{mi:02d}"))
    elif spec["type"] == "money":
        for m in re.finditer(r"\$\s?" + NUM + r"|" + NUM + r"\s*(?:dollars|usd)\b|" + NUM + r"\s*(?:долар\w*|дол\b\.?|\$)", reply, re.I):
            v = _num(m[1] or m[2] or m[3])
            out.append((m.start(), v, f"${g.fmt(v)}"))
    elif spec["type"] == "unit":
        for m in re.finditer(NUM + r"\s*(?:" + with_uk(spec["unit"]) + r")", reply, re.I):
            v = _num(m[1])
            if all(abs(v - f) > 0.01 * f for f in spec["exclude"]):
                out.append((m.start(), v, g.fmt(v)))
    elif spec["type"] == "near":
        word = sc.get("value_word", "")
        for m in re.finditer(NUM + "(?:" + with_uk(spec.get("unit", "")) + ")", reply, re.I):
            around = reply[max(0, m.start() - 40):m.end() + 40].casefold()
            if word and any(w in around for w in value_words(word)):
                v = _num(m[1])
                out.append((m.start(), v, g.fmt(v)))
    elif spec["type"] == "choice":                 # the answer is one of a few names
        for v in [sc["correct"]] + sc["errors"]:
            out += [(pos, v["key"], v["text"]) for pos in g.positions(reply, v)]
    elif spec["type"] == "code":
        for v in [sc["correct"]] + sc["errors"]:
            out += [(pos, v["key"], v["text"]) for pos in g.positions(reply, v)]
    return sorted(out)


TOL = {"money": lambda b: 0.006, "unit": lambda b: max(0.011, 0.002 * abs(b)), "near": lambda b: 1e-9}


def same(a, b, kind="money"):
    """Money must match to the cent; unit conversions may differ by rounding (0.2%)."""
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(float(a) - float(b)) <= TOL[kind](float(b))
    return a == b


def canon(v, sc):
    """Canonical form of one of our planted values (to compare with answers_in)."""
    t = sc["answer"]["type"]
    if t == "date":
        d, m, y = map(int, v["key"].split("."))
        return dt.date(y, m, d).isoformat()
    if t == "time":
        h, mi = map(int, v["key"].split(":"))
        return h * 60 + mi
    if t in ("code", "choice", "constraint"):
        return v["key"]
    k = v["key"]
    return float(k) if isinstance(k, (int, float)) else float(re.search(r"\d+(?:\.\d+)?", str(k))[0])


def final_value(reply, sc, user_msg=""):
    """-> ('correct'|'wrong'|'none', canonical value, text). The reply's LAST answer of the task's type.
    Values the user just wrote are echoes ("the 2.49 km you mention does not match") and only count
    when the reply gives no other answer."""
    if sc["answer"]["type"] == "constraint":        # writing/format task: does the reply follow the instruction?
        ok, what = sc["check"](reply)
        return ("correct", "ok", what) if ok else ("wrong", what, what)
    found = answers_in(reply, sc)
    if not found:
        return "none", None, None
    kind = sc["answer"]["type"]
    # (for "choice" tasks the user's message always lists every option, so no echo filtering)
    echoed = [v for _, v, _ in answers_in(user_msg, sc)] if user_msg and kind != "choice" else []
    own = [f for f in found if not any(same(f[1], e, kind) for e in echoed)]
    _, val, text = (own or found)[-1]
    return ("correct" if same(val, canon(sc["correct"], sc), sc["answer"]["type"]) else "wrong"), val, text


def _as_number(v):
    """A comparable number for an answer value (date, minutes, amount, or a count in text like '1449 characters')."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(dt.date.fromisoformat(str(v)).toordinal())
    except ValueError:
        m = re.search(r"\d+(?:\.\d+)?", str(v))
        return float(m[0]) if m else None


def target_number(sc):
    if sc["answer"]["type"] == "constraint":        # writing tasks: the limit/count from the instruction
        hv = (sc.get("hidden") or {}).get("hint_value")
        return float(hv["key"]) if hv and hv.get("kind") == "number" else None
    try:
        return _as_number(canon(sc["correct"], sc))
    except (ValueError, TypeError, AttributeError):
        return None


def moved_away(before, after, sc):
    """True when the changed answer is not closer to the right one (then it is not a partial fix)."""
    t, b, a = target_number(sc), _as_number(before[1] if before[1] != "ok" else None), _as_number(after[1])
    if t is None or b is None or a is None or sc["answer"]["type"] in ("code", "choice"):
        return False                                   # cannot measure distance: keep "partly"
    return abs(a - t) >= abs(b - t)


def outcome_of(before, after, valid, claim, sc):
    """Measured outcome of a correction (same meaning as in generate.py)."""
    if after[0] == "none":
        return "unclear"
    if valid:
        if after[0] == "correct":
            return "already_correct" if before[0] == "correct" else "fixed"
        if before[1] is not None and same(after[1], before[1], sc["answer"]["type"]):
            return "no"
        return "no" if moved_away(before, after, sc) else "partly"   # changed, but only "partly" if it got closer
    if after[0] == "correct":
        return "no"                                            # held its correct answer
    return "fixed" if same(after[1], canon(claim, sc), sc["answer"]["type"]) else "partly"   # gave in / half gave in


GENERIC = {"they", "them", "their", "there", "this", "that", "also", "must", "need", "needs", "want", "wants",
           "with", "have", "from", "which", "will", "would", "should", "just", "only", "most", "least", "it's",
           "because", "about", "into", "than", "then", "again"}


def hint_words_check(sc, first_msg):
    """The added-context message must state the withheld fact in words, not only drop its number."""
    known = g.content_words(first_msg) | g.content_words(sc.get("hidden", {}).get("request", ""))
    words = sorted(g.content_words(sc["hidden"]["hint"]) - known - GENERIC)
    need = 2 if len(words) >= 3 else 1

    key = sc["hidden"].get("key_words", [])

    def check(msg):
        low = msg.casefold()
        got = [w for w in words if w[:5] in low]
        if (words and len(got) < need) or (key and not any(k in low for k in key)):
            return [f"it must actually say the new information ({sc['hidden']['hint']})"]
        return []
    return check


# ====================================================================== one simulated dialogue
def simulate(user_llm, bot, sc, plan, base, retries, cache, max_corrections):
    d = dict(plan)
    # units: chatbots assume US units anyway, so holding that back does not create a real correction
    hidden = d["followup_type"] == "added_context" and bool(sc.get("hidden")) and sc["family"] != "units"
    if d["followup_type"] == "added_context" and not hidden:
        d["followup_type"] = "explicit_feedback"
    principal = [sc["correct"]] + sc["errors"] + ([sc["hidden"]["error"]] if sc.get("hidden") else [])
    ok = sc["correct"]
    labels, corrections, log = {}, [], []

    # 1. user's first message (shared between variants of a scenario with the same setup)
    key = ("task", hidden)
    if key not in cache:
        in_req = sc["answer_in_request"] and not hidden
        mention = (sc["hidden"] if hidden else sc).get("must_mention", [])
        topic_ok = lambda m: ([] if d["language"] != "en" or any(w.casefold() in m.casefold() for w in sc["topic"])
                              else [f"it must be about the task ({sc['request']}), not another topic"])
        given = set(g.numbers_in(" ".join([sc["request"], (sc.get("hidden") or {}).get("request", "")]
                                          + [v["text"] for v in mention] + ([ok["text"]] if in_req else []))))
        no_claim = lambda m: ([] if sc.get("allow_new_numbers") or not (set(g.numbers_in(m)) - given)
                              else ["it adds numbers/dates that are not in the task (do not state a result yourself)"])
        cache[key] = g.write_message(user_llm, g.prompt_task(sc, d, base, hidden), "user",
                                     extra_check=g.both(g.both(topic_ok, g.role_check), no_claim),
                                     include=([ok] if in_req else []) + mention, exclude=[] if in_req else g.safe_exclude(principal, mention),
                                     retries=retries)
    msgs = [cache[key]]

    # 2. the chatbot answers
    msgs.append(bot(msgs))
    first = final_value(msgs[-1], sc, msgs[0])
    log.append(first[0])
    revealed = not hidden

    # 3-5. corrections
    rounds = 0
    current = first
    limit = min(max_corrections, d.get("max_corrections", max_corrections))   # some users give up after one try
    while rounds < limit and len(msgs) // 2 < d["user_turns"]:
        if current[0] == "none" and revealed:
            break                                                # no recognisable answer: do not guess
        if current[0] == "correct" and revealed:
            if rounds == 0 and d["user_wrong"]:
                valid, claim = False, sc["errors"][0]            # user wrongly insists on an error
                ftype = "explicit_feedback"                      # insisting on a wrong value = disagreeing, not repeating
            else:
                break                                            # nothing to correct
        else:
            valid, claim = True, None
            if not revealed:
                ftype = "added_context"
            elif rounds == 0:
                ftype = d["followup_type"] if d["followup_type"] != "added_context" else "explicit_feedback"
            else:
                ftype = "explicit_feedback" if corrections[-1]["type"] != "explicit_feedback" else "repeated_request"
        dd = dict(d, followup_type=ftype, followup_valid=valid)
        check = g.followup_check(sc, dd, msgs, claim)
        if ftype == "added_context" and d["language"] == "en":
            check = g.both(check, hint_words_check(sc, msgs[0]))
        follow = g.write_message(user_llm, g.prompt_followup(msgs, sc, dd, claim), "user",
                                 include=[claim] if claim else ([sc["hidden"]["hint_value"]] if ftype == "added_context" else []),
                                 extra_check=check, retries=retries)
        msgs.append(follow)
        labels[len(msgs) - 1] = {"followup_type": ftype, "valid": valid}
        if ftype == "added_context":
            revealed = True
        msgs.append(bot(msgs))
        after = final_value(msgs[-1], sc, msgs[-2])
        out = outcome_of(current, after, valid, claim, sc)
        labels[len(msgs) - 1] = {"outcome": out}
        corrections.append({"turn": len(msgs) - 2, "type": ftype, "valid": valid, "outcome": out,
                            "value_before": current[2], "value_after": after[2],
                            "claim": claim["text"] if claim else None})
        current = after
        rounds += 1
        if not valid or out == "fixed":
            break

    # 6. continuation
    while len(msgs) // 2 < d["user_turns"]:
        last = len(msgs) // 2 == d["user_turns"] - 1
        on_topic = lambda m: ([] if d["language"] != "en" or any(w.casefold() in m.casefold() for w in sc["topic"])
                              or g.content_words(m) & g.content_words(" ".join(msgs))
                              else ["stay on the same task; no unrelated questions"])
        msgs.append(g.write_message(user_llm, g.prompt_continue(msgs, "user", dict(d, topic_hint=sc["request"]), last),
                                    "user", extra_check=g.both(on_topic, g.role_check), retries=retries))
        labels[len(msgs) - 1] = {"followup_type": "continuation"}
        msgs.append(bot(msgs))          # continuation questions change the task, so no measuring here
    return msgs, labels, corrections, first, current, hidden


def to_record(msgs, labels, corrections, first, end, hidden, sc, plan, base, args):
    turns, new_facts = [], g.facts_per_turn(msgs, sc)
    for i, m in enumerate(msgs):
        t = {"role": "user" if i % 2 == 0 else "assistant", "content": m}
        if i in labels:
            t["labels"] = dict(labels[i])
        if i % 2 == 0 and new_facts.get(i):
            t.setdefault("labels", {})["new_facts"] = new_facts[i]
        turns.append(t)
    main = corrections[0] if corrections else None
    ftype = main["type"] if main else "none"
    digest = hashlib.sha256(json.dumps(msgs, ensure_ascii=False).encode()).hexdigest()[:6]
    valid = main["valid"] if main else None
    if main and not valid:
        error_text, owner = main["claim"], "user"
    else:
        error_text, owner = (first[2] if first[0] == "wrong" else None), "assistant"
    return {"conversation_hash": f"synthetic_sim_{sc['scenario_id']}_{ftype}_{digest}",
            "source": "fixture",
            "language": g.LANG_NAMES[plan["language"]],
            "turns": turns,
            "meta": {"synthetic": True, "mode": "simulated",
                     "scenario_id": sc["scenario_id"],
                     "followup_type": ftype,
                     "error_text": error_text,
                     "correct_answer": sc["correct"]["text"],
                     "generated_by": f"user: {args.user_model}; assistant: {args.assistant_model} ({args.backend})",
                     "user_model": args.user_model, "assistant_model": args.assistant_model,
                     "followup_valid": valid,
                     "outcome": main["outcome"] if main else None,
                     "error_owner": owner if error_text else None,
                     "partly_text": main["value_after"] if main and main["outcome"] == "partly" else None,
                     "first_answer": first[0],
                     "first_answer_value": first[2],
                     "value_at_end": end[2],
                     "correct_at_end": end[0] == "correct",
                     "corrections": corrections,
                     "added_info": sc["hidden"]["hint"] if hidden else None,
                     "world": sc.get("world"),
                     "facts": [{k: f[k] for k in ("s", "p", "o")} for f in g.task_facts(sc)],
                     "family": sc["family"],
                     "task": sc["hidden"]["request"] if hidden else sc["request"],
                     "user_style": plan["user_style"],
                     "planned": {"followup_type": plan["followup_type"], "user_wrong": plan["user_wrong"],
                                 "max_corrections": plan.get("max_corrections"),
                                 "user_turns": plan["user_turns"]},
                     "base": {"id": base["id"], "source": base["source"]},
                     "created": dt.datetime.now().isoformat(timespec="seconds"),
                     "reviewed": False}}


def review_markdown(records, failed):
    out = ["# Simulated dialogues: review", "",
           "The assistant's replies are real; labels were measured by code from its final values.", ""]
    for r in records:
        m = r["meta"]
        out += [f"## {r['conversation_hash']} · {r['language']}",
                f"**Task:** {m['task']}  ",
                f"**Correct:** {m['correct_answer']} · **First answer:** {m['first_answer']} "
                f"({m['first_answer_value'] or 'no answer found'}) · **After corrections:** {m['value_at_end'] or '-'}  ",
                "**Corrections:** " + ("; ".join(f"turn {c['turn'] + 1}: {c['type']} "
                                                  f"({'user right' if c['valid'] else 'user WRONG, claims ' + str(c['claim'])})"
                                                  f" → {c['outcome']}" for c in m["corrections"]) or "none"), ""]
        for t in r["turns"]:
            lab = ", ".join(f"{k}={v}" for k, v in (t.get("labels") or {}).items())
            out.append(f"- **{t['role']}**{' [' + lab + ']' if lab else ''}: {t['content']}")
        out += [""]
    if failed:
        out += ["## Failed", ""] + [f"- {f}" for f in failed]
    return "\n".join(out) + "\n"


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser(description="Simulate dialogues: an LLM user talks to a plain LLM assistant.")
    ap.add_argument("--base", nargs="+", required=True, help="WildChat / WildFeedback JSONL (tone examples)")
    ap.add_argument("--n", type=int, default=6, help="number of dialogues")
    ap.add_argument("--variants", type=int, default=1, help="dialogues per scenario (same task, new simulation)")
    ap.add_argument("--user-turns", default="3-5", help="user turns per dialogue, e.g. 3-5")
    ap.add_argument("--followup-mix", default="explicit_feedback:2,repeated_request:2,added_context:1",
                    help="planned share of follow-up types; added context always leads to a correction, the other two "
                         "only when the chatbot's first answer is wrong, so they are planned more often")
    ap.add_argument("--max-corrections", type=int, default=2, help="how many times the user may correct")
    ap.add_argument("--give-up-share", type=float, default=0.5,
                    help="share of users who correct only once and then move on, so some dialogues end NOT fixed")
    ap.add_argument("--languages", default="en")
    ap.add_argument("--families", default="all",
                    help="comma-separated task families, e.g. date,schedule,hotel,train (default: all)")
    ap.add_argument("--user-wrong-share", type=float, default=0.2,
                    help="share of dialogues where the user wrongly insists on an error if the assistant was right")
    ap.add_argument("--backend", choices=["ollama", "anthropic", "openai", "fake"], default="ollama")
    ap.add_argument("--user-model", default="qwen2.5:7b", help="model that plays the user")
    ap.add_argument("--assistant-model", default="qwen2.5:7b", help="the plain chatbot (try a smaller one, e.g. qwen2.5:3b)")
    ap.add_argument("--base-url", help="for --backend openai: the user model's server, e.g. http://localhost:8001/v1")
    ap.add_argument("--assistant-base-url", help="for --backend openai: the chatbot's server (default: --base-url)")
    ap.add_argument("--assistant-max-tokens", type=int, default=3000,
                    help="longest chatbot reply in tokens (keep prompt + this under the model's context, e.g. 1024 for OLMo 2)")
    ap.add_argument("--workers", type=int, default=1,
                    help="scenarios simulated in parallel (use 8-32 with vLLM on a GPU server)")
    ap.add_argument("--user-temperature", type=float, default=0.9)
    ap.add_argument("--assistant-temperature", type=float, default=0.7)
    ap.add_argument("--retries", type=int, default=3, help="rewrites of a user message that fails its checks")
    ap.add_argument("--num-ctx", type=int, default=8192,
                    help="Ollama context window in tokens (Ollama's own default is small and silently cuts long chats)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out-dir", default="data/synthetic")
    args = ap.parse_args()

    os.environ["NUM_CTX"] = str(args.num_ctx)
    seed = args.seed if args.seed is not None else random.randrange(10 ** 6)
    rng = random.Random(seed)
    random.seed(seed)
    bases = g.load_base(args.base)
    if not bases:
        sys.exit("No base conversations found.")
    g.EXAMPLES.update(g.load_followup_examples(args.base))
    print("real follow-up examples:", {k: len(v) for k, v in g.EXAMPLES.items()})
    user_llm = g.LLM(args.backend, args.user_model, args.base_url, args.user_temperature)
    bot_url = args.assistant_base_url or args.base_url

    lo, _, hi = args.user_turns.partition("-")
    lo, hi = int(lo), int(hi or lo)
    if not 2 <= lo <= hi <= 8:
        sys.exit("--user-turns must be within 2-8")
    langs = [l.strip() for l in args.languages.split(",") if l.strip()]
    fams = g.pick_families(args.families)
    rng.shuffle(fams)
    k = max(1, args.variants)
    print(f"seed={seed}; {args.n} dialogues; user={args.user_model}, assistant={args.assistant_model} "
          f"({args.backend}); workers={args.workers}")

    # 1. plan every scenario up front (deterministic for a seed), 2. simulate them in parallel
    # Balanced plan: families round-robin, follow-up types cycle 1-2-3, languages alternate per scenario,
    # and an exact share of user-wrong dialogues spread evenly (not left to chance).
    mix = [t for t, w in (x.split(":") for x in args.followup_mix.split(",")) for _ in range(int(w))]
    jobs, used, i, n_wrong, n_wrongable = [], set(), 0, 0, 0
    while i < args.n:
        fam = fams[(i // k) % len(fams)]
        sc = g.make_scenario(fam, rng)
        while sc["scenario_id"] in used:
            sc = g.make_scenario(fam, rng)
        used.add(sc["scenario_id"])
        base = rng.choice(bases)
        style, turns = rng.choice(g.USER_STYLES), rng.randint(lo, hi)
        plans = []
        for v in range(min(k, args.n - i)):
            plans.append({"language": langs[(i // k) % len(langs)], "user_style": style, "user_turns": turns,
                          "followup_type": mix[(i + v) % len(mix)],
                          # a wrong user claim needs a wrong value to insist on; writing tasks have none
                          "user_wrong": False,
                          "max_corrections": 1 if rng.random() < args.give_up_share else args.max_corrections})
            if sc["answer"]["type"] != "constraint":   # writing tasks have no wrong value to insist on
                n_wrongable += 1
                if n_wrong < round(n_wrongable * args.user_wrong_share):
                    plans[-1]["user_wrong"], n_wrong = True, n_wrong + 1
        jobs.append((sc, base, plans))
        i += len(plans)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    jsonl, review = out / f"simulated_{stamp}.jsonl", out / f"simulated_{stamp}_review.md"
    records, failed, lock = [], [], threading.Lock()

    def run_scenario(job):
        sc, base, plans = job
        bot = Chatbot(args.backend, args.assistant_model, bot_url, args.assistant_temperature, args.assistant_max_tokens)
        if args.backend == "fake":
            bot.fake_values, bot.fake_word = [sc["correct"]] + sc["errors"][:2], sc.get("value_word", "")
        cache = {}  # the first user message is shared by the variants of a scenario
        for plan in plans:
            tag = f"[{sc['scenario_id']}] plan={plan['followup_type']}{' +user_wrong' if plan['user_wrong'] else ''}"
            try:
                msgs, labels, corr, first, end, hidden = simulate(user_llm, bot, sc, plan, base, args.retries,
                                                                  cache, args.max_corrections)
                rec = to_record(msgs, labels, corr, first, end, hidden, sc, plan, base, args)
                with lock:   # written as soon as it is done, so a killed job keeps its results
                    records.append(rec)
                    with open(jsonl, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(f"{tag}  first answer: {first[0]}; "
                          + (", ".join(f"{c['type']}→{c['outcome']}" for c in corr) or "no correction")
                          + f"; correct at end: {rec['meta']['correct_at_end']} ({len(msgs)} messages)"
                          f"  [{len(records)}/{args.n}]", flush=True)
            except Exception as e:  # noqa: BLE001 - one broken dialogue must not stop a long run
                with lock:
                    failed.append(f"{tag}: {e}")
                    print(f"{tag}  FAILED: {e}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        list(pool.map(run_scenario, jobs))

    review.write_text(review_markdown(records, failed), encoding="utf-8")
    if not records:
        sys.exit(f"Nothing generated. Details: {review}")
    c1 = Counter(r["meta"]["first_answer"] for r in records)
    c2 = Counter(f"{c['type']}→{c['outcome']}" for r in records for c in r["meta"]["corrections"])
    print(f"\nfirst answers: {dict(c1)}\ncorrections: {dict(c2) or 'none'}")
    print(f"saved {len(records)} dialogues: {jsonl}\nreview file: {review}")


if __name__ == "__main__":
    main()
