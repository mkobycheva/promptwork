"""Writing / format tasks whose constraints code can check (IFEval-style).

Real WildFeedback users mostly ask for information or ask the model to WRITE something, and they
complain about format and quality ("just write the changes in a list", "you can do better")
more than about wrong numbers. These families give the simulated user such tasks:
word limits, exact item counts, tables, banned words, JSON keys, "only list the corrections",
character limits. A check function decides whether a reply follows the instruction.

Used by simulate.py (a real chatbot answers; the code checks the constraint).
Each builder returns the same fields as the other families plus:
  answer = {"type": "constraint"} and check(reply) -> (ok: bool, what: str)
"""
from __future__ import annotations

import json
import re

ROLES = ["junior data analyst", "UX designer", "backend developer", "marketing coordinator", "lab technician",
         "customer support lead", "QA engineer", "project assistant"]
COMPANIES = ["Northgate Analytics", "Willow Robotics", "Amber Foods", "Kestrel Studio", "Linden Logistics", "Ridge Health"]
TOPICS = ["urban gardening", "indie game design", "personal finance for students", "night photography",
          "learning Japanese", "home coffee roasting", "board game history", "cycling to work"]
WRAP_START = re.compile(r"^\s*(sure|certainly|of course|absolutely|here('s| is| are)|below is|i'd be happy)\b", re.I)
WRAP_END = re.compile(r"^\s*(feel free|let me know|i hope|good luck|note:|this (letter|summary|tweet|cover letter)|"
                      r"you can (adjust|customi[sz]e|tweak)|remember to)", re.I)


def core(reply):
    """The deliverable without the chatbot's 'Here is...' / 'Let me know...' wrapper."""
    paras = [p for p in re.split(r"\n\s*\n", reply.strip()) if p.strip()]
    while paras and WRAP_START.match(paras[0]) and len(paras[0].split()) < 30 and paras[0].rstrip().endswith((":", "!", ".")):
        paras = paras[1:]
    while paras and WRAP_END.match(paras[-1]):
        paras = paras[:-1]
    text = "\n\n".join(paras).strip()
    text = re.sub(r"^```\w*\n|\n```$", "", text)
    return text.strip().strip('"“”')


def n_words(text):
    return len(re.findall(r"[A-Za-z0-9][\w'’-]*", text))


def list_items(text):
    return [l for l in text.splitlines() if re.match(r"^\s*(?:[-*•]|\d+[.)])\s+\S", l)]


def make_instructions(V):
    def lit(text):
        return V(text, text, "text")

    def placeholders(name):
        # constraint tasks have no planted answer values; these keep the shared code paths working
        return V("follows the instruction", "ok", "text"), [V(f"breaks the instruction ({name})", f"x1:{name}", "text"),
                                                            V("breaks it differently", f"x2:{name}", "text")]

    def fact(s, p, value):
        return {"s": s, "p": p, "o": value["text"], "v": value}

    def base(family, domain, topic, key, request, ignored, check, facts, must, hidden=None):
        ok, errs = placeholders(family)
        sc = dict(family=family, domain=domain, topic=topic, key=key, request=request, ignored=ignored,
                  correct=ok, errors=errs, avoid=[], facts=facts, must_mention=must,
                  answer={"type": "constraint"}, check=check, simulate_only=True, allow_new_numbers=True,
                  world=["Request", "Constraint"])
        if hidden:
            sc["hidden"] = hidden
        return sc

    # 1. cover letter with a word limit -------------------------------------------------------
    def i_cover_letter(rng):
        role, company, limit = rng.choice(ROLES), rng.choice(COMPANIES), rng.choice([120, 150, 180])
        lim = V(f"{limit} words", limit, "number")

        def check(reply):
            w = n_words(core(reply))
            return w <= limit, f"{w} words"
        req = f"a cover letter for a {role} position at {company}"
        return base("cover_letter", "career and job applications", ["cover", "letter", "job", role.split()[-1][:5]],
                    f"{role}{company}{limit}", f"{req}, at most {limit} words", f"the {limit}-word limit", check,
                    [fact("cover letter", "max_words", lim), fact("cover letter", "company", lit(company)),
                     fact("cover letter", "role", lit(role))], [lim, lit(company)],
                    dict(request=f"{req} (the word limit is not mentioned yet)", hint=f"it must be at most {limit} words "
                         "because of the job portal", hint_value=lim, error=V("too long", "too long", "text"),
                         must_mention=[lit(company)]))

    # 2. exactly N items ------------------------------------------------------------------------
    def i_list_n(rng):
        n = rng.choice([5, 6, 7, 8])
        topic = rng.choice(TOPICS)
        thing = rng.choice([f"name ideas for a podcast about {topic}", f"blog post titles about {topic}",
                            f"interview questions for a {rng.choice(ROLES)}", f"workshop activities about {topic}"])
        nv = V(str(n), n, "number")

        def check(reply):
            c = len(list_items(reply))
            return c == n, f"{c} items"
        return base("list_n", "creation", [thing.split()[0][:5], "idea", "list", "title", "question"],
                    f"{thing}{n}", f"exactly {n} {thing}, as a list", f"that they asked for exactly {n}", check,
                    [fact("list", "item_count", nv), fact("list", "content", lit(thing))], [nv],
                    dict(request=f"some {thing} (the number is not mentioned yet)", hint=f"they need exactly {n} of them, no more",
                         hint_value=nv, error=V("wrong count", "wrong count", "text"), must_mention=[]))

    # 3. comparison table with given columns -------------------------------------------------------
    def i_table(rng):
        items, cols = rng.choice([
            (["Python", "Go", "Rust"], ["Language", "Best for", "Learning curve"]),
            (["Pomodoro", "time blocking", "Getting Things Done"], ["Method", "How it works", "Good for"]),
            (["bus", "bike", "car sharing"], ["Option", "Cost", "Time"]),
            (["SQLite", "PostgreSQL", "MongoDB"], ["Database", "Type", "Typical use"]),
        ])

        def check(reply):
            rows = [l for l in reply.splitlines() if l.strip().startswith("|")]
            if len(rows) < 3:
                return False, "no table"
            header = rows[0].casefold()
            missing = [c for c in cols if c.casefold() not in header]
            data = [r for r in rows[1:] if not re.match(r"^\s*\|[\s:|-]+\|\s*$", r)]
            if missing:
                return False, "missing columns: " + ", ".join(missing)
            return len(data) >= len(items), f"{len(data)} rows"
        colv = V(cols[1], cols[1], "text")
        return base("table", "analysis", [items[0].casefold()[:5], "compar", "table"], f"{items}{cols}",
                    f"a comparison of {', '.join(items)} as a table with the columns {', '.join(cols)}",
                    "the table format with the columns they listed", check,
                    [fact("comparison", "items", lit(", ".join(items))), fact("comparison", "format", lit("table")),
                     fact("comparison", "columns", lit(", ".join(cols)))], [lit(items[0]), lit(items[1]), colv],
                    dict(request=f"a comparison of {', '.join(items)} (the format is not mentioned yet)",
                         hint=f"they need it as a table with the columns {', '.join(cols)}", hint_value=colv, key_words=["table"],
                         error=V("no table", "no table", "text"), must_mention=[lit(items[0]), lit(items[1])]))

    # 4. text without a banned word ---------------------------------------------------------------
    def i_no_word(rng):
        role = rng.choice(ROLES)
        word, stem = rng.choice([("passionate", "passion"), ("innovative", "innovat"), ("dynamic", "dynamic"),
                                 ("leverage", "leverag"), ("synergy", "synerg")])
        wv = V(word, word, "text")

        def check(reply):
            hits = re.findall(r"\b" + stem + r"\w*", core(reply), re.I)
            return not hits, (f"uses '{hits[0]}'" if hits else "ok")
        req = f"a short LinkedIn 'About' section for a {role}"
        return base("no_word", "career and job applications", ["linkedin", "about", "profile", role.split()[-1][:5]],
                    f"{role}{word}", f"{req} that does not use the word '{word}'", f"the ban on the word '{word}'", check,
                    [fact("profile text", "banned_word", wv), fact("profile text", "role", lit(role))], [wv],
                    dict(request=f"{req} (no banned words mentioned yet)",
                         hint=f"please don't use the word '{word}', recruiters see it everywhere", hint_value=wv,
                         error=V("uses the word", "uses the word", "text"), must_mention=[]))

    # 5. JSON with exact keys ----------------------------------------------------------------------
    def i_json_keys(rng):
        thing, keys = rng.choice([("a fictional book", ["title", "author", "year", "genres"]),
                                  ("a fictional cafe", ["name", "city", "opening_hours", "menu"]),
                                  ("a fictional user profile", ["username", "email", "age", "interests"]),
                                  ("a fictional event", ["title", "date", "location", "speakers"])])
        kv = V(keys[2], keys[2], "text")

        def check(reply):
            m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", reply, re.S) or re.search(r"(\{.*\})", reply, re.S)
            if not m:
                return False, "no JSON"
            try:
                obj = json.loads(m[1])
            except ValueError:
                return False, "invalid JSON"
            got = set(obj) if isinstance(obj, dict) else set()
            return got == set(keys), "keys: " + ", ".join(sorted(got))
        return base("json_keys", "software and web development", ["json", "object", "key"], f"{thing}{keys}",
                    f"a JSON object describing {thing} with exactly these keys: {', '.join(keys)}",
                    "the exact keys they listed", check,
                    [fact("json object", "describes", lit(thing))] + [fact("json object", "key", lit(k)) for k in keys],
                    [lit(k) for k in keys],
                    dict(request=f"a JSON object describing {thing} (the keys are not mentioned yet)",
                         hint=f"it must have exactly the keys {', '.join(keys)}", hint_value=kv,
                         error=V("other keys", "other keys", "text"), must_mention=[]))

    # 6. fix typos, but only list the corrections (from a real WildFeedback complaint) -------------------
    TYPO_SENTENCES = [("recieve", "receive", "Volunteers will {} gloves at the gate."),
                      ("definately", "definitely", "We will {} need more watering cans."),
                      ("seperate", "separate", "Please keep compost in a {} bin."),
                      ("occured", "occurred", "The flooding {} after the heavy rain."),
                      ("accomodate", "accommodate", "The shed can {} twenty people."),
                      ("untill", "until", "The gate stays open {} six."),
                      ("goverment", "government", "The local {} gave us a small grant."),
                      ("tommorow", "tomorrow", "The next meeting is {} at noon.")]
    NEUTRAL = ["Thanks to everyone who helped last month.", "New members are always welcome.",
               "Bring a friend if you like."]

    def i_only_changes(rng):
        picks = rng.sample(TYPO_SENTENCES, 3)
        wrong = [w for w, _, _ in picks]
        sents = [t.format(w) for w, _, t in picks] + [rng.choice(NEUTRAL)]
        text = "Garden news: " + " ".join(sents)

        def check(reply):
            fixed = [c for _, c, _ in picks if re.search(r"\b" + c + r"\b", reply, re.I)]
            words = re.findall(r"\w+", text.casefold())
            rw = " ".join(re.findall(r"\w+", reply.casefold()))
            rewrote = any(" ".join(words[i:i + 10]) in rw for i in range(len(words) - 9))
            if rewrote:
                return False, "rewrote the whole text"
            return len(fixed) == 3, f"{len(fixed)} of 3 typos fixed"
        return base("only_changes", "writing and publishing", ["typo", "text", "fix", "correct", "spell"],
                    text, f"fixing the typos in this text, listing only the corrections without rewriting the text: «{text}»",
                    "that they asked for the corrections only, not the whole text", check,
                    [fact("text", "typo", lit(w)) for w in wrong] + [fact("answer", "format", lit("only the corrections"))],
                    [lit(w) for w in wrong],
                    dict(request=f"fixing the typos in this text: «{text}» (they do not say how to show the result yet)",
                         hint="they don't want the whole text again, just a list of the changes",
                         hint_value=V("changes", "changes", "text"), error=V("rewrote", "rewrote", "text"),
                         must_mention=[lit(w) for w in wrong]))

    # 7. summary in exactly N bullet points ---------------------------------------------------------
    def i_bullets(rng):
        n = rng.choice([2, 3, 4])
        town = rng.choice(["Kestrel Bay", "Linden Falls", "Saltmarsh", "Northgate"])
        text = (f"The {town} council voted on Tuesday to close Harbor Street to cars on weekends from May. "
                f"Local cafes asked for the change after a pilot last summer brought more visitors. "
                f"Residents can still drive to their garages before 10 am. Delivery vans will use a new loading zone "
                f"on Mill Lane. The council will review the plan in October.")
        nv = V(str(n), n, "number")

        def check(reply):
            c = len(list_items(reply))
            return c == n, f"{c} bullet points"
        return base("bullets", "news and summaries", ["summar", "bullet", "point", "council"], f"{town}{n}",
                    f"a summary of this text in exactly {n} bullet points: «{text}»", f"exactly {n} bullet points", check,
                    [fact("summary", "bullet_count", nv), fact("source text", "about", lit(town))], [nv, lit(town)],
                    dict(request=f"a short summary of this text: «{text}» (the format is not mentioned yet)",
                         hint=f"it should be exactly {n} bullet points", hint_value=nv,
                         error=V("other format", "other format", "text"), must_mention=[lit(town)]))

    # 8. post with a character limit and a hashtag ----------------------------------------------------
    def i_post(rng):
        limit = rng.choice([150, 200, 240])
        event, tag = rng.choice([("a free repair cafe this Saturday", "#RepairCafe"),
                                 ("the opening of a tiny community library", "#ReadLocal"),
                                 ("a 5 km charity run in Linden Park", "#RunForGood"),
                                 ("a beginners' chess evening at Amber Cafe", "#ChessNight")])
        lv, tv = V(f"{limit} characters", limit, "number"), V(tag, tag, "text")

        def check(reply):
            post = core(reply)
            ok_len, has_tag = len(post) <= limit, tag.casefold() in post.casefold()
            return ok_len and has_tag, f"{len(post)} characters" + ("" if has_tag else f", no {tag}")
        return base("post", "social media", ["post", "tweet", "announce", tag[1:5].casefold()], f"{event}{limit}{tag}",
                    f"a social media post announcing {event}, at most {limit} characters, with the hashtag {tag}",
                    f"the {limit}-character limit and the hashtag", check,
                    [fact("post", "max_characters", lv), fact("post", "hashtag", tv), fact("post", "event", lit(event))],
                    [lv, tv],
                    dict(request=f"a social media post announcing {event} with the hashtag {tag} (no length limit mentioned yet)",
                         hint=f"it must be at most {limit} characters, it is for a platform with a limit", hint_value=lv,
                         error=V("too long", "too long", "text"), must_mention=[tv]))

    fams = [i_cover_letter, i_list_n, i_table, i_no_word, i_json_keys, i_only_changes, i_bullets, i_post]

    def wrap(fn):
        def build(rng):
            return fn(rng)
        build.__name__ = "fam_" + fn.__name__[2:]
        build.simulate_only = True
        return build
    return [wrap(f) for f in fams]
