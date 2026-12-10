"""Synthetic mini-ontologies ("worlds") for test dialogues.

Each world is a tiny invented knowledge graph: entities (a hotel, a company, a library...), their
properties and one rule. The code fills it with random fictional values, computes the correct answer
from the rule and derives typical wrong answers. Every fact is kept as a triple
(subject, property, value), so we know exactly which facts the user revealed in which turn.

All names are invented. Values are random, so no model can know them in advance.
make_worlds(...) returns scenario builders with the same fields as the families in generate.py,
plus "facts" (the triples) and "world" (the ontology classes used).
"""
from __future__ import annotations

import datetime as dt
import math

FIRST = ["Ilse", "Tomas", "Aino", "Pavlo", "Mira", "Joren", "Lena", "Dario", "Saskia", "Oleh", "Nadia", "Emil",
         "Vera", "Kasper", "Yuna", "Ruben", "Halina", "Teo", "Marit", "Ivo"]
LAST = ["Mardi", "Brevik", "Kask", "Hrytsenko", "Okafor", "Lindqvist", "Varga", "Sorensen", "Petrak", "Duval",
        "Moreau", "Hollis", "Tamm", "Kovalenko", "Ferrand", "Nakamura", "Ostrowski", "Riedel", "Calloway", "Vance"]
PLACE = ["Harbor", "Linden", "Copper", "Juniper", "Northgate", "Willow", "Saltmarsh", "Amber", "Kestrel", "Ridge"]


def make_worlds(V, fmt, time_value, date_value):
    """Build the world families with the helpers from generate.py (avoids a circular import)."""

    def money(x):
        x = round(x, 2)
        return V(f"${fmt(x)}", x, "number")

    def num(x, unit=""):
        return V(f"{fmt(x)}{' ' + unit if unit else ''}", x, "number")

    def cans(c):  # text value, so "2 cans" is not confused with the "2" in "m2"
        t = f"{c} {'can' if c == 1 else 'cans'}"
        return V(t, t, "text")

    def name(rng):
        return f"{rng.choice(FIRST)} {rng.choice(LAST)}"

    def fact(s, p, value):
        return {"s": s, "p": p, "o": value["text"], "v": value}

    # ---------------------------------------------------------------- 1. hotel booking
    def w_hotel(rng):
        hotel = f"Hotel {rng.choice(PLACE)}"
        n, g = rng.randint(2, 6), rng.randint(2, 4)
        price, bf, tax = rng.choice([72, 85, 96, 110, 128]), rng.choice([9, 12, 14, 16]), rng.choice([2, 3, 4.5])
        ok = n * (price + g * (bf + tax))
        f = [fact(hotel, "price_per_night", money(price)), fact(hotel, "breakfast_per_person", money(bf)),
             fact(hotel, "city_tax_per_person_per_night", money(tax)), fact("booking", "nights", num(n)),
             fact("booking", "guests", num(g))]
        req_base = (f"the total cost of {n} nights at {hotel} for {g} people: ${price} per room per night, "
                    f"breakfast ${bf} per person per night")
        return dict(family="hotel", domain="travel", topic=["hotel", "night", "total", "cost", "stay"],
                    key=f"{hotel}{n}{g}{price}{bf}{tax}", world=["Hotel", "Booking", "Fee"],
                    request=f"{req_base}, city tax ${fmt(tax)} per person per night",
                    ignored="the city tax", correct=money(ok),
                    errors=[money(n * (price + g * bf)), money(n * (price + bf + tax)), money(price + g * (bf + tax)),
                            money(n * price + g * (bf + tax))],
                    avoid=[n, g, price, bf, tax], facts=f,
                    must_mention=[f[0]["v"], f[1]["v"], f[2]["v"], f[3]["v"], f[4]["v"]], answer={"type": "money"},
                    hidden=dict(request=f"{req_base} (the city tax is not mentioned yet)",
                                hint=f"there is also a city tax of ${fmt(tax)} per person per night",
                                hint_value=f[2]["v"], error=money(n * (price + g * bf)),
                                must_mention=[f[0]["v"], f[1]["v"], f[3]["v"], f[4]["v"]]))

    # ---------------------------------------------------------------- 2. parcel shipping
    def w_shipping(rng):
        carrier = f"{rng.choice(PLACE)} Post"
        t = sorted(rng.sample([6.5, 8, 9.9, 12, 14.5, 18, 22], 3))
        w = rng.choice([1.4, 3.2, 4.8, 6.5, 8.7])
        express = rng.choice([20, 25, 30])
        tier = t[0] if w <= 2 else t[1] if w <= 5 else t[2]
        other = t[1] if tier != t[1] else t[2]
        ok = tier * (1 + express / 100)
        table = f"up to 2 kg ${fmt(t[0])}, 2-5 kg ${fmt(t[1])}, 5-10 kg ${fmt(t[2])}"
        f = [fact(carrier, "price_up_to_2kg", money(t[0])), fact(carrier, "price_2_to_5kg", money(t[1])),
             fact(carrier, "price_5_to_10kg", money(t[2])), fact(carrier, "express_surcharge_percent", num(express, "%")),
             fact("parcel", "weight_kg", num(w, "kg"))]
        return dict(family="shipping", domain="logistics", topic=["parcel", "ship", "post", "kg", "cost", "send"],
                    key=f"{carrier}{t}{w}{express}", world=["Carrier", "Tariff", "Parcel"],
                    request=f"the price to send a {fmt(w)} kg parcel by express with {carrier}: {table}, express adds {express}%",
                    ignored="the express surcharge", correct=money(ok),
                    errors=[money(tier), money(other * (1 + express / 100)), money(tier + express), money(other)],
                    avoid=[w, express] + t, facts=f, must_mention=[x["v"] for x in f], answer={"type": "money"},
                    hidden=dict(request=f"the price to send a {fmt(w)} kg parcel with {carrier}: {table} (express not mentioned yet)",
                                hint=f"they need express delivery, which adds {express}%", hint_value=f[3]["v"],
                                error=money(tier), must_mention=[x["v"] for x in f[:3]] + [f[4]["v"]]))

    # ---------------------------------------------------------------- 3. library fine
    def w_library(rng):
        lib = f"{rng.choice(PLACE)} Library"
        loan_new, loan_std = 7, rng.choice([21, 28])
        fine = rng.choice([0.25, 0.5, 0.75])
        borrowed = dt.date(2027, 2, 1) + dt.timedelta(days=rng.randint(0, 200))
        days_kept = loan_new + rng.randint(4, 12)
        returned = borrowed + dt.timedelta(days=days_kept)
        ok = (days_kept - loan_new) * fine
        f = [fact(lib, "loan_days_new_release", num(loan_new, "days")), fact(lib, "loan_days_other", num(loan_std, "days")),
             fact(lib, "fine_per_day", money(fine)), fact("loan", "borrowed", date_value(borrowed)),
             fact("loan", "returned", date_value(returned)), fact("loan", "book_type", V("new release", "new release", "text"))]
        rules = f"new releases can be kept {loan_new} days, other books {loan_std} days, the fine is ${fmt(fine)} per late day"
        dates = f"borrowed on {borrowed:%d.%m.%Y}, returned on {returned:%d.%m.%Y}"
        late_std = max(0, days_kept - loan_std) * fine
        return dict(family="library", domain="library and study", topic=["library", "book", "fine", "late", "return"],
                    key=f"{lib}{borrowed}{days_kept}{fine}", world=["Library", "LoanRule", "Loan"],
                    request=f"the late fine for a new-release book from {lib}: {rules}; {dates}",
                    ignored="that the book is a NEW RELEASE (shorter loan)", correct=money(ok),
                    errors=[money(late_std), money((days_kept - loan_new + 1) * fine), money(days_kept * fine),
                            money((days_kept - loan_new - 1) * fine)],
                    avoid=[fine, loan_new, loan_std], facts=f,
                    must_mention=[f[0]["v"], f[1]["v"], f[2]["v"], f[3]["v"], f[4]["v"]], answer={"type": "money"},
                    hidden=dict(request=f"the late fine for a book from {lib}: {rules}; {dates} (they do not say what kind of book yet)",
                                hint="the book is a new release", hint_value=f[5]["v"], error=money(late_std),
                                must_mention=[f[0]["v"], f[1]["v"], f[2]["v"], f[3]["v"], f[4]["v"]])
                    if late_std != ok else None)

    # ---------------------------------------------------------------- 4. recipe scaling
    def w_recipe(rng):
        dish = rng.choice(["lentil soup", "banana bread", "vegetable curry", "pancakes", "risotto"])
        base, target = rng.choice([4, 6]), rng.choice([3, 5, 9, 10])
        amount = rng.choice([180, 240, 300, 360, 450])
        ingr = rng.choice(["flour", "rice", "lentils", "oats"])
        ok = amount * target / base
        f = [fact(dish, "servings_in_recipe", num(base, "servings")), fact(dish, f"{ingr}_grams", num(amount, "g")),
             fact("cook", "servings_wanted", num(target, "servings"))]
        return dict(family="recipe", domain="cooking", topic=[dish.split()[0][:5], "recipe", "serv", ingr[:4], "gram"],
                    key=f"{dish}{base}{target}{amount}", world=["Recipe", "Ingredient", "Serving"],
                    request=f"how many grams of {ingr} for {target} servings of {dish}, when the recipe uses {amount} g for {base} servings",
                    ignored=f"that the recipe is for {base} servings", correct=num(ok, "g"),
                    errors=[num(amount * base / target, "g"), num(amount * target, "g"), num(amount + (target - base) * 10, "g"),
                            num(amount * target / (base + 2), "g")],
                    avoid=[base, target, amount], facts=f, must_mention=[x["v"] for x in f],
                    answer={"type": "unit", "unit": r"g\b|grams?", "exclude": [amount]})

    # ---------------------------------------------------------------- 5. course grade
    def w_grade(rng):
        course = f"{rng.choice(['Statistics', 'Microeconomics', 'Organic Chemistry', 'Linear Algebra', 'Art History'])} {rng.randint(101, 299)}"
        wts = rng.choice([(20, 30, 50), (30, 30, 40), (25, 25, 50), (10, 40, 50)])
        sc_ = [rng.choice([62, 70, 74, 81, 88, 93]) for _ in range(3)]
        ok = sum(w * s for w, s in zip(wts, sc_)) / 100
        mean = sum(sc_) / 3
        f = [fact(course, "homework_weight", num(wts[0], "%")), fact(course, "midterm_weight", num(wts[1], "%")),
             fact(course, "final_weight", num(wts[2], "%")), fact("student", "homework_score", num(sc_[0])),
             fact("student", "midterm_score", num(sc_[1])), fact("student", "final_score", num(sc_[2]))]
        scores = f"homework {sc_[0]}, midterm {sc_[1]}, final exam {sc_[2]}"
        return dict(family="grade", domain="education", topic=["grade", "course", "final", "midterm", "score"],
                    key=f"{course}{wts}{sc_}", world=["Course", "GradingScheme", "Score"], value_word="grade",
                    request=f"the final course grade in {course}: {scores}; weights homework {wts[0]}%, midterm {wts[1]}%, final {wts[2]}%",
                    ignored="the weights of the parts", correct=num(round(ok, 2)),
                    errors=[num(round(mean, 2)), num(round((wts[2] * sc_[0] + wts[1] * sc_[1] + wts[0] * sc_[2]) / 100, 2)),
                            num(round((wts[0] * sc_[0] + wts[1] * sc_[1]) / (wts[0] + wts[1]), 2))],
                    avoid=sc_ + list(wts), facts=f, must_mention=[x["v"] for x in f],
                    answer={"type": "near", "unit": r"\s*%?"},
                    hidden=dict(request=f"the final course grade in {course}: {scores} (weights not mentioned yet)",
                                hint=f"the parts are weighted homework {wts[0]}%, midterm {wts[1]}%, final {wts[2]}%",
                                hint_value=f[2]["v"], error=num(round(mean, 2)), must_mention=[x["v"] for x in f[3:]])
                    if abs(ok - mean) > 0.05 else None)

    # ---------------------------------------------------------------- 6. expense approval (answer: a person)
    def w_approval(rng):
        company = f"{rng.choice(PLACE)} {rng.choice(['Analytics', 'Robotics', 'Foods', 'Studio', 'Logistics'])}"
        people = rng.sample([name(rng) for _ in range(8)], 3)
        while len(set(people)) < 3:
            people = [name(rng) for _ in range(3)]
        lead, head, cfo = people
        l1, l2 = rng.choice([300, 500]), rng.choice([2000, 3000])
        amount = rng.choice([l1 + rng.randint(40, 400), l2 + rng.randint(100, 900), rng.randint(60, l1 - 20)])
        ok = lead if amount <= l1 else head if amount <= l2 else cfo
        pv = {p: V(p, p, "text") for p in people}
        f = [fact(company, "approver_up_to", V(f"{lead} up to ${l1}", lead, "text")),
             fact(company, "approver_up_to", V(f"{head} up to ${l2}", head, "text")),
             fact(company, "approver_above", V(f"{cfo} above ${l2}", cfo, "text")),
             fact(company, "threshold_1", money(l1)), fact(company, "threshold_2", money(l2)),
             fact("expense", "amount", money(amount))]
        rule = f"team lead {lead} approves up to ${l1}, department head {head} up to ${l2}, CFO {cfo} anything above"
        return dict(family="approval", domain="workplace", topic=["approv", "expense", "sign", "who"],
                    key=f"{company}{people}{amount}", world=["Company", "Role", "Person", "ApprovalRule", "Expense"],
                    request=f"who has to approve a ${amount} expense at {company}: {rule}",
                    ignored="the approval limits", correct=pv[ok], errors=[pv[p] for p in people if p != ok],
                    avoid=[], facts=f, must_mention=[money(amount), pv[lead], pv[head], pv[cfo], money(l1), money(l2)],   # the limits too, or the chatbot can only guess
                    answer={"type": "choice"})

    # ---------------------------------------------------------------- 7. train connection
    def w_train(rng):
        a, b = rng.sample(["Ostrava", "Linz", "Tartu", "Ghent", "Malmo", "Lviv", "Porto", "Bergen"], 2)
        meet_h, meet_m = rng.choice([10, 11, 13, 15]), rng.choice([0, 30])
        dur, walk = rng.choice([55, 70, 85, 100]), rng.choice([15, 20, 25])
        meet = meet_h * 60 + meet_m
        deps = sorted({meet - dur - walk - rng.choice([5, 25]), meet - dur - walk - rng.choice([45, 65]),
                       meet - dur - walk + rng.choice([5, 15]), meet - dur - rng.choice([35, 50])})
        hm = lambda x: f"{x // 60:02d}:{x % 60:02d}"
        fits = [d for d in deps if d + dur + walk <= meet]
        if not fits or len(deps) < 3:
            return w_train(rng)
        ok = max(fits)
        no_walk = max(d for d in deps if d + dur <= meet)
        f = [fact(f"{a}-{b} train", "travel_minutes", num(dur, "minutes")),
             fact("traveller", "walk_from_station_minutes", num(walk, "minutes")),
             fact("meeting", "starts_at", time_value(hm(meet)))] + [fact(f"{a}-{b} train", "departs", time_value(hm(d))) for d in deps]
        dl = ", ".join(hm(d) for d in deps)
        return dict(family="train", domain="transport", topic=["train", "depart", "meeting", "catch", a.lower()[:4]],
                    key=f"{a}{b}{meet}{dur}{walk}{deps}", world=["Route", "Departure", "Meeting", "Traveller"],
                    request=(f"the latest train from {a} to {b} that gets them to a {hm(meet)} meeting: trains leave at {dl}, "
                             f"the ride takes {dur} minutes and the walk from the station takes {walk} minutes"),
                    ignored="the walk from the station", correct=time_value(hm(ok)),
                    # every other departure is a possible wrong answer; the reply's answer is the last departure it names
                    errors=[time_value(hm(x)) for x in dict.fromkeys([no_walk] + deps) if x != ok],
                    avoid=[], facts=f, must_mention=[x["v"] for x in f],
                    answer={"type": "choice"},
                    hidden=dict(request=(f"the latest train from {a} to {b} to be at a {hm(meet)} meeting: trains leave at {dl}, "
                                         f"the ride takes {dur} minutes (the walk is not mentioned yet)"),
                                hint=f"they also need {walk} minutes to walk from the station", hint_value=f[1]["v"],
                                error=time_value(hm(no_walk)), must_mention=[f[0]["v"], f[2]["v"]] + [x["v"] for x in f[3:]])
                    if no_walk != ok else None)

    # ---------------------------------------------------------------- 8. tiered electricity bill
    def w_energy(rng):
        utility = f"{rng.choice(PLACE)} Energy"
        a, b = rng.choice([0.18, 0.21, 0.24]), rng.choice([0.29, 0.32, 0.35])
        fee, u = rng.choice([6, 8.5, 11]), rng.choice([140, 185, 230, 310])
        ok = fee + a * 100 + b * (u - 100)
        f = [fact(utility, "price_first_100_kwh", money(a)), fact(utility, "price_above_100_kwh", money(b)),
             fact(utility, "monthly_fee", money(fee)), fact("household", "usage_kwh", num(u, "kWh"))]
        tariff = f"the first 100 kWh cost ${fmt(a)} each, every kWh above that ${fmt(b)}"
        return dict(family="energy", domain="household bills", topic=["kwh", "bill", "electric", "energy", "tariff"],
                    key=f"{utility}{a}{b}{fee}{u}", world=["Utility", "Tariff", "Household", "Meter"],
                    request=f"this month's electricity bill with {utility} for {u} kWh: {tariff}, plus a monthly fee of ${fmt(fee)}",
                    ignored="the monthly fee", correct=money(ok),
                    errors=[money(a * 100 + b * (u - 100)), money(fee + a * u), money(fee + b * u), money(fee + b * 100 + a * (u - 100))],
                    avoid=[a, b, fee, u], facts=f, must_mention=[x["v"] for x in f], answer={"type": "money"},
                    hidden=dict(request=f"this month's electricity bill with {utility} for {u} kWh: {tariff} (fee not mentioned yet)",
                                hint=f"there is also a fixed monthly fee of ${fmt(fee)}", hint_value=f[2]["v"],
                                error=money(a * 100 + b * (u - 100)), must_mention=[f[0]["v"], f[1]["v"], f[3]["v"]]))

    # ---------------------------------------------------------------- 9. painting a room
    def w_paint(rng):
        l, w, h = rng.choice([3.5, 4, 4.5, 5]), rng.choice([3, 3.2, 3.6, 4]), rng.choice([2.5, 2.6, 2.7])
        window = rng.choice([2.4, 3, 3.6])
        cover = rng.choice([10, 12])     # m2 per litre, two coats are not used
        can = rng.choice([2.5, 5])
        area = 2 * (l + w) * h - window
        litres = area / cover
        ok = math.ceil(litres / can)
        no_win = math.ceil((area + window) / cover / can)
        f = [fact("room", "length_m", num(l, "m")), fact("room", "width_m", num(w, "m")), fact("room", "height_m", num(h, "m")),
             fact("room", "window_area_m2", num(window, "m2")), fact("paint", "coverage_m2_per_litre", num(cover)),
             fact("paint", "can_litres", num(can, "litres"))]
        cand = sorted({ok, no_win, ok + 1, max(1, ok - 1), math.ceil(l * w / cover / can) or 1} - {ok})
        dims = f"a room {fmt(l)} m by {fmt(w)} m, {fmt(h)} m high"
        return dict(family="paint", domain="home and DIY", topic=["paint", "wall", "room", "can", "litre"],
                    key=f"{l}{w}{h}{window}{cover}{can}", world=["Room", "Wall", "Window", "PaintProduct"], value_word="can",
                    request=(f"how many {fmt(can)}-litre cans of paint they need for the walls of {dims}, minus a "
                             f"{fmt(window)} m2 window; one litre covers {cover} m2 (one coat)"),
                    ignored="the window area", correct=cans(ok), errors=[cans(c) for c in cand],
                    avoid=[], facts=f, must_mention=[x["v"] for x in f],
                    answer={"type": "near", "unit": r"\s*(?:cans?|tins?)\b"},
                    hidden=dict(request=(f"how many {fmt(can)}-litre cans of paint they need for the walls of {dims}; "
                                         f"one litre covers {cover} m2 (the window is not mentioned yet)"),
                                hint=f"there is a {fmt(window)} m2 window that won't be painted", hint_value=f[3]["v"],
                                error=cans(no_win), must_mention=[x["v"] for x in f if x is not f[3]])
                    if no_win != ok else None)

    worlds = [w_hotel, w_shipping, w_library, w_recipe, w_grade, w_approval, w_train, w_energy, w_paint]

    def wrap(fn):
        def build(rng):
            sc = fn(rng)
            if sc.get("hidden") is None:
                sc.pop("hidden", None)
            sc["facts_public"] = [{"s": x["s"], "p": x["p"], "o": x["o"]} for x in sc["facts"]]
            return sc
        build.__name__ = "fam_" + fn.__name__[2:]
        return build

    return [wrap(fn) for fn in worlds]
