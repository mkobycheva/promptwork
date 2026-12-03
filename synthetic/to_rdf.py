"""Export generated / simulated dialogues to RDF (Turtle): one knowledge graph per run.

What goes into the graph
  - a small PROMPTWORK vocabulary (pw:Dialogue, pw:Turn, pw:Fact, pw:revealsFact, ...) that reuses
    schema.org (Conversation, Hotel, Person, TrainTrip, ...) and W3C PROV where they fit
  - every dialogue with its labels (family, follow-up type, user right/wrong, outcome, model)
  - every turn (role, index, labels, optionally the text)
  - every fact of the task's mini-world, twice:
      1. as a plain triple on the entity:   :hotel_harbor pw:price_per_night "$85"
      2. as a reified pw:Fact node, so a turn can point to it:   :d1_turn_1 pw:revealsFact :d1_fact_0
    so you can ask "which facts did the user give in which turn?" with SPARQL.

Usage (from the repo root):
  python3 synthetic/to_rdf.py data/synthetic/simulated_*.jsonl            # -> same name, .ttl
  python3 synthetic/to_rdf.py data/synthetic/*.jsonl --out data/synthetic/all.ttl
  python3 synthetic/to_rdf.py <file>.jsonl --no-text                      # leave the message text out
  python3 synthetic/to_rdf.py <file>.jsonl --query                        # also run example SPARQL (needs rdflib)

No dependencies. With `pip install rdflib` the file is also parsed back as a check, and --query works.
Open the .ttl in Protégé, GraphDB, or load it with rdflib.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PW = "https://promptwork.example/ontology#"
DATA = "https://promptwork.example/data/"
PREFIXES = {
    "pw": PW, "d": DATA, "schema": "https://schema.org/", "prov": "http://www.w3.org/ns/prov#",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#", "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "xsd": "http://www.w3.org/2001/XMLSchema#", "dcterms": "http://purl.org/dc/terms/",
}

# entity words -> class (schema.org where it exists, otherwise our own)
ENTITY_CLASSES = [
    (r"^hotel\b", "schema:Hotel"), (r"^booking$", "schema:LodgingReservation"), (r"\bpost$", "schema:Organization"),
    (r"^parcel$", "schema:ParcelDelivery"), (r"\blibrary$", "schema:Library"), (r"^loan$", "pw:Loan"),
    (r"^cook$|^student$|^traveller$", "schema:Person"), (r"\btrain$", "schema:TrainTrip"),
    (r"^meeting$", "schema:Event"), (r"\benergy$", "schema:Organization"), (r"^household$", "schema:Residence"),
    (r"^room$", "schema:Room"), (r"^paint$", "schema:Product"), (r"^expense$", "pw:Expense"), (r"^task$", "pw:Task"),
]
FAMILY_SUBJECT_CLASS = {"recipe": "schema:Recipe", "grade": "schema:Course", "approval": "schema:Organization"}

VOCAB = """
pw:Dialogue a rdfs:Class ; rdfs:subClassOf schema:Conversation ;
    rdfs:comment "One human-LLM chat (real or synthetic) in the PROMPTWORK dataset." .
pw:Turn a rdfs:Class ; rdfs:subClassOf schema:Message ; rdfs:comment "One message of a dialogue." .
pw:UserTurn a rdfs:Class ; rdfs:subClassOf pw:Turn .
pw:AssistantTurn a rdfs:Class ; rdfs:subClassOf pw:Turn .
pw:Fact a rdfs:Class ; rdfs:subClassOf rdf:Statement ;
    rdfs:comment "A fact of the task's invented mini-world (subject, property, value)." .
pw:Correction a rdfs:Class ; rdfs:comment "A user turn that corrects the assistant (or wrongly claims an error)." .
pw:Loan a rdfs:Class . pw:Expense a rdfs:Class . pw:Task a rdfs:Class . pw:Entity a rdfs:Class .
pw:hasTurn a rdf:Property ; rdfs:domain pw:Dialogue ; rdfs:range pw:Turn .
pw:hasFact a rdf:Property ; rdfs:domain pw:Dialogue ; rdfs:range pw:Fact .
pw:revealsFact a rdf:Property ; rdfs:domain pw:UserTurn ; rdfs:range pw:Fact ;
    rdfs:comment "The user states this fact in this turn for the first time." .
pw:followupType a rdf:Property ; rdfs:comment "explicit_feedback | added_context | repeated_request | continuation | none" .
pw:userIsRight a rdf:Property ; rdfs:range xsd:boolean .
pw:outcome a rdf:Property ; rdfs:comment "fixed | partly | no | unclear | already_correct" .
pw:correctAnswer a rdf:Property . pw:errorText a rdf:Property . pw:family a rdf:Property .
pw:generationMode a rdf:Property ; rdfs:comment "planned (generate.py) | simulated (simulate.py) | real" .
"""


def lit(value):
    """Turtle literal with the right datatype."""
    if isinstance(value, bool):
        return f'"{str(value).lower()}"^^xsd:boolean'
    if isinstance(value, int):
        return f'"{value}"^^xsd:integer'
    if isinstance(value, float):
        return f'"{value}"^^xsd:decimal'
    s = str(value)
    s = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    return f'"{s}"'


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).casefold()).strip("_") or "x"


def node(*parts):
    return "d:" + "_".join(slug(p) for p in parts)


def entity_class(subject, family, first_subject):
    s = subject.casefold()
    for rx, cls in ENTITY_CLASSES:
        if re.search(rx, s):
            return cls
    if subject == first_subject and family in FAMILY_SUBJECT_CLASS:
        return FAMILY_SUBJECT_CLASS[family]
    return "pw:Entity"


def dialogue_triples(r, keep_text):
    out = []
    m = r.get("meta") or {}
    dn = node(r["conversation_hash"])
    add = lambda s, p, o: out.append((s, p, o))
    add(dn, "a", "pw:Dialogue")
    add(dn, "dcterms:identifier", lit(r["conversation_hash"]))
    add(dn, "dcterms:language", lit(r.get("language", "")))
    add(dn, "pw:generationMode", lit(m.get("mode", "planned") if m.get("synthetic") else "real"))
    for key, prop in [("family", "pw:family"), ("followup_type", "pw:followupType"), ("outcome", "pw:outcome"),
                      ("correct_answer", "pw:correctAnswer"), ("error_text", "pw:errorText"),
                      ("scenario_id", "pw:scenario"), ("task", "schema:description"), ("first_answer", "pw:firstAnswer")]:
        if m.get(key) not in (None, ""):
            add(dn, prop, lit(m[key]))
    if isinstance(m.get("followup_valid"), bool):
        add(dn, "pw:userIsRight", lit(m["followup_valid"]))
    if m.get("generated_by"):
        add(dn, "prov:wasAttributedTo", lit(m["generated_by"]))
    if m.get("base"):
        add(dn, "prov:wasDerivedFrom", lit(f"{m['base'].get('source')}:{m['base'].get('id')}"))
    for cls in m.get("world") or []:
        add(dn, "pw:worldClass", lit(cls))

    # facts of the mini-world
    facts = m.get("facts") or []
    first_subject = facts[0]["s"] if facts else None
    typed = set()
    for k, f in enumerate(facts):
        fn = node(r["conversation_hash"], "fact", k)
        en = node(r["conversation_hash"], "entity", f["s"])
        prop = "pw:" + slug(f["p"])
        if en not in typed:
            add(en, "a", entity_class(f["s"], m.get("family"), first_subject))
            add(en, "rdfs:label", lit(f["s"]))
            typed.add(en)
        add(en, prop, lit(f["o"]))                       # the fact as a plain triple
        add(dn, "pw:hasFact", fn)                        # ... and as a node turns can point to
        add(fn, "a", "pw:Fact")
        add(fn, "rdf:subject", en)
        add(fn, "rdf:predicate", prop)
        add(fn, "rdf:object", lit(f["o"]))

    # turns
    for i, t in enumerate(r.get("turns", [])):
        tn = node(r["conversation_hash"], "turn", i + 1)
        lab = t.get("labels") or {}
        add(dn, "pw:hasTurn", tn)
        add(tn, "a", "pw:UserTurn" if t["role"] == "user" else "pw:AssistantTurn")
        add(tn, "pw:index", lit(i + 1))
        if keep_text:
            add(tn, "schema:text", lit(t.get("content", "")))
        if lab.get("followup_type"):
            add(tn, "pw:followupType", lit(lab["followup_type"]))
            if lab["followup_type"] != "continuation":
                add(tn, "a", "pw:Correction")
        if isinstance(lab.get("valid"), bool):
            add(tn, "pw:userIsRight", lit(lab["valid"]))
        if lab.get("outcome"):
            add(tn, "pw:outcome", lit(lab["outcome"]))
        for k in lab.get("new_facts") or []:
            add(tn, "pw:revealsFact", node(r["conversation_hash"], "fact", k))
        if i > 0:
            add(tn, "pw:previousTurn", node(r["conversation_hash"], "turn", i))
    return out


def to_turtle(records, keep_text):
    lines = [f"@prefix {p}: <{iri}> ." for p, iri in PREFIXES.items()]
    lines += ["", "# ---- PROMPTWORK vocabulary", VOCAB.strip(), ""]
    n_triples = 0
    for r in records:
        triples = dialogue_triples(r, keep_text)
        n_triples += len(triples)
        lines.append(f"# ---- {r['conversation_hash']}")
        subj = None
        for s, p, o in triples:
            if s != subj:
                if subj is not None:
                    lines[-1] += " ."
                lines.append(f"{s} {p} {o}")
                subj = s
            else:
                lines[-1] += " ;"
                lines.append(f"    {p} {o}")
        lines[-1] += " ."
        lines.append("")
    return "\n".join(lines) + "\n", n_triples


EXAMPLE_QUERIES = {
    "facts the user revealed per user turn": """
        SELECT ?dialogue ?index (COUNT(?fact) AS ?new_facts) WHERE {
          ?d pw:hasTurn ?t ; dcterms:identifier ?dialogue . ?t a pw:UserTurn ; pw:index ?index .
          OPTIONAL { ?t pw:revealsFact ?fact }
        } GROUP BY ?dialogue ?index ORDER BY ?dialogue ?index LIMIT 20""",
    "outcome of corrections, by follow-up type": """
        SELECT ?type ?outcome (COUNT(*) AS ?n) WHERE {
          ?d pw:followupType ?type ; pw:outcome ?outcome .
        } GROUP BY ?type ?outcome ORDER BY ?type ?outcome""",
    "facts the user never gave": """
        SELECT ?dialogue ?entity ?value WHERE {
          ?d pw:hasFact ?f ; dcterms:identifier ?dialogue . ?f rdf:subject ?e ; rdf:object ?value . ?e rdfs:label ?entity .
          FILTER NOT EXISTS { ?d pw:hasTurn ?t . ?t pw:revealsFact ?f }
        } LIMIT 20""",
}


def main():
    ap = argparse.ArgumentParser(description="Export dialogues (JSONL) to an RDF knowledge graph (Turtle).")
    ap.add_argument("files", nargs="+", help="JSONL files from generate.py / simulate.py (or the WildFeedback file)")
    ap.add_argument("--out", help="output .ttl (default: next to the first input, same name)")
    ap.add_argument("--no-text", action="store_true", help="do not include the message text")
    ap.add_argument("--query", action="store_true", help="run example SPARQL queries (needs: pip install rdflib)")
    args = ap.parse_args()

    records = []
    for p in args.files:
        with open(p, encoding="utf-8") as f:
            records += [json.loads(line) for line in f if line.strip()]
    if not records:
        sys.exit("No dialogues found.")
    ttl, n = to_turtle(records, keep_text=not args.no_text)
    out = Path(args.out) if args.out else Path(args.files[0]).with_suffix(".ttl")
    out.write_text(ttl, encoding="utf-8")
    n_facts = sum(len((r.get("meta") or {}).get("facts") or []) for r in records)
    print(f"{len(records)} dialogues, {n_facts} facts, {n} triples (+ vocabulary) -> {out}")

    try:
        import rdflib
    except ImportError:
        if args.query:
            print("--query needs rdflib:  pip install rdflib")
        return
    g = rdflib.Graph()
    g.parse(out, format="turtle")
    print(f"rdflib check: parsed OK, {len(g)} triples")
    if args.query:
        for title, q in EXAMPLE_QUERIES.items():
            print(f"\n## {title}")
            for row in g.query(q, initNs={k: rdflib.Namespace(v) for k, v in PREFIXES.items()}):
                print("  " + " | ".join(str(x) for x in row))


if __name__ == "__main__":
    main()
