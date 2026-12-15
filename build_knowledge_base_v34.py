#!/usr/bin/env python3
"""
EV-IDS-Agent V34 -- build the RAG knowledge store.

The agent's retrieval step (Step 5) queries a ChromaDB collection named
'ev_security_knowledge' under ev_ids_workspace_v6/knowledge_base/ with the
all-MiniLM-L6-v2 embedder. When that store does not exist the agent silently
uses a fixed fallback text, so Scenarios A and B then test a constant
paragraph, not retrieval. This script builds the store the agent expects.
Nothing in the agent changes.

Content policy (same as the V22/V23 fallback text): concepts only. The notes
describe attack mechanisms, normal variation and how to weigh evidence. They
contain no numeric delivery-ratio thresholds and nothing derived from the
dataset's labels, so retrieval cannot leak the answer.

    python build_knowledge_base_v34.py                 build (refuses to overwrite)
    python build_knowledge_base_v34.py --rebuild       delete and rebuild
    python build_knowledge_base_v34.py --docs mydocs   also add your own .txt/.md files
    python build_knowledge_base_v34.py --check         show what the agent will retrieve

The agent sends one of three queries, chosen in Step 5 by the delivery ratio
('energy theft', 'phantom charging', 'normal charging'), and takes the top 2
documents. --check prints exactly those three retrievals; they are also saved
in knowledge_base_manifest.json for the paper.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime

VERSION = "V34 knowledge base builder 2026-12-15"
COLLECTION = "ev_security_knowledge"
EMBEDDER = "all-MiniLM-L6-v2"
AGENT_QUERIES = ["energy theft", "phantom charging", "normal charging"]   # Step 5
AGENT_TOP_K = 2

# Background reading for each note. These are the standards and the dataset
# paper the notes paraphrase in general terms; no text is quoted from them.
REFS = {
    'OCPP': "Open Charge Alliance, Open Charge Point Protocol (OCPP) 1.6 and 2.0.1",
    'ISO15118': "ISO 15118-2: Road vehicles, vehicle-to-grid communication interface",
    'IEC61851': "IEC 61851-1: Electric vehicle conductive charging system",
    'NISTIR7628': "NIST IR 7628 Rev. 1: Guidelines for smart grid cybersecurity",
    'ACN': "Lee, Li and Low, ACN-Data: analysis and applications of an open EV charging dataset, ACM e-Energy 2019",
}

NOTES = [
    ("energy_theft_mechanism", "energy theft", ['OCPP', 'NISTIR7628'],
     "Energy theft at an EV charging station means a session receives more energy than it "
     "was authorised or billed for. Typical mechanisms are tampered charger firmware, a "
     "manipulated or bypassed energy meter, altered meter values reported to the back end, "
     "and authorisation fraud that lets a session continue past its approved amount. The "
     "station then delivers substantially more energy than the user requested while the "
     "billing record shows less."),
    ("energy_theft_indicators", "energy theft", ['OCPP'],
     "Indicators of energy theft in session records: the delivered energy clearly exceeds "
     "the requested energy, by more than normal estimation error can explain; the delivered "
     "energy is high for the time the vehicle was connected; and the excess is not explained "
     "by the user updating the request during the session. A single over-delivery is weak "
     "evidence on its own; it becomes strong when the excess is large and the duration and "
     "power make it physically plausible that the station kept delivering."),
    ("energy_theft_billing", "energy theft", ['OCPP', 'NISTIR7628'],
     "Billing-side energy theft alters the transaction rather than the hardware: start and "
     "stop meter readings, meter values sent during the session, or the identifier that "
     "authorises payment. Signed meter values, introduced as an option in OCPP 2.0.1, let "
     "the back end detect meter readings changed in transit. Without them, the comparison "
     "between requested energy, delivered energy and connection time is the main evidence."),
    ("phantom_charging_mechanism", "phantom charging", ['OCPP', 'NISTIR7628'],
     "Phantom charging means a session is registered and billed but little or no energy "
     "actually reaches the vehicle. It arises from spoofed or replayed transaction messages, "
     "a compromised charge point that reports sessions it never served, or fraud that bills "
     "a user for energy that was not delivered. The record shows a normal request and a "
     "connection time, but the delivered energy is far below what was requested."),
    ("phantom_charging_indicators", "phantom charging", ['OCPP'],
     "Indicators of phantom charging: the delivered energy is far below the request although "
     "the vehicle was connected long enough to receive much more; the pattern repeats for "
     "the same station or user; and the shortfall is not explained by an early departure. "
     "A low delivery with a very short connection is usually an early departure, which is "
     "normal behaviour, not an attack."),
    ("session_manipulation", "session manipulation", ['OCPP', 'ISO15118'],
     "Session manipulation tampers with the session record itself: connection or "
     "disconnection timestamps, the requested amount, or the link between a session and its "
     "user. Signs are timestamps that are inconsistent with each other, a duration that "
     "cannot carry the delivered energy at any realistic charging power, or a request that "
     "changes in a way the user interface does not allow."),
    ("communication_attacks", "session manipulation", ['ISO15118', 'IEC61851'],
     "Communication between vehicle and charger (ISO 15118 over power-line communication, or "
     "the basic IEC 61851 control pilot) can be targeted by man-in-the-middle, spoofed "
     "charging parameters or replayed messages. These attacks change how much energy is "
     "requested, authorised or reported, so in session data they appear as mismatches "
     "between requested and delivered energy or as implausible durations."),
    ("normal_charging_variation", "normal charging", ['ACN'],
     "Normal charging sessions rarely deliver exactly the requested energy. The requested "
     "amount is the user's own estimate, entered before charging, of how much energy they "
     "need. The battery management system slows charging as the battery fills, so a session "
     "can end below the request. Small differences in either direction come from estimation "
     "error, grid fluctuation and connector timing and are not evidence of an attack."),
    ("normal_early_departure", "normal charging", ['ACN'],
     "At workplace and campus sites such as those in the ACN dataset, users often leave "
     "before their requested energy is delivered, or stay connected long after charging "
     "has finished. Both are normal. A delivery below the request with a short connection "
     "time, and a long connection with modest delivery, are common legitimate patterns."),
    ("normal_physical_limits", "normal charging", ['IEC61851'],
     "Delivered energy is bounded by the charger's maximum power multiplied by the time "
     "energy was actually flowing. A legitimate session cannot deliver more than this bound. "
     "When the delivered energy is consistent with the connection time and a realistic "
     "charging power, and close to the request, the session is most likely normal."),
    ("evidence_weighing", "normal charging", ['NISTIR7628'],
     "When judging a session, weigh all evidence together: the relation between requested "
     "and delivered energy, the connection time, the classifier votes, the feature "
     "attributions and similar past cases. Do not decide on a single feature. A session "
     "close to the boundary between normal variation and an attack pattern needs agreement "
     "from several sources before it is called an attack."),
    ("false_alarm_cost", "normal charging", ['NISTIR7628'],
     "False alarms have an operational cost. Each alert must be reviewed by an operator, and "
     "a high false-alarm rate leads to alert fatigue, in which real attacks are dismissed. "
     "A detector for charging infrastructure should therefore keep false alarms low on "
     "ordinary sessions while still detecting large, physically consistent deviations."),
    ("ml_votes_interpretation", "evidence", [],
     "Machine-learning classifiers trained on raw session features can disagree, and simple "
     "or weak classifiers may predict one class for every session. Their votes are evidence, "
     "not a verdict. A unanimous vote that contradicts the physical evidence should be "
     "questioned; a split vote means the classifiers are uncertain about this session."),
    ("xai_interpretation", "evidence", [],
     "SHAP and LIME attributions explain why a classifier voted as it did: which features "
     "pushed its output toward attack or toward normal. They describe the model, not the "
     "ground truth. An attribution from a classifier that always predicts the same class "
     "says little about the session. Agreement between SHAP and LIME on the most influential "
     "feature makes an explanation more trustworthy."),
    ("memory_interpretation", "evidence", [],
     "Similar past cases retrieved from memory show how comparable sessions were judged. "
     "They are precedents, not rules: check that a past case really resembles the current "
     "session in requested energy, delivered energy and duration before relying on it."),
]


def load_user_docs(folder, chunk=900, overlap=150):
    """Plain .txt/.md files, split into overlapping chunks."""
    out = []
    for p in sorted(glob.glob(os.path.join(folder, '**', '*'), recursive=True)):
        if not p.lower().endswith(('.txt', '.md')) or not os.path.isfile(p):
            continue
        with open(p, encoding='utf-8', errors='ignore') as f:
            text = " ".join(f.read().split())
        base = os.path.splitext(os.path.basename(p))[0]
        i, k = 0, 0
        while i < len(text):
            out.append((f"user_{base}_{k}", "user document", [], text[i:i + chunk],
                        os.path.relpath(p, folder)))
            i += chunk - overlap
            k += 1
    return out


def sentence_embedder():
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(EMBEDDER)
    return lambda texts: m.encode(list(texts)).tolist()


def build(kb_path, rebuild=False, docs=None, embed=None, quiet=False):
    try:
        import chromadb
    except ImportError:
        print("chromadb is not installed:  pip install chromadb")
        return None
    embed = embed or sentence_embedder()
    if os.path.exists(kb_path) and rebuild:
        shutil.rmtree(kb_path)
    client = chromadb.PersistentClient(path=kb_path)
    existing = [c if isinstance(c, str) else c.name for c in client.list_collections()]
    if COLLECTION in existing:
        n = client.get_collection(COLLECTION).count()
        print(f"The store already exists ({n} documents) at {kb_path}. "
              f"Use --rebuild to replace it, or --check to inspect it.")
        return client.get_collection(COLLECTION)
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    entries = [(i, t, r, txt, f"EV-IDS-Agent domain note: {i}") for i, t, r, txt in NOTES]
    if docs:
        entries += load_user_docs(docs)
    ids = [e[0] for e in entries]
    texts = [e[3] for e in entries]
    metas = [{'source': e[4], 'topic': e[1],
              'background': "; ".join(REFS[k] for k in e[2]) or 'framework design'}
             for e in entries]
    col.add(ids=ids, documents=texts, embeddings=embed(texts), metadatas=metas)
    if not quiet:
        print(f"Built '{COLLECTION}' with {len(ids)} documents at {os.path.abspath(kb_path)}")
    return col


def check(col, embed, k=AGENT_TOP_K):
    """Replay the agent's Step 5 queries exactly."""
    out = {}
    for q in AGENT_QUERIES:
        r = col.query(query_embeddings=embed([q]), n_results=k)
        out[q] = [{'rank': i + 1, 'id': r['ids'][0][i], 'source': r['metadatas'][0][i].get('source'),
                   'chars': len(r['documents'][0][i])} for i in range(len(r['ids'][0]))]
    return out


def manifest(kb_path, col, retrieval):
    got = col.get()
    docs = [{'id': i, 'topic': m.get('topic'), 'source': m.get('source'),
             'background': m.get('background'),
             'sha256': hashlib.sha256(d.encode()).hexdigest()[:16], 'words': len(d.split())}
            for i, d, m in zip(got['ids'], got['documents'], got['metadatas'])]
    fp = hashlib.sha256("".join(sorted(x['sha256'] for x in docs)).encode()).hexdigest()[:12]
    M = {'version': VERSION, 'built': datetime.now().isoformat(timespec='seconds'),
         'collection': COLLECTION, 'embedder': EMBEDDER, 'distance': 'cosine',
         'documents': len(docs), 'fingerprint': fp, 'agent_queries': AGENT_QUERIES,
         'agent_top_k': AGENT_TOP_K, 'agent_retrieval': retrieval, 'docs': docs,
         'background_references': REFS}
    path = os.path.join(kb_path, 'knowledge_base_manifest.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(M, f, indent=2)
    return M, path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the RAG knowledge store the agent expects.")
    ap.add_argument('--workspace', default='./ev_ids_workspace_v6')
    ap.add_argument('--rebuild', action='store_true', help='delete and rebuild the store')
    ap.add_argument('--docs', help='folder of extra .txt/.md documents to add')
    ap.add_argument('--check', action='store_true', help='only inspect an existing store')
    a = ap.parse_args(argv)
    print(VERSION)
    kb = os.path.join(a.workspace, 'knowledge_base')
    try:
        embed = sentence_embedder()
    except Exception as e:
        print(f"sentence-transformers / {EMBEDDER} unavailable ({e}).\n"
              f"  pip install sentence-transformers")
        return 1
    if a.check:
        import chromadb
        if not os.path.exists(kb):
            print(f"No store at {kb}. Build it first.")
            return 1
        col = chromadb.PersistentClient(path=kb).get_collection(COLLECTION)
    else:
        col = build(kb, a.rebuild, a.docs, embed)
        if col is None:
            return 1
    ret = check(col, embed)
    M, path = manifest(kb, col, ret)
    print(f"\n{M['documents']} documents, fingerprint {M['fingerprint']}")
    print("What the agent retrieves in Step 5 (top 2 per query):")
    for q, hits in ret.items():
        print(f"  '{q}': " + ", ".join(h['id'] for h in hits))
    print(f"Manifest: {path}")
    print("\nNext: run Scenario A again (the existing Scenario A run used the fallback "
          "text), then B, C and D with the same seed, sample size and design.")
    return 0


if __name__ == '__main__':
    sys.exit(main())
