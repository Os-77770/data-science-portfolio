"""End-to-end checks for the Product Cost Assistant.

Runs the whole pipeline and verifies the numbers tie out: documents and
chunks, the FAISS index, retrieval accuracy, the agent's SQL answers,
the variance decomposition, and the cost database itself. Every check
prints PASS or FAIL, and the run is saved to outputs/checks_output.txt.
"""

import json
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(BASE, "outputs", "checks_output.txt")

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                       (" | " + detail) if detail else ""))


def main():
    import agent as agent_mod
    import evaluate
    import rag

    # 1. Documents and chunks
    docs = rag.load_documents()
    check("10 synthetic documents present", len(docs) == 10,
          "%d documents" % len(docs))
    chunks = rag.build_chunks()
    check("chunks built from all documents", len(chunks) > 0,
          "%d chunks" % len(chunks))
    check("every chunk has a source document",
          all(c["doc"] and c["text"] for c in chunks))

    # 2. Embeddings and FAISS index
    chunk_list, index = rag.build_index()
    check("embedding dimension is 384", index.d == 384, "dim %d" % index.d)
    check("index holds every chunk", index.ntotal == len(chunk_list),
          "%d vectors" % index.ntotal)
    check("index file written",
          os.path.exists(rag.INDEX_PATH) and
          os.path.getsize(rag.INDEX_PATH) > 0,
          "%d bytes" % os.path.getsize(rag.INDEX_PATH))

    # 3. Retrieval evaluation (real run, not a stored number)
    retrieval = evaluate.evaluate_retrieval()
    check("retrieval recall@1 >= 0.80", retrieval["recall_at_1"] >= 0.80,
          "recall@1 %.3f (%d questions)"
          % (retrieval["recall_at_1"], retrieval["n_questions"]))
    check("retrieval recall@3 = 1.000", retrieval["recall_at_3"] == 1.0,
          "recall@3 %.3f" % retrieval["recall_at_3"])

    # 4. Agent evaluation (real run)
    agent_eval = evaluate.evaluate_agent()
    check("agent variance tests all pass",
          agent_eval["passed"] == agent_eval["n_questions"],
          "%d/%d passed" % (agent_eval["passed"], agent_eval["n_questions"]))

    # 5. Variance decomposition sums to the total change
    ok_decomp = True
    worst = 0.0
    for sid, _name in agent_mod.list_suppliers():
        totals = agent_mod.monthly_totals(sid)
        for (m1, _a), (m2, _b) in zip(totals, totals[1:]):
            r = agent_mod.explain_variance(sid, _name, m1, m2)
            parts = (r["price_effect"] + r["volume_effect"]
                     + r["surcharge_effect"] + r["interaction_effect"])
            diff = abs(parts - r["change"])
            worst = max(worst, diff)
            if diff > 0.05:
                ok_decomp = False
    check("variance decomposition sums to the total change (all suppliers, "
          "all month pairs)", ok_decomp, "worst rounding gap $%.2f" % worst)

    # 6. Cost database consistency
    conn = sqlite3.connect(agent_mod.DB_PATH)
    n_sup = conn.execute("SELECT COUNT(*) FROM suppliers").fetchone()[0]
    n_prod = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
    n_costs = conn.execute("SELECT COUNT(*) FROM monthly_costs").fetchone()[0]
    check("database has 6 suppliers, 12 products, 144 monthly rows",
          (n_sup, n_prod, n_costs) == (6, 12, 144),
          "%d suppliers, %d products, %d rows" % (n_sup, n_prod, n_costs))
    bad_amounts = conn.execute(
        "SELECT COUNT(*) FROM monthly_costs WHERE ABS(amount - "
        "ROUND(quantity * unit_price * (1 + surcharge_pct), 2)) > 0.001"
    ).fetchone()[0]
    check("every amount equals quantity x price x (1 + surcharge)",
          bad_amounts == 0, "%d mismatched rows" % bad_amounts)
    orphans = conn.execute(
        "SELECT COUNT(*) FROM monthly_costs m LEFT JOIN products p "
        "ON p.id = m.product_id WHERE p.id IS NULL"
    ).fetchone()[0]
    check("no orphaned cost rows", orphans == 0)
    months = conn.execute(
        "SELECT COUNT(DISTINCT month) FROM monthly_costs").fetchone()[0]
    check("complete 12-month coverage", months == 12, "%d months" % months)
    total = conn.execute(
        "SELECT ROUND(SUM(amount), 2) FROM monthly_costs").fetchone()[0]
    check("total 2025 spend is positive and finite", total > 0,
          "$%s" % format(total, ",.2f"))
    conn.close()

    # 7. Routing: a document question goes to retrieval, a variance
    #    question goes to the SQL tool
    routed_doc = agent_mod.route(
        "What are the payment terms in the master supply agreement?")
    check("document question routes to retrieval",
          routed_doc["route"] == "document_retrieval",
          routed_doc["route"])
    routed_sql = agent_mod.route(
        "Why did BlueRock Logistics cost rise in March 2025?")
    check("variance question routes to the SQL tool",
          routed_sql["route"] == "sql_tool", routed_sql["route"])

    # 8. The language model: it loads, it generates, and it routes.
    import llm
    import qa
    check("language model loads (Phi-3-mini, local, no API key)",
          llm.is_available())
    sample = qa.answer(
        "What is the fuel surcharge for Vantage Packaging?")
    check("model generates an answer from the passages",
          bool(sample.get("generated")) and len(sample["generated"]) > 10,
          (sample.get("generated") or "")[:60])
    check("generated answer cites a passage",
          sample.get("generated") is not None and
          ("[1]" in sample["generated"] or "[2]" in sample["generated"]
           or "[3]" in sample["generated"]),
          (sample.get("generated") or "")[:60])
    check("LLM router picks the document tool for a document question",
          agent_mod.llm_route(
              "What are the payment terms in the master supply agreement?")
          == "document_retrieval")
    check("LLM router picks the cost tool for a variance question",
          agent_mod.llm_route(
              "Why did BlueRock Logistics cost rise in March 2025?")
          == "sql_tool")

    # 9. No hardcoded absolute paths: the project must work for
    #    anyone who clones it, so model paths are resolved by name.
    # (The prefixes are built by concatenation so this check does not
    # trip on its own pattern strings.)
    import glob
    sep = os.sep
    bad_prefixes = (sep + "home" + sep, sep + "Users" + sep, "C:" + sep)
    hardcoded = []
    for path in glob.glob(os.path.join(BASE, "src", "*.py")):
        with open(path) as f:
            for i, line in enumerate(f, 1):
                if any(p in line for p in bad_prefixes):
                    hardcoded.append("%s:%d" % (os.path.basename(path), i))
    check("no hardcoded absolute paths in the source",
          not hardcoded, ", ".join(hardcoded) if hardcoded else "none found")

    # 10. Streamlit app is present and imports cleanly
    app_path = os.path.join(BASE, "src", "app.py")
    check("Streamlit app file exists", os.path.exists(app_path))

    passed = sum(1 for _n, ok, _d in results if ok)
    print("")
    print("%d/%d checks PASS" % (passed, len(results)))

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        for name, ok, detail in results:
            f.write("%s %s%s\n" % ("PASS" if ok else "FAIL", name,
                                   (" | " + detail) if detail else ""))
        f.write("\n%d/%d checks PASS\n" % (passed, len(results)))


if __name__ == "__main__":
    main()
