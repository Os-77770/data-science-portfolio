"""Evaluate the retrieval, the generation, the routing, and the
variance agent on fixed test sets.

Retrieval: 15 questions, each with the document that holds the answer.
A question scores a hit at k if the expected document is the top-1 (k=1)
or anywhere in the top-3 (k=3) retrieved chunks.

Generation: for the same 15 questions, the language model writes an
answer from the top 3 passages. A grounded answer is one whose every
factual claim is supported by the passages it cites; the model itself
judges this, and the generated answers are saved so they can be
hand-checked too.

Routing: 12 questions with a known correct tool (4 variance questions
that belong to the cost database, 8 document questions). The language
model router is compared against the keyword rule on the same set.

Agent: 4 variance questions. Each must route to the SQL tool, compare
the right months, get the direction of the change right, and name the
right cause.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent as agent_mod
import qa
import rag

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(BASE, "outputs", "evaluation.json")

RETRIEVAL_TESTS = [
    ("What is the fuel surcharge for Vantage Packaging and when does it start?",
     "02_rate_sheet_vantage_packaging.txt"),
    ("What is the steel coil unit price from June 2025?",
     "01_master_supply_agreement_copperline.txt"),
    ("Why did NorthPeak Polymers order volume fall in April 2025?",
     "03_cost_memo_northpeak_volume.txt"),
    ("What is the per-shipment freight rate from March 2025?",
     "04_logistics_rate_notice_bluerock.txt"),
    ("Does Summit Chemicals have any price increases in 2025?",
     "05_price_list_summit_chemicals.txt"),
    ("When does the Ironwood paper price increase take effect?",
     "06_supplier_agreement_ironwood.txt"),
    ("What is the threshold for flagging a cost variance for review?",
     "07_procurement_policy_variance_review.txt"),
    ("What was the largest driver of higher spend in Q2 2025?",
     "08_cost_memo_q2_2025_review.txt"),
    ("Which suppliers currently apply a fuel surcharge?",
     "09_surcharge_schedule_general.txt"),
    ("What are the payment terms in the master supply agreement?",
     "10_master_supply_agreement_general_terms.txt"),
    ("What is the audit right in the Copperline agreement?",
     "01_master_supply_agreement_copperline.txt"),
    ("How much is the handling fee for rush orders?",
     "09_surcharge_schedule_general.txt"),
    ("What is the minimum order quantity for Copperline steel?",
     "01_master_supply_agreement_copperline.txt"),
    ("What is the delivery fee for Vantage orders under $500?",
     "02_rate_sheet_vantage_packaging.txt"),
    ("How much notice is required to terminate a master supply agreement "
     "for convenience?",
     "10_master_supply_agreement_general_terms.txt"),
]

AGENT_TESTS = [
    {"question": "Why did Copperline Metals cost increase in June 2025?",
     "months": ("2025-05", "2025-06"), "direction": "up",
     "event_keyword": "steel index"},
    {"question": "Why did NorthPeak Polymers cost fall in April 2025?",
     "months": ("2025-03", "2025-04"), "direction": "down",
     "event_keyword": "production schedule"},
    {"question": "Why did BlueRock Logistics cost rise in March 2025?",
     "months": ("2025-02", "2025-03"), "direction": "up",
     "event_keyword": "USD 410 to USD 455"},
    {"question": "Why did Vantage Packaging cost change in September 2025?",
     "months": ("2025-08", "2025-09"), "direction": "any",
     "event_keyword": "fuel surcharge"},
]


def evaluate_retrieval():
    detail = []
    hits1 = 0
    hits3 = 0
    reciprocal_sum = 0.0
    for question, expected_doc in RETRIEVAL_TESTS:
        results = rag.retrieve(question, k=3)
        docs = [c["doc"] for _s, c in results]
        rank = docs.index(expected_doc) + 1 if expected_doc in docs else None
        if rank == 1:
            hits1 += 1
        if rank is not None:
            hits3 += 1
            reciprocal_sum += 1.0 / rank
        detail.append({
            "question": question,
            "expected_doc": expected_doc,
            "retrieved_docs": docs,
            "rank": rank,
        })
    n = len(RETRIEVAL_TESTS)
    return {
        "n_questions": n,
        "recall_at_1": round(hits1 / n, 3),
        "recall_at_3": round(hits3 / n, 3),
        "mrr": round(reciprocal_sum / n, 3),
        "detail": detail,
    }


def evaluate_agent():
    detail = []
    passed = 0
    for test in AGENT_TESTS:
        out = agent_mod.route(test["question"])
        result = out.get("result", {})
        ok_route = out["route"] == "sql_tool"
        ok_months = (result.get("month_a"), result.get("month_b")) == test["months"]
        change = result.get("change", 0)
        if test["direction"] == "up":
            ok_dir = change > 0
        elif test["direction"] == "down":
            ok_dir = change < 0
        else:
            ok_dir = True
        events_text = " ".join(e["description"] for e in result.get("events", []))
        ok_event = test["event_keyword"].lower() in events_text.lower()
        ok = ok_route and ok_months and ok_dir and ok_event
        passed += 1 if ok else 0
        detail.append({
            "question": test["question"],
            "route": out["route"],
            "months": (result.get("month_a"), result.get("month_b")),
            "change": change,
            "event_found": ok_event,
            "passed": ok,
        })
    return {"n_questions": len(AGENT_TESTS), "passed": passed,
            "detail": detail}


GENERATION_JUDGE_SYSTEM = (
    "You check whether an answer is supported by the given passages. "
    "Reply with exactly one word: YES if every factual claim in the "
    "answer is stated in or directly follows from the passages, NO "
    "otherwise.")


def evaluate_generation():
    """Generate an answer for each retrieval test question and check
    whether it is grounded in the passages it cites. The language
    model judges each answer; the generated text is saved in the
    report so the verdicts can be hand-checked."""
    import llm
    detail = []
    grounded = 0
    for question, _expected_doc in RETRIEVAL_TESTS:
        result = qa.answer(question, k=3)
        generated = result.get("generated")
        if not generated:
            detail.append({"question": question, "generated": None,
                           "judge": "no model", "grounded": False})
            continue
        passages_text = "\n".join(
            "[%d] %s\n%s" % (i + 1, p["source"], p["text"])
            for i, p in enumerate(result["passages"]))
        judge_prompt = ("Passages:\n%s\n\nQuestion: %s\n\nAnswer: %s\n\n"
                        "Is every factual claim in the answer supported "
                        "by the passages? Reply YES or NO."
                        % (passages_text, question, generated))
        verdict = llm.chat(GENERATION_JUDGE_SYSTEM, judge_prompt,
                           max_new_tokens=16).strip().upper()
        ok = verdict.startswith("YES")
        grounded += 1 if ok else 0
        detail.append({"question": question, "generated": generated,
                       "judge": verdict, "grounded": ok})
    n = len(RETRIEVAL_TESTS)
    return {"n_questions": n, "grounded": grounded,
            "grounded_fraction": round(grounded / n, 3) if n else 0,
            "detail": detail}


ROUTING_TESTS = [
    ("Why did Copperline Metals cost increase in June 2025?", "sql_tool"),
    ("Why did NorthPeak Polymers cost fall in April 2025?", "sql_tool"),
    ("Why did BlueRock Logistics cost rise in March 2025?", "sql_tool"),
    ("Why did Vantage Packaging cost change in September 2025?", "sql_tool"),
    ("What is the fuel surcharge for Vantage Packaging and when does it start?",
     "document_retrieval"),
    ("What is the steel coil unit price from June 2025?",
     "document_retrieval"),
    ("What is the per-shipment freight rate from March 2025?",
     "document_retrieval"),
    ("Does Summit Chemicals have any price increases in 2025?",
     "document_retrieval"),
    ("What is the threshold for flagging a cost variance for review?",
     "document_retrieval"),
    ("What are the payment terms in the master supply agreement?",
     "document_retrieval"),
    ("What is the audit right in the Copperline agreement?",
     "document_retrieval"),
    ("How much is the handling fee for rush orders?",
     "document_retrieval"),
]


def evaluate_routing():
    """Compare the language-model router against the keyword rule on
    the routing test set."""
    return agent_mod.compare_routing(ROUTING_TESTS)


def main():
    retrieval = evaluate_retrieval()
    agent = evaluate_agent()
    generation = evaluate_generation()
    routing = evaluate_routing()
    report = {"retrieval": retrieval, "agent": agent,
              "generation": generation, "routing": routing}
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print("Retrieval: recall@1 %.3f, recall@3 %.3f, MRR %.3f (%d questions)"
          % (retrieval["recall_at_1"], retrieval["recall_at_3"],
             retrieval["mrr"], retrieval["n_questions"]))
    for d in retrieval["detail"]:
        if d["rank"] is None:
            print("  MISS: %s" % d["question"][:70])
    print("Agent: %d/%d passed" % (agent["passed"], agent["n_questions"]))
    for d in agent["detail"]:
        if not d["passed"]:
            print("  FAIL: %s" % d["question"][:70])
    print("Generation: %d/%d answers grounded in the cited passages"
          % (generation["grounded"], generation["n_questions"]))
    for d in generation["detail"]:
        if not d["grounded"]:
            print("  NOT GROUNDED: %s (judge: %s)"
                  % (d["question"][:70], d["judge"]))
    print("Routing: LLM %.3f (%d/%d) vs keyword rule %.3f (%d/%d)"
          % (routing["llm_accuracy"], routing["llm_correct"],
             routing["n_questions"], routing["rule_accuracy"],
             routing["rule_correct"], routing["n_questions"]))
    for d in routing["detail"]:
        if not d["llm_correct"]:
            print("  LLM MISROUTE: %s (chose %s, expected %s)"
                  % (d["question"][:70], d["llm_route"], d["expected"]))


if __name__ == "__main__":
    main()
