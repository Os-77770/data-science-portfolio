"""The cost-variance agent.

It has two tools: search_documents (retrieval over the supplier
documents) and query_cost_db (a SQL query against the synthetic cost
database). A local language model reads the question and chooses which
tool to call; if the model is unavailable or its choice cannot be read,
a keyword rule decides instead. For a variance question the agent
pulls the monthly totals for the supplier, breaks the change into
price, volume, and surcharge effects, and explains it in plain words,
naming the contract clause or event behind it.
"""

import os
import re
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE, "data", "db", "costs.db")

MONTH_NAMES = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5,
    "june": 6, "july": 7, "august": 8, "september": 9, "october": 10,
    "november": 11, "december": 12,
}
MONTH_LABELS = {v: k.capitalize() for k, v in MONTH_NAMES.items()}

VARIANCE_WORDS = ("why", "variance", "change", "increas", "decreas", "rose",
                  "fell", "drop", "went up", "went down", "compar", "versus",
                  "vs", "difference", "explain")
COST_WORDS = ("cost", "spend", "spent", "price", "charge", "total")


def list_suppliers():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT id, name FROM suppliers ORDER BY id").fetchall()
    conn.close()
    return rows


def find_supplier(question):
    """Match a supplier name in the question. Returns (id, name) or None."""
    q = question.lower()
    for sid, name in list_suppliers():
        if name.lower() in q:
            return sid, name
        short = name.split()[0].lower()
        if short in q:
            return sid, name
    return None


def find_months(question):
    """Find month references like 'June 2025' or '2025-06' in the question.
    Returns a list of YYYY-MM strings in order of appearance."""
    months = []
    for m in re.finditer(
            r"(january|february|march|april|may|june|july|august|september|"
            r"october|november|december)\s+(202\d)", question, re.I):
        months.append("%s-%02d" % (m.group(2), MONTH_NAMES[m.group(1).lower()]))
    for m in re.finditer(r"(202\d)-(0[1-9]|1[0-2])", question):
        months.append(m.group(0))
    seen = []
    for m in months:
        if m not in seen:
            seen.append(m)
    return seen


def is_variance_question(question):
    q = question.lower()
    has_variance = any(w in q for w in VARIANCE_WORDS)
    has_cost = any(w in q for w in COST_WORDS)
    has_month = bool(find_months(question))
    return (has_variance and has_cost) or (has_cost and has_month)


# The two tools the agent can call. The language model reads the
# question and picks one; the keyword rule below is only a fallback.
TOOLS = {
    "search_documents": (
        "Search the supplier documents. Use it for questions about what "
        "a document, contract, rate sheet, or policy says."),
    "query_cost_db": (
        "Query the cost database. Use it for questions about cost "
        "numbers over time, such as why a supplier's cost changed "
        "between two months."),
}

ROUTER_SYSTEM = (
    "You are a router for a product cost assistant. You have two tools:\n"
    "- search_documents: search the supplier documents. Use it for "
    "questions asking for a value, rate, price, fee, term, or clause "
    "that is stated in a document — even if the question mentions a "
    "month or a date.\n"
    "- query_cost_db: query the cost database. Use it ONLY for questions "
    "asking WHY a named supplier's cost changed, or comparing a named "
    "supplier's cost between two months. A question that only asks for "
    "a price or rate from a document is not a cost-change question.\n"
    "Reply with exactly one JSON object and nothing else, for example "
    "{\"tool\": \"search_documents\"} or {\"tool\": \"query_cost_db\"}.")


def llm_route(question):
    """Ask the language model which tool to call for this question.
    Returns "sql_tool" or "document_retrieval", or None if the model
    is unavailable or its reply cannot be read."""
    try:
        import json
        import llm
        if not llm.is_available():
            return None
        reply = llm.chat(ROUTER_SYSTEM, question, max_new_tokens=64)
        start = reply.find("{")
        end = reply.find("}", start)
        if start < 0 or end < 0:
            return None
        choice = json.loads(reply[start:end + 1]).get("tool")
        if choice == "query_cost_db":
            return "sql_tool"
        if choice == "search_documents":
            return "document_retrieval"
        return None
    except Exception:
        return None


def rule_route(question):
    """The keyword fallback router. Returns "sql_tool" or
    "document_retrieval"."""
    supplier = find_supplier(question)
    if supplier and is_variance_question(question):
        return "sql_tool"
    return "document_retrieval"


def compare_routing(cases):
    """Compare the LLM router against the keyword rule on a list of
    (question, expected_route) pairs. Returns accuracies for both."""
    llm_correct = 0
    rule_correct = 0
    detail = []
    for question, expected in cases:
        llm_choice = llm_route(question)
        rule_choice = rule_route(question)
        # An unavailable LLM router counts as wrong, not as a pass.
        llm_ok = llm_choice == expected
        rule_ok = rule_choice == expected
        llm_correct += 1 if llm_ok else 0
        rule_correct += 1 if rule_ok else 0
        detail.append({
            "question": question,
            "expected": expected,
            "llm_route": llm_choice,
            "rule_route": rule_choice,
            "llm_correct": llm_ok,
            "rule_correct": rule_ok,
        })
    n = len(cases)
    return {
        "n_questions": n,
        "llm_accuracy": round(llm_correct / n, 3) if n else 0,
        "rule_accuracy": round(rule_correct / n, 3) if n else 0,
        "llm_correct": llm_correct,
        "rule_correct": rule_correct,
        "detail": detail,
    }


def monthly_totals(supplier_id):
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT month, SUM(amount) FROM monthly_costs "
        "WHERE supplier_id = ? GROUP BY month ORDER BY month",
        (supplier_id,)).fetchall()
    conn.close()
    return [(m, round(a, 2)) for m, a in rows]


def monthly_lines(supplier_id, month):
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT p.name, m.quantity, m.unit_price, m.surcharge_pct, m.amount "
        "FROM monthly_costs m JOIN products p ON p.id = m.product_id "
        "WHERE m.supplier_id = ? AND m.month = ?",
        (supplier_id, month)).fetchall()
    conn.close()
    return rows


def cost_events(supplier_id, month_a, month_b):
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT event_date, description FROM cost_events "
        "WHERE supplier_id = ? AND event_date > ? AND event_date <= ? "
        "ORDER BY event_date",
        (supplier_id, month_a + "-01", month_b + "-28")).fetchall()
    conn.close()
    return rows


def explain_variance(supplier_id, supplier_name, month_a, month_b):
    """Compare two months for one supplier and explain the change,
    broken into price, volume, and surcharge effects."""
    lines_a = {r[0]: r for r in monthly_lines(supplier_id, month_a)}
    lines_b = {r[0]: r for r in monthly_lines(supplier_id, month_b)}
    total_a = round(sum(r[4] for r in lines_a.values()), 2)
    total_b = round(sum(r[4] for r in lines_b.values()), 2)
    change = round(total_b - total_a, 2)
    pct = round(100 * change / total_a, 1) if total_a else 0.0

    price_effect = 0.0
    volume_effect = 0.0
    surcharge_effect = 0.0
    interaction_effect = 0.0
    detail = []
    for name in sorted(set(lines_a) | set(lines_b)):
        qa, pa, sa, aa = lines_a.get(name, (name, 0.0, 0.0, 0.0, 0.0))[1:5]
        qb, pb, sb, ab = lines_b.get(name, (name, 0.0, 0.0, 0.0, 0.0))[1:5]
        pe = round((pb - pa) * qa * (1 + sa), 2)
        ve = round((qb - qa) * pa * (1 + sa), 2)
        se = round(qb * pb * (sb - sa), 2)
        ie = round((pb - pa) * (qb - qa) * (1 + sa), 2)
        price_effect += pe
        volume_effect += ve
        surcharge_effect += se
        interaction_effect += ie
        if abs(ab - aa) >= 0.01:
            detail.append(
                "%s: $%.2f -> $%.2f (qty %.2f -> %.2f, unit $%.2f -> $%.2f)"
                % (name, aa, ab, qa, qb, pa, pb))

    events = cost_events(supplier_id, month_a, month_b)
    return {
        "supplier": supplier_name,
        "month_a": month_a,
        "month_b": month_b,
        "total_a": total_a,
        "total_b": total_b,
        "change": change,
        "pct": pct,
        "price_effect": round(price_effect, 2),
        "volume_effect": round(volume_effect, 2),
        "surcharge_effect": round(surcharge_effect, 2),
        "interaction_effect": round(interaction_effect, 2),
        "detail": detail,
        "events": [{"date": d, "description": desc} for d, desc in events],
    }


def format_explanation(result):
    a = result["month_a"]
    b = result["month_b"]
    la = "%s %s" % (MONTH_LABELS[int(a[5:7])], a[:4])
    lb = "%s %s" % (MONTH_LABELS[int(b[5:7])], b[:4])
    direction = "rose" if result["change"] >= 0 else "fell"
    lines = [
        "%s: total cost %s from $%.2f in %s to $%.2f in %s "
        "(change $%.2f, %+.1f%%)." % (
            result["supplier"], direction, result["total_a"], la,
            result["total_b"], lb, result["change"], result["pct"]),
        "",
        "Breakdown of the change:",
        "  Price effect:     $%+.2f" % result["price_effect"],
        "  Volume effect:    $%+.2f" % result["volume_effect"],
        "  Surcharge effect: $%+.2f" % result["surcharge_effect"],
        "  Interaction:      $%+.2f" % result["interaction_effect"],
        "",
    ]
    if result["detail"]:
        lines.append("Line detail:")
        for d in result["detail"]:
            lines.append("  - " + d)
        lines.append("")
    if result["events"]:
        lines.append("What caused it (from the supplier documents):")
        for e in result["events"]:
            lines.append("  - %s: %s" % (e["date"], e["description"]))
    else:
        lines.append(
            "No contract event is recorded between these months, so the "
            "change is from ordinary quantity or price movement.")
    return "\n".join(lines)


def route(question):
    """Decide the tool and run it. The language model chooses the tool;
    the keyword rule is the fallback. Returns a dict describing the
    route and the result."""
    supplier = find_supplier(question)
    months = find_months(question)
    # The language model picks the tool. If it picks the cost database
    # but no supplier is named, the SQL tool has nothing to query, so
    # the question goes to document retrieval instead.
    choice = llm_route(question)
    route_method = "llm"
    if choice is None:
        choice = rule_route(question)
        route_method = "rule"
    if choice == "sql_tool" and supplier:
        sid, name = supplier
        if len(months) >= 2:
            month_a, month_b = months[0], months[1]
        elif len(months) == 1:
            month_b = months[0]
            year, m = int(month_b[:4]), int(month_b[5:7])
            month_a = "%04d-%02d" % (year, m - 1) if m > 1 else "%04d-12" % (year - 1)
        else:
            month_a, month_b = "2025-01", "2025-12"
        result = explain_variance(sid, name, month_a, month_b)
        return {"route": "sql_tool", "tool": "query cost database",
                "route_method": route_method,
                "result": result, "text": format_explanation(result)}
    import qa
    result = qa.answer(question)
    return {"route": "document_retrieval", "tool": "search supplier documents",
            "route_method": route_method,
            "result": result, "text": qa.format_answer(result)}


if __name__ == "__main__":
    import sys as _sys
    question = " ".join(_sys.argv[1:]) or (
        "Why did Copperline Metals cost increase in June 2025?")
    out = route(question)
    print("Route:", out["route"], "| Tool:", out["tool"])
    print()
    print(out["text"])
