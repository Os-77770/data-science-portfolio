"""Streamlit interface for the Product Cost Assistant.

Two tools in one place: ask a question about the supplier documents and
get the most relevant passages with their sources, or pick a supplier and
two months and get a plain-words explanation of why the cost changed.
"""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent as agent_mod
import qa


@st.cache_resource
def _warm_up():
    import rag
    chunks, _index = rag.load_index()
    return len(chunks)


st.set_page_config(page_title="Product Cost Assistant", layout="wide")
st.title("Product Cost Assistant")
st.write("Ask questions about supplier contracts and cost documents, or "
         "explain why a supplier's cost changed between two months. All "
         "documents and cost data here are synthetic.")

n_chunks = _warm_up()
st.caption("Indexed %d document chunks across 10 synthetic supplier "
           "documents." % n_chunks)

tab_ask, tab_variance = st.tabs(["Ask the documents", "Explain a cost variance"])

with tab_ask:
    question = st.text_input(
        "Ask a question about a supplier contract, rate, or surcharge",
        placeholder="What is the fuel surcharge for Vantage Packaging?")
    if st.button("Search", key="search"):
        if not question.strip():
            st.warning("Type a question first.")
        else:
            result = qa.answer(question, k=3)
            st.info(result["method"])
            if result.get("generated"):
                st.markdown("**Answer**")
                st.write(result["generated"])
            for i, p in enumerate(result["passages"], 1):
                st.markdown("**[%d] %s** (relevance %.3f)"
                            % (i, p["source"], p["score"]))
                st.write(p["text"])

with tab_variance:
    suppliers = agent_mod.list_suppliers()
    names = [name for _sid, name in suppliers]
    supplier_name = st.selectbox("Supplier", names)
    months = ["2025-%02d" % m for m in range(1, 13)]
    col1, col2 = st.columns(2)
    with col1:
        month_a = st.selectbox("From month", months, index=4)
    with col2:
        month_b = st.selectbox("To month", months, index=5)
    if st.button("Explain the variance", key="explain"):
        sid = dict((name, s) for s, name in suppliers)[supplier_name]
        if month_a >= month_b:
            st.warning("Pick a 'to' month later than the 'from' month.")
        else:
            result = agent_mod.explain_variance(sid, supplier_name,
                                                month_a, month_b)
            st.markdown("```\n%s\n```" % agent_mod.format_explanation(result))
            totals = agent_mod.monthly_totals(sid)
            chart_data = {m: a for m, a in totals}
            st.bar_chart(chart_data)
            st.caption("Monthly total cost for %s in 2025 (USD)."
                       % supplier_name)
