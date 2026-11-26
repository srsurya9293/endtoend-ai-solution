import streamlit as st

import graph_core
import rag_core

st.set_page_config(page_title="My Capstone", page_icon="🎓")
st.title("🎓 My Capstone")
st.caption("Answers come from the documents, or from tools, or it politely declines. Bring your own Gemini key. It is never saved.")

api_key = st.sidebar.text_input("Your Gemini API key", type="password", help="Get a free key at aistudio.google.com.")
if st.sidebar.button("Clear chat"):
    st.session_state.pop("chat", None)
    st.session_state.pop("history", None)

if not api_key:
    st.info("Paste your Gemini API key in the sidebar to start.")
    st.stop()

docs = rag_core.load_folder()
if not docs:
    st.warning("No readable documents were found in the knowledge_base folder.")
    st.stop()

if st.session_state.get("built_for") != api_key:
    try:
        with st.spinner("Reading and indexing the documents..."):
            store, n_chunks = rag_core.build_store(docs, api_key)
        st.session_state.update(built_for=api_key, n_chunks=n_chunks, graph=graph_core.build_graph(graph_core.make_llm(api_key), store), chat=[], history=[])
    except Exception as e:
        st.session_state.pop("built_for", None)
        st.error(f"Could not index the documents ({type(e).__name__}). Check that your key is correct and try again.")
        st.stop()
if "chat" not in st.session_state:
    st.session_state.chat, st.session_state.history = [], []

st.sidebar.write(f"Knowledge base: {len(docs)} pages, {st.session_state.n_chunks} chunks")

for item in st.session_state.chat:
    with st.chat_message(item["role"]):
        st.write(item["text"])
        info = item.get("info")
        if info:
            st.caption(f"Route: {info['route']}   |   Path: {' → '.join(info['path'])}")
            if info["sources"]:
                with st.expander("Sources"):
                    for s in info["sources"]:
                        st.markdown(f"**{s['source']}, page {s['page']}**")
                        st.caption(s["text"][:300])
            if info["steps"]:
                with st.expander(f"Agent steps ({len(info['steps'])})"):
                    for number, s in enumerate(info["steps"], 1):
                        st.markdown(f"**{number}. {s['tool']}** with `{s['args']}`")
                        st.caption(f"Result: {s['result'][:300]}")
            if info["stopped"]:
                st.warning("The step limit stopped this run.")

question = st.chat_input("Ask a question or give a task")
if question:
    st.session_state.chat.append({"role": "user", "text": question})
    try:
        answer, info, st.session_state.history = graph_core.run_turn(st.session_state.graph, st.session_state.history, question)
    except Exception as e:
        answer, info = f"Something went wrong ({type(e).__name__}). Please try again in a minute.", None
    st.session_state.chat.append({"role": "assistant", "text": answer, "info": info})
    st.rerun()