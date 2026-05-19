"""
frontend/app.py
────────────────
Streamlit UI for the Agentic GraphRAG platform.

Design: Dark glassmorphism theme — deep navy/midnight background,
        electric cyan accents, refined typography, smooth animations.

Run:
    streamlit run frontend/app.py
"""

import uuid
import time
import streamlit as st
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="GraphRAG Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root variables ── */
:root {
    --bg-primary:    #080d1a;
    --bg-card:       rgba(255,255,255,0.04);
    --bg-card-hover: rgba(255,255,255,0.07);
    --border:        rgba(255,255,255,0.08);
    --border-bright: rgba(0,245,212,0.35);
    --cyan:          #00f5d4;
    --cyan-dim:      rgba(0,245,212,0.15);
    --purple:        #8b5cf6;
    --text-primary:  #f0f4ff;
    --text-muted:    rgba(240,244,255,0.5);
    --success:       #10b981;
    --warning:       #f59e0b;
    --error:         #ef4444;
}

/* ── Global reset ── */
html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg-primary) !important;
    font-family: 'DM Sans', sans-serif !important;
    color: var(--text-primary) !important;
}
[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed; inset: 0; z-index: -1;
    background:
        radial-gradient(ellipse 80% 50% at 20% 0%, rgba(0,245,212,0.07) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 80% 100%, rgba(139,92,246,0.08) 0%, transparent 60%);
    pointer-events: none;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(8,13,26,0.95) !important;
    border-right: 1px solid var(--border) !important;
    backdrop-filter: blur(20px);
}
[data-testid="stSidebar"] * { color: var(--text-primary) !important; }

/* ── Headers ── */
h1, h2, h3 { font-family: 'Syne', sans-serif !important; }
h1 { font-size: 2rem !important; font-weight: 800 !important; letter-spacing: -0.02em; }

/* ── Cards ── */
.rag-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.25rem 1.5rem;
    margin: 0.6rem 0;
    backdrop-filter: blur(12px);
    transition: border-color 0.2s, background 0.2s;
}
.rag-card:hover { border-color: var(--border-bright); background: var(--bg-card-hover); }

/* ── Answer box ── */
.answer-box {
    background: linear-gradient(135deg, rgba(0,245,212,0.05) 0%, rgba(139,92,246,0.05) 100%);
    border: 1px solid var(--border-bright);
    border-radius: 20px;
    padding: 2rem;
    margin: 1rem 0;
    position: relative;
    overflow: hidden;
}
.answer-box::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, var(--cyan), var(--purple));
}

/* ── Score badges ── */
.score-badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 12px; border-radius: 20px; font-size: 0.78rem;
    font-family: 'JetBrains Mono', monospace; font-weight: 500;
    border: 1px solid; margin: 3px;
}
.score-high   { color: #10b981; border-color: rgba(16,185,129,0.4); background: rgba(16,185,129,0.08); }
.score-medium { color: #f59e0b; border-color: rgba(245,158,11,0.4); background: rgba(245,158,11,0.08); }
.score-low    { color: #ef4444; border-color: rgba(239,68,68,0.4);  background: rgba(239,68,68,0.08); }

/* ── Source tags ── */
.source-tag {
    display: inline-block; padding: 3px 10px; border-radius: 12px;
    font-size: 0.72rem; font-family: 'JetBrains Mono', monospace;
    margin: 2px; font-weight: 500;
}
.tag-vector { background: rgba(0,245,212,0.12); color: var(--cyan); border: 1px solid rgba(0,245,212,0.3); }
.tag-graph  { background: rgba(139,92,246,0.12); color: #c4b5fd; border: 1px solid rgba(139,92,246,0.3); }
.tag-web    { background: rgba(245,158,11,0.12); color: #fcd34d; border: 1px solid rgba(245,158,11,0.3); }

/* ── Pipeline step ── */
.pipeline-step {
    display: flex; align-items: center; gap: 10px;
    padding: 8px 14px; border-radius: 10px; margin: 4px 0;
    border: 1px solid var(--border); font-size: 0.85rem;
}
.step-done    { border-color: rgba(16,185,129,0.4); background: rgba(16,185,129,0.05); }
.step-active  { border-color: var(--border-bright); background: var(--cyan-dim); }
.step-pending { opacity: 0.4; }

/* ── Input box ── */
.stTextInput > div > div > input, .stTextArea textarea {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    color: var(--text-primary) !important;
    font-family: 'DM Sans', sans-serif !important;
    padding: 0.75rem 1rem !important;
}
.stTextInput > div > div > input:focus, .stTextArea textarea:focus {
    border-color: var(--border-bright) !important;
    box-shadow: 0 0 0 3px rgba(0,245,212,0.1) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, var(--cyan) 0%, #00c4aa 100%) !important;
    color: #080d1a !important;
    border: none !important;
    border-radius: 12px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    padding: 0.6rem 1.8rem !important;
    letter-spacing: 0.02em !important;
    transition: opacity 0.2s, transform 0.1s !important;
}
.stButton > button:hover { opacity: 0.9 !important; transform: translateY(-1px) !important; }
.stButton > button:active { transform: translateY(0) !important; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-card) !important;
    border-radius: 12px !important;
    border: 1px solid var(--border) !important;
    padding: 4px !important;
    gap: 2px !important;
}
.stTabs [data-baseweb="tab"] {
    color: var(--text-muted) !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.85rem !important;
}
.stTabs [aria-selected="true"] {
    background: var(--cyan-dim) !important;
    color: var(--cyan) !important;
}

/* ── Metric ── */
[data-testid="stMetric"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    padding: 1rem !important;
}
[data-testid="stMetricValue"] {
    color: var(--cyan) !important;
    font-family: 'Syne', sans-serif !important;
    font-size: 1.8rem !important;
}

/* ── Expander ── */
.streamlit-expanderHeader {
    background: var(--bg-card) !important;
    border-radius: 10px !important;
    border: 1px solid var(--border) !important;
    color: var(--text-primary) !important;
    font-family: 'DM Sans', sans-serif !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.12); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(0,245,212,0.3); }

/* ── Progress bar ── */
.stProgress > div > div { background: var(--cyan) !important; border-radius: 4px !important; }

/* ── Divider ── */
hr { border-color: var(--border) !important; }

/* ── Chat message ── */
.chat-msg-user {
    display: flex; justify-content: flex-end; margin: 0.5rem 0;
}
.chat-msg-user .bubble {
    background: linear-gradient(135deg, var(--cyan) 0%, #00a896 100%);
    color: #080d1a; padding: 0.75rem 1.2rem; border-radius: 18px 18px 4px 18px;
    max-width: 80%; font-weight: 500; font-size: 0.9rem;
}
.chat-msg-ai {
    display: flex; justify-content: flex-start; margin: 0.5rem 0;
}
.chat-msg-ai .bubble {
    background: var(--bg-card); border: 1px solid var(--border);
    color: var(--text-primary); padding: 0.75rem 1.2rem;
    border-radius: 18px 18px 18px 4px; max-width: 85%; font-size: 0.9rem;
    line-height: 1.6;
}

/* ── Logo area ── */
.logo-area {
    display: flex; align-items: center; gap: 12px; margin-bottom: 1.5rem;
}
.logo-icon {
    width: 44px; height: 44px; border-radius: 12px;
    background: linear-gradient(135deg, var(--cyan) 0%, var(--purple) 100%);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.4rem; flex-shrink: 0;
}

/* ── Iteration badge ── */
.iter-badge {
    display: inline-flex; align-items: center; justify-content: center;
    width: 24px; height: 24px; border-radius: 50%;
    background: var(--cyan-dim); border: 1px solid var(--border-bright);
    color: var(--cyan); font-size: 0.7rem; font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
}
</style>
""", unsafe_allow_html=True)


# ── Session state initialisation ───────────────────────────────────────────────

def init_session():
    defaults = {
        "session_id": str(uuid.uuid4())[:8],
        "chat_history": [],   # list of {"role": "user"|"ai", "content": str, "meta": dict}
        "last_result": None,
        "is_loading": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div class="logo-area">
        <div class="logo-icon">🧠</div>
        <div>
            <div style="font-family:'Syne',sans-serif;font-weight:800;font-size:1.05rem;letter-spacing:-0.01em;">GraphRAG</div>
            <div style="font-size:0.72rem;color:var(--text-muted);">Intelligence Platform</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**⚙️ Session**")
    sid = st.text_input("Session ID", value=st.session_state.session_id, label_visibility="collapsed")
    if sid != st.session_state.session_id:
        st.session_state.session_id = sid
        st.session_state.chat_history = []

    if st.button("🔄 New Session"):
        st.session_state.session_id = str(uuid.uuid4())[:8]
        st.session_state.chat_history = []
        st.session_state.last_result = None
        st.rerun()

    st.markdown("---")
    st.markdown("**🔧 Pipeline Config**")
    try:
        from config.settings import get_settings
        s = get_settings()
        st.markdown(f"""
        <div class="rag-card" style="padding:0.9rem;">
            <div style="font-size:0.78rem;color:var(--text-muted);margin-bottom:8px;">Active Configuration</div>
            <div style="font-size:0.82rem;line-height:1.8;">
                🗄️ <b>Vector:</b> {s.vector_store}<br>
                🧩 <b>LLM:</b> {s.gemini_model}<br>
                🔁 <b>Max iterations:</b> {s.max_iterations}<br>
                🎯 <b>Threshold:</b> {s.confidence_threshold}<br>
                🌐 <b>Web fallback:</b> {'✅' if s.use_web_fallback else '❌'}
            </div>
        </div>
        """, unsafe_allow_html=True)
    except Exception:
        st.warning("⚠️ .env not configured")

    st.markdown("---")
    st.markdown("**📄 Quick Ingest**")
    uploaded = st.file_uploader("Upload document", type=["pdf","txt","md","docx"], label_visibility="collapsed")
    if uploaded and st.button("Ingest File"):
        with st.spinner("Ingesting..."):
            import tempfile, shutil
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded.name.split('.')[-1]}") as f:
                f.write(uploaded.read())
                tmp_path = f.name
            try:
                from ingestion.pipeline import run_ingestion
                run_ingestion(file_path=tmp_path)
                st.success(f"✅ Ingested: {uploaded.name}")
            except Exception as e:
                st.error(f"Ingestion failed: {e}")

    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.72rem;color:var(--text-muted);text-align:center;'>"
        "Agentic GraphRAG Platform v1.0<br>Built with LangGraph + Neo4j"
        "</div>",
        unsafe_allow_html=True,
    )


# ── Main header ────────────────────────────────────────────────────────────────

st.markdown("""
<div style="margin-bottom:1.5rem;">
    <h1 style="margin:0;">Agentic GraphRAG <span style="color:var(--cyan);">Intelligence</span></h1>
    <p style="color:var(--text-muted);margin:6px 0 0;font-size:0.9rem;">
        Multi-agent RAG with adaptive retrieval loops, knowledge graph reasoning, and source citations.
    </p>
</div>
""", unsafe_allow_html=True)


# ── Tabs ───────────────────────────────────────────────────────────────────────

tab_chat, tab_analysis, tab_sources, tab_graph = st.tabs([
    "💬  Chat", "📊  Analysis", "📎  Sources", "🕸️  Graph Context"
])


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1: Chat
# ─────────────────────────────────────────────────────────────────────────────

with tab_chat:
    # Chat history display
    chat_container = st.container()
    with chat_container:
        if not st.session_state.chat_history:
            st.markdown("""
            <div style="text-align:center;padding:3rem 1rem;opacity:0.5;">
                <div style="font-size:3rem;margin-bottom:1rem;">🧠</div>
                <div style="font-family:'Syne',sans-serif;font-size:1.1rem;font-weight:600;">Ready to answer</div>
                <div style="font-size:0.85rem;margin-top:0.5rem;">Ask anything — I'll search your knowledge base and the web.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            for msg in st.session_state.chat_history:
                if msg["role"] == "user":
                    st.markdown(f"""
                    <div class="chat-msg-user">
                        <div class="bubble">{msg["content"]}</div>
                    </div>""", unsafe_allow_html=True)
                else:
                    meta = msg.get("meta", {})
                    conf = meta.get("confidence", 0)
                    iters = meta.get("iteration", 0)
                    conf_class = "score-high" if conf >= 0.75 else "score-medium" if conf >= 0.5 else "score-low"
                    st.markdown(f"""
                    <div class="chat-msg-ai">
                        <div class="bubble">
                            <div style="display:flex;gap:8px;margin-bottom:10px;flex-wrap:wrap;">
                                <span class="score-badge {conf_class}">🎯 {conf:.0%} confidence</span>
                                <span class="score-badge" style="color:var(--text-muted);border-color:var(--border);">
                                    🔁 {iters} iteration{'s' if iters != 1 else ''}
                                </span>
                            </div>
                            {msg["content"]}
                        </div>
                    </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # Input area
    col_input, col_btn = st.columns([5, 1])
    with col_input:
        query = st.text_input(
            "Ask a question",
            placeholder="e.g. What are the key findings in the research papers?",
            label_visibility="collapsed",
            key="query_input",
        )
    with col_btn:
        submit = st.button("Ask →", use_container_width=True)

    # Example queries
    st.markdown("<div style='margin-top:0.5rem;'>", unsafe_allow_html=True)
    examples = ["Summarize the main topics", "What entities are related to AI?", "Compare the methodologies"]
    e_cols = st.columns(len(examples))
    for i, (col, ex) in enumerate(zip(e_cols, examples)):
        with col:
            if st.button(ex, key=f"ex_{i}", use_container_width=True):
                query = ex
                submit = True
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Run the pipeline ───────────────────────────────────────────────────────
    if submit and query.strip():
        st.session_state.chat_history.append({"role": "user", "content": query})
        st.session_state.is_loading = True

        # Live pipeline status
        with st.status("🔄 Running pipeline...", expanded=True) as status:
            steps = [
                ("🔍", "Query Planning", "Rewriting and expanding your query..."),
                ("📡", "Hybrid Retrieval", "Searching vector store + knowledge graph..."),
                ("🗜️", "Context Optimization", "Deduplicating and compressing context..."),
                ("🔬", "Critic Evaluation", "Scoring context quality..."),
                ("✍️", "Synthesis", "Generating cited answer..."),
            ]
            for icon, name, desc in steps:
                st.write(f"{icon} **{name}** — {desc}")
                time.sleep(0.3)

            try:
                from graph.workflow import run_query
                result = run_query(query, session_id=st.session_state.session_id)
                status.update(label="✅ Pipeline complete!", state="complete")
            except Exception as e:
                result = {
                    "final_answer": f"⚠️ Pipeline error: {str(e)}\n\nCheck that your .env is configured and dependencies are installed.",
                    "confidence": 0.0, "sources": [], "critique_history": [],
                    "iteration": 0, "rewritten_queries": [], "graph_context": "",
                }
                status.update(label="❌ Pipeline error", state="error")

        st.session_state.last_result = result
        st.session_state.chat_history.append({
            "role": "ai",
            "content": result["final_answer"],
            "meta": {
                "confidence": result["confidence"],
                "iteration": result["iteration"],
            },
        })
        st.session_state.is_loading = False
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2: Analysis
# ─────────────────────────────────────────────────────────────────────────────

with tab_analysis:
    result = st.session_state.last_result

    if not result:
        st.info("Ask a question in the Chat tab to see the analysis here.")
    else:
        # ── Key metrics ──
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Confidence", f"{result['confidence']:.0%}")
        with m2:
            st.metric("Iterations", result.get("iteration", 0))
        with m3:
            st.metric("Sources Used", len(result.get("sources", [])))
        with m4:
            ch = result.get("critique_history", [])
            final_score = ch[-1]["overall"] if ch else 0
            st.metric("Final Quality", f"{final_score:.0%}")

        st.markdown("---")

        # ── Query rewrites ──
        rewrites = result.get("rewritten_queries", [])
        if rewrites:
            st.markdown("**🔍 Query Variants Generated**")
            for i, q in enumerate(rewrites):
                st.markdown(f"""
                <div class="rag-card" style="padding:0.8rem 1rem;">
                    <span class="iter-badge">{i+1}</span>
                    <span style="margin-left:10px;font-size:0.88rem;">{q}</span>
                </div>""", unsafe_allow_html=True)

        st.markdown("---")

        # ── Critique history across iterations ──
        critique_history = result.get("critique_history", [])
        if critique_history:
            st.markdown("**📈 Quality Scores Across Iterations**")

            import pandas as pd
            df = pd.DataFrame([
                {
                    "Iteration": i + 1,
                    "Faithfulness": c.get("faithfulness", 0),
                    "Relevance": c.get("relevance", 0),
                    "Completeness": c.get("completeness", 0),
                    "Overall": c.get("overall", 0),
                }
                for i, c in enumerate(critique_history)
            ])
            st.line_chart(df.set_index("Iteration"))

            for i, c in enumerate(critique_history):
                with st.expander(f"Iteration {i+1} — Overall: {c.get('overall', 0):.0%}"):
                    sc1, sc2, sc3 = st.columns(3)
                    scores = [
                        ("Faithfulness", c.get("faithfulness", 0)),
                        ("Relevance", c.get("relevance", 0)),
                        ("Completeness", c.get("completeness", 0)),
                    ]
                    for col, (label, val) in zip([sc1, sc2, sc3], scores):
                        cls = "score-high" if val >= 0.75 else "score-medium" if val >= 0.5 else "score-low"
                        with col:
                            st.markdown(f"<span class='score-badge {cls}'>{label}: {val:.0%}</span>", unsafe_allow_html=True)

                    if c.get("issues"):
                        st.markdown("**Issues:**")
                        for issue in c["issues"]:
                            st.markdown(f"- ⚠️ {issue}")
                    if c.get("suggestions"):
                        st.markdown("**Suggestions:**")
                        for s in c["suggestions"]:
                            st.markdown(f"- 💡 {s}")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3: Sources
# ─────────────────────────────────────────────────────────────────────────────

with tab_sources:
    result = st.session_state.last_result

    if not result or not result.get("sources"):
        st.info("No sources available yet. Ask a question first.")
    else:
        sources = result["sources"]
        st.markdown(f"**{len(sources)} sources used in this answer:**")

        for i, src in enumerate(sources):
            stype = src.get("source_type", "unknown")
            tag_cls = {"vector": "tag-vector", "graph": "tag-graph", "web": "tag-web"}.get(stype, "tag-vector")

            with st.expander(f"[{i+1}] {src.get('title', 'Unknown Source')}"):
                st.markdown(f"""
                <div style="margin-bottom:10px;">
                    <span class="source-tag {tag_cls}">{stype.upper()}</span>
                    <span class="score-badge {'score-high' if src.get('relevance_score',0)>=0.7 else 'score-medium'}">
                        Score: {src.get('relevance_score', 0):.2f}
                    </span>
                </div>
                """, unsafe_allow_html=True)

                if src.get("url"):
                    st.markdown(f"🔗 [{src['url']}]({src['url']})")

                st.markdown("**Excerpt:**")
                st.markdown(f"""
                <div class="rag-card" style="font-size:0.85rem;line-height:1.7;color:var(--text-muted);">
                    {src.get('excerpt', 'No excerpt available')}
                </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4: Graph Context
# ─────────────────────────────────────────────────────────────────────────────

with tab_graph:
    result = st.session_state.last_result

    if not result or not result.get("graph_context"):
        st.info("No graph context available. This appears when Neo4j is connected and entities are found.")
    else:
        st.markdown("**🕸️ Knowledge Graph Entity/Relationship Context**")
        st.markdown("""
        <div class="rag-card" style="font-family:'JetBrains Mono',monospace;font-size:0.8rem;
             line-height:1.8;white-space:pre-wrap;color:var(--text-muted);">
        """ + result["graph_context"] + "</div>", unsafe_allow_html=True)

        # Simple entity extraction for display
        lines = result["graph_context"].split("\n")
        entities = set()
        for line in lines:
            if "--[" in line:
                parts = line.split("--[")
                if parts:
                    entities.add(parts[0].strip().lstrip("-").strip())
        if entities:
            st.markdown("**Detected Entities:**")
            st.markdown(" ".join([
                f"<span class='source-tag tag-graph'>{e}</span>"
                for e in list(entities)[:20]
            ]), unsafe_allow_html=True)
