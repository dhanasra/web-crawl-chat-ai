import requests
import streamlit as st
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import OllamaEmbeddings
from langchain_classic.chains import RetrievalQA
from langchain_openai import ChatOpenAI
from langchain_community.llms import Ollama

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Chat with Any Website",
    page_icon="🌐",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0d0f12;
    color: #e8eaf0;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding: 2.5rem 2rem 4rem;
    max-width: 760px;
}

/* ── Hero ── */
.hero {
    text-align: center;
    padding: 2.5rem 0 2rem;
}
.hero-icon {
    font-size: 2.4rem;
    margin-bottom: 0.6rem;
    display: block;
}
.hero h1 {
    font-size: 2rem;
    font-weight: 600;
    letter-spacing: -0.03em;
    color: #f0f2f8;
    margin: 0 0 0.4rem;
}
.hero p {
    font-size: 0.95rem;
    color: #9ca3af;
    margin: 0;
}

/* ── Section label ── */
.sect-label {
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #9ca3af;
    margin-bottom: 0.5rem;
}

/* ── ALL buttons base reset ── */
div[data-testid="stButton"] > button {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    border-radius: 10px !important;
    transition: all 0.2s !important;
    padding: 0.5rem 1.4rem !important;
    letter-spacing: 0.01em !important;
    cursor: pointer !important;
}

/* ── Model toggle buttons (inside horizontal block) ── */
div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button {
    background: #1a1e2a !important;
    border: 1.5px solid #2e3447 !important;
    color: #9ca3af !important;
    height: 64px !important;
    width: 100% !important;
    font-size: 0.9rem !important;
}
div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button:hover {
    border-color: #4b7dd8 !important;
    color: #d1d5db !important;
    background: #1e2538 !important;
}

/* Active model button — injected via JS */
div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button.active-model {
    border-color: #3b7dd8 !important;
    background: rgba(59,125,216,0.18) !important;
    color: #93c5fd !important;
}

/* ── Other (non-horizontal) buttons ── */
div[data-testid="stButton"]:not([data-testid="stHorizontalBlock"] *) > button {
    background: #1c2030 !important;
    color: #93c5fd !important;
    border: 1px solid #2a3555 !important;
}
div[data-testid="stButton"]:not([data-testid="stHorizontalBlock"] *) > button:hover {
    background: #253045 !important;
    border-color: #3b7dd8 !important;
    color: #bfdbfe !important;
}

/* ── Inputs ── */
div[data-testid="stTextInput"] input {
    background: #13161e !important;
    border: 1.5px solid #2e3447 !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.9rem !important;
    padding: 0.6rem 0.85rem !important;
    transition: border-color 0.2s !important;
}
div[data-testid="stTextInput"] input:focus {
    border-color: #3b7dd8 !important;
    box-shadow: 0 0 0 3px rgba(59,125,216,0.15) !important;
}
div[data-testid="stTextInput"] input::placeholder {
    color: #6b7280 !important;
}
div[data-testid="stTextInput"] label {
    font-size: 0.72rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    color: #9ca3af !important;
}

/* ── Status banners ── */
div[data-testid="stSuccess"] {
    background: rgba(16,185,129,0.08) !important;
    border: 1px solid rgba(16,185,129,0.3) !important;
    border-radius: 10px !important;
    color: #6ee7b7 !important;
}
div[data-testid="stInfo"] {
    background: rgba(59,130,246,0.08) !important;
    border: 1px solid rgba(59,130,246,0.3) !important;
    border-radius: 10px !important;
    color: #93c5fd !important;
}
div[data-testid="stWarning"] {
    background: rgba(245,158,11,0.08) !important;
    border: 1px solid rgba(245,158,11,0.3) !important;
    border-radius: 10px !important;
    color: #fcd34d !important;
}
div[data-testid="stError"] {
    background: rgba(239,68,68,0.08) !important;
    border: 1px solid rgba(239,68,68,0.3) !important;
    border-radius: 10px !important;
    color: #fca5a5 !important;
}
div[data-testid="stSpinner"] > div {
    color: #6b96c8 !important;
}

hr {
    border: none;
    border-top: 1px solid #1e2330;
    margin: 1.8rem 0;
}

/* ── Preview box ── */
.preview-wrap {
    background: #13161e;
    border: 1px solid #1e2330;
    border-radius: 12px;
    padding: 1rem 1.1rem;
    font-family: 'DM Mono', monospace;
    font-size: 0.78rem;
    color: #9ca3af;
    line-height: 1.65;
    max-height: 160px;
    overflow: hidden;
    position: relative;
}
.preview-wrap::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 52px;
    background: linear-gradient(transparent, #13161e);
    border-radius: 0 0 12px 12px;
}

/* ── Answer card ── */
.answer-card {
    background: #13161e;
    border: 1px solid #1e2330;
    border-radius: 14px;
    padding: 1.2rem 1.3rem;
    margin-top: 1rem;
}
.answer-card .ac-label {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #6b7280;
    margin-bottom: 0.5rem;
}
.answer-card .ac-text {
    font-size: 0.96rem;
    line-height: 1.75;
    color: #e2e8f0;
}
.answer-card .ac-divider {
    border: none;
    border-top: 1px solid #1e2330;
    margin: 1rem 0;
}
.source-chip {
    display: inline-block;
    background: #0d0f12;
    border: 1px solid #2e3447;
    border-radius: 20px;
    padding: 3px 11px;
    font-size: 0.72rem;
    color: #9ca3af;
    margin: 3px 3px 0 0;
    font-family: 'DM Mono', monospace;
}

/* ── Site badge ── */
.site-badge {
    display: flex;
    align-items: center;
    gap: 10px;
    background: #13161e;
    border: 1px solid #1e2330;
    border-radius: 10px;
    padding: 8px 14px;
    margin-bottom: 1rem;
}
.site-badge-icon {
    width: 28px;
    height: 28px;
    background: rgba(59,125,216,0.2);
    border-radius: 6px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.78rem;
    font-weight: 700;
    color: #93c5fd;
    flex-shrink: 0;
}
.site-badge-url {
    font-size: 0.82rem;
    color: #9ca3af;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-family: 'DM Mono', monospace;
}

/* ── Active indicator labels ── */
.model-status {
    font-size: 0.75rem;
    color: #6b7280;
    text-align: center;
    margin-top: 0.4rem;
    margin-bottom: 1rem;
}
.model-status strong {
    color: #93c5fd;
}
</style>

<script>
function highlightActiveModel() {
    const active = window._activeModel || "openai";
    const btns = window.parent.document.querySelectorAll(
        '[data-testid="stHorizontalBlock"] [data-testid="stButton"] button'
    );
    btns.forEach((btn, i) => {
        const isActive = (i === 0 && active === "openai") || (i === 1 && active === "ollama");
        if (isActive) {
            btn.style.setProperty('border-color', '#3b7dd8', 'important');
            btn.style.setProperty('background', 'rgba(59,125,216,0.18)', 'important');
            btn.style.setProperty('color', '#93c5fd', 'important');
        } else {
            btn.style.setProperty('border-color', '#2e3447', 'important');
            btn.style.setProperty('background', '#1a1e2a', 'important');
            btn.style.setProperty('color', '#9ca3af', 'important');
        }
    });
}
window._activeModel = "__MODEL_PLACEHOLDER__";
setTimeout(highlightActiveModel, 100);
setTimeout(highlightActiveModel, 500);
</script>
""", unsafe_allow_html=True)


# ── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <span class="hero-icon">🌐</span>
  <h1>Chat with any website</h1>
  <p>Paste a URL, choose your model, and ask questions about the content.</p>
</div>
""", unsafe_allow_html=True)


# ── Model selection ───────────────────────────────────────────────────────────
if "model_choice" not in st.session_state:
    st.session_state["model_choice"] = "openai"

st.markdown('<div class="sect-label">Model</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    if st.button("⬡  OpenAI — GPT-4o", use_container_width=True, key="btn_openai"):
        st.session_state["model_choice"] = "openai"
with col2:
    if st.button("◎  Local — Ollama / Mistral", use_container_width=True, key="btn_ollama"):
        st.session_state["model_choice"] = "ollama"

model_choice = st.session_state["model_choice"]

# Status text below buttons
model_label = "OpenAI — GPT-4o" if model_choice == "openai" else "Local — Ollama / Mistral"
st.markdown(f'<div class="model-status">Active: <strong>{model_label}</strong></div>', unsafe_allow_html=True)

# JS to highlight the correct button
st.markdown(f"""
<script>
(function() {{
    const active = "{model_choice}";
    function highlight() {{
        const btns = window.parent.document.querySelectorAll(
            '[data-testid="stHorizontalBlock"] [data-testid="stButton"] button'
        );
        btns.forEach((btn, i) => {{
            const isActive = (i === 0 && active === "openai") || (i === 1 && active === "ollama");
            if (isActive) {{
                btn.style.setProperty('border-color', '#3b7dd8', 'important');
                btn.style.setProperty('background', 'rgba(59,125,216,0.18)', 'important');
                btn.style.setProperty('color', '#93c5fd', 'important');
                btn.style.setProperty('box-shadow', '0 0 0 3px rgba(59,125,216,0.12)', 'important');
            }} else {{
                btn.style.setProperty('border-color', '#2e3447', 'important');
                btn.style.setProperty('background', '#1a1e2a', 'important');
                btn.style.setProperty('color', '#9ca3af', 'important');
                btn.style.setProperty('box-shadow', 'none', 'important');
            }}
        }});
    }}
    highlight();
    setTimeout(highlight, 200);
    setTimeout(highlight, 600);
}})();
</script>
""", unsafe_allow_html=True)


# ── API Key / Ollama info ─────────────────────────────────────────────────────
api_key = None
if model_choice == "openai":
    api_key = st.text_input("API Key", type="password", placeholder="sk-...")
    if api_key and api_key.startswith("sk-") and len(api_key) > 15:
        st.success("API key received and ready.")
    elif api_key:
        st.warning("Enter a valid OpenAI key starting with sk-")
else:
    st.info("Using local Ollama — make sure it's running with the Mistral model pulled.")


# ── URL input ─────────────────────────────────────────────────────────────────
st.markdown("---")
url = st.text_input("Website URL", placeholder="https://example.com")
load_clicked = st.button("🔗  Load Website", use_container_width=False)


# ── Core functions ────────────────────────────────────────────────────────────
def fetch_website_content(url: str) -> str:
    try:
        response = requests.get(url, timeout=10)
        soup = BeautifulSoup(response.content, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.extract()
        text = soup.get_text(separator=" ", strip=True)
        import re
        text = re.sub(r'\s{3,}', '\n\n', text)
        return text
    except Exception as e:
        return f"Error fetching website: {e}"


def create_vector_store(text: str, model: str, key=None):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_text(text)
    if model == "openai":
        embeddings = OpenAIEmbeddings(api_key=key)
    else:
        embeddings = OllamaEmbeddings(model="mistral")
    return FAISS.from_texts(chunks, embeddings)


def get_qa_chain(vectorstore, model: str, key=None):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    if model == "openai":
        llm = ChatOpenAI(model="gpt-4o", api_key=key)
    else:
        llm = Ollama(model="mistral")
    return RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
    )


# ── Load website ──────────────────────────────────────────────────────────────
if load_clicked:
    if not url:
        st.warning("Please enter a website URL.")
    else:
        with st.spinner("Fetching website content…"):
            content = fetch_website_content(url)

        if content.startswith("Error"):
            st.error(content)
        else:
            with st.spinner("Embedding content into vector store…"):
                vectorstore = create_vector_store(content, model_choice, api_key)

            st.session_state["vectorstore"] = vectorstore
            st.session_state["preview"] = content
            st.session_state["url"] = url
            st.success("Website loaded and ready.")


# ── Content panel ─────────────────────────────────────────────────────────────
if "vectorstore" in st.session_state:
    st.markdown("---")

    loaded_url = st.session_state.get("url", "")
    try:
        from urllib.parse import urlparse
        icon_letter = urlparse(loaded_url).netloc[0].upper()
    except Exception:
        icon_letter = "W"

    st.markdown(f"""
    <div class="site-badge">
      <div class="site-badge-icon">{icon_letter}</div>
      <span class="site-badge-url">{loaded_url}</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sect-label">Content preview</div>', unsafe_allow_html=True)
    preview = st.session_state.get("preview", "")
    st.markdown(f'<div class="preview-wrap">{preview[:900]}</div>', unsafe_allow_html=True)

    st.markdown("---")

    st.markdown('<div class="sect-label">Ask a question</div>', unsafe_allow_html=True)
    query = st.text_input("Question", placeholder="What is this website about?", label_visibility="collapsed")
    ask_clicked = st.button("Ask ↗", use_container_width=False)

    if ask_clicked and query:
        with st.spinner("Thinking…"):
            qa_chain = get_qa_chain(
                st.session_state["vectorstore"],
                model_choice,
                api_key,
            )
            result = qa_chain.invoke({"query": query})

        answer = result["result"]
        sources = result["source_documents"]

        source_chips = "".join(
            f'<span class="source-chip">chunk {i+1} · {doc.page_content[:40].strip()}…</span>'
            for i, doc in enumerate(sources)
        )

        st.markdown(f"""
        <div class="answer-card">
          <div class="ac-label">Answer</div>
          <div class="ac-text">{answer}</div>
          <hr class="ac-divider">
          <div class="ac-label">Sources used</div>
          {source_chips}
        </div>
        """, unsafe_allow_html=True)

    elif ask_clicked:
        st.warning("Please type a question first.")