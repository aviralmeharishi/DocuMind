import os

import streamlit as st

import ai
from reader import read_file
from search import KeywordSearch, find, make_chunks

st.set_page_config(page_title="DocuMind", page_icon="📚", layout="wide")

SAMPLES = "samples"


def secret(name):
    try:
        return st.secrets.get(name)
    except Exception:
        return os.environ.get(name)


@st.cache_resource
def get_client(key):
    return ai.make_client(key)


@st.cache_data(show_spinner=False, max_entries=20)
def embed_cached(texts):
    # keyed by the text itself, so the same documents are only embedded once
    return ai.embed(client, list(texts))


@st.cache_data(show_spinner=False)
def read_cached(name, data):
    return read_file(name, data)


# Everything below is stored per browser session, so two people using the app
# at the same time never see each other's documents.
s = st.session_state
for k, v in {"pages": [], "chunks": [], "keyword": None, "vectors": None,
             "history": [], "themes": None, "files": []}.items():
    s.setdefault(k, v)

key = secret("GOOGLE_API_KEY")
client = get_client(key.strip()) if key else None


def build(files):
    """files: list of (name, bytes). Read, chunk, and index them."""
    pages = []
    bar = st.progress(0.0, "Reading files...")
    for i, (name, data) in enumerate(files, start=1):
        pages += read_cached(name, data)
        bar.progress(i / len(files) * 0.5, f"Reading {name}")
    chunks = make_chunks(pages)
    s.pages, s.chunks, s.files = pages, chunks, [n for n, _ in files]
    s.keyword = KeywordSearch([c["text"] for c in chunks])
    s.vectors, s.history, s.themes = None, [], None
    if client and chunks:
        bar.progress(0.6, f"Understanding {len(chunks)} chunks...")
        try:
            s.vectors = embed_cached(tuple(c["text"] for c in chunks))
        except Exception as e:
            st.warning(f"Meaning search is off for now ({type(e).__name__}: {str(e)[:200]}). Keyword search still works.")
    bar.empty()


# ---------------- sidebar: documents ----------------
with st.sidebar:
    st.header("📂 Your documents")
    up = st.file_uploader("PDF, Word, text or scanned images",
                          type=["pdf", "docx", "txt", "md", "png", "jpg", "jpeg"],
                          accept_multiple_files=True)
    if st.button("Read these files", type="primary", disabled=not up, use_container_width=True):
        build([(f.name, f.getvalue()) for f in up])

    st.caption("No files handy?")
    if st.button("Try with India's Budget 2025 & 2026 speeches", use_container_width=True):
        files = []
        for name in sorted(os.listdir(SAMPLES)):
            with open(os.path.join(SAMPLES, name), "rb") as f:
                files.append((name, f.read()))
        build(files)

    if s.chunks:
        st.success(f"{len(s.files)} files · {len(s.pages)} pages · {len(s.chunks)} chunks")
        st.caption("Search: keyword + meaning" if s.vectors is not None else "Search: keyword only")
        for f in s.files:
            st.write(f"• {f}")
    st.divider()
    st.caption("Files stay in your session only and are gone when you close the tab.")

# ---------------- main ----------------
st.title("📚 DocuMind")
st.caption("Upload documents, ask questions, get answers with page-level sources. "
           "Find the themes that run across all of them.")

if not key:
    st.error("Gemini key missing: add `GOOGLE_API_KEY` in the app's secrets.")
    st.stop()

if not s.chunks:
    st.info("👈 Upload files (or load the sample budget speeches) to start.")
    st.stop()

ask_tab, theme_tab = st.tabs(["💬 Ask", "🧭 Themes"])

with ask_tab:
    for turn in s.history:
        who, text = turn[0], turn[1]
        with st.chat_message(who):
            st.markdown(text)
            if len(turn) > 2:
                with st.expander("Sources"):
                    for i, c in enumerate(turn[2], start=1):
                        st.markdown(f"**[{i}] {c['file']} · {c.get('unit', 'page')} {c['page']}**")
                        st.caption(c["text"][:500] + ("..." if len(c["text"]) > 500 else ""))

    q = st.chat_input("Ask anything about your documents")
    if q:
        with st.chat_message("user"):
            st.markdown(q)
        # use the last question too, so follow-ups like "and in 2026?" still find the right text
        last_q = next((t[1] for t in reversed(s.history) if t[0] == "user"), "")
        search_text = q + " " + last_q
        qv = None
        if s.vectors is not None:
            try:
                qv = ai.embed(client, [search_text])[0]
            except Exception:
                qv = None
        hits = [s.chunks[i] for i in find(search_text, s.chunks, s.keyword, s.vectors, qv)]
        with st.chat_message("assistant"):
            with st.spinner("Reading the relevant pages..."):
                try:
                    reply = ai.answer(client, q, hits, [(t[0], t[1]) for t in s.history])
                except Exception as e:
                    reply = f"⚠️ Couldn't get an answer right now ({e})."
            st.markdown(reply)
            with st.expander("Sources"):
                for i, c in enumerate(hits, start=1):
                    st.markdown(f"**[{i}] {c['file']} · {c.get('unit', 'page')} {c['page']}**")
                    st.caption(c["text"][:500] + ("..." if len(c["text"]) > 500 else ""))
        s.history.append(("user", q))
        s.history.append(("assistant", reply, hits))

with theme_tab:
    st.write("Themes are read from **every** file, and each theme lists the files it comes from.")
    if st.button("Find themes", type="primary"):
        with st.spinner("Reading all files..."):
            try:
                s.themes = ai.themes(client, s.pages)
            except Exception as e:
                st.error(f"Couldn't extract themes right now ({e}).")
    if s.themes:
        cols = st.columns(2)
        for i, t in enumerate(s.themes):
            with cols[i % 2].container(border=True):
                st.markdown(f"#### {t.get('theme', '')}")
                st.write(t.get("summary", ""))
                if t.get("files"):
                    st.caption("📄 " + " · ".join(t["files"]))
