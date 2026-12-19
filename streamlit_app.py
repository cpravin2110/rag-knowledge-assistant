import os
import threading
import time
import uuid

import requests
import streamlit as st

# On Streamlit Cloud, copy secrets into environment variables for the backend.
try:
    for key in ("GOOGLE_API_KEY", "MODEL_NAME", "RERANKER_MODEL"):
        if key in st.secrets:
            os.environ.setdefault(key, str(st.secrets[key]))
except Exception:
    pass

API = "http://127.0.0.1:8000"

st.set_page_config(page_title="Enterprise Knowledge Assistant", page_icon="📄")


@st.cache_resource(show_spinner="Starting the backend (first load takes about a minute)...")
def ensure_api():
    """Use the running API if there is one, otherwise start FastAPI inside this process."""
    try:
        requests.get(f"{API}/health", timeout=1)
        return "external"
    except Exception:
        pass
    import uvicorn

    from app.main import app as fastapi_app

    threading.Thread(
        target=lambda: uvicorn.run(
            fastapi_app, host="127.0.0.1", port=8000, log_level="warning"
        ),
        daemon=True,
    ).start()
    for _ in range(120):
        try:
            requests.get(f"{API}/health", timeout=1)
            return "embedded"
        except Exception:
            time.sleep(1)
    return "failed"


if ensure_api() == "failed":
    st.error("The backend did not start. Check the app logs.")
    st.stop()

st.title("📄 Enterprise Knowledge Assistant")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(sources):
    if sources:
        with st.expander("Sources"):
            for s in sources:
                st.write(f"[{s['id']}] {s['file']} · page {s['page']}")


# ---------- Sidebar: upload + clear ----------
with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Process files") and files:
        for f in files:
            with st.spinner(f"Processing {f.name}..."):
                r = requests.post(
                    f"{API}/upload/",
                    files={"file": (f.name, f.getvalue(), "application/pdf")},
                    timeout=300,
                )
            if r.ok:
                d = r.json()
                st.success(f"{d['filename']}: {d['pages']} pages, {d['chunks']} chunks")
            else:
                st.error(f"{f.name}: {r.text}")

    if st.button("Clear chat"):
        requests.delete(f"{API}/history/{st.session_state.session_id}")
        st.session_state.messages = []
        st.rerun()

# ---------- Chat history ----------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m["role"] == "assistant":
            show_sources(m.get("sources"))

# ---------- New question ----------
question = st.chat_input("Ask a question about your documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                r = requests.post(
                    f"{API}/chat/",
                    json={
                        "question": question,
                        "session_id": st.session_state.session_id,
                    },
                    timeout=180,
                )
                r.raise_for_status()
                data = r.json()
                answer, sources = data["answer"], data["sources"]
            except Exception as e:
                answer, sources = f"Error: {e}", []
        st.write(answer)
        show_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )