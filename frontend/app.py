"""
Verifiable RAG — Unified Chat Interface
Automatically uses RAG (grounded + citations) when documents are selected,
or falls back to ungrounded LLM with a clear warning badge.
"""
import streamlit as st
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from app_config import APP_NAME
from api_client import APIClient


def clean(text: str) -> str:
    """Remove lone surrogate characters that cause UnicodeEncodeError in Streamlit.
    PDFs often produce these when text extraction encounters bad encoding."""
    if not isinstance(text, str):
        text = str(text)
    # Encode with surrogatepass to handle lone surrogates, then decode replacing bad chars
    return text.encode('utf-8', errors='replace').decode('utf-8', errors='replace')

st.set_page_config(page_title=APP_NAME, page_icon="🔍", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}

.stApp{background:linear-gradient(135deg,#0f0f1a 0%,#1a1a2e 50%,#16213e 100%);color:#e2e8f0;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#1e1e32 0%,#16213e 100%);border-right:1px solid rgba(99,102,241,.2);}

.logo{font-size:1.3rem;font-weight:700;background:linear-gradient(135deg,#6366f1,#a78bfa);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;}
.sub{color:#94a3b8;font-size:.78rem;margin-bottom:12px;}
.sec{color:#6366f1;font-size:.65rem;font-weight:700;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:6px;}

/* Chat bubbles */
.chat-u{background:linear-gradient(135deg,#6366f1,#4f46e5);color:#fff;padding:12px 16px;border-radius:18px 18px 4px 18px;margin:6px 0;margin-left:18%;font-size:.88rem;line-height:1.6;box-shadow:0 4px 15px rgba(99,102,241,.3);}
.chat-rag{background:rgba(20,40,30,.8);border:1px solid rgba(16,185,129,.25);color:#e2e8f0;padding:14px 16px;border-radius:18px 18px 18px 4px;margin:6px 0;margin-right:8%;font-size:.88rem;line-height:1.7;}
.chat-llm{background:rgba(30,30,60,.8);border:1px solid rgba(99,102,241,.2);color:#e2e8f0;padding:14px 16px;border-radius:18px 18px 18px 4px;margin:6px 0;margin-right:8%;font-size:.88rem;line-height:1.7;}

/* Badges */
.b-high{background:linear-gradient(135deg,#10b981,#059669);color:#fff;padding:3px 12px;border-radius:20px;font-size:.74rem;font-weight:600;display:inline-block;margin:4px 2px;}
.b-partial{background:linear-gradient(135deg,#f59e0b,#d97706);color:#fff;padding:3px 12px;border-radius:20px;font-size:.74rem;font-weight:600;display:inline-block;margin:4px 2px;}
.b-low{background:linear-gradient(135deg,#ef4444,#dc2626);color:#fff;padding:3px 12px;border-radius:20px;font-size:.74rem;font-weight:600;display:inline-block;margin:4px 2px;}
.b-ungrounded{background:linear-gradient(135deg,#f59e0b,#b45309);color:#fff;padding:3px 12px;border-radius:20px;font-size:.74rem;font-weight:600;display:inline-block;margin:4px 2px;}
.b-rag{background:linear-gradient(135deg,#10b981,#0d9488);color:#fff;padding:3px 12px;border-radius:20px;font-size:.74rem;font-weight:600;display:inline-block;margin:4px 2px;}

/* Citation + evidence cards */
.cite{background:rgba(99,102,241,.07);border:1px solid rgba(99,102,241,.2);border-left:3px solid #6366f1;border-radius:8px;padding:10px 14px;margin:5px 0;font-size:.8rem;}
.cite-meta{color:#818cf8;font-weight:600;font-size:.75rem;margin-bottom:4px;}
.cite-text{color:#94a3b8;font-style:italic;font-size:.78rem;}
.web-cite{background:rgba(6,182,212,.07);border:1px solid rgba(6,182,212,.2);border-left:3px solid #06b6d4;border-radius:8px;padding:10px 14px;margin:5px 0;font-size:.8rem;}
.web-cite-meta{color:#22d3ee;font-weight:600;font-size:.75rem;margin-bottom:4px;}
.web-cite-url{color:#67e8f9;font-size:.72rem;word-break:break-all;margin-bottom:4px;}
.web-cite-text{color:#94a3b8;font-style:italic;font-size:.78rem;}
.warn-low{background:rgba(239,68,68,.1);border:1px solid rgba(239,68,68,.3);border-radius:8px;padding:10px 14px;color:#fca5a5;font-size:.82rem;margin:6px 0;}
.warn-ug{background:rgba(245,158,11,.08);border:1px solid rgba(245,158,11,.3);border-radius:10px;padding:12px 16px;color:#fde68a;font-size:.83rem;margin:8px 0;}
.conf-wrap{background:rgba(255,255,255,.06);border-radius:8px;height:7px;margin:5px 0;overflow:hidden;}
.empty{color:#475569;font-size:.84rem;text-align:center;padding:28px 8px;}

/* Input */
.stTextArea>div>div>textarea{background:rgba(30,30,60,.85)!important;border:1px solid rgba(99,102,241,.3)!important;color:#e2e8f0!important;border-radius:14px!important;font-size:.9rem!important;}
.stButton>button{background:linear-gradient(135deg,#6366f1,#4f46e5)!important;color:#fff!important;border:none!important;border-radius:10px!important;font-weight:600!important;transition:all .2s!important;}
.stButton>button:hover{transform:translateY(-1px)!important;box-shadow:0 6px 20px rgba(99,102,241,.4)!important;}
.send-btn>button{border-radius:50%!important;width:44px!important;height:44px!important;font-size:1.1rem!important;padding:0!important;box-shadow:0 2px 10px rgba(99,102,241,.5)!important;}
hr{border-color:rgba(99,102,241,.15)!important;}
#MainMenu,footer,header{visibility:hidden;}
</style>
""", unsafe_allow_html=True)


# ── Session State ──────────────────────────────────────────────
def init():
    for k, v in {
        "token": None, "user": None, "page": "login",
        "messages": [], "doc_session_id": None,
        "selected_doc_ids": [], "_last_resp": None,
        "_last_web_resp": None, "app_view": "chat",
    }.items():
        if k not in st.session_state:
            st.session_state[k] = v

def cl() -> APIClient:
    return APIClient(token=st.session_state.get("token"))

def logout():
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.rerun()


# ── Auth ───────────────────────────────────────────────────────
def render_auth():
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        st.markdown('<div class="logo">🔍 Verifiable RAG</div>', unsafe_allow_html=True)
        st.markdown('<div class="sub">Enterprise Document QA · Grounded Answers · Citations · Confidence Scoring</div>', unsafe_allow_html=True)
        t1, t2 = st.tabs(["🔑 Sign In", "✨ Create Account"])
        with t1:
            with st.form("lf"):
                email = st.text_input("Email", placeholder="you@example.com")
                pw = st.text_input("Password", type="password", placeholder="••••••••")
                if st.form_submit_button("Sign In", use_container_width=True):
                    if email and pw:
                        try:
                            d = APIClient().login(email.strip(), pw)
                            st.session_state["token"] = d["access_token"]
                            st.session_state["user"] = APIClient(token=d["access_token"]).get_me()
                            st.session_state["page"] = "app"
                            st.rerun()
                        except Exception as e:
                            msg = str(e)
                            st.error("Invalid email or password." if "401" in msg or "422" in msg
                                     else "Connection error — is the backend running?")
        with t2:
            with st.form("rf"):
                uname = st.text_input("Username", placeholder="johndoe")
                email2 = st.text_input("Email", placeholder="you@example.com")
                pw2 = st.text_input("Password", type="password", placeholder="8+ chars, 1 uppercase, 1 number")
                if st.form_submit_button("Create Account", use_container_width=True):
                    if all([uname, email2, pw2]):
                        try:
                            APIClient().register(email2.strip(), uname.strip(), pw2)
                            st.success("Account created! Please sign in.")
                        except Exception as e:
                            msg = str(e)
                            st.error("Email/username already taken." if "409" in msg else
                                     "Weak password (8+ chars, 1 uppercase, 1 number)." if "422" in msg
                                     else "Registration failed: {}".format(msg))
                    else:
                        st.error("All fields are required.")


# ── Main App ───────────────────────────────────────────────────
def render_app():
    client = cl()
    user = st.session_state.get("user", {})
    selected_ids = st.session_state.get("selected_doc_ids", [])
    is_grounded = len(selected_ids) > 0

    # ── Sidebar ───────────────────────────────────────────────
    with st.sidebar:
        st.markdown('<div class="logo">🔍 Verifiable RAG</div>', unsafe_allow_html=True)
        st.markdown('<div class="sub">👤 {}</div>'.format(user.get("username", "User")),
                    unsafe_allow_html=True)

        # Grounding status pill
        if is_grounded:
            st.markdown(
                '<div style="background:rgba(16,185,129,.15);border:1px solid rgba(16,185,129,.4);border-radius:8px;padding:8px 12px;font-size:.8rem;color:#6ee7b7;margin-bottom:10px;">'
                '✅ <strong>Grounded Mode</strong><br><span style="color:#94a3b8;font-size:.74rem;">{} document(s) active — answers will be cited</span>'
                '</div>'.format(len(selected_ids)),
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div style="background:rgba(245,158,11,.1);border:1px solid rgba(245,158,11,.3);border-radius:8px;padding:8px 12px;font-size:.8rem;color:#fde68a;margin-bottom:10px;">'
                '⚠️ <strong>Ungrounded Mode</strong><br><span style="color:#94a3b8;font-size:.74rem;">No documents selected — LLM answers from training data only</span>'
                '</div>',
                unsafe_allow_html=True
            )

        st.markdown("---")

        # Upload
        st.markdown('<div class="sec">📄 Upload PDF</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("", type=["pdf"], label_visibility="collapsed")
        
        # Prevent infinite upload loop by tracking the last processed file
        if uploaded and st.session_state.get("last_uploaded_id") != uploaded.file_id:
            with st.spinner("Ingesting..."):
                try:
                    r = client.upload_document(uploaded.read(), uploaded.name)
                    # Mark as processed BEFORE rerun
                    st.session_state["last_uploaded_id"] = uploaded.file_id
                    
                    if r.get("status") == "indexed":
                        st.success("✅ Indexed! {} chunks, {} pages".format(
                            r.get("chunk_count", 0), r.get("page_count", 0)))
                    else:
                        st.warning("Status: {} — {}".format(r.get("status"), r.get("error_message", "")))
                    st.rerun()
                except Exception as e:
                    st.error("Upload failed: {}".format(e))

        st.markdown("---")

        # Document list
        st.markdown('<div class="sec">📚 Select Documents to Ground Answers</div>', unsafe_allow_html=True)
        try:
            docs = client.list_documents().get("documents", [])
        except Exception:
            docs = []

        if not docs:
            st.markdown('<div class="empty">No documents yet.<br/>Upload a PDF above to enable<br/>grounded, cited answers.</div>',
                        unsafe_allow_html=True)
        else:
            sel = []
            for doc in docs:
                status = doc.get("status", "")
                icon = {"indexed": "✅", "processing": "⏳", "failed": "❌", "pending": "🕐"}.get(status, "❓")
                c1, c2 = st.columns([5, 1])
                with c1:
                    if st.checkbox(
                        "{} **{}**".format(icon, doc["original_filename"]),
                        key="doc_{}".format(doc["id"]),
                        value=doc["id"] in selected_ids,
                        disabled=(status != "indexed"),
                        help="{} chunks · {} pages".format(doc.get("chunk_count", 0), doc.get("page_count", 0)),
                    ):
                        sel.append(doc["id"])
                with c2:
                    if st.button("🗑", key="del_{}".format(doc["id"])):
                        try:
                            client.delete_document(doc["id"])
                            st.rerun()
                        except Exception as e:
                            st.error(str(e))
            st.session_state["selected_doc_ids"] = sel
            if sel:
                st.markdown('<div style="color:#10b981;font-size:.78rem;font-weight:600;margin-top:4px;">✓ {} document(s) selected for grounding</div>'.format(len(sel)),
                            unsafe_allow_html=True)

        st.markdown("---")
        # Navigation buttons
        st.markdown('<div class="sec">📋 Views</div>', unsafe_allow_html=True)
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("💬 Chat", use_container_width=True,
                         type="primary" if st.session_state.get("app_view") == "chat" else "secondary"):
                st.session_state["app_view"] = "chat"
                st.rerun()
        with col_b:
            if st.button("📊 Analytics", use_container_width=True,
                         type="primary" if st.session_state.get("app_view") == "analytics" else "secondary"):
                st.session_state["app_view"] = "analytics"
                st.rerun()
        if st.button("📜 Chat History", use_container_width=True,
                     type="primary" if st.session_state.get("app_view") == "history" else "secondary"):
            st.session_state["app_view"] = "history"
            st.rerun()

        st.markdown("---")
        if st.button("🗑 Clear Chat", use_container_width=True):
            st.session_state["messages"] = []
            st.session_state["_last_resp"] = None
            st.session_state["_last_web_resp"] = None
            st.rerun()
        if st.button("🚪 Logout", use_container_width=True):
            logout()

    # ── Route to correct view ─────────────────────────────────
    view = st.session_state.get("app_view", "chat")
    if view == "analytics":
        render_analytics(client)
        return
    if view == "history":
        render_history(client)
        return

    # ── Main: Chat + Evidence ─────────────────────────────────
    chat_col, ev_col = st.columns([3, 2])

    with chat_col:
        st.markdown('<div class="logo" style="font-size:1.3rem;">💬 Chat</div>', unsafe_allow_html=True)
        if is_grounded:
            st.markdown('<div class="sub">Answers grounded in your selected documents — with citations and confidence scores.</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="sub" style="color:#22d3ee;">'
                '🌐 <strong>Web Search Mode</strong> — No documents selected. '
                'Answers are grounded in live web sources with URL citations. '
                'Select PDFs from the sidebar for document-specific Q&amp;A.'
                '</div>',
                unsafe_allow_html=True
            )

        # Messages
        msgs = st.session_state.get("messages", [])
        if not msgs:
            st.markdown("""
            <div class="empty" style="padding:40px 0;">
                <div style="font-size:2.5rem;">🔍</div>
                <div style="color:#6366f1;font-weight:600;margin-top:8px;">Verifiable RAG</div>
                <div style="margin-top:6px;font-size:.82rem;">
                    Select documents for <strong style="color:#10b981;">grounded answers with citations</strong>,<br>
                    or ask freely for <strong style="color:#f59e0b;">general LLM answers</strong>.
                </div>
            </div>""", unsafe_allow_html=True)

        for msg in msgs:
            if msg["role"] == "user":
                st.markdown('<div class="chat-u">🧑 {}</div>'.format(clean(msg["content"])), unsafe_allow_html=True)
            else:
                mode = msg.get("mode", "llm")
                cls = "chat-rag" if mode == "rag" else "chat-llm"
                icon = "📄" if mode == "rag" else "🤖"
                content = clean(msg["content"]).replace("\n", "<br>")
                st.markdown('<div class="{}">{} {}</div>'.format(cls, icon, content), unsafe_allow_html=True)

                if mode == "rag":
                    lbl = msg.get("confidence_label", "")
                    score = msg.get("confidence_score")
                    if lbl:
                        bcls = {"High": "b-high", "Partial": "b-partial", "Low": "b-low"}.get(lbl, "b-low")
                        icon_c = "✅" if lbl == "High" else "⚠️" if lbl == "Partial" else "🔴"
                        score_s = " · {:.0f}/100".format(score) if score is not None else ""
                        st.markdown(
                            '<span class="b-rag">📄 PDF RAG</span> '
                            '<span class="{}">{} {} Confidence{}</span>'.format(bcls, icon_c, lbl, score_s),
                            unsafe_allow_html=True
                        )
                    # Faithfulness badge
                    fs = msg.get("faithfulness_score")
                    fl = msg.get("faithfulness_label", "")
                    if fs is not None and fs >= 0 and fl:
                        fc = "#10b981" if "Faithful" in fl and "Mostly" not in fl else \
                             "#f59e0b" if "Mostly" in fl or "Partial" in fl else "#ef4444"
                        st.markdown(
                            '<span style="background:{};color:#fff;padding:3px 12px;border-radius:20px;'
                            'font-size:.74rem;font-weight:600;display:inline-block;margin:2px;">'
                            '🧪 Faithfulness: {} · {:.0f}/100</span>'.format(fc, fl, fs),
                            unsafe_allow_html=True
                        )
                    if lbl == "Low":
                        st.markdown('<div class="warn-low">⚠️ <strong>Low Confidence</strong> — Weak evidence in selected documents.</div>',
                                    unsafe_allow_html=True)
                    cites = msg.get("citations", [])
                    if cites:
                        cite_html = "".join(
                            '<span style="background:rgba(99,102,241,.15);border-radius:6px;padding:2px 8px;font-size:.74rem;color:#818cf8;margin:2px;display:inline-block;">'
                            '[{}] {} · p{}</span>'.format(i + 1, clean(c.get("doc_filename", "?")), c.get("page_number", "?"))
                            for i, c in enumerate(cites)
                        )
                        st.markdown('<div style="margin-top:4px;">' + cite_html + '</div>', unsafe_allow_html=True)

                elif mode in ("web_grounded", "web_fallback"):
                    web_cites = msg.get("web_citations", [])
                    n = len(web_cites)
                    if mode == "web_grounded" and n > 0:
                        st.markdown(
                            '<span class="b-rag" style="background:linear-gradient(135deg,#0891b2,#0e7490);">\ud83c\udf10 Web-Grounded</span> '
                            '<span style="background:rgba(6,182,212,.15);color:#22d3ee;padding:3px 10px;border-radius:12px;font-size:.73rem;font-weight:600;">{} sources searched</span>'.format(n),
                            unsafe_allow_html=True
                        )
                        # Compact inline source chips
                        chips = "".join(
                            '<a href="{url}" target="_blank" style="background:rgba(6,182,212,.12);border:1px solid rgba(6,182,212,.25);'
                            'border-radius:6px;padding:2px 8px;font-size:.72rem;color:#67e8f9;margin:2px;display:inline-block;text-decoration:none;">'
                            '[{i}] {title}</a>'.format(i=c["index"], url=c["url"], title=c["title"][:40])
                            for c in web_cites
                        )
                        st.markdown('<div style="margin-top:5px;">' + chips + '</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(
                            '<span style="background:rgba(99,102,241,.15);color:#a5b4fc;padding:3px 10px;border-radius:12px;font-size:.73rem;font-weight:600;">🤖 General Knowledge</span>',
                            unsafe_allow_html=True
                        )

        st.markdown("---")

        # Input form
        with st.form("chat_form", clear_on_submit=True):
            in_col, btn_col = st.columns([9, 1])
            with in_col:
                question = st.text_area(
                    "msg", placeholder="Message Verifiable RAG...",
                    height=68, label_visibility="collapsed", key="chat_input"
                )
            with btn_col:
                st.markdown('<div class="send-btn">', unsafe_allow_html=True)
                submitted = st.form_submit_button("↵")
                st.markdown('</div>', unsafe_allow_html=True)

            if submitted and question.strip():
                q = question.strip()
                current_ids = st.session_state.get("selected_doc_ids", [])
                use_rag = len(current_ids) > 0

                with st.spinner("Retrieving & generating..." if use_rag else "Thinking..."):
                    try:
                        msgs_list = st.session_state["messages"]
                        msgs_list.append({"role": "user", "content": q})

                        if use_rag:
                            resp = client.chat(
                                question=q,
                                document_ids=current_ids,
                                session_id=st.session_state.get("doc_session_id"),
                            )
                            st.session_state["doc_session_id"] = resp.get("session_id")
                            st.session_state["_last_resp"] = resp
                            conf = resp.get("confidence", {})
                            faith = resp.get("faithfulness") or {}
                            msgs_list.append({
                                "role": "assistant", "mode": "rag",
                                "content": resp.get("answer", ""),
                                "confidence_label": conf.get("confidence_label", ""),
                                "confidence_score": conf.get("confidence_score"),
                                "faithfulness_score": faith.get("faithfulness_score"),
                                "faithfulness_label": faith.get("faithfulness_label", ""),
                                "citations": resp.get("citations", []),
                                "retrieved_chunks": resp.get("retrieved_chunks", []),
                            })
                        else:
                            history = [{"role": m["role"], "content": m["content"]}
                                       for m in msgs_list[:-1][-20:]]
                            with st.spinner("\ud83c\udf10 Searching the web & generating cited answer..."):
                                resp = client.general_chat(q, history)
                            web_mode = resp.get("mode", "web_grounded")
                            msgs_list.append({
                                "role": "assistant",
                                "mode": web_mode,
                                "content": resp.get("answer", ""),
                                "web_citations": resp.get("web_citations", []),
                                "sources_searched": resp.get("sources_searched", 0),
                                "_web_resp": resp,
                            })
                            # Store last web response for evidence panel
                            if resp.get("web_citations"):
                                st.session_state["_last_web_resp"] = resp

                        st.session_state["messages"] = msgs_list
                        st.rerun()
                    except Exception as e:
                        st.error("Error: {}".format(e))

    # ── Evidence Panel ────────────────────────────────────────
    with ev_col:
        st.markdown('<div class="logo" style="font-size:1.3rem;">📋 Evidence</div>', unsafe_allow_html=True)

        last_pdf = st.session_state.get("_last_resp")       # last PDF RAG response
        last_web = st.session_state.get("_last_web_resp")   # last web-grounded response

        # Show whichever was most recently set — check messages to determine
        msgs_check = st.session_state.get("messages", [])
        last_mode = None
        for m in reversed(msgs_check):
            if m["role"] == "assistant":
                last_mode = m.get("mode", "")
                break

        if last_mode in ("web_grounded", "web_fallback") and last_web:
            # ── Web Evidence Panel ─────────────────────────
            web_cites = last_web.get("web_citations", [])
            n = last_web.get("sources_searched", 0)

            st.markdown(
                '<div style="background:rgba(6,182,212,.08);border:1px solid rgba(6,182,212,.25);border-radius:8px;padding:8px 14px;margin-bottom:10px;">'
                '<span style="color:#22d3ee;font-weight:700;font-size:.82rem;">🌐 Web Search Results</span>'
                '<span style="color:#94a3b8;font-size:.75rem;margin-left:8px;">{} sources found</span></div>'.format(n),
                unsafe_allow_html=True
            )

            if web_cites:
                st.markdown('<div class="sec">Web Sources (clickable)</div>', unsafe_allow_html=True)
                for c in web_cites:
                    title = c.get("title", "?")
                    url = c.get("url", "#")
                    snippet = c.get("snippet", "")[:200]
                    domain = url.split("/")[2] if url.startswith("http") else url
                    st.markdown(
                        '<div class="web-cite">'
                        '<div class="web-cite-meta">[{i}] {title}</div>'
                        '<div class="web-cite-url"><a href="{url}" target="_blank" '
                        'style="color:#67e8f9;text-decoration:none;">🔗 {domain}</a></div>'
                        '<div class="web-cite-text">"{snippet}"</div>'
                        '</div>'.format(i=c.get("index", "?"), title=title, url=url, domain=domain, snippet=snippet),
                        unsafe_allow_html=True
                    )
            else:
                st.markdown('<div style="color:#f59e0b;font-size:.82rem;">⚠️ No web sources found for this query.</div>',
                            unsafe_allow_html=True)

        elif last_mode == "rag" and last_pdf:

            conf = last_pdf.get("confidence", {})
            score = conf.get("confidence_score", 0)
            lbl = conf.get("confidence_label", "Low")
            reason = conf.get("confidence_reason", "")
            bar_color = {"High": "#10b981", "Partial": "#f59e0b", "Low": "#ef4444"}.get(lbl, "#ef4444")
            bcls = {"High": "b-high", "Partial": "b-partial", "Low": "b-low"}.get(lbl, "b-low")
            icon_c = "✅" if lbl == "High" else "⚠️" if lbl == "Partial" else "🔴"

            st.markdown('<div class="sec">Confidence Score</div>', unsafe_allow_html=True)
            st.markdown(
                '<span class="{}">{} {} · {:.0f}/100</span>'.format(bcls, icon_c, lbl, score),
                unsafe_allow_html=True
            )
            bar_pct = min(100, max(0, score))
            st.markdown(
                '<div class="conf-wrap"><div style="background:{};width:{}%;height:7px;border-radius:8px;"></div></div>'.format(bar_color, bar_pct),
                unsafe_allow_html=True
            )
            if reason:
                st.markdown('<div style="color:#94a3b8;font-size:.78rem;font-style:italic;margin-top:4px;">{}</div>'.format(reason),
                            unsafe_allow_html=True)
            if lbl == "Low":
                st.markdown('<div class="warn-low">⚠️ Weak evidence — verify independently.</div>', unsafe_allow_html=True)

            st.markdown("---")

            cites = last_pdf.get("citations", [])
            st.markdown('<div class="sec">Citations ({})</div>'.format(len(cites)), unsafe_allow_html=True)
            if cites:
                for i, c in enumerate(cites, 1):
                    st.markdown(
                        '<div class="cite"><div class="cite-meta">[{}] {} · Page {} · Chunk {}</div>'
                        '<div class="cite-text">"{}"</div></div>'.format(
                            i, clean(c.get("doc_filename", "?")), c.get("page_number", "?"),
                            c.get("chunk_index", "?"), clean(c.get("text_snippet", ""))[:180]
                        ), unsafe_allow_html=True
                    )
            else:
                st.markdown('<div style="color:#475569;font-size:.82rem;">No citations for this answer.</div>',
                            unsafe_allow_html=True)

            st.markdown("---")

            chunks = last_pdf.get("retrieved_chunks", [])
            with st.expander("🔎 Retrieved Chunks ({})".format(len(chunks)), expanded=False):
                for i, ch in enumerate(chunks, 1):
                    section = (" · " + ch.get("section_header", "")) if ch.get("section_header") else ""
                    st.markdown(
                        '<div class="cite"><div class="cite-meta">#{} · {} · Page {} · Score {:.3f}{}</div>'
                        '<div class="cite-text">{}</div></div>'.format(
                            i, clean(ch.get("filename", "?")), ch.get("page_number", "?"),
                            ch.get("score", 0), clean(section), clean(ch.get("text", ""))[:300]
                        ), unsafe_allow_html=True
                    )

            st.markdown("---")
            m1, m2, m3 = st.columns(3)
            with m1: st.metric("Sources", last_pdf.get("sources_found", 0))
            with m2: st.metric("Citations", len(cites))
            with m3: st.metric("Confidence", "{:.0f}%".format(score))

        else:
            st.markdown("""
            <div class="empty">
                <div style="font-size:2rem;">📋</div>
                <div style="margin-top:6px;font-size:.82rem;">
                    Ask a question to see sources<br>and evidence here.
                </div>
            </div>""", unsafe_allow_html=True)


# ── Analytics Dashboard ────────────────────────────────────────
def render_analytics(client):
    st.markdown('<div class="logo" style="font-size:1.5rem;">📊 Analytics Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub">Your query statistics and answer quality metrics.</div>', unsafe_allow_html=True)
    st.markdown("---")

    try:
        data = client.get_analytics_dashboard()
    except Exception as e:
        st.error("Could not load analytics: {}".format(e))
        return

    if data.get("total_queries", 0) == 0:
        st.markdown("""
        <div class="empty" style="padding:60px 0;">
            <div style="font-size:3rem;">📊</div>
            <div style="color:#6366f1;font-weight:600;margin-top:12px;font-size:1.1rem;">No data yet</div>
            <div style="margin-top:8px;font-size:.85rem;color:#94a3b8;">
                Ask some questions in Chat mode to see analytics here.
            </div>
        </div>""", unsafe_allow_html=True)
        return

    # ── KPI row ────────────────────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Queries", data["total_queries"])
    k2.metric("Chat Sessions", data["total_sessions"])
    k3.metric("Total Messages", data["total_messages"])
    avg_c = data.get("avg_confidence_score")
    avg_f = data.get("avg_faithfulness_score")
    k4.metric("Avg Confidence", "{:.0f}/100".format(avg_c) if avg_c else "—")
    k5.metric("Avg Faithfulness", "{:.0f}/100".format(avg_f) if avg_f else "—")

    st.markdown("---")
    col1, col2 = st.columns(2)

    # ── Mode breakdown ─────────────────────────────────────────
    with col1:
        st.markdown('<div class="sec">Query Mode Breakdown</div>', unsafe_allow_html=True)
        mode_map = {"rag": "📄 PDF RAG", "web_grounded": "🌐 Web Grounded", "web_fallback": "⚠️ Web Fallback"}
        mode_data = data.get("mode_breakdown", {})
        if mode_data:
            for mode, count in mode_data.items():
                label = mode_map.get(mode, mode)
                pct = int(count / data["total_queries"] * 100)
                st.markdown(
                    '<div style="margin:6px 0;">'
                    '<span style="color:#e2e8f0;font-size:.85rem;">{} — {} queries ({}%)</span>'
                    '<div style="background:rgba(99,102,241,.15);border-radius:6px;height:8px;margin-top:3px;">'
                    '<div style="background:#6366f1;width:{}%;height:8px;border-radius:6px;"></div>'
                    '</div></div>'.format(label, count, pct, pct),
                    unsafe_allow_html=True
                )

    # ── Confidence distribution ────────────────────────────────
    with col2:
        st.markdown('<div class="sec">Confidence Distribution</div>', unsafe_allow_html=True)
        conf_data = data.get("confidence_distribution", {})
        conf_colors = {"High": "#10b981", "Partial": "#f59e0b", "Low": "#ef4444"}
        if conf_data:
            total_c = sum(conf_data.values())
            for lbl, count in conf_data.items():
                color = conf_colors.get(lbl, "#6366f1")
                pct = int(count / total_c * 100) if total_c else 0
                st.markdown(
                    '<div style="margin:6px 0;">'
                    '<span style="color:#e2e8f0;font-size:.85rem;">{} — {} ({}%)</span>'
                    '<div style="background:rgba(255,255,255,.06);border-radius:6px;height:8px;margin-top:3px;">'
                    '<div style="background:{};width:{}%;height:8px;border-radius:6px;"></div>'
                    '</div></div>'.format(lbl, count, pct, color, pct),
                    unsafe_allow_html=True
                )
        else:
            st.markdown('<div style="color:#475569;font-size:.82rem;">No PDF RAG queries yet.</div>', unsafe_allow_html=True)

    st.markdown("---")
    col3, col4 = st.columns(2)

    # ── Faithfulness distribution ──────────────────────────────
    with col3:
        st.markdown('<div class="sec">🧪 Faithfulness Distribution</div>', unsafe_allow_html=True)
        faith_data = data.get("faithfulness_distribution", {})
        if faith_data:
            total_f = sum(faith_data.values())
            faith_colors = {"Faithful": "#10b981", "Mostly Faithful": "#34d399", "Partial": "#f59e0b",
                            "Mostly Hallucinated": "#f97316", "Hallucinated": "#ef4444"}
            for lbl, count in faith_data.items():
                color = faith_colors.get(lbl, "#6366f1")
                pct = int(count / total_f * 100) if total_f else 0
                st.markdown(
                    '<div style="margin:6px 0;">'
                    '<span style="color:#e2e8f0;font-size:.85rem;">{} — {} ({}%)</span>'
                    '<div style="background:rgba(255,255,255,.06);border-radius:6px;height:8px;margin-top:3px;">'
                    '<div style="background:{};width:{}%;height:8px;border-radius:6px;"></div>'
                    '</div></div>'.format(lbl, count, pct, color, pct),
                    unsafe_allow_html=True
                )
        else:
            st.markdown('<div style="color:#475569;font-size:.82rem;">No faithfulness data yet.</div>', unsafe_allow_html=True)

    # ── Daily activity ─────────────────────────────────────────
    with col4:
        st.markdown('<div class="sec">📅 Queries Last 7 Days</div>', unsafe_allow_html=True)
        daily = data.get("queries_per_day", [])
        if daily:
            import pandas as pd
            df = pd.DataFrame(daily)
            df["date"] = pd.to_datetime(df["date"])
            st.bar_chart(df.set_index("date")["count"], use_container_width=True)
        else:
            st.markdown('<div style="color:#475569;font-size:.82rem;">No activity in last 7 days.</div>', unsafe_allow_html=True)

    # ── Recent queries table ───────────────────────────────────
    st.markdown("---")
    st.markdown('<div class="sec">🕐 Recent Queries</div>', unsafe_allow_html=True)
    recent = data.get("recent_queries", [])
    if recent:
        for q in recent:
            mode_icon = {"rag": "📄", "web_grounded": "🌐", "web_fallback": "⚠️"}.get(q["mode"], "❓")
            conf_col = {"High": "#10b981", "Partial": "#f59e0b", "Low": "#ef4444"}.get(q.get("confidence_label", ""), "#6366f1")
            st.markdown(
                '<div class="cite" style="margin-bottom:6px;">'
                '<div style="display:flex;justify-content:space-between;align-items:center;">'
                '<span style="color:#e2e8f0;font-size:.85rem;">{} {}</span>'
                '<div>'
                '<span style="color:{};font-size:.74rem;font-weight:600;margin-right:8px;">{}</span>'
                '<span style="color:#94a3b8;font-size:.72rem;">{}</span>'
                '</div></div></div>'.format(
                    mode_icon, clean(q["question"]),
                    conf_col, q.get("confidence_label", ""),
                    q.get("created_at", "")[:16].replace("T", " ")
                ),
                unsafe_allow_html=True
            )


# ── Chat History ───────────────────────────────────────────────
def render_history(client):
    st.markdown('<div class="logo" style="font-size:1.5rem;">📜 Chat History</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub">Browse past sessions and export as PDF reports.</div>', unsafe_allow_html=True)
    st.markdown("---")

    try:
        sessions = client.list_sessions()
    except Exception as e:
        st.error("Could not load sessions: {}".format(e))
        return

    if not sessions:
        st.markdown("""
        <div class="empty" style="padding:60px 0;">
            <div style="font-size:3rem;">📜</div>
            <div style="color:#6366f1;font-weight:600;margin-top:12px;font-size:1.1rem;">No history yet</div>
            <div style="margin-top:8px;font-size:.85rem;color:#94a3b8;">
                Your PDF Q&A sessions will appear here automatically.
            </div>
        </div>""", unsafe_allow_html=True)
        return

    for sess in sessions:
        sid = sess["id"]
        title = clean(sess.get("title", "Untitled Session"))
        created = sess.get("created_at", "")[:16].replace("T", " ")
        updated = sess.get("updated_at", "")[:16].replace("T", " ")
        msg_count = sess.get("message_count", 0)

        with st.expander("💬 {} — {} messages · {}".format(title[:60], msg_count, updated)):
            col_info, col_btn = st.columns([4, 1])
            with col_info:
                st.markdown(
                    '<div style="color:#94a3b8;font-size:.78rem;">Created: {} · Session #{}</div>'.format(created, sid),
                    unsafe_allow_html=True
                )
            with col_btn:
                # PDF Export button
                if st.button("⬇️ PDF", key="export_{}".format(sid)):
                    try:
                        with st.spinner("Generating PDF..."):
                            pdf_bytes = client.export_session_pdf(sid)
                        st.download_button(
                            label="📥 Download Report",
                            data=pdf_bytes,
                            file_name="session_{}.pdf".format(sid),
                            mime="application/pdf",
                            key="dl_{}".format(sid),
                        )
                    except Exception as e:
                        st.error("Export failed: {}".format(e))

            # Preview messages
            try:
                msgs = client.get_session_messages(sid)
                for m in msgs[:6]:
                    role_icon = "🧑" if m["role"] == "user" else "🤖"
                    content_preview = clean(m.get("content", ""))[:150]
                    if m["role"] == "user":
                        st.markdown(
                            '<div style="background:rgba(99,102,241,.1);border-radius:8px;padding:8px 12px;margin:4px 0;font-size:.82rem;">'
                            '{} <strong>You:</strong> {}</div>'.format(role_icon, content_preview),
                            unsafe_allow_html=True
                        )
                    else:
                        conf_lbl = m.get("confidence_label", "")
                        faith_lbl = m.get("faithfulness_label", "")
                        badge = ""
                        if conf_lbl:
                            cc = {"High": "#10b981", "Partial": "#f59e0b", "Low": "#ef4444"}.get(conf_lbl, "#6366f1")
                            badge += '<span style="background:{};color:#fff;padding:2px 7px;border-radius:10px;font-size:.7rem;margin-left:6px;">{}</span>'.format(cc, conf_lbl)
                        if faith_lbl:
                            badge += '<span style="background:#6366f1;color:#fff;padding:2px 7px;border-radius:10px;font-size:.7rem;margin-left:4px;">🧪 {}</span>'.format(faith_lbl)
                        st.markdown(
                            '<div style="background:rgba(16,185,129,.06);border-radius:8px;padding:8px 12px;margin:4px 0;font-size:.82rem;">'
                            '{} <strong>Assistant:</strong> {}{}</div>'.format(role_icon, content_preview, badge),
                            unsafe_allow_html=True
                        )
                if len(msgs) > 6:
                    st.markdown('<div style="color:#475569;font-size:.78rem;">… and {} more messages</div>'.format(len(msgs) - 6), unsafe_allow_html=True)
            except Exception:
                pass


# ── Entry ──────────────────────────────────────────────────────
def main():
    init()
    if st.session_state.get("token") and not st.session_state.get("user"):
        try:
            st.session_state["user"] = cl().get_me()
            st.session_state["page"] = "app"
        except Exception:
            st.session_state["token"] = None
            st.session_state["page"] = "login"

    if st.session_state.get("page") == "app" and st.session_state.get("token"):
        render_app()
    else:
        render_auth()

if __name__ == "__main__":
    main()
