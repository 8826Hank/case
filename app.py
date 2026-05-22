import os
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

import streamlit as st
from dotenv import load_dotenv
import pandas as pd

# Project modules
from agent_apiver import Agent
from mem_lib.short_term import ShortTermMem
from mem_lib.intermediate_term_apiver import IntermediateTermMem
from tasks_mem import summarize_task, promote_task
from mem_worker import BackgroundMemWorker, MemTask  # for async memory jobs

# Neo4j
from neo4j import GraphDatabase, basic_auth


# Basic config: collapse Sidebar by default
st.set_page_config(
    page_title="Chat",
    layout="wide",
    initial_sidebar_state="collapsed",
)
load_dotenv()

# Theme state (default = dark)
if "theme" not in st.session_state:
    st.session_state.theme = "dark"  # default theme

# Memory job configuration (same as main_apiver)
MEMORY_THRESHOLD = 3   # summarize to intermediate memory every N chats
KG_THRESHOLD = 5      # run DUF + convert to KG every N chats
SUMM_NUM = 4           # how many recent short-term items to summarize
POOL_SIZE = 3          # intermediate pool size
STRICT_MEMORY = False  # if True, wait for must-finish tasks (we keep False in UI)

# Conversation counter (for thresholds)
if "conversation_count" not in st.session_state:
    st.session_state.conversation_count = 0


def get_theme_css(theme: str) -> str:
    """Return CSS string for the given theme name."""
    if theme == "dark":
        # Dark theme (similar to original Streamlit dark)
        root_vars = """
        :root {
            --main-bg: #0e1117;
            --sidebar-bg: #111827;
            --input-bg: #1f2933;
            --text-color: #f9fafb;
            --border-color: #374151;
        }
        """
    elif theme == "white":
        # Pure white theme
        root_vars = """
        :root {
            --main-bg: #ffffff;
            --sidebar-bg: #f5f5f5;
            --input-bg: #f8f8f8;
            --text-color: #111111;
            --border-color: #dddddd;
        }
        """
    else:
        # Light beige theme (default)
        root_vars = """
        :root {
            --main-bg: #f8f5e9;
            --sidebar-bg: #f2ebd8;
            --input-bg: #f3efe1;
            --text-color: #222222;
            --border-color: #d8cfb5;
        }
        """

    css = f"""
    <style>
        {root_vars}

        /* Global background and text */
        html, body,
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"],
        [data-testid="stToolbar"] {{
            background-color: var(--main-bg) !important;
            color: var(--text-color) !important;
        }}

        /* Sidebar background */
        [data-testid="stSidebar"] {{
            background-color: var(--sidebar-bg) !important;
            color: var(--text-color) !important;
        }}

        /* Top decoration bar */
        [data-testid="stDecoration"] {{
            background: var(--main-bg) !important;
        }}

        /* Titles / text */
        h1, h2, h3, h4, h5, h6,
        p, span, label, div {{
            color: var(--text-color) !important;
        }}

        /* Bottom bar that holds the chat input */
        [data-testid="stBottomBlockContainer"] {{
            background-color: var(--main-bg) !important;
            border-top: 1px solid var(--border-color);
        }}

        /* ===== Chat input area ===== */

        /* Outer pill container */
        [data-testid="stChatInput"] > div {{
            background-color: var(--input-bg) !important;
            border-radius: 999px !important;
            border: 1px solid var(--border-color) !important;
        }}

        /* Inner wrapper */
        [data-testid="stChatInput"] > div > div {{
            background-color: var(--input-bg) !important;
        }}

        /* Textarea */
        [data-testid="stChatInput"] textarea {{
            background-color: var(--input-bg) !important;
            color: var(--text-color) !important;
            caret-color: var(--text-color) !important;
        }}

        /* Placeholder text (cross-browser) */
        [data-testid="stChatInput"] textarea::placeholder {{
            color: var(--text-color) !important;
            opacity: 0.6 !important;
        }}

        [data-testid="stChatInput"] textarea::-webkit-input-placeholder {{
            color: var(--text-color) !important;
            opacity: 0.6 !important;
        }}

        [data-testid="stChatInput"] textarea:-ms-input-placeholder {{
            color: var(--text-color) !important;
            opacity: 0.6 !important;
        }}

        [data-testid="stChatInput"] textarea::-ms-input-placeholder {{
            color: var(--text-color) !important;
            opacity: 0.6 !important;
        }}

        /* Send button */
        [data-testid="stChatInput"] button {{
            background-color: var(--input-bg) !important;
            color: var(--text-color) !important;
            border-radius: 999px !important;
            border: 0 !important;
        }}
    </style>
    """
    return css


# Apply theme CSS based on current state
st.markdown(get_theme_css(st.session_state.theme), unsafe_allow_html=True)

MEM_DIR = Path("mem_queue")
SHORT_MEM_PATH = MEM_DIR / "short_term_mem.json"
INTER_MEM_PATH = MEM_DIR / "intermediate_term_mem.json"


@st.cache_resource(show_spinner=False)
def get_mem_worker() -> BackgroundMemWorker:
    """Create and cache a BackgroundMemWorker."""
    worker = BackgroundMemWorker()
    worker.start()
    return worker


mem_worker = get_mem_worker()


def maybe_enqueue_memory_jobs(conversation_count: int) -> None:
    """Enqueue summarize/promote jobs based on thresholds (same logic as main_apiver)."""
    jobs: list[MemTask] = []

    # Short-term -> Intermediate summarization
    if conversation_count % MEMORY_THRESHOLD == 0:
        job = MemTask(
            name=f"summarize@{conversation_count}",
            fn=summarize_task(fetch_size=SUMM_NUM, pool_size=POOL_SIZE, verbose=False),
            must_finish=False,
        )
        mem_worker.submit(job)
        jobs.append(job)

    # Intermediate -> KG (DUF + convert2graph)
    if conversation_count % KG_THRESHOLD == 0:
        job = MemTask(
            name=f"promote@{conversation_count}",
            fn=promote_task(punishment=1, verbose=False),
            must_finish=False,
        )
        mem_worker.submit(job)
        jobs.append(job)

    # In strict mode, optionally wait for must-finish tasks (we keep it False in UI)
    if STRICT_MEMORY:
        for j in jobs:
            if j.must_finish:
                j.done.wait()
                if j.exc:
                    raise j.exc


# Utilities
def truncate(text: str, n: int = 50) -> str:
    """Return a truncated string with ellipsis if it exceeds n characters."""
    if not isinstance(text, str):
        text = str(text)
    return text if len(text) <= n else text[: n - 1] + "…"


def load_short_term(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load short-term memory items (raw conversation snippets)."""
    try:
        stm = ShortTermMem()
        data = stm.load()
        if isinstance(data, list):
            return data[-limit:] if (limit and len(data) > limit) else data
    except Exception:
        pass
    if SHORT_MEM_PATH.exists():
        try:
            data = json.loads(SHORT_MEM_PATH.read_text(encoding="utf-8"))
            return data[-limit:] if (limit and len(data) > limit) else data
        except Exception:
            return []
    return []


def load_intermediate() -> List[Dict[str, Any]]:
    """Load intermediate memory items (summaries/scores/embeddings)."""
    try:
        inter = IntermediateTermMem()
        data = inter.load()
        return data or []
    except Exception:
        if INTER_MEM_PATH.exists():
            try:
                return json.loads(INTER_MEM_PATH.read_text(encoding="utf-8"))
            except Exception:
                return []
        return []


@st.cache_resource(show_spinner=False)
def get_neo4j_driver():
    """Create and cache a Neo4j driver instance; return None if not configured or unreachable."""
    url = os.getenv("NEO4J_URL")
    user = os.getenv("NEO4J_USER")
    pwd = os.getenv("NEO4J_PASSWORD")
    if not (url and user and pwd):
        return None
    try:
        driver = GraphDatabase.driver(url, auth=basic_auth(user, pwd))
        with driver.session() as s:
            s.run("RETURN 1 AS ok").single()
        return driver
    except Exception:
        return None


def fetch_neo4j_chore_nodes(limit: int = 10) -> List[Dict[str, Any]]:
    """
    Fetch recent Chore nodes along with adjacent feature nodes.
    Uses an undirected pattern (c)-[r]-(f) to collect any neighboring node.
    """
    driver = get_neo4j_driver()
    if driver is None:
        return []

    CYPHER = """
    MATCH (c:Chore)
    WITH c
    ORDER BY c.chore_index DESC
    LIMIT $limit
    OPTIONAL MATCH (c)-[r]-(f)
    WITH c, collect({
      rel: type(r),
      dir: CASE WHEN startNode(r)=c THEN 'out' ELSE 'in' END,
      labels: labels(f),
      props: properties(f)
    }) AS features
    RETURN {
      id: c.id,
      text: c.text,
      score: c.score,
      timestamp: c.timestamp,
      frequency: c.frequency,
      chore_index: c.chore_index,
      features: features
    } AS row
    """
    try:
        with driver.session() as s:
            result = s.run(CYPHER, limit=limit)
            return [rec["row"] for rec in result]
    except Exception:
        return []


def run_summarize(fetch_size: int, pool_size: int) -> str:
    """Synchronously summarize recent short-term memory into intermediate memory."""
    job = summarize_task(fetch_size=fetch_size, pool_size=pool_size, verbose=True)
    try:
        job()
        return "✅ 已將近期短期記憶摘要至中期記憶。"
    except Exception as e:
        return f"❌ Summarize 失敗：{e}"


def run_promote(punishment: int = 1) -> str:
    """Synchronously promote one intermediate memory into Neo4j using DUF selection."""
    job = promote_task(punishment=punishment, verbose=True)
    try:
        job()
        return "✅ 已執行 DUF promote → 寫入 Neo4j，並從中期記憶刪除。"
    except Exception as e:
        return f"❌ Promote 失敗：{e}"


# Session state initialization
if "agent" not in st.session_state:
    st.session_state.agent = Agent(use_memory=True)
if "history" not in st.session_state:
    st.session_state.history = []  # list of (role, content)


# Sidebar: all non-chat features (collapsible)
with st.sidebar:
    st.header("🧠 記憶儀表板")

    # Theme selector
    st.markdown("---")
    st.subheader("🎨 主題 Theme")

    label_map = {
        "淺色（米白）": "light",
        "黑色": "dark",
        "白色": "white",
    }
    labels = list(label_map.keys())
    current_label = next(k for k, v in label_map.items() if v == st.session_state.theme)
    selected_label = st.radio("選擇主題", labels, index=labels.index(current_label))

    if label_map[selected_label] != st.session_state.theme:
        st.session_state.theme = label_map[selected_label]
        st.rerun()

    st.markdown("---")

    # Short-term memory section
    with st.expander("短期記憶 (Short-term)", expanded=False):
        short_limit = st.slider("顯示最近 N 則對話", 5, 100, 15, 5, key="short_limit")
        short_data = load_short_term(limit=short_limit)
        if short_data:
            for idx, item in enumerate(reversed(short_data), start=1):
                role = item.get("role", "user")
                content = item.get("content") or item.get("text") or str(item)
                st.markdown(f"- {idx}. **{role}**：{truncate(content, 80)}")
        else:
            st.info("目前沒有短期記憶或尚未產生。")

    # Intermediate memory section
    with st.expander("中期記憶 (Intermediate)", expanded=False):
        inter_data = load_intermediate()
        if inter_data:
            top_k = st.slider(
                "顯示前 K 則（按 score 排序）",
                min_value=3,
                max_value=min(30, len(inter_data)),
                value=min(10, len(inter_data)),
                step=1,
                key="inter_k",
            )
            for i, m in enumerate(inter_data[:top_k], start=1):
                st.markdown(
                    f"**#{i}**  \n"
                    f"- 摘要：{m.get('summary','')}  \n"
                    f"- 分數：`{m.get('score', 0.0):.2f}`｜頻率：`{m.get('frequency', 0)}`  \n"
                    f"- 時間：{m.get('timestamp','')}"
                )
            # Score bar chart
            df_score = pd.DataFrame({
                "summary": [truncate(m.get("summary",""), 60) for m in inter_data],
                "score": [float(m.get("score", 0.0)) for m in inter_data]
            })
            if not df_score.empty:
                st.bar_chart(df_score.set_index("summary"))
        else:
            st.info("目前沒有中期記憶。")

    # Neo4j section: Chore nodes
    with st.expander("Neo4j：知識圖 (Chore)", expanded=False):
        neo_limit = st.slider("顯示最近 N 個 Chore", 5, 50, 10, 5, key="neo_limit")
        neo_rows = fetch_neo4j_chore_nodes(limit=neo_limit)
        if not get_neo4j_driver():
            st.warning("尚未連上 Neo4j（請檢查 NEO4J_URL / USER / PASSWORD）。")
        elif neo_rows:
            for row in neo_rows:
                st.markdown(
                    f"**Chore #{row.get('chore_index','?')}**  \n"
                    f"- 內容：{row.get('text','')}  \n"
                    f"- 分數：`{row.get('score', 0.0)}`｜頻率：`{row.get('frequency', 0)}`  \n"
                    f"- 時間：{row.get('timestamp','')}"
                )
                feats = row.get("features") or []
                if feats:
                    with st.expander("🔎 關聯特徵 (features)"):
                        for f in feats:
                            labels = f.get("labels") or []
                            props = f.get("props") or {}
                            readable = props.get("name") or props.get("text") or props.get("id") or str(props)
                            rel = f.get("rel") or "RELATED"
                            direction = "→" if f.get("dir") == "out" else "←"
                            pretty_label = labels[0] if labels else "Node"
                            st.write(f"- {direction} **{rel}** {pretty_label}: {readable}")
        else:
            st.info("Neo4j 目前沒有 Chore 節點，或尚未跑 promote。")

    # Memory operations
    with st.expander("🛠️ 記憶操作", expanded=False):
        st.markdown("**Summarize：短期 → 中期**")
        fs = st.number_input("最近短期取樣（fetch_size）", 3, 50, 5, 1, key="fs")
        ps = st.number_input("中期池大小（pool_size）", 3, 50, 5, 1, key="ps")
        if st.button("執行 Summarize", use_container_width=True):
            with st.spinner("正在摘要近期短期記憶…"):
                msg = run_summarize(fetch_size=fs, pool_size=ps)
            st.toast(msg)
            st.rerun()

        st.markdown("---")
        st.markdown("**Promote：中期 → Neo4j（DUF）**")
        punish = st.number_input("DUF 懲罰值（punishment）", 0, 10, 1, 1, key="punish")
        if st.button("執行 Promote", type="primary", use_container_width=True):
            with st.spinner("正在選擇最佳中期記憶並寫入 Neo4j…"):
                msg = run_promote(punishment=punish)
            st.toast(msg)
            st.rerun()

    st.caption("💡 需要時點左上角箭頭可展開/收合 Sidebar。")


# Main area: chat-only view
st.title("💬 Chatbot")

# Render message history
for role, content in st.session_state.history:
    with st.chat_message("user" if role == "user" else "assistant"):
        st.write(content)

# Chat input
user_msg = st.chat_input("輸入訊息…")
if user_msg:
    # Increase conversation counter (used for thresholds)
    st.session_state.conversation_count += 1

    st.session_state.history.append(("user", user_msg))
    with st.chat_message("user"):
        st.write(user_msg)

    with st.chat_message("assistant"):
        with st.spinner("思考中…"):
            try:
                reply = st.session_state.agent.run(user_msg, verbose=False, write_back=True)
            except Exception as e:
                reply = f"（執行錯誤）{e}"
            st.session_state.history.append(("assistant", reply))
            st.write(reply)

    # Enqueue background memory jobs (same as main_apiver flow)
    maybe_enqueue_memory_jobs(st.session_state.conversation_count)
