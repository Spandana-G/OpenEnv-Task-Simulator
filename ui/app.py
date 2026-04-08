"""
OpenEnv Real-World Task Environment — Streamlit UI
==================================================
Interactive interface to:
- Select and interact with tasks manually
- Run an AI agent across all tasks
- Visualize rewards, progress, and action logs
"""

import sys
import os
import json
import openai
import streamlit as st
import pandas as pd

# ── Path bootstrap so imports work from /ui/ ─────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from env.environment import RealWorldEnv

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="OpenEnv | Real-World Tasks",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ---------- global ---------- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #0f172a 0%, #1e293b 100%);
    color: #e2e8f0;
}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] label {
    color: #e2e8f0 !important;
}

/* ---------- metric cards ---------- */
[data-testid="stMetricValue"] { font-size: 2rem; font-weight: 700; }

/* ---------- badges ---------- */
.badge-done   { background:#22c55e; color:#fff; padding:3px 10px; border-radius:12px; font-size:.8rem; font-weight:600; }
.badge-active { background:#f59e0b; color:#fff; padding:3px 10px; border-radius:12px; font-size:.8rem; font-weight:600; }
.badge-reset  { background:#6366f1; color:#fff; padding:3px 10px; border-radius:12px; font-size:.8rem; font-weight:600; }

/* ---------- log entry ---------- */
.log-entry {
    background:#1e293b; color:#e2e8f0;
    padding: 8px 14px; border-radius: 8px;
    margin-bottom: 6px; font-size:.85rem;
    border-left: 3px solid #6366f1;
}
.log-ok   { border-left-color: #22c55e; }
.log-err  { border-left-color: #ef4444; }
.log-done { border-left-color: #a855f7; }

/* ---------- section headers ---------- */
.section-title {
    font-size: 1.1rem; font-weight: 600;
    color: #6366f1; margin-bottom: 6px;
    border-bottom: 1px solid #e2e8f0; padding-bottom: 4px;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
TASK_LABELS = {
    "email_triage":    "📧  Email Triage (Easy)",
    "data_cleaning":   "🧹  Data Cleaning (Medium)",
    "customer_support":"🎧  Customer Support (Hard)",
}

TASK_IDS = list(TASK_LABELS.keys())

DIFFICULTY_COLORS = {
    "email_triage":    "#22c55e",
    "data_cleaning":   "#f59e0b",
    "customer_support":"#ef4444",
}

# ─────────────────────────────────────────────────────────────────────────────
# Session-state bootstrap
# ─────────────────────────────────────────────────────────────────────────────
def _reset_session(task_id: str):
    env: RealWorldEnv = st.session_state.env
    obs = env.reset(task_id)
    st.session_state.obs            = obs
    st.session_state.task_id        = task_id
    st.session_state.step_logs      = []
    st.session_state.reward_history = []
    st.session_state.cumulative_score = 0.0
    st.session_state.is_done        = False
    st.session_state.agent_results  = None

def _init_state():
    if "env" not in st.session_state:
        st.session_state.env = RealWorldEnv()
    if "task_id" not in st.session_state:
        _reset_session("email_triage")

_init_state()

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌍 OpenEnv")
    st.markdown("**Real-World Task Environment**")
    st.divider()

    selected_label = st.selectbox(
        "Select Task",
        options=list(TASK_LABELS.values()),
        index=TASK_IDS.index(st.session_state.task_id),
        key="task_selector",
    )
    new_task_id = TASK_IDS[list(TASK_LABELS.values()).index(selected_label)]

    if new_task_id != st.session_state.task_id:
        _reset_session(new_task_id)
        st.rerun()

    st.divider()

    if st.button("🔄  Reset Episode", use_container_width=True):
        _reset_session(st.session_state.task_id)
        st.rerun()

    st.divider()
    st.markdown("#### ⚙️ Agent Config")
    hf_token_input = st.text_input(
        "API Key (HF_TOKEN / OpenAI)",
        value=os.environ.get("HF_TOKEN", os.environ.get("OPENAI_API_KEY", "")),
        type="password",
        help="Provide your OpenAI or HF token. Leave blank to use mock responses.",
    )
    st.divider()

    # Status
    done_flag = st.session_state.is_done
    badge_class = "badge-done" if done_flag else "badge-active"
    badge_text  = "Episode Done ✓" if done_flag else "Running…"
    st.markdown(f"**Current Step:** {len(st.session_state.reward_history)}")
    st.markdown(f"**Score:** {st.session_state.cumulative_score:.3f}")
    st.markdown(f"<span class='{badge_class}'>{badge_text}</span>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
task_color = DIFFICULTY_COLORS[st.session_state.task_id]
st.markdown(
    f"<h1 style='margin-bottom:0'>🌍 OpenEnv  "
    f"<span style='font-size:.6em; color:{task_color}'>"
    f"{TASK_LABELS[st.session_state.task_id]}</span></h1>",
    unsafe_allow_html=True,
)
st.markdown("*An interactive environment for evaluating AI agents on real-world tasks.*")
st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────
tab_manual, tab_agent, tab_viz = st.tabs(["🕹️  Manual Mode", "🤖  AI Agent Mode", "📊  Visualizations"])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — MANUAL MODE
# ═══════════════════════════════════════════════════════════════════════════════
with tab_manual:
    col_obs, col_action = st.columns([1, 1], gap="large")

    # ── Observation ──────────────────────────────────────────────────────────
    with col_obs:
        st.markdown('<p class="section-title">📋 Current Observation</p>', unsafe_allow_html=True)
        obs = st.session_state.obs

        st.info(f"**Instruction:** {obs.instruction}")

        with st.expander("📦 Observation Data (JSON)", expanded=True):
            st.json(obs.data)

        if obs.history:
            with st.expander(f"📜 Action History ({len(obs.history)} steps)"):
                st.json(obs.history)

    # ── Action Input ─────────────────────────────────────────────────────────
    with col_action:
        st.markdown('<p class="section-title">🎮 Take an Action</p>', unsafe_allow_html=True)

        task_id = st.session_state.task_id
        action_dict = {}

        if task_id == "email_triage":
            st.markdown("Fill in the classification for one email:")
            # Derive available email IDs from remaining inbox
            inbox = obs.data.get("inbox", []) if isinstance(obs.data, dict) else []
            email_ids = [e["id"] for e in inbox] if inbox else []

            if email_ids:
                selected_email_id = st.selectbox("Email ID", email_ids)
                # Show email preview
                email_obj = next((e for e in inbox if e["id"] == selected_email_id), None)
                if email_obj:
                    st.markdown(
                        f"> **From:** {email_obj['sender']}  \n"
                        f"> **Subject:** {email_obj['subject']}  \n"
                        f"> {email_obj['body']}"
                    )
                category = st.selectbox("Category", ["SPAM", "SUPPORT", "SALES", "URGENT"])
                priority  = st.selectbox("Priority",  ["LOW", "MEDIUM", "HIGH"])
                action_dict = {
                    "action_type": "classify",
                    "payload": {"email_id": selected_email_id, "category": category, "priority": priority},
                }
            else:
                st.success("All emails have been classified! 🎉")

        elif task_id == "data_cleaning":
            st.markdown("Submit a cleaned version of a row:")
            rows = obs.data.get("rows_to_clean", []) if isinstance(obs.data, dict) else []
            row_ids = [r["id"] for r in rows] if rows else []

            if row_ids:
                selected_row_id = st.selectbox("Row ID", row_ids)
                row_obj = next((r for r in rows if r["id"] == selected_row_id), None)
                if row_obj:
                    st.markdown(f"**Raw row:** `{row_obj}`")

                clean_name = st.text_input("Cleaned Name (e.g. 'Jane Smith')", value="")
                clean_dob  = st.text_input("Date of Birth (YYYY-MM-DD)", value="")
                clean_phone = st.text_input("Phone (digits only, e.g. '9876543210')", value="")
                action_dict = {
                    "action_type": "clean",
                    "payload": {
                        "id": selected_row_id,
                        "cleaned_row": {
                            "name": clean_name,
                            "date_of_birth": clean_dob,
                            "phone": clean_phone,
                        },
                    },
                }
            else:
                st.success("All rows have been cleaned! 🎉")

        elif task_id == "customer_support":
            ticket = obs.data if isinstance(obs.data, dict) else {}
            st.markdown(f"**Ticket ID:** `{ticket.get('ticket_id','—')}`  |  **Customer Type:** `{ticket.get('customer_type','—')}`")

            with st.expander("📜 Chat Transcript", expanded=True):
                for msg in ticket.get("chat_transcript", []):
                    role_icon = "👤" if msg["role"] == "Customer" else "🤖"
                    st.markdown(f"{role_icon} **{msg['role']}:** {msg['msg']}")

            with st.expander("📋 Company Policies"):
                for p in ticket.get("policies", []):
                    st.markdown(f"- {p}")

            if not st.session_state.env.task_instance.action_taken:
                resolution  = st.selectbox("Resolution", ["REFUND", "ESCALATE", "REQUIRE_RETURN"])
                draft_reply = st.text_area("Draft Reply to Customer", height=120,
                                           placeholder="Type your customer-facing reply here…")
                action_dict = {
                    "action_type": "resolve",
                    "payload": {"resolution": resolution, "draft_reply": draft_reply},
                }
            else:
                st.success("Ticket already resolved! 🎉")

        # ── Advanced: raw JSON override ──────────────────────────────────────
        with st.expander("🔧 Advanced: Raw JSON Action"):
            raw_json = st.text_area(
                "Paste full action JSON",
                value=json.dumps(action_dict, indent=2) if action_dict else "",
                height=140,
                key="raw_json_input",
            )

        step_disabled = st.session_state.is_done or not action_dict
        if st.button("▶️  Step", disabled=step_disabled, use_container_width=True, type="primary"):
            # Prefer raw JSON override if it differs from generated
            try:
                final_action = json.loads(raw_json) if raw_json.strip() else action_dict
            except json.JSONDecodeError:
                st.error("Raw JSON is invalid — fix it or clear it to use the form input.")
                st.stop()

            env: RealWorldEnv = st.session_state.env
            obs_new, reward, done, info = env.step(final_action)

            st.session_state.obs = obs_new
            st.session_state.is_done = done
            st.session_state.reward_history.append(reward.value)
            st.session_state.cumulative_score += reward.value

            log_class = "log-done" if done else ("log-err" if reward.value == 0.0 else "log-ok")
            st.session_state.step_logs.append({
                "step": info.get("step", len(st.session_state.reward_history)),
                "action": final_action,
                "reward": reward.value,
                "reason": reward.reason,
                "done": done,
                "class": log_class,
            })
            st.rerun()

    # ── Step Result ──────────────────────────────────────────────────────────
    st.divider()
    if st.session_state.step_logs:
        last = st.session_state.step_logs[-1]
        r_col, d_col, s_col = st.columns(3)
        r_col.metric("Last Reward", f"{last['reward']:.3f}")
        d_col.metric("Episode Done", "✅ Yes" if last["done"] else "⬜ No")
        s_col.metric("Cumulative Score", f"{st.session_state.cumulative_score:.3f}")

        st.markdown(f"**Reason:** {last['reason']}")

        if last["done"]:
            st.balloons()
            final_score = st.session_state.reward_history[-1]
            st.success(f"🏁 Episode Complete! Final task score: **{final_score:.3f}**")

    # ── Step Logs ────────────────────────────────────────────────────────────
    if st.session_state.step_logs:
        with st.expander(f"📜 Step Logs ({len(st.session_state.step_logs)} steps)", expanded=False):
            for log in reversed(st.session_state.step_logs):
                st.markdown(
                    f"<div class='log-entry {log['class']}'>"
                    f"<b>Step {log['step']}</b> | Reward: {log['reward']:.3f} | {log['reason']}<br>"
                    f"<small>Action: {json.dumps(log['action'])}</small>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — AI AGENT MODE
# ═══════════════════════════════════════════════════════════════════════════════
with tab_agent:
    st.markdown("### 🤖 Run AI Agent Baseline")
    st.markdown(
        "The agent will automatically evaluate **all three tasks** using the LLM "
        "(or a deterministic mock if no API key is provided)."
    )

    if st.button("🚀  Run AI Agent", use_container_width=True, type="primary"):
        # Re-use inference logic inline
        api_key = hf_token_input or os.environ.get("HF_TOKEN") or os.environ.get("OPENAI_API_KEY", "dummy_token")
        client  = openai.OpenAI(api_key=api_key)

        agent_env  = RealWorldEnv()
        tasks_info = {
            "email_triage":    {"label": TASK_LABELS["email_triage"],    "score": 0.0, "logs": []},
            "data_cleaning":   {"label": TASK_LABELS["data_cleaning"],   "score": 0.0, "logs": []},
            "customer_support":{"label": TASK_LABELS["customer_support"], "score": 0.0, "logs": []},
        }
        total_score = 0.0

        progress_bar = st.progress(0, text="Starting agent…")

        for i, (tid, tinfo) in enumerate(tasks_info.items()):
            progress_bar.progress((i) / 3, text=f"Running: {tinfo['label']}")
            obs_a = agent_env.reset(tid)
            done_a = False
            step_a = 0
            final_r = 0.0

            while not done_a and step_a < 12:
                step_a += 1
                # ── LLM call with fallback ──
                prompt = (
                    f"You are an AI agent. Task: {tid}\n"
                    f"Instructions: {obs_a.instruction}\n"
                    f"Data: {json.dumps(obs_a.data)}\n"
                    f"History: {json.dumps(obs_a.history)}\n"
                    "Respond ONLY with a valid JSON action: "
                    '{"action_type":"...","payload":{...}}'
                )
                act_json = None
                try:
                    resp = client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.0,
                    )
                    raw = resp.choices[0].message.content.strip()
                    if raw.startswith("```"):
                        raw = raw.split("```")[1]
                        if raw.startswith("json"):
                            raw = raw[4:]
                    act_json = json.loads(raw)
                except Exception as e:
                    # Deterministic mock fallback
                    if tid == "email_triage":
                        inbox = obs_a.data.get("inbox", []) if isinstance(obs_a.data, dict) else []
                        if inbox:
                            eid = inbox[0]["id"]
                            act_json = {"action_type":"classify","payload":{"email_id":eid,"category":"SPAM","priority":"LOW"}}
                        else:
                            break
                    elif tid == "data_cleaning":
                        rows = obs_a.data.get("rows_to_clean",[]) if isinstance(obs_a.data, dict) else []
                        if rows:
                            rid = rows[0]["id"]
                            act_json = {"action_type":"clean","payload":{"id":rid,"cleaned_row":{"name":"Mocked","date_of_birth":"2000-01-01","phone":"0000000000"}}}
                        else:
                            break
                    elif tid == "customer_support":
                        act_json = {"action_type":"resolve","payload":{"resolution":"REFUND","draft_reply":"Apologies for the safety issue. Refund issued immediately."}}
                    else:
                        break

                if act_json is None:
                    break

                obs_a, rew_a, done_a, info_a = agent_env.step(act_json)
                tinfo["logs"].append({
                    "step": step_a,
                    "action": act_json,
                    "reward": rew_a.value,
                    "reason": rew_a.reason,
                })
                if done_a:
                    if "Task completed." in rew_a.reason:
                        final_r = rew_a.value
                    break

            tinfo["score"] = final_r
            total_score += final_r

        progress_bar.progress(1.0, text="✅ Agent evaluation complete!")
        avg  = total_score / len(tasks_info)
        st.session_state.agent_results = {"tasks": tasks_info, "avg": avg}

    # ── Results ──────────────────────────────────────────────────────────────
    if st.session_state.get("agent_results"):
        results = st.session_state.agent_results
        st.divider()
        st.markdown("#### 📊 Results")

        c1, c2, c3, c4 = st.columns(4)
        for col, (tid, tinfo) in zip([c1, c2, c3], results["tasks"].items()):
            col.metric(tinfo["label"].split("  ")[1], f"{tinfo['score']:.2f}")
        c4.metric("🏆 Average Score", f"{results['avg']:.2f}")

        for tid, tinfo in results["tasks"].items():
            with st.expander(f"📋 {tinfo['label']} — Step Log"):
                for log in tinfo["logs"]:
                    st.markdown(
                        f"<div class='log-entry'>"
                        f"<b>Step {log['step']}</b> | Reward: {log['reward']:.3f} | {log['reason']}<br>"
                        f"<small>Action: {json.dumps(log['action'])}</small>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — VISUALIZATIONS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_viz:
    st.markdown("### 📊 Episode Visualizations")

    reward_hist = st.session_state.reward_history
    step_logs   = st.session_state.step_logs

    if not reward_hist:
        st.info("No steps taken yet. Go to **Manual Mode** and take some actions!")
    else:
        # ── Reward trajectory chart ──────────────────────────────────────────
        st.markdown('<p class="section-title">📈 Reward per Step</p>', unsafe_allow_html=True)
        df_rewards = pd.DataFrame({
            "Step":   list(range(1, len(reward_hist) + 1)),
            "Reward": reward_hist,
        }).set_index("Step")
        st.line_chart(df_rewards, use_container_width=True)

        # ── Progress ─────────────────────────────────────────────────────────
        st.markdown('<p class="section-title">🏁 Task Progress</p>', unsafe_allow_html=True)
        env_state   = st.session_state.env.state()
        max_steps   = env_state.max_steps
        steps_taken = env_state.step_count
        progress_pct = min(steps_taken / max_steps, 1.0)
        st.progress(progress_pct, text=f"{steps_taken} / {max_steps} steps used")

        # ── Cumulative score ─────────────────────────────────────────────────
        cum_col, done_col = st.columns(2)
        cum_col.metric("Cumulative Score", f"{st.session_state.cumulative_score:.3f}")
        done_col.metric("Episode Status", "✅ Done" if st.session_state.is_done else "⏳ Active")

        # ── Action history table ─────────────────────────────────────────────
        st.markdown('<p class="section-title">📋 Action History</p>', unsafe_allow_html=True)
        if step_logs:
            df_log = pd.DataFrame([
                {
                    "Step":    log["step"],
                    "Action Type": log["action"].get("action_type", "—"),
                    "Payload": json.dumps(log["action"].get("payload", {})),
                    "Reward":  round(log["reward"], 4),
                    "Done":    "✅" if log["done"] else "⬜",
                    "Reason":  log["reason"][:80] + ("…" if len(log["reason"]) > 80 else ""),
                }
                for log in step_logs
            ])
            st.dataframe(df_log, use_container_width=True, hide_index=True)

    # ── Agent results chart ──────────────────────────────────────────────────
    if st.session_state.get("agent_results"):
        st.divider()
        st.markdown('<p class="section-title">🤖 Agent Score Comparison</p>', unsafe_allow_html=True)
        ar = st.session_state.agent_results
        df_agent = pd.DataFrame({
            "Task":  [tinfo["label"].split("  ")[1] for tinfo in ar["tasks"].values()],
            "Score": [tinfo["score"] for tinfo in ar["tasks"].values()],
        }).set_index("Task")
        st.bar_chart(df_agent, use_container_width=True)
