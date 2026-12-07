# app.py
# .streamlit/secrets.toml must contain API_URL = "https://your-backend-url"

import requests
import streamlit as st


st.set_page_config(page_title="OdorMap", layout="wide")

API_URL = st.secrets["API_URL"].rstrip("/")

AGENTS = {
    "Mistral without tools": "base_line_agent",
    "Mistral with tools": "odor_map_agent",
}


st.markdown(
    """
    <style>
    .stApp {
        background-color: var(--background-color);
        background-image:
            radial-gradient(ellipse 304px 144px at 0% 0%,
                rgba(151, 84, 175, 0.72) 12%,
                rgba(232, 127, 65, 0.82) 52%,
                transparent 54%),
            radial-gradient(ellipse 400px 192px at 100% 100%,
                rgba(175, 100, 175, 0.24), transparent 76%);
        background-attachment: fixed;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 1280px;
        padding: 64px 32px 48px;
    }

    [data-testid="stHorizontalBlock"] {
        gap: 32px;
    }

    [data-testid="stVerticalBlock"] {
        gap: 16px;
    }

    .st-key-brief,
    .st-key-followups,
    .st-key-comparison {
        padding: 24px;
        border: 1px solid rgba(151, 127, 102, 0.32);
        border-radius: 16px;
        background-color: var(--background-color);
    }

    [data-testid="stForm"] {
        padding: 16px;
        background-color: var(--secondary-background-color);
        border: 0;
        border-radius: 8px;
    }

    [data-testid="stButton"] button,
    [data-testid="stFormSubmitButton"] button {
        min-height: 40px;
        padding: 8px 16px;
        border-radius: 16px;
    }

    [data-testid="stFormSubmitButton"] button {
        background: #874720;
        border: 1px solid #874720;
        color: white;
    }

    .st-key-followups [data-testid="stButton"] button {
        justify-content: flex-start;
        text-align: left;
        border: 1px solid rgba(151, 127, 102, 0.40);
        background-color: var(--secondary-background-color);
    }

    .st-key-followups [data-testid="stButton"] button:hover {
        border-color: #b77543;
    }

    @media (max-width: 640px) {
        [data-testid="stMainBlockContainer"] {
            padding: 64px 16px 32px;
        }

        .st-key-brief,
        .st-key-followups,
        .st-key-comparison {
            padding: 16px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def ask_agent(endpoint, question):
    response = requests.get(
        f"{API_URL}/{endpoint}",
        params={"query": question},
        timeout=120,
    )

    if not response.ok:
        return {"error": f"The agent returned HTTP {response.status_code}."}

    result = response.json()

    if isinstance(result, str):
        return {"answer": result}

    if result.get("answer"):
        return {"answer": result["answer"]}

    for message in reversed(result.get("messages", [])):
        role = message.get("type") or message.get("role")

        if role in ("ai", "assistant") and message.get("content"):
            return {"answer": message["content"]}

    return {"error": "The agent returned no answer."}


def get_followups(question, answer):
    # The full original exchange travels with each follow-up because each
    # request starts a new agent conversation.
    context = (
        f"Original user question:\n{question}\n\n"
        f"OdorMap's answer:\n{answer}\n\n"
    )

    instructions = (
        "Use the available molecule lookup and odor similarity tools. "
        "Return up to five molecule names in the order returned by the tool. "
        "If you cannot identify a reference molecule, ask for its name or SMILES."
    )

    return {
        "Which molecules smell closest to the main molecule?": (
            context
            + "Use the molecule named in the original question as the reference. "
            + "If the user gave an odor brief instead, use the first molecule "
            + "recommended in OdorMap's answer. Identify the reference in your reply. "
            + instructions
        ),
        "Which alternatives best fit my original description?": (
            context
            + "Find alternatives for the original request. If the user specified "
            + "odor descriptors, use those descriptors for the search. Otherwise, "
            + "find odor neighbors of the reference molecule. "
            + instructions
        ),
    }


st.title("OdorMap")

left, right = st.columns([1, 1])

with left:
    with st.container(key="brief"):
        st.subheader("Perfumer’s brief")

        with st.form("question_form"):
            question = st.text_area(
                "What would you like to explore?",
                placeholder="I’m looking for a fresh, woody note for a summer perfume.",
                height=96,
            )
            submitted = st.form_submit_button("Compare answers")

        if submitted and question.strip():
            question = question.strip()
            results = {}

            for name, endpoint in AGENTS.items():
                with st.spinner(f"Waiting for {name}…"):
                    results[name] = ask_agent(endpoint, question)

                st.session_state[f"show_{endpoint}"] = False

            st.session_state.comparison = {
                "question": question,
                "results": results,
            }

            # A new brief starts a new set of follow-ups.
            st.session_state.pop("followup", None)

        elif submitted:
            st.info("Enter a question first.")

    # This card occupies the graph's position on the slide.
    # A follow-up calls the tool-enabled agent only when clicked.
    with st.container(key="followups"):
        st.subheader("Explore similar molecules")

        if "comparison" not in st.session_state:
            st.caption("Submit a brief to explore molecules related to it.")
        else:
            comparison = st.session_state.comparison
            tool_result = comparison["results"]["Mistral with tools"]

            if "error" in tool_result:
                st.caption("Submit the brief again once the tool-enabled agent is available.")
            else:
                st.caption(comparison["question"])

                followups = get_followups(
                    comparison["question"],
                    tool_result["answer"],
                )

                for label, prompt in followups.items():
                    if st.button(label, use_container_width=True):
                        with st.spinner("Finding related molecules…"):
                            result = ask_agent("odor_map_agent", prompt)

                        st.session_state.followup = {
                            "question": label,
                            "result": result,
                        }

                if "followup" in st.session_state:
                    followup = st.session_state.followup
                    st.divider()
                    st.markdown(f"**{followup['question']}**")

                    if "error" in followup["result"]:
                        st.error(followup["result"]["error"])
                    else:
                        st.markdown(followup["result"]["answer"])


with right:
    with st.container(key="comparison"):
        st.subheader("Agent comparison")

        if "comparison" not in st.session_state:
            st.caption("Both agents will answer the same question.")
        else:
            comparison = st.session_state.comparison

            for name, endpoint in AGENTS.items():
                with st.container(border=True):
                    st.markdown(f"**{name}**")

                    show_key = f"show_{endpoint}"
                    visible = st.session_state.get(show_key, False)
                    label = "Hide answer" if visible else "Reveal answer"

                    if st.button(label, key=f"button_{endpoint}"):
                        st.session_state[show_key] = not visible
                        st.rerun()

                    if visible:
                        result = comparison["results"][name]

                        if "error" in result:
                            st.error(result["error"])
                        else:
                            st.markdown(result["answer"])
