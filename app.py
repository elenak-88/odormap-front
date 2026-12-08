# app.py
# .streamlit/secrets.toml must contain API_URL = "https://your-backend-url"
#
# Backend contract (unchanged):
#   GET /odor_map_agent?query=...   LangChain state {"messages": [...]} or {"answer", "molecule_card"}
#   GET /base_line_agent?query=...  same shape, or a plain string
#   GET /molecule_card?SMILE_mol=... molecule card dict
#   GET /predict_similar?SMILE_mol=... {"figure": plotly JSON, "closest_molecules": [...]}  (optional, for the map)

import ast
import json
import re
from html import escape
from pathlib import Path

import requests
import streamlit as st

try:
    import plotly.graph_objects as go
except ImportError:  # The map falls back to the static image.
    go = None


st.set_page_config(page_title="OdorMap", page_icon="🧪", layout="wide")

API_URL = st.secrets["API_URL"].rstrip("/")
ASSETS = Path(__file__).parent / "assets"
ODOR_MAP_IMAGE = ASSETS / "odorsCircles.png"

# Example prompts shown as chips above the question box.
PRESETS = {
    "Perfumer brief": "I'm looking for a fresh, woody note for a summer perfume.",
    "Known molecule": "What does eucalyptol smell like?",
    "Unknown molecule": "What would CC(C)CC1=CC=C(C=C1)C(C)C=O smell like?",
}

# "Can an LLM smell?" panel. The metrics come from the demo mockup:
# replace them with the numbers from your own evaluation run.
BENCHMARK_NOTE = "50 molecules from the test set"
SETUPS = [
    {
        "letter": "A",
        "title": "Mistral alone, from the SMILES",
        "endpoint": "base_line_agent",
        "metrics": [("F1 on descriptors", "0.21"), ("Unsourced claims", "46 %")],
    },
    {
        "letter": "B",
        "title": "The model alone",
        "endpoint": None,
        "metrics": [("F1 on descriptors", "0.58"), ("Natural-language answer", "no")],
    },
    {
        "letter": "C",
        "title": "Mistral + tools",
        "endpoint": "odor_map_agent",
        "metrics": [("F1 on descriptors", "0.57"), ("Unsourced claims", "3 %")],
        "highlight": True,
    },
]

# Colors for the odor map clusters, in the mockup's muted palette.
MAP_COLORS = [
    "#C9727F", "#D9A05B", "#8E8CD8", "#A0805E", "#6FA77A",
    "#C8604E", "#5E9DB8", "#B57BB0", "#9AA35A", "#C4B8A8",
]

st.session_state.setdefault("card_smiles", "")
st.session_state.setdefault("question", "")

# Buttons fill the column width. Older Streamlit versions use use_container_width.
STRETCH = {"width": "stretch"}
try:
    _major, _minor = (int(part) for part in st.__version__.split(".")[:2])
    if (_major, _minor) < (1, 46):
        STRETCH = {"use_container_width": True}
except ValueError:
    pass


# --------------------------------------------------------------------------
# Page style
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,700&family=JetBrains+Mono:wght@400;500&display=swap');

    .stApp {
        --ink: #1F1A24;
        --muted: #6E6673;
        --faint: #9A929E;
        --paper: #FFFFFF;
        --cream: #FBF8F4;
        --sand: #F3EDE4;
        --sand-edge: #E6DDD0;
        --line: #ECE6EE;
        --purple: #6B35B0;
        --magenta: #C2308F;
        --orange: #F58A2E;
        --lavender: #C9B8E8;
        --mint-bg: #E3F2EA;
        --mint-ink: #2F7A55;
        --amber-bg: #FCF1DE;
        --amber-edge: #D8B272;
        --btn-bg: #1F1A24;
        --btn-ink: #FFFFFF;
        --input-bg: #FDF9FC;
        --knob: #FFFFFF;
        --missed-bg: #FBE6E4;
        --missed-ink: #9C3B30;
        --sans: 'DM Sans', ui-sans-serif, system-ui, sans-serif;
        --mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;

        color: var(--ink);
        font-family: var(--sans);
        background-color: var(--cream);
        background-image:
            radial-gradient(ellipse 380px 170px at 0% 0%,
                var(--lavender), var(--magenta) 38%,
                var(--orange) 56%, transparent 60%),
            radial-gradient(ellipse 520px 260px at 100% 100%,
                color-mix(in srgb, var(--lavender) 55%, transparent),
                transparent 72%);
        background-attachment: fixed;
    }

    .stApp p, .stApp li, .stApp label, .stApp span, .stApp div {
        font-family: var(--sans);
    }

    [data-testid="stHeader"] { background: transparent; }

    [data-testid="stMainBlockContainer"] {
        max-width: 1360px;
        padding: 56px 40px 48px;
    }

    [data-testid="stHorizontalBlock"] { gap: 28px; align-items: flex-start; }
    [data-testid="stVerticalBlock"] { gap: 14px; }

    /* ---------- Masthead ---------- */
    .masthead {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 16px;
        margin: 8px 0 12px;
    }
    .wordmark {
        margin: 0;
        font-size: 2.6rem;
        font-weight: 700;
        letter-spacing: -0.04em;
        color: var(--ink);
        line-height: 1;
    }
    .wordmark span {
        background: linear-gradient(90deg, var(--purple), var(--magenta) 55%, var(--orange));
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }
    .tagline { color: var(--muted); font-size: 0.95rem; }

    /* ---------- Panels ---------- */
    .st-key-agent_panel,
    .st-key-llm_panel,
    .st-key-map_panel {
        padding: 22px 24px;
        border: 1px solid var(--line);
        border-radius: 14px;
        background: var(--paper);
        box-shadow: 0 1px 2px rgba(31, 26, 36, 0.04), 0 8px 24px rgba(58, 27, 79, 0.06);
    }

    .eyebrow {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin: 0 0 2px;
        color: var(--muted);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    .eyebrow small {
        color: var(--faint);
        font-size: 0.72rem;
        font-weight: 400;
        letter-spacing: 0;
        text-transform: none;
    }

    /* ---------- Buttons ---------- */
    .stApp [data-testid="stButton"] button,
    .stApp [data-testid="stFormSubmitButton"] button {
        min-height: 36px;
        padding: 6px 14px;
        border-radius: 10px;
        font-weight: 500;
        transition: background 120ms ease, border-color 120ms ease;
    }
    .stApp [data-testid="stButton"] button {
        border: 1px solid var(--sand-edge);
        color: var(--ink);
        background: var(--cream);
    }
    .stApp [data-testid="stButton"] button:hover {
        border-color: var(--purple);
        color: var(--purple);
        background: color-mix(in srgb, var(--lavender) 14%, var(--paper));
    }
    .stApp [data-testid="stFormSubmitButton"] button {
        border: 1px solid var(--btn-bg);
        color: var(--btn-ink);
        background: var(--btn-bg);
    }
    .stApp [data-testid="stFormSubmitButton"] button:hover {
        border-color: var(--purple);
        color: var(--btn-ink);
        background: var(--purple);
    }
    .stApp button:focus-visible,
    .stApp [data-baseweb="input"]:focus-within,
    .stApp [data-baseweb="textarea"]:focus-within {
        outline: 2px solid var(--magenta);
        outline-offset: 2px;
    }

    /* Preset chips: pill buttons */
    .st-key-presets [data-testid="stButton"] button {
        min-height: 30px;
        padding: 3px 14px;
        border-radius: 999px;
        font-size: 0.82rem;
        background: var(--sand);
    }
    .st-key-presets [data-testid="stHorizontalBlock"] { gap: 8px; flex-wrap: wrap; }
    .st-key-presets [data-testid="stColumn"] { flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; }

    /* Question box: warm sand card like the mockup */
    .st-key-agent_panel [data-testid="stForm"] {
        padding: 14px 16px 16px;
        border: 1px solid var(--sand-edge);
        border-radius: 12px;
        background: var(--sand);
    }
    .st-key-agent_panel [data-testid="stForm"] label p {
        color: var(--muted);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }
    .st-key-agent_panel [data-baseweb="textarea"] textarea { font-size: 1rem; }

    /* ---------- Agent answer ---------- */
    .st-key-agent_answer { padding-top: 4px; }
    .st-key-agent_answer p { line-height: 1.55; }
    .st-key-agent_answer ol {
        list-style: none;
        counter-reset: pick;
        margin: 8px 0 0;
        padding: 0;
    }
    .st-key-agent_answer ol > li {
        counter-increment: pick;
        position: relative;
        margin: 0;
        padding: 12px 0 12px 36px;
        border-top: 1px solid var(--line);
        color: var(--muted);
    }
    .st-key-agent_answer ol > li:last-child { border-bottom: 1px solid var(--line); }
    .st-key-agent_answer ol > li::before {
        content: counter(pick);
        position: absolute;
        left: 0;
        top: 13px;
        width: 22px;
        height: 22px;
        border-radius: 50%;
        background: var(--sand);
        color: var(--muted);
        font: 500 0.72rem/22px var(--mono);
        text-align: center;
    }
    .st-key-agent_answer ol > li strong { color: var(--ink); font-size: 1.02rem; }
    .st-key-agent_answer code {
        font-family: var(--mono);
        background: var(--sand);
        color: var(--ink);
        border-radius: 6px;
        padding: 1px 6px;
    }

    .tag {
        display: inline-block;
        margin-left: 6px;
        padding: 1px 7px;
        border-radius: 5px;
        background: var(--mint-bg);
        color: var(--mint-ink);
        font: 700 0.62rem/1.5 var(--sans);
        letter-spacing: 0.08em;
        text-transform: uppercase;
        vertical-align: 2px;
    }
    .tag.predicted { background: color-mix(in srgb, var(--lavender) 35%, var(--paper)); color: var(--purple); }

    .hint { color: var(--faint); font-size: 0.88rem; margin: 0; }

    /* Follow-ups */
    .st-key-followups { margin-top: 10px; }
    .st-key-followups [data-testid="stButton"] button {
        justify-content: flex-start;
        text-align: left;
        background: var(--paper);
    }
    .st-key-followups [data-testid="stButton"] button > div { justify-content: flex-start; }
    .st-key-followups [data-testid="stButton"] button p { text-align: left; }
    .st-key-followup_answer {
        padding: 14px 16px;
        border-left: 3px solid var(--lavender);
        border-radius: 0 10px 10px 0;
        background: var(--cream);
    }

    /* ---------- Molecule card ---------- */
    .st-key-card_panel [data-testid="stForm"] {
        padding: 0;
        border: none;
    }
    .st-key-card_panel [data-baseweb="input"] {
        border-color: var(--lavender);
        border-radius: 10px;
        background: var(--input-bg);
    }
    .st-key-card_panel [data-baseweb="input"] input { font-family: var(--mono); font-size: 0.85rem; }

    .chip {
        display: inline-block;
        margin: 4px 4px 0 0;
        padding: 2px 9px;
        border-radius: 999px;
        background: var(--sand);
        color: var(--ink);
        font-size: 0.78rem;
    }
    .chip.missed { background: var(--missed-bg); color: var(--missed-ink); }

    /* Backend card: scale its fixed pixel sizes to fit half the page */
    .card-zoom { zoom: 0.62; }
    @media (max-width: 1100px) { .card-zoom { zoom: 0.5; } }
    @media (max-width: 640px) { .card-zoom { zoom: 0.36; } }

    /* ---------- Can an LLM smell? ---------- */
    .st-key-setup_A, .st-key-setup_B, .st-key-setup_C {
        padding: 14px 16px 18px;
        border: 1px solid var(--sand-edge);
        border-radius: 12px;
        background: var(--cream);
        gap: 10px;
    }
    .st-key-setup_C {
        border-color: var(--amber-edge);
        background: var(--amber-bg);
    }
    .setup-title { font-weight: 700; font-size: 0.92rem; margin-bottom: 4px; }
    .metric {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        padding: 3px 0;
        color: var(--muted);
        font-size: 0.84rem;
    }
    .metric b { color: var(--ink); font: 500 1.05rem var(--mono); }
    .metric:last-child { margin-bottom: 2px; }
    .st-key-setup_A [data-testid="stButton"] button,
    .st-key-setup_C [data-testid="stButton"] button {
        min-height: 28px;
        padding: 2px 12px;
        font-size: 0.8rem;
        background: transparent;
    }
    .st-key-setup_answer_A, .st-key-setup_answer_C {
        margin-top: 4px;
        padding: 10px 12px;
        border-radius: 8px;
        background: var(--paper);
        font-size: 0.9rem;
    }

    /* ---------- Odor map ---------- */
    .st-key-map_image { background: transparent; }
    .st-key-map_panel [data-testid="stPlotlyChart"] {
        margin: 0 -8px;
        background: transparent;
    }
    .neighbors { color: var(--muted); font-size: 0.85rem; }
    .map-tip { margin: -6px 0 0; color: var(--faint); font-size: 0.78rem; }
    .st-key-map_controls [data-testid="stRadio"] label p,
    .st-key-map_controls [data-testid="stCheckbox"] label p { font-size: 0.85rem; }
    .st-key-map_controls [data-testid="stHorizontalBlock"] { gap: 12px; }
    .st-key-map_panel .modebar { background: transparent !important; }

    /* ---------- Inputs: light in both Streamlit themes ---------- */
    .stApp [data-baseweb="input"],
    .stApp [data-baseweb="base-input"],
    .stApp [data-baseweb="textarea"],
    .stApp [data-baseweb="input"] div,
    .stApp [data-baseweb="textarea"] div,
    .stApp div:has(> textarea),
    .stApp div:has(> input[type="text"]) {
        background-color: var(--input-bg) !important;
        border-color: var(--sand-edge) !important;
    }
    .stApp input,
    .stApp textarea {
        color: var(--ink) !important;
        -webkit-text-fill-color: var(--ink) !important;
        caret-color: var(--purple);
        background-color: transparent !important;
    }
    .stApp input::placeholder,
    .stApp textarea::placeholder {
        color: var(--faint) !important;
        -webkit-text-fill-color: var(--faint) !important;
        opacity: 1;
    }
    .st-key-agent_panel [data-baseweb="textarea"] {
        background-color: var(--input-bg) !important;
        border: 1px solid var(--sand-edge) !important;
        border-radius: 10px;
    }
    .stApp [data-testid="stWidgetLabel"] p,
    .stApp [data-testid="stRadio"] label p,
    .stApp [data-testid="stCheckbox"] label p,
    .stApp [data-testid="stMarkdownContainer"] { color: inherit; }
    .stApp [data-testid="stCheckbox"] label p,
    .stApp [data-testid="stRadio"] label p { color: var(--ink) !important; }
    .stApp [data-testid="InputInstructions"] { color: var(--faint) !important; }
    /* Toggle switch in the OdorMap colors */
    .stApp [data-testid="stCheckbox"] label span:has(> input) + div {
        background-color: var(--sand-edge) !important;
    }
    .stApp [data-testid="stCheckbox"] label span:has(> input) + div > div {
        background-color: var(--knob) !important;
        box-shadow: 0 1px 2px rgba(31, 26, 36, 0.25);
    }
    .stApp [data-testid="stCheckbox"] label span:has(> input:checked) + div {
        background-color: var(--purple) !important;
    }

    /* ---------- Feedback widgets ---------- */
    .stApp [data-testid="stAlert"] { border-radius: 10px; }

    @media (max-width: 640px) {
        [data-testid="stMainBlockContainer"] { padding: 56px 14px 32px; }
        .st-key-agent_panel, .st-key-card_panel, .st-key-llm_panel, .st-key-map_panel { padding: 16px; }
        .molecule { grid-template-columns: 104px minmax(0, 1fr); gap: 12px; }
        .masthead { flex-direction: column; gap: 4px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Dark version: follows Streamlit's light/dark setting (Settings > Theme)
# --------------------------------------------------------------------------
def streamlit_theme():
    theme = getattr(getattr(st, "context", None), "theme", None)
    return getattr(theme, "type", None) or "light"


IS_DARK = streamlit_theme() == "dark"

# Colors used outside CSS: the plotly map and the molecule card HTML.
UI = {
    "ink": "#1F1A24", "muted": "#6E6673", "paper": "#FFFFFF", "line": "#ECE6EE",
    "lavender": "#C9B8E8", "magenta": "#C2308F", "cloud": "#B9A6DD", "panel": "#FBF8F4",
}
if IS_DARK:
    UI = {
        "ink": "#EEE8F4", "muted": "#B4A9BF", "paper": "#221B29", "line": "#352C3F",
        "lavender": "#7C66A3", "magenta": "#E8609F", "cloud": "#8B76B5", "panel": "#1A1520",
    }
    st.markdown(
        """
        <style>
        .stApp {
            --ink: #EEE8F4;
            --muted: #B4A9BF;
            --faint: #8C8197;
            --paper: #1F1926;
            --cream: #141017;
            --sand: #2B2333;
            --sand-edge: #3D3348;
            --line: #322A3B;
            --purple: #A57BE0;
            --magenta: #E8609F;
            --orange: #F59A4A;
            --lavender: #6E5A92;
            --mint-bg: #1D3A2C;
            --mint-ink: #86D9AC;
            --amber-bg: #2E2418;
            --amber-edge: #8A6A35;
            --btn-bg: #EEE8F4;
            --btn-ink: #1A1520;
            --input-bg: #18131D;
            --knob: #EEE8F4;
            --missed-bg: #3A1F22;
            --missed-ink: #F2A49A;
            background-image:
                radial-gradient(ellipse 380px 170px at 0% 0%,
                    #6E5A92, #A0287A 38%, #C86A1E 56%, transparent 60%),
                radial-gradient(ellipse 520px 260px at 100% 100%,
                    rgba(110, 90, 146, 0.35), transparent 72%);
        }
        .st-key-agent_panel, .st-key-llm_panel, .st-key-map_panel {
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.3), 0 8px 24px rgba(0, 0, 0, 0.35);
        }
        .wordmark { color: var(--ink); }
        .stApp [data-testid="stFormSubmitButton"] button:hover { color: #FFFFFF; }
        /* RDKit draws black bonds on a transparent background: flip them to light. */
        .card-zoom img { filter: invert(1) hue-rotate(180deg) brightness(1.1); }
        .st-key-agent_answer ol > li strong { color: var(--ink); }
        </style>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# API helpers
# --------------------------------------------------------------------------
def call_api(endpoint, params):
    """GET an endpoint and return (json, error)."""
    try:
        response = requests.get(f"{API_URL}/{endpoint}", params=params, timeout=120)
    except requests.RequestException:
        return None, "Could not reach the OdorMap API."

    if not response.ok:
        return None, f"The API returned HTTP {response.status_code}."

    try:
        return response.json(), None
    except ValueError:
        return None, "The API returned an unreadable response."


def message_text(message):
    content = message.get("content")
    if isinstance(content, list):  # Some models return content blocks.
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return content or ""


def parse_tool_content(content):
    if not isinstance(content, str):
        return content
    for loader in (json.loads, ast.literal_eval):
        try:
            return loader(content)
        except (ValueError, SyntaxError, TypeError):
            continue
    return None


def ask_agent(endpoint, question):
    """Call an agent and return {"answer", "card", "figure", "known"} or {"error"}."""
    result, error = call_api(endpoint, {"query": question})
    if error:
        return {"error": error}

    if isinstance(result, str):  # The baseline can return a plain string.
        return {"answer": result}

    messages = result.get("messages", [])
    answer = result.get("answer")
    card = result.get("molecule_card")
    figure = None
    known = set()
    mentioned = None  # The molecule the agent looked up, as (value, "name" | "smiles").
    matches = []  # Ranked names from an odor-brief search.

    for message in messages:
        role = message.get("type") or message.get("role")

        for call in message.get("tool_calls") or []:
            mentioned = mentioned or molecule_from_tool_call(call)

        if role in ("ai", "assistant") and message_text(message):
            answer = answer if result.get("answer") else message_text(message)

        if role == "tool":
            artifact = message.get("artifact")
            name = message.get("name")

            if name == "show_molecule_card" and isinstance(artifact, dict):
                card = card or artifact
            elif isinstance(artifact, dict) and "data" in artifact:
                figure = artifact  # Plotly figure from a similarity tool.

            # Names returned by the dataset tools are recorded molecules.
            parsed = parse_tool_content(message.get("content"))
            if name == "find_molecules_from_smells" and isinstance(parsed, list) and not matches:
                matches = [str(item) for item in parsed if isinstance(item, str)]
            if isinstance(parsed, dict):
                parsed = parsed.get("closest_molecules", [])
            if isinstance(parsed, list):
                known.update(str(item).strip().casefold() for item in parsed if isinstance(item, str))

    if not answer:
        return {"error": "The agent returned no answer."}

    return {"answer": answer, "card": card, "figure": figure, "known": known, "mentioned": mentioned,
            "matches": matches}


def molecule_from_tool_call(call):
    """Read the molecule name or SMILES the agent passed to a single-molecule tool."""
    name = call.get("name") or (call.get("function") or {}).get("name")
    args = call.get("args") or {}
    if isinstance(args, str):
        args = parse_tool_content(args) or {}
    if not isinstance(args, dict):
        return None

    if name in ("show_molecule_card", "find_all"):
        value = args.get("value") or args.get("string")
        return (value, args.get("input_type", "name")) if value else None
    if name in ("find_odors_from_smiles", "similar_molecules_from_smiles", "smiles_to_name"):
        return (args["smiles"], "smiles") if args.get("smiles") else None
    if name in ("find_odors_from_molecule_name", "similar_molecules_from_name"):
        return (args["name"], "name") if args.get("name") else None
    return None


# --------------------------------------------------------------------------
# Molecule lookup: name or SMILES -> card + map, in one step
# --------------------------------------------------------------------------
PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{}/property/{}/TXT"


def looks_like_smiles(text):
    """Rough check: SMILES have no spaces and use bonds, rings, brackets or atom symbols only."""
    if " " in text:
        return False
    if re.search(r"[=#()\[\]@/\\+0-9]", text):
        return True
    return re.fullmatch(r"(Cl|Br|[BCNOPSFI]|[cnosp])+", text) is not None


@st.cache_data(show_spinner=False, ttl=86400)
def name_to_smiles(name):
    """Resolve a molecule name to a SMILES with PubChem, or None."""
    for prop in ("SMILES", "IsomericSMILES"):  # PubChem renamed IsomericSMILES to SMILES in 2025.
        try:
            response = requests.get(PUBCHEM.format(requests.utils.quote(name), prop), timeout=15)
        except requests.RequestException:
            return None
        if response.ok and response.text.strip():
            return response.text.strip().splitlines()[0]
    return None


def lookup_molecule(text, input_type=None, quiet=False):
    """Open the card for a molecule name or SMILES. Returns True when a card opened.

    The map follows the card on its own (see the map section at the end of the page).
    With quiet=True a failed lookup leaves the current card alone.
    """
    text = text.strip()
    if not text:
        return False
    if input_type is None:
        input_type = "smiles" if looks_like_smiles(text) else "name"

    card, error = None, None
    if input_type == "smiles":
        card, error = call_api("molecule_card", {"SMILE_mol": text})

    if card is None:  # A name, or a SMILES the backend rejected: try it as a name.
        smiles = name_to_smiles(text)
        if smiles:
            card, error = call_api("molecule_card", {"SMILE_mol": smiles})
        elif input_type == "name":
            error = f"Could not find a structure for “{text}”. Try its SMILES instead."

    if card is None or not card.get("smiles"):
        if not quiet:
            st.session_state.molecule_card_data = {"error": error or "Lookup failed."}
        return False

    if card.get("name") in (None, "", "Unknown molecule") and input_type == "name":
        card["name"] = text
    st.session_state.molecule_card_data = card
    return True


def clear_map():
    for key in ("map_figure", "map_neighbors", "map_smiles", "map_error"):
        st.session_state.pop(key, None)


def place_on_map(smiles):
    """Fetch the map for this SMILES. Clears the old map first so it can never go stale."""
    clear_map()
    st.session_state.map_smiles = smiles
    if go is None:
        return
    data, error = call_api("predict_similar", {"SMILE_mol": smiles})
    if error or not data.get("figure"):
        st.session_state.map_error = error or "The API returned no map for this molecule."
        return
    st.session_state.map_figure = data["figure"]
    st.session_state.map_neighbors = data.get("closest_molecules")


def apply_agent_result(result):
    """Open the card for the molecule the agent talked about.

    Runs before the search box is drawn, so it can also fill the box.
    """
    card = result.get("card")
    mentioned = result.get("mentioned")
    matches = result.get("matches") or []

    if card and card.get("smiles"):
        st.session_state.molecule_card_data = card
        st.session_state.card_smiles = card["smiles"]
        return

    if mentioned:  # The agent skipped the card tool: look the molecule up ourselves.
        if lookup_molecule(*mentioned):
            st.session_state.card_smiles = mentioned[0]
        return

    # An odor brief: open the first match that resolves to a structure.
    for name in matches[:3]:
        if lookup_molecule(name, "name", quiet=True):
            st.session_state.card_smiles = name
            return

    if matches or result.get("figure"):
        # Nothing could be opened: drop the previous molecule rather than show it as the answer.
        st.session_state.pop("molecule_card_data", None)
        st.session_state.card_smiles = ""
        clear_map()
        if result.get("figure"):
            st.session_state.map_figure = result["figure"]


def get_followups(question, answer):
    context = f"Original question:\n{question}\n\nPrevious answer:\n{answer}\n\n"

    return {
        "Which molecules smell closest to the main molecule?": (
            context
            + "Use the molecule named in the original question as the reference. "
            + "For an odor brief, use the first molecule recommended in the previous "
            + "answer. Resolve the name with a tool and return up to five distinct "
            + "odor neighbors in the tool's order."
        ),
        "Which alternatives best fit my original description?": (
            context
            + "Search using the odor descriptors in the original question. "
            + "If the user supplied a molecule instead, find its odor neighbors. "
            + "Return up to five matches in the tool's order."
        ),
    }


# --------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------
def eyebrow(title, note=""):
    note_html = f"<small>{escape(note)}</small>" if note else ""
    st.markdown(f'<div class="eyebrow">{escape(title)}{note_html}</div>', unsafe_allow_html=True)


def tag_known(answer, known):
    """Add a KNOWN tag after numbered molecules that came from the dataset."""
    if not known:
        return answer

    def tag_line(match):
        line = match.group(0)
        name = re.sub(r"[*_`]", "", match.group("name")).strip().casefold()
        if name in known:
            return f'{match.group("head")}{match.group("name")} <span class="tag">known</span>{match.group("rest")}'
        return line

    pattern = re.compile(
        r"^(?P<head>\s*\d+[.)]\s+)(?P<name>\*\*[^*]+\*\*|[^:\-–—\n]+?)(?P<rest>(\s*[:\-–—].*)?)$",
        re.MULTILINE,
    )
    return pattern.sub(tag_line, answer)


def show_answer(result):
    if "error" in result:
        st.error(result["error"])
    else:
        st.markdown(tag_known(result["answer"], result.get("known")), unsafe_allow_html=True)


# --- Molecule card HTML -----------------------------------------------------
# Copied from the backend's odormap/molecule_card.py (molecule_card_html and its
# palette), so the frontend draws the card without importing RDKit or the model.
# Keep the two copies in sync, or have the backend return this HTML instead.

PALETTE = {
    "plum": "#3A1B4F",      # title / text
    "purple": "#6B35B0",    # button purple
    "magenta": "#C2308F",   # magenta of the swirls
    "orange": "#F58A2E",    # orange highlights
    "lavender": "#C9B8E8",  # background dots
    "bg_paper": "#FDF9FC",  # card background
    "bg_plot": "#FAF6FD",   # plot background
}
TEXT_MUTED = "#7A6A88"      # muted plum for secondary text
TRACK = "#EFE7F7"           # empty part of the bars
CHECK = "#2E9E6B"           # green check mark + score for confirmed odors

# Bar colors: confirmed odor, predicted but not confirmed, new molecule (no ground truth)
GREEN, GRAY, AMBER = PALETTE["purple"], PALETTE["lavender"], PALETTE["orange"]
BADGE_KNOWN = ("#EDE4F8", PALETTE["purple"])
BADGE_PREDICTED = ("#FDEBDC", "#B85E14")

if IS_DARK:  # Same card, dark OdorMap palette.
    PALETTE = {
        "plum": "#EEE8F4", "purple": "#A57BE0", "magenta": "#E8609F", "orange": "#F59A4A",
        "lavender": "#6E5A92", "bg_paper": "#1F1926", "bg_plot": "#2A2232",
    }
    TEXT_MUTED, TRACK, CHECK = "#B4A9BF", "#352C3F", "#6FD39E"
    GREEN, GRAY, AMBER = PALETTE["purple"], "#5D4D78", PALETTE["orange"]
    BADGE_KNOWN = ("#33264A", "#C9A8F5")
    BADGE_PREDICTED = ("#3A2717", "#F5A862")


def molecule_card_html(card, image_size=180):
    """Return the HTML of the full molecule card, in the OdorMap palette (no Streamlit needed).

    Transparent outer background, so the card sits directly on the app background.
    Header with the known/predicted badge, structure in a dashed frame on the left,
    name, SMILES, odor bars, missed odors and source sentence on the right.
    """
    p = PALETTE
    known = card["status"] == "known"
    badge_text = "Connue" if known else "Prédite"
    badge_bg, badge_fg = BADGE_KNOWN if known else BADGE_PREDICTED
    mono = "Menlo, Consolas, monospace"

    # Odor bars
    rows = []
    for o in card["odors"]:
        color = (GREEN if o["confirmed"] else GRAY) if known else AMBER
        label_color = p["plum"] if (o["confirmed"] or not known) else TEXT_MUTED
        check = (f'<span style="color:{CHECK}; font-size:18px;">&#10003;</span>'
                 if o["confirmed"] else "<span></span>")
        rows.append(f"""
            <div style="display:grid; grid-template-columns:200px minmax(0,1fr) 64px 28px;
                        gap:12px; align-items:center; margin:10px 0;">
                <span style="font-size:20px; color:{label_color};">{o["odor"]}</span>
                <div style="height:10px; background:{TRACK}; border-radius:5px;">
                    <div style="width:{o['proba'] * 100:.0f}%; height:10px; background:{color};
                                border-radius:5px;"></div>
                </div>
                <span style="font-family:{mono}; font-size:18px; color:{TEXT_MUTED};
                             text-align:right;">{o["proba"]:.2f}</span>
                {check}
            </div>""")

    # Missed odors + score (known molecules only)
    missed = ""
    if card.get("missed"):
        chips = "".join(
            f'<span style="border:1.5px dashed {p["lavender"]}; color:{TEXT_MUTED}; padding:4px 14px; '
            f'border-radius:10px; font-size:18px;">{m}</span>'
            for m in card["missed"]
        )
        missed = f"""
            <div style="display:flex; align-items:center; flex-wrap:wrap; gap:10px; margin-top:16px;">
                <span style="color:{TEXT_MUTED}; font-size:18px; margin-right:4px;">Missed</span>
                {chips}
                <span style="margin-left:auto; font-family:{mono}; font-size:18px;
                             color:{CHECK};">{card["score"]}</span>
            </div>"""

    return f"""
    <div style="background:transparent; font-family:-apple-system, BlinkMacSystemFont,
                'Segoe UI', Roboto, sans-serif; color:{p["plum"]};">
      <div style="background:{p["bg_paper"]}; border:1px solid {p["lavender"]}; border-radius:14px;
                  padding:24px 28px;">

        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:24px;">
          <span style="font-size:15px; letter-spacing:0.08em; color:{TEXT_MUTED};">Fiche molécule</span>
          <span style="background:{badge_bg}; color:{badge_fg}; font-size:17px; padding:6px 18px;
                       border-radius:10px;">{badge_text}</span>
        </div>

        <div style="display:grid; grid-template-columns:300px minmax(0,1fr); gap:40px;">

          <div style="border:1.5px dashed {p["lavender"]}; border-radius:16px; padding:28px 16px 24px;
                      text-align:center; align-self:start;">
            <img src="data:image/png;base64,{card["structure_png"]}"
                 style="width:{image_size}px; height:{image_size}px; object-fit:contain;">
            <div style="color:{TEXT_MUTED}; font-size:17px; line-height:1.5; margin-top:12px;">
              Structure dessinée<br>par RDKit
            </div>
          </div>

          <div>
            <div style="font-size:32px; font-weight:600; color:{p["plum"]}; margin-bottom:14px;">{card["name"]}</div>
            <div style="background:{p["bg_plot"]}; border:1px solid {TRACK}; border-radius:12px;
                        padding:14px 22px; margin-bottom:18px; font-family:{mono}; font-size:20px;
                        color:{p["plum"]};">{card["smiles"]}</div>
            {"".join(rows)}
            {missed}
            <div style="color:{TEXT_MUTED}; font-size:18px; line-height:1.5; margin-top:18px;">{card["source"]}</div>
          </div>

        </div>
      </div>
    </div>
    """


def show_molecule_card(card):
    """Render the backend-styled card. Text fields are escaped before they go into the HTML."""
    safe = dict(card)
    for field in ("name", "smiles", "source", "score"):
        safe[field] = escape(str(card.get(field) or ""))
    safe["status"] = card.get("status") or "predicted"
    safe["structure_png"] = escape(card.get("structure_png") or "", quote=True)
    safe["odors"] = [{**o, "odor": escape(str(o["odor"])), "proba": float(o["proba"])} for o in card.get("odors", [])]
    safe["missed"] = [escape(str(m)) for m in card.get("missed") or []]

    # The backend sizes the card for a full-width page (300px structure, 20px text).
    # The wrapper scales it down to fit the right-hand column; see .card-zoom in the CSS.
    html = f'<div class="card-zoom">{molecule_card_html(safe)}</div>'
    if hasattr(st, "html"):
        st.html(html)
    else:  # Older Streamlit: strip indentation so Markdown doesn't read it as code.
        st.markdown("\n".join(line.strip() for line in html.splitlines()), unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def trimmed_map_image(path):
    """Crop the white or transparent margin around the static map image."""
    from PIL import Image, ImageChops

    image = Image.open(path).convert("RGBA")
    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    flat = Image.alpha_composite(background, image).convert("RGB")
    diff = ImageChops.difference(flat, Image.new("RGB", flat.size, (255, 255, 255)))
    box = diff.convert("L").point(lambda v: 255 if v > 12 else 0).getbbox()
    if box:
        pad = 8
        box = (max(box[0] - pad, 0), max(box[1] - pad, 0),
               min(box[2] + pad, flat.width), min(box[3] + pad, flat.height))
        flat = flat.crop(box)
    return flat


def decode_arrays(value):
    """Turn plotly's packed arrays ({"dtype", "bdata", "shape"}) back into plain lists.

    Plotly 6+ sends numpy arrays this way in figure JSON.
    """
    if isinstance(value, dict):
        if "bdata" in value and "dtype" in value:
            import base64
            import numpy as np

            array = np.frombuffer(base64.b64decode(value["bdata"]), dtype=np.dtype(value["dtype"]))
            shape = value.get("shape")
            if shape:
                array = array.reshape([int(n) for n in str(shape).split(",")])
            return array.tolist()
        return {key: decode_arrays(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode_arrays(item) for item in value]
    return value


HOVER = dict(bgcolor=UI["paper"], bordercolor=UI["lavender"],
             font=dict(family="DM Sans, sans-serif", size=12, color=UI["ink"]))

# Camera presets for the 3D view (plotly scene.camera.eye).
CAMERAS = {
    "Angle": dict(x=1.5, y=1.5, z=1.0),
    "Top": dict(x=0.0, y=0.0, z=2.4),
    "Front": dict(x=0.0, y=2.4, z=0.2),
    "Side": dict(x=2.4, y=0.0, z=0.2),
}

SYMBOLS_3D = {"circle", "circle-open", "cross", "diamond", "diamond-open", "square", "square-open", "x"}

QUERY_NAMES = ("query", "input", "your molecule", "molecule", "target", "selected")


def map_has_3d(figure_json):
    return any(trace.get("z") is not None for trace in figure_json.get("data", []))


def find_query_point(figure_json, molecule_name=None):
    """Find the searched molecule's point: a trace named like it or like 'query', else a one-point star."""
    traces = figure_json.get("data", [])
    name = (molecule_name or "").casefold()

    def first_point(trace):
        xs, ys, zs = trace.get("x"), trace.get("y"), trace.get("z")
        if not isinstance(xs, list) or not isinstance(ys, list) or not xs or not ys:
            return None
        return (xs[0], ys[0], zs[0] if isinstance(zs, list) and zs else None)

    for trace in traces:
        trace_name = str(trace.get("name") or "").casefold()
        if trace_name and (trace_name in QUERY_NAMES or (name and name in trace_name)):
            return first_point(trace)
    for trace in traces:
        texts = trace.get("text")
        texts = texts if isinstance(texts, list) else [texts]
        if name and any(name == str(t).casefold() for t in texts if t):
            index = [str(t).casefold() for t in texts].index(name)
            xs, ys, zs = trace.get("x") or [], trace.get("y") or [], trace.get("z")
            if index < len(xs):
                return (xs[index], ys[index], zs[index] if zs else None)
    for trace in traces:
        symbol = str((trace.get("marker") or {}).get("symbol") or "")
        if "star" in symbol or "diamond" in symbol:
            return first_point(trace)
    return None


def is_query_trace(trace, molecule_name):
    """True for the trace that marks the searched molecule."""
    name = str(getattr(trace, "name", "") or "").casefold()
    wanted = (molecule_name or "").casefold()
    if name in QUERY_NAMES or (wanted and wanted in name):
        return True
    xs = getattr(trace, "x", None) or ()
    symbol = str(getattr(getattr(trace, "marker", None), "symbol", "") or "")
    return len(xs) == 1 and ("star" in symbol or "diamond" in symbol)


def label_query_molecule(fig, molecule_name, card, three_d):
    """Highlight the searched molecule. Its name shows only on hover."""
    title = card.get("name") or molecule_name or "Your molecule"
    for trace in fig.data:
        if not is_query_trace(trace, molecule_name):
            continue
        trace.name = title  # Legend entry shows the molecule's name.
        trace.mode = "markers"  # No permanent text on the map.
        trace.hovertemplate = f"<b>{escape(title)}</b><extra></extra>"
        trace.marker.size = 12 if three_d else 18
        trace.marker.opacity = 1
        trace.marker.color = UI["magenta"]
        trace.marker.line = dict(width=2, color=UI["paper"])


def is_dark_color(color):
    """True for a #RRGGBB color too dark to read on the dark card."""
    if not isinstance(color, str) or not re.fullmatch(r"#[0-9A-Fa-f]{6}", color):
        return False
    r, g, b = (int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.22


def axis_window(figure_json, axis, center, share=0.35):
    values = [v for trace in figure_json.get("data", []) for v in (trace.get(axis) or [])
              if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not values or center is None:
        return None
    half = (max(values) - min(values)) * share / 2 or 1
    return [center - half, center + half]


def styled_map(figure_json, view="2D", focus=False, camera="Angle", molecule_name=None, card=None):
    figure_json = decode_arrays(figure_json or {})
    three_d = view == "3D" and map_has_3d(figure_json) and camera in CAMERAS
    data = []
    for trace in figure_json.get("data", []):
        trace = dict(trace)
        trace.pop("xaxis", None)  # One plot area, whatever subplot the backend drew on.
        trace.pop("yaxis", None)
        if three_d:
            if trace.get("z") is None:
                continue  # Flat shapes (like cluster outlines) have no place in the 3D view.
            trace["type"] = "scatter3d"
            for key in ("fill", "fillcolor", "cliponaxis", "hoveron", "zorder", "selected", "unselected"):
                trace.pop(key, None)
            marker = dict(trace.get("marker") or {})
            if str(marker.get("symbol", "circle")) not in SYMBOLS_3D:
                marker["symbol"] = "diamond"
            trace["marker"] = marker
        else:
            if trace.get("type") in (None, "scatter3d"):
                trace["type"] = "scatter"
            trace.pop("z", None)
        data.append(trace)

    # Start from a clean layout: the backend's fixed size, square aspect, grid and
    # background would otherwise shrink the plot inside the card.
    fig = go.Figure(data=data)

    fig.update_layout(
        title=None,
        autosize=True,
        height=520 if three_d else 480,
        margin=dict(l=0, r=0, t=4, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", size=12, color=UI["ink"]),
        colorway=MAP_COLORS,
        template="plotly_dark" if IS_DARK else "plotly_white",
        legend=dict(orientation="h", yanchor="top", y=-0.01, x=0, font=dict(size=12, color=UI["ink"]),
                    bgcolor="rgba(0,0,0,0)", borderwidth=0, itemsizing="constant",
                    itemclick="toggle", itemdoubleclick="toggleothers"),
        hoverlabel=HOVER,
        dragmode="orbit" if three_d else "pan",
        uirevision=f"{view}-{focus}-{camera}",  # Keeps the user's zoom between reruns.
    )
    # Dark hover text on white for every trace; the figure's own hover colors can be white on white.
    fig.update_traces(hoverlabel=HOVER)

    point = find_query_point(figure_json, molecule_name)

    if three_d:
        axis = dict(visible=True, showbackground=True, backgroundcolor=UI["panel"],
                    gridcolor=UI["line"], zeroline=False, showticklabels=False, title="")
        scene = dict(xaxis=axis, yaxis=dict(axis), zaxis=dict(axis), bgcolor="rgba(0,0,0,0)",
                     aspectmode="cube", camera=dict(eye=CAMERAS[camera]))
        if focus and point:
            for name, value in zip(("x", "y", "z"), point):
                window = axis_window(figure_json, name, value)
                if window:
                    scene[f"{name}axis"] = dict(axis, range=window)
        fig.update_layout(scene=scene)
        fig.update_traces(selector=dict(type="scatter3d"), marker=dict(size=3, opacity=0.8, line=dict(width=0)))
    else:
        fig.update_xaxes(visible=False, showgrid=False, zeroline=False)
        fig.update_yaxes(visible=False, showgrid=False, zeroline=False)
        fig.update_traces(selector=dict(type="scatter"), marker=dict(line=dict(width=0)))
        # The big background cloud: small, soft dots so the families stand out.
        biggest = max((t for t in fig.data if t.type == "scatter"), key=lambda t: len(t.x or []), default=None)
        if biggest is not None and len(biggest.x or []) > 200:
            biggest.marker.size = 4
            biggest.marker.opacity = 0.5 if IS_DARK else 0.35
            biggest.marker.color = biggest.marker.color or UI["cloud"]
        # Cluster outlines: lighter fill, thin edge.
        for trace in fig.data:
            if trace.type == "scatter" and trace.fill in ("toself", "tonext"):
                trace.opacity = 0.55
                trace.line.width = 1.5
                if IS_DARK and is_dark_color(trace.line.color):
                    trace.line.color = "#B48AD8"  # A plum outline would vanish on the dark card.
                    trace.fillcolor = None
        if focus and point:
            fig.update_xaxes(range=axis_window(figure_json, "x", point[0]))
            fig.update_yaxes(range=axis_window(figure_json, "y", point[1]))

    label_query_molecule(fig, molecule_name, card or {}, three_d)
    return fig


# --------------------------------------------------------------------------
# Callbacks
# --------------------------------------------------------------------------
def use_preset(text):
    st.session_state.question = text


def toggle(key):
    st.session_state[key] = not st.session_state.get(key, False)


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------
st.markdown(
    '<div class="masthead">'
    '<h1 class="wordmark">Odor<span>Map</span></h1>'
    '<div class="tagline">Ask a perfumer agent, read a molecule, see where it sits on the map of smells.</div>'
    "</div>",
    unsafe_allow_html=True,
)

left, right = st.columns([1.08, 1])


# Left column: perfumer agent and molecule card
with left:
    with st.container(key="agent_panel"):
        eyebrow("Perfumer agent")

        with st.container(key="presets"):
            chip_columns = st.columns(len(PRESETS))
            for column, (label, text) in zip(chip_columns, PRESETS.items()):
                column.button(label, key=f"preset_{label}", on_click=use_preset, args=(text,))

        with st.form("question_form", border=False):
            st.text_area(
                "Question",
                key="question",
                placeholder="I'm looking for a fresh, woody note for a summer perfume.",
                height=80,
            )
            ask = st.form_submit_button("Ask both agents")

        if ask:
            question = st.session_state.question.strip()

            if not question:
                st.info("Write a question first, or pick an example above.")
            else:
                results = {}
                for setup in SETUPS:
                    if setup["endpoint"]:
                        with st.spinner(f"{setup['title']} is thinking…"):
                            results[setup["endpoint"]] = ask_agent(setup["endpoint"], question)
                        st.session_state[f"show_{setup['letter']}"] = False

                apply_agent_result(results["odor_map_agent"])
                st.session_state.comparison = {"question": question, "results": results}
                st.session_state.pop("followup", None)

        if "comparison" in st.session_state:
            agent_result = st.session_state.comparison["results"]["odor_map_agent"]

            with st.container(key="agent_answer"):
                show_answer(agent_result)

            if "error" not in agent_result:
                with st.container(key="followups"):
                    eyebrow("Keep exploring")
                    followups = get_followups(
                        st.session_state.comparison["question"], agent_result["answer"]
                    )
                    for index, (label, prompt) in enumerate(followups.items()):
                        if st.button(label, key=f"followup_{index}", **STRETCH):
                            with st.spinner("Finding related molecules…"):
                                result = ask_agent("odor_map_agent", prompt)
                            if "error" not in result:
                                apply_agent_result(result)
                            st.session_state.followup = {"question": label, "result": result}

                    if "followup" in st.session_state:
                        with st.container(key="followup_answer"):
                            st.markdown(f"**{st.session_state.followup['question']}**")
                            show_answer(st.session_state.followup["result"])
        else:
            st.markdown(
                '<p class="hint">The tool-enabled agent answers from OdorMap\'s data and model. '
                "Mistral on its own answers the same question below, for comparison.</p>",
                unsafe_allow_html=True,
            )

    with st.container(key="card_panel"):

        with st.form("molecule_card_form", border=False):
            search_col, button_col = st.columns([4, 1], vertical_alignment="bottom")
            with search_col:
                # The agent can update this value; the user can still edit it.
                query = st.text_input("Molecule name or SMILES", key="card_smiles", label_visibility="collapsed",
                                      placeholder="Molecule name or SMILES, e.g. eucalyptol")
            with button_col:
                search = st.form_submit_button("Look up", **STRETCH)

        if search:
            if query.strip():
                with st.spinner("Looking up the molecule…"):
                    lookup_molecule(query)
            else:
                st.info("Enter a molecule name or a SMILES first.")

        card = st.session_state.get("molecule_card_data")
        if not card:
            st.markdown(
                '<p class="hint">Type a molecule name or SMILES, or ask the agent about one, and its card opens here.</p>',
                unsafe_allow_html=True,
            )
        elif "error" in card:
            st.error(card["error"])
        else:
            show_molecule_card(card)


# Right column: odor map and the LLM comparison
with right:
    # Filled at the end of the page, after any lookup from the search box has run.
    map_slot = st.container(key="map_panel")

    with st.container(key="llm_panel"):
        eyebrow("Can an LLM smell?", BENCHMARK_NOTE)
        comparison = st.session_state.get("comparison")

        for setup in SETUPS:
            with st.container(key=f"setup_{setup['letter']}"):
                metrics = "".join(
                    f'<div class="metric"><span>{escape(label)}</span><b>{escape(value)}</b></div>'
                    for label, value in setup["metrics"]
                )
                st.markdown(
                    f'<div class="setup-title">{setup["letter"]} · {escape(setup["title"])}</div>{metrics}',
                    unsafe_allow_html=True,
                )

                if comparison and setup["endpoint"]:
                    show_key = f"show_{setup['letter']}"
                    visible = st.session_state.get(show_key, False)
                    st.button(
                        "Hide its answer" if visible else "See its answer",
                        key=f"toggle_{setup['letter']}",
                        on_click=toggle,
                        args=(show_key,),
                    )
                    if visible:
                        with st.container(key=f"setup_answer_{setup['letter']}"):
                            show_answer(comparison["results"][setup["endpoint"]])
                elif comparison and not setup["endpoint"]:
                    st.markdown('<p class="hint">Its predictions are the bars on the molecule card.</p>',
                                unsafe_allow_html=True)


# Odor map (drawn last, into its slot at the top of the right column)
with map_slot:
    eyebrow("Odor map", "UMAP projection of the predicted odor space")

    # Keep the map on the molecule the card shows.
    shown = st.session_state.get("molecule_card_data") or {}
    target = shown.get("smiles") if "error" not in shown else None
    if target and go and st.session_state.get("map_smiles") != target:
        with st.spinner("Placing the molecule on the map…"):
            place_on_map(target)
    elif not target and st.session_state.get("map_smiles"):
        clear_map()  # The card was closed or failed: don't leave its map behind.

    if st.session_state.get("map_error"):
        st.info(st.session_state.map_error)

    figure = st.session_state.get("map_figure")
    if figure and go:
        figure = decode_arrays(figure)
        has_3d = map_has_3d(figure)
        with st.container(key="map_controls"):
            # The 2D/3D switch only appears when the backend sends a 3D projection (z values).
            view, camera = "2D", "Angle"
            if has_3d:
                view_col, focus_col = st.columns([1, 2], vertical_alignment="center")
                with view_col:
                    view = st.radio("View", ["2D", "3D"], horizontal=True,
                                    key="map_view", label_visibility="collapsed")
            else:
                focus_col = st.container()
            with focus_col:
                focus = st.toggle("Zoom on the molecule", key="map_focus")
            if view == "3D":
                camera = st.radio("Camera", list(CAMERAS), horizontal=True, key="map_camera")

        card = st.session_state.get("molecule_card_data") or {}
        try:
            st.plotly_chart(
                styled_map(figure, view, focus, camera, card.get("name"), card),
                theme=None,  # Our colors, whatever Streamlit theme is active.
                config={
                    "scrollZoom": True,
                    "displaylogo": False,
                    "modeBarButtonsToRemove": ["select2d", "lasso2d", "toImage"],
                },
                **STRETCH,
            )
        except Exception as error:
            st.info(f"The map figure could not be drawn ({type(error).__name__}: {error}).")

        if view == "3D":
            tip = "Drag to rotate, scroll to zoom, right-drag to pan. Click a legend entry to hide a family."
        else:
            tip = "Drag to pan, scroll to zoom, double-click to reset. Click a legend entry to hide a family."
        st.markdown(f'<p class="map-tip">{tip}</p>', unsafe_allow_html=True)

        neighbors = st.session_state.get("map_neighbors")
        if neighbors:
            chips = "".join(f'<span class="chip">{escape(str(n))}</span>' for n in neighbors[:8])
            st.markdown(f'<div class="neighbors">Closest neighbors<br>{chips}</div>', unsafe_allow_html=True)
    elif ODOR_MAP_IMAGE.is_file():
        with st.container(key="map_image"):
            st.image(trimmed_map_image(str(ODOR_MAP_IMAGE)), **STRETCH)
    else:
        st.markdown('<p class="hint">Add assets/odorsCircles.png to display the odor map.</p>', unsafe_allow_html=True)
