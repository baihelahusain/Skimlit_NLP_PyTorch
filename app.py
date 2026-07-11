"""
SkimLit — Medical Abstract Classifier
Streamlit demo app
Run: streamlit run app.py
"""

import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import streamlit as st

# ── page config (must be first Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title="SkimLit — Medical Abstract Classifier",
    page_icon="🔬",
    layout="wide",
)

# ── import project module ─────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
from skimlit_pytorch_complete import (
    TribridModel,
    build_char_vocab,
    encode_char_sequence,
    one_hot_positions,
)

# ── constants ─────────────────────────────────────────────────────────────────
DEFAULT_CLASSES = ["BACKGROUND", "CONCLUSIONS", "METHODS", "OBJECTIVE", "RESULTS"]
MAX_CHAR_LEN = 300
MAX_LINE_NUM = 15
MAX_TOTAL    = 20
MODEL_PATH   = PROJECT_ROOT / "skimlit_tribrid_pytorch.pth"
CHAR_VOCAB_SIZE = 100

# colour map for each label
LABEL_COLORS = {
    "BACKGROUND":  "#4C9BE8",
    "OBJECTIVE":   "#9B59B6",
    "METHODS":     "#27AE60",
    "RESULTS":     "#E67E22",
    "CONCLUSIONS": "#E74C3C",
}

LABEL_EMOJI = {
    "BACKGROUND":  "📖",
    "OBJECTIVE":   "🎯",
    "METHODS":     "🔬",
    "RESULTS":     "📊",
    "CONCLUSIONS": "✅",
}

# ── example abstracts ─────────────────────────────────────────────────────────
EXAMPLES = {
    "Aspirin & Heart Disease (RCT)": """\
Cardiovascular disease remains the leading cause of death worldwide, prompting investigation of preventive strategies.
This study aimed to evaluate the effect of low-dose aspirin on major cardiovascular events in middle-aged adults without prior disease.
We conducted a randomised, double-blind, placebo-controlled trial enrolling 12,546 participants aged 45–70 years across 14 centres.
Participants received either 100 mg aspirin daily or matching placebo for a median follow-up of 4.7 years.
The primary endpoint of major adverse cardiovascular events occurred in 4.3% of the aspirin group versus 5.1% of the placebo group (HR 0.84, 95% CI 0.72–0.97, p=0.02).
Serious bleeding events were significantly more frequent in the aspirin group (1.8% vs 0.9%, p<0.001).
Low-dose aspirin modestly reduces cardiovascular events but increases bleeding risk, suggesting its use should be individualised based on patient risk profiles.""",

    "Metformin & Type 2 Diabetes": """\
Type 2 diabetes is a growing global health burden with limited long-term pharmacological solutions.
We sought to compare the efficacy of metformin versus sulfonylurea as initial monotherapy in newly diagnosed type 2 diabetic patients.
A total of 834 patients were randomly assigned to receive metformin (500–2000 mg/day) or glibenclamide (2.5–15 mg/day) and followed for 36 months.
HbA1c levels were measured at baseline, 12, 24, and 36 months; body weight and hypoglycaemic episodes were secondary outcomes.
After 36 months, metformin reduced HbA1c by 1.2% compared to 1.4% for glibenclamide, but was associated with significantly fewer hypoglycaemic episodes (0.3 vs 1.8 per patient-year, p<0.001) and modest weight loss.
Metformin offers comparable glycaemic control with a superior safety profile, supporting its recommendation as first-line therapy.""",

    "Short Paste Your Own": "",
}

# ── model loading (cached) ────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model checkpoint…")
def load_checkpoint():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.load(MODEL_PATH, map_location=device, weights_only=False)


@st.cache_resource(show_spinner="Loading Tribrid model…")
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint()
    char_vocab_size = int(checkpoint.get("char_vocab_size", CHAR_VOCAB_SIZE))
    embedding_dim = int(checkpoint.get("embedding_dim", 384))
    num_classes = int(checkpoint.get("num_classes", len(DEFAULT_CLASSES)))

    model = TribridModel(
        char_vocab_size=char_vocab_size,
        num_classes=num_classes,
        token_embedding_dim=embedding_dim,
        char_embedding_dim=25,
        char_lstm_units=24,
        max_line_numbers=MAX_LINE_NUM,
        max_total_lines=MAX_TOTAL,
    )
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, device, checkpoint


@st.cache_resource(show_spinner="Loading sentence encoder…")
def load_encoder():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        return None


# ── preprocessing helpers ─────────────────────────────────────────────────────
def build_default_char_vocab():
    """Build a minimal char vocab covering printable ASCII."""
    chars = [chr(i) for i in range(32, 127)]
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for ch in chars[: CHAR_VOCAB_SIZE - 2]:
        vocab[ch] = len(vocab)
    return vocab


@st.cache_resource
def get_char_vocab():
    checkpoint = load_checkpoint()
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get("char_vocab"), dict):
        return checkpoint["char_vocab"]
    return build_default_char_vocab()


def get_class_names(checkpoint):
    label_encoder = checkpoint.get("label_encoder") if isinstance(checkpoint, dict) else None
    classes = list(getattr(label_encoder, "classes_", []))
    if classes:
        return [str(cls) for cls in classes]
    return DEFAULT_CLASSES


def parse_abstract(text: str):
    """Split abstract text into sentences, return list of stripped non-empty lines."""
    lines = [l.strip() for l in text.strip().splitlines()]
    return [l for l in lines if l]


def predict(sentences, model, encoder, char_vocab, device, embedding_dim):
    """Run Tribrid inference on a list of sentences."""
    n = len(sentences)
    total_lines_val = n - 1  # 0-indexed max

    # 1. Token embeddings via sentence-transformers (or zeros fallback)
    if encoder is not None:
        token_embs = encoder.encode(
            sentences,
            convert_to_numpy=True,
            normalize_embeddings=False,
        ).astype(np.float32)
    else:
        token_embs = np.zeros((n, embedding_dim), dtype=np.float32)

    # 2. Char IDs
    char_ids_list = [
        encode_char_sequence(s, char_vocab, MAX_CHAR_LEN) for s in sentences
    ]
    char_ids_np = np.array(char_ids_list, dtype=np.int64)

    # 3. Positional one-hots
    line_nums = one_hot_positions(list(range(n)), MAX_LINE_NUM)
    total_lines = one_hot_positions([total_lines_val] * n, MAX_TOTAL)

    # 4. To tensors
    t_embs   = torch.tensor(token_embs,  dtype=torch.float32).to(device)
    t_chars  = torch.tensor(char_ids_np, dtype=torch.long).to(device)
    t_lines  = torch.tensor(line_nums,   dtype=torch.float32).to(device)
    t_totals = torch.tensor(total_lines, dtype=torch.float32).to(device)

    with torch.no_grad():
        logits = model(t_embs, t_chars, t_lines, t_totals)
        probs  = F.softmax(logits, dim=-1).cpu().numpy()
        preds  = probs.argmax(axis=1)

    return preds, probs


# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.sentence-card {
    border-radius: 8px;
    padding: 10px 16px;
    margin-bottom: 8px;
    border-left: 5px solid #ccc;
    background: #f9f9f9;
    color: #111;
}
.label-badge {
    display: inline-block;
    border-radius: 4px;
    padding: 2px 10px;
    font-size: 12px;
    font-weight: 600;
    color: white;
    margin-right: 8px;
}
.conf-bar-wrap {
    background: #eee;
    border-radius: 4px;
    height: 6px;
    width: 100%;
    margin-top: 4px;
}
.conf-bar {
    height: 6px;
    border-radius: 4px;
}
.metric-box {
    text-align: center;
    padding: 12px;
    border-radius: 8px;
    background: #f4f4f4;
}
</style>
""", unsafe_allow_html=True)

# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔬 SkimLit")
    st.caption("Sequential sentence classifier for PubMed abstracts")
    st.divider()

    st.subheader("About")
    st.write(
        "SkimLit classifies each sentence in a medical abstract into one of "
        "5 roles using a **Tribrid model** that fuses:"
    )
    st.write("- 🔤 Pretrained sentence embeddings (semantic)")
    st.write("- 🔡 Character-level BiLSTM (morphology)")
    st.write("- 📍 Positional line features (structure)")

    st.divider()
    st.subheader("Label guide")
    for label, color in LABEL_COLORS.items():
        emoji = LABEL_EMOJI[label]
        st.markdown(
            f'<span class="label-badge" style="background:{color}">'
            f'{emoji} {label}</span>',
            unsafe_allow_html=True,
        )
    st.divider()
    st.subheader("Model")
    st.code("TribridModel\nall-MiniLM-L6-v2\nPubMed 20k RCT", language="text")

# ── main ──────────────────────────────────────────────────────────────────────
st.title("SkimLit — Medical Abstract Classifier")
st.write(
    "Paste a medical abstract below (one sentence per line) and the model will "
    "classify each sentence into its structural role."
)

# example selector
example_choice = st.selectbox("Load an example abstract", list(EXAMPLES.keys()))
default_text = EXAMPLES[example_choice]

abstract_input = st.text_area(
    "Abstract text (one sentence per line)",
    value=default_text,
    height=220,
    placeholder="Paste abstract here…",
)

run_btn = st.button("Classify", type="primary", use_container_width=True)

# ── inference ─────────────────────────────────────────────────────────────────
if run_btn:
    display_sentences = parse_abstract(abstract_input)
    sentences = [s.lower() for s in display_sentences]

    if not sentences:
        st.warning("Please enter at least one sentence.")
        st.stop()

    # load resources
    try:
        model, device, checkpoint = load_model()
        class_names = get_class_names(checkpoint)
        embedding_dim = int(checkpoint.get("embedding_dim", 384))
        model_loaded = True
    except Exception as e:
        st.error(f"Could not load model weights: {e}")
        st.info(
            "Make sure `skimlit_tribrid_pytorch.pth` is in the same folder as `app.py`. "
            "The app will still show the UI with dummy predictions."
        )
        model_loaded = False
        checkpoint = {}
        class_names = DEFAULT_CLASSES
        embedding_dim = 384

    encoder = load_encoder()
    if encoder is None:
        st.warning(
            "sentence-transformers not installed — using zero embeddings. "
            "Install with: `pip install sentence-transformers`"
        )

    char_vocab = get_char_vocab()

    if model_loaded:
        with st.spinner("Running inference…"):
            preds, probs = predict(sentences, model, encoder, char_vocab, device, embedding_dim)
    else:
        # dummy fallback so UI still renders
        preds = np.zeros(len(sentences), dtype=int)
        probs = np.ones((len(sentences), len(class_names))) / len(class_names)

    # ── results ───────────────────────────────────────────────────────────────
    st.divider()
    st.subheader("Results")

    # summary metrics
    from collections import Counter
    label_counts = Counter(class_names[p] for p in preds)
    cols = st.columns(len(class_names))
    for i, label in enumerate(class_names):
        with cols[i]:
            color = LABEL_COLORS[label]
            emoji = LABEL_EMOJI[label]
            st.markdown(
                f'<div class="metric-box">'
                f'<div style="font-size:22px">{emoji}</div>'
                f'<div style="font-size:20px;font-weight:600;color:{color}">'
                f'{label_counts.get(label, 0)}</div>'
                f'<div style="font-size:11px;color:#666">{label}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.divider()

    # sentence-by-sentence cards
    st.subheader("Sentence breakdown")
    for i, (sentence, pred_idx) in enumerate(zip(display_sentences, preds)):
        label = class_names[pred_idx]
        color = LABEL_COLORS[label]
        emoji = LABEL_EMOJI[label]
        confidence = float(probs[i, pred_idx])

        st.markdown(
            f'<div class="sentence-card" style="border-left-color:{color}">'
            f'<span class="label-badge" style="background:{color}">'
            f'{emoji} {label}</span>'
            f'<span style="font-size:12px;color:#888">sentence {i+1} &nbsp;·&nbsp; '
            f'confidence {confidence:.0%}</span>'
            f'<div style="margin-top:6px;font-size:15px">{sentence}</div>'
            f'<div class="conf-bar-wrap">'
            f'<div class="conf-bar" style="width:{confidence*100:.1f}%;background:{color}"></div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # probability breakdown expander
    with st.expander("Show full probability breakdown"):
        import pandas as pd
        rows = []
        for i, sentence in enumerate(sentences):
            row = {"Sentence": f"[{i+1}] {sentence[:60]}…" if len(sentence) > 60 else f"[{i+1}] {sentence}"}
            for j, cls in enumerate(class_names):
                row[cls] = f"{probs[i, j]:.1%}"
            rows.append(row)
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)

    # structured abstract view
    st.divider()
    st.subheader("Structured abstract")
    current_section = None
    for sentence, pred_idx in zip(display_sentences, preds):
        label = class_names[pred_idx]
        color = LABEL_COLORS[label]
        emoji = LABEL_EMOJI[label]
        if label != current_section:
            current_section = label
            st.markdown(
                f'<div style="font-weight:600;color:{color};margin-top:14px;'
                f'font-size:13px;text-transform:uppercase;letter-spacing:1px">'
                f'{emoji} {label}</div>',
                unsafe_allow_html=True,
            )
        st.markdown(f"<div style='margin-left:12px;font-size:15px'>{sentence}</div>",
                    unsafe_allow_html=True)

st.divider()
st.markdown(
    "<div style='font-size:13px; color:#666; margin-top:8px;'>"
    "Built with PyTorch · sentence-transformers · Streamlit · PubMed 20k RCT dataset<br>"
    "<span style='display:inline-flex; align-items:center; gap:6px;'>"
    "<img src='https://github.githubassets.com/images/modules/logos_page/GitHub-Mark.png' width='16' height='16' />"
    "Baihela Abid Hussain · <a href='https://github.com/baihelahusain' target='_blank'>github.com/baihelahusain</a>"
    "</span>"
    "</div>",
    unsafe_allow_html=True,
)
