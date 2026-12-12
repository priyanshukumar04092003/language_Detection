"""Streamlit front end for offline multilingual language detection."""
from __future__ import annotations

import streamlit as st

from config import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    MAX_INPUT_CHARACTERS,
)
from detector import detect_language, load_model_artifacts
from utils.text_validation import validate_input_text


st.set_page_config(
    page_title="Language Detection AI",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .main-title { font-size: 2.25rem; font-weight: 750; letter-spacing: -0.04em; }
      .sub-title { color: #8a93a3; margin-top: -0.6rem; }
      div[data-testid="stMetric"] { border: 1px solid rgba(128,128,128,.22); padding: 14px; border-radius: 12px; }
      .small-note { color: #8992a1; font-size: .86rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading your saved RNN model...")
def cached_model_artifacts():
    return load_model_artifacts()


st.markdown('<div class="main-title">🌍 Language Detection AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Offline language identification across 176 languages.</div>',
    unsafe_allow_html=True,
)
st.write("")

with st.sidebar:
    st.header("Detection settings")
    mode_label = st.radio(
        "Detection mode",
        ["Multilingual local", "Legacy RNN (17 languages)"],
        index=0,
        help="Local detection runs on this device and does not send text to an API.",
    )
    mode = {
        "Multilingual local": "local",
        "Legacy RNN (17 languages)": "rnn",
    }[mode_label]

    confidence_threshold = DEFAULT_CONFIDENCE_THRESHOLD
    margin_threshold = DEFAULT_MARGIN_THRESHOLD
    if mode == "local":
        with st.expander("Advanced routing thresholds"):
            confidence_threshold = st.slider(
                "Local confidence threshold",
                min_value=0.50,
                max_value=0.99,
                value=float(min(max(DEFAULT_CONFIDENCE_THRESHOLD, 0.50), 0.99)),
                step=0.01,
                help="Show Uncertain when the local detector's highest language score is below this value.",
            )
            margin_threshold = st.slider(
                "Top-two score margin threshold",
                min_value=0.01,
                max_value=0.60,
                value=float(min(max(DEFAULT_MARGIN_THRESHOLD, 0.01), 0.60)),
                step=0.01,
                help="Show Uncertain when the difference between the first and second local language scores is small.",
            )

st.subheader("Enter text")
user_text = st.text_area(
    "Text to identify",
    height=170,
    max_chars=MAX_INPUT_CHARACTERS,
    placeholder="Example: यह एक अच्छा दिन है",
    label_visibility="collapsed",
)
col_action, col_info = st.columns([1, 3], vertical_alignment="center")
with col_action:
    run_detection = st.button("🔎 Detect language", type="primary", use_container_width=True)
with col_info:
    st.markdown(
        f'<span class="small-note">Maximum input: {MAX_INPUT_CHARACTERS:,} characters. '
        'Very short or ambiguous text may be returned as uncertain.</span>',
        unsafe_allow_html=True,
    )

if run_detection:
    valid, error = validate_input_text(user_text)
    if not valid:
        st.warning(error)
    else:
        artifacts = None
        model_error = None
        if mode == "rnn":
            try:
                artifacts = cached_model_artifacts()
            except Exception as exc:
                model_error = str(exc)

        if mode == "rnn" and artifacts is None:
            st.error(f"Could not load the saved RNN model: {model_error or 'Unknown model loading error'}")
        else:
            with st.spinner("Analyzing the text..."):
                result = detect_language(
                    text=user_text,
                    mode=mode,
                    artifacts=artifacts,
                    confidence_threshold=confidence_threshold,
                    margin_threshold=margin_threshold,
                )

            if not result.get("success"):
                st.error(result.get("error", "Detection could not be completed."))
            else:
                st.divider()
                st.subheader("Detection result")
                final_col, method_col = st.columns([2, 1])
                with final_col:
                    if result["final_language"] == "Uncertain":
                        st.warning("Language uncertain")
                    else:
                        st.success(f"Detected language: **{result['final_language']}**")
                with method_col:
                    st.metric("Detection method", result["method"])

                local = result.get("local")
                rnn = result.get("rnn")
                result_cols = st.columns(1)

                with result_cols[0]:
                    if local:
                        st.markdown("#### Multilingual local detector")
                        st.metric("Top prediction", local["language"], f"{local['confidence']:.1%} model score")
                        st.caption(f"Top-two margin: {local['margin']:.1%}")
                        with st.expander("View local language candidates"):
                            for item in local["top_predictions"]:
                                st.write(f"**{item['language']}** — {item['confidence']:.1%}")
                    elif rnn:
                        st.markdown("#### Legacy RNN (17 languages)")
                        st.metric("Top prediction", rnn["language"], f"{rnn['confidence']:.1%} score")
                        st.caption(
                            f"Top-two margin: {rnn['margin']:.1%} · "
                            f"Recognized tokens: {rnn['nonzero_tokens']} / {rnn['sequence_length']}"
                        )
                        with st.expander("View top RNN predictions"):
                            for item in rnn["top_predictions"]:
                                st.write(f"**{item['language']}** — {item['confidence']:.1%}")

                for warning in result.get("warnings", []):
                    st.warning(warning)
