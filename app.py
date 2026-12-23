import json, os, numpy as np, pandas as pd, streamlit as st
import altair as alt
from PIL import Image, ImageFilter
from scipy.ndimage import center_of_mass
from tensorflow import keras

st.set_page_config(page_title="MNIST Handwritten Digit Recognizer", page_icon=":pencil2:", layout="wide")
MODEL_PATH = "digit_model.keras"

ACCENT = "#FF4B4B"

st.markdown(f"""
<style>
    .block-container {{ padding-top: 2rem; max-width: 1200px; }}
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        border-radius: 14px;
    }}
    .digit-hero {{
        font-size: 5.5rem;
        font-weight: 800;
        line-height: 1;
        color: {ACCENT};
        margin: 0;
    }}
    .digit-caption {{
        color: #9AA0A6;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.25rem;
    }}
    .hint-box {{
        background: rgba(255, 75, 75, 0.08);
        border: 1px solid rgba(255, 75, 75, 0.25);
        border-radius: 10px;
        padding: 0.6rem 0.9rem;
        font-size: 0.85rem;
        color: #D0D3D8;
    }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_digit_model(path):
    if not os.path.exists(path):
        return None
    try:
        return keras.models.load_model(path)
    except Exception as e:
        st.error(f"Failed to load model from '{path}': {e}")
        return None


def _center_and_normalize_28x28(gray_or_stroke):
    arr = np.asarray(gray_or_stroke, dtype=np.float32)
    mask = arr > 25.0
    if not np.any(mask):
        empty_28 = np.zeros((28, 28), dtype=np.float32)
        return empty_28.reshape(1, 784), empty_28
    ys, xs = np.where(mask)
    cropped = arr[ys.min():ys.max()+1, xs.min():xs.max()+1]
    h, w = cropped.shape
    if h >= w:
        new_h, new_w = 20, max(1, int(round(w * (20.0 / h))))
    else:
        new_w, new_h = 20, max(1, int(round(h * (20.0 / w))))
    resized = np.asarray(Image.fromarray(np.clip(cropped, 0, 255).astype(np.uint8)).resize((new_w, new_h), Image.Resampling.LANCZOS), dtype=np.float32)
    canvas = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[top:top+new_h, left:left+new_w] = resized
    if canvas.sum() > 0:
        cy, cx = center_of_mass(canvas)
        if np.isfinite(cy) and np.isfinite(cx):
            sy, sx = int(round(14.0 - cy)), int(round(14.0 - cx))
            canvas = np.roll(canvas, shift=(sy, sx), axis=(0, 1))
            if sy > 0: canvas[:sy, :] = 0.0
            elif sy < 0: canvas[sy:, :] = 0.0
            if sx > 0: canvas[:, :sx] = 0.0
            elif sx < 0: canvas[:, sx:] = 0.0
    norm_28 = np.clip(canvas / 255.0, 0.0, 1.0)
    return norm_28.reshape(1, 784), norm_28


def preprocess_uploaded_image(pil_img):
    arr = np.asarray(pil_img.convert("L"), dtype=np.float32)
    if float(np.mean(arr)) > 128.0:
        arr = 255.0 - arr
    arr = np.maximum(0.0, arr - 35.0)
    peak = float(np.max(arr))
    if peak > 0.0:
        arr = (arr / peak) * 255.0
    # Thicken thin strokes slightly so they match MNIST stroke thickness better
    thick_img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(size=5))
    return _center_and_normalize_28x28(np.asarray(thick_img, dtype=np.float32))


def preprocess_canvas_image(rgba_arr):
    if rgba_arr is None:
        empty_28 = np.zeros((28, 28), dtype=np.float32)
        return empty_28.reshape(1, 784), empty_28
    rgba = np.asarray(rgba_arr, dtype=np.float32)
    stroke = np.max(rgba[:, :, :3], axis=2) if rgba.ndim == 3 else rgba
    return _center_and_normalize_28x28(stroke)


def confidence_color(pct):
    if pct >= 90:
        return "#2ECC71"
    if pct >= 70:
        return "#F5A623"
    return "#E74C3C"


def render_prediction_panel(model, x_flat, img_28):
    col_img, col_pred = st.columns([1, 1.3], gap="large")

    with col_img:
        with st.container(border=True):
            st.markdown('<p class="digit-caption">Preprocessed 28x28 input</p>', unsafe_allow_html=True)
            st.image(np.clip(img_28 * 255.0, 0, 255).astype(np.uint8), width=180, clamp=True)

    with col_pred:
        with st.container(border=True):
            if model is None:
                st.warning("digit_model.keras not found or failed to load. Run the training notebook first to generate it.")
                return
            if np.max(img_28) <= 0.01:
                st.markdown(
                    '<div class="hint-box">Draw or upload a digit to see a prediction here. '
                    'Tip: keep it thick, centered, and fill most of the box.</div>',
                    unsafe_allow_html=True,
                )
                return

            probs = model.predict(x_flat, verbose=0)[0]
            pred_digit = int(np.argmax(probs))
            confidence = float(probs[pred_digit]) * 100.0
            color = confidence_color(confidence)

            top_col, badge_col = st.columns([1, 1])
            with top_col:
                st.markdown('<p class="digit-caption">Predicted digit</p>', unsafe_allow_html=True)
                st.markdown(f'<p class="digit-hero">{pred_digit}</p>', unsafe_allow_html=True)
            with badge_col:
                st.markdown(
                    f'<div style="margin-top:1.8rem; display:inline-block; padding:0.35rem 0.9rem; '
                    f'border-radius:999px; background:{color}22; border:1px solid {color}; color:{color}; '
                    f'font-weight:600;">{confidence:.1f}% confidence</div>',
                    unsafe_allow_html=True,
                )

            # Runner-up guess, for context
            order = np.argsort(probs)[::-1]
            if len(order) > 1 and probs[order[1]] > 0.02:
                st.caption(f"Next best guess: **{order[1]}** ({probs[order[1]]*100:.1f}%)")

            prob_df = pd.DataFrame({
                "Digit": [str(d) for d in range(10)],
                "Probability": probs,
                "Highlight": ["Predicted" if d == pred_digit else "Other" for d in range(10)],
            })
            chart = (
                alt.Chart(prob_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Digit:N", sort=None, axis=alt.Axis(labelAngle=0, title=None)),
                    y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 1]), title=None),
                    color=alt.Color(
                        "Highlight:N",
                        scale=alt.Scale(domain=["Predicted", "Other"], range=[ACCENT, "#3A3F4B"]),
                        legend=None,
                    ),
                    tooltip=["Digit", alt.Tooltip("Probability:Q", format=".3f")],
                )
                .properties(height=220)
            )
            st.altair_chart(chart, use_container_width=True)


def render_header():
    st.markdown(
        """
        <div style="padding: 1.4rem 1.6rem; border-radius: 14px;
                    background: linear-gradient(135deg, rgba(255,75,75,0.12), rgba(255,75,75,0.02));
                    border: 1px solid rgba(255,75,75,0.2); margin-bottom: 1.5rem;">
            <h1 style="margin:0; font-size: 2.1rem;">Handwritten Digit Recognition</h1>
            <p style="margin:0.3rem 0 0 0; color:#B8BCC4;">
                A simple ANN trained on MNIST &mdash; draw a digit or upload a photo and see what the model thinks, live.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


render_header()
model = load_digit_model(MODEL_PATH)
tab_predict, tab_perf, tab_examples = st.tabs(["Predict Digit", "Performance Charts", "Example Predictions"])

with tab_predict:
    with st.expander("How this works", expanded=False):
        st.write(
            "The input is cropped to the digit's bounding box, scaled so its longest side is 20px "
            "(preserving aspect ratio), padded onto a 28x28 canvas, and re-centered by its center of mass "
            "&mdash; the same pipeline used to build MNIST itself. The 784 resulting pixel values are fed "
            "straight into the trained ANN."
        )

    input_mode = st.radio("Choose input method:", ["Drawing Canvas", "Upload Image"], horizontal=True)

    if input_mode == "Drawing Canvas":
        try:
            from streamlit_drawable_canvas import st_canvas
        except ImportError:
            st.error("streamlit-drawable-canvas is not installed.")
            st_canvas = None
        if st_canvas is not None:
            c_left, c_right = st.columns([1, 1.3], gap="large")
            with c_left:
                with st.container(border=True):
                    stroke_width = st.slider("Stroke width", 8, 32, 18, 2)
                    canvas_result = st_canvas(
                        fill_color="rgba(255, 255, 255, 0.0)",
                        stroke_width=stroke_width,
                        stroke_color="#FFFFFF",
                        background_color="#000000",
                        height=280,
                        width=280,
                        drawing_mode="freedraw",
                        key="digit_canvas",
                        return_image_data=True,
                    )
                    st.caption("Draw a single digit, thick and centered. Use the canvas toolbar to undo or clear.")
            with c_right:
                x_flat, img_28 = preprocess_canvas_image(canvas_result.image_data if canvas_result is not None else None)
                render_prediction_panel(model, x_flat, img_28)
    else:
        uploaded_file = st.file_uploader("Upload a handwritten digit image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])
        if uploaded_file is not None:
            pil_img = Image.open(uploaded_file)
            c_orig, c_out = st.columns([1, 1.3], gap="large")
            with c_orig:
                with st.container(border=True):
                    st.markdown('<p class="digit-caption">Uploaded image</p>', unsafe_allow_html=True)
                    st.image(pil_img, width=180)
            with c_out:
                x_flat, img_28 = preprocess_uploaded_image(pil_img)
                render_prediction_panel(model, x_flat, img_28)
        else:
            st.markdown(
                '<div class="hint-box">Upload a clear photo of a single handwritten digit &mdash; '
                'dark digit on a light background works best.</div>',
                unsafe_allow_html=True,
            )

with tab_perf:
    st.subheader("Model Metrics & Comparison")
    if os.path.exists("metrics.json"):
        with open("metrics.json", "r", encoding="utf-8") as f:
            metrics = json.load(f)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Best Config", str(metrics.get("best_config", "N/A")))
        m2.metric("ANN Test Acc", f"{metrics.get('test_accuracy', 0.0):.4f}")
        m3.metric("LogReg Test Acc", f"{metrics.get('logreg_accuracy', 0.0):.4f}")
        knn_k = metrics.get("knn_k", "?")
        m4.metric(f"KNN (k={knn_k}) Test Acc", f"{metrics.get('knn_accuracy', 0.0):.4f}")
    for csv_name, label in [("model_comparison.csv", "Model Comparison (Validation vs. Test)"), ("experiment_results.csv", "Hyperparameter Experiments (Validation)"), ("confused_pairs.csv", "Most Confused Digit Pairs"), ("classification_report.csv", "Per-Class Precision / Recall / F1")]:
        if os.path.exists(csv_name):
            st.markdown(f"**{label}**")
            st.dataframe(pd.read_csv(csv_name), use_container_width=True)
    st.subheader("Training & Evaluation Charts")
    shown_any = False
    for fname, caption in [("baseline_curves.png", "Baseline Training Curves"), ("best_curves.png", "Best Model Training Curves"), ("experiment_comparison.png", "Experiment Validation Curves"), ("confusion_matrix.png", "Test Confusion Matrix"), ("per_class_metrics.png", "Per-Digit Precision / Recall / F1")]:
        if os.path.exists(fname):
            st.image(fname, caption=caption, use_container_width=True)
            shown_any = True
    if not shown_any:
        st.info("Performance charts will appear here once generated by the Colab notebook.")

with tab_examples:
    st.subheader("Sample Predictions & Error Analysis")
    shown_ex = False
    for fname, caption in [("correct_examples.png", "Correctly Classified Test Digits"), ("wrong_examples.png", "Misclassified Test Digits (Highest Confidence Errors)"), ("confidence_examples.png", "Softmax Probability Distributions on Test Samples")]:
        if os.path.exists(fname):
            st.image(fname, caption=caption, use_container_width=True)
            shown_ex = True
    if not shown_ex:
        st.info("Example prediction grids will appear here once generated by the Colab notebook.")
