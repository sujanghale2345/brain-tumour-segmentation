import io
import json
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import segmentation_models_pytorch as smp
from PIL import Image

st.set_page_config(
    page_title="Brain Tumour Segmentation",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_resnet34_unet.pth"
CONFIG_PATH = BASE_DIR / "app_config.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#Applying a high-contrast light theme across the complete Streamlit interface
st.markdown(
    """
    <style>
    :root {
        --primary: #087f8c;
        --text: #172b3a;
        --muted: #526575;
        --surface: #ffffff;
        --surface-soft: #f1f6f9;
        --border: #d6e1e8;
    }
    .stApp {
        background: #f5f8fb;
        color: var(--text);
    }
    [data-testid="stHeader"] {
        background: rgba(245, 248, 251, 0.96);
    }
    [data-testid="stSidebar"] {
        background: #eaf1f6;
        border-right: 1px solid #d1dee7;
    }
    [data-testid="stSidebar"] * {
        color: #183247 !important;
    }
    h1, h2, h3, h4, p, label, span, div {
        color: inherit;
    }
    .main-title {
        color: #142d40;
        font-size: clamp(2rem, 4vw, 3rem);
        font-weight: 800;
        line-height: 1.12;
        margin-bottom: .35rem;
    }
    .eyebrow {
        color: #087f8c;
        font-size: .78rem;
        font-weight: 800;
        letter-spacing: .11em;
        text-transform: uppercase;
        margin-bottom: .45rem;
    }
    .subtitle {
        color: #526575;
        font-size: 1.02rem;
        margin-bottom: .5rem;
    }
    .accent-line {
        width: 72px;
        height: 5px;
        background: #12a6a6;
        border-radius: 8px;
        margin: 1rem 0 1.5rem 0;
    }
    .section-heading {
        color: #183247;
        font-size: 1.25rem;
        font-weight: 750;
        margin: 1.2rem 0 .65rem 0;
    }
    .info-card {
        background: #ffffff;
        border: 1px solid #d6e1e8;
        border-radius: 16px;
        padding: 1.1rem 1.2rem;
        box-shadow: 0 2px 8px rgba(27, 55, 77, .045);
        height: 100%;
    }
    .info-card-title {
        color: #087f8c;
        font-weight: 800;
        font-size: 1.05rem;
        margin-bottom: .35rem;
    }
    .info-card-text {
        color: #40586a;
        font-size: .94rem;
        line-height: 1.5;
    }
    .step-title {
        color: #087f8c;
        font-weight: 800;
        font-size: 1.12rem;
    }
    .step-copy {
        color: #40586a;
        margin: .2rem 0 .85rem 0;
    }
    .muted-text {
        color: #526575;
        font-size: .9rem;
    }
    .stButton > button, .stDownloadButton > button {
        background: #087f8c;
        color: #ffffff !important;
        border: 1px solid #087f8c;
        border-radius: 10px;
        font-weight: 750;
        min-height: 2.7rem;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background: #066b76;
        color: #ffffff !important;
        border-color: #066b76;
    }
    [data-testid="stFileUploader"] {
        background: #ffffff;
        border: 1px dashed #9bb4c3;
        border-radius: 14px;
        padding: .8rem;
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #d6e1e8;
        border-radius: 12px;
        padding: 12px;
    }
    [data-testid="stMetricLabel"] {
        color: #526575 !important;
    }
    [data-testid="stMetricValue"] {
        color: #183247 !important;
    }
    [data-testid="stAlert"] {
        border-radius: 12px;
    }
    .stMarkdown, .stText, .stCaption {
        color: #263f52;
    }
    footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing {MODEL_PATH.name}. Copy it from your Colab training output."
        )
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Missing {CONFIG_PATH.name}. Copy it from your Colab training output."
        )

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)

    model = smp.Unet(
        encoder_name=config.get("encoder_name", "resnet34"),
        encoder_weights=None,
        in_channels=int(config.get("in_channels", 3)),
        classes=int(config.get("classes", 1)),
        activation=None,
    )

    try:
        checkpoint = torch.load(
            MODEL_PATH, map_location="cpu", weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(MODEL_PATH, map_location="cpu")

    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.to(DEVICE)
    model.eval()
    return model, config


def read_mri_tiff(uploaded_file):
    array = np.asarray(Image.open(uploaded_file))

    if array.ndim == 3 and array.shape[0] == 3 and array.shape[-1] != 3:
        array = np.moveaxis(array, 0, -1)

    array = np.squeeze(array)

    if array.ndim != 3 or array.shape[-1] < 3:
        raise ValueError(
            f"Expected a three-channel TIFF (H x W x 3); received {array.shape}. "
            "Please upload a three-channel MRI slice, not a mask."
        )

    return array[..., :3].astype(np.float32)


def preprocess_image(array, config):
    channels = []

    for channel_index in range(3):
        channel = array[..., channel_index].astype(np.float32)
        low, high = np.percentile(channel, [1, 99])

        if high <= low:
            scaled = np.zeros_like(channel, dtype=np.float32)
        else:
            scaled = np.clip((channel - low) / (high - low), 0, 1)

        channels.append(scaled)

    scaled_array = np.stack(channels, axis=-1)
    image_size = int(config.get("image_size", 256))

    resized = Image.fromarray(
        np.uint8(np.clip(scaled_array, 0, 1) * 255)
    ).resize(
        (image_size, image_size),
        Image.Resampling.BILINEAR,
    )

    tensor = torch.from_numpy(
        np.asarray(resized).astype(np.float32) / 255.0
    ).permute(2, 0, 1)

    mean = torch.tensor(
        config.get("imagenet_mean", [0.485, 0.456, 0.406]),
        dtype=torch.float32,
    ).view(3, 1, 1)

    std = torch.tensor(
        config.get("imagenet_std", [0.229, 0.224, 0.225]),
        dtype=torch.float32,
    ).view(3, 1, 1)

    return ((tensor - mean) / std).unsqueeze(0).to(DEVICE)


def display_flair(array):
    flair = array[..., 1]
    low, high = np.percentile(flair, [1, 99])

    if high <= low:
        return np.zeros_like(flair, dtype=np.float32)

    return np.clip((flair - low) / (high - low), 0, 1)


def make_overlay(flair, mask):
    base = np.repeat(flair[..., None], 3, axis=-1).astype(np.float32)
    overlay = base.copy()
    red = np.array([1.0, 0.12, 0.12], dtype=np.float32)
    alpha = 0.45
    overlay[mask] = (1 - alpha) * base[mask] + alpha * red
    return np.clip(overlay, 0, 1)


#ing: Rendering the light-theme application heading and upload workflow
st.markdown(
    '<div class="eyebrow">MRI SEGMENTATION APPLICATION</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="main-title">Brain Tumour Segmentation</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">U-Net with a ResNet-34 encoder · Pixel-level FLAIR abnormality segmentation</div>',
    unsafe_allow_html=True,
)
st.markdown('<div class="accent-line"></div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🧠 Project details")
    st.markdown("**Dataset**  \nLGG MRI Segmentation")
    st.markdown("**Input**  \nThree-channel TIFF: pre-contrast, FLAIR, post-contrast")
    st.markdown("**Output**  \nPredicted binary FLAIR abnormality mask")
    st.markdown("**Architecture**  \nU-Net + ResNet-34")
    st.divider()
    st.markdown("### Workflow")
    st.markdown(
        "1. Upload a compatible TIFF\n\n"
        "2. Apply training-matched preprocessing\n\n"
        "3. Generate pixel-level prediction\n\n"
        "4. Review and download outputs"
    )
    st.divider()
    st.caption(f"Inference device: {DEVICE.type.upper()}")

st.markdown(
    '<div class="section-heading">01 · Upload MRI slice</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="muted-text">Upload one three-channel TIFF slice in the training order: '
    'pre-contrast, FLAIR, post-contrast.</p>',
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Choose MRI TIFF file",
    type=["tif", "tiff"],
    help="Upload a three-channel MRI TIFF slice. A single-channel FLAIR image or mask is not sufficient.",
)

if uploaded_file is None:
    left_column, right_column = st.columns([1.3, 1])

    with left_column:
        st.markdown(
            """
            <div class="info-card">
                <div class="info-card-title">MRI SEGMENTATION DEMO</div>
                <div class="info-card-text">
                    Upload an MRI slice to view the original FLAIR image,
                    the model's predicted binary mask, and the prediction
                    overlay side by side.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_column:
        st.markdown(
            """
            <div class="info-card">
                <div class="step-title">1. UPLOAD</div>
                <div class="step-copy">Select a three-channel MRI TIFF slice.</div>
                <div class="step-title">2. PREDICT</div>
                <div class="step-copy">Generate a pixel-level segmentation mask.</div>
                <div class="step-title">3. REVIEW</div>
                <div class="step-copy">Compare the FLAIR image, mask, and overlay.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

else:
    st.caption(f"Selected file: {uploaded_file.name}")

    if st.button(
        "Generate segmentation",
        type="primary",
        use_container_width=True,
    ):
        try:
            with st.spinner("Loading model and generating prediction..."):
                model, config = load_model()
                mri_array = read_mri_tiff(uploaded_file)
                input_tensor = preprocess_image(mri_array, config)

                with torch.inference_mode():
                    logits = model(input_tensor)
                    probability_small = (
                        torch.sigmoid(logits)[0, 0].detach().cpu().numpy()
                    )

                threshold = float(config.get("threshold", 0.5))
                mask_small = probability_small >= threshold

                original_height, original_width = mri_array.shape[:2]

                probability = np.asarray(
                    Image.fromarray(
                        probability_small.astype(np.float32),
                        mode="F",
                    ).resize(
                        (original_width, original_height),
                        Image.Resampling.BILINEAR,
                    ),
                    dtype=np.float32,
                )

                mask = np.asarray(
                    Image.fromarray(
                        mask_small.astype(np.uint8) * 255
                    ).resize(
                        (original_width, original_height),
                        Image.Resampling.NEAREST,
                    )
                ) > 0

                flair = display_flair(mri_array)
                overlay = make_overlay(flair, mask)

            st.success("Segmentation completed.")

            st.markdown(
                '<div class="section-heading">02 · Prediction results</div>',
                unsafe_allow_html=True,
            )

            flair_image = Image.fromarray(
                np.uint8(np.clip(flair, 0, 1) * 255),
                mode="L",
            )
            mask_image = Image.fromarray(
                mask.astype(np.uint8) * 255,
                mode="L",
            )
            overlay_image = Image.fromarray(
                np.uint8(np.clip(overlay, 0, 1) * 255),
                mode="RGB",
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("**1. Original FLAIR MRI**")
                st.image(flair_image, use_container_width=True)

            with col2:
                st.markdown("**2. Predicted mask**")
                st.image(mask_image, use_container_width=True)

            with col3:
                st.markdown("**3. Prediction overlay**")
                st.image(overlay_image, use_container_width=True)

            st.markdown(
                '<div class="section-heading">03 · Prediction summary</div>',
                unsafe_allow_html=True,
            )

            positive_pixels = int(mask.sum())
            total_pixels = int(mask.size)
            segmented_percentage = (
                100 * positive_pixels / max(total_pixels, 1)
            )

            metric1, metric2, metric3 = st.columns(3)

            metric1.metric(
                "Predicted positive pixels",
                f"{positive_pixels:,}",
            )
            metric2.metric(
                "Image area segmented",
                f"{segmented_percentage:.2f}%",
            )
            metric3.metric(
                "Mean pixel probability",
                f"{float(probability.mean()):.4f}",
            )

            mask_buffer = io.BytesIO()
            mask_image.save(mask_buffer, format="PNG")

            overlay_buffer = io.BytesIO()
            overlay_image.save(overlay_buffer, format="PNG")

            probability_buffer = io.BytesIO()
            Image.fromarray(
                np.uint8(np.clip(probability, 0, 1) * 255),
                mode="L",
            ).save(probability_buffer, format="PNG")

            st.markdown("### 04 · Download results")
            download1, download2, download3 = st.columns(3)

            with download1:
                st.download_button(
                    "Download predicted mask",
                    data=mask_buffer.getvalue(),
                    file_name="predicted_tumour_mask.png",
                    mime="image/png",
                    use_container_width=True,
                )

            with download2:
                st.download_button(
                    "Download overlay",
                    data=overlay_buffer.getvalue(),
                    file_name="mri_prediction_overlay.png",
                    mime="image/png",
                    use_container_width=True,
                )

            with download3:
                st.download_button(
                    "Download probability map",
                    data=probability_buffer.getvalue(),
                    file_name="prediction_probability.png",
                    mime="image/png",
                    use_container_width=True,
                )

        except FileNotFoundError as error:
            st.error(str(error))
            st.info(
                "Place best_resnet34_unet.pth and app_config.json in the "
                "same folder as app.py. Both files must come from the same "
                "Colab training run."
            )

        except Exception as error:
            st.error(f"Prediction could not be generated: {error}")
            st.info(
                "Check the TIFF channel order, model checkpoint, configuration "
                "file, and installed package versions."
            )
