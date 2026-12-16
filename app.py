import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from pathlib import Path
import numpy as np
from matplotlib.patches import Ellipse

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Iris AI Classifier",
    page_icon="🌸",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f8f9ff, #eef2ff);
}
.main-title {
    text-align:center;
    font-size:38px;
    font-weight:800;
    color:#4338ca;
}
.subtitle {
    text-align:center;
    color:#64748b;
    font-size:16px;
    margin-bottom:25px;
}
.section-title {
    color:#3730a3;
    font-weight:700;
}
div[data-testid="stMetric"] {
    background:white;
    border:1px solid #e0e7ff;
    padding:16px;
    border-radius:14px;
}
div.stButton > button {
    border-radius:10px;
    font-weight:600;
    min-height:45px;
}
section[data-testid="stSidebar"] {
    background:#eef2ff;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SESSION STATE ----------------
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

# ---------------- LOAD DATASET ----------------
df = pd.read_csv("dataset/Iris.csv")
df = df.drop(columns=["Id"], errors="ignore")

feature_columns = [
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm"
]

X = df[feature_columns]
y = df["Species"]

# ---------------- TRAIN TEST SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ---------------- MODEL ----------------
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

class_names = model.named_steps["classifier"].classes_

species_colors = [
    "#f6a6d7",
    "#b9a7f8",
    "#8ec5fc"
]

species_counts = df["Species"].value_counts().reindex(class_names)

# ---------------- SIDEBAR ----------------
st.sidebar.title("🌸 Iris AI Classifier")

st.sidebar.markdown("### About Project")

st.sidebar.write("🌼 Dataset: Iris Dataset")
st.sidebar.write("🤖 Algorithm: Logistic Regression")
st.sidebar.write("🎯 Task: Flower Classification")
st.sidebar.write("💻 Framework: Streamlit")

# ---------------- HEADER ----------------
st.markdown(
    '<div class="main-title">🌸 Iris Flower Classifier</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Flower Classification powered by Logistic Regression'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------------- DASHBOARD METRICS ----------------
m1, m2, m3, m4 = st.columns(4)

m1.metric("ML Algorithm", "Logistic Regression")
m2.metric("Test Accuracy", f"{accuracy * 100:.2f}%")
m3.metric("Dataset Samples", len(df))
m4.metric("Species Classes", y.nunique())

st.divider()

# ---------------- FLOWER INPUT ----------------
st.markdown(
    '<h3 class="section-title">🌿 Flower Prediction</h3>',
    unsafe_allow_html=True
)

st.write("Enter flower measurements in centimeters.")

with st.container(border=True):

    col1, col2 = st.columns(2)

    with col1:
        sepal_length = st.number_input(
            "Sepal Length (cm)",
            min_value=float(X.SepalLengthCm.min()),
            max_value=float(X.SepalLengthCm.max()),
            value=5.8,
            step=0.1
        )

        sepal_width = st.number_input(
            "Sepal Width (cm)",
            min_value=float(X.SepalWidthCm.min()),
            max_value=float(X.SepalWidthCm.max()),
            value=3.0,
            step=0.1
        )

    with col2:
        petal_length = st.number_input(
            "Petal Length (cm)",
            min_value=float(X.PetalLengthCm.min()),
            max_value=float(X.PetalLengthCm.max()),
            value=4.0,
            step=0.1
        )

        petal_width = st.number_input(
            "Petal Width (cm)",
            min_value=float(X.PetalWidthCm.min()),
            max_value=float(X.PetalWidthCm.max()),
            value=1.2,
            step=0.1
        )

    predict_button = st.button(
        "🔍 Predict Flower Species",
        use_container_width=True,
        type="primary"
    )

# ---------------- PREDICTION ----------------
if predict_button:

    input_values = [
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]

    input_df = pd.DataFrame(
        [input_values],
        columns=feature_columns
    )

    prediction = model.predict(input_df)[0]

    probabilities = model.predict_proba(input_df)[0]

    confidence = float(np.max(probabilities) * 100)

    st.session_state.last_prediction = {
        "values": input_values,
        "species": prediction,
        "probabilities": dict(
            zip(class_names, probabilities * 100)
        ),
        "confidence": confidence
    }

    st.session_state.prediction_history.append({
        "Sepal Length (cm)": input_values[0],
        "Sepal Width (cm)": input_values[1],
        "Petal Length (cm)": input_values[2],
        "Petal Width (cm)": input_values[3],
        "Predicted Species": prediction,
        "Probability (%)": round(confidence, 2)
    })

# ---------------- DISPLAY RESULT ----------------
result = st.session_state.last_prediction

if result:

    vals = result["values"]
    prediction = result["species"]
    confidence = result["confidence"]

    st.markdown("### 🌺 Prediction Result")

    st.success(f"Predicted Species: {prediction}")

    pc1, pc2 = st.columns(2)

    pc1.metric(
        "Predicted Class",
        prediction.replace("Iris-", "")
    )

    pc2.metric(
        "Model Probability",
        f"{confidence:.2f}%"
    )

    st.progress(
        min(100, max(0, int(round(confidence))))
    )

    st.caption(
        "Probability is the model's estimate, not a guarantee."
    )

    # ---------------- FLOWER IMAGE ----------------
    st.markdown("### 🌸 Predicted Flower Photograph")

    image_paths = {
        "Iris-setosa": Path("images/iris-setosa.jpg"),
        "Iris-versicolor": Path("images/iris-versicolor.jpg"),
        "Iris-virginica": Path("images/iris-virginica.jpg")
    }

    photo_path = image_paths.get(prediction)

    if photo_path and photo_path.exists():

        st.image(
            str(photo_path),
            caption=f"Representative photograph: {prediction}",
            use_container_width=True
        )

    else:

        fig, ax = plt.subplots(figsize=(9, 5.5))

        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")

        flower_colors = {
            "Iris-setosa": "#b7c9ff",
            "Iris-versicolor": "#b99be8",
            "Iris-virginica": "#d49ad8"
        }

        petal_color = flower_colors.get(
            prediction,
            "#b99be8"
        )

        # ---------------- FLOWER PETALS ----------------
        for angle in np.linspace(
            0,
            2 * np.pi,
            6,
            endpoint=False
        ):

            px = 5 + 0.8 * np.cos(angle)
            py = 3.65 + 0.65 * np.sin(angle)

            ax.add_patch(
                Ellipse(
                    (px, py),
                    width=1.25,
                    height=0.72,
                    angle=np.degrees(angle),
                    color=petal_color,
                    alpha=0.78,
                    ec="#72539b",
                    lw=1.2
                )
            )

        # ---------------- FLOWER CENTER ----------------
        ax.add_patch(
            plt.Circle(
                (5, 3.65),
                0.32,
                color="#f4c95d",
                ec="#b88721"
            )
        )

        # ---------------- STEM ----------------
        ax.plot(
            [5, 5],
            [3.3, 1.0],
            color="#438b55",
            lw=5,
            solid_capstyle="round"
        )

        # ---------------- LEAF ----------------
        ax.add_patch(
            Ellipse(
                (4.55, 2.2),
                width=1.0,
                height=0.42,
                angle=28,
                color="#72b879",
                ec="#438b55"
            )
        )

        # =================================================
        # SEPAL LENGTH DOUBLE-HEADED MEASUREMENT ARROW
        # =================================================
        sepal_y = 0.65
        sepal_x1 = 0.65
        sepal_x2 = 4.55

        ax.annotate(
            "",
            xy=(sepal_x2, sepal_y),
            xytext=(sepal_x1, sepal_y),
            arrowprops=dict(
                arrowstyle="<->",
                color="#4338ca",
                lw=2.5,
                mutation_scale=18
            )
        )

        # Center measurement text between arrowheads
        ax.text(
            (sepal_x1 + sepal_x2) / 2,
            sepal_y + 0.25,
            f"{vals[0]:g} cm",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
            color="#4338ca",
            bbox=dict(
                facecolor="white",
                edgecolor="#c7d2fe",
                boxstyle="round,pad=0.35"
            )
        )

        ax.text(
            (sepal_x1 + sepal_x2) / 2,
            sepal_y - 0.22,
            "Sepal Length",
            ha="center",
            va="top",
            fontsize=10,
            color="#4338ca"
        )

        # =================================================
        # PETAL LENGTH DOUBLE-HEADED MEASUREMENT ARROW
        # =================================================
        petal_y = 5.35
        petal_x1 = 5.45
        petal_x2 = 9.35

        ax.annotate(
            "",
            xy=(petal_x2, petal_y),
            xytext=(petal_x1, petal_y),
            arrowprops=dict(
                arrowstyle="<->",
                color="#be185d",
                lw=2.5,
                mutation_scale=18
            )
        )

        # Center measurement text between arrowheads
        ax.text(
            (petal_x1 + petal_x2) / 2,
            petal_y + 0.25,
            f"{vals[2]:g} cm",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
            color="#be185d",
            bbox=dict(
                facecolor="white",
                edgecolor="#fbcfe8",
                boxstyle="round,pad=0.35"
            )
        )

        ax.text(
            (petal_x1 + petal_x2) / 2,
            petal_y - 0.22,
            "Petal Length",
            ha="center",
            va="top",
            fontsize=10,
            color="#be185d"
        )

        ax.set_title(
            f"{prediction} — Flower with Measurements",
            color="#4338ca",
            fontsize=14,
            fontweight="bold"
        )

        fig.tight_layout()

        st.pyplot(fig, use_container_width=True)

        plt.close(fig)

        st.info(
            "Illustration with double-headed measurement arrows. "
            "The arrows are schematic and are not to physical scale."
        )

    st.caption(
        "The image represents the predicted species, "
        "not the exact measured flower."
    )

    # ---------------- DYNAMIC PROBABILITY GRAPH ----------------
    st.markdown("### 📊 Prediction Probability by Species")

    prob_df = pd.DataFrame({
        "Species": list(result["probabilities"].keys()),
        "Probability (%)": list(result["probabilities"].values())
    })

    fig, ax = plt.subplots(figsize=(8, 3.8))

    bars = ax.bar(
        prob_df["Species"],
        prob_df["Probability (%)"],
        color=species_colors
    )

    ax.set_ylim(0, 100)

    ax.set_ylabel("Model Probability (%)")

    ax.set_title(
        "Probability Scores for Current Prediction"
    )

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        padding=3
    )

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    fig.tight_layout()

    st.pyplot(fig, use_container_width=True)

    plt.close(fig)

    # ---------------- DYNAMIC MEASUREMENT COMPARISON ----------------
    st.markdown(
        "### 📐 Your Measurements vs Species Average"
    )

    species_mean = df[
        df["Species"] == prediction
    ][feature_columns].mean()

    display_names = [
        "Sepal Length",
        "Sepal Width",
        "Petal Length",
        "Petal Width"
    ]

    xloc = np.arange(len(display_names))

    width = 0.36

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.bar(
        xloc - width / 2,
        vals,
        width,
        label="Your Input",
        color="#818cf8"
    )

    ax.bar(
        xloc + width / 2,
        species_mean.values,
        width,
        label=f"{prediction} Average",
        color="#f9a8d4"
    )

    ax.set_xticks(xloc)

    ax.set_xticklabels(
        display_names,
        rotation=10
    )

    ax.set_ylabel("Measurement (cm)")

    ax.set_title(
        "Input Measurements Compared with Species Average"
    )

    ax.legend()

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    fig.tight_layout()

    st.pyplot(fig, use_container_width=True)

    plt.close(fig)

    # ---------------- MEASUREMENT TABLE ----------------
    st.markdown("### 📏 Entered Flower Measurements")

    measurement_df = pd.DataFrame({
        "Flower Part": display_names,
        "Input Measurement (cm)": vals,
        "Species Average (cm)": species_mean.values.round(2)
    })

    st.dataframe(
        measurement_df,
        hide_index=True,
        use_container_width=True
    )

st.divider()

# ---------------- SPECIES DISTRIBUTION ----------------
st.markdown(
    '<h3 class="section-title">🌼 Dataset Species Distribution</h3>',
    unsafe_allow_html=True
)

fig, ax = plt.subplots(figsize=(9, 4))

bars = ax.bar(
    species_counts.index,
    species_counts.values,
    color=species_colors
)

ax.set_title(
    f"Species Composition in Dataset ({len(df)} Samples)"
)

ax.set_xlabel("Species")
ax.set_ylabel("Number of Samples")

ax.bar_label(
    bars,
    padding=3
)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.25
)

ax.set_axisbelow(True)

fig.tight_layout()

st.pyplot(fig, use_container_width=True)

plt.close(fig)

st.caption(
    "This graph summarizes the dataset and does not change "
    "with individual predictions."
)

st.divider()

# ---------------- CONFUSION MATRIX ----------------
st.markdown(
    '<h3 class="section-title">🎯 Logistic Regression Confusion Matrix</h3>',
    unsafe_allow_html=True
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=class_names
)

fig, ax = plt.subplots(figsize=(8, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    ax=ax,
    linewidths=0.5,
    linecolor="white"
)

ax.set_xlabel("Predicted Species")
ax.set_ylabel("Actual Species")

ax.set_title(
    "Model Evaluation on Fixed Test Set"
)

fig.tight_layout()

st.pyplot(fig, use_container_width=True)

plt.close(fig)

st.caption(
    "The confusion matrix evaluates the fixed test set "
    "and does not change for individual inputs."
)

st.divider()

# ---------------- PREDICTION HISTORY ----------------
st.markdown(
    '<h3 class="section-title">📜 Prediction History</h3>',
    unsafe_allow_html=True
)

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = history_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "📥 Download History as CSV",
        data=csv_data,
        file_name="iris_prediction_history.csv",
        mime="text/csv",
        use_container_width=True
    )

    if st.button("🗑️ Clear Prediction History"):

        st.session_state.prediction_history = []
        st.session_state.last_prediction = None

        st.rerun()

else:

    st.info(
        "Your prediction history will appear here."
    )

# ---------------- FOOTER ----------------
st.markdown("""
<div style="text-align:center;color:#64748b;padding:25px;">
🌸 Iris AI Classifier | Python • Scikit-learn • Streamlit
</div>
""", unsafe_allow_html=True)