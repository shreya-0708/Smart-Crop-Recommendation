from pathlib import Path
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

st.set_page_config(
    page_title="Smart Crop Dashboard",
    page_icon="🌱",
    layout="wide"
)

st.markdown("""
<style>

.stApp {
    background-color: #101812;
    color: #E8F5E9;
}

[data-testid="stSidebar"] {
    background-color: #17251B;
}

[data-testid="stMetric"] {
    background-color: #203528;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #315B3D;
}

.stButton>button {
    background-color: #16834A;
    color: white;
    border-radius: 8px;
    border: none;
}

h1, h2, h3 {
    color: #69D58B;
}

</style>
""", unsafe_allow_html=True)

# Load files
BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(BASE_DIR / "Crop_recommendation.csv")
model = joblib.load(BASE_DIR / "crop_model.pkl")
results = pd.read_csv(BASE_DIR / "model_results.csv")

# Sidebar
st.sidebar.title("🌱 Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["Dashboard", "Data Analysis",
     "Crop Analysis", "ML Models", "Crop Prediction"]
)

st.title("🌱 Smart Crop Recommendation System")
st.caption("Agricultural Data Analytics & Machine Learning")


# DASHBOARD



if page == "Dashboard":

    st.subheader("🌱 Agricultural Performance Dashboard")

    st.write(
        "A complete overview of crop data, soil nutrients "
        "and climate conditions."
    )

    # Project Overview
    st.info(
        "This Smart Crop Recommendation Dashboard analyses "
        "soil nutrients and environmental conditions to help "
        "identify suitable crops using Machine Learning."
    )

    st.divider()

    # Key Insights
    st.subheader("💡 Key Agricultural Insights")

    most_common = df["label"].value_counts().idxmax()

    c1, c2, c3 = st.columns(3)

    c1.metric("Most Represented Crop", most_common.title())
    c2.metric("Average Soil pH", f"{df['ph'].mean():.2f}")
    c3.metric("Average Humidity", f"{df['humidity'].mean():.2f}%")

    st.divider()

    # Main KPI Cards
    st.subheader("📊 Agricultural Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", len(df))
    col2.metric("Crop Categories", df["label"].nunique())
    col3.metric(
        "Average Temperature",
        f"{df['temperature'].mean():.2f} °C"
    )
    col4.metric(
        "Average Rainfall",
        f"{df['rainfall'].mean():.2f} mm"
    )

    st.divider()

    # Soil KPIs
    st.subheader("🧪 Soil & Climate Indicators")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Avg Nitrogen", f"{df['N'].mean():.2f}")
    c2.metric("Avg Phosphorus", f"{df['P'].mean():.2f}")
    c3.metric("Avg Potassium", f"{df['K'].mean():.2f}")
    c4.metric("Avg Humidity", f"{df['humidity'].mean():.2f}%")

    st.divider()

    # Crop Filter
    st.subheader("🌾 Explore Crop Data")

    crop_choice = st.selectbox(
        "Select a Crop",
        ["All Crops"] + sorted(df["label"].unique())
    )

    if crop_choice == "All Crops":
        filtered = df
    else:
        filtered = df[df["label"] == crop_choice]

    st.write("Records displayed:", len(filtered))

    st.divider()

    # Crop Distribution
    st.subheader("📊 Crop Distribution")

    fig, ax = plt.subplots(figsize=(12, 5))

    df["label"].value_counts().plot(
        kind="bar",
        ax=ax,
        color="#36A66A"
    )

    ax.set_xlabel("Crop Type")
    ax.set_ylabel("Number of Records")
    ax.set_title("Distribution of Recommended Crops")

    plt.xticks(rotation=45)
    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # Nutrient Analysis
    st.subheader("🧪 Nutrient Analysis")

    nutrient_crop = st.selectbox(
        "Choose Crop for Nutrient Analysis",
        sorted(df["label"].unique())
    )

    selected = df[df["label"] == nutrient_crop]

    fig, ax = plt.subplots(figsize=(7, 4))

    selected[["N", "P", "K"]].mean().plot(
        kind="bar",
        ax=ax,
        color=["#32CD80", "#E6B84A", "#4A9FE6"]
    )

    ax.set_ylabel("Average Nutrient Value")
    ax.set_title(nutrient_crop.title() + " - NPK Levels")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # Climate Analysis
    st.subheader("🌤️ Climate Analysis")

    fig, ax = plt.subplots(figsize=(10, 5))

    scatter = ax.scatter(
        filtered["temperature"],
        filtered["rainfall"],
        c=filtered["humidity"],
        cmap="YlGn",
        alpha=0.7
    )

    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Rainfall (mm)")
    ax.set_title("Temperature vs Rainfall")

    fig.colorbar(scatter, ax=ax, label="Humidity (%)")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # Correlation Heatmap
    st.subheader("📈 Agricultural Data Correlation")

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.heatmap(
        df.drop(columns=["label"]).corr(),
        annot=True,
        cmap="Greens",
        fmt=".2f",
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # Download Dataset
    st.subheader("📥 Download Agricultural Dataset")

    st.download_button(
        label="Download Dataset CSV",
        data=df.to_csv(index=False),
        file_name="crop_analysis.csv",
        mime="text/csv"
    )


# DATA ANALYSIS


elif page == "Data Analysis":

    st.subheader("📊 Agricultural Data Analysis")

    st.write("Explore soil nutrients and environmental conditions.")

    # Crop Filter
    crop_list = ["All Crops"] + sorted(df["label"].unique().tolist())

    selected_crop = st.selectbox(
        "Select Crop for Analysis",
        crop_list
    )

    if selected_crop == "All Crops":
        data = df.copy()
    else:
        data = df[df["label"] == selected_crop]

    st.divider()

    # Analysis KPIs
    c1, c2, c3 = st.columns(3)

    c1.metric("Records Analysed", len(data))
    c2.metric("Average pH", round(data["ph"].mean(), 2))
    c3.metric("Average Humidity",
              f"{data['humidity'].mean():.2f}%")

    st.divider()

    # Statistical Summary
    st.subheader("Statistical Summary")

    st.dataframe(
        data.describe().round(2),
        use_container_width=True
    )

    # NPK Analysis
    st.subheader("Soil Nutrient Analysis")

    fig, ax = plt.subplots(figsize=(9, 5))

    data[["N", "P", "K"]].mean().plot(
        kind="bar",
        color=["#39C77B", "#E7B84B", "#529CE8"],
        ax=ax
    )

    ax.set_ylabel("Average Nutrient Value")
    ax.set_xlabel("Nutrients")
    ax.set_title("Average NPK Levels")

    st.pyplot(fig)
    plt.close(fig)

    # Temperature and Humidity
    st.subheader("Environmental Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.write("Temperature Distribution")

        fig, ax = plt.subplots()
        ax.hist(data["temperature"], bins=20,
                color="#36A66A", edgecolor="white")
        ax.set_xlabel("Temperature")
        ax.set_ylabel("Frequency")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.write("Humidity Distribution")

        fig, ax = plt.subplots()
        ax.hist(data["humidity"], bins=20,
                color="#4A9FE6", edgecolor="white")
        ax.set_xlabel("Humidity")
        ax.set_ylabel("Frequency")
        st.pyplot(fig)
        plt.close(fig)

    # Rainfall Analysis
    st.subheader("Rainfall Analysis")

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.hist(data["rainfall"], bins=20,
            color="#36A66A", edgecolor="white")

    ax.set_xlabel("Rainfall (mm)")
    ax.set_ylabel("Frequency")

    st.pyplot(fig)
    plt.close(fig)

    # Correlation Heatmap
    st.subheader("Correlation Analysis")

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.heatmap(
        data.drop(columns=["label"]).corr(),
        annot=True,
        cmap="YlGn",
        fmt=".2f",
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)

    # Download filtered data
    st.download_button(
        "Download Analysed Data",
        data=data.to_csv(index=False),
        file_name="filtered_crop_analysis.csv",
        mime="text/csv"
    )



# CROP ANALYSIS

elif page == "Crop Analysis":

    st.subheader("🌾 Crop Analysis & Comparison")

    st.write("Explore and compare agricultural requirements of different crops.")

    # Select crops
    crops = sorted(df["label"].unique())

    selected_crops = st.multiselect(
        "Select Crops to Compare",
        crops,
        default=crops[:3]
    )

    if selected_crops:

        crop_data = df[df["label"].isin(selected_crops)]

        # Crop KPIs
        st.subheader("Crop Overview")

        c1, c2, c3 = st.columns(3)

        c1.metric("Selected Crops", len(selected_crops))
        c2.metric("Total Records", len(crop_data))
        c3.metric("Average Rainfall",
                  f"{crop_data['rainfall'].mean():.2f} mm")

        st.divider()

        # Average Nutrient Comparison
        st.subheader("NPK Requirements Comparison")

        npk = crop_data.groupby("label")[["N", "P", "K"]].mean()

        st.bar_chart(npk)

        st.divider()

        # Climate comparison
        st.subheader("Climate Requirements")

        climate = crop_data.groupby("label")[
            ["temperature", "humidity", "rainfall"]
        ].mean()

        st.dataframe(
            climate.round(2),
            use_container_width=True
        )

        st.bar_chart(climate)

        st.divider()

        # Individual crop analysis
        st.subheader("Individual Crop Insights")

        chosen_crop = st.selectbox(
            "Choose a Crop",
            selected_crops
        )

        individual = df[df["label"] == chosen_crop]

        col1, col2 = st.columns(2)

        with col1:
            st.write("Soil Nutrient Statistics")
            st.dataframe(
                individual[["N", "P", "K", "ph"]].describe().round(2)
            )

        with col2:
            st.write("Climate Statistics")
            st.dataframe(
                individual[
                    ["temperature", "humidity", "rainfall"]
                ].describe().round(2)
            )

        # Download comparison
        st.download_button(
            "Download Crop Comparison",
            data=crop_data.to_csv(index=False),
            file_name="crop_comparison.csv",
            mime="text/csv"
        )

    else:
        st.info("Please select at least one crop.")



# ML MODELS

elif page == "ML Models":

    st.subheader("🤖 Machine Learning Model Performance")

    st.write("Comparison and evaluation of three classification algorithms.")

    # Best model
    best = results.loc[results["Accuracy"].idxmax()]

    col1, col2, col3 = st.columns(3)

    col1.metric("Best Algorithm", best["Model"])
    col2.metric("Best Accuracy", f'{best["Accuracy"]}%')
    col3.metric("Models Compared", len(results))

    st.divider()

    # Accuracy comparison
    st.subheader("📊 Model Accuracy Comparison")

    st.dataframe(results, use_container_width=True)

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.barplot(
        data=results,
        x="Model",
        y="Accuracy",
        hue="Model",
        legend=False,
        palette="Greens",
        ax=ax
    )

    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("ML Algorithms")
    ax.set_ylim(0, 105)

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # Test data evaluation
    st.subheader("📈 Model Evaluation")

    X = df.drop("label", axis=1)
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    predictions = model.predict(X_test)

    # Confusion matrix
    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, predictions)

    fig, ax = plt.subplots(figsize=(12, 9))

    sns.heatmap(
        cm,
        cmap="Greens",
        annot=False,
        xticklabels=sorted(y.unique()),
        yticklabels=sorted(y.unique()),
        ax=ax
    )

    ax.set_xlabel("Predicted Crop")
    ax.set_ylabel("Actual Crop")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)

    st.pyplot(fig)
    plt.close(fig)

    # Classification report
    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.round(3),
        use_container_width=True
    )

    st.success("Model evaluation completed successfully!")



# CROP PREDICTION

elif page == "Crop Prediction":

    st.subheader("🌾 Smart Crop Recommendation")

    st.write(
        "Enter soil and environmental details "
        "to discover suitable crops using Machine Learning."
    )

    st.divider()

    with st.form("crop_form"):

        st.markdown("### 🧪 Soil Nutrients")

        col1, col2, col3 = st.columns(3)

        with col1:
            N = st.number_input("Nitrogen (N)", 0.0, 150.0, 50.0)

        with col2:
            P = st.number_input("Phosphorus (P)", 0.0, 150.0, 50.0)

        with col3:
            K = st.number_input("Potassium (K)", 0.0, 210.0, 50.0)

        st.markdown("### 🌤️ Environmental Conditions")

        col1, col2 = st.columns(2)

        with col1:
            temperature = st.number_input(
                "Temperature (°C)", -10.0, 60.0, 25.0
            )

            humidity = st.number_input(
                "Humidity (%)", 0.0, 100.0, 60.0
            )

        with col2:
            ph = st.number_input("Soil pH", 0.0, 14.0, 6.5)

            rainfall = st.number_input(
                "Rainfall (mm)", 0.0, 500.0, 100.0
            )

        submit = st.form_submit_button(
            "🌱 Recommend Suitable Crop",
            use_container_width=True
        )

    if submit:

        input_data = pd.DataFrame(
            [[N, P, K, temperature, humidity, ph, rainfall]],
            columns=[
                "N", "P", "K", "temperature",
                "humidity", "ph", "rainfall"
            ]
        )

        prediction = model.predict(input_data)[0]

        st.divider()

        st.success("Crop Recommendation Generated Successfully!")

        st.markdown("### 🌿 Recommended Crop")

        st.markdown(
            f"<h1 style='color:#69D58B; text-align:center;'>"
            f"{prediction.title()} 🌱</h1>",
            unsafe_allow_html=True
        )

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_data)[0]

            crop_scores = pd.DataFrame({
                "Crop": model.classes_,
                "Score": probabilities * 100
            })

            crop_scores = crop_scores.sort_values(
                "Score", ascending=False
            ).head(3)

            st.metric(
                "Top Prediction Model Score",
                f"{crop_scores.iloc[0]['Score']:.2f}%"
            )

            st.markdown("### 📊 Top 3 Crop Suggestions")

            fig, ax = plt.subplots(figsize=(8, 4))

            sns.barplot(
                data=crop_scores,
                x="Score",
                y="Crop",
                hue="Crop",
                legend=False,
                palette="Greens",
                ax=ax
            )

            ax.set_xlabel("Model Score (%)")
            ax.set_ylabel("Crop")

            st.pyplot(fig)
            plt.close(fig)

        st.info(
            "Note: These recommendations are based on "
            "the dataset and trained ML model. "
            "Actual crop suitability may vary."
        )

