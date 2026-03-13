import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ML Models
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

# Streamlit config
st.set_page_config(page_title="Churn Prediction Dashboard", layout="wide")
st.title("📉 Customer Churn Prediction & Retention Dashboard")

# Upload data
uploaded_file = st.file_uploader("📤 Upload your churn dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.sidebar.success("✅ Data Loaded Successfully!")

    # Preprocessing
    df_clean = df.copy()
    le = LabelEncoder()
    for col in df_clean.select_dtypes(include='object'):
        df_clean[col] = le.fit_transform(df_clean[col])

    # Avoid using derived columns like 'Churn_Probability' or 'Retention_Action' as target
    target_options = [col for col in df_clean.columns if col not in ['Churn_Probability', 'Retention_Action']]
    target_col = st.sidebar.selectbox("🎯 Select Target Column", target_options,
        index=target_options.index("Churn") if "Churn" in target_options else 0)

    X = df_clean.drop(target_col, axis=1)
    y = df_clean[target_col]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    model_name = st.sidebar.selectbox("🧠 Choose ML Model", (
        "Logistic Regression", "K-Nearest Neighbors", "Decision Tree",
        "Random Forest", "Support Vector Machine", "Gradient Boosting",
        "XGBoost", "LightGBM", "CatBoost"
    ))

    models = {
        "Logistic Regression": LogisticRegression(),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(n_estimators=100),
        "Support Vector Machine": SVC(probability=True),
        "Gradient Boosting": GradientBoostingClassifier(),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
        "LightGBM": LGBMClassifier(),
        "CatBoost": CatBoostClassifier(verbose=0)
    }

    model = models[model_name]

    if st.sidebar.button("🚀 Train Model"):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        st.success(f"✅ {model_name} Accuracy: {acc:.4f}")
        st.text("📄 Classification Report")
        st.text(classification_report(y_test, y_pred))

        # Predict on test set
        y_pred = model.predict(X_test)

        # Calculate confusion matrix
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_test, y_pred)

        # Plot confusion matrix with improved formatting
        st.subheader("🔷 Confusion Matrix")

        fig_cm = plt.figure(figsize=(1, 1))  # Adjust size as needed
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=["Not Churn", "Churn"],
            yticklabels=["Not Churn", "Churn"])
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.title("Confusion Matrix")
        st.pyplot(fig_cm)


        # Churn Prediction & Strategy
        st.subheader("🎯 Churn Probability & Retention Strategy")
        churn_proba = model.predict_proba(X_scaled)[:, 1]
        df["Churn_Probability"] = churn_proba
        df["Retention_Action"] = df["Churn_Probability"].apply(lambda x: "Send Offer" if x > 0.7 else "No Action")
        st.dataframe(df[[target_col, "Churn_Probability", "Retention_Action"]].head(10))

        # Retention Action Distribution
        st.subheader("📬 Retention Action Distribution")
        action_fig = px.histogram(df, x="Retention_Action", color="Retention_Action", title="Retention Action Breakdown")
        st.plotly_chart(action_fig, use_container_width=True)

        # Churn Distribution
        st.subheader("📊 Churn Distribution")
        churn_fig = px.histogram(df, x=target_col, color=target_col, title="Churn Distribution")
        st.plotly_chart(churn_fig, use_container_width=True)

        # Feature Importance (for Tree models)
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            feat_imp_df = pd.DataFrame({"Feature": X.columns, "Importance": importances})
            feat_imp_df = feat_imp_df.sort_values(by="Importance", ascending=False)
            
            st.subheader("📌 Feature Importance")
            fig_feat = px.bar(feat_imp_df.head(10), x="Importance", y="Feature", orientation="h",
                              title="Top 10 Important Features", color="Importance")
            st.plotly_chart(fig_feat, use_container_width=True)

        # Download results
        st.subheader("📥 Download Enriched Data")
        csv_output = df.to_csv(index=False).encode("utf-8")
        st.download_button("Download Results CSV", data=csv_output, file_name="churn_predictions.csv", mime="text/csv")
