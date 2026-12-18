import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from model.predict import inference, get_clustered_data, get_cluster_info
from model.preprocess import FEATURES

st.set_page_config(page_title="Customer Segmentation", page_icon="🛍️", layout="wide")

st.title("🛍️ Customer Segmentation")
st.write("Enter a customer's data and the model (K-Means) will tell you which segment he/she belongs to.")


@st.cache_data
def load_data():
    return get_clustered_data()


data = load_data()

tab1, tab2, tab3 = st.tabs(["👤 One customer", "📂 Many customers (CSV)", "📊 About the segments"])

# ---------------- Tab 1: one customer ----------------
with tab1:
    col1, col2, col3 = st.columns(3)
    age = col1.slider("Age", 18, 80, 30)
    income = col2.slider("Annual Income (k$)", 10, 150, 60)
    spending = col3.slider("Spending Score (1-100)", 1, 100, 50)

    if st.button("Predict segment", type="primary"):
        customer = {"Age": age, "Annual Income (k$)": income, "Spending Score (1-100)": spending}
        result = inference(customer)[0]

        st.success(f"Segment: **{result['segment']}**  (closeness {result['confidence']:.1f}%)")
        st.write(f"**Who are they?** {result['description']}")
        st.write(f"**Marketing idea:** {result['action']}")

        left, right = st.columns(2)

        with left:
            st.subheader("Closeness to each segment")
            scores = pd.Series(result["all_scores"]).sort_values()
            st.bar_chart(scores, horizontal=True)
            st.caption("K-Means has no real probabilities, so this is the closeness of the customer to each segment center.")

        with right:
            st.subheader("Where is this customer?")
            fig, ax = plt.subplots(figsize=(6, 4.5))
            sns.scatterplot(data=data, x="Annual Income (k$)", y="Spending Score (1-100)",
                            hue="Segment", palette="tab10", s=50, ax=ax)
            ax.scatter(income, spending, c="black", marker="*", s=400, label="New customer")
            ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
            st.pyplot(fig)

# ---------------- Tab 2: CSV ----------------
with tab2:
    st.write("Upload a CSV file that has these columns: " + ", ".join(f"`{c}`" for c in FEATURES))
    file = st.file_uploader("Choose a CSV file", type="csv")

    if file is not None:
        try:
            df_up = pd.read_csv(file)
            results = inference(df_up)
            df_up["Segment"] = [r["segment"] for r in results]
            df_up["Closeness %"] = [round(r["confidence"], 1) for r in results]

            st.dataframe(df_up)
            st.bar_chart(df_up["Segment"].value_counts())
            st.download_button("Download results", df_up.to_csv(index=False).encode("utf-8"),
                               file_name="segments.csv", mime="text/csv")
        except Exception as e:
            st.error(f"Could not process the file: {e}")

# ---------------- Tab 3: segments ----------------
with tab3:
    info = get_cluster_info()
    summary = data.groupby("Segment").agg(
        Customers=("Segment", "size"),
        Avg_Age=("Age", "mean"),
        Avg_Income=("Annual Income (k$)", "mean"),
        Avg_Spending=("Spending Score (1-100)", "mean"),
    ).round(1)
    st.dataframe(summary)

    for c in info.values():
        with st.expander(c["name"]):
            st.write(c["description"])
            st.write("**Marketing idea:** " + c["action"])
