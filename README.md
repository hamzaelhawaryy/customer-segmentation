# 🛍️ Customer Segmentation (Mall Customers)

Route Academy – AI/ML Final Project

## Project description
Mall customers are grouped into **6 segments** using unsupervised learning (**K-Means**) on three features: `Age`, `Annual Income (k$)` and `Spending Score (1-100)`.
Each segment gets a business name (e.g. *VIP Customers*, *Careful Rich Customers*) and a marketing idea.
A **Streamlit** app lets you enter a new customer (or upload a CSV file) and see which segment he/she belongs to.

**Demo:** _add the Streamlit Community Cloud link here after deploying_

## Pipeline
1. EDA: distributions, gender, outliers, correlations.
2. Preprocessing: drop `CustomerID`, scale the 3 features with `StandardScaler`.
3. Choosing K: elbow method + silhouette score → **K = 6**.
4. Comparing K-Means vs Gaussian Mixture vs DBSCAN → K-Means is the final model.
5. Evaluation: silhouette = 0.43, Davies-Bouldin = 0.83, Calinski-Harabasz = 135.
6. Profiling and naming the segments, then exporting the model.

## Dataset
Mall Customers dataset (200 rows, public, available on Kaggle: "Customer Segmentation Tutorial in Python").
A copy is included in `data/Mall_Customers.csv`.

## Project structure
```text
├── app.py                    # Streamlit app
├── Customer_Segmentation.ipynb   # EDA, training, evaluation, export
├── data/Mall_Customers.csv
├── model/
│   ├── __init__.py
│   ├── preprocess.py         # columns check + scaling
│   ├── predict.py            # loads the model, inference(data)
│   ├── scaler.pkl            # saved StandardScaler
│   ├── kmeans.pkl            # saved K-Means model
│   └── cluster_info.json     # segment names / descriptions
├── requirements.txt
├── README.md
└── CONTRIBUTIONS.md
```

## Run locally
```bash
git clone <your-repo-link>
cd <your-repo-folder>
pip install -r requirements.txt
streamlit run app.py
```
To re-train the model, run all cells of `Customer_Segmentation.ipynb` (it re-creates the files inside `model/`).

> If you see a scikit-learn version warning/error when loading the `.pkl` files, just re-run the notebook once to re-create them with your version.

## Team members
- Hamza Sameh
- Ahmed Sherif

Details of what each member did are in [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
