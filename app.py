import streamlit as st
import pandas as pd
from recommender import recommend_foods

st.set_page_config(page_title="Food Recommender", layout="centered")
st.title("🥗 Food Recommender")
st.write("Type a query like 'high protein foods' or 'similar to chicken'")

# load processed data (expects preprocessing.py output)
df = pd.read_csv("processed_nutrition.csv")

query = st.text_input("Enter your query here", "")

if st.button("Search"):
    if not query.strip():
        st.warning("Please enter a query")
    else:
        try:
            results, explanation, diag = recommend_foods(query, df, top_k=3)
            st.subheader("Top results:")
            for r in results:
                st.markdown(f"**{r['Food']}** — Protein: {r.get('Protein','N/A')} g, Energy: {r.get('Energy','N/A')} kcal")
            st.write("Explanation:", explanation)
            st.write("Diagnostics:", diag)
        except Exception as e:
            st.error("Error: " + str(e))
