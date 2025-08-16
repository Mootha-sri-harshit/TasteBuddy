# frontend/app.py
import streamlit as st
import requests
import pandas as pd

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Hybrid Food Recommender", layout="wide")
st.title("🍴 Hybrid Food & Restaurant Recommender System")

st.markdown("Enter your user ID  to see recommendations and order history.")

user_id = st.number_input("User ID", min_value=0, value=0, step=1)

st.header("🍽️ Restaurant Recommendations")
k = st.slider("Top-K Recommendations", 1, 20, 5)

if st.button("Get Recommendations"):
    try:
        resp = requests.post(f"{API_URL}/recommend", json={"user_id": int(user_id), "k": int(k)})
        if resp.status_code == 200:
            data = resp.json()
            if "error" in data:
                st.error(data["error"])
            else:
                recs = data.get("recommendations", [])
                if not recs:
                    st.info("No recommendations returned.")
                else:
                    st.success(f"Top {len(recs)} recommendations for user {user_id}")
                    for i, r in enumerate(recs, start=1):
                        cols = st.columns([1,3,2,2])
                        with cols[0]:
                            st.markdown(f"**{i}.**")
                        with cols[1]:
                            st.markdown(f"**Restaurant ID:** {r['restaurant_id']}")
                            st.markdown(f"**Cuisine:** {r.get('cuisine','-')}")
                        with cols[2]:
                            price = r.get('price')
                            if price is not None:
                                st.markdown(f"**Price:** ₹{int(price)}")
                            else:
                                st.markdown("**Price:** -")
                            st.markdown(f"**Avg Rating:** {r.get('avg_rating', 0.0):.2f}")
                        with cols[3]:
                            st.markdown(f"**Score:** {r.get('score', 0.0):.3f}")
                        st.write("---")
        else:
            st.error(f"API error: {resp.status_code}")
    except Exception as e:
        st.error(f"Request failed: {e}")

st.header("🔍 User Order History")
if st.button("Get Order History"):
    try:
        response = requests.get(f"{API_URL}/user/{user_id}/history")
        if response.status_code == 200:
            data = response.json()
            if not data:
                st.info(f"No order history found for user {user_id}.")
            elif "message" in data:
                st.warning(data["message"])
            else:
                df = pd.DataFrame(data)
                st.dataframe(df, use_container_width=True)
        else:
            st.error(f"Error fetching order history. Status code: {response.status_code}")
    except Exception as e:
        st.error(f"Request failed: {e}")
