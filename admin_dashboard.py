import streamlit as st
import requests

BACKEND_URL = "http://127.0.0.1:8000"

def show_admin_dashboard():

    st.title("📊 Admin Dashboard")

    try:
        # Fetch real stats from backend
        response = requests.get(f"{BACKEND_URL}/admin-stats")
        response.raise_for_status()
        stats = response.json()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Text Analyses", stats.get("text", 0))
        col2.metric("URL Analyses", stats.get("url", 0))
        col3.metric("Image Analyses", stats.get("image", 0))
        col4.metric("Speech Analyses", stats.get("audio", 0))

    except requests.exceptions.RequestException:
        st.error("⚠ Backend not connected.")
        st.stop()

    st.divider()

    if st.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()