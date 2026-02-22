import streamlit as st
from login_wrapper import login
from admin_dashboard import show_admin_dashboard
import runpy

# -----------------------------
# LOGIN FIRST
# -----------------------------

login()

# -----------------------------
# SIDEBAR MENU
# -----------------------------

system_menu = st.sidebar.radio(
    "System",
    ["Main Application", "Admin Dashboard"]
)

# -----------------------------
# ADMIN DASHBOARD
# -----------------------------

if system_menu == "Admin Dashboard":
    show_admin_dashboard()
    st.stop()

# -----------------------------
# LOAD MAIN APP SAFELY
# -----------------------------

if system_menu == "Main Application":
    runpy.run_path("app.py")