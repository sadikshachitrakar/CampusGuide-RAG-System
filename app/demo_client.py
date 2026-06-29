import requests
import streamlit as st

st.set_page_config(page_title="CampusGuide", page_icon="🎓")
st.title("CampusGuide Agentic Assistant")

api_url = st.text_input("API URL", "http://localhost:8000/ask")
question = st.text_area("Question", "What are the core courses required for Data Science?")

if st.button("Ask"):
    response = requests.post(api_url, json={"question": question}, timeout=60)
    response.raise_for_status()
    data = response.json()

    st.subheader("Answer")
    st.write(data["answer"])

    st.subheader("Run details")
    st.json(
        {
            "route": data["route"],
            "status": data["status"],
            "iterations": data["iterations"],
            "verification_passed": data["verification_passed"],
            "tool_results_count": data["tool_results_count"],
        }
    )

    if data.get("citations"):
        st.subheader("Citations")
        st.write(data["citations"])
