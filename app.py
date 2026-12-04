import streamlit as st
import requests




url = st.secrets["API_URL"]


query = st.text_input("query")


if st.button("click me"):


    response = requests.get(f"{url}/odor_map_agent", params={"query":query})
    st.write(response.json())
