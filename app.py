import streamlit as st
import pandas as pd
st.title("UEBA Dashboard 🚀")
st.write("Welcome Sona! Your cybersecurity project has started.")
data=pd.read_csv("logs.csv")
st.subheader("All logs")
st.write(data)
