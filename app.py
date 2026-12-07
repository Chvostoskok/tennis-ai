import streamlit as st
import pandas as pd
import math

st.set_page_config(
    page_title="Tennis AI Analyst",
    page_icon="🎾",
    layout="wide"
)

INITIAL_ELO = 1500
K_FACTOR = 32


def expected_score(a, b):
    return 1 / (1 + 10 ** ((b - a) / 400))


def prepare_data(filename):
    df = pd.read_csv(filename)
