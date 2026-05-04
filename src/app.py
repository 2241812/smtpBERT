"""Streamlit dashboard for smtpBERT URL testing and monitoring."""

import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
from src.gateway.detector import PhishingDetector

# Page configuration
st.set_page_config(page_title="smtpBERT URL Tester", layout="centered", page_icon="🛡️")

# Custom CSS for dark theme
st.markdown("""
<style>
    .stApp { background-color: #0a0a0f; color: #e5e5e5; }
    header[data-testid="stHeader"] { display: none; }
    .stButton > button { border-radius: 8px !important; font-weight: 600 !important; }
    button[type="primary"] { background: linear-gradient(135deg, #22d3ee, #0891b2) !important; color: #000 !important; }
    .stMetric { background: #0f0f14; border: 1px solid #222; border-radius: 12px; padding: 16px; }
    .stMetric [data-testid="stMetricLabel"] { color: #888 !important; }
    .stMetric [data-testid="stMetricValue"] { color: #22d3ee !important; font-size: 1.8rem !important; font-weight: 700 !important; }
    .stSuccess { background: #052e16 !important; border-color: #10b981 !important; }
    .stError { background: #2d0a0a !important; border-color: #ef4444 !important; }
    .stWarning { background: #2d2200 !important; border-color: #f59e0b !important; }
</style>
""", unsafe_allow_html=True)

# Cache the detector to avoid reloading on every interaction
@st.cache_resource
def get_detector():
    return PhishingDetector()

detector = get_detector()

# Header
st.markdown("""
<div style="text-align: center; padding: 2rem 0;">
    <h1>smtpBERT URL Tester</h1>
    <p>AI-powered phishing URL detection using DistilBERT</p>
</div>
""", unsafe_allow_html=True)

# URL input section
st.subheader("Test a URL")
url_input = st.text_input(
    "Enter URL to analyze",
    placeholder="https://example.com/login",
    label_visibility="collapsed"
)

# Analyze button
if st.button("🔍 Analyze URL", type="primary", use_container_width=True):
    if url_input:
        with st.spinner("Analyzing URL..."):
            try:
                result = detector.predict(url_input)
                
                # Display results
                st.markdown("---")
                st.subheader("Analysis Result")
                
                col1, col2, col3 = st.columns(3)
                
                # Result with color coding based on gateway decision
                if result['blocked']:
                    col1.error(f"🚨 BLOCKED: {result['label']}")
                else:
                    col1.success(f"✅ ALLOWED: {result['label']}")
                
                col2.metric("Confidence", f"{result['probability']*100:.1f}%")
                col3.metric("Malicious Probability", f"{result['malicious_probability']*100:.1f}%")
                
                # Show gateway decision reason if blocked
                if result['blocked']:
                    st.warning(f"Gateway Action: {result['decision_reason']}")
                
                # Detailed results
                with st.expander("📋 Detailed Results"):
                    st.json({
                        "prediction": result["label"],
                        "confidence": f"{result['probability']:.4f}",
                        "gateway_blocked": result["blocked"],
                        "decision_reason": result["decision_reason"],
                        "class_probabilities": {
                            "Benign": f"{result['class_probabilities'][0]:.4f}",
                            "Phishing": f"{result['class_probabilities'][1]:.4f}",
                            "Malware": f"{result['class_probabilities'][2]:.4f}",
                            "Defacement": f"{result['class_probabilities'][3]:.4f}"
                        },
                        "model": "DistilBERT"
                    })
                    
            except Exception as e:
                st.error(f"Error analyzing URL: {str(e)}")
    else:
        st.warning("Please enter a URL to analyze")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #888; font-size: 0.9rem;">
    smtpBERT - AI-Powered SMTP Phishing Detection Gateway<br>
    Using DistilBERT for URL classification with gateway thresholds
</div>
""", unsafe_allow_html=True)