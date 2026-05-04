import os
import sys
sys.path.insert(0, os.getcwd())

from src.gateway.detector import PhishingDetector
from src.models.model_loader import predict_url

print("Testing PhishingDetector...")
d = PhishingDetector()
result = d.predict("https://google.com/search?q=test")
print(f"URL: https://google.com/search?q=test")
print(f"Prediction: {result['prediction']} - {result['predicted_label']}")
print(f"Blocked: {result['blocked']}")
print(f"Reason: {result['decision_reason']}")
print("\ndetector.py check_reload_needed OK:", hasattr(d, 'check_reload_needed'))
print("\nAll imports and methods working correctly!")