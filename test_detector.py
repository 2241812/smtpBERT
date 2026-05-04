#!/usr/bin/env python
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.gateway.detector import PhishingDetector

# Initialize detector
detector = PhishingDetector()
print("Detector initialized successfully")

# Test URLs
test_cases = [
    ("http://google.com", "Should be Benign"),
    ("http://github.com", "Should be Benign"), 
    ("http://stackoverflow.com", "Should be Benign"),
    ("http://paypal-security-update.net/login.php", "Likely Phishing"),
    ("http://amaz0n-deals.today/promo", "Likely Phishing"),
    ("http://microsoft-account-verify.info/signin", "Likely Phishing"),
]

print("\nTesting URL classifications:")
print("-" * 60)

for url, description in test_cases:
    result = detector.predict(url)
    label_name = ["Benign", "Phishing", "Malware", "Defacement"][result["prediction"]]
    status = "BLOCKED" if result["blocked"] else "ALLOWED"
    print(f"{url:<40} | {label_name:<12} | {status:<8} | {description}")
    if result["blocked"]:
        print(f"  Reason: {result['decision_reason']}")
    print()