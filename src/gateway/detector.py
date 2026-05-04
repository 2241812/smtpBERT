import logging
import os
from typing import Any, Dict

from src.models.model_loader import predict_url, get_model_loader

logger = logging.getLogger("gateway")

LABEL_MAP = {0: "Benign", 1: "Phishing", 2: "Malware", 3: "Defacement"}


class PhishingDetector:

    def __init__(self):
        self.block_labels = {1, 2, 3}
        self.malicious_threshold = 0.65
        self.class_thresholds = {1: 0.60, 2: 0.55, 3: 0.55}
        logger.info("PhishingDetector initialized")

    def predict(self, url: str) -> Dict[str, Any]:
        result = predict_url(url)
        prediction = result["prediction"]
        confidence = result["probability"]
        malicious_probability = result["malicious_probability"]

        blocked, reason = self._should_block(
            prediction, confidence, malicious_probability
        )

        return {
            **result,
            "blocked": blocked,
            "decision_reason": reason,
        }

    def _should_block(
        self, prediction: int, confidence: float, malicious_probability: float
    ) -> tuple[bool, str]:
        if prediction not in self.block_labels:
            return False, "predicted-benign"

        class_threshold = self.class_thresholds.get(
            prediction, self.malicious_threshold
        )
        confidence_gate = confidence >= class_threshold
        malicious_gate = malicious_probability >= self.malicious_threshold
        blocked = confidence_gate or malicious_probability

        if blocked:
            return (
                True,
                f"blocked(label={prediction}, confidence={confidence:.3f}, "
                f"malicious={malicious_probability:.3f})",
            )
        return (
            False,
            f"below-threshold(label={prediction}, confidence={confidence:.3f}, "
            f"malicious={malicious_probability:.3f})",
        )

    def check_reload_needed(self) -> bool:
        loader = get_model_loader()
        model_path = os.path.join(loader.model_dir, "pytorch_model.bin")
        
        if not hasattr(self, '_last_model_time'):
            self._last_model_time = os.path.getmtime(model_path) if os.path.exists(model_path) else 0
            return False
            
        current_time = os.path.getmtime(model_path) if os.path.exists(model_path) else 0
        if current_time > self._last_model_time:
            logger.info("New model detected on disk. Forcing reload...")
            loader._load_model() 
            self._last_model_time = current_time
            return True
            
        return False