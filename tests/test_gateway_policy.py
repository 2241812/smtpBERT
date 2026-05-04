import unittest

from src.gateway.policy import extract_urls, label_name


class GatewayPolicyTest(unittest.TestCase):
    def test_extract_urls(self):
        text = "Safe: https://example.com and suspicious http://bad.example/login"
        urls = extract_urls(text)
        self.assertEqual(len(urls), 2)
        self.assertIn("https://example.com", urls)

    def test_label_name(self):
        self.assertEqual(label_name(1), "Phishing")
        self.assertEqual(label_name(3), "Defacement")


if __name__ == "__main__":
    unittest.main()
