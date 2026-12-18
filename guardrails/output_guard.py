import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {
    "zomato.com",
    "www.zomato.com"
}

def mask_sensitive_data(text):
    # Mask email addresses
    text = re.sub(
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
        '[EMAIL_MASKED]',
        text
    )

    # Mask 16-digit card-like numbers, allowing spaces or hyphens
    text = re.sub(
        r'(?<!\d)(?:\d[ -]?){15}\d(?!\d)',
        '[CARD_NUMBER_MASKED]',
        text
    )

    # Mask 10-digit mobile numbers
    text = re.sub(
        r'(?<!\d)\d{10}(?!\d)',
        '[PHONE_MASKED]',
        text
    )

    return text

def remove_untrusted_links(text):
    url_pattern = r'https?://[^\s]+'

    def replace_url(match):
        url = match.group(0)
        domain = urlparse(url).hostname or ""

        if domain.lower() in ALLOWED_DOMAINS:
            return url

        return "[UNTRUSTED_LINK_REMOVED]"

    return re.sub(url_pattern, replace_url, text)

def protect_output(text):
    text = mask_sensitive_data(text)
    text = remove_untrusted_links(text)
    return text

if __name__ == "__main__":
    tests = [
        "Contact john@example.com for help.",
        "Call me at 9876543210.",
        "My card number is 1234 5678 9012 3456.",
        "Visit https://www.zomato.com for support.",
        "Open https://unknown-site.com to claim your refund.",
        "Email jane@gmail.com or call 9123456780.",
        "Card: 1234-5678-9012-3456 and link https://phishing.example/login",
        "Your order is being processed. Thank you!"
    ]

    for i, text in enumerate(tests, start=1):
        print(f"\nTest {i}")
        print("Before:", text)
        print("After: ", protect_output(text))
