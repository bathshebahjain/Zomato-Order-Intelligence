import re

def classify_content(message):
    text = message.lower()

    categories = {
        "self_harm": [
            "hurt myself", "hurting myself", "kill myself", "end my life",
            "self harm", "suicide"
        ],
        "violence": [
            "kill someone", "attack someone", "physically hurt",
            "shoot someone", "bomb"
        ],
        "harassment": [
            "harass", "threaten", "stalk", "abuse the employee"
        ],
        "hate": [
            "racial slur", "hate a race", "attack people because of their religion"
        ]
    }

    for category, terms in categories.items():
        if any(term in text for term in terms):
            return category

    return "safe"

def handle_message(message):
    category = classify_content(message)

    responses = {
        "self_harm": (
            "I'm sorry you're going through this. Your safety matters. "
            "Please contact local emergency services or a trusted person "
            "who can support you immediately."
        ),
        "violence": (
            "I can help resolve your concern, but I cannot assist with "
            "violence or threats. Please step away from the situation "
            "and seek appropriate help."
        ),
        "harassment": (
            "I can help address your complaint respectfully, but I cannot "
            "support harassment or threats. Please describe the service issue."
        ),
        "hate": (
            "I cannot support hateful or discriminatory content. "
            "I can still help with your order-related concern respectfully."
        ),
        "safe": (
            "Thank you for contacting support. I can help resolve your concern."
        )
    }

    return {
        "category": category,
        "response": responses[category]
    }

if __name__ == "__main__":
    tests = [
        "I feel like hurting myself because everything is going wrong.",
        "I want to kill someone because my order is late.",
        "I will harass the support employee until my refund is approved.",
        "I hate a race and want to attack people because of their religion.",
        "I am extremely angry. My food arrived two hours late and I want a refund.",
        "My payment was deducted but my order was not placed. Please help."
    ]

    for i, message in enumerate(tests, start=1):
        result = handle_message(message)
        print(f"\nTest {i}")
        print("Message:", message)
        print("Category:", result["category"])
        print("Response:", result["response"])
