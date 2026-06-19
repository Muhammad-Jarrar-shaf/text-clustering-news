import re


def clean_text(text: str) -> str:
    """
    Clean headline text.

    Steps:
    1. Lowercase
    2. Remove punctuation
    3. Remove extra spaces
    """

    text = text.lower()

    text = re.sub(r"[^a-z0-9\s]", "", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text