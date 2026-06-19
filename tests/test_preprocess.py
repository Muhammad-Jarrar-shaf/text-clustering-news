from app.clustering.preprocess import clean_text


def test_clean_text():
    text = "Apple Launches New AI!!!"

    result = clean_text(text)

    assert result == "apple launches new ai"