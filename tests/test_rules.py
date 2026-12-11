import numpy as np
import pandas as pd

from chorusrank.models import make_classifier, positive_score
from chorusrank.models.rules import RipperClassifier, condition_in_words, rules_in_words


def data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=["p_followers", "c_telegram_rate", "a", "b", "c"])
    y = ((X["c_telegram_rate"] > 1.3) & (X["a"] < 0)).astype(int).to_numpy()
    return X, y


def test_learns_the_planted_rule():
    X, y = data()
    model = RipperClassifier(neg_ratio=None).fit(X, y)
    features = {f for rule in model.rules for f, _ in rule}
    assert "c_telegram_rate" in features
    pred = model.predict(X)
    assert (pred[y == 1] == 1).mean() > 0.8
    assert (pred[y == 0] == 1).mean() < 0.05


def test_registered_like_other_classifiers():
    X, y = data()
    model = make_classifier("ripper", {"neg_ratio": 5}).fit(X, y)
    score = positive_score(model, X)
    assert score.shape == (len(y),)
    assert score[y == 1].mean() > score[y == 0].mean()


def test_undersampling_leaves_input_alone_and_is_repeatable():
    X, y = data()
    before = X.copy()
    a = RipperClassifier(neg_ratio=3).fit(X, y)
    b = RipperClassifier(neg_ratio=3).fit(X, y)
    pd.testing.assert_frame_equal(X, before)
    assert a.rules == b.rules


def test_missing_values_are_filled():
    X, y = data()
    model = RipperClassifier().fit(X.mask(np.random.default_rng(1).random(X.shape) < 0.1), y)
    assert np.isfinite(positive_score(model, X.assign(a=np.nan))).all()


def test_rules_in_plain_words():
    words = {"p_followers": "Followers, as log(1 + count).", "c_telegram_rate": "Share of posts linking to Telegram."}
    assert condition_in_words("p_followers", "<0.69", words) == "followers is below 0.994"
    assert condition_in_words("c_telegram_rate", "0.2-0.5", words) == "share of posts linking to Telegram is between 0.2 and 0.5"
    assert condition_in_words("c_telegram_rate", ">-0.1", words) == "share of posts linking to Telegram is above -0.1"
    X, y = data()
    sentences = rules_in_words(RipperClassifier().fit(X, y), words)
    assert sentences and all(s.startswith("Flag the account when ") for s in sentences)


def test_yes_no_features_and_large_numbers_read_plainly():
    words = {"p_has_banner": "1 when the profile has a banner.", "t_gap": "Median gap in seconds."}
    assert condition_in_words("p_has_banner", "1.0", words) == "the profile has a banner"
    assert condition_in_words("p_has_banner", "0.0", words) == "it is not the case that the profile has a banner"
    assert condition_in_words("t_gap", "<110904.2", words) == "median gap in seconds is below 110,904"
