"""
Unit tests for Phase 4 text normalization and unfitted TF-IDF feature builders.

Run from the project root:
    python -m unittest discover -s tests -v
"""

import unittest

from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from src.features.text_normalizer import (
    TextNormalizer,
    decode_html_entities,
    normalize_text,
)
from src.features.tfidf_features import (
    build_char_tfidf,
    build_combined_tfidf,
    build_word_tfidf,
)


class TestTextNormalizer(unittest.TestCase):
    def test_empty_and_missing_inputs(self) -> None:
        for val in ["", "   ", "\n\t\r ", None, float("nan")]:
            for mode in ("minimal", "balanced", "aggressive"):
                self.assertEqual(normalize_text(val, mode=mode), "", f"Failed for {val!r} ({mode})")

    def test_invalid_mode_raises(self) -> None:
        with self.assertRaises(ValueError):
            normalize_text("Hello world", mode="extreme")  # type: ignore[arg-type]

    def test_html_entities_single_and_double_escaped(self) -> None:
        raw = "Sales &amp; Marketing&nbsp;&gt; Senior Role&#39;s &amp;amp; Perks &rsquo;24"
        decoded = decode_html_entities(raw)
        self.assertIn("Sales & Marketing", decoded)
        self.assertIn("Role's", decoded)
        self.assertIn("& Perks", decoded)
        self.assertNotIn("&amp;", decoded)
        self.assertNotIn("&nbsp;", decoded)

        bal = normalize_text(raw, mode="balanced")
        self.assertNotIn("amp", bal.split())
        self.assertNotIn("nbsp", bal.split())
        self.assertIn("sales", bal)
        self.assertIn("marketing", bal)
        self.assertIn("role's", bal)

    def test_html_tags_and_script_removal(self) -> None:
        raw = (
            "<script>alert('xss')</script>"
            "<style>.x{color:red}</style>"
            "<p>Apply <b>now</b> via <a href='https://evil.example/a'>our link</a>.<br/>Thanks!</p>"
        )
        out = normalize_text(raw, mode="balanced")
        self.assertNotIn("script", out)
        self.assertNotIn("alert", out)
        self.assertNotIn("color", out)
        self.assertNotIn("<p>", out)
        self.assertNotIn("<b>", out)
        self.assertNotIn("evil.example", out)
        self.assertIn("apply now via __url__ our link thanks", out)

    def test_emscad_placeholders_glued_and_spaced(self) -> None:
        raw = (
            "Apply at #URL_4708e598004bb0a85bf09f9eecc0a8f1#Apply now "
            "or email #EMAIL_897dfb1f33f6c34f2bed521623e9808a# "
            "or call #PHONE_c90b6ca89acd18d9e31ea3590b4ad766#"
        )
        out = normalize_text(raw, mode="balanced")
        tokens = out.split()
        self.assertIn("__url__", tokens)
        self.assertIn("__email__", tokens)
        self.assertIn("__phone__", tokens)
        # Ensure glued `#URL_...#Apply` did NOT fuse into `__url__apply`.
        self.assertIn("apply", tokens)
        self.assertNotIn("__url__apply", tokens)
        self.assertNotIn("4708e598004bb0a85bf09f9eecc0a8f1", out)

    def test_real_urls_emails_and_phones(self) -> None:
        raw = (
            "Visit https://bit.ly/job123 or www.example-jobs.com/apply. "
            "Send CV to recruiter.hr@gmail.com or call +91 98765 43210 / (555) 123-4567."
        )
        out = normalize_text(raw, mode="balanced")
        tokens = out.split()
        self.assertEqual(tokens.count("__url__"), 2)
        self.assertEqual(tokens.count("__email__"), 1)
        self.assertEqual(tokens.count("__phone__"), 2)
        self.assertNotIn("gmail.com", out)
        self.assertNotIn("98765", out)

    def test_currency_numbers_percent_preserved_and_not_confused_with_phone(self) -> None:
        raw = "Salary $80-$130,000/yr, stipend ₹25,000, bonus £1,500 or €500! 100% remote (2012-2014)."
        out = normalize_text(raw, mode="balanced")
        tokens = out.split()
        for expected in ["$", "80", "130000", "₹", "25000", "£", "1500", "€", "500", "100", "%", "2012", "2014"]:
            self.assertIn(expected, tokens, f"Missing expected token {expected!r} in {tokens}")
        # Must NOT misclassify salary ranges or years as phone numbers.
        self.assertNotIn("__phone__", tokens)

    def test_repeated_urgency_punctuation(self) -> None:
        raw = "URGENT HIRING!!! Earn money fast?? Apply today."
        out = normalize_text(raw, mode="balanced")
        tokens = out.split()
        self.assertIn("!!", tokens)
        self.assertIn("??", tokens)
        # Single period removed.
        self.assertNotIn("today.", tokens)
        self.assertIn("today", tokens)

    def test_unusual_unicode_characters(self) -> None:
        raw = "“Great\u00a0ﬁt” — role\u200b• café résumé 🚀 ₹5000"
        out = normalize_text(raw, mode="balanced")
        self.assertNotIn("\u00a0", out)
        self.assertNotIn("\u200b", out)
        self.assertIn("fit", out)       # NFKC ligature ﬁ -> fi
        self.assertIn("café", out)
        self.assertIn("résumé", out)
        self.assertIn("₹", out.split())
        self.assertIn("5000", out.split())
        self.assertNotIn("🚀", out)

    def test_mode_comparison_balanced_vs_aggressive(self) -> None:
        raw = "Earn $500/week!! 100% remote. Contact hr@scam.test https://bit.ly/x &amp; start!"
        minimal = normalize_text(raw, mode="minimal")
        balanced = normalize_text(raw, mode="balanced")
        aggressive = normalize_text(raw, mode="aggressive")

        # Minimal keeps raw URL and email.
        self.assertIn("https://bit.ly/x", minimal)
        self.assertIn("hr@scam.test", minimal)
        # Balanced preserves semantic cues, numbers, currency, urgency.
        self.assertIn("__url__", balanced)
        self.assertIn("__email__", balanced)
        self.assertIn("$", balanced.split())
        self.assertIn("500", balanced.split())
        self.assertIn("%", balanced.split())
        self.assertIn("!!", balanced.split())
        # Aggressive strips all of those cues.
        for lost in ["__url__", "__email__", "$", "500", "%", "!!"]:
            self.assertNotIn(lost, aggressive.split())
        self.assertIn("earn", aggressive.split())

    def test_idempotency_and_transformer_api(self) -> None:
        sample = "Pay $1,500!! Apply at https://example.org &amp; email test@example.org\u00a0now."
        once = normalize_text(sample, mode="balanced")
        twice = normalize_text(once, mode="balanced")
        self.assertEqual(once, twice)

        originals = [sample, ""]
        norm = TextNormalizer(mode="balanced")
        transformed = norm.fit_transform(originals)
        self.assertEqual(transformed, [once, ""])
        # Original input list is untouched.
        self.assertEqual(originals[0], sample)

    # --- CodeRabbit Phase 4 regression tests ---

    def test_angle_bracket_email_preserved_through_html_removal(self) -> None:
        raw = "Email <jobs@example.com>"
        self.assertEqual(normalize_text(raw, mode="balanced"), "email __email__")
        # Minimal mode keeps the unwrapped email address verbatim (lowercased).
        self.assertEqual(normalize_text(raw, mode="minimal"), "email jobs@example.com")
        # HTML-escaped angle-bracket email (`&lt;jobs@example.com&gt;`) also preserved.
        self.assertEqual(
            normalize_text("Email &lt;jobs@example.com&gt;", mode="balanced"),
            "email __email__",
        )
        # Emails inside <script> / <style> blocks must still be removed.
        mixed = "<script>var x='leak@evil.test';</script><p>Email <jobs@example.com></p>"
        self.assertEqual(normalize_text(mixed, mode="balanced"), "email __email__")

    def test_www_inside_email_address_not_split_as_url(self) -> None:
        # Finding 2: `jobs@www.example.com` -> `__email__`, not `jobs __url__`.
        self.assertEqual(normalize_text("jobs@www.example.com", mode="balanced"), "__email__")
        self.assertEqual(
            normalize_text("Email <jobs@www.example.com>", mode="balanced"),
            "email __email__",
        )
        # Standalone `www.` URLs still normalize to `__url__`.
        self.assertEqual(
            normalize_text("Visit www.example.com/apply today", mode="balanced"),
            "visit __url__ today",
        )
        # URLs containing email query parameters normalize to a single `__url__`.
        self.assertEqual(
            normalize_text("Apply at https://example.com/form?email=jobs@www.example.com", mode="balanced"),
            "apply at __url__",
        )
        self.assertEqual(
            normalize_text("Apply at www.example.com/form?email=jobs@example.com", mode="balanced"),
            "apply at __url__",
        )

    def test_international_phone_numbers_two_digit_area_code(self) -> None:
        self.assertEqual(
            normalize_text("Call +44 20 7946 0958", mode="balanced"),
            "call __phone__",
        )
        self.assertEqual(
            normalize_text("Call +44-20-7946-0958 or +91 98765 43210", mode="balanced"),
            "call __phone__ or __phone__",
        )
        # Confirm salary ranges and years remain excluded.
        self.assertNotIn(
            "__phone__",
            normalize_text("Salary $80-$130,000/yr, founded 2012-2014 (+20% bonus)", mode="balanced").split(),
        )

    def test_trailing_urgency_markers_separated_from_url(self) -> None:
        self.assertEqual(
            normalize_text("Apply https://example.com!!", mode="balanced"),
            "apply __url__ !!",
        )
        self.assertEqual(
            normalize_text("Apply https://example.com??", mode="balanced"),
            "apply __url__ ??",
        )
        self.assertEqual(
            normalize_text("Apply www.example.com/jobs?ref=123!!", mode="balanced"),
            "apply __url__ !!",
        )
        # Ordinary URL with query string remains intact as one `__url__`.
        self.assertEqual(
            normalize_text("Apply https://example.com/apply?id=42&src=web", mode="balanced"),
            "apply __url__",
        )
        # Verify combined edge case + idempotency.
        combined = "Email <jobs@www.example.com> or visit https://example.com!! Call +44 20 7946 0958"
        once = normalize_text(combined, mode="balanced")
        self.assertEqual(once, "email __email__ or visit __url__ !! call __phone__")
        self.assertEqual(normalize_text(once, mode="balanced"), once)

    def test_signed_compensation_not_mistaken_for_phone(self) -> None:
        out = normalize_text("Bonus +100000 USD", mode="balanced")
        self.assertNotIn("__phone__", out.split())
        self.assertIn("100000", out.split())
        self.assertIn("usd", out.split())
        # Also ensure short grouped `+` values, currency, percents, salary ranges & years stay intact.
        extra = normalize_text(
            "Raise +10 5000, equity +1500000, +20% bonus, $80-$130,000/yr (2012-2014).",
            mode="balanced",
        )
        tokens = extra.split()
        self.assertNotIn("__phone__", tokens)
        for expected in ["5000", "1500000", "20", "%", "$", "80", "130000", "2012", "2014"]:
            self.assertIn(expected, tokens)
        # Valid international phone numbers (grouped & compact E.164) still normalize to `__phone__`.
        for phone in ["+44 20 7946 0958", "+91 98765 43210", "+91 80 42821630", "+919876543210"]:
            self.assertEqual(normalize_text(f"Call {phone}", mode="balanced"), "call __phone__")

    def test_html_angle_urls_and_anchor_href_preserved_as_url_token(self) -> None:
        # Angle-wrapped URL
        self.assertEqual(normalize_text("<https://example.com>", mode="balanced"), "__url__")
        self.assertEqual(normalize_text("Apply <https://example.com>!!", mode="balanced"), "apply __url__ !!")
        # Anchor href URLs (double-quoted, single-quoted, HTML-escaped)
        self.assertEqual(
            normalize_text('<a href="https://example.com">Apply</a>', mode="balanced"),
            "__url__ apply",
        )
        self.assertEqual(
            normalize_text("&lt;a href=&quot;https://example.com/job?id=1&quot;&gt;Apply&lt;/a&gt;", mode="balanced"),
            "__url__ apply",
        )
        self.assertNotIn("example.com", normalize_text('<a href="https://example.com">Apply</a>', mode="balanced"))
        # Non-URL hrefs stay stripped without adding `__url__`.
        self.assertEqual(normalize_text('<a href="#section">Jump</a>', mode="balanced"), "jump")
        # URLs inside <script>/<style> blocks must still be removed completely.
        script_url = '<script>location="https://evil.example";</script><style>body{background:url(https://evil.example/bg)}</style>Hi'
        self.assertEqual(normalize_text(script_url, mode="balanced"), "hi")
        # Angle-bracket emails continue to work alongside angle-wrapped URLs.
        mixed = 'Email <jobs@example.com> or <https://example.com> <a href="www.example.com/jobs">here</a>'
        self.assertEqual(
            normalize_text(mixed, mode="balanced"),
            "email __email__ or __url__ __url__ here",
        )

    def test_mailto_and_tel_anchor_targets_preserved(self) -> None:
        self.assertEqual(
            normalize_text('<a href="mailto:jobs@example.com">Email us</a>', mode="balanced"),
            "__email__ email us",
        )
        self.assertEqual(
            normalize_text('<a href="mailto:jobs@example.com?subject=Role">Apply</a>', mode="balanced"),
            "__email__ apply",
        )
        self.assertEqual(
            normalize_text('<a href="tel:+44 20 7946 0958">Call us</a>', mode="balanced"),
            "__phone__ call us",
        )
        self.assertEqual(
            normalize_text('<a href="tel:+919876543210">Call</a>', mode="balanced"),
            "__phone__ call",
        )
        # Fragment-only and script links stay excluded.
        self.assertEqual(normalize_text('<a href="#section">Jump</a>', mode="balanced"), "jump")
        self.assertEqual(
            normalize_text('<script>x="mailto:leak@evil.test"</script>Hi', mode="balanced"),
            "hi",
        )

    def test_slash_phone_idempotency_and_date_exclusions(self) -> None:
        for phone_text in [
            "Call 555/123/4567",
            "Call 555-123-4567",
            "Call 555.123.4567",
            "Call 555 123 4567",
            "Call +44/20/7946/0958",
        ]:
            once = normalize_text(phone_text, mode="balanced")
            twice = normalize_text(once, mode="balanced")
            self.assertEqual(once, "call __phone__", f"Failed first pass for {phone_text!r}")
            self.assertEqual(twice, once, f"Not idempotent for {phone_text!r}")

        # Dates, ratios, salary ranges, and years must NOT become `__phone__`.
        non_phones = "Date 2024/12/25 or 12/05/2024, hours 24/7/365, pay $80/$130,000, years 2012-2014."
        out = normalize_text(non_phones, mode="balanced")
        self.assertNotIn("__phone__", out.split())
        self.assertEqual(normalize_text(out, mode="balanced"), out)


class TestTfidfBuilders(unittest.TestCase):
    def test_builders_return_unfitted_estimators(self) -> None:
        for estimator in [build_word_tfidf(), build_char_tfidf(), build_combined_tfidf()]:
            with self.assertRaises(NotFittedError):
                check_is_fitted(estimator)

    def test_word_tfidf_preserves_balanced_tokens(self) -> None:
        docs = [
            "earn $ 500 weekly !! email __email__ visit __url__ 100 % remote",
            "earn $ 500 bonus email __email__ call __phone__ ₹ 20000",
            "software engineer team building python apis",
            "data entry remote !! visit __url__ 100 % flexible",
        ]
        vec = build_word_tfidf(min_df=1, max_df=1.0, ngram_range=(1, 1))
        X = vec.fit_transform(docs)
        vocab = set(vec.get_feature_names_out())
        self.assertEqual(X.shape[0], 4)
        for token in ["$", "500", "₹", "20000", "%", "!!", "__url__", "__email__", "__phone__"]:
            self.assertIn(token, vocab, f"TF-IDF dropped important token: {token!r}")


if __name__ == "__main__":
    unittest.main()
