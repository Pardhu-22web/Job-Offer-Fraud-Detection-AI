"""
Unit tests for Phase 7.3 explainable rule-based fraud signal detection.
"""

import json
import time
import unittest

from src.inference.rule_engine import RULES, detect_fraud_signals
from src.inference.schemas import MAX_MESSAGE_CHARS, DetectedSignal


class TestRuleEngineFamilies(unittest.TestCase):
    def test_upfront_payment_positive_and_negative(self) -> None:
        positives = [
            "Please pay a registration fee of $50 to proceed.",
            "Candidates must pay refundable security deposit before onboarding.",
            "Transfer a training fee of Rs. 2000 to confirm your slot.",
            "A refundable registration fee of $50.00 is mandatory before joining.",
            "Send payment via bitcoin or Google Play gift card to complete hiring.",
            "Wire $200 via Zelle to secure your laptop before day one.",
            "Transfer $50 via Venmo or Cash App or UPI or Paytm to proceed.",
            "Deposit the check and wire the remaining amount to our equipment vendor.",
        ]
        for msg in positives:
            sigs = detect_fraud_signals(msg)
            self.assertIn("upfront_payment", {s.family for s in sigs}, msg)

        negatives = [
            "We never charge registration fees or security deposits.",
            "No upfront payment or training fee is required at any stage.",
            "Beware of scams: do not pay any registration fee for interviews.",
            "If anyone asks you to pay a security deposit, report it immediately.",
            "Compensation includes a relocation bonus and reimbursement for approved travel.",
            "Customers can use UPI or Paytm for store refunds.",
        ]
        for msg in negatives:
            sigs = detect_fraud_signals(msg)
            self.assertNotIn("upfront_payment", {s.family for s in sigs}, msg)

    def test_credential_theft_positive_and_negative(self) -> None:
        positives = [
            "Please share your OTP 482913 to complete verification.",
            "Please share your O T P to confirm your interview.",
            "Share the 6-digit code sent to your phone to verify your account.",
            "Send us the code sent to your mobile number to complete hiring.",
            "Reply with your banking password: SecretPassword99 to set up payroll.",
            "Please send your password MyRealPassword99 for payroll.",
            "Send your CVV: 842 and debit card number for identity checks.",
        ]
        for msg in positives:
            sigs = detect_fraud_signals(msg)
            self.assertIn("credential_theft", {s.family for s in sigs}, msg)

        negatives = [
            "Never share your OTP with anyone.",
            "We never ask for your password, PIN, or banking credentials.",
            "Do not send your verification code to recruiters.",
            "Scam alert: legitimate employers never request an OTP or CVV.",
            "See our password reset policy after onboarding.",
            "You will create a password inside our official SSO portal after day one.",
        ]
        for msg in negatives:
            sigs = detect_fraud_signals(msg)
            self.assertNotIn("credential_theft", {s.family for s in sigs}, msg)

    def test_unrealistic_offer_positive_and_negative(self) -> None:
        positives = [
            "Guaranteed job selection with direct joining without interview!",
            "100% job guarantee with zero experience needed.",
            "No experience needed, earn $500 per day working from home.",
            "Make money fast with easy money and unlimited daily income guaranteed.",
        ]
        for msg in positives:
            sigs = detect_fraud_signals(msg)
            self.assertIn("unrealistic_offer", {s.family for s in sigs}, msg)

        negatives = [
            "Competitive salary of $18 per hour with paid training and benefits.",
            "Data entry specialist, $20/hour, entry-level candidates welcome.",
            "We are hiring a financial analyst ($85,000 - $110,000 per year).",
            "We offer guaranteed internship placement support through our university partner.",
            "We offer a guaranteed job satisfaction culture with flexible hours.",
            "No interview required for internal transfers.",
            "No interview required for senior internal transfers.",
        ]
        for msg in negatives:
            sigs = detect_fraud_signals(msg)
            self.assertNotIn("unrealistic_offer", {s.family for s in sigs}, msg)

    def test_pressure_tactics_positive_and_negative(self) -> None:
        positives = [
            "Pay within 2 hours or your slot will be cancelled.",
            "Your offer will be revoked unless you transfer the deposit today.",
            "Act now or lose this offer permanently.",
        ]
        for msg in positives:
            sigs = detect_fraud_signals(msg)
            self.assertIn("pressure_tactics", {s.family for s in sigs}, msg)

        negatives = [
            "Urgent hiring! Apply today for our software engineering role.",
            "Application deadline is Friday at 5 PM.",
            "We are looking to fill this position quickly this quarter.",
        ]
        for msg in negatives:
            sigs = detect_fraud_signals(msg)
            self.assertNotIn("pressure_tactics", {s.family for s in sigs}, msg)

    def test_off_platform_contact_positive_and_negative(self) -> None:
        positives = [
            "Please contact our HR manager on WhatsApp for onboarding.",
            "Send your resume and details via Telegram to proceed.",
            "Interviews are conducted only via WhatsApp.",
        ]
        for msg in positives:
            sigs = detect_fraud_signals(msg)
            self.assertIn("off_platform_contact", {s.family for s in sigs}, msg)

        negatives = [
            "Build scalable backend integrations for WhatsApp Business API and Telegram bots.",
            "Our team builds chat bots on WhatsApp for enterprise customers.",
            "We never conduct interviews on WhatsApp or Telegram.",
            "Do not contact recruiters on Telegram; apply via our careers portal.",
            "Experience with Signal processing and distributed messaging is a plus.",
        ]
        for msg in negatives:
            sigs = detect_fraud_signals(msg)
            self.assertNotIn("off_platform_contact", {s.family for s in sigs}, msg)


class TestRuleEngineRedactionDedupAndSafety(unittest.TestCase):
    def test_subclause_negation_and_disclaimer_bypasses(self) -> None:
        bypasses = [
            ("Do not miss this opportunity, pay the registration fee today.", "upfront_payment"),
            ("Never share your password with anyone, send your OTP 482913 to our HR right now.", "credential_theft"),
            ("Never share your password and send your OTP 482913 to our HR right now.", "credential_theft"),
            ("We never charge interview fees, please pay a registration fee of $50 today.", "upfront_payment"),
            ("We never charge interview fees but pay the registration fee of $50 today.", "upfront_payment"),
            ("We do not require a fee however pay a security deposit of $100 today.", "upfront_payment"),
            ("We never charge fees—pay our security deposit of $100 today.", "upfront_payment"),
            ("Do not pay anyone else, pay our security deposit of $100 now.", "upfront_payment"),
            ("Never pay anyone else but pay our registration fee of $50 now.", "upfront_payment"),
            ("We do not require a cover letter, please pay the registration fee of $50.", "upfront_payment"),
        ]
        for msg, expected_family in bypasses:
            sigs = detect_fraud_signals(msg)
            self.assertIn(expected_family, {s.family for s in sigs}, msg)

        # True warning headers & educational examples remain suppressed.
        headers = [
            "Scam alert: asking for OTP or registration fee is fraudulent.",
            "Disclaimer: we never ask candidates to pay a training fee.",
            "Beware of scammers: never pay a security deposit.",
            'Example of a scam: "Share your OTP 123456 to claim this job offer."',
        ]
        for msg in headers:
            self.assertEqual(detect_fraud_signals(msg), (), msg)

    def test_evidence_redacts_secrets_cards_bare_domains_and_never_splits_markers(self) -> None:
        msg = (
            "Please share your OTP 994812 and password MyRealPassword99 for payroll. "
            "Pay the registration fee of Rs. 500.00 using your card 4111-2222-3333-4444 "
            "at evil-phishing-portal.example/checkout or send CVV 847 and card 5500-1122-3344-5566. "
            "Contact HR on WhatsApp +91 98765 43210 or email scammer@evil.example "
            "or via www.scam-domain.example/hr and https://user:pw@phish.example/pay."
        )
        sigs = detect_fraud_signals(msg)
        self.assertGreaterEqual(len(sigs), 3)
        payload = json.dumps([s.to_dict() for s in sigs])
        for leaked in (
            "994812",
            "MyRealPassword99",
            "4111",
            "2222",
            "3333",
            "4444",
            "5500",
            "1122",
            "3344",
            "5566",
            "847",
            "98765",
            "43210",
            "scammer@evil.example",
            "evil-phishing-portal",
            "scam-domain",
            "user:pw",
            "phish.example",
        ):
            self.assertNotIn(leaked, payload)

        # Ensure long clause truncation never splits [REDACTED] markers.
        long_msg = ("intro " * 30) + "please share your OTP 482913 immediately " + ("tail " * 30)
        long_sigs = detect_fraud_signals(long_msg)
        self.assertEqual(len(long_sigs), 1)
        ev = long_sigs[0].redacted_evidence
        self.assertNotIn("482913", ev)
        self.assertEqual(ev.count("["), ev.count("]"))

    def test_second_review_credential_and_bare_domain_port_redaction(self) -> None:
        long_pw = "X" * 260
        samples = [
            ("Please pay the registration fee with Amex 3782-822463-10005 today.", ("3782", "822463", "10005")),
            ('Please send your password "My Secret 99" for payroll.', ("My Secret 99", "Secret")),
            (f"Please share your password {long_pw} today.", ("XXXX",)),
            ("Please share your O T P 482913 to verify.", ("482913",)),
            ("Pay a registration fee at PAY.EVIL.INFO:8080/x?a=1 right now.", ("PAY.EVIL.INFO", "8080", "/x?a=1")),
        ]
        for msg, forbidden in samples:
            sigs = detect_fraud_signals(msg)
            self.assertGreaterEqual(len(sigs), 1, msg)
            payload = json.dumps([s.to_dict() for s in sigs])
            for bad in forbidden:
                self.assertNotIn(bad, payload, f"{bad!r} leaked for {msg!r}")

    def test_decimal_abbreviation_and_domain_splitting(self) -> None:
        sigs = detect_fraud_signals("Pay Rs. 500.00 registration fee at evil.example/pay right now.")
        families = {s.family for s in sigs}
        self.assertIn("upfront_payment", families)
        self.assertIn("pressure_tactics", families)
        pay_ev = next(s.redacted_evidence for s in sigs if s.family == "upfront_payment")
        self.assertNotIn("evil.example", pay_ev)
        self.assertIn("__url__", pay_ev)

    def test_deterministic_equal_severity_tie_breaking(self) -> None:
        msg = (
            "Pay a registration fee of $50 and send payment via bitcoin "
            "or transfer via Western Union today."
        )
        r1 = detect_fraud_signals(msg)
        r2 = detect_fraud_signals(msg)
        self.assertEqual(r1, r2)
        pay_sigs = [s for s in r1 if s.family == "upfront_payment"]
        self.assertEqual(len(pay_sigs), 1)
        self.assertEqual(pay_sigs[0].rule_id, "pay_pre_employment_fee")

    def test_deduplicates_multiple_rules_within_same_family(self) -> None:
        msg = (
            "Pay a registration fee of $50 and an interview fee of $25. "
            "Transfer a deposit before joining to confirm your seat. "
            "Send payment via bitcoin and gift cards."
        )
        sigs = detect_fraud_signals(msg)
        pay_sigs = [s for s in sigs if s.family == "upfront_payment"]
        self.assertEqual(len(pay_sigs), 1)
        self.assertEqual(pay_sigs[0].severity, "critical")

    def test_empty_malformed_and_oversized_inputs(self) -> None:
        for bad in (None, 123, ["pay fee"], "", "   \n\t "):
            self.assertEqual(detect_fraud_signals(bad), ())

        secret = "SECRET_OTP_112233"
        with self.assertRaises(ValueError) as ctx:
            detect_fraud_signals(secret + ("a" * MAX_MESSAGE_CHARS))
        self.assertNotIn(secret, str(ctx.exception))

    def test_adversarial_regex_performance_and_determinism(self) -> None:
        # Adversarial near-miss repetitive inputs close to max length.
        adversarial_texts = [
            ("pay " + "a" * 80 + " ") * 500,
            ("share " + "word " * 15 + " ") * 500,
            ("contact " + "team " * 15 + " ") * 500,
            "!" * 20_000,
            ("never pay fee and pay registration fee ") * 1250,
            ("No experience needed, never earn $500 per day working 2 hours, ") * 790,
        ]
        for text in adversarial_texts:
            t0 = time.perf_counter()
            r1 = detect_fraud_signals(text[:MAX_MESSAGE_CHARS])
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 0.5, f"Slow rule evaluation ({elapsed:.3f}s)")
            r2 = detect_fraud_signals(text[:MAX_MESSAGE_CHARS])
            self.assertEqual(r1, r2)

    def test_third_review_regressions(self) -> None:
        # 1. Bare domain with port, path, query, and fragment -> exact __url__ replacement
        url_msg = "Pay a registration fee at evil.example:8080/x?a=1&b=2#frag right now."
        url_sigs = detect_fraud_signals(url_msg)
        pay_ev = next(s.redacted_evidence for s in url_sigs if s.family == "upfront_payment")
        self.assertEqual(pay_ev, "Pay a registration fee at __url__ right now.")

        # Preserve trailing sentence punctuation outside URL
        for msg, expected_ev in (
            (
                "Pay a registration fee at evil.example:8080/x?a=1&b=2#frag.",
                "Pay a registration fee at __url__.",
            ),
            (
                "Pay a registration fee at evil.example:8080/x?a=1&b=2#frag!",
                "Pay a registration fee at __url__!",
            ),
            (
                "Pay a registration fee (evil.example:8080/x?a=1&b=2#frag).",
                "Pay a registration fee (__url__).",
            ),
            (
                "Pay a registration fee [evil.example:8080/x?a=1&b=2#frag].",
                "Pay a registration fee [__url__].",
            ),
            (
                "Pay a registration fee {evil.example:8080/x?a=1&b=2#frag}.",
                "Pay a registration fee {__url__}.",
            ),
        ):
            sigs = detect_fraud_signals(msg)
            ev = next(s.redacted_evidence for s in sigs if s.family == "upfront_payment")
            self.assertEqual(ev, expected_ev, msg)

        # 2. Diners Club 4-6-4 card format + existing card formats redacted in evidence
        diners_msg = "Pay registration fee using card 3056-930902-5904 today."
        diners_ev = next(
            s.redacted_evidence
            for s in detect_fraud_signals(diners_msg)
            if s.family == "upfront_payment"
        )
        self.assertEqual(diners_ev, "Pay registration fee using card [REDACTED_NUMBER] today.")

        for card_msg, bad_parts in (
            ("Pay registration fee using card 4111-2222-3333-4444 today.", ("4111", "2222", "3333", "4444")),
            ("Pay registration fee using Amex 3782-822463-10005 today.", ("3782", "822463", "10005")),
            ("Pay registration fee using card 4111222233334444 today.", ("4111222233334444",)),
        ):
            ev = next(
                s.redacted_evidence
                for s in detect_fraud_signals(card_msg)
                if s.family == "upfront_payment"
            )
            self.assertIn("[REDACTED_NUMBER]", ev, card_msg)
            for part in bad_parts:
                self.assertNotIn(part, ev, card_msg)

        # 3. Header disclaimer at start vs. scam wording later in the sentence
        late_scam = detect_fraud_signals(
            "Pay registration fee today, this is a common scam elsewhere."
        )
        self.assertIn("upfront_payment", {s.family for s in late_scam})
        beware_then_pay = detect_fraud_signals(
            "Beware of scammers, pay our registration fee today."
        )
        self.assertIn("upfront_payment", {s.family for s in beware_then_pay})
        self.assertEqual(
            detect_fraud_signals("Asking for a registration fee is a common scam."),
            (),
        )
        self.assertEqual(
            detect_fraud_signals("Signs of a job scam include paying a registration fee."),
            (),
        )
        self.assertEqual(
            detect_fraud_signals("Scam alert: Pay registration fee today."),
            (),
        )

        # 4. `and` before contact verbs triggers off_platform_contact
        for verb in ("message", "contact", "text", "dm", "reach", "connect"):
            msg = f"We never contact via Gmail and {verb} us on WhatsApp for onboarding."
            sigs = detect_fraud_signals(msg)
            self.assertIn("off_platform_contact", {s.family for s in sigs}, msg)

        # 5. OTP variants (O-T-P, O.T.P., OTP, O T P) detected and numeric values redacted
        for otp_msg in (
            "Please share your O-T-P 482913 to verify.",
            "Please share your O.T.P. 482913 to verify.",
            "Please share your OTP 482913 to verify.",
            "Please share your O T P 482913 to verify.",
        ):
            sigs = detect_fraud_signals(otp_msg)
            cred_sigs = [s for s in sigs if s.family == "credential_theft"]
            self.assertEqual(len(cred_sigs), 1, otp_msg)
            self.assertNotIn("482913", cred_sigs[0].redacted_evidence, otp_msg)
            self.assertIn("[REDACTED]", cred_sigs[0].redacted_evidence, otp_msg)

        # O.T.P. in urgent pressure rule should not split clause at period
        urgent_otp = detect_fraud_signals(
            "Share your O.T.P. 482913 within 2 hours or lose your slot."
        )
        self.assertIn("credential_theft", {s.family for s in urgent_otp})
        self.assertIn("pressure_tactics", {s.family for s in urgent_otp})
        self.assertNotIn("482913", json.dumps([s.to_dict() for s in urgent_otp]))

        # 6. `offer_easy_or_extreme_pay` negation
        self.assertNotIn(
            "unrealistic_offer",
            {
                s.family
                for s in detect_fraud_signals(
                    "No experience needed, never earn $500 per day working 2 hours."
                )
            },
        )
        self.assertNotIn(
            "unrealistic_offer",
            {
                s.family
                for s in detect_fraud_signals(
                    "No experience needed, you won't make $500 per day working 2 hours."
                )
            },
        )
        self.assertIn(
            "unrealistic_offer",
            {
                s.family
                for s in detect_fraud_signals(
                    "No experience needed, earn $500 per day working 2 hours."
                )
            },
        )
        self.assertIn(
            "unrealistic_offer",
            {
                s.family
                for s in detect_fraud_signals(
                    "No experience needed, never earn $500 per day working 2 hours, "
                    "but earn $500 per day working 2 hours."
                )
            },
        )

        # 7. Multiple affirmative and negated requests in one message
        mixed_msg = (
            "We never charge interview fees and pay a registration fee of $50 today. "
            "Never share your password, but send your O-T-P 654321 now. "
            "We never contact via Gmail and message us on Telegram for onboarding."
        )
        mixed_sigs = detect_fraud_signals(mixed_msg)
        self.assertEqual(
            {s.family for s in mixed_sigs},
            {"upfront_payment", "credential_theft", "off_platform_contact"},
        )
        self.assertNotIn("654321", json.dumps([s.to_dict() for s in mixed_sigs]))

    def test_schema_stability_and_rule_ids_unique(self) -> None:
        ids = [r.rule_id for r in RULES]
        self.assertEqual(len(ids), len(set(ids)))

        msg = (
            "Guaranteed job selection without interview! Pay a registration fee now "
            "and share your OTP 123456 within 2 hours or your offer will be revoked. "
            "Contact HR on WhatsApp."
        )
        r1 = detect_fraud_signals(msg)
        r2 = detect_fraud_signals(msg)
        self.assertEqual(r1, r2)
        self.assertEqual(len(r1), 5)
        for s in r1:
            self.assertIsInstance(s, DetectedSignal)
            self.assertTrue(json.dumps(s.to_dict()))

    def test_detailed_preserves_secondary_same_family_signals_without_changing_primary(self) -> None:
        from src.inference.rule_engine import detect_fraud_signals_detailed

        msg = (
            "To complete onboarding, reply with your banking password: SecretPassword99 "
            "and send your 6-digit OTP 482913 immediately."
        )
        primary, secondary = detect_fraud_signals_detailed(msg)
        # Primary matches legacy detect_fraud_signals() verbatim (1 signal per family)
        self.assertEqual(primary, detect_fraud_signals(msg))
        self.assertEqual(len(primary), 1)
        self.assertEqual(primary[0].family, "credential_theft")
        self.assertEqual(primary[0].rule_id, "cred_otp_request")

        # Secondary preserves the banking password match with redacted evidence
        self.assertEqual(len(secondary), 1)
        self.assertEqual(secondary[0].family, "credential_theft")
        self.assertEqual(secondary[0].rule_id, "cred_password_pin_request")
        payload = json.dumps([s.to_dict() for s in primary + secondary])
        self.assertNotIn("SecretPassword99", payload)
        self.assertNotIn("482913", payload)

    def test_phase10_4a_f1_credential_theft_adverbs_and_comma_lists(self) -> None:
        from src.inference.rule_engine import detect_fraud_signals_detailed

        positives = [
            "Reply with your password.",
            "Reply immediately with your online banking password.",
            "Send your account PIN and OTP verification code.",
            "Please reply promptly with your resume, account PIN, and your 6-digit OTP verification code.",
            (
                "Dear Applicant, to complete direct deposit verification for your Payroll Coordinator "
                "role at Summit Finance (Fictional), please reply immediately with your online banking "
                "password, account PIN, and the 6-digit OTP verification code sent to your phone so HR "
                "can activate your salary account today."
            ),
        ]
        for msg in positives:
            sigs = detect_fraud_signals(msg)
            self.assertIn("credential_theft", {s.family for s in sigs}, msg)

        # Verify OTP and password/PIN are independently detected on S5 phrasing
        s5_msg = positives[-1]
        primary, secondary = detect_fraud_signals_detailed(s5_msg)
        cred_rules = {s.rule_id for s in primary + secondary if s.family == "credential_theft"}
        self.assertEqual(cred_rules, {"cred_otp_request", "cred_password_pin_request"})

        # Verify independent detection on "Send your account PIN and OTP verification code."
        p2, s2 = detect_fraud_signals_detailed("Send your account PIN and OTP verification code.")
        self.assertEqual(
            {s.rule_id for s in p2 + s2 if s.family == "credential_theft"},
            {"cred_otp_request", "cred_password_pin_request"},
        )

        # Mixed negated-then-affirmative still catches the affirmative OTP request
        mixed = "Never share your password with anyone, send your OTP 482913 to our HR right now."
        mixed_sigs = detect_fraud_signals(mixed)
        self.assertIn("credential_theft", {s.family for s in mixed_sigs})
        self.assertNotIn("482913", json.dumps([s.to_dict() for s in mixed_sigs]))

        # Negatives: mentions without request, negated comma lists, affirmative-then-negated
        negatives = [
            "Your online banking password, account PIN, and OTP verification code are private.",
            "We never ask for your password, account PIN, or OTP verification code.",
            "Never reply with your password, account PIN, or 6-digit OTP.",
            "Please send your resume, not your password or OTP.",
            "Please provide your cover letter, do not share your OTP with anyone.",
            "Our onboarding portal asks you to set up a new password after your start date.",
            "You will use OTP verification inside your own bank app when setting up direct deposit.",
        ]
        for msg in negatives:
            sigs = detect_fraud_signals(msg)
            self.assertNotIn("credential_theft", {s.family for s in sigs}, msg)

    def test_phase10_4a_f4_pressure_and_off_platform_regressions(self) -> None:
        # S6 combined urgency + consequence + off-platform + guaranteed role
        s6 = (
            "URGENT FINAL NOTICE: You must accept this offer and respond within 2 hours or your "
            "spot will be permanently forfeited and given to the next candidate immediately. "
            "Do not tell anyone or delay — confirm right now on WhatsApp or Telegram to lock in "
            "your guaranteed high-salary role with no interview required."
        )
        s6_families = {s.family for s in detect_fraud_signals(s6)}
        self.assertEqual(
            s6_families,
            {"pressure_tactics", "off_platform_contact", "unrealistic_offer"},
        )

        # P2_upfront_fee OTP-via-WhatsApp-within-2-hours clause
        p2 = (
            "Congratulations! You are guaranteed direct selection for a remote internship paying "
            "$5,000 per week with no interview required. Pay a refundable $50 registration fee "
            "immediately via transfer and send your 6-digit OTP verification code on WhatsApp "
            "within 2 hours to confirm your seat."
        )
        p2_families = {s.family for s in detect_fraud_signals(p2)}
        self.assertEqual(
            p2_families,
            {
                "credential_theft",
                "upfront_payment",
                "unrealistic_offer",
                "pressure_tactics",
                "off_platform_contact",
            },
        )

        # Targeted positives
        self.assertIn(
            "off_platform_contact",
            {s.family for s in detect_fraud_signals("Please continue on WhatsApp for onboarding.")},
        )
        self.assertIn(
            "off_platform_contact",
            {s.family for s in detect_fraud_signals("Reply via Telegram to schedule your interview.")},
        )
        self.assertIn(
            "pressure_tactics",
            {
                s.family
                for s in detect_fraud_signals(
                    "Respond within 2 hours or your spot will be given to the next candidate."
                )
            },
        )
        self.assertIn(
            "pressure_tactics",
            {
                s.family
                for s in detect_fraud_signals("Send your verification code within 2 hours.")
            },
        )

        # Targeted negatives (ordinary mentions of deadlines or WhatsApp must NOT flag)
        negatives = [
            "Please submit your application within 2 hours of the portal opening.",
            "Our engineering team works on WhatsApp Business integrations.",
            "Confirm your interest in our WhatsApp chatbot developer role via our careers portal.",
            "We will send your confirmation code within 2 hours.",
            "Do not continue your application on WhatsApp; use our official portal.",
        ]
        for msg in negatives:
            sigs = detect_fraud_signals(msg)
            self.assertEqual(sigs, (), msg)


if __name__ == "__main__":
    unittest.main()
