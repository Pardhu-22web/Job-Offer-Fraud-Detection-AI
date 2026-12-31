"""
Unit tests for Phase 7.4 offline URL structural analyzer.
"""

import ast
import json
from pathlib import Path
import time
import unittest

from src.inference.schemas import MAX_MESSAGE_CHARS, URLFinding, URLFindingItem
from src.inference.url_analyzer import MAX_EXTRACTED_URLS, _subdomain_depth, analyze_urls


class TestURLAnalyzerCore(unittest.TestCase):
    def test_no_urls_and_empty_inputs(self) -> None:
        for bad in (None, 123, ["https://example.com"], "", "   \n\t "):
            res = analyze_urls(bad)
            self.assertIsInstance(res, URLFinding)
            self.assertEqual(res.urls_found_count, 0)
            self.assertEqual(res.overall_status, "none_found")
            self.assertEqual(res.items, ())

    def test_clean_https_url_and_email_domain_extraction(self) -> None:
        msg = (
            "Apply at https://careers.acme.example/jobs/123. "
            "Questions? Email hr@acme.example for details."
        )
        res = analyze_urls(msg)
        self.assertEqual(res.urls_found_count, 1)
        self.assertEqual(res.overall_status, "no_suspicious_indicators")
        self.assertEqual(res.email_domains_found, ("acme.example",))
        self.assertEqual(len(res.items), 1)
        item = res.items[0]
        self.assertIsInstance(item, URLFindingItem)
        self.assertEqual(item.domain, "careers.acme.example")
        self.assertEqual(item.scheme, "https")
        self.assertEqual(item.status, "no_suspicious_indicators")
        self.assertEqual(item.flags, ())
        # Never expose email local part
        payload = json.dumps(res.to_dict())
        self.assertNotIn("hr@", payload)
        self.assertIn("Offline structural inspection only", payload)

    def test_http_vs_https_and_shorteners(self) -> None:
        msg = "Apply via http://acme.example/apply or https://bit.ly/3AbCdEf today."
        res = analyze_urls(msg)
        self.assertEqual(res.urls_found_count, 2)
        self.assertEqual(res.overall_status, "heuristic_warning")
        by_dom = {item.domain: item for item in res.items}
        self.assertIn("insecure_http", by_dom["acme.example"].flags)
        self.assertIn("url_shortener", by_dom["bit.ly"].flags)
        self.assertNotIn("insecure_http", by_dom["bit.ly"].flags)
        # Never claim URL is malicious
        for item in res.items:
            self.assertIn("do not prove a URL is malicious", item.note)

    def test_ip_hosts_ipv6_and_obfuscated_numeric_ip(self) -> None:
        msg = (
            "Visit http://192.168.1.10:8080/login, "
            "https://[2001:db8::1]/portal, "
            "and http://2130706433/verify."
        )
        res = analyze_urls(msg)
        self.assertEqual(res.overall_status, "heuristic_warning")
        by_dom = {item.domain: item for item in res.items}
        self.assertIn("ip_address_host", by_dom["192.168.1.10"].flags)
        self.assertIn("unusual_port", by_dom["192.168.1.10"].flags)
        self.assertIn("ip_address_host", by_dom["2001:db8::1"].flags)
        self.assertIn("obfuscated_numeric_ip", by_dom["2130706433"].flags)

    def test_punycode_unicode_and_mixed_script_homograph(self) -> None:
        msg = (
            "Check https://xn--pple-43d.com/login and "
            "https://pаypal.example/verify"  # Cyrillic 'а' (U+0430)
        )
        res = analyze_urls(msg)
        self.assertEqual(res.overall_status, "heuristic_warning")
        by_dom = {item.domain: item for item in res.items}
        self.assertIn("punycode_idn", by_dom["xn--pple-43d.com"].flags)
        self.assertIn("mixed_script_host", by_dom["xn--pple-43d.com"].flags)
        unicode_item = next(i for i in res.items if "xn--" not in i.domain)
        self.assertIn("non_ascii_host", unicode_item.flags)
        self.assertIn("mixed_script_host", unicode_item.flags)

    def test_subdomains_multipart_cctld_and_hyphen_density(self) -> None:
        normal = analyze_urls("Apply at https://jobs.acme.co.uk/roles and https://www.careers.acme.co.in/open.")
        self.assertEqual(normal.overall_status, "no_suspicious_indicators")

        suspicious = analyze_urls(
            "Visit https://login.verify.hr.acme.com.evil.example/apply "
            "and https://acme-hr-login-verify.example/pay"
        )
        by_dom = {item.domain: item for item in suspicious.items}
        self.assertIn("excessive_subdomains", by_dom["login.verify.hr.acme.com.evil.example"].flags)
        self.assertIn("hyphen_dense_host", by_dom["acme-hr-login-verify.example"].flags)

    def test_malformed_and_non_standard_schemes(self) -> None:
        msg = (
            "Try hxxps://evil.example/login or ftp://files.example/offer "
            "or http://acme.example:99999/bad or http:/broken.example/x "
            'or <a href="javascript:alert(1)">Click</a>'
        )
        res = analyze_urls(msg)
        self.assertEqual(res.overall_status, "heuristic_warning")
        all_flags = {f for item in res.items for f in item.flags}
        self.assertIn("non_standard_scheme", all_flags)
        self.assertIn("malformed_url", all_flags)
        payload = json.dumps(res.to_dict())
        self.assertNotIn("alert(1)", payload)

    def test_redaction_of_userinfo_paths_query_secrets_and_fragments(self) -> None:
        msg = (
            "Login at https://user:SuperSecret99@evil.example:8443/pay//next"
            "?otp=482913&password=MyRealPassword99#fragSecret"
        )
        res = analyze_urls(msg)
        self.assertEqual(res.urls_found_count, 1)
        item = res.items[0]
        self.assertEqual(item.domain, "evil.example")
        for flag in (
            "userinfo_in_url",
            "unusual_port",
            "double_slash_redirect_pattern",
            "sensitive_query_params",
        ):
            self.assertIn(flag, item.flags)
        payload = json.dumps(res.to_dict())
        for leaked in (
            "user:SuperSecret99",
            "SuperSecret99",
            "8443",
            "/pay",
            "482913",
            "MyRealPassword99",
            "fragSecret",
        ):
            self.assertNotIn(leaked, payload)

    def test_deduplication_merges_flags_and_handles_punctuation_and_html(self) -> None:
        msg = (
            'Apply at (https://acme.example/apply), '
            'and again https://ACME.EXAMPLE/apply/. '
            'Also <a href="https://acme.example/apply?token=SECRET_TOK">link</a>.'
        )
        res = analyze_urls(msg)
        self.assertEqual(res.urls_found_count, 1)
        self.assertEqual(len(res.items), 1)
        self.assertIn("sensitive_query_params", res.items[0].flags)
        self.assertNotIn("SECRET_TOK", json.dumps(res.to_dict()))

    def test_ignores_file_extensions_decimals_and_email_subdomains(self) -> None:
        msg = (
            "Send resume.pdf and script.py; pay Rs. 500.00 compensation. "
            "Contact jobs@www.acme.example for questions."
        )
        res = analyze_urls(msg)
        self.assertEqual(res.urls_found_count, 0)
        self.assertEqual(res.overall_status, "none_found")
        self.assertEqual(res.email_domains_found, ("www.acme.example",))

    def test_explicit_application_url_and_sender_email(self) -> None:
        res = analyze_urls(
            "Thanks for applying.",
            application_url="https://bit.ly/apply-now?otp=123456",
            sender_email="recruiter@gmail.com",
        )
        self.assertEqual(res.urls_found_count, 1)
        self.assertEqual(res.email_domains_found, ("gmail.com",))
        self.assertIn("url_shortener", res.items[0].flags)
        self.assertIn("sensitive_query_params", res.items[0].flags)
        payload = json.dumps(res.to_dict())
        self.assertNotIn("123456", payload)
        self.assertNotIn("recruiter@", payload)

    def test_input_bounds_caps_and_adversarial_performance(self) -> None:
        secret = "SECRET_VALUE_999"
        with self.assertRaises(ValueError) as ctx:
            analyze_urls(secret + ("a" * MAX_MESSAGE_CHARS))
        self.assertNotIn(secret, str(ctx.exception))

        with self.assertRaises(ValueError):
            analyze_urls("ok", application_url="https://example.com/" + ("a" * 2_005))
        with self.assertRaises(ValueError):
            analyze_urls("ok", application_url=123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            analyze_urls("ok", sender_email=123)  # type: ignore[arg-type]

        # Many unique URLs capped in `items` while `urls_found_count` >= len(items)
        many_urls = " ".join(f"https://sub{i}.example.com/job" for i in range(80))
        t0 = time.perf_counter()
        res = analyze_urls(many_urls)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.5)
        self.assertEqual(res.urls_found_count, 80)
        self.assertEqual(len(res.items), MAX_EXTRACTED_URLS)

        # 50k repetitive adversarial inputs stay fast
        for text in (
            ("https://a.b.c.example/" + "x" * 30 + " ") * 900,
            ("evil.example:8080/x?a=1&b=2#f " * 1800)[:MAX_MESSAGE_CHARS],
            ("." * 25_000) + " " + ("a" * 24_000),
        ):
            t0 = time.perf_counter()
            analyze_urls(text[:MAX_MESSAGE_CHARS])
            self.assertLess(time.perf_counter() - t0, 0.5)

    def test_multipart_tld_depth_and_ipv6_compressed_edges(self) -> None:
        expected_depths = {
            "acme.co.uk": 0,
            "jobs.acme.co.uk": 1,
            "www.acme.co.uk": 0,
            "www.jobs.acme.co.uk": 1,
            "a.b.acme.co.uk": 2,
            "a.b.c.acme.co.uk": 3,
            "example.com": 0,
            "jobs.example.com": 1,
        }
        for host, depth in expected_depths.items():
            self.assertEqual(_subdomain_depth(host), depth, host)

        # Expanded and compressed IPv6 forms canonicalize and deduplicate cleanly,
        # while stripping fragments and query secrets.
        res = analyze_urls(
            "Visit https://[2001:0db8:0000:0000::1]/apply?otp=999999#fragSecret "
            "or https://[2001:db8::1]/apply."
        )
        self.assertEqual(res.urls_found_count, 1)
        self.assertEqual(res.items[0].domain, "2001:db8::1")
        self.assertIn("ip_address_host", res.items[0].flags)
        self.assertIn("sensitive_query_params", res.items[0].flags)
        payload = json.dumps(res.to_dict())
        self.assertNotIn("999999", payload)
        self.assertNotIn("fragSecret", payload)

        # Loopback compressed IPv6 with unusual port and fragment
        loop = analyze_urls("https://[::1]:8080/login#hiddenToken")
        self.assertEqual(loop.urls_found_count, 1)
        self.assertEqual(loop.items[0].domain, "::1")
        self.assertIn("ip_address_host", loop.items[0].flags)
        self.assertIn("unusual_port", loop.items[0].flags)
        self.assertNotIn("hiddenToken", json.dumps(loop.to_dict()))

        # Pure non-mixed punycode label flags punycode_idn without mixed_script_host
        idn = analyze_urls("https://xn--bcher-kva.example/jobs")
        self.assertEqual(idn.items[0].flags, ("punycode_idn",))

    def test_backslash_in_url_authority_rejected_without_spoofing(self) -> None:
        # Backslash-@ authority confusion & malformed backslash-authority variants
        for bad_url, expected_flags in (
            (r"https://evil.com\@trusted.com/login", {"malformed_url", "userinfo_in_url"}),
            (r"https://trusted.com\@evil.com/login", {"malformed_url", "userinfo_in_url"}),
            (r"HTTPS://EVIL.COM\@TRUSTED.COM/login", {"malformed_url", "userinfo_in_url"}),
            (r"hxxps://evil.com\@trusted.com/login", {"malformed_url", "userinfo_in_url", "non_standard_scheme"}),
            (r"http:\\evil.com", {"malformed_url", "insecure_http"}),
            (r"https://evil.com\foo", {"malformed_url"}),
            (r"https://user:SuperSecret99@trusted.com\foo", {"malformed_url", "userinfo_in_url"}),
        ):
            res = analyze_urls("ok", application_url=bad_url)
            self.assertEqual(res.overall_status, "heuristic_warning", bad_url)
            self.assertEqual(len(res.items), 1, bad_url)
            self.assertEqual(res.items[0].domain, "invalid-url", bad_url)
            self.assertTrue(expected_flags <= set(res.items[0].flags), (bad_url, res.items[0].flags))
            payload = json.dumps(res.to_dict()).lower()
            self.assertNotIn("trusted.com", payload, bad_url)
            self.assertNotIn("supersecret99", payload, bad_url)

        # Schemeless backslash-@ in body text is also rejected safely
        schemeless = analyze_urls(r"Visit evil.com\@trusted.com/login now.")
        self.assertEqual(schemeless.overall_status, "heuristic_warning")
        self.assertEqual(schemeless.items[0].domain, "invalid-url")
        self.assertIn("malformed_url", schemeless.items[0].flags)
        self.assertNotIn("trusted.com", json.dumps(schemeless.to_dict()).lower())

        # Legitimate URL, ordinary userinfo, and backslash in path/query remain supported
        clean = analyze_urls("https://trusted.com/login")
        self.assertEqual(clean.items[0].domain, "trusted.com")
        self.assertEqual(clean.items[0].status, "no_suspicious_indicators")
        self.assertEqual(clean.items[0].flags, ())

        userinfo = analyze_urls("https://user:OrdinarySecret88@trusted.com/login")
        self.assertEqual(userinfo.items[0].domain, "trusted.com")
        self.assertEqual(userinfo.items[0].flags, ("userinfo_in_url",))
        self.assertNotIn("OrdinarySecret88", json.dumps(userinfo.to_dict()))

        for path_url in (
            r"https://trusted.com/path\to\file",
            r"https://trusted.com/login?next=a\b",
        ):
            res_ok = analyze_urls("ok", application_url=path_url)
            self.assertEqual(res_ok.items[0].domain, "trusted.com", path_url)
            self.assertEqual(res_ok.items[0].status, "no_suspicious_indicators", path_url)
            self.assertEqual(res_ok.items[0].flags, (), path_url)

    def test_embedded_domain_in_subdomain_positive_and_negative_cases(self) -> None:
        from src.inference.url_analyzer import _has_embedded_domain_in_subdomain

        positives = (
            "google.com.hr-verify.example",
            "www.google.com.hr-verify.example",
            "login.acme.com.evil.example",
            "paypal.co.uk.login-check.example",
            "google.com.au.evil.example",
            "hr.co.in.verify.com.au",
            "xn--pple-43d.com.evil.example",
            "login.google.com.evil.co.uk",
            "brand.org.verify-portal.net",
        )
        for host in positives:
            self.assertTrue(_has_embedded_domain_in_subdomain(host), host)
            res = analyze_urls(f"https://{host}/apply")
            self.assertEqual(res.overall_status, "heuristic_warning", host)
            self.assertIn("embedded_domain_in_subdomain", res.items[0].flags, host)
            self.assertIn("do not prove a URL is malicious", res.items[0].note)

        negatives = (
            "jobs.acme.co.uk",
            "www.careers.acme.co.in",
            "acme.co.uk",
            "careers.com.co.uk",
            "example.com",
            "com.acme.example",
            "company.acme.example",
            "commerce.acme.example",
            "sub.company.acme.example",
            "my.com-portal.acme.example",
            "co.uk.evil.example",
            "en.acme.com",
            "a.b.acme.co.uk",
        )
        for host in negatives:
            self.assertFalse(_has_embedded_domain_in_subdomain(host), host)
            res = analyze_urls(f"https://{host}/apply")
            self.assertNotIn("embedded_domain_in_subdomain", res.items[0].flags, host)
            self.assertEqual(res.overall_status, "no_suspicious_indicators", host)

    def test_no_network_or_ml_imports(self) -> None:
        src = Path("src/inference/url_analyzer.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = {"socket", "urllib.request", "http", "requests", "httpx", "ssl", "sklearn", "joblib", "numpy"}
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    imported.add(a.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        self.assertEqual(imported & forbidden, set())


if __name__ == "__main__":
    unittest.main()
