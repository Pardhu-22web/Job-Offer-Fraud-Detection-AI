import { describe, expect, it } from "vitest";
import { buildApiUrl, normalizeApiBaseUrl } from "../src/lib/config";
import {
  MAX_APPLICATION_URL_CHARS,
  MAX_COMPANY_CHARS,
  MAX_MESSAGE_CHARS,
  MAX_REQUEST_BODY_BYTES,
  MAX_SENDER_EMAIL_CHARS,
  buildAnalyzeRequest,
  countUnicodeChars,
  measureUtf8Bytes,
  validateAnalyzeInput,
} from "../src/lib/validation";

describe("config URL helpers", () => {
  it("defaults to relative paths for the Vite /api proxy", () => {
    expect(normalizeApiBaseUrl(undefined)).toBe("");
    expect(normalizeApiBaseUrl("")).toBe("");
    expect(normalizeApiBaseUrl("   ")).toBe("");
    expect(buildApiUrl("/api/v1/health", "")).toBe("/api/v1/health");
    expect(buildApiUrl("api/v1/analyze", "")).toBe("/api/v1/analyze");
  });

  it("normalizes trailing slashes and rejects unsafe base URLs", () => {
    expect(buildApiUrl("/api/v1/health", "http://127.0.0.1:8000///")).toBe(
      "http://127.0.0.1:8000/api/v1/health",
    );
    expect(() => normalizeApiBaseUrl("javascript:alert(1)")).toThrow();
    expect(() => normalizeApiBaseUrl("ftp://example.com")).toThrow();
    expect(() => normalizeApiBaseUrl("http://user:pass@127.0.0.1:8000")).toThrow();
    expect(() => normalizeApiBaseUrl("http://127.0.0.1:8000?a=1")).toThrow();
    expect(() => normalizeApiBaseUrl("http://127.0.0.1:8000#frag")).toThrow();
    expect(() => normalizeApiBaseUrl("not-a-url")).toThrow();
  });
});

describe("buildAnalyzeRequest", () => {
  it("keeps only the four permitted keys and drops injected extra fields", () => {
    const untrusted = {
      raw_message: "  Hiring Python engineer.  ",
      claimed_company: "  Northwind Software  ",
      sender_email: "  hr@northwind.example  ",
      application_url: "   ",
      reference_domains: ["northwind.example"],
      unexpected_extra: true,
    };

    const payload = buildAnalyzeRequest(untrusted);
    expect(Object.keys(payload).sort()).toEqual([
      "application_url",
      "claimed_company",
      "raw_message",
      "sender_email",
    ]);
    expect("reference_domains" in payload).toBe(false);
    expect(payload.raw_message).toBe("  Hiring Python engineer.  ");
    expect(payload.claimed_company).toBe("Northwind Software");
    expect(payload.sender_email).toBe("hr@northwind.example");
    expect(payload.application_url).toBeNull();
  });

  it("converts missing or whitespace-only optional fields to null", () => {
    const payload = buildAnalyzeRequest({
      raw_message: "Valid offer.",
      claimed_company: "",
      sender_email: "\t\n ",
      application_url: undefined,
    });
    expect(payload.claimed_company).toBeNull();
    expect(payload.sender_email).toBeNull();
    expect(payload.application_url).toBeNull();
  });
});

describe("validateAnalyzeInput", () => {
  it("rejects empty and whitespace-only messages", () => {
    for (const bad of ["", " ", "\t\r\n  "]) {
      const res = validateAnalyzeInput({ raw_message: bad });
      expect(res.valid).toBe(false);
      if (!res.valid) {
        expect(res.fieldErrors.raw_message).toBeTruthy();
      }
    }
  });

  it("enforces exact character limits using Unicode code points", () => {
    expect(countUnicodeChars("😀")).toBe(1);
    expect(measureUtf8Bytes("😀")).toBe(4);

    // Exact boundary passes
    expect(validateAnalyzeInput({ raw_message: "a".repeat(MAX_MESSAGE_CHARS) }).valid).toBe(true);
    expect(
      validateAnalyzeInput({
        raw_message: "Hiring.",
        claimed_company: "c".repeat(MAX_COMPANY_CHARS),
        sender_email: "e".repeat(MAX_SENDER_EMAIL_CHARS),
        application_url: "u".repeat(MAX_APPLICATION_URL_CHARS),
      }).valid,
    ).toBe(true);

    // One character over fails
    const overMsg = validateAnalyzeInput({ raw_message: "a".repeat(MAX_MESSAGE_CHARS + 1) });
    expect(overMsg.valid).toBe(false);
    if (!overMsg.valid) expect(overMsg.fieldErrors.raw_message).toBeTruthy();

    const overCompany = validateAnalyzeInput({
      raw_message: "Hiring.",
      claimed_company: "c".repeat(MAX_COMPANY_CHARS + 1),
    });
    expect(overCompany.valid).toBe(false);
    if (!overCompany.valid) expect(overCompany.fieldErrors.claimed_company).toBeTruthy();

    const overEmail = validateAnalyzeInput({
      raw_message: "Hiring.",
      sender_email: "e".repeat(MAX_SENDER_EMAIL_CHARS + 1),
    });
    expect(overEmail.valid).toBe(false);
    if (!overEmail.valid) expect(overEmail.fieldErrors.sender_email).toBeTruthy();

    const overUrl = validateAnalyzeInput({
      raw_message: "Hiring.",
      application_url: "u".repeat(MAX_APPLICATION_URL_CHARS + 1),
    });
    expect(overUrl.valid).toBe(false);
    if (!overUrl.valid) expect(overUrl.fieldErrors.application_url).toBeTruthy();

    // 50,000 emoji = 50,000 Python code points (no raw_message char error),
    // but 200,000+ bytes (passes 256 KiB JSON wire limit too!)
    const fiftyKEmoji = "😀".repeat(MAX_MESSAGE_CHARS);
    expect(countUnicodeChars(fiftyKEmoji)).toBe(MAX_MESSAGE_CHARS);
    const emojiRes = validateAnalyzeInput({ raw_message: fiftyKEmoji });
    expect(emojiRes.valid).toBe(true);
    if (emojiRes.valid) {
      expect(emojiRes.bodyBytes).toBeGreaterThan(200_000);
      expect(emojiRes.bodyBytes).toBeLessThanOrEqual(MAX_REQUEST_BODY_BYTES);
    }
  });

  it("enforces exact UTF-8 wire-byte limit against multibyte JSON payloads", () => {
    const emptyPayload = buildAnalyzeRequest({ raw_message: "" });
    const overhead = measureUtf8Bytes(JSON.stringify(emptyPayload));

    // ASCII exact boundary vs +1 byte
    const customLimit = 1_024;
    const exactAscii = "a".repeat(customLimit - overhead);
    const okAscii = validateAnalyzeInput({ raw_message: exactAscii }, customLimit);
    expect(okAscii.valid).toBe(true);
    if (okAscii.valid) expect(okAscii.bodyBytes).toBe(customLimit);

    const overAscii = validateAnalyzeInput({ raw_message: exactAscii + "b" }, customLimit);
    expect(overAscii.valid).toBe(false);
    if (!overAscii.valid) {
      expect(overAscii.fieldErrors.body_size).toBeTruthy();
      expect(overAscii.bodyBytes).toBe(customLimit + 1);
    }

    // Multibyte UTF-8: fewer chars than limit, but exact / over in wire bytes
    const budget = customLimit - overhead;
    const emojiCount = Math.floor(budget / 4);
    const pad = budget % 4;
    const exactEmojiMsg = "😀".repeat(emojiCount) + "a".repeat(pad);
    expect(countUnicodeChars(exactEmojiMsg)).toBeLessThan(customLimit);

    const okEmoji = validateAnalyzeInput({ raw_message: exactEmojiMsg }, customLimit);
    expect(okEmoji.valid).toBe(true);
    if (okEmoji.valid) expect(okEmoji.bodyBytes).toBe(customLimit);

    const overEmoji = validateAnalyzeInput({ raw_message: exactEmojiMsg + "é" }, customLimit);
    expect(overEmoji.valid).toBe(false);
    if (!overEmoji.valid) {
      expect(overEmoji.fieldErrors.body_size).toBeTruthy();
      expect(overEmoji.bodyBytes).toBe(customLimit + 2);
    }
  });
});
