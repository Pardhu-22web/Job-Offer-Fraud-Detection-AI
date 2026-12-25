/**
 * Client-side request validation and strict payload construction matching:
 * - `src/api/schemas.py` (`AnalyzeRequest`)
 * - `src/inference/schemas.py` (`MAX_MESSAGE_CHARS`, `MAX_SHORT_TEXT_CHARS`)
 * - `src/api/config.py` (`DEFAULT_MAX_REQUEST_BODY_BYTES`)
 */

import type { AnalyzeFormInput, AnalyzeRequest } from "../types/api";

export const MAX_MESSAGE_CHARS = 50_000;
export const MAX_COMPANY_CHARS = 500;
export const MAX_SENDER_EMAIL_CHARS = 500;
export const MAX_APPLICATION_URL_CHARS = 2_000;
export const MAX_REQUEST_BODY_BYTES = 262_144; // 256 KiB

export interface AnalyzeFieldErrors {
  raw_message?: string;
  claimed_company?: string;
  sender_email?: string;
  application_url?: string;
  body_size?: string;
}

export type AnalyzeValidationResult =
  | {
      valid: true;
      payload: AnalyzeRequest;
      bodyJson: string;
      bodyBytes: number;
    }
  | {
      valid: false;
      fieldErrors: AnalyzeFieldErrors;
      bodyBytes: number;
    };

const utf8Encoder = new TextEncoder();

/**
 * Count Unicode code points (matching Python `len(str)` for emoji and
 * supplementary-plane characters instead of JS UTF-16 code units).
 */
export function countUnicodeChars(value: string): number {
  let count = 0;
  for (const _char of value) {
    count += 1;
  }
  return count;
}

/** Measure exact UTF-8 wire-byte length of a string. */
export function measureUtf8Bytes(value: string): number {
  return utf8Encoder.encode(value).byteLength;
}

function normalizeOptionalField(value: string | null | undefined): string | null {
  if (typeof value !== "string") {
    return null;
  }
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : null;
}

/**
 * Construct a strict `AnalyzeRequest` containing ONLY the four permitted
 * public fields. Any extra fields (such as `reference_domains`) passed on an
 * input object are excluded.
 */
export function buildAnalyzeRequest(input: AnalyzeFormInput): AnalyzeRequest {
  return {
    raw_message: typeof input.raw_message === "string" ? input.raw_message : "",
    claimed_company: normalizeOptionalField(input.claimed_company),
    sender_email: normalizeOptionalField(input.sender_email),
    application_url: normalizeOptionalField(input.application_url),
  };
}

/**
 * Validate input against backend character and UTF-8 JSON body byte limits.
 */
export function validateAnalyzeInput(
  input: AnalyzeFormInput,
  maxBodyBytes: number = MAX_REQUEST_BODY_BYTES,
): AnalyzeValidationResult {
  const payload = buildAnalyzeRequest(input);
  const fieldErrors: AnalyzeFieldErrors = {};

  if (payload.raw_message.trim().length === 0) {
    fieldErrors.raw_message = "Please paste a job or internship offer message.";
  } else if (countUnicodeChars(payload.raw_message) > MAX_MESSAGE_CHARS) {
    fieldErrors.raw_message = `Message must not exceed ${MAX_MESSAGE_CHARS.toLocaleString("en-US")} characters.`;
  }

  if (
    payload.claimed_company !== null &&
    countUnicodeChars(payload.claimed_company) > MAX_COMPANY_CHARS
  ) {
    fieldErrors.claimed_company = `Company name must not exceed ${MAX_COMPANY_CHARS} characters.`;
  }

  if (
    payload.sender_email !== null &&
    countUnicodeChars(payload.sender_email) > MAX_SENDER_EMAIL_CHARS
  ) {
    fieldErrors.sender_email = `Sender email must not exceed ${MAX_SENDER_EMAIL_CHARS} characters.`;
  }

  if (
    payload.application_url !== null &&
    countUnicodeChars(payload.application_url) > MAX_APPLICATION_URL_CHARS
  ) {
    fieldErrors.application_url = `Application URL must not exceed ${MAX_APPLICATION_URL_CHARS.toLocaleString("en-US")} characters.`;
  }

  const bodyJson = JSON.stringify(payload);
  const bodyBytes = measureUtf8Bytes(bodyJson);

  if (bodyBytes > maxBodyBytes) {
    fieldErrors.body_size = `Request payload (${bodyBytes.toLocaleString("en-US")} bytes) exceeds the ${maxBodyBytes.toLocaleString("en-US")}-byte limit.`;
  }

  if (Object.keys(fieldErrors).length > 0) {
    return { valid: false, fieldErrors, bodyBytes };
  }

  return { valid: true, payload, bodyJson, bodyBytes };
}
