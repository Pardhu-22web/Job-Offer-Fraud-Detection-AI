/**
 * Frontend API endpoint and timeout configuration.
 *
 * Defaults to relative `/api/v1/...` paths so local Vite dev uses the built-in
 * `/api` proxy (`vite.config.ts` -> http://127.0.0.1:8000) without CORS friction.
 * Set optional `VITE_API_BASE_URL` for non-proxy builds or direct requests.
 */

export const HEALTH_ENDPOINT = "/api/v1/health";
export const ANALYZE_ENDPOINT = "/api/v1/analyze";

export const DEFAULT_HEALTH_TIMEOUT_MS = 10_000;
export const DEFAULT_ANALYZE_TIMEOUT_MS = 30_000;

/**
 * Normalize an optional API base URL. Returns `""` when unset or blank so
 * requests use the relative Vite `/api` proxy. Rejects non-HTTP(S) schemes.
 */
export function normalizeApiBaseUrl(raw?: string | null): string {
  if (!raw) {
    return "";
  }
  const trimmed = raw.trim().replace(/\/+$/, "");
  if (!trimmed) {
    return "";
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error("VITE_API_BASE_URL must be a valid http:// or https:// URL.");
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error("VITE_API_BASE_URL must use http:// or https://.");
  }
  if (parsed.search || parsed.hash || parsed.username || parsed.password) {
    throw new Error(
      "VITE_API_BASE_URL must not contain credentials, query parameters, or fragments.",
    );
  }
  return trimmed;
}

export function getApiBaseUrl(): string {
  return normalizeApiBaseUrl(import.meta.env.VITE_API_BASE_URL);
}

export function buildApiUrl(path: string, baseUrl?: string | null): string {
  const normalizedBase = baseUrl === undefined ? getApiBaseUrl() : normalizeApiBaseUrl(baseUrl);
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  return `${normalizedBase}${normalizedPath}`;
}
