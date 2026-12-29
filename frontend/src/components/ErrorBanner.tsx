import type { ApiClientError } from "../lib/apiClient";

interface ErrorBannerProps {
  error: ApiClientError;
  onDismiss: () => void;
}

const ERROR_TITLES: Record<ApiClientError["kind"], string> = {
  payload_too_large: "Message too large (HTTP 413)",
  unsupported_media_type: "Unsupported request format (HTTP 415)",
  validation_error: "Please check your input",
  rate_limited: "Too many requests (HTTP 429)",
  server_error: "Backend analysis error (HTTP 500)",
  service_unavailable: "Detection service unavailable (HTTP 503)",
  network_error: "Connection error",
  timeout: "Request timed out",
  invalid_response: "Unexpected backend response",
  http_error: "Request failed",
};

function getFriendlyBody(error: ApiClientError): string {
  switch (error.kind) {
    case "payload_too_large":
      return "Your submitted message and metadata exceed the backend's 256 KiB UTF-8 size limit. Shorten the message and try again.";
    case "unsupported_media_type":
      return "The backend expects UTF-8 JSON content. Please try submitting again.";
    case "validation_error":
      return error.validationDetail?.message ?? "Some fields did not pass validation.";
    case "rate_limited": {
      const wait = error.retryAfterSeconds;
      if (wait !== null && wait >= 1) {
        return `You have reached the request limit. Please wait ${wait} second${wait === 1 ? "" : "s"} before trying again.`;
      }
      return "You have reached the request limit. Please wait a moment before trying again.";
    }
    case "server_error":
      return "The backend encountered an internal error while analyzing this message. No sensitive details were exposed. Please try again later.";
    case "service_unavailable": {
      const wait = error.retryAfterSeconds;
      if (wait !== null && wait >= 1) {
        return `The detection service is temporarily busy or unavailable. Please retry in about ${wait} second${wait === 1 ? "" : "s"}.`;
      }
      return "The detection pipeline is currently unavailable. Retry the health check once the backend is ready.";
    }
    case "timeout":
      return "Analysis took too long to respond. Verify the backend is running smoothly and try again.";
    case "network_error":
      return "Unable to reach the backend server. Confirm the local FastAPI server is running and try again.";
    case "invalid_response":
      return "The backend returned data that did not match the expected response contract.";
    default:
      return "The request could not be completed. Please try again.";
  }
}

export function ErrorBanner({ error, onDismiss }: ErrorBannerProps) {
  const title = ERROR_TITLES[error.kind];
  const body = getFriendlyBody(error);
  const validationErrors = error.validationDetail?.errors ?? [];

  return (
    <div
      role="alert"
      className="rounded-xl border border-rose-300/90 bg-rose-50/90 px-4 py-3.5 text-sm text-rose-950 shadow-xs sm:px-5 sm:text-base"
    >
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="font-semibold">
            <span aria-hidden="true" className="mr-1.5">
              ■
            </span>
            {title}
          </p>
          <p className="mt-1 break-words text-sm leading-relaxed text-rose-900 [overflow-wrap:anywhere]">{body}</p>
          {validationErrors.length > 0 && (
            <ul className="mt-2 list-disc space-y-1 pl-5 text-sm leading-relaxed text-rose-900">
              {validationErrors.map((item, idx) => (
                <li key={`${item.type}-${idx}`} className="break-words [overflow-wrap:anywhere]">
                  {item.loc.length > 0 ? (
                    <span className="font-medium">{item.loc.join(".")}: </span>
                  ) : null}
                  {item.msg}
                </li>
              ))}
            </ul>
          )}
          {error.validationDetail?.truncated ? (
            <p className="mt-1.5 text-sm text-rose-800">
              Additional validation errors were omitted ({error.validationDetail.omitted_count ?? 0}{" "}
              truncated).
            </p>
          ) : null}
        </div>
        <button
          type="button"
          onClick={onDismiss}
          aria-label="Dismiss error"
          className="shrink-0 rounded-lg border border-rose-300 bg-white px-3 py-1.5 text-sm font-medium text-rose-900 shadow-xs transition-colors hover:bg-rose-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-rose-600 focus-visible:ring-offset-1"
        >
          Dismiss
        </button>
      </div>
    </div>
  );
}
