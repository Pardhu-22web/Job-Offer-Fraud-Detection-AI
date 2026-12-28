import { type FormEvent, useRef } from "react";
import { DEMO_PRESETS, type DemoPreset } from "../data/demoPresets";
import type { OfferFormValues } from "../hooks/useOfferAnalysis";
import {
  MAX_APPLICATION_URL_CHARS,
  MAX_COMPANY_CHARS,
  MAX_MESSAGE_CHARS,
  MAX_REQUEST_BODY_BYTES,
  MAX_SENDER_EMAIL_CHARS,
  type AnalyzeFieldErrors,
  countUnicodeChars,
  measureUtf8Bytes,
  validateAnalyzeInput,
} from "../lib/validation";

interface OfferFormProps {
  values: OfferFormValues;
  fieldErrors: AnalyzeFieldErrors;
  isSubmitting: boolean;
  pipelineUnavailable: boolean;
  onFieldChange: (field: keyof OfferFormValues, value: string) => void;
  onApplyPreset: (preset: DemoPreset) => void;
  onSubmit: () => void;
  onClear: () => void;
}

export function OfferForm({
  values,
  fieldErrors,
  isSubmitting,
  pipelineUnavailable,
  onFieldChange,
  onApplyPreset,
  onSubmit,
  onClear,
}: OfferFormProps) {
  const messageChars = countUnicodeChars(values.raw_message);
  const companyChars = countUnicodeChars(values.claimed_company);
  const emailChars = countUnicodeChars(values.sender_email);
  const urlChars = countUnicodeChars(values.application_url);

  const approxBytes = measureUtf8Bytes(
    JSON.stringify({
      raw_message: values.raw_message,
      claimed_company: values.claimed_company.trim() || null,
      sender_email: values.sender_email.trim() || null,
      application_url: values.application_url.trim() || null,
    }),
  );
  const nearByteLimit = approxBytes > Math.floor(MAX_REQUEST_BODY_BYTES * 0.85);
  const hasContent =
    values.raw_message.length > 0 ||
    values.claimed_company.length > 0 ||
    values.sender_email.length > 0 ||
    values.application_url.length > 0;

  const rawMessageRef = useRef<HTMLTextAreaElement>(null);
  const claimedCompanyRef = useRef<HTMLInputElement>(null);
  const senderEmailRef = useRef<HTMLInputElement>(null);
  const applicationUrlRef = useRef<HTMLInputElement>(null);

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const validation = validateAnalyzeInput(values);
    onSubmit();
    if (!validation.valid) {
      const errs = validation.fieldErrors;
      if (errs.raw_message || errs.body_size) {
        rawMessageRef.current?.focus();
      } else if (errs.claimed_company) {
        claimedCompanyRef.current?.focus();
      } else if (errs.sender_email) {
        senderEmailRef.current?.focus();
      } else if (errs.application_url) {
        applicationUrlRef.current?.focus();
      }
    }
  };

  return (
    <section
      aria-labelledby="offer-form-heading"
      className="saas-card p-5 sm:p-6 lg:p-7"
    >
      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <h2 id="offer-form-heading" className="text-xl font-semibold tracking-tight text-slate-900 sm:text-2xl">
          Analyze a Job or Internship Offer
        </h2>
        <span className="inline-flex w-fit items-center gap-1.5 rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-600">
          <span aria-hidden="true" className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
          In-memory only · Messages are not stored or logged
        </span>
      </div>
      <p className="mt-2 max-w-[78ch] text-sm leading-relaxed text-slate-600 sm:text-base">
        Paste a job or internship message below, optionally add company, email, or link details,
        and click Analyze Offer to review clear risk and authenticity findings.
      </p>

      {/* Fictional demo presets */}
      <div className="mt-5 rounded-xl border border-slate-200/80 bg-slate-50/80 p-4">
        <p className="text-sm font-medium text-slate-800">
          Try a fictional sample{" "}
          <span className="font-normal text-slate-600">
            (synthetic examples only — not real companies or incidents)
          </span>
        </p>
        <div
          className="mt-2.5 flex flex-wrap gap-2"
          role="group"
          aria-label="Fictional sample presets"
        >
          {DEMO_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              disabled={isSubmitting}
              title={preset.description}
              onClick={() => onApplyPreset(preset)}
              className="rounded-lg border border-slate-300/90 bg-white px-3.5 py-2 text-sm font-medium text-slate-800 shadow-xs transition-colors hover:border-slate-400 hover:bg-slate-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-600 focus-visible:ring-offset-1 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {preset.label}
            </button>
          ))}
        </div>
      </div>

      <form onSubmit={handleSubmit} noValidate className="mt-5 space-y-5">
        {/* Required message field */}
        <div>
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <label htmlFor="raw_message" className="block text-sm font-semibold text-slate-900 sm:text-base">
              Offer message <span className="text-rose-700">*</span>
            </label>
            <span
              id="raw_message_counter"
              className={`text-xs tabular-nums ${
                messageChars > MAX_MESSAGE_CHARS
                  ? "font-medium text-rose-700"
                  : nearByteLimit
                    ? "font-medium text-amber-800"
                    : "text-slate-600"
              }`}
            >
              {messageChars.toLocaleString("en-US")} / {MAX_MESSAGE_CHARS.toLocaleString("en-US")}{" "}
              chars
            </span>
          </div>
          <textarea
            ref={rawMessageRef}
            id="raw_message"
            name="raw_message"
            rows={7}
            required
            value={values.raw_message}
            onChange={(e) => onFieldChange("raw_message", e.target.value)}
            disabled={isSubmitting}
            aria-invalid={Boolean(fieldErrors.raw_message || fieldErrors.body_size)}
            aria-describedby={
              [
                "raw_message_counter",
                nearByteLimit && !fieldErrors.body_size ? "raw_message_byte_hint" : null,
                fieldErrors.raw_message ? "raw_message_error" : null,
                fieldErrors.body_size ? "body_size_error" : null,
              ]
                .filter(Boolean)
                .join(" ") || undefined
            }
            placeholder="Paste the full job or internship email, chat message, or posting text here…"
            className={`mt-2 block w-full resize-y rounded-xl border px-4 py-3 text-base leading-relaxed text-slate-900 shadow-xs transition-colors placeholder:text-slate-400 focus:border-slate-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-600/30 disabled:cursor-not-allowed disabled:bg-slate-50 ${
              fieldErrors.raw_message || fieldErrors.body_size
                ? "border-rose-400 bg-rose-50/30"
                : "border-slate-300 bg-white"
            }`}
          />
          {fieldErrors.raw_message ? (
            <p id="raw_message_error" role="alert" className="mt-1.5 text-sm font-medium text-rose-700">
              {fieldErrors.raw_message}
            </p>
          ) : null}
          {fieldErrors.body_size ? (
            <p id="body_size_error" role="alert" className="mt-1.5 text-sm font-medium text-rose-700">
              {fieldErrors.body_size}
            </p>
          ) : nearByteLimit ? (
            <p id="raw_message_byte_hint" className="mt-1.5 text-xs text-amber-800 sm:text-sm">
              Payload size: {approxBytes.toLocaleString("en-US")} /{" "}
              {MAX_REQUEST_BODY_BYTES.toLocaleString("en-US")} UTF-8 bytes.
            </p>
          ) : null}
        </div>

        {/* Optional metadata */}
        <fieldset className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-4 sm:p-5">
          <legend className="px-1.5 text-xs font-semibold uppercase tracking-wider text-slate-600">
            Optional context (helps company &amp; link checks)
          </legend>

          <div className="mt-2 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 lg:gap-5">
            <div className="min-w-0">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <label htmlFor="claimed_company" className="block text-sm font-medium text-slate-800 sm:text-base">
                  Claimed company
                </label>
                <span
                  id="claimed_company_counter"
                  className={`text-xs tabular-nums ${
                    companyChars > MAX_COMPANY_CHARS ? "font-medium text-rose-700" : "text-slate-600"
                  }`}
                >
                  {companyChars}/{MAX_COMPANY_CHARS}
                </span>
              </div>
              <input
                ref={claimedCompanyRef}
                id="claimed_company"
                name="claimed_company"
                type="text"
                autoComplete="off"
                value={values.claimed_company}
                onChange={(e) => onFieldChange("claimed_company", e.target.value)}
                disabled={isSubmitting}
                aria-invalid={Boolean(fieldErrors.claimed_company)}
                aria-describedby={
                  [
                    "claimed_company_counter",
                    fieldErrors.claimed_company ? "claimed_company_error" : null,
                  ]
                    .filter(Boolean)
                    .join(" ") || undefined
                }
                placeholder="e.g., Northwind Software"
                className={`mt-1.5 block w-full rounded-xl border bg-white px-3.5 py-2.5 text-base leading-relaxed text-slate-900 shadow-xs transition-colors placeholder:text-slate-400 focus:border-slate-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-600/30 disabled:cursor-not-allowed disabled:bg-slate-50 ${
                  fieldErrors.claimed_company ? "border-rose-400 bg-rose-50/30" : "border-slate-300"
                }`}
              />
              {fieldErrors.claimed_company ? (
                <p id="claimed_company_error" role="alert" className="mt-1 text-sm font-medium text-rose-700">
                  {fieldErrors.claimed_company}
                </p>
              ) : null}
            </div>

            <div className="min-w-0">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <label htmlFor="sender_email" className="block text-sm font-medium text-slate-800 sm:text-base">
                  Sender email
                </label>
                <span
                  id="sender_email_counter"
                  className={`text-xs tabular-nums ${
                    emailChars > MAX_SENDER_EMAIL_CHARS ? "font-medium text-rose-700" : "text-slate-600"
                  }`}
                >
                  {emailChars}/{MAX_SENDER_EMAIL_CHARS}
                </span>
              </div>
              <input
                ref={senderEmailRef}
                id="sender_email"
                name="sender_email"
                type="text"
                inputMode="email"
                autoComplete="off"
                value={values.sender_email}
                onChange={(e) => onFieldChange("sender_email", e.target.value)}
                disabled={isSubmitting}
                aria-invalid={Boolean(fieldErrors.sender_email)}
                aria-describedby={
                  [
                    "sender_email_counter",
                    fieldErrors.sender_email ? "sender_email_error" : null,
                  ]
                    .filter(Boolean)
                    .join(" ") || undefined
                }
                placeholder="e.g., careers@company.example"
                className={`mt-1.5 block w-full rounded-xl border bg-white px-3.5 py-2.5 text-base leading-relaxed text-slate-900 shadow-xs transition-colors placeholder:text-slate-400 focus:border-slate-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-600/30 disabled:cursor-not-allowed disabled:bg-slate-50 ${
                  fieldErrors.sender_email ? "border-rose-400 bg-rose-50/30" : "border-slate-300"
                }`}
              />
              {fieldErrors.sender_email ? (
                <p id="sender_email_error" role="alert" className="mt-1 text-sm font-medium text-rose-700">
                  {fieldErrors.sender_email}
                </p>
              ) : null}
            </div>

            <div className="min-w-0 sm:col-span-2 lg:col-span-1">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <label htmlFor="application_url" className="block text-sm font-medium text-slate-800 sm:text-base">
                  Application URL
                </label>
                <span
                  id="application_url_counter"
                  className={`text-xs tabular-nums ${
                    urlChars > MAX_APPLICATION_URL_CHARS ? "font-medium text-rose-700" : "text-slate-600"
                  }`}
                >
                  {urlChars}/{MAX_APPLICATION_URL_CHARS.toLocaleString("en-US")}
                </span>
              </div>
              <input
                ref={applicationUrlRef}
                id="application_url"
                name="application_url"
                type="text"
                inputMode="url"
                autoComplete="off"
                value={values.application_url}
                onChange={(e) => onFieldChange("application_url", e.target.value)}
                disabled={isSubmitting}
                aria-invalid={Boolean(fieldErrors.application_url)}
                aria-describedby={
                  [
                    "application_url_counter",
                    "application_url_hint",
                    fieldErrors.application_url ? "application_url_error" : null,
                  ]
                    .filter(Boolean)
                    .join(" ")
                }
                placeholder="e.g., https://careers.company.example/jobs/101"
                className={`mt-1.5 block w-full rounded-xl border bg-white px-3.5 py-2.5 text-base leading-relaxed text-slate-900 shadow-xs transition-colors placeholder:text-slate-400 focus:border-slate-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-600/30 disabled:cursor-not-allowed disabled:bg-slate-50 ${
                  fieldErrors.application_url ? "border-rose-400 bg-rose-50/30" : "border-slate-300"
                }`}
              />
              <p id="application_url_hint" className="mt-1 text-xs text-slate-600">
                Inspected offline as text only — the application never visits or opens links.
              </p>
              {fieldErrors.application_url ? (
                <p id="application_url_error" role="alert" className="mt-1 text-sm font-medium text-rose-700">
                  {fieldErrors.application_url}
                </p>
              ) : null}
            </div>
          </div>
        </fieldset>

        {/* Actions */}
        <div className="flex flex-wrap items-center gap-3 pt-1">
          <button
            type="submit"
            disabled={isSubmitting || pipelineUnavailable}
            className="inline-flex min-h-[44px] items-center gap-2 rounded-xl bg-slate-900 px-6 py-2.5 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-slate-800 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-600 focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-60 sm:text-base"
          >
            {isSubmitting ? (
              <>
                <span
                  aria-hidden="true"
                  className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-white border-t-transparent motion-reduce:animate-none"
                />
                <span>Analyzing…</span>
              </>
            ) : (
              <span>Analyze Offer</span>
            )}
          </button>

          <button
            type="button"
            onClick={onClear}
            disabled={!hasContent && !isSubmitting}
            className="min-h-[44px] rounded-xl border border-slate-300 bg-white px-5 py-2.5 text-sm font-medium text-slate-700 shadow-xs transition-colors hover:bg-slate-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-600 focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-50 sm:text-base"
          >
            Clear
          </button>

          {pipelineUnavailable ? (
            <span className="text-sm text-rose-800">
              Analysis is disabled until the backend pipeline is ready.
            </span>
          ) : null}
        </div>
      </form>
    </section>
  );
}
