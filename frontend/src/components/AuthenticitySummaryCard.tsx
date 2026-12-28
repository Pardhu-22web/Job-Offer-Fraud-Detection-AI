import { AUTHENTICITY_STATUS_META, COMPANY_STATUS_META } from "../lib/formatters";
import type { CompanyFindingResponse } from "../types/api";

interface AuthenticitySummaryCardProps {
  companyFindings: CompanyFindingResponse;
}

export function AuthenticitySummaryCard({ companyFindings }: AuthenticitySummaryCardProps) {
  const detailStatus = companyFindings.authenticity_status ?? null;
  const meta = detailStatus
    ? AUTHENTICITY_STATUS_META[detailStatus]
    : null;
  const legacyMeta = COMPANY_STATUS_META[companyFindings.verification_status];

  const badgeLabel = meta ? meta.label : legacyMeta.label;
  const badgeSymbol = meta ? meta.symbol : legacyMeta.symbol;
  // Never style unverified lexical mismatch in red; reserve rose strictly for trusted conflicts.
  const badgeClass = meta
    ? meta.className
    : companyFindings.verification_status === "mismatched"
      ? "border-amber-300 bg-amber-50 text-amber-950"
      : legacyMeta.className;
  const note = meta ? meta.shortNote : legacyMeta.summaryNote;
  const registryText =
    meta
      ? meta.trustedLabel
      : companyFindings.reference_source_trusted
        ? "Checked against operator trusted reference"
        : "No trusted operator reference available";

  return (
    <section
      aria-labelledby="authenticity-summary-heading"
      className="saas-card flex min-w-0 flex-col p-5 sm:p-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
          Pillar B — Authenticity Verification
        </p>
      </div>
      <h2 id="authenticity-summary-heading" className="mt-1 text-xl font-semibold tracking-tight text-slate-900 sm:text-2xl">
        Company &amp; Sender Identity
      </h2>

      <div className="mt-4 rounded-xl border border-slate-100 bg-slate-50/80 px-4 py-3.5">
        <span
          className={`inline-flex items-center gap-1.5 rounded-full border px-3.5 py-1.5 text-sm font-semibold sm:text-base ${badgeClass}`}
        >
          <span aria-hidden="true">{badgeSymbol}</span>
          <span>{badgeLabel}</span>
        </span>
        <dl className="mt-3 grid grid-cols-1 gap-2 text-sm sm:grid-cols-2">
          <div className="min-w-0">
            <dt className="text-xs font-medium text-slate-500">Claimed company</dt>
            <dd className="mt-0.5 break-words font-semibold text-slate-900 [overflow-wrap:anywhere]">
              {companyFindings.claimed_company ?? "Not provided"}
            </dd>
          </div>
          <div className="min-w-0">
            <dt className="text-xs font-medium text-slate-500">Reference source</dt>
            <dd className="mt-0.5 break-words font-medium text-slate-800 [overflow-wrap:anywhere]">
              {registryText}
            </dd>
          </div>
        </dl>
      </div>

      <p className="mt-4 break-words text-sm leading-relaxed text-slate-700 [overflow-wrap:anywhere] sm:text-base">
        {note}
      </p>

      <p className="mt-auto border-t border-slate-100 pt-3 text-xs leading-relaxed text-slate-600 sm:text-sm">
        Offline check only — never proves sender mailbox ownership or replaces official employer
        verification.
      </p>
    </section>
  );
}
