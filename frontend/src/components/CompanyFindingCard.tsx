import { COMPANY_STATUS_META } from "../lib/formatters";
import type { CompanyFindingResponse } from "../types/api";

interface CompanyFindingCardProps {
  companyFindings: CompanyFindingResponse;
}

export function CompanyFindingCard({ companyFindings }: CompanyFindingCardProps) {
  const statusMeta = COMPANY_STATUS_META[companyFindings.verification_status];

  return (
    <section
      aria-labelledby="company-findings-heading"
      className="min-w-0 rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 id="company-findings-heading" className="text-sm font-semibold text-slate-900">
          Company &amp; Domain Check
        </h3>
        <span
          className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${statusMeta.className}`}
        >
          <span aria-hidden="true">{statusMeta.symbol}</span>
          <span>{statusMeta.label}</span>
        </span>
      </div>

      <dl className="mt-3 space-y-2 text-xs">
        <div>
          <dt className="font-medium text-slate-600">Claimed company</dt>
          <dd className="mt-0.5 break-words text-slate-900 [overflow-wrap:anywhere]">
            {companyFindings.claimed_company ?? (
              <span className="italic text-slate-600">Not provided</span>
            )}
          </dd>
        </div>

        <div>
          <dt className="font-medium text-slate-600">Checked domains (inert)</dt>
          {companyFindings.checked_domains.length === 0 ? (
            <dd className="mt-0.5 italic text-slate-600">None available</dd>
          ) : (
            <dd className="mt-1">
              <ul className="flex flex-wrap gap-1.5">
                {companyFindings.checked_domains.map((domain, idx) => (
                  <li key={`${domain}-${idx}`}>
                    <code className="inline-block break-all rounded border border-slate-200 bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-800">
                      {domain}
                    </code>
                  </li>
                ))}
              </ul>
            </dd>
          )}
        </div>
      </dl>

      <p className="mt-3 break-words text-xs leading-relaxed text-slate-800 [overflow-wrap:anywhere]">
        {companyFindings.explanation}
      </p>

      <p className="mt-3 border-t border-slate-100 pt-2.5 text-[11px] text-slate-600">
        {statusMeta.summaryNote}
      </p>
    </section>
  );
}
