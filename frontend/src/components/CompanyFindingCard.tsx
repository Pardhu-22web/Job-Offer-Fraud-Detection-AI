import {
  AUTHENTICITY_STATUS_META,
  COMPANY_STATUS_META,
  DOMAIN_PROVENANCE_CATEGORY_META,
  DOMAIN_PROVENANCE_SOURCE_LABELS,
} from "../lib/formatters";
import type {
  CompanyFindingResponse,
  DomainProvenanceItemResponse,
  DomainProvenanceSource,
} from "../types/api";

interface CompanyFindingCardProps {
  companyFindings: CompanyFindingResponse;
}

const SOURCE_ORDER: readonly DomainProvenanceSource[] = [
  "sender_email",
  "application_url",
  "message_body",
];

function groupBySource(
  items: DomainProvenanceItemResponse[],
): Array<{ source: DomainProvenanceSource; items: DomainProvenanceItemResponse[] }> {
  const buckets = new Map<DomainProvenanceSource, DomainProvenanceItemResponse[]>();
  for (const src of SOURCE_ORDER) {
    buckets.set(src, []);
  }
  for (const item of items) {
    for (const src of item.sources) {
      buckets.get(src)?.push(item);
    }
  }
  return SOURCE_ORDER.map((source) => ({
    source,
    items: buckets.get(source) ?? [],
  })).filter((group) => group.items.length > 0);
}

export function CompanyFindingCard({ companyFindings }: CompanyFindingCardProps) {
  const detailStatus = companyFindings.authenticity_status ?? null;
  const detailMeta = detailStatus ? AUTHENTICITY_STATUS_META[detailStatus] : null;
  const legacyMeta = COMPANY_STATUS_META[companyFindings.verification_status];

  const badgeLabel = detailMeta ? detailMeta.label : legacyMeta.label;
  const badgeSymbol = detailMeta ? detailMeta.symbol : legacyMeta.symbol;
  // Reserve rose/red strictly for trusted_reference_conflict; use amber for unverified mismatch.
  const badgeClass = detailMeta
    ? detailMeta.className
    : companyFindings.verification_status === "mismatched"
      ? "border-amber-300 bg-amber-50 text-amber-950"
      : legacyMeta.className;
  const summaryNote = detailMeta ? detailMeta.shortNote : legacyMeta.summaryNote;

  const provenanceItems = companyFindings.domain_provenance ?? [];
  const groupedProvenance = groupBySource(provenanceItems);

  return (
    <section
      aria-labelledby="company-findings-heading"
      className="min-w-0 rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 id="company-findings-heading" className="text-base font-semibold text-slate-900">
          Company &amp; Domain Provenance
        </h3>
        <span
          className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${badgeClass}`}
        >
          <span aria-hidden="true">{badgeSymbol}</span>
          <span>{badgeLabel}</span>
        </span>
      </div>

      <dl className="mt-3 space-y-2 text-sm">
        <div>
          <dt className="font-medium text-slate-600">Claimed company</dt>
          <dd className="mt-0.5 break-words text-slate-900 [overflow-wrap:anywhere]">
            {companyFindings.claimed_company ?? (
              <span className="italic text-slate-600">Not provided</span>
            )}
          </dd>
        </div>

        {groupedProvenance.length > 0 ? (
          <div>
            <dt className="font-medium text-slate-600">Domains by source (inert text)</dt>
            <dd className="mt-1.5 space-y-2.5">
              {groupedProvenance.map(({ source, items }) => (
                <div
                  key={source}
                  className="rounded-lg border border-slate-200 bg-slate-50/70 p-2.5"
                >
                  <p className="text-xs font-semibold uppercase tracking-wide text-slate-600">
                    {DOMAIN_PROVENANCE_SOURCE_LABELS[source]}
                  </p>
                  <ul className="mt-1.5 space-y-1.5">
                    {items.map((item, idx) => {
                      const catMeta = DOMAIN_PROVENANCE_CATEGORY_META[item.category];
                      return (
                        <li
                          key={`${source}-${item.domain}-${idx}`}
                          className="flex flex-wrap items-center justify-between gap-2"
                        >
                          <code className="break-all rounded border border-slate-200 bg-white px-2 py-0.5 font-mono text-xs text-slate-900">
                            {item.domain}
                          </code>
                          <span
                            className={`rounded-full border px-2 py-0.5 text-xs font-medium ${catMeta.className}`}
                          >
                            {catMeta.label}
                          </span>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              ))}
            </dd>
          </div>
        ) : (
          <div>
            <dt className="font-medium text-slate-600">Checked domains (inert)</dt>
            {companyFindings.checked_domains.length === 0 ? (
              <dd className="mt-0.5 italic text-slate-600">None available</dd>
            ) : (
              <dd className="mt-1">
                <ul className="flex flex-wrap gap-1.5">
                  {companyFindings.checked_domains.map((domain, idx) => (
                    <li key={`${domain}-${idx}`}>
                      <code className="inline-block break-all rounded border border-slate-200 bg-slate-100 px-2 py-0.5 font-mono text-xs text-slate-800">
                        {domain}
                      </code>
                    </li>
                  ))}
                </ul>
              </dd>
            )}
          </div>
        )}
      </dl>

      <p className="mt-3 break-words text-sm leading-relaxed text-slate-800 [overflow-wrap:anywhere]">
        {companyFindings.explanation}
      </p>

      <p className="mt-3 border-t border-slate-100 pt-2.5 text-xs leading-relaxed text-slate-600 sm:text-sm">
        {summaryNote}
      </p>
    </section>
  );
}
