import { URL_ITEM_STATUS_LABELS, URL_OVERALL_STATUS_META } from "../lib/formatters";
import type { URLFindingResponse } from "../types/api";

interface URLFindingsCardProps {
  urlFindings: URLFindingResponse;
}

export function URLFindingsCard({ urlFindings }: URLFindingsCardProps) {
  const statusMeta = URL_OVERALL_STATUS_META[urlFindings.overall_status];

  return (
    <section
      aria-labelledby="url-findings-heading"
      className="saas-card flex min-w-0 flex-col p-5 sm:p-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 id="url-findings-heading" className="text-lg font-semibold tracking-tight text-slate-900">
          URL &amp; Link Inspection
        </h3>
        <span
          className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold ${statusMeta.className}`}
        >
          {statusMeta.label}
        </span>
      </div>

      <p className="mt-2 text-sm text-slate-600">
        URLs found:{" "}
        <strong className="font-semibold tabular-nums text-slate-900">
          {urlFindings.urls_found_count}
        </strong>
      </p>

      {urlFindings.email_domains_found.length > 0 ? (
        <div className="mt-2.5">
          <p className="text-xs font-medium text-slate-600">Extracted email domains (inert):</p>
          <ul className="mt-1 flex flex-wrap gap-1.5">
            {urlFindings.email_domains_found.map((domain, idx) => (
              <li key={`${domain}-${idx}`}>
                <code className="inline-block break-all rounded border border-slate-200 bg-slate-100 px-2 py-0.5 font-mono text-xs text-slate-800">
                  {domain}
                </code>
              </li>
            ))}
          </ul>
        </div>
      ) : null}

      {urlFindings.items.length === 0 ? (
        <p className="mt-3 rounded-xl border border-slate-200/80 bg-slate-50/80 px-4 py-3 text-sm text-slate-600">
          No URL items were extracted for structural inspection.
        </p>
      ) : (
        <ul className="mt-3 space-y-2.5">
          {urlFindings.items.map((item, idx) => (
            <li
              key={`${item.domain}-${item.scheme}-${idx}`}
              className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3.5 text-sm"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <code className="break-all font-mono font-medium text-slate-900">
                  {item.scheme ? `${item.scheme}://` : ""}
                  {item.domain}
                </code>
                <span className="rounded border border-slate-300 bg-white px-2 py-0.5 text-xs font-medium text-slate-700">
                  {URL_ITEM_STATUS_LABELS[item.status]}
                </span>
              </div>
              {item.flags.length > 0 ? (
                <ul className="mt-2 flex flex-wrap gap-1.5" aria-label="URL structural flags">
                  {item.flags.map((flag, fIdx) => (
                    <li key={`${flag}-${fIdx}`}>
                      <span className="inline-block break-all rounded border border-amber-300 bg-amber-50 px-1.5 py-0.5 font-mono text-xs font-medium text-amber-950">
                        {flag}
                      </span>
                    </li>
                  ))}
                </ul>
              ) : null}
              <p className="mt-2 break-words text-xs leading-relaxed text-slate-700 [overflow-wrap:anywhere] sm:text-sm">
                {item.note}
              </p>
            </li>
          ))}
        </ul>
      )}

      <p className="mt-auto border-t border-slate-100 pt-3 text-xs leading-relaxed text-slate-600 sm:text-sm">
        Offline structural inspection only — links are inert text and are never visited or checked
        against live reputation services.
      </p>
    </section>
  );
}
