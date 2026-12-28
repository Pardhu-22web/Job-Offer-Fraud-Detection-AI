import { PATTERN_STATUS_META, formatRatioPercent } from "../lib/formatters";
import type { UnknownPatternResultResponse } from "../types/api";

interface UncertaintyNoticeProps {
  unknownPatternCheck: UnknownPatternResultResponse;
  uncertaintyNotes: string[];
}

function dedupeNotes(items: string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of items) {
    const cleaned = raw.trim();
    if (cleaned && !seen.has(cleaned)) {
      seen.add(cleaned);
      out.push(cleaned);
    }
  }
  return out;
}

export function UncertaintyNotice({
  unknownPatternCheck,
  uncertaintyNotes,
}: UncertaintyNoticeProps) {
  const statusMeta = PATTERN_STATUS_META[unknownPatternCheck.status];
  const combinedNotes = dedupeNotes([...unknownPatternCheck.notes, ...uncertaintyNotes]);

  return (
    <section
      aria-labelledby="uncertainty-notice-heading"
      className="saas-card-muted p-5 sm:p-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 id="uncertainty-notice-heading" className="text-lg font-semibold tracking-tight text-slate-900">
          Unknown Information &amp; Uncertainty
        </h3>
        <span
          className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${statusMeta.className}`}
        >
          <span aria-hidden="true">{statusMeta.symbol}</span>
          <span>{statusMeta.label}</span>
        </span>
      </div>

      <p className="mt-2.5 max-w-[90ch] text-sm leading-relaxed text-slate-700">
        Unfamiliar or out-of-distribution text reflects{" "}
        <strong className="font-semibold text-slate-900">uncertainty only</strong> — it adds{" "}
        <strong className="font-semibold text-slate-900">0 risk points</strong> and does not
        independently indicate fraud.
      </p>

      <div className="mt-4 rounded-xl border border-slate-200/80 bg-white px-4 py-3 text-sm leading-relaxed text-slate-700">
        <p className="font-semibold text-slate-900">What could not be checked offline</p>
        <ul className="mt-1.5 max-w-[90ch] list-disc space-y-1 pl-5 text-xs leading-relaxed sm:text-sm">
          <li>Live website ownership, SSL/TLS certificates, or linked page contents.</li>
          <li>Email header authenticity (SPF, DKIM, DMARC) or sender mailbox ownership.</li>
          <li>Individual recruiter employment status or company hiring authorization.</li>
        </ul>
      </div>

      <dl className="mt-4 grid grid-cols-2 gap-4 rounded-xl border border-slate-200/80 bg-white p-4 text-sm sm:grid-cols-4">
        <div className="min-w-0">
          <dt className="text-xs text-slate-600">Lexical tokens</dt>
          <dd className="mt-0.5 font-semibold tabular-nums text-slate-900">
            {unknownPatternCheck.raw_word_count.toLocaleString("en-US")}
          </dd>
        </div>
        <div className="min-w-0">
          <dt className="text-xs text-slate-600">In-vocab features</dt>
          <dd className="mt-0.5 font-semibold tabular-nums text-slate-900">
            {unknownPatternCheck.in_vocab_features.toLocaleString("en-US")}
          </dd>
        </div>
        <div className="min-w-0">
          <dt className="text-xs text-slate-600">OOV rate</dt>
          <dd className="mt-0.5 font-semibold tabular-nums text-slate-900">
            {formatRatioPercent(unknownPatternCheck.tfidf_oov_rate)}
          </dd>
        </div>
        <div className="min-w-0">
          <dt className="text-xs text-slate-600">Non-Latin ratio</dt>
          <dd className="mt-0.5 font-semibold tabular-nums text-slate-900">
            {formatRatioPercent(unknownPatternCheck.non_latin_ratio)}
          </dd>
        </div>
      </dl>

      {combinedNotes.length > 0 ? (
        <ul className="mt-4 max-w-[95ch] list-disc space-y-1.5 pl-5 text-sm leading-relaxed text-slate-700">
          {combinedNotes.map((note, idx) => (
            <li key={`note-${idx}`} className="break-words [overflow-wrap:anywhere]">
              {note}
            </li>
          ))}
        </ul>
      ) : null}
    </section>
  );
}
