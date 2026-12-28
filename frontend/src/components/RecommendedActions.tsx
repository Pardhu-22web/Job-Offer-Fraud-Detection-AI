interface RecommendedActionsProps {
  actions: string[];
}

export function RecommendedActions({ actions }: RecommendedActionsProps) {
  return (
    <section
      aria-labelledby="recommended-actions-heading"
      className="saas-card flex flex-col p-5 sm:p-6"
    >
      <h3 id="recommended-actions-heading" className="text-lg font-semibold tracking-tight text-slate-900">
        Recommended Next Steps
      </h3>
      {actions.length === 0 ? (
        <p className="mt-3 rounded-xl border border-slate-200/80 bg-slate-50/80 px-4 py-3 text-sm leading-relaxed text-slate-600 sm:text-base">
          No specific protective actions were returned for this message. Always verify offers
          independently through official company channels.
        </p>
      ) : (
        <ul className="mt-4 space-y-2.5 text-sm leading-relaxed text-slate-800 sm:text-base">
          {actions.map((action, idx) => (
            <li
              key={`${idx}-${action.slice(0, 24)}`}
              className="flex items-start gap-3 rounded-xl border border-slate-100 bg-slate-50/70 px-3.5 py-3 break-words [overflow-wrap:anywhere]"
            >
              <span
                aria-hidden="true"
                className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-slate-900 text-xs font-semibold text-white"
              >
                {idx + 1}
              </span>
              <span className="min-w-0">{action}</span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
