interface RecommendedActionsProps {
  actions: string[];
}

export function RecommendedActions({ actions }: RecommendedActionsProps) {
  return (
    <section
      aria-labelledby="recommended-actions-heading"
      className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
    >
      <h3 id="recommended-actions-heading" className="text-base font-semibold text-slate-900">
        Recommended Next Steps
      </h3>
      {actions.length === 0 ? (
        <p className="mt-2 text-sm leading-relaxed text-slate-600 sm:text-base">
          No specific protective actions were returned for this message. Always verify offers
          independently through official company channels.
        </p>
      ) : (
        <ul className="mt-3 list-disc space-y-2 pl-5 text-sm leading-relaxed text-slate-800 sm:text-base">
          {actions.map((action, idx) => (
            <li key={`${idx}-${action.slice(0, 24)}`} className="break-words [overflow-wrap:anywhere]">
              {action}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
