import { AnalysisResult } from "./components/AnalysisResult";
import { ErrorBanner } from "./components/ErrorBanner";
import { Header } from "./components/Header";
import { OfferForm } from "./components/OfferForm";
import { ServiceStatusBanner } from "./components/ServiceStatusBanner";
import { useHealthStatus } from "./hooks/useHealthStatus";
import { useOfferAnalysis } from "./hooks/useOfferAnalysis";

export interface AppProps {
  fetchImpl?: typeof fetch;
}

export default function App({ fetchImpl }: AppProps = {}) {
  const health = useHealthStatus({ fetchImpl });
  const analysis = useOfferAnalysis({ fetchImpl });

  return (
    <div className="flex min-h-screen flex-col text-slate-900">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-lg focus:bg-slate-900 focus:px-3.5 focus:py-2 focus:text-sm focus:font-medium focus:text-white focus:shadow-md focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:ring-offset-2"
      >
        Skip to main content
      </a>

      <Header healthMode={health.mode} />

      <main
        id="main-content"
        className="w-full flex-1 space-y-6 px-4 py-6 sm:px-6 sm:py-8 lg:space-y-7 lg:px-8 xl:px-10"
      >
        <ServiceStatusBanner
          mode={health.mode}
          health={health.health}
          errorMessage={health.errorMessage}
          isChecking={health.isChecking}
          onRetry={health.retry}
        />

        {analysis.apiError ? (
          <ErrorBanner error={analysis.apiError} onDismiss={analysis.dismissError} />
        ) : null}

        <OfferForm
          values={analysis.values}
          fieldErrors={analysis.fieldErrors}
          isSubmitting={analysis.isSubmitting}
          pipelineUnavailable={health.mode === "unavailable"}
          onFieldChange={analysis.setField}
          onApplyPreset={analysis.applyPreset}
          onSubmit={() => {
            void analysis.submit();
          }}
          onClear={analysis.clear}
        />

        {analysis.result ? <AnalysisResult result={analysis.result} /> : null}
      </main>

      <footer className="mt-4 border-t border-slate-200/90 bg-white">
        <div className="flex w-full flex-col gap-2 px-4 py-5 text-xs leading-relaxed text-slate-600 sm:flex-row sm:items-center sm:justify-between sm:px-6 sm:text-sm lg:px-8 xl:px-10">
          <p className="max-w-[95ch]">
            Local offline analysis MVP — submitted messages stay in browser memory and are not
            stored by this application. Results are heuristic risk assessments, not guarantees.
          </p>
          <p className="shrink-0 text-xs font-medium text-slate-500">
            Zero cloud uploads · In-memory only
          </p>
        </div>
      </footer>
    </div>
  );
}
