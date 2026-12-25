import { useCallback, useEffect, useRef, useState } from "react";
import type { DemoPreset } from "../data/demoPresets";
import { ApiClientError, analyzeOffer } from "../lib/apiClient";
import { type AnalyzeFieldErrors, validateAnalyzeInput } from "../lib/validation";
import type { AnalyzeResponse } from "../types/api";

export interface OfferFormValues {
  raw_message: string;
  claimed_company: string;
  sender_email: string;
  application_url: string;
}

const EMPTY_VALUES: OfferFormValues = {
  raw_message: "",
  claimed_company: "",
  sender_email: "",
  application_url: "",
};

export interface UseOfferAnalysisResult {
  values: OfferFormValues;
  fieldErrors: AnalyzeFieldErrors;
  apiError: ApiClientError | null;
  result: AnalyzeResponse | null;
  isSubmitting: boolean;
  setField: (field: keyof OfferFormValues, value: string) => void;
  applyPreset: (preset: DemoPreset) => void;
  submit: () => Promise<void>;
  clear: () => void;
  dismissError: () => void;
}

/**
 * Ephemeral in-memory state hook for offer submission and analysis lifecycle.
 * Zero browser storage, zero logging, guards against duplicate submissions
 * and stale async responses overwriting newer/cleared state.
 */
export function useOfferAnalysis(options?: {
  baseUrl?: string | null;
  fetchImpl?: typeof fetch;
  timeoutMs?: number;
}): UseOfferAnalysisResult {
  const baseUrl = options?.baseUrl;
  const fetchImpl = options?.fetchImpl;
  const timeoutMs = options?.timeoutMs;

  const mountedRef = useRef(true);
  const submittingRef = useRef(false);
  const requestIdRef = useRef(0);
  const abortControllerRef = useRef<AbortController | null>(null);

  const [values, setValues] = useState<OfferFormValues>(EMPTY_VALUES);
  const [fieldErrors, setFieldErrors] = useState<AnalyzeFieldErrors>({});
  const [apiError, setApiError] = useState<ApiClientError | null>(null);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const abortActiveRequest = useCallback(() => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      requestIdRef.current += 1;
      abortActiveRequest();
    };
  }, [abortActiveRequest]);

  const setField = useCallback((field: keyof OfferFormValues, value: string) => {
    setValues((prev) => ({ ...prev, [field]: value }));
    setFieldErrors((prev) => {
      if (!prev[field] && !prev.body_size) {
        return prev;
      }
      const next = { ...prev };
      delete next[field];
      delete next.body_size;
      return next;
    });
  }, []);

  const applyPreset = useCallback(
    (preset: DemoPreset) => {
      abortActiveRequest();
      requestIdRef.current += 1;
      submittingRef.current = false;
      setValues({ ...preset.values });
      setFieldErrors({});
      setApiError(null);
      setResult(null);
      setIsSubmitting(false);
    },
    [abortActiveRequest],
  );

  const clear = useCallback(() => {
    abortActiveRequest();
    requestIdRef.current += 1;
    submittingRef.current = false;
    setValues(EMPTY_VALUES);
    setFieldErrors({});
    setApiError(null);
    setResult(null);
    setIsSubmitting(false);
  }, [abortActiveRequest]);

  const dismissError = useCallback(() => {
    setApiError(null);
  }, []);

  const submit = useCallback(async () => {
    if (submittingRef.current) {
      return;
    }

    const validation = validateAnalyzeInput(values);
    if (!validation.valid) {
      setFieldErrors(validation.fieldErrors);
      setApiError(null);
      return;
    }

    submittingRef.current = true;
    const reqId = ++requestIdRef.current;
    const controller = new AbortController();
    abortControllerRef.current = controller;
    setFieldErrors({});
    setApiError(null);
    setResult(null);
    setIsSubmitting(true);

    try {
      const response = await analyzeOffer(values, {
        baseUrl,
        fetchImpl,
        timeoutMs,
        signal: controller.signal,
      });
      if (!mountedRef.current || reqId !== requestIdRef.current || controller.signal.aborted) {
        return;
      }
      setResult(response);
    } catch (err) {
      if (!mountedRef.current || reqId !== requestIdRef.current || controller.signal.aborted) {
        return;
      }
      const normalized =
        err instanceof ApiClientError
          ? err
          : new ApiClientError("network_error", "Unable to complete analysis. Please try again.");
      setApiError(normalized);
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
      if (mountedRef.current && reqId === requestIdRef.current) {
        submittingRef.current = false;
        setIsSubmitting(false);
      }
    }
  }, [values, baseUrl, fetchImpl, timeoutMs]);

  return {
    values,
    fieldErrors,
    apiError,
    result,
    isSubmitting,
    setField,
    applyPreset,
    submit,
    clear,
    dismissError,
  };
}
