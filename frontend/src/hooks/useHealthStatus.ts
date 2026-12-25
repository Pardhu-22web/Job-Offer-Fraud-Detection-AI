import { useCallback, useEffect, useRef, useState } from "react";
import { ApiClientError, checkHealth } from "../lib/apiClient";
import type { HealthResponse } from "../types/api";

export type ServiceHealthMode =
  | "checking"
  | "operational"
  | "degraded"
  | "unavailable"
  | "unreachable";

export interface HealthState {
  mode: ServiceHealthMode;
  health: HealthResponse | null;
  errorMessage: string | null;
  isChecking: boolean;
}

export interface UseHealthStatusResult extends HealthState {
  retry: () => void;
}

function mapHealthResponse(health: HealthResponse, httpStatus: number): ServiceHealthMode {
  if (httpStatus === 503 || !health.pipeline_ready || health.status === "unavailable") {
    return "unavailable";
  }
  if (health.status === "degraded" || health.analysis_mode === "degraded") {
    return "degraded";
  }
  return "operational";
}

export function useHealthStatus(options?: {
  baseUrl?: string | null;
  fetchImpl?: typeof fetch;
  timeoutMs?: number;
}): UseHealthStatusResult {
  const baseUrl = options?.baseUrl;
  const fetchImpl = options?.fetchImpl;
  const timeoutMs = options?.timeoutMs;

  const mountedRef = useRef(true);
  const requestIdRef = useRef(0);

  const [state, setState] = useState<HealthState>({
    mode: "checking",
    health: null,
    errorMessage: null,
    isChecking: true,
  });

  const runCheck = useCallback(async () => {
    const reqId = ++requestIdRef.current;
    setState((prev) => ({
      mode: prev.health === null ? "checking" : prev.mode,
      health: prev.health,
      errorMessage: null,
      isChecking: true,
    }));

    try {
      const res = await checkHealth({ baseUrl, fetchImpl, timeoutMs });
      if (!mountedRef.current || reqId !== requestIdRef.current) {
        return;
      }
      const mode = mapHealthResponse(res.health, res.httpStatus);
      setState({
        mode,
        health: res.health,
        errorMessage: null,
        isChecking: false,
      });
    } catch (err) {
      if (!mountedRef.current || reqId !== requestIdRef.current) {
        return;
      }
      const message =
        err instanceof ApiClientError
          ? err.message
          : "Unable to check backend service status.";
      setState({
        mode: "unreachable",
        health: null,
        errorMessage: message,
        isChecking: false,
      });
    }
  }, [baseUrl, fetchImpl, timeoutMs]);

  useEffect(() => {
    mountedRef.current = true;
    void runCheck();
    return () => {
      mountedRef.current = false;
      requestIdRef.current += 1;
    };
  }, [runCheck]);

  const retry = useCallback(() => {
    void runCheck();
  }, [runCheck]);

  return { ...state, retry };
}
