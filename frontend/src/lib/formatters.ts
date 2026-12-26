/**
 * Pure display-label formatters for Phase 9.4 explainable results.
 * Never frames Low risk as "Safe"/"Genuine" or OOD as fraud.
 */

import type {
  AuthenticityDetailStatus,
  CompanyVerificationStatus,
  DomainProvenanceCategory,
  DomainProvenanceSource,
  MLStatus,
  ModelAgreement,
  PatternStatus,
  RiskLevel,
  SignalFamily,
  SignalSeverity,
  URLItemStatus,
  URLOverallStatus,
} from "../types/api";

export const RISK_LEVEL_META: Record<
  RiskLevel,
  { label: string; symbol: string; badgeClass: string; meterClass: string }
> = {
  Low: {
    label: "Low Risk",
    symbol: "○",
    // Neutral slate/sky styling — intentionally avoids misleading celebratory green "Safe".
    badgeClass: "border-sky-300 bg-sky-50 text-sky-900",
    meterClass: "bg-sky-600",
  },
  Medium: {
    label: "Medium Risk",
    symbol: "▲",
    badgeClass: "border-amber-300 bg-amber-50 text-amber-950",
    meterClass: "bg-amber-600",
  },
  High: {
    label: "High Risk",
    symbol: "■",
    badgeClass: "border-rose-300 bg-rose-50 text-rose-950",
    meterClass: "bg-rose-700",
  },
};

export const SIGNAL_FAMILY_LABELS: Record<SignalFamily, string> = {
  credential_theft: "Credential Request",
  upfront_payment: "Upfront Payment",
  unrealistic_offer: "Unrealistic Offer",
  pressure_tactics: "Pressure Tactics",
  off_platform_contact: "Off-Platform Contact",
  url_structure: "URL Structure",
  company_identity: "Company Identity",
};

export const SIGNAL_SEVERITY_META: Record<
  SignalSeverity,
  { label: string; symbol: string; className: string }
> = {
  low: {
    label: "Low",
    symbol: "○",
    className: "border-slate-300 bg-slate-100 text-slate-800",
  },
  medium: {
    label: "Medium",
    symbol: "▲",
    className: "border-amber-300 bg-amber-50 text-amber-950",
  },
  high: {
    label: "High",
    symbol: "◆",
    className: "border-orange-300 bg-orange-50 text-orange-950",
  },
  critical: {
    label: "Critical",
    symbol: "■",
    className: "border-rose-300 bg-rose-50 text-rose-950",
  },
};

export const URL_OVERALL_STATUS_META: Record<
  URLOverallStatus,
  { label: string; className: string }
> = {
  none_found: {
    label: "No URLs found",
    className: "border-slate-300 bg-slate-100 text-slate-800",
  },
  no_suspicious_indicators: {
    label: "No structural warnings",
    className: "border-sky-300 bg-sky-50 text-sky-900",
  },
  heuristic_warning: {
    label: "Heuristic warning",
    className: "border-amber-300 bg-amber-50 text-amber-950",
  },
};

export const URL_ITEM_STATUS_LABELS: Record<URLItemStatus, string> = {
  no_suspicious_indicators: "No structural warnings",
  heuristic_warning: "Heuristic warning",
  unverified_external_link: "Unverified external link",
};

export const COMPANY_STATUS_META: Record<
  CompanyVerificationStatus,
  { label: string; symbol: string; className: string; summaryNote: string }
> = {
  verified_domain_match: {
    label: "Verified domain match",
    symbol: "✓",
    className: "border-sky-300 bg-sky-50 text-sky-900",
    summaryNote:
      "Matched against an operator-configured reference domain. A domain match alone does NOT prove an offer is genuine (senders or accounts can still be spoofed or compromised).",
  },
  plausible_domain_match: {
    label: "Plausible domain match",
    symbol: "○",
    className: "border-slate-300 bg-slate-100 text-slate-800",
    summaryNote:
      "Lexical similarity only — no trusted operator reference verified this domain. Never treat this as proof of legitimacy.",
  },
  mismatched: {
    label: "Domain mismatch",
    symbol: "■",
    className: "border-rose-300 bg-rose-50 text-rose-950",
    summaryNote:
      "Observed domain does not match the claimed company or trusted reference. Verify through official company channels.",
  },
  free_email_for_company: {
    label: "Free email provider used",
    symbol: "▲",
    className: "border-amber-300 bg-amber-50 text-amber-950",
    summaryNote:
      "A consumer/free email domain was observed for a claimed company. Some legitimate recruiters use free email; treat this as unverified, not proof of fraud.",
  },
  unknown: {
    label: "Unknown / unverified",
    symbol: "?",
    className: "border-slate-300 bg-slate-100 text-slate-800",
    summaryNote:
      "Insufficient domain or company evidence to verify identity offline.",
  },
};

export const AUTHENTICITY_STATUS_META: Record<
  AuthenticityDetailStatus,
  {
    label: string;
    symbol: string;
    className: string;
    shortNote: string;
    trustedLabel: string;
  }
> = {
  verified_trusted_reference: {
    label: "Verified trusted reference",
    symbol: "✓",
    className: "border-sky-300 bg-sky-50 text-sky-900",
    shortNote:
      "Matched an operator-configured trusted reference domain offline. This does not prove sender ownership, SPF/DKIM validity, or that the individual offer is genuine.",
    trustedLabel: "Checked against operator trusted reference",
  },
  trusted_reference_conflict: {
    label: "Trusted reference conflict",
    symbol: "■",
    className: "border-rose-300 bg-rose-50 text-rose-950",
    shortNote:
      "Observed corporate domain conflicts with the operator-configured trusted reference list. Treat this conflict seriously even when behavioral fraud risk is Low.",
    trustedLabel: "Conflicts with operator trusted reference",
  },
  possible_lexical_match: {
    label: "Possible lexical match",
    symbol: "○",
    className: "border-slate-300 bg-slate-100 text-slate-800",
    shortNote:
      "Domain spelling resembles the claimed company name, but it was NOT verified against a trusted reference. A similar name does not prove the sender works for that company.",
    trustedLabel: "No trusted reference — lexical similarity only",
  },
  unverified_lexical_mismatch: {
    label: "Unverified lexical mismatch",
    symbol: "▲",
    className: "border-amber-300 bg-amber-50 text-amber-950",
    shortNote:
      "Corporate domain looks unrelated to the claimed company name and no trusted reference confirmed it. Third-party recruiters or subsidiaries are possible; verify independently.",
    trustedLabel: "No trusted reference available",
  },
  free_email_provider: {
    label: "Free email provider",
    symbol: "▲",
    className: "border-amber-300 bg-amber-50 text-amber-950",
    shortNote:
      "Only a consumer/free email provider was observed for a claimed company. Free email alone is unverified — not proof of fraud.",
    trustedLabel: "Consumer email cannot prove corporate identity",
  },
  insufficient_information: {
    label: "Insufficient information",
    symbol: "?",
    className: "border-slate-300 bg-slate-100 text-slate-800",
    shortNote:
      "Not enough valid domain or comparable company-name information was available to assess authenticity offline.",
    trustedLabel: "Cannot verify offline",
  },
  not_checked: {
    label: "Not checked",
    symbol: "◌",
    className: "border-slate-300 bg-slate-100 text-slate-800",
    shortNote:
      "No claimed company name was provided, or the company check could not run. Missing verification is never proof of legitimacy or fraud.",
    trustedLabel: "Not checked",
  },
};

export const DOMAIN_PROVENANCE_SOURCE_LABELS: Record<DomainProvenanceSource, string> = {
  sender_email: "Sender email",
  application_url: "Application URL",
  message_body: "Message body",
};

export const DOMAIN_PROVENANCE_CATEGORY_META: Record<
  DomainProvenanceCategory,
  { label: string; className: string }
> = {
  trusted_match: {
    label: "Trusted match",
    className: "border-sky-300 bg-sky-50 text-sky-900",
  },
  conflict_trusted_reference: {
    label: "Trusted conflict",
    className: "border-rose-300 bg-rose-50 text-rose-950",
  },
  possible_lexical_match: {
    label: "Unverified lexical match",
    className: "border-slate-300 bg-slate-100 text-slate-800",
  },
  unverified_mismatch: {
    label: "Unverified mismatch",
    className: "border-amber-300 bg-amber-50 text-amber-950",
  },
  free_email: {
    label: "Free email provider",
    className: "border-amber-300 bg-amber-50 text-amber-950",
  },
  third_party_external: {
    label: "External third party",
    className: "border-slate-300 bg-slate-50 text-slate-700",
  },
  unassessed: {
    label: "Unknown / unassessed",
    className: "border-slate-300 bg-slate-100 text-slate-700",
  },
};

export const PATTERN_STATUS_META: Record<
  PatternStatus,
  { label: string; symbol: string; className: string }
> = {
  in_distribution: {
    label: "Familiar text pattern",
    symbol: "○",
    className: "border-slate-300 bg-slate-100 text-slate-800",
  },
  borderline_unfamiliar: {
    label: "Partially unfamiliar text",
    symbol: "◔",
    className: "border-indigo-300 bg-indigo-50 text-indigo-900",
  },
  out_of_distribution: {
    label: "Unfamiliar text (Out-of-distribution)",
    symbol: "◑",
    className: "border-indigo-300 bg-indigo-50 text-indigo-900",
  },
  insufficient_text: {
    label: "Insufficient text",
    symbol: "◌",
    className: "border-slate-300 bg-slate-100 text-slate-800",
  },
};

export const ML_STATUS_LABELS: Record<MLStatus, string> = {
  ok: "Both models available",
  partial: "Partial model availability",
  unavailable: "ML models unavailable",
  skipped_empty: "Skipped (empty message)",
};

export const MODEL_AGREEMENT_LABELS: Record<ModelAgreement, string> = {
  both_clear: "Both models below default threshold",
  split_opinion: "Models disagree (split opinion)",
  both_flagged: "Both models above default threshold",
};

export function formatRatioPercent(ratio: number): string {
  return `${(ratio * 100).toFixed(1)}%`;
}
