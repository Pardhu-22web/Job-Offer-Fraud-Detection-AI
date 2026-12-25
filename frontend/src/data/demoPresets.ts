/**
 * Clearly labelled FICTIONAL sample presets for local demonstration only.
 * All company names, email addresses, and URLs use reserved `.example` domains
 * (RFC 2606) and do not represent real companies or incidents.
 */

import type { AnalyzeFormInput } from "../types/api";

export interface DemoPreset {
  id: "ordinary_offer" | "upfront_fee_suspicious" | "insufficient_info";
  label: string;
  description: string;
  values: Required<{ [K in keyof AnalyzeFormInput]: string }>;
}

export const DEMO_PRESETS: readonly DemoPreset[] = [
  {
    id: "ordinary_offer",
    label: "Fictional: Ordinary-looking offer",
    description: "Fictional sample — standard hiring message with no upfront payment request.",
    values: {
      raw_message:
        "Hello, Northwind Software (Fictional) is hiring a Junior Python Developer for our engineering team. " +
        "The role includes API development, writing automated tests, and collaborating with senior engineers. " +
        "We never charge any registration or training fees. Please review the position details and submit your " +
        "application through our official careers portal before next Friday.",
      claimed_company: "Northwind Software",
      sender_email: "careers@northwind.example",
      application_url: "https://careers.northwind.example/jobs/101",
    },
  },
  {
    id: "upfront_fee_suspicious",
    label: "Fictional: Upfront-fee offer",
    description: "Fictional sample — requests refundable fee, OTP code, and urgent off-platform reply.",
    values: {
      raw_message:
        "Congratulations! You are guaranteed direct selection for a remote internship paying $5,000 per week " +
        "with no interview required. Pay a refundable $50 registration fee immediately via transfer and send " +
        "your 6-digit OTP verification code on WhatsApp within 2 hours to confirm your seat.",
      claimed_company: "Example FastTrack Careers (Fictional)",
      sender_email: "onboarding@fasttrack-alerts.example",
      application_url: "http://pay-confirm.example/register",
    },
  },
  {
    id: "insufficient_info",
    label: "Fictional: Insufficient info",
    description: "Fictional sample — very short message with no company or link metadata.",
    values: {
      raw_message: "Hiring urgently. DM for details.",
      claimed_company: "",
      sender_email: "",
      application_url: "",
    },
  },
] as const;
