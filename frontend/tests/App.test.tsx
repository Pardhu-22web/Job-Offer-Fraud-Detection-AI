import { render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import App from "../src/App";

function healthOkResponse(): Response {
  return new Response(
    JSON.stringify({
      status: "ok",
      pipeline_ready: true,
      analysis_mode: "operational",
      api_version: "0.1.0",
      startup_status: "ready",
      ml_models_ready: true,
    }),
    { status: 200, headers: { "Content-Type": "application/json" } },
  );
}

describe("App shell", () => {
  it("renders title, disclaimer, and checks backend health on mount", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValue(healthOkResponse());
    render(<App fetchImpl={fetchMock} />);

    expect(
      screen.getByRole("heading", { name: /job offer fraud detection/i }),
    ).toBeInTheDocument();
    expect(screen.getAllByText(/risk assessments, not guarantees/i).length).toBeGreaterThanOrEqual(
      2,
    );
    expect(screen.getByLabelText(/offer message/i)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /skip to main content/i })).toHaveAttribute(
      "href",
      "#main-content",
    );
    expect(screen.getByRole("main")).toHaveAttribute("id", "main-content");
    expect(screen.getByRole("contentinfo")).toBeInTheDocument();
    expect(screen.getByLabelText(/claimed company/i)).toHaveAttribute(
      "aria-describedby",
      "claimed_company_counter",
    );

    await waitFor(() => {
      expect(screen.getByText(/service operational/i)).toBeInTheDocument();
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});
