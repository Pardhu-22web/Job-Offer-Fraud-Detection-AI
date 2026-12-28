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

  it("uses full-viewport fluid gutters without outer max-w-4xl container caps", () => {
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValue(healthOkResponse());
    const { container } = render(<App fetchImpl={fetchMock} />);

    const headerInner = container.querySelector("header > div");
    const main = screen.getByRole("main");
    const footerInner = container.querySelector("footer > div");

    for (const el of [headerInner, main, footerInner]) {
      expect(el).not.toBeNull();
      expect(el?.className).toContain("w-full");
      expect(el?.className).toContain("lg:px-8");
      expect(el?.className).toContain("xl:px-10");
      expect(el?.className).not.toContain("max-w-4xl");
    }

    const companyFieldWrapper = screen.getByLabelText(/claimed company/i).closest("div.grid");
    expect(companyFieldWrapper?.className).toContain("lg:grid-cols-3");
    const urlFieldWrapper = screen.getByLabelText(/application url/i).parentElement;
    expect(urlFieldWrapper?.className).toContain("lg:col-span-1");
  });
});
