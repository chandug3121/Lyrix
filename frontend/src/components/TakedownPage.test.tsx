import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { NETWORK_ERROR } from "../api/client";
import { jsonResponse, mockFetch } from "../test/fixtures";
import { TakedownPage } from "./TakedownPage";

const LINK = "https://lyrix.example/?song=s1&parody=p1";

describe("TakedownPage", () => {
  it("offers an email with the parody's link filled in", async () => {
    const fetch = mockFetch(jsonResponse({ contact_email: "help+lyrix@lyrix.example", retention_hours: 24 }));
    render(<TakedownPage parodyLink={LINK} onClose={() => {}} />);

    const mail = new URL((await screen.findByRole("link", { name: "Email a takedown request" })).getAttribute("href")!);
    expect(mail.protocol).toBe("mailto:");
    expect(decodeURIComponent(mail.pathname)).toBe("help+lyrix@lyrix.example");
    expect(mail.searchParams.get("subject")).toBe("LyriX takedown request");
    expect(mail.searchParams.get("body")).toContain(LINK);
    expect(screen.getByText("help+lyrix@lyrix.example")).toBeInTheDocument();
    expect(screen.getByText(/about 24 hours after/)).toBeInTheDocument();
    expect(fetch.mock.calls[0]![0]).toBe("/api/site");
  });

  it("says so when the server has no address", async () => {
    mockFetch(jsonResponse({ contact_email: null, retention_hours: 1 }));
    render(<TakedownPage parodyLink={null} onClose={() => {}} />);
    expect(await screen.findByText(/has no contact address yet/)).toBeInTheDocument();
    expect(screen.getByText(/about 1 hour after/)).toBeInTheDocument();
    expect(screen.queryByRole("link")).not.toBeInTheDocument();
  });

  it("shows an error when the server can't be reached, and closes", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    mockFetch(new TypeError("Failed to fetch"));
    const onClose = vi.fn();
    render(<TakedownPage parodyLink={null} onClose={onClose} />);
    expect(await screen.findByRole("alert")).toHaveTextContent(NETWORK_ERROR);
    await userEvent.click(screen.getByRole("button", { name: "Back to LyriX" }));
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});
