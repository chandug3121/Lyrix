import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { makeParody } from "../test/fixtures";
import { RenderProgress } from "./RenderProgress";

const steps = () =>
  within(screen.getByRole("list", { name: "Parody steps" })).getAllByRole("listitem").map((li) => li.dataset.state);

describe("RenderProgress", () => {
  it("shows the queue and a time estimate while waiting", () => {
    render(<RenderProgress parody={makeParody({ queue_position: 1, eta_seconds: 180 })} onEditLyrics={() => {}} />);
    expect(screen.getByRole("heading")).toHaveTextContent("Waiting in line: 1 job ahead of yours.");
    expect(screen.getByText("Ready in about 3 min.")).toBeInTheDocument();
    expect(steps()).toEqual(["pending", "pending", "pending", "pending"]);
  });

  it("shows the current step and progress while running", () => {
    const parody = makeParody({ status: "running", stage: "convert", progress: 61.4, eta_seconds: 40 });
    render(<RenderProgress parody={parody} warning="We couldn't reach LyriX." onEditLyrics={() => {}} />);
    expect(screen.getByRole("heading")).toHaveTextContent("Making your parody...");
    expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "61");
    expect(steps()).toEqual(["done", "done", "active", "pending"]);
    expect(screen.getByText(/original singer's voice/)).toHaveTextContent("(in progress)");
    expect(screen.getByRole("status")).toHaveTextContent("We'll keep trying.");
  });

  it("shows a failure and offers to change the lyrics", async () => {
    const onEditLyrics = vi.fn();
    const parody = makeParody({ status: "failed", stage: "align", error: "A timestamp is later than the end of the song." });
    render(<RenderProgress parody={parody} warning="ignored" onEditLyrics={onEditLyrics} />);
    expect(screen.getByRole("heading")).toHaveTextContent("We couldn't make this parody.");
    expect(screen.getByRole("alert")).toHaveTextContent("A timestamp is later");
    expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
    expect(screen.queryByText(/Ready in/)).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Change lyrics and try again" }));
    expect(onEditLyrics).toHaveBeenCalled();
  });

  it("says it is sending before the first answer", () => {
    render(<RenderProgress parody={null} onEditLyrics={() => {}} />);
    expect(screen.getByRole("heading")).toHaveTextContent("Sending your lyrics...");
  });
});
