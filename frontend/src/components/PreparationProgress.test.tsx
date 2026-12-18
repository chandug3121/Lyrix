import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { makeSong } from "../test/fixtures";
import { PreparationProgress, stepStates } from "./PreparationProgress";

const steps = () => within(screen.getByRole("list")).getAllByRole("listitem").map((li) => li.dataset.state);

describe("stepStates", () => {
  it("marks steps before the current stage done", () => {
    expect(stepStates(null)).toEqual(["pending", "pending", "pending"]);
    expect(stepStates(makeSong({ status: "running", stage: "fetch" }))).toEqual(["active", "pending", "pending"]);
    expect(stepStates(makeSong({ status: "running", stage: "analyse" }))).toEqual(["done", "done", "active"]);
    expect(stepStates(makeSong({ status: "running", stage: null }))).toEqual(["active", "pending", "pending"]);
    expect(stepStates(makeSong({ status: "done", stage: "analyse" }))).toEqual(["done", "done", "done"]);
    expect(stepStates(makeSong({ status: "failed", stage: "separate" }))).toEqual(["done", "active", "pending"]);
  });
});

describe("PreparationProgress", () => {
  it("shows the queue position while waiting", () => {
    render(<PreparationProgress song={makeSong({ queue_position: 2 })} onStartOver={() => {}} />);
    expect(screen.getByRole("heading")).toHaveTextContent("Waiting in line: 2 songs ahead of yours.");
  });

  it("says starting soon when next in line", () => {
    render(<PreparationProgress song={makeSong({ queue_position: 0 })} onStartOver={() => {}} />);
    expect(screen.getByRole("heading")).toHaveTextContent("Starting soon...");
  });

  it("shows the stage, title and overall progress while running", () => {
    const song = makeSong({ status: "running", stage: "separate", progress: 42.6, title: "Butta Bomma" });
    render(<PreparationProgress song={song} onStartOver={() => {}} />);

    expect(screen.getByRole("heading")).toHaveTextContent("Preparing your song...");
    expect(screen.getByText("Butta Bomma")).toBeInTheDocument();
    expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "43");
    expect(steps()).toEqual(["done", "active", "pending"]);
    expect(screen.getByText(/Separating the voice/)).toHaveTextContent("(in progress)");
  });

  it("shows the server's error when preparation failed", async () => {
    const onStartOver = vi.fn();
    const song = makeSong({ status: "failed", stage: "fetch", error: "That video is longer than 5 minutes." });
    render(<PreparationProgress song={song} onStartOver={onStartOver} />);

    expect(screen.getByRole("heading")).toHaveTextContent("We couldn't prepare this song.");
    expect(screen.getByRole("alert")).toHaveTextContent("That video is longer than 5 minutes.");
    expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Try another song" }));
    expect(onStartOver).toHaveBeenCalled();
  });

  it("shows a temporary warning without hiding progress", () => {
    render(
      <PreparationProgress song={makeSong({ status: "running", stage: "fetch" })} warning="We couldn't reach LyriX." onStartOver={() => {}} />,
    );
    expect(screen.getByRole("status")).toHaveTextContent("We couldn't reach LyriX. We'll keep trying.");
    expect(screen.getByRole("progressbar")).toBeInTheDocument();
  });

  it("handles the moment before the first poll", () => {
    render(<PreparationProgress song={null} onStartOver={() => {}} />);
    expect(screen.getByRole("heading")).toHaveTextContent("Sending your song...");
    expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "0");
  });
});
