import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { doneParody } from "../test/fixtures";
import { ParodyResult } from "./ParodyResult";

describe("ParodyResult", () => {
  it("plays and downloads the finished MP3", () => {
    render(<ParodyResult parody={doneParody()} title="Naatu Song" onEditLyrics={() => {}} onStartOver={() => {}} />);
    expect(screen.getByRole("heading")).toHaveTextContent("Naatu Song");
    expect(screen.getByText("Made in 1:35.")).toBeInTheDocument();
    expect(screen.getByLabelText("Parody preview")).toHaveAttribute("src", "/api/parodies/p1/download");
    const link = screen.getByRole("link", { name: "Download MP3" });
    expect(link).toHaveAttribute("href", "/api/parodies/p1/download");
    expect(link).toHaveAttribute("download");
    expect(screen.getByText("AI parody")).toBeInTheDocument();
    expect(screen.getByText(/This is an AI parody/)).toBeInTheDocument();
  });

  it("goes back to the lyrics or to a new song", async () => {
    const onEditLyrics = vi.fn();
    const onStartOver = vi.fn();
    render(<ParodyResult parody={doneParody({ timings: {} })} title={null} onEditLyrics={onEditLyrics} onStartOver={onStartOver} />);
    expect(screen.getByRole("heading")).toHaveTextContent("Your parody");
    expect(screen.queryByText(/Made in/)).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Change the lyrics and make it again" }));
    await userEvent.click(screen.getByRole("button", { name: "Use a different song" }));
    expect(onEditLyrics).toHaveBeenCalledTimes(1);
    expect(onStartOver).toHaveBeenCalledTimes(1);
  });
});
