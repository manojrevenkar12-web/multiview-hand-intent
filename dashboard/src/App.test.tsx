import { fireEvent, render, screen } from "@testing-library/react";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

const data = JSON.parse(readFileSync(resolve(__dirname, "../public/data/results.json"), "utf8"));

afterEach(() => vi.unstubAllGlobals());

const serve = (status: number, body: unknown) =>
  vi.stubGlobal("fetch", vi.fn(async () => ({ ok: status < 400, status, json: async () => body })));

describe("dashboard", () => {
  it("replays the hand and lets the viewer scrub it", async () => {
    serve(200, data);
    render(<App />);
    expect(await screen.findByRole("img", { name: /right hand seen from the wearer's eyes/ })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Pause" }));
    fireEvent.change(screen.getByLabelText("Frame"), { target: { value: "10" } });
    expect(screen.getByText("Play")).toBeTruthy();
  });

  it("shows every design, opens a design's note, and lists the claims", async () => {
    serve(200, data);
    render(<App />);
    const row = await screen.findByRole("button", { name: /One camera, 2D/ });
    fireEvent.click(row);
    expect(await screen.findByText(/a phone or a one-camera device sees/)).toBeTruthy();
    expect(screen.getAllByRole("listitem").length).toBeGreaterThanOrEqual(6);
    expect(screen.getByText(/Claims written before the held-out run/)).toBeTruthy();
  });

  it("says what to run when there are no results, and offers a retry on errors", async () => {
    serve(404, {});
    const { unmount } = render(<App />);
    expect(await screen.findByText("No results yet")).toBeTruthy();
    unmount();
    serve(500, {});
    render(<App />);
    expect(await screen.findByRole("alert")).toBeTruthy();
  });
});
