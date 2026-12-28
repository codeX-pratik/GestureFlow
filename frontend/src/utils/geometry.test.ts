import { describe, expect, it } from "vitest";
import { computeRenderedMediaRect, projectNormalizedBox } from "./geometry";

describe("geometry", () => {
  it("computes letterboxed rect for portrait mobile video inside landscape container", () => {
    const rect = computeRenderedMediaRect(1000, 500, 360, 640, "contain");
    expect(rect.height).toBeCloseTo(500, 3);
    expect(rect.width).toBeCloseTo((360 / 640) * 500, 3);
    expect(rect.x).toBeCloseTo((1000 - rect.width) / 2, 3);
    expect(rect.y).toBeCloseTo(0, 3);
  });

  it("mirrors X coordinate cleanly for front-facing camera without negative width", () => {
    const mediaRect = { x: 100, y: 0, width: 400, height: 300 };
    const bbox = { x: 0.1, y: 0.2, width: 0.25, height: 0.5 };

    const normal = projectNormalizedBox(bbox, mediaRect, false);
    expect(normal.x).toBeCloseTo(140, 3);
    expect(normal.width).toBeCloseTo(100, 3);

    const mirrored = projectNormalizedBox(bbox, mediaRect, true);
    // 1 - (0.1 + 0.25) = 0.65 -> 100 + 0.65 * 400 = 360
    expect(mirrored.x).toBeCloseTo(360, 3);
    expect(mirrored.width).toBeCloseTo(100, 3);
    expect(mirrored.y).toBeCloseTo(60, 3);
    expect(mirrored.height).toBeCloseTo(150, 3);
  });
});
