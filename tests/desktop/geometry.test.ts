import { describe, expect, it } from "vitest";
import {
  contains,
  type DisplayGeometry,
  dipRectToImage,
  displayAt,
  fitWithin,
  imagePointToDip,
  imageRectToDip,
  intersect,
  physicalSize,
} from "../../src/desktop/geometry";

/**
 * The layouts here are this machine's, not invented ones.
 *
 * The panel display reports 1536x864 DIP at 125% scaling for a 1920x1080 panel, and the
 * second display sits to the *left* of it, so its origin is negative -- the two facts that
 * break naive coordinate maths, and the reason this module exists at all.
 */
const PANEL: DisplayGeometry = {
  bounds: { x: 0, y: 0, width: 1536, height: 864 },
  scaleFactor: 1.25,
};

const LEFT_OF_IT: DisplayGeometry = {
  bounds: { x: -1366, y: 0, width: 1366, height: 768 },
  scaleFactor: 1,
};

/** A full-display capture of PANEL, downscaled to the per-turn 1280px budget. */
const PANEL_CAPTURE = { width: 1280, height: 720 };

describe("physicalSize", () => {
  it("multiplies DIP bounds by the scale factor", () => {
    expect(physicalSize(PANEL)).toEqual({ width: 1920, height: 1080 });
  });

  it("leaves an unscaled display alone", () => {
    expect(physicalSize(LEFT_OF_IT)).toEqual({ width: 1366, height: 768 });
  });

  it("rounds a scale factor that does not divide evenly", () => {
    const odd = { bounds: { x: 0, y: 0, width: 1367, height: 769 }, scaleFactor: 1.5 };
    expect(physicalSize(odd)).toEqual({ width: 2051, height: 1154 });
  });

  it("refuses a display with no area", () => {
    expect(() => physicalSize({ bounds: { x: 0, y: 0, width: 0, height: 864 }, scaleFactor: 1 })).toThrow(
      RangeError,
    );
  });

  it("refuses a scale factor that is not a positive number", () => {
    expect(() => physicalSize({ ...PANEL, scaleFactor: 0 })).toThrow(RangeError);
    expect(() => physicalSize({ ...PANEL, scaleFactor: Number.NaN })).toThrow(RangeError);
  });
});

describe("fitWithin", () => {
  it("caps the long edge and keeps the aspect ratio", () => {
    expect(fitWithin({ width: 1920, height: 1080 }, 1280)).toEqual({ width: 1280, height: 720 });
  });

  it("caps the long edge of a portrait image too", () => {
    expect(fitWithin({ width: 1080, height: 1920 }, 1280)).toEqual({ width: 720, height: 1280 });
  });

  it("never upscales", () => {
    expect(fitWithin({ width: 800, height: 600 }, 1280)).toEqual({ width: 800, height: 600 });
  });

  it("keeps the short edge at a pixel rather than rounding it away", () => {
    // A single-row strip is a strange capture, but a zero-height one cannot be encoded.
    expect(fitWithin({ width: 4000, height: 3 }, 1280)).toEqual({ width: 1280, height: 1 });
  });

  it("refuses an image with no area", () => {
    expect(() => fitWithin({ width: 1920, height: 0 }, 1280)).toThrow(RangeError);
  });
});

describe("dipRectToImage", () => {
  it("maps a whole display onto a whole capture", () => {
    expect(dipRectToImage(PANEL.bounds, PANEL, PANEL_CAPTURE)).toEqual({
      x: 0,
      y: 0,
      width: 1280,
      height: 720,
    });
  });

  it("puts the origin of a negatively positioned display at the top left of its capture", () => {
    const capture = { width: 1366, height: 768 };
    const window = { x: -1366, y: 0, width: 683, height: 384 };
    expect(dipRectToImage(window, LEFT_OF_IT, capture)).toEqual({
      x: 0,
      y: 0,
      width: 683,
      height: 384,
    });
  });

  it("maps a window in the middle of the scaled display", () => {
    // 768,432 DIP is the centre of PANEL; at 1280/1536 that is 640,360 in the capture.
    const window = { x: 768, y: 432, width: 384, height: 216 };
    expect(dipRectToImage(window, PANEL, PANEL_CAPTURE)).toEqual({
      x: 640,
      y: 360,
      width: 320,
      height: 180,
    });
  });

  it("rounds outward, so a redaction zone never leaks a row of pixels", () => {
    // 10.2 DIP scales to 8.5px. An inward round would leave half a pixel of the zone
    // visible, which for a privacy zone is the whole point missed.
    const zone = { x: 10.2, y: 10.2, width: 5.1, height: 5.1 };
    const mapped = dipRectToImage(zone, PANEL, PANEL_CAPTURE);
    expect(mapped).not.toBeNull();
    expect(mapped?.x).toBe(8);
    expect(mapped?.y).toBe(8);
    // Far edge 15.3 DIP -> 12.75px -> 13, so the zone spans x 8..13.
    expect(mapped?.x ?? 0).toBeLessThanOrEqual(8);
    expect((mapped?.x ?? 0) + (mapped?.width ?? 0)).toBeGreaterThanOrEqual(13);
  });

  it("clips a window that hangs off the edge of the display", () => {
    const window = { x: 1436, y: 764, width: 400, height: 400 };
    expect(dipRectToImage(window, PANEL, PANEL_CAPTURE)).toEqual({
      x: 1196,
      y: 636,
      width: 84,
      height: 84,
    });
  });

  it("returns null for a window that is not on this display at all", () => {
    const elsewhere = { x: -1366, y: 0, width: 683, height: 384 };
    expect(dipRectToImage(elsewhere, PANEL, PANEL_CAPTURE)).toBeNull();
  });

  it("returns null for a window that only touches the edge", () => {
    // Sharing a boundary is not overlapping: nothing of it is in the capture.
    const touching = { x: 1536, y: 0, width: 100, height: 100 };
    expect(dipRectToImage(touching, PANEL, PANEL_CAPTURE)).toBeNull();
  });

  it("refuses a capture with no area", () => {
    expect(() => dipRectToImage(PANEL.bounds, PANEL, { width: 0, height: 720 })).toThrow(RangeError);
  });
});

describe("imagePointToDip", () => {
  it("maps the centre of a capture to the centre of its display", () => {
    expect(imagePointToDip({ x: 640, y: 360 }, PANEL, PANEL_CAPTURE)).toEqual({ x: 768, y: 432 });
  });

  it("keeps a negative display origin negative", () => {
    const capture = { width: 683, height: 384 };
    expect(imagePointToDip({ x: 0, y: 0 }, LEFT_OF_IT, capture)).toEqual({ x: -1366, y: 0 });
    expect(imagePointToDip({ x: 683, y: 384 }, LEFT_OF_IT, capture)).toEqual({ x: 0, y: 768 });
  });

  it("does not round, because a point between pixels is still a point", () => {
    const { x } = imagePointToDip({ x: 1, y: 0 }, PANEL, PANEL_CAPTURE);
    expect(x).toBeCloseTo(1.2, 10);
  });
});

describe("round trip", () => {
  /**
   * One image pixel is 1.2 DIP on this display, and the outward rounding spends up to one
   * of them per edge. A round trip is therefore never exact, and the guarantee worth
   * testing is not closeness but direction: the rectangle that comes back *covers* the one
   * that went in.
   */
  const SLACK_DIP = 2;

  const windows = [
    { x: 0, y: 0, width: 1536, height: 864 },
    { x: 100, y: 50, width: 800, height: 600 },
    { x: 1200, y: 700, width: 300, height: 150 },
  ];

  it("returns a window that still covers where it started", () => {
    for (const window of windows) {
      const inImage = dipRectToImage(window, PANEL, PANEL_CAPTURE);
      expect(inImage).not.toBeNull();
      const back = imageRectToDip(inImage as NonNullable<typeof inImage>, PANEL, PANEL_CAPTURE);

      expect(back.x).toBeLessThanOrEqual(window.x);
      expect(back.y).toBeLessThanOrEqual(window.y);
      expect(back.x + back.width).toBeGreaterThanOrEqual(window.x + window.width);
      expect(back.y + back.height).toBeGreaterThanOrEqual(window.y + window.height);

      expect(window.x - back.x).toBeLessThanOrEqual(SLACK_DIP);
      expect(window.y - back.y).toBeLessThanOrEqual(SLACK_DIP);
      expect(back.width - window.width).toBeLessThanOrEqual(SLACK_DIP);
      expect(back.height - window.height).toBeLessThanOrEqual(SLACK_DIP);
    }
  });

  it("survives a display whose origin is negative", () => {
    const capture = { width: 1024, height: 576 };
    const window = { x: -1000, y: 100, width: 500, height: 300 };
    const inImage = dipRectToImage(window, LEFT_OF_IT, capture);
    expect(inImage).not.toBeNull();
    const back = imageRectToDip(inImage as NonNullable<typeof inImage>, LEFT_OF_IT, capture);

    expect(back.x).toBeLessThanOrEqual(window.x);
    expect(window.x - back.x).toBeLessThanOrEqual(SLACK_DIP);
    expect(back.y).toBeLessThanOrEqual(window.y);
    expect(window.y - back.y).toBeLessThanOrEqual(SLACK_DIP);
  });
});

describe("contains", () => {
  const rect = { x: 0, y: 0, width: 1536, height: 864 };

  it("includes the top left corner", () => {
    expect(contains(rect, { x: 0, y: 0 })).toBe(true);
  });

  it("excludes the far edge, which belongs to the next display", () => {
    expect(contains(rect, { x: 1536, y: 0 })).toBe(false);
    expect(contains(rect, { x: 0, y: 864 })).toBe(false);
  });

  it("excludes a point before the origin", () => {
    expect(contains(rect, { x: -1, y: 10 })).toBe(false);
  });
});

describe("displayAt", () => {
  const displays = [PANEL, LEFT_OF_IT];

  it("finds the display a cursor is on", () => {
    expect(displayAt({ x: 700, y: 400 }, displays)).toBe(PANEL);
  });

  it("finds a display sitting at negative coordinates", () => {
    expect(displayAt({ x: -700, y: 400 }, displays)).toBe(LEFT_OF_IT);
  });

  it("returns null for a point on no display", () => {
    // Below the second display's 768px height but inside the first's 864 -- the gap that
    // exists whenever two displays of different heights are aligned at the top.
    expect(displayAt({ x: -700, y: 800 }, displays)).toBeNull();
  });

  it("returns null when there are no displays", () => {
    expect(displayAt({ x: 0, y: 0 }, [])).toBeNull();
  });
});

describe("intersect", () => {
  it("returns the overlapping part", () => {
    const a = { x: 0, y: 0, width: 100, height: 100 };
    const b = { x: 50, y: 50, width: 100, height: 100 };
    expect(intersect(a, b)).toEqual({ x: 50, y: 50, width: 50, height: 50 });
  });

  it("returns null when two rectangles only share an edge", () => {
    const a = { x: 0, y: 0, width: 100, height: 100 };
    const b = { x: 100, y: 0, width: 100, height: 100 };
    expect(intersect(a, b)).toBeNull();
  });

  it("returns the inner rectangle when one contains the other", () => {
    const outer = { x: 0, y: 0, width: 100, height: 100 };
    const inner = { x: 10, y: 10, width: 10, height: 10 };
    expect(intersect(outer, inner)).toEqual(inner);
  });
});
