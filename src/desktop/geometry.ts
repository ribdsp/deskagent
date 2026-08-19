/**
 * Every conversion between the three coordinate spaces this app has to live in.
 *
 * There are three, and mixing them up is silent:
 *
 * - **DIP** ("logical"), the space Electron's `screen` module, `BrowserWindow.setBounds`
 *   and the PowerShell window probe all speak. Origins are regularly negative, because a
 *   display placed to the left of the primary one starts at a negative x.
 * - **Physical pixels**, what the display actually has. On this machine the panel reports
 *   1536x864 DIP for 1920x1080 physical, because Windows is at 125%.
 * - **Image pixels**, what a capture measures. Not the same as physical: captures are
 *   downscaled to keep a turn's token cost survivable, so the only trustworthy scale is
 *   the ratio between the image that arrived and the display it came from.
 *
 * A mistake here does not throw. It draws a circle a hundred pixels away from the button
 * it was meant to be pointing at, or redacts the wrong part of a screenshot -- so this
 * module is pure, imports nothing, and is tested against the real layouts of this machine.
 */

export interface Point {
  readonly x: number;
  readonly y: number;
}

export interface Size {
  readonly width: number;
  readonly height: number;
}

/**
 * Structurally the same rectangle Electron passes around, and the same one
 * `window_infrastructure/dock_right` uses. Declared again rather than imported so the
 * desktop maths carries no dependency on where the panel happens to sit.
 */
export interface Rectangle extends Point, Size {}

/** As much of an Electron `Display` as any of this needs. */
export interface DisplayGeometry {
  /** In DIP, in the global desktop space, so `x` and `y` may be negative. */
  readonly bounds: Rectangle;
  /** 1.25 at 125%, and never zero. */
  readonly scaleFactor: number;
}

function requireArea(size: Size, what: string): void {
  if (
    !Number.isFinite(size.width) ||
    !Number.isFinite(size.height) ||
    size.width <= 0 ||
    size.height <= 0
  ) {
    throw new RangeError(`${what} needs a positive size, got ${size.width}x${size.height}.`);
  }
}

function requireScale(scaleFactor: number): void {
  if (!Number.isFinite(scaleFactor) || scaleFactor <= 0) {
    throw new RangeError(`A display's scale factor must be a positive number, got ${scaleFactor}.`);
  }
}

/**
 * What a full-resolution capture of this display would measure.
 *
 * Useful for the capture budget -- deciding how far something has to be downscaled --
 * rather than for placing anything, since per-monitor DPI means physical pixels do not
 * form one continuous desktop space the way DIPs do.
 */
export function physicalSize(display: DisplayGeometry): Size {
  requireArea(display.bounds, "A display");
  requireScale(display.scaleFactor);
  return {
    width: Math.round(display.bounds.width * display.scaleFactor),
    height: Math.round(display.bounds.height * display.scaleFactor),
  };
}

/**
 * The size to downscale a capture to, with the long edge capped.
 *
 * Never upscales: a small window sent at its own size costs fewer tokens than the same
 * window blown up, and blowing it up invents detail the model may then describe.
 */
export function fitWithin(size: Size, maxEdge: number): Size {
  requireArea(size, "An image");
  if (!Number.isFinite(maxEdge) || maxEdge <= 0) {
    throw new RangeError(`A capture's longest edge must be a positive number, got ${maxEdge}.`);
  }

  const longest = Math.max(size.width, size.height);
  if (longest <= maxEdge) return { width: size.width, height: size.height };

  return {
    width: Math.max(1, Math.round((size.width * maxEdge) / longest)),
    // A rounded-away edge cannot be encoded, so the thinnest result is a pixel.
    height: Math.max(1, Math.round((size.height * maxEdge) / longest)),
  };
}

/**
 * Scaling is done as `value * imageEdge / dipEdge`, multiply before divide, every time.
 *
 * `value * (imageEdge / dipEdge)` is not the same thing: 1280/1536 is not exactly 5/6 in
 * binary, so 1152 of them comes to 960.0000000000001, and a `Math.ceil` of that lands a
 * pixel past the edge of the image. Keeping the division last makes the exact cases exact.
 */
function scaleAcross(value: number, from: number, to: number): number {
  return (value * to) / from;
}

export function intersect(a: Rectangle, b: Rectangle): Rectangle | null {
  const left = Math.max(a.x, b.x);
  const top = Math.max(a.y, b.y);
  const right = Math.min(a.x + a.width, b.x + b.width);
  const bottom = Math.min(a.y + a.height, b.y + b.height);
  // Sharing an edge is not overlapping: there is no pixel in both.
  if (right <= left || bottom <= top) return null;
  return { x: left, y: top, width: right - left, height: bottom - top };
}

/** Whether a point is inside, with the far edges belonging to the neighbouring display. */
export function contains(rect: Rectangle, point: Point): boolean {
  return (
    point.x >= rect.x &&
    point.x < rect.x + rect.width &&
    point.y >= rect.y &&
    point.y < rect.y + rect.height
  );
}

/** Which display a DIP point falls on, or null for the gaps between mismatched displays. */
export function displayAt(
  point: Point,
  displays: readonly DisplayGeometry[],
): DisplayGeometry | null {
  return displays.find((display) => contains(display.bounds, point)) ?? null;
}

/**
 * A rectangle in global DIP space, expressed in the pixels of a capture of one display.
 *
 * Null when the rectangle is not on that display at all -- a window on the other monitor,
 * or a privacy zone belonging to a display that is not the one being captured. That is an
 * ordinary answer, not a failure: the caller has nothing to redact or highlight.
 *
 * Edges round *outward*. A redaction zone that rounds inward leaves a row of the thing it
 * was hiding on screen, and a highlight that rounds inward clips the edge of the button
 * it is pointing at. Growing by a pixel costs nothing in either direction.
 */
export function dipRectToImage(
  rect: Rectangle,
  display: DisplayGeometry,
  image: Size,
): Rectangle | null {
  requireArea(display.bounds, "A display");
  requireArea(image, "A capture");

  const local: Rectangle = {
    x: rect.x - display.bounds.x,
    y: rect.y - display.bounds.y,
    width: rect.width,
    height: rect.height,
  };

  const left = Math.floor(scaleAcross(local.x, display.bounds.width, image.width));
  const top = Math.floor(scaleAcross(local.y, display.bounds.height, image.height));
  const right = Math.ceil(
    scaleAcross(local.x + local.width, display.bounds.width, image.width),
  );
  const bottom = Math.ceil(
    scaleAcross(local.y + local.height, display.bounds.height, image.height),
  );

  return intersect(
    { x: left, y: top, width: right - left, height: bottom - top },
    { x: 0, y: 0, width: image.width, height: image.height },
  );
}

/**
 * A point in a capture, back in global DIP space -- where the model says to look, turned
 * into somewhere the overlay can actually be put.
 *
 * Deliberately unrounded. A pixel of a downscaled capture is 1.2 DIP wide here, so the
 * centre of a button is regularly between DIPs, and rounding is the caller's business at
 * the moment it has to name a whole pixel.
 */
export function imagePointToDip(point: Point, display: DisplayGeometry, image: Size): Point {
  requireArea(display.bounds, "A display");
  requireArea(image, "A capture");
  return {
    x: display.bounds.x + scaleAcross(point.x, image.width, display.bounds.width),
    y: display.bounds.y + scaleAcross(point.y, image.height, display.bounds.height),
  };
}

/** The same, for a region: what the model boxed, in the space the overlay draws in. */
export function imageRectToDip(rect: Rectangle, display: DisplayGeometry, image: Size): Rectangle {
  const origin = imagePointToDip(rect, display, image);
  return {
    x: origin.x,
    y: origin.y,
    width: scaleAcross(rect.width, image.width, display.bounds.width),
    height: scaleAcross(rect.height, image.height, display.bounds.height),
  };
}
