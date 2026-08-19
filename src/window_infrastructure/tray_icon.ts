/**
 * The tray icon, drawn in code.
 *
 * An amber disc -- the orb from v1 -- on transparency. Two sizes so Windows has a
 * real 32px bitmap to use at 125%/150% scaling instead of smearing a 16px one;
 * they are embedded as base64 rather than shipped as files because the Vite main
 * build has no asset pipeline, and a two-shape icon does not justify inventing
 * one. Regenerate with the same disc maths if the accent colour ever changes.
 */

export const TRAY_ICON_16_PNG_BASE64 =
  "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAYAAAAf8/9hAAAAa0lEQVR42mP4sNCKAQ9mg2KcarAJ" +
  "anxYaDX5w0Krex8WWv2H4ntQMQ1CBuQjacKF83EZQIxmDEOQnf2fRKyBbMBkMgyYjGzAPTIMuAcz" +
  "gI0MzTDMRhUDKPYCVQKR4mikOCFRJSlTJTORnJ0B/glnAyCmqzMAAAAASUVORK5CYII=";

export const TRAY_ICON_32_PNG_BASE64 =
  "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAYAAABzenr0AAAA3ElEQVR42s2X3Q2FIAyF7QqMwwLO" +
  "wAzOwDCwFTPwwgTgNSkJIf5cQWgfTkyMcD6hlHYJRi6U6hkMwUiBghkAh4kKRtrf0wUjYzAyoSK+" +
  "s/gNfAlwTKaDkb4wfJLHMdALsOKfpUY5nKMJYOswrrW9BfjS/BbiatnTIK1PANC55//EBNwB6IHm" +
  "WfoKAF4etVb5chVKADXBPEudAdiJAPYMwE0EcDUAVLl9tGKOgwwgJppnCVYA5FtAHoQsjiF5IiJP" +
  "xeSXEYvrmLwgYVGSsShKWZTlLBoTFq0Zm+Z0iHZtM5kYmY+IjgAAAABJRU5ErkJggg==";
