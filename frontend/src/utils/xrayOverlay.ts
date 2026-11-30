/**
 * Client-side PNG mask decoding and colour-tinting utilities for X-ray overlays.
 *
 * The backend returns single-channel grayscale PNGs (0 = background, 255 = foreground)
 * encoded as raw base64 strings. This utility converts background pixels to transparent
 * (alpha = 0) and foreground pixels to a distinct RGBA colour so masks can be composited
 * over the original angiography image without occluding it.
 */

export function base64PngToDataUri(base64Png: string): string {
  return `data:image/png;base64,${base64Png}`;
}

export function tintGrayscaleMask(
  base64Png: string,
  rgb: [number, number, number],
  signal?: AbortSignal,
): Promise<string> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("Aborted", "AbortError"));
      return;
    }

    const img = new Image();
    const onAbort = () => {
      img.src = "";
      reject(new DOMException("Aborted", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });

    img.onload = () => {
      signal?.removeEventListener("abort", onAbort);
      const width = img.naturalWidth;
      const height = img.naturalHeight;
      if (!width || !height) {
        reject(new Error("Decoded mask image has zero dimensions."));
        return;
      }

      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        reject(new Error("2D canvas context unavailable for mask rendering."));
        return;
      }

      ctx.drawImage(img, 0, 0);
      const imageData = ctx.getImageData(0, 0, width, height);
      const pixels = imageData.data;
      const [r, g, b] = rgb;

      for (let i = 0; i < pixels.length; i += 4) {
        if (pixels[i] > 127) {
          pixels[i] = r;
          pixels[i + 1] = g;
          pixels[i + 2] = b;
          pixels[i + 3] = 255;
        } else {
          pixels[i + 3] = 0;
        }
      }

      ctx.putImageData(imageData, 0, 0);
      resolve(canvas.toDataURL("image/png"));
    };

    img.onerror = () => {
      signal?.removeEventListener("abort", onAbort);
      reject(new Error("Failed to decode segmentation mask PNG."));
    };

    img.src = base64PngToDataUri(base64Png);
  });
}
