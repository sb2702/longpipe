// Main-side measurement of a camera frame's HIDDEN display orientation, for
// engines that don't expose VideoFrame.rotation / flip.
//
// Why: shipping Safari (iOS and macOS, through 26.x) tags camera frames with a
// rotation (and a mirror for the front camera) but keeps the pixels in sensor
// orientation, doesn't expose the tag (VideoFrame.rotation/flip sit behind
// WebKit's off-by-default WebCodecsVideoFrameRotationEnabled, bugs 327664 /
// 328479) and every upload path (importExternalTexture,
// copyExternalImageToTexture, texImage2D, createImageBitmap) ignores it. The
// <video> element, however, displays the track upright, and its
// videoWidth/videoHeight are the upright size.
//
// So: draw the <video> (upright) and the VideoFrame (sensor orientation) into
// two tiny canvases and pick the rotation/flip that maps one onto the other.
// The dimensions decide the axis (transposed → 90/270, else 0/180); pixels
// decide the direction and mirroring. Runs on the first frame, whenever either
// size changes (the phone turned), and once a second otherwise (landscape-left
// ↔ landscape-right is a 180° change with no size change). ~2 × 32×32 draws +
// readbacks per measurement; nothing per frame.
//
// Engines that expose VideoFrame.rotation (Chrome 138+) apply it themselves in
// every GPU upload path, so this is skipped there (no double rotation). When
// Safari ships the attribute, the same check turns this off automatically.

import { IDENTITY_ORIENTATION, orientationUvMatrix, applyUvMatrix, sameOrientation, type Orientation, type Rotation } from '~/model/orientation.ts'

const GRID = 32                 // long side of the comparison grids
const PERIOD_MS = 1000          // re-measure cadence when sizes are unchanged
const KEEP_RATIO = 0.8          // switch only when the best is clearly better
const MIN_STD = 2 / 255         // flatter than this → inconclusive

export function engineExposesRotation(): boolean {
  return typeof VideoFrame !== 'undefined' && 'rotation' in VideoFrame.prototype
}

export interface LumaGrid { w: number; h: number; data: Float32Array }

// Luma, normalised to zero mean / unit std (robust to exposure / colour
// differences between the two draw paths). null if the grid is ~flat.
export function normalizedLuma(rgba: ArrayLike<number>, w: number, h: number): LumaGrid | null {
  const n = w * h, data = new Float32Array(n)
  let mean = 0
  for (let i = 0; i < n; i++) {
    const v = (0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2]) / 255
    data[i] = v; mean += v
  }
  mean /= n
  let varSum = 0
  for (let i = 0; i < n; i++) varSum += (data[i] - mean) ** 2
  const std = Math.sqrt(varSum / n)
  if (std < MIN_STD) return null
  for (let i = 0; i < n; i++) data[i] = (data[i] - mean) / std
  return { w, h, data }
}

export function candidateOrientations(transposed: boolean): Orientation[] {
  const rots: Rotation[] = transposed ? [90, 270] : [0, 180]
  return rots.flatMap(rotation => [{ rotation, flip: false }, { rotation, flip: true }])
}

// Mean |upright − source∘o| over the upright grid (nearest sampling).
export function orientationError(upright: LumaGrid, source: LumaGrid, o: Orientation): number {
  const m = orientationUvMatrix(o)
  let err = 0
  for (let y = 0; y < upright.h; y++) for (let x = 0; x < upright.w; x++) {
    const [su, sv] = applyUvMatrix(m, (x + 0.5) / upright.w, (y + 0.5) / upright.h)
    const sx = Math.min(source.w - 1, Math.max(0, Math.floor(su * source.w)))
    const sy = Math.min(source.h - 1, Math.max(0, Math.floor(sv * source.h)))
    err += Math.abs(upright.data[y * upright.w + x] - source.data[sy * source.w + sx])
  }
  return err / (upright.w * upright.h)
}

// Pick the orientation that maps `source` onto `upright`. Keeps `current` if
// it's a valid candidate and the best isn't clearly better (no flapping on
// near-symmetric scenes, e.g. a centred face and the mirror question).
export function chooseOrientation(
  upright: LumaGrid, source: LumaGrid, transposed: boolean, current: Orientation,
): { orientation: Orientation; errors: Array<{ o: Orientation; err: number }> } {
  const errors = candidateOrientations(transposed).map(o => ({ o, err: orientationError(upright, source, o) }))
  const best = errors.reduce((a, b) => (b.err < a.err ? b : a))
  const cur = errors.find(e => sameOrientation(e.o, current))
  if (cur && !(best.err < cur.err * KEEP_RATIO)) return { orientation: cur.o, errors }
  return { orientation: best.o, errors }
}

const gridSize = (w: number, h: number) => w >= h
  ? { w: GRID, h: Math.max(1, Math.round(GRID * h / w)) }
  : { w: Math.max(1, Math.round(GRID * w / h)), h: GRID }

export interface OrientationProbe {
  // The orientation to apply to `frame` (captured from `video` this tick), or
  // null while it isn't known yet: hold the frame rather than send it with a
  // guess (see HOLD_MS).
  measure(frame: VideoFrame): Orientation | null
}

// A new camera (start, or every setInputStream()) used to begin at "no
// rotation": its first frames went out sideways, the renderer rebuilt for
// landscape, then again for portrait a moment later (issue #4). Now frames
// are held until the first measurement, for at most HOLD_MS (far below the
// stall detector's 3 s); after that the current guess is used.
const HOLD_MS = 1000
// Once measured, switching to a DIFFERENT orientation needs a second
// measurement CONFIRM_MS later that agrees: one odd reading while a camera
// (re)starts can't flip the output.
const CONFIRM_MS = 250
// A failed measurement (a frame invalidated mid-restart, a canvas error) no
// longer disables the probe for good: retry after RETRY_MS, give up after
// MAX_ERRORS failures in a row.
const RETRY_MS = 2000
const MAX_ERRORS = 5

export interface OrientationProbeOptions {
  now?: () => number   // injectable clock (tests)
}

export function createOrientationProbe(
  video: HTMLVideoElement,
  log?: (...a: unknown[]) => void,
  opts: OrientationProbeOptions = {},
): OrientationProbe {
  const clock = opts.now ?? (() => performance.now())
  const createdAt = clock()
  let current: Orientation = IDENTITY_ORIENTATION
  let measured = false
  let pending: Orientation | null = null
  let lastAt = -Infinity
  let lastKey = ''
  let ctxU: OffscreenCanvasRenderingContext2D | null = null
  let ctxS: OffscreenCanvasRenderingContext2D | null = null
  let errors = 0
  let retryAt = -Infinity

  const read = (ctx: OffscreenCanvasRenderingContext2D, src: CanvasImageSource, w: number, h: number) => {
    ctx.canvas.width = w; ctx.canvas.height = h
    ctx.drawImage(src, 0, 0, w, h)
    return normalizedLuma(ctx.getImageData(0, 0, w, h).data, w, h)
  }
  const answer = (now: number): Orientation | null =>
    measured || errors >= MAX_ERRORS || now - createdAt >= HOLD_MS ? current : null

  return {
    measure(frame) {
      const now = clock()
      if (errors >= MAX_ERRORS || now < retryAt) return answer(now)
      const vw = video.videoWidth, vh = video.videoHeight
      const fw = frame.displayWidth, fh = frame.displayHeight
      if (!vw || !vh || !fw || !fh) return answer(now)
      const key = `${vw}x${vh}/${fw}x${fh}`
      if (key === lastKey && now - lastAt < PERIOD_MS) return answer(now)
      lastKey = key
      lastAt = now
      // Square-ish frames can't tell the axis from sizes: treat as not transposed
      // unless the aspect orientations clearly disagree.
      const transposed = (vw > vh) !== (fw > fh) && vw !== vh && fw !== fh
      try {
        ctxU ??= new OffscreenCanvas(1, 1).getContext('2d', { willReadFrequently: true }) as OffscreenCanvasRenderingContext2D
        ctxS ??= new OffscreenCanvas(1, 1).getContext('2d', { willReadFrequently: true }) as OffscreenCanvasRenderingContext2D
        const gu = gridSize(vw, vh), gs = gridSize(fw, fh)
        const upright = read(ctxU, video, gu.w, gu.h)
        const source  = read(ctxS, frame, gs.w, gs.h)
        errors = 0
        if (!upright || !source) {
          // Flat scene (dark room, lens covered): keep going; if the sizes say
          // the axis changed, at least get the axis right.
          if (transposed !== (current.rotation === 90 || current.rotation === 270)) {
            current = { rotation: transposed ? 90 : 0, flip: current.flip }
            log?.('orientation (inconclusive, axis from sizes):', current)
          }
          measured = true
          pending = null
          lastAt = now - PERIOD_MS + 200   // retry soon
          return current
        }
        const r = chooseOrientation(upright, source, transposed, current)
        const errs = () => r.errors.map(e => `${e.o.rotation}${e.o.flip ? 'f' : ''}:${e.err.toFixed(3)}`).join(' ')
        if (sameOrientation(r.orientation, current)) {
          pending = null
        } else if (!measured || (pending && sameOrientation(pending, r.orientation))) {
          log?.('orientation', current, '→', r.orientation, measured ? '(confirmed)' : '(first)', 'video', vw, vh, 'frame', fw, fh, errs())
          current = r.orientation
          pending = null
        } else {
          log?.('orientation: candidate', r.orientation, 'video', vw, vh, 'frame', fw, fh, errs(), '(confirming)')
          pending = r.orientation
          lastAt = now - PERIOD_MS + CONFIRM_MS   // measure again shortly
        }
        measured = true
      } catch (err) {
        // A canvas that can't be drawn/read (a frame invalidated mid-restart,
        // tainting, OOM): retry later; stop after MAX_ERRORS in a row.
        errors++
        retryAt = now + RETRY_MS
        log?.(errors >= MAX_ERRORS ? 'orientation probe disabled after repeated errors:' : 'orientation probe error (will retry):', err)
      }
      return answer(now)
    },
  }
}
