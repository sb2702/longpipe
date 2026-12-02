import { describe, it, expect } from 'vitest'
import { chooseOrientation, createOrientationProbe, normalizedLuma, type LumaGrid } from '~/pipeline/orientation_probe'
import { orientationUvMatrix, applyUvMatrix, uprightSize, type Orientation, type Rotation } from '~/model/orientation'

// A sensor-orientation source grid with an asymmetric pattern, and the upright
// grid the <video> would show for orientation `o` (display = flip(rotCW(src))).
const SW = 32, SH = 18
function source(): LumaGrid {
  const rgba = new Uint8ClampedArray(SW * SH * 4)
  for (let y = 0; y < SH; y++) for (let x = 0; x < SW; x++) {
    // smooth gradient + an off-centre blob: no rotational or mirror symmetry
    const blob = Math.hypot(x - 8, y - 5) < 4 ? 120 : 0
    const v = Math.min(255, x * 4 + y * 2 + blob)
    rgba.set([v, v, v, 255], (y * SW + x) * 4)
  }
  return normalizedLuma(rgba, SW, SH)!
}
function upright(src: LumaGrid, o: Orientation): LumaGrid {
  const { w, h } = uprightSize(src.w, src.h, o)
  const m = orientationUvMatrix(o), data = new Float32Array(w * h)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const [su, sv] = applyUvMatrix(m, (x + 0.5) / w, (y + 0.5) / h)
    data[y * w + x] = src.data[Math.floor(sv * src.h) * src.w + Math.floor(su * src.w)]
  }
  return { w, h, data }
}

const ALL: Orientation[] = ([0, 90, 180, 270] as Rotation[]).flatMap(rotation => [{ rotation, flip: false }, { rotation, flip: true }])

describe('orientation probe', () => {
  it.each(ALL.map(o => [`${o.rotation}${o.flip ? '+flip' : ''}`, o] as const))('recovers %s from the upright/source pair', (_l, o) => {
    const src = source()
    const up = upright(src, o)
    const transposed = o.rotation === 90 || o.rotation === 270
    const r = chooseOrientation(up, src, transposed, { rotation: 0, flip: false })
    expect(r.orientation).toEqual(o)
  })

  it('keeps the current orientation when the evidence is not clearly better (hysteresis)', () => {
    const src = source()
    // Upright that matches 90 exactly; current = 90+flip. With noise-free data
    // 90 wins clearly, so it switches...
    expect(chooseOrientation(upright(src, { rotation: 90, flip: false }), src, true, { rotation: 90, flip: true }).orientation)
      .toEqual({ rotation: 90, flip: false })
    // ...but a mirror-symmetric scene can't decide flip: keep the current.
    const sym = new Uint8ClampedArray(SW * SH * 4)
    for (let y = 0; y < SH; y++) for (let x = 0; x < SW; x++) { const v = x * 7; sym.set([v, v, v, 255], (y * SW + x) * 4) }
    const s = normalizedLuma(sym, SW, SH)!
    const up = upright(s, { rotation: 90, flip: false })
    expect(chooseOrientation(up, s, true, { rotation: 90, flip: true }).orientation).toEqual({ rotation: 90, flip: true })
  })

  it('flat frames are inconclusive', () => {
    const flat = new Uint8ClampedArray(16 * 4).fill(128)
    expect(normalizedLuma(flat, 4, 4)).toBeNull()
  })
})

// createOrientationProbe end to end: a canvas stands in for the upright <video>
// (videoWidth/videoHeight getters), a VideoFrame from a sensor-orientation
// canvas for the camera frame. Fake clock. (issue #4: camera restarts on iOS)
describe('createOrientationProbe', () => {
  const W = 64, H = 36
  function sensorCanvas(): HTMLCanvasElement {
    const c = document.createElement('canvas'); c.width = W; c.height = H
    const g = c.getContext('2d')!
    const grad = g.createLinearGradient(0, 0, W, H); grad.addColorStop(0, '#000'); grad.addColorStop(1, '#fff')
    g.fillStyle = grad; g.fillRect(0, 0, W, H)
    g.fillStyle = '#f00'; g.fillRect(6, 4, 14, 10)   // off-centre blob: no symmetry
    return c
  }
  // One canvas as the <video>. show(rot): it displays the sensor image rotated
  // clockwise by rot. show(null): no size yet. show('broken'): reports a size
  // but can't be drawn (drawImage throws).
  function fakeVideo(sensor: HTMLCanvasElement) {
    const c = document.createElement('canvas')
    let vw = 0, vh = 0
    Object.defineProperty(c, 'videoWidth', { get: () => vw })
    Object.defineProperty(c, 'videoHeight', { get: () => vh })
    const show = (rot: 0 | 90 | 180 | 270 | null | 'broken') => {
      if (rot === null) { vw = vh = 0; return }
      if (rot === 'broken') { c.width = 0; c.height = 0; vw = H; vh = W; return }
      const side = rot === 90 || rot === 270
      c.width = side ? H : W; c.height = side ? W : H
      const g = c.getContext('2d')!
      g.translate(c.width / 2, c.height / 2); g.rotate(rot * Math.PI / 180); g.drawImage(sensor, -W / 2, -H / 2)
      vw = c.width; vh = c.height
    }
    return { video: c as unknown as HTMLVideoElement, show }
  }
  const clock = () => { let t = 0; return { now: () => t, advance: (ms: number) => { t += ms } } }
  const setup = () => {
    const sensor = sensorCanvas(), c = clock(), v = fakeVideo(sensor)
    const probe = createOrientationProbe(v.video, undefined, { now: c.now })
    const measure = () => { const f = new VideoFrame(sensor, { timestamp: 0 }); try { return probe.measure(f) } finally { f.close() } }
    return { c, v, measure }
  }
  const R = (rotation: number) => ({ rotation, flip: false })

  it('holds frames (null) until the video has a size, then answers from the first measurement', () => {
    const { c, v, measure } = setup()
    v.show(null)
    expect(measure()).toBeNull()
    c.advance(300)
    expect(measure()).toBeNull()
    v.show(90)
    expect(measure()).toEqual(R(90))
  })

  it('stops holding after HOLD_MS even with no measurement', () => {
    const { c, v, measure } = setup()
    v.show(null)
    expect(measure()).toBeNull()
    c.advance(1000)
    expect(measure()).toEqual(R(0))
  })

  it('a single different reading does not switch; a confirming one does', () => {
    const { c, v, measure } = setup()
    v.show(90)
    expect(measure()).toEqual(R(90))
    // The <video> briefly shows something else (seen on iOS while a camera restarts)…
    v.show(180); c.advance(10)
    expect(measure()).toEqual(R(90))
    // …and is back before the confirming measurement: stays 90.
    v.show(90); c.advance(300)
    expect(measure()).toEqual(R(90))
    // A real 180° turn (90 → 270: same sizes, so seen at the next periodic
    // check, 1 s) persists, so the second reading confirms it.
    v.show(270); c.advance(1000)
    expect(measure()).toEqual(R(90))    // candidate
    c.advance(260)
    expect(measure()).toEqual(R(270))   // confirmed
  })

  it('an error does not disable the probe for good', () => {
    const { c, v, measure } = setup()
    v.show('broken')
    expect(measure()).toBeNull()       // failed, nothing measured, still within HOLD_MS
    v.show(90); c.advance(100)
    expect(measure()).toBeNull()       // retry wait
    c.advance(2100)
    expect(measure()).toEqual(R(90))   // measures again
  })
})
