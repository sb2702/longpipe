import { describe, it, expect, afterEach } from 'vitest'
import { AdaptiveController } from '~/pipeline/adaptive'
import { InputRateMeter } from '~/pipeline/input_rate'
import { setupPostMessageInput } from '~/pipeline/transports/input_postmessage'
import type { RendererStats } from '~/pipeline/messages'
import { syntheticCamera, sleep } from '../helpers/pipeline'

const stats = (fps: number, modelMs = 20): RendererStats => ({
  fps, modelFps: fps / 2, modelMs, displayMs: 1, skipped: 0, preset: 'medium', skipFrames: 1,
  enabled: true, inputPath: 'mstp', outputPath: 'mstg', backend: 'webgpu',
})

// Drive the controller with a fake clock: one tick every 2 s for `seconds`.
async function run(inputFps: number | null, renderedFps: number, seconds = 30) {
  const swaps: string[] = []
  const t0 = 1_000_000
  const c = new AdaptiveController({
    backendKind:  'webgpu',
    initialModel: 'medium',
    getInputFps:  () => inputFps,
    fetchWeights: async () => new ArrayBuffer(8),
    getStats:     async () => stats(renderedFps),
    swapPreset:   async (p) => { swaps.push(typeof p === 'string' ? p : p.model) },
  }, t0)
  for (let t = 0; t <= seconds * 1000; t += 2000) await c.tick(t0 + t)
  return swaps
}

describe('AdaptiveController target = min(measured input fps, 30)', () => {
  it('a 15 fps camera rendering 15 fps is on target: no downgrade', async () => {
    expect(await run(15, 15)).toEqual([])
  })

  it('a 30 fps camera rendering 15 fps is overloaded: downgrades', async () => {
    expect(await run(30, 15)).toEqual(['small'])
  })

  it('unknown input rate falls back to the 30 fps assumption (0.0.18 behaviour)', async () => {
    expect(await run(null, 15)).toEqual(['small'])
  })

  it('a 15 fps camera rendering 8 fps (below 2/3 of target) still downgrades', async () => {
    expect(await run(15, 8)).toEqual(['small'])
  })

  it('input delivering no frames (parked, issue #12) is not overload: no downgrade', async () => {
    expect(await run(0, 0)).toEqual([])
    expect(await run(0.5, 0)).toEqual([])
  })

  it('targetFps is capped at 30 and clamped for near-zero rates', () => {
    const mk = (fps: number) => new AdaptiveController({
      backendKind: 'webgl', initialModel: 'small', getInputFps: () => fps,
      fetchWeights: async () => new ArrayBuffer(0), getStats: async () => stats(30), swapPreset: async () => {},
    })
    expect(mk(60).targetFps()).toBe(30)
    expect(mk(15).targetFps()).toBe(15)
    expect(mk(0.5).targetFps()).toBe(5)
  })
})

describe('InputRateMeter on a 15 fps synthetic source', () => {
  let stop: (() => void)[] = []
  afterEach(() => { stop.forEach(f => f()); stop = [] })

  it('measures ~15 fps from rVFC presented frames', async () => {
    const cam = syntheticCamera(15)
    const input = setupPostMessageInput(cam.stream)
    stop.push(cam.stop, input.cleanup)
    const meter = new InputRateMeter(() => cam.track, () => input.framesIn)
    for (let i = 0; i < 6; i++) { meter.sample(); await sleep(400) }
    meter.sample()
    const fps = meter.fps()!
    expect(fps).toBeGreaterThan(11)
    expect(fps).toBeLessThan(19)
  })

  it('falls back to the track settings frame rate when it cannot count', () => {
    const cam = syntheticCamera(15)
    stop.push(cam.stop)
    const meter = new InputRateMeter(() => cam.track, () => undefined)
    meter.sample()
    expect(meter.fps()).toBe(15)
  })
})

// Issue #12 on Chromium: mstp input, a canvas.captureStream(0) placeholder.
// Main has no frame counter and the track no stats, so these go through the
// real InputRateMeter (0.0.28's test injected getInputFps and missed it).
describe('InputRateMeter without a main-side counter (mstp path, issue #12)', () => {
  // A track with no stats and the given negotiated frame rate.
  const fakeTrack = (frameRate: number | undefined) =>
    ({ getSettings: () => (frameRate === undefined ? {} : { frameRate }) }) as unknown as MediaStreamTrack

  // The controller fed by a real meter; heartbeat(idleMs) once per tick.
  async function runMeter(track: MediaStreamTrack, idleMs: (t: number) => number | undefined, renderedFps: number, seconds = 60) {
    const meter = new InputRateMeter(() => track, () => undefined)
    const swaps: string[] = []
    const t0 = 1_000_000
    const c = new AdaptiveController({
      backendKind: 'webgpu', initialModel: 'medium', getInputFps: () => meter.fps(),
      fetchWeights: async () => new ArrayBuffer(8), getStats: async () => stats(renderedFps),
      swapPreset: async (p) => { swaps.push(typeof p === 'string' ? p : p.model) },
    }, t0)
    for (let t = 0; t <= seconds * 1000; t += 2000) {
      meter.noteWorkerInput(idleMs(t))
      meter.sample()
      await c.tick(t0 + t)
    }
    return { swaps, meter }
  }

  it('track frameRate 0 and no heartbeat yet → 0, not null', () => {
    const meter = new InputRateMeter(() => fakeTrack(0), () => undefined)
    meter.sample()
    expect(meter.fps()).toBe(0)
  })

  it('nothing known → null (unknown), not 0', () => {
    const meter = new InputRateMeter(() => fakeTrack(undefined), () => undefined)
    meter.sample()
    expect(meter.fps()).toBeNull()
    meter.noteWorkerInput(0)   // worker reading frames: still no rate
    expect(meter.fps()).toBeNull()
  })

  it('heartbeat-fed: the worker waiting on the input ≥ 1.5 s → 0; frames flowing → the negotiated rate', () => {
    const meter = new InputRateMeter(() => fakeTrack(30), () => undefined)
    meter.noteWorkerInput(4000)
    expect(meter.fps()).toBe(0)
    meter.noteWorkerInput(20)
    expect(meter.fps()).toBe(30)
    meter.noteWorkerInput(undefined)   // an old worker's heartbeat without the field
    expect(meter.fps()).toBe(30)
  })

  it('frameRate 0 with frames flowing (an app calling requestFrame()) is not idle', () => {
    const meter = new InputRateMeter(() => fakeTrack(0), () => undefined)
    meter.noteWorkerInput(10, 100)
    expect(meter.fps()).toBe(0)        // one report: no evidence of frames yet
    meter.noteWorkerInput(10, 130)     // the worker read 30 more frames
    expect(meter.fps()).toBeNull()
    meter.noteWorkerInput(300, 130)    // just switched, waiting, nothing read
    expect(meter.fps()).toBe(0)
    meter.noteWorkerInput(5000, 131)
    expect(meter.fps()).toBe(0)
  })

  it('reset / clearWorkerInput (new track) forget the old input', () => {
    const meter = new InputRateMeter(() => fakeTrack(30), () => undefined)
    meter.noteWorkerInput(9000)
    expect(meter.fps()).toBe(0)
    meter.reset()
    expect(meter.fps()).toBe(30)
    meter.noteWorkerInput(9000)
    meter.clearWorkerInput()
    expect(meter.fps()).toBe(30)
  })

  it('parked on captureStream(0) for 60 s (0 fps out): no downgrade', async () => {
    expect((await runMeter(fakeTrack(0), () => undefined, 0)).swaps).toEqual([])
    expect((await runMeter(fakeTrack(0), () => 30_000, 0)).swaps).toEqual([])
  })

  it('parked on a track that claims 30 fps but delivers nothing: no downgrade (worker idle)', async () => {
    expect((await runMeter(fakeTrack(30), (t) => t + 1500, 0)).swaps).toEqual([])
  })

  it('a slow GPU (frames flowing, 12 of 30 fps rendered) still downgrades', async () => {
    expect((await runMeter(fakeTrack(30), () => 5, 12, 30)).swaps).toEqual(['small'])
    expect((await runMeter(fakeTrack(undefined), () => 5, 12, 30)).swaps).toEqual(['small'])
  })
})

describe('AdaptiveController output resolution steps', () => {
  // xs (cheapest preset), a fps series by time → swaps + output scales applied.
  async function runXs(fpsAt: (t: number) => number, seconds: number) {
    const events: string[] = []
    const t0 = 1_000_000
    const c = new AdaptiveController({
      backendKind:    'webgl',
      initialModel:   'xs',
      getInputFps:    () => 30,
      fetchWeights:   async () => new ArrayBuffer(8),
      getStats:       async () => stats(fpsAt(0)),
      swapPreset:     async (p) => { events.push(typeof p === 'string' ? p : p.model) },
      setOutputScale: async (s) => { events.push(`scale ${s}`) },
    }, t0)
    for (let t = 0; t <= seconds * 1000; t += 2000) {
      ;(c as unknown as { opts: { getStats: () => Promise<RendererStats> } }).opts.getStats = async () => stats(fpsAt(t))
      await c.tick(t0 + t)
    }
    return { events, scale: c.outputScale }
  }

  it('at xs and still slow, steps the output down (1 → 0.75 → 0.5), never below the ladder', async () => {
    const r = await runXs(() => 5, 60)
    expect(r.events).toEqual(['scale 0.75', 'scale 0.5'])
    expect(r.scale).toBe(0.5)
  })

  it('steps back up after 30 s on target', async () => {
    // down at 16 s; on target from 20 s (counted after the 10 s cooldown) → up at 56 s
    const r = await runXs((t) => (t < 20_000 ? 5 : 30), 70)
    expect(r.events).toEqual(['scale 0.75', 'scale 1'])
  })

  it('stops stepping up when the bigger size was too slow again', async () => {
    // down at 16 s, up at 56 s, slow again from 60 s → down at 72 s (< 20 s after
    // the step up: blocked from now on) → down again at 88 s, and stays there
    const r = await runXs((t) => (t < 20_000 ? 5 : t < 60_000 ? 30 : 5), 140)
    expect(r.events).toEqual(['scale 0.75', 'scale 1', 'scale 0.75', 'scale 0.5'])
    expect(r.scale).toBe(0.5)
  })

  it('without setOutputScale, xs stays put (previous behaviour)', async () => {
    const t0 = 1_000_000, events: string[] = []
    const c = new AdaptiveController({
      backendKind: 'webgl', initialModel: 'xs', getInputFps: () => 30,
      fetchWeights: async () => new ArrayBuffer(8), getStats: async () => stats(5),
      swapPreset: async (p) => { events.push(typeof p === 'string' ? p : p.model) },
    }, t0)
    for (let t = 0; t <= 60_000; t += 2000) await c.tick(t0 + t)
    expect(events).toEqual([])
  })
})
