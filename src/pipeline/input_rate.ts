// Measures the input (camera) frame rate on the main thread, independent of
// how fast the GPU worker keeps up. Used by the adaptive controller (so a
// 15 fps camera isn't mistaken for an overloaded GPU) and by the stall
// watchdog (input advancing while worker output doesn't).
//
// Sources, best first:
//   1. rVFC path: the hidden <video>'s presentedFrames counter.
//   2. MediaStreamTrack.stats.totalFrames (Chromium, camera tracks).
//   3. track.getSettings().frameRate (the negotiated rate, not measured).
//
// When none of these can count (mstp path on a track without stats, e.g. a
// canvas placeholder), the worker's heartbeat says whether its read of the
// next input frame has been pending for a while: the input delivers nothing,
// so the rate is 0 (issue #12: null here let adaptive step down while parked).
// Only "idle" is taken from the worker, never a rate: frames the worker reads
// follow the GPU, not the camera.

// The worker's input read has waited at least this long: input idle.
export const INPUT_IDLE_MS = 1500

export class InputRateMeter {
  private samples: { t: number; frames: number }[] = []
  // From the worker's heartbeats for the current input: how long its read
  // has been pending (null = no report yet), its frames-read counter, and
  // whether that counter moved since the previous heartbeat.
  private workerIdleMs:   number | null = null
  private workerFramesIn: number | null = null
  private workerFlowing = false

  constructor(
    private getTrack:    () => MediaStreamTrack | undefined,
    private getFramesIn: () => (() => number) | undefined,
  ) {}

  // Total frames delivered by the input so far, or null if unmeasurable.
  totalFrames(): number | null {
    const counter = this.getFramesIn()
    if (counter) return counter()
    const stats = (this.getTrack() as unknown as { stats?: { totalFrames?: number } } | undefined)?.stats
    return typeof stats?.totalFrames === 'number' ? stats.totalFrames : null
  }

  // Call periodically (~1 s). Keeps a short rolling window.
  sample(now = performance.now()): void {
    const frames = this.totalFrames()
    if (frames === null) { this.samples = []; return }
    this.samples.push({ t: now, frames })
    while (this.samples.length > 1 && now - this.samples[0].t > 3_000) this.samples.shift()
  }

  // Measured fps over the window; else 0 if the input is known to deliver
  // nothing; else the negotiated rate; else null (unknown).
  fps(): number | null {
    const a = this.samples[0], b = this.samples[this.samples.length - 1]
    if (a && b && b.t - a.t >= 900 && b.frames >= a.frames) {
      return ((b.frames - a.frames) * 1000) / (b.t - a.t)
    }
    if (this.workerIdleMs !== null && this.workerIdleMs >= INPUT_IDLE_MS) return 0
    const rate = this.getTrack()?.getSettings?.().frameRate
    // frameRate 0: canvas.captureStream(0), frames only on requestFrame().
    // Idle unless the worker is reading frames (an app driving it).
    if (rate === 0) return this.workerFlowing && this.workerIdleMs !== null ? null : 0
    return typeof rate === 'number' && rate > 0 ? rate : null
  }

  // Worker heartbeat: how long its read of the next input frame has been
  // pending (0 while frames flow) and the frames it has read so far.
  noteWorkerInput(idleMs: number | null | undefined, framesIn?: number): void {
    this.workerIdleMs = typeof idleMs === 'number' && Number.isFinite(idleMs) ? idleMs : null
    const n = typeof framesIn === 'number' && Number.isFinite(framesIn) ? framesIn : null
    this.workerFlowing  = n !== null && this.workerFramesIn !== null && n > this.workerFramesIn
    this.workerFramesIn = n
  }

  // New input (setInputStream) or new worker: forget what the old one said.
  clearWorkerInput(): void { this.workerIdleMs = null; this.workerFramesIn = null; this.workerFlowing = false }

  reset(): void { this.samples = []; this.clearWorkerInput() }
}
