// Adaptive preset switching. Polls the renderer's stats, downgrades when
// FPS drops below threshold, and (WebGPU only) upgrades when modelMs has
// consistent headroom. Below the cheapest preset it lowers the OUTPUT
// resolution (OUTPUT_SCALES), and raises it again after a long stretch on
// target; that is what helps most on weak integrated GPUs (issue #5). WebGL never upgrades because its per-frame
// modelMs sampling cost is too high — see renderer.ts MODEL_TIMING_SAMPLE_INTERVAL
// for the gating, and adaptive.ts in this file for the consequences.
//
// Decoupled from Pipeline via callbacks (getStats, swapPreset) so this
// module doesn't depend on WorkerController or Pipeline internals.

import type { ModelName, PresetName } from './presets'
import { PRESETS, ManualPreset } from './presets'
import type { RendererStats, PipelineError } from './messages'
import { createLogger } from './debug'

const log = createLogger('adaptive')

// Tunables. Hardcoded for v0.1; surface as PipelineOptions later if
// callers actually want to tune.
const POLL_INTERVAL_MS = 2000
const COOLDOWN_MS      = 10000   // min gap between any two swaps
const SOURCE_FPS       = 30      // configured target rate (cap) for budget calc
const MIN_FPS          = 20      // at a 30 fps target: fps below this for OVERSHOOT_MS → downgrade
const MIN_FPS_FRAC     = MIN_FPS / SOURCE_FPS   // …scaled to the actual target (2/3)
const OVERSHOOT_MS     = 5000
const HEADROOM_FRAC    = 0.3     // modelMs / frame budget below this for HEADROOM_MS → upgrade
const HEADROOM_MS      = 15000   // upgrade is more conservative than downgrade
// Output resolution ladder (fraction of the requested output size) used once
// the cheapest preset is still too slow. 1280×720 → 960×540 → 640×360.
export const OUTPUT_SCALES = [1, 0.75, 0.5] as const
const SCALE_UP_FRAC    = 0.9     // fps ≥ this × target for SCALE_UP_MS → try the next size up
const SCALE_UP_MS      = 30000
const SCALE_UP_FAIL_MS = 20000   // a step back down this soon after a step up → stop stepping up

export interface AdaptiveOptions {
  backendKind:     'webgpu' | 'webgl'
  initialModel:    ModelName
  // Measured input (camera) fps, or null when unknown. The controller's
  // target is min(input fps, 30): a 15 fps camera rendering 15 fps is on
  // target, not overloaded. Omitted/null → assume a 30 fps source.
  getInputFps?:    () => number | null
  // Fetch weights for a model (resolves f16/f32 pack + fallback in the caller).
  fetchWeights:    (model: ModelName) => Promise<ArrayBuffer>
  getStats:        () => Promise<RendererStats>
  // Caller is responsible for the actual setPreset wire-up; adaptive
  // just hands over fresh weights and the new preset name.
  swapPreset:      (preset: PresetName | ManualPreset, weights: ArrayBuffer) => Promise<void>
  // Resize the output to `scale` × the requested output size. Omitted → the
  // controller only moves between presets.
  setOutputScale?: (scale: number) => Promise<void>
  // The scale the output is at now (a controller rebuilt after a restart).
  initialOutputScale?: number
  // Surfaced when a swap attempt fails (weights fetch 404, etc.).
  // Adaptive keeps running on the previous preset; cooldown still
  // applies so we don't immediately retry. Recoverable.
  onError?:        (err: PipelineError) => void
}

export class AdaptiveController {
  private timer:            ReturnType<typeof setInterval> | null = null
  private currentPresetIdx: number
  private lastSwapAt:       number = 0
  private overshootStart:   number = 0    // first time fps < threshold; reset on recovery
  private headroomStart:    number = 0    // first time modelMs comfortable; reset on spike
  private scaleIdx:         number = 0    // index into OUTPUT_SCALES
  private onTargetStart:    number = 0    // first time fps ≥ SCALE_UP_FRAC × target at a reduced size
  private lastScaleUpAt:    number = -Infinity
  private scaleUpBlocked:   boolean = false

  constructor(private opts: AdaptiveOptions, now: number = performance.now()) {
    this.currentPresetIdx = PRESETS.findIndex(p => p.model === opts.initialModel)
    this.lastSwapAt       = now
    this.scaleIdx         = Math.max(0, OUTPUT_SCALES.indexOf((opts.initialOutputScale ?? 1) as typeof OUTPUT_SCALES[number]))
  }

  get currentModel(): ModelName { return PRESETS[this.currentPresetIdx]?.model ?? this.opts.initialModel }
  get outputScale(): number { return OUTPUT_SCALES[this.scaleIdx] }

  start(): void {
    log(`started; backend=${this.opts.backendKind} initial=${this.opts.initialModel} idx=${this.currentPresetIdx}`)
    this.timer = setInterval(() => {
      this.tick().catch(err => log('tick failed:', err))
    }, POLL_INTERVAL_MS)
  }

  stop(): void {
    if (this.timer) clearInterval(this.timer)
    this.timer = null
  }

  // One poll. Public (with an injectable clock) so tests can drive it.
  async tick(now: number = performance.now()): Promise<void> {
    // Background tabs throttle setInterval/raf; modelMs/fps numbers are
    // unreliable. Skip the tick rather than risk a spurious downgrade.
    if (typeof document !== 'undefined' && document.hidden) return

    if (now - this.lastSwapAt < COOLDOWN_MS) return

    // Input delivering no frames (camera parked on a placeholder, paused):
    // there is nothing to render, so fps=0 says nothing about the GPU.
    const inputFps = this.opts.getInputFps?.() ?? null
    if (inputFps !== null && inputFps < 1) {
      this.overshootStart = 0; this.headroomStart = 0; this.onTargetStart = 0
      return
    }

    const stats  = await this.opts.getStats()
    const target = this.targetFps()

    // Downgrade — both backends, FPS-based, relative to the input rate.
    if (stats.fps < target * MIN_FPS_FRAC) {
      if (this.overshootStart === 0) this.overshootStart = now
      if (now - this.overshootStart >= OVERSHOOT_MS) this.tryDowngrade(stats.fps, now)
    } else {
      this.overshootStart = 0
    }

    // Output size back up after a long stretch on target. Before any preset
    // upgrade: resolution first.
    if (this.scaleIdx > 0) {
      if (!this.scaleUpBlocked && stats.fps >= target * SCALE_UP_FRAC) {
        if (this.onTargetStart === 0) this.onTargetStart = now
        if (now - this.onTargetStart >= SCALE_UP_MS) void this.setScale(this.scaleIdx - 1, now)
      } else {
        this.onTargetStart = 0
      }
      return
    }

    // Upgrade — WebGPU only, modelMs-based. WebGL stats don't have GPU
    // timing because per-frame fence sync is too heavy.
    if (this.opts.backendKind === 'webgpu' && stats.modelMs > 0) {
      const budgetMs = (1000 / target) * HEADROOM_FRAC
      if (stats.modelMs < budgetMs) {
        if (this.headroomStart === 0) this.headroomStart = now
        if (now - this.headroomStart >= HEADROOM_MS) this.tryUpgrade(stats.modelMs, budgetMs, now)
      } else {
        this.headroomStart = 0
      }
    }
  }

  // Effective target fps: the camera's measured rate, capped at SOURCE_FPS.
  // Tiny measured rates (paused / static screen share) are clamped so we
  // never "target" ~0 fps.
  targetFps(): number {
    const input = this.opts.getInputFps?.() ?? null
    if (input === null || !Number.isFinite(input) || input <= 0) return SOURCE_FPS
    return Math.max(5, Math.min(SOURCE_FPS, input))
  }

  private tryDowngrade(fps: number, now: number): void {
    if (this.currentPresetIdx <= 0) {
      // Cheapest preset and still too slow: lower the output resolution.
      if (!this.opts.setOutputScale || this.scaleIdx >= OUTPUT_SCALES.length - 1) return
      if (now - this.lastScaleUpAt < SCALE_UP_FAIL_MS) this.scaleUpBlocked = true
      log(`output scale ${OUTPUT_SCALES[this.scaleIdx]} → ${OUTPUT_SCALES[this.scaleIdx + 1]} (fps=${fps}, target=${this.targetFps().toFixed(1)})`)
      void this.setScale(this.scaleIdx + 1, now)
      return
    }
    const next = this.currentPresetIdx - 1
    log(`downgrade ${PRESETS[this.currentPresetIdx].model} → ${PRESETS[next].model} (fps=${fps}, target=${this.targetFps().toFixed(1)})`)
    void this.swap(next, now)
  }

  private tryUpgrade(modelMs: number, budgetMs: number, now: number): void {
    // Adaptive follows the same policy as autotune: never upgrade INTO xl —
    // it's the explicit opt-in tier ('quality' / manual preset only).
    if (PRESETS[this.currentPresetIdx + 1]?.model === 'xl') return
    if (this.currentPresetIdx >= PRESETS.length - 1) return
    const next = this.currentPresetIdx + 1
    log(`upgrade ${PRESETS[this.currentPresetIdx].model} → ${PRESETS[next].model} (modelMs=${modelMs.toFixed(1)} < ${budgetMs.toFixed(1)})`)
    void this.swap(next, now)
  }

  private async setScale(idx: number, now: number): Promise<void> {
    const up = idx < this.scaleIdx
    this.lastSwapAt     = now
    this.overshootStart = 0
    this.headroomStart  = 0
    this.onTargetStart  = 0
    try {
      await this.opts.setOutputScale!(OUTPUT_SCALES[idx])
      this.scaleIdx = idx
      if (up) this.lastScaleUpAt = now
      log(`output scale ${OUTPUT_SCALES[idx]} done`)
    } catch (err) {
      log('output scale failed:', err)
      this.opts.onError?.({
        type:        'adaptive',
        fatal:       false,
        message:     `adaptive output resize failed: ${(err as Error).message ?? String(err)}`,
        source:      'adaptive',
        recoverable: true,
        cause:       err,
      })
    }
  }

  private async swap(idx: number, now: number): Promise<void> {
    const preset = PRESETS[idx]
    // Start cooldown immediately (before the async fetch) so the next
    // poll can't trigger another swap while this one is in flight.
    this.lastSwapAt     = now
    this.overshootStart = 0
    this.headroomStart  = 0
    try {
      const weights = await this.opts.fetchWeights(preset.model)
      // Pass the full ManualPreset (resolution / skipFrames included).
      await this.opts.swapPreset(preset, weights)
      this.currentPresetIdx = idx
      log(`swap to ${preset.model} done`)
    } catch (err) {
      log('swap failed:', err)
      // Leave currentPresetIdx unchanged; cooldown still applies so we
      // don't immediately retry.
      this.opts.onError?.({
        type:        'adaptive',
        fatal:       false,
        message:     `adaptive preset swap failed: ${(err as Error).message ?? String(err)}`,
        source:      'adaptive',
        recoverable: true,
        cause:       err,
      })
    }
  }
}
