// Delivered-fps bench (low-end devices, GitHub issue #5). No WebRTC call: the
// test clip, scaled to `in`, goes through one pipeline into a <video>, and the
// page measures what that <video> actually presents.
//
//   fps.html?in=1280x720&fps=30&out=640x360&backend=auto|webgpu|webgl2
//           &model=auto|xs|…&adaptive=0&warm=6&secs=15&weights=local
//           &call=1   also send the output through a loopback RTCPeerConnection (encode + decode load)
//
// Result (also window.bench.result once window.bench.done):
//   delivered   frames presented by the <video> (requestVideoFrameCallback)
//   statsFps    mean pipeline.getStats().fps over the window
//   jank        main-thread timer lag (max / p95, ms) and long-task total (ms)
import { EffectsPipeline, PRESETS } from 'longpipe'
import { generatedBackgroundImage } from './inputs.js'
import { startLoopbackCall } from './call.js'

const params = new URLSearchParams(location.search)
const size = (s) => { const m = /^(\d+)x(\d+)$/.exec(s ?? ''); return m ? { w: +m[1], h: +m[2] } : null }
const IN = size(params.get('in')) ?? { w: 1280, h: 720 }
const OUT = size(params.get('out')) ?? undefined
const FPS = Number(params.get('fps') ?? 30)
const WARM = Number(params.get('warm') ?? 6) * 1000
const SECS = Number(params.get('secs') ?? 15) * 1000
const model = params.get('model') ?? 'auto'
const weightsParam = params.get('weights') ?? 'local'
const WEIGHTS = weightsParam === 'local' ? new URL('./assets/models/', location.href).href : weightsParam === 'cdn' ? undefined : weightsParam

const $out = document.getElementById('out')
const $res = document.getElementById('result')
window.bench = { done: false, result: null, error: null }
const show = (o) => { $res.textContent = JSON.stringify(o, null, 1) }

async function clipStream() {
  const video = document.createElement('video')
  video.muted = true; video.loop = true; video.playsInline = true
  video.src = './assets/media/woman_on_video_call_360p.mp4'
  // In the DOM and visible: Chrome's energy saver pauses detached muted videos.
  video.style.cssText = 'width:64px;position:fixed;right:0;bottom:0'
  document.body.append(video)
  for (let i = 0; ; i++) {
    try { await video.play(); break } catch (e) { if (i >= 5) throw e; await new Promise((r) => setTimeout(r, 500)) }
  }
  const canvas = document.createElement('canvas')
  canvas.width = IN.w; canvas.height = IN.h
  const ctx = canvas.getContext('2d')
  const draw = () => ctx.drawImage(video, 0, 0, IN.w, IN.h)
  draw()
  setInterval(draw, 1000 / FPS)
  return canvas.captureStream(FPS)
}

const pct = (xs, p) => { if (!xs.length) return 0; const s = xs.slice().sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.floor(s.length * p))] }
const r1 = (x) => Math.round(x * 10) / 10

async function main() {
  const stream = await clipStream()
  const opts = {
    background: await generatedBackgroundImage(IN.w, IN.h),
    backend: params.get('backend') ?? 'auto',
    preset: model === 'auto' ? 'auto' : PRESETS.find((p) => p.model === model),
    weightsBaseUrl: WEIGHTS,
    debug: params.has('debug'),
  }
  if (OUT) opts.outputResolution = OUT
  if (params.has('adaptive')) opts.adaptive = params.get('adaptive') !== '0'
  const t0 = performance.now()
  const pipeline = new EffectsPipeline(stream, opts)
  window.pipeline = pipeline
  $out.srcObject = new MediaStream(pipeline.stream.getVideoTracks())
  await $out.play().catch(() => {})
  const ready = await pipeline.ready
  let call = null, $remote = null
  if (params.get('call') === '1') {
    $remote = document.createElement('video')
    $remote.muted = true; $remote.playsInline = true; $remote.style.width = '240px'
    document.body.insertBefore($remote, $res)
    call = await startLoopbackCall(new MediaStream(pipeline.stream.getVideoTracks()), {
      onRemoteTrack: (_t, rs) => { $remote.srcObject = rs; $remote.play().catch(() => {}) },
    })
  }
  const readyMs = performance.now() - t0
  show({ phase: 'warming', ready })
  await new Promise((r) => setTimeout(r, WARM))

  // Measurement window.
  let presented = null, presentedLast = null, cbs = 0, stop = false
  const ages = []   // capture → display (ms), where Chrome reports captureTime
  const tick = (now, meta) => {
    if (stop) return
    cbs++
    if (!presented) presented = { t: now, n: meta.presentedFrames }
    presentedLast = { t: now, n: meta.presentedFrames }
    if (meta.captureTime) ages.push(meta.expectedDisplayTime - meta.captureTime)
    $out.requestVideoFrameCallback(tick)
  }
  $out.requestVideoFrameCallback(tick)

  const lags = []
  let expect = performance.now() + 50
  const lagTimer = setInterval(() => { const n = performance.now(); lags.push(Math.max(0, n - expect)); expect = n + 50 }, 50)
  let longTaskMs = 0, longTasks = 0
  let po = null
  try {
    po = new PerformanceObserver((l) => { for (const e of l.getEntries()) { longTaskMs += e.duration; longTasks++ } })
    po.observe({ type: 'longtask', buffered: false })
  } catch { po = null }

  const remote = { n0: null, n1: null }
  if ($remote) {
    const rt = (now, meta) => { if (stop) return; remote.n0 ??= { t: now, n: meta.presentedFrames }; remote.n1 = { t: now, n: meta.presentedFrames }; $remote.requestVideoFrameCallback(rt) }
    $remote.requestVideoFrameCallback(rt)
  }
  const stats = []
  const sends = []   // with call=1: what pc1 actually encoded (size, fps, why WebRTC limited it)
  const statTimer = setInterval(async () => {
    stats.push(await pipeline.getStats())
    if (call) {
      const [sent, recv] = await Promise.all([call.pc1.getStats(), call.pc2.getStats()])
      const o = {}
      sent.forEach((r) => { if (r.type === 'outbound-rtp' && r.kind === 'video') Object.assign(o, { w: r.frameWidth, h: r.frameHeight, fps: r.framesPerSecond, limit: r.qualityLimitationReason }) })
      recv.forEach((r) => { if (r.type === 'inbound-rtp' && r.kind === 'video') Object.assign(o, { rw: r.frameWidth, rh: r.frameHeight }) })
      sends.push(o)
    }
  }, 1000)
  await new Promise((r) => setTimeout(r, SECS))
  stop = true
  clearInterval(lagTimer); clearInterval(statTimer); po?.disconnect()

  const span = presentedLast && presented ? (presentedLast.t - presented.t) / 1000 : 0
  const last = stats[stats.length - 1] ?? {}
  const mean = (k) => r1(stats.reduce((a, s) => a + (s[k] ?? 0), 0) / Math.max(1, stats.length))
  const result = {
    ua: navigator.userAgent.match(/Chrome\/[\d.]+/)?.[0],
    cfg: { in: `${IN.w}x${IN.h}`, out: OUT ? `${OUT.w}x${OUT.h}` : 'input', backend: opts.backend, model, adaptive: opts.adaptive ?? 'default' },
    ready: { backend: ready.backend, preset: ready.preset, dtype: ready.dtype, ms: Math.round(readyMs) },
    delivered: span > 0 ? r1((presentedLast.n - presented.n) / span) : 0,
    remote: remote.n1 && remote.n1.t > remote.n0.t ? r1((remote.n1.n - remote.n0.n) / ((remote.n1.t - remote.n0.t) / 1000)) : null,
    ageP50: ages.length ? Math.round(pct(ages, 0.5)) : null,
    statsFps: mean('fps'),
    inputFps: mean('inputFps'),
    modelMs: mean('modelMs'),
    latencyMs: mean('latencyMs'),
    finalPreset: last.preset, finalBackend: last.backend, finalOut: last.outputSize ? `${last.outputSize.w}x${last.outputSize.h}` : undefined,
    statsSeries: stats.map((s) => `${s.fps}${s.preset !== stats[0].preset ? '/' + s.preset : ''}${s.outputSize && s.outputSize.w !== stats[0].outputSize?.w ? '@' + s.outputSize.w : ''}`),
    sent: sends.length ? {
      size: [...new Set(sends.map((o) => `${o.w}x${o.h}`))].join(' → '),
      fps: r1(sends.reduce((a, o) => a + (o.fps ?? 0), 0) / sends.length),
      received: [...new Set(sends.map((o) => `${o.rw}x${o.rh}`))].join(' → '),
      limit: [...new Set(sends.map((o) => o.limit))].join(' → '),
    } : undefined,
    jank: { lagMax: Math.round(Math.max(0, ...lags)), lagP95: Math.round(pct(lags, 0.95)), longTaskMs: Math.round(longTaskMs), longTasks },
  }
  show(result)
  window.bench.result = result
  window.bench.done = true
  console.log('[bench]', JSON.stringify(result))
  if (params.get('keep') !== '1') { call?.close?.(); pipeline.destroy() }
}

main().catch((e) => { window.bench.error = String(e?.message ?? e); window.bench.done = true; show({ error: window.bench.error }) })
