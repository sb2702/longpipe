// MSTG output adapter.
//
// Worker renders to its own OffscreenCanvas, wraps each rendered frame in a
// new VideoFrame, and posts it (transferred, zero-copy) to the output relay
// worker, which owns the MediaStreamTrackGenerator's writable (see
// transports/relay_worker.ts for why the writable no longer lives here).
//
// Pipe: inputReadable → this sink. Back-pressure: at most MAX_OUTSTANDING
// frames posted and not yet acked by the relay (acked = the generator took
// it, or the relay dropped it), so the camera track drops stale frames instead
// of the worker rendering frames nobody can take (issue #5). Two, not one: a
// generator write can stay pending until the next frame arrives (seen after
// an output resize: one outstanding frame then ran at ~1 fps, the ack timeout).
//
// No GPU pacing here (unlike bitmap-shuttle / transfer-capture): waiting for
// the GPU halved delivered fps on an Intel HD 520 (one or two frames in flight),
// and the generator already waits for GPU work when a consumer reads a frame.

import type { Renderer } from '../renderer'
import { frameEntryTime } from '../latency'

// Longest the worker waits for an ack before taking the next frame anyway (a
// wedged generator must never stall the pipe; the watchdog and the stall
// detector handle real hangs).
const ACK_TIMEOUT_MS = 1000
const MAX_OUTSTANDING = 2

export function createMstgOutput(renderer: Renderer, port: MessagePort, onFrame: (entry?: number) => void): WritableStream<VideoFrame> {
  // In a call on a weak iGPU, Chromium reads GPU frames back for the encoder
  // and the generator can take 0.4-4 s per frame. Without waiting, the worker
  // kept rendering ~25 fps that the relay dropped: wasted GPU time competing
  // with that read-back, and getStats().fps counting them.
  let outstanding = 0
  let wake: (() => void) | null = null
  port.onmessage = (e: MessageEvent<{ written?: boolean }>) => {
    if (e.data?.written) renderer.noteDelivered()   // getStats().fps
    outstanding = Math.max(0, outstanding - 1)
    const r = wake
    wake = null
    r?.()
  }
  return new WritableStream<VideoFrame>({
    async write(frame) {
      const entry = frameEntryTime(frame, performance.now())
      let out: VideoFrame
      try {
        const src = await renderer.prepareSource(frame)
        try { renderer.process(frame, src) } finally { if (src !== frame) src.close() }
        out = new VideoFrame(renderer.canvas, { timestamp: frame.timestamp })
      } finally {
        // Closed even when processing throws (GPU lost mid-frame): an unclosed
        // camera frame pins a capture buffer until GC.
        frame.close()
      }
      port.postMessage({ frame: out }, [out])
      outstanding++
      onFrame(entry)
      const deadline = performance.now() + ACK_TIMEOUT_MS
      while (outstanding >= MAX_OUTSTANDING) {
        const left = deadline - performance.now()
        if (left <= 0) { outstanding = MAX_OUTSTANDING - 1; break }   // lost/late ack: don't stall
        let timer: ReturnType<typeof setTimeout> | undefined
        await new Promise<void>((resolve) => { wake = resolve; timer = setTimeout(resolve, left) })
        clearTimeout(timer)
      }
    },
    close() {
      port.close()
    },
  })
}
