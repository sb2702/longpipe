// MSTG output adapter.
//
// Worker renders to its own OffscreenCanvas, wraps each rendered frame in a
// new VideoFrame, and posts it (transferred, zero-copy) to the output relay
// worker, which owns the MediaStreamTrackGenerator's writable (see
// transports/relay_worker.ts for why the writable no longer lives here).
//
// Pipe: inputReadable → this sink. GPU pacing as on the other outputs: the
// next frame isn't taken until the GPU has finished this one. The relay and the
// generator don't push back on GPU work (new VideoFrame(canvas) and the
// generator's write return before the GPU is done), so without it a GPU slower
// than the camera queues frames: the output falls seconds behind and shows a
// few fps while the worker counts every submitted frame (issue #5). With it,
// the camera track drops stale frames instead.

import type { Renderer } from '../renderer'
import { frameEntryTime } from '../latency'

export function createMstgOutput(renderer: Renderer, port: MessagePort, onFrame: (entry?: number) => void): WritableStream<VideoFrame> {
  return new WritableStream<VideoFrame>({
    async write(frame) {
      const entry = frameEntryTime(frame, performance.now())
      let out: VideoFrame
      try {
        const src = await renderer.prepareSource(frame)
        try { renderer.process(frame, src) } finally { if (src !== frame) src.close() }
        out = new VideoFrame(renderer.canvas, { timestamp: frame.timestamp })
        renderer.markSubmitted()
      } finally {
        // Closed even when processing throws (GPU lost mid-frame): an unclosed
        // camera frame pins a capture buffer until GC.
        frame.close()
      }
      port.postMessage({ frame: out }, [out])
      onFrame(entry)
      await renderer.waitForGpu(1)
    },
    close() {
      port.close()
    },
  })
}
