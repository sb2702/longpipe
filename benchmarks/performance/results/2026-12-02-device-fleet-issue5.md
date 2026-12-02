# Device fleet: 0.0.23 vs `fix/low-end-intel` (issue #5), 2026-12-02

**What:** `examples/vanilla-webrtc/fps.html?in=1280x720&fps=30&call=1&warm=10&secs=30`, all defaults (`preset: 'auto'`, adaptive
on, `backend: 'auto'`, image background).
- The 640×360 test clip is scaled to 1280×720 at 30 fps and sent through a loopback `RTCPeerConnection`, so the encode and
  decode cost of a call is included.
- 10 s warm-up, then 30 s measured. 2 rounds per version, in alternating order (main, branch, branch, main).
- Both builds were served from the same static site, with only the SDK build differing.

**What's measured:**
- **delivered:** frames the local `<video>` presented (`requestVideoFrameCallback`).
- **remote:** the same count for the receiving `<video>` after the call.
- **getStats:** the mean of `pipeline.getStats().fps`.

Raw rows: [`2026-12-02-device-fleet-issue5.jsonl`](2026-12-02-device-fleet-issue5.jsonl).

| Device | GPU | Browser | 0.0.23: delivered (getStats) | branch: delivered (getStats) |
|---|---|---|---|---|
| MacBook Pro M4 | Apple M4 | Chrome 158, WebGPU | 30 / 30 (30 / 30) | 30 / 30 (30 / 30) |
| ThinkPad X1 Carbon Gen 11, Linux | Iris Xe | Chrome 158, WebGL2 | 30 / 26.8 (30 / 30.1) | 29.6 / 28.1 (29.7 / 28.2) |
| iPhone SE (2nd gen) | A13 | Safari 26.3, WebGPU | 28.6 / 16.7 (29 / 16) | 23.2 / 16.7 (29.1 / 16.1) |
| MacBook Air 2018 | UHD 617 (gen 9) | Chrome 158, WebGPU | 29.8 / **20.4** (30 / **29.9**) | 29.4 / 29.0 (29.5 / 29.1) |
| HP Spectre x360 2016, Win10 | HD 520 (gen 9) | Chrome 158, WebGPU | **16.5 / 0** (**30 / 30.5**) | 20.8 / 21.4 (20.7 / 21.5) |
| Chromebook (Gemini Lake) | UHD 600 (gen 9) | Chrome 154, WebGPU | **4.5 / 1.9** (**30.1 / 29.9**) | 20.8 / 20.1 (20.8 / 20.0) |
| Galaxy A2 Core, Android 8.1 Go | Mali, 1 GB RAM | Chrome 101 | worker fails to load | worker fails to load |

**Findings**
- **On every Chrome device with an Intel iGPU, 0.0.23 reported about 30 fps while delivering 0–20.** The branch's
  `getStats().fps` matches what's delivered, and delivers 20–29 fps.
- **The Chromebook's UHD 600 is the closest match to the reporter's UHD 605.**
  - 0.0.23 reproduces the report: 2–5 fps shown while `getStats` says 30.
  - On the branch, adaptive stayed on xs and stepped the output down to 960×540 about 12 s into the measured window.
    The receiver got 960×540, with one dip to about 9 fps at the switch, then about 22 fps.
- **On the HD 520 and UHD 617, the branch recovered by moving to the `small` model.** Output stayed at 1280×720.
- **The M4 and Iris Xe were unchanged.** The iPhone was unchanged too: Safari doesn't use the MSTG output, and the second
  round was slower for both versions, which looks thermal.
- **WebRTC's own bandwidth ramp-up** (320×180 → 1280×720 over the first seconds) shows in every call.
  - On 0.0.23 the overloaded Chromebook never got past 480×270 (`qualityLimitationReason: bandwidth`).
- **Chrome 101 (Android 8.1) fails for both versions:** "worker error: uncaught exception / script failed to load".
  The pipeline fails open to the raw camera. This is a separate compatibility issue, not caused by this change.
