import { describe, it, expect } from 'vitest'
import { isWeakWebGPUAdapter } from '~/pipeline/worker/setup_backend'

describe("backend 'auto': older Intel iGPUs use WebGL2", () => {
  it('Intel gen 9-11 → weak', () => {
    expect(isWeakWebGPUAdapter({ vendor: 'intel', architecture: 'gen-9' })).toBe(true)
    expect(isWeakWebGPUAdapter({ vendor: 'intel', architecture: 'gen-11' })).toBe(true)
  })
  it('Intel gen 12+, other vendors, unknown → keep WebGPU', () => {
    expect(isWeakWebGPUAdapter({ vendor: 'intel', architecture: 'gen-12lp' })).toBe(false)
    expect(isWeakWebGPUAdapter({ vendor: 'intel', architecture: 'xe-lpg' })).toBe(false)
    expect(isWeakWebGPUAdapter({ vendor: 'apple', architecture: 'metal-3' })).toBe(false)
    expect(isWeakWebGPUAdapter({ vendor: 'intel', architecture: '' })).toBe(false)
    expect(isWeakWebGPUAdapter(undefined)).toBe(false)
  })
})
