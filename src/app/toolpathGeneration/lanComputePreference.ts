/**
 * Copyright 2026 Franja (Frank) Povazanj
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * Machine-local LAN Compute Cluster preference & live peer state manager.
 *
 * Never serialized into `.camj`, never enters `ProjectStore` or undo history.
 * Runs exclusively on the main thread (never imported by `toolpath.worker.ts`).
 */

import type { ComputeWorkerReply, ComputeWorkerRequest } from '../../engine/computePool/protocol'
import {
  createLanWebRtcClientPort,
  type LanWebRtcPeerClient,
  type RTCDataChannelLike,
} from '../../engine/lanCluster/webrtcTransport'
import type { LanPeerEndpoint, LanPeerTelemetryReport } from './types'

export const LAN_COMPUTE_STORAGE_KEY = 'purecut.lanCompute.config'
export const LAN_SIGNALING_CHANNEL_NAME = 'purecut-lan-signaling'

export interface StoredLanWsPeer {
  readonly id: string
  readonly name: string
  readonly url: string
  readonly token: string
}

export interface LanComputeStoredConfig {
  readonly enabled: boolean
  readonly wsPeers: readonly StoredLanWsPeer[]
}

export type LanPeerConnectionStatus = 'connected' | 'connecting' | 'idle' | 'disconnected' | 'error'

export interface LanPeerViewItem {
  readonly id: string
  readonly name: string
  readonly transport: 'ws' | 'webrtc'
  readonly url?: string
  readonly status: LanPeerConnectionStatus
  readonly cores: number
  readonly rttMs: number
  readonly meshBlobHits: number
  readonly meshBytesSaved: number
  readonly error?: string
}

export interface LanComputeSnapshot {
  readonly enabled: boolean
  readonly peers: readonly LanPeerViewItem[]
  readonly activeWsEndpoints: readonly LanPeerEndpoint[]
  readonly activeRtcPeerIds: readonly string[]
}

export interface LanRtcPairingSession {
  readonly sessionId: string
  readonly pin: string
  readonly offerCode: string
  acceptAnswer(answerCode: string): Promise<void>
  cancel(): void
}

interface LiveRtcPeerEntry {
  readonly id: string
  readonly name: string
  readonly pc: RTCPeerConnection
  readonly client: LanWebRtcPeerClient
  status: LanPeerConnectionStatus
  cores: number
  benchmarkScore?: number
  rttMs: number
  meshBlobHits: number
  meshBytesSaved: number
  error?: string
  bridgePort1: MessagePort | null
}

export interface LanRtcWorkerBridgeAttachment {
  readonly peerId: string
  readonly label: string
  readonly cores: number
  readonly benchmarkScore?: number
  readonly port: MessagePort
}

const listeners = new Set<() => void>()
const rtcListeners = new Set<(event: { readonly kind: 'attach'; readonly attachment: LanRtcWorkerBridgeAttachment } | { readonly kind: 'release'; readonly peerId: string }) => void>()
const liveRtcPeers = new Map<string, LiveRtcPeerEntry>()
const liveWsTelemetry = new Map<string, LanPeerTelemetryReport>()

let cachedRaw: string | null = null
let cachedConfig: LanComputeStoredConfig = { enabled: false, wsPeers: [] }
let snapshotInitialized = false
let cachedSnapshot: LanComputeSnapshot = {
  enabled: false,
  peers: [],
  activeWsEndpoints: [],
  activeRtcPeerIds: [],
}

function hasStorage(): boolean {
  return typeof window !== 'undefined' && typeof localStorage !== 'undefined'
}

function readStoredConfig(): LanComputeStoredConfig {
  if (!hasStorage()) return cachedConfig
  try {
    const raw = localStorage.getItem(LAN_COMPUTE_STORAGE_KEY)
    if (raw === cachedRaw) return cachedConfig
    cachedRaw = raw
    if (!raw) {
      cachedConfig = { enabled: false, wsPeers: [] }
      return cachedConfig
    }
    const parsed = JSON.parse(raw) as Partial<LanComputeStoredConfig>
    const enabled = parsed.enabled === true
    const wsPeers = Array.isArray(parsed.wsPeers)
      ? parsed.wsPeers.filter(
          (p): p is StoredLanWsPeer =>
            p !== null
            && typeof p === 'object'
            && typeof p.id === 'string'
            && typeof p.name === 'string'
            && typeof p.url === 'string'
            && typeof p.token === 'string',
        )
      : []
    cachedConfig = { enabled, wsPeers }
    return cachedConfig
  } catch {
    return { enabled: false, wsPeers: [] }
  }
}

function rebuildSnapshot(): void {
  snapshotInitialized = true
  const cfg = readStoredConfig()
  const peers: LanPeerViewItem[] = []
  const activeWsEndpoints: LanPeerEndpoint[] = []
  const activeRtcPeerIds: string[] = []

  for (const ws of cfg.wsPeers) {
    const live = cfg.enabled ? liveWsTelemetry.get(ws.id) : undefined
    peers.push({
      id: ws.id,
      name: ws.name,
      transport: 'ws',
      url: ws.url,
      status: !cfg.enabled ? 'disconnected' : (live?.status ?? 'idle'),
      cores: cfg.enabled && live ? live.cores : 0,
      rttMs: cfg.enabled && live ? Math.round(live.rttMs * 10) / 10 : 0,
      meshBlobHits: cfg.enabled && live ? live.meshBlobHits : 0,
      meshBytesSaved: cfg.enabled && live ? live.meshBytesSaved : 0,
      ...(cfg.enabled && live?.error ? { error: live.error } : {}),
    })
    if (cfg.enabled) {
      activeWsEndpoints.push({
        id: ws.id,
        name: ws.name,
        url: ws.url,
        token: ws.token,
      })
    }
  }

  for (const rtc of liveRtcPeers.values()) {
    const telemetry = rtc.client.getTelemetry()
    peers.push({
      id: rtc.id,
      name: rtc.name,
      transport: 'webrtc',
      status: rtc.status,
      cores: telemetry.cores,
      rttMs: Math.round(telemetry.rttMs * 10) / 10,
      meshBlobHits: telemetry.meshBlobHits,
      meshBytesSaved: telemetry.meshBytesSaved,
      ...(rtc.error ? { error: rtc.error } : {}),
    })
    if (cfg.enabled && rtc.status === 'connected') {
      activeRtcPeerIds.push(rtc.id)
    }
  }

  cachedSnapshot = {
    enabled: cfg.enabled,
    peers,
    activeWsEndpoints,
    activeRtcPeerIds,
  }
}

function notifyAll(): void {
  rebuildSnapshot()
  for (const listener of listeners) listener()
}

function writeStoredConfig(next: LanComputeStoredConfig): void {
  cachedConfig = next
  const serialized = JSON.stringify(next)
  cachedRaw = serialized
  if (hasStorage()) {
    try {
      localStorage.setItem(LAN_COMPUTE_STORAGE_KEY, serialized)
    } catch {
      // Best-effort localStorage write.
    }
  }
  notifyAll()
}

export function getLanComputeSnapshot(): LanComputeSnapshot {
  if (!snapshotInitialized) {
    rebuildSnapshot()
  }
  return cachedSnapshot
}

export function subscribeLanComputeState(listener: () => void): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

function telemetryEqual(a: LanPeerTelemetryReport, b: LanPeerTelemetryReport): boolean {
  return a.peerId === b.peerId
    && a.label === b.label
    && a.transport === b.transport
    && a.status === b.status
    && a.cores === b.cores
    && a.rttMs === b.rttMs
    && a.meshBlobHits === b.meshBlobHits
    && a.meshBytesSaved === b.meshBytesSaved
    && a.error === b.error
}

export function updateLanWsTelemetry(peers: readonly LanPeerTelemetryReport[]): void {
  const cfg = readStoredConfig()
  if (!cfg.enabled) {
    if (liveWsTelemetry.size > 0) {
      liveWsTelemetry.clear()
      notifyAll()
    }
    return
  }

  const nextWs = new Map<string, LanPeerTelemetryReport>()
  for (const peer of peers) {
    if (peer.transport === 'ws') {
      nextWs.set(peer.peerId, peer)
    }
  }

  let changed = nextWs.size !== liveWsTelemetry.size
  if (!changed) {
    for (const [id, next] of nextWs) {
      const prev = liveWsTelemetry.get(id)
      if (!prev || !telemetryEqual(prev, next)) {
        changed = true
        break
      }
    }
  }
  if (!changed) return

  liveWsTelemetry.clear()
  for (const [id, entry] of nextWs) {
    liveWsTelemetry.set(id, entry)
  }
  notifyAll()
}

export function clearLanWsTelemetry(): void {
  if (liveWsTelemetry.size === 0) return
  liveWsTelemetry.clear()
  notifyAll()
}

export function setLanComputeEnabled(enabled: boolean): void {
  const cur = readStoredConfig()
  if (cur.enabled === enabled) return
  if (!enabled) {
    liveWsTelemetry.clear()
  }
  writeStoredConfig({ ...cur, enabled })
  if (!enabled) {
    for (const entry of liveRtcPeers.values()) {
      for (const listener of rtcListeners) {
        listener({ kind: 'release', peerId: entry.id })
      }
    }
  } else {
    for (const entry of liveRtcPeers.values()) {
      if (entry.status === 'connected') {
        emitRtcAttachment(entry)
      }
    }
  }
}

export function addLanWsPeer(input: {
  readonly name: string
  readonly url: string
  readonly token: string
}): StoredLanWsPeer {
  const cur = readStoredConfig()
  const id = `ws-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`
  const peer: StoredLanWsPeer = {
    id,
    name: input.name.trim() || input.url.trim(),
    url: input.url.trim(),
    token: input.token.trim(),
  }
  writeStoredConfig({
    enabled: true,
    wsPeers: [...cur.wsPeers, peer],
  })
  return peer
}

export function removeLanPeer(peerId: string): void {
  const rtc = liveRtcPeers.get(peerId)
  if (rtc) {
    liveRtcPeers.delete(peerId)
    try {
      rtc.bridgePort1?.close()
      rtc.client.terminate()
      rtc.pc.close()
    } catch {
      // Best-effort cleanup.
    }
    for (const listener of rtcListeners) {
      listener({ kind: 'release', peerId })
    }
    notifyAll()
    return
  }

  liveWsTelemetry.delete(peerId)
  const cur = readStoredConfig()
  const next = cur.wsPeers.filter((p) => p.id !== peerId)
  if (next.length !== cur.wsPeers.length) {
    writeStoredConfig({ ...cur, wsPeers: next })
  }
}

function attachBridgePortToClient(entry: LiveRtcPeerEntry): MessagePort {
  entry.bridgePort1?.close()
  const channel = new MessageChannel()
  entry.bridgePort1 = channel.port1
  const port1 = channel.port1

  entry.client.onReply((reply: ComputeWorkerReply) => {
    try {
      port1.postMessage({ kind: 'reply', reply })
    } catch {
      // Worker port closed.
    }
    notifyAll()
  })
  entry.client.onFailure((error: Error) => {
    entry.status = 'error'
    entry.error = error.message
    try {
      port1.postMessage({ kind: 'failure', message: error.message })
    } catch {
      // Worker port closed.
    }
    notifyAll()
  })

  port1.onmessage = (event: MessageEvent<unknown>) => {
    const data = event.data as
      | { readonly kind: 'request'; readonly message: ComputeWorkerRequest }
      | { readonly kind: 'terminate' }
      | undefined
    if (!data || typeof data.kind !== 'string') return
    if (data.kind === 'terminate') {
      port1.close()
      return
    }
    if (data.kind === 'request') {
      try {
        entry.client.post(data.message, [])
      } catch (err) {
        entry.status = 'error'
        entry.error = err instanceof Error ? err.message : String(err)
        try {
          port1.postMessage({ kind: 'failure', message: entry.error })
        } catch {
          // Best-effort failure notice.
        }
        notifyAll()
      }
    }
  }
  port1.start()
  return channel.port2
}

function emitRtcAttachment(entry: LiveRtcPeerEntry): void {
  const port2 = attachBridgePortToClient(entry)
  const attachment: LanRtcWorkerBridgeAttachment = {
    peerId: entry.id,
    label: entry.name,
    cores: entry.cores,
    ...(entry.benchmarkScore !== undefined ? { benchmarkScore: entry.benchmarkScore } : {}),
    port: port2,
  }
  for (const listener of rtcListeners) {
    listener({ kind: 'attach', attachment })
  }
}

export function createActiveRtcAttachments(): LanRtcWorkerBridgeAttachment[] {
  const cfg = readStoredConfig()
  if (!cfg.enabled) return []
  const attachments: LanRtcWorkerBridgeAttachment[] = []
  for (const entry of liveRtcPeers.values()) {
    if (entry.status !== 'connected') continue
    attachments.push({
      peerId: entry.id,
      label: entry.name,
      cores: entry.cores,
      ...(entry.benchmarkScore !== undefined ? { benchmarkScore: entry.benchmarkScore } : {}),
      port: attachBridgePortToClient(entry),
    })
  }
  return attachments
}

export function subscribeLanRtcBridgeEvents(
  listener: (event: { readonly kind: 'attach'; readonly attachment: LanRtcWorkerBridgeAttachment } | { readonly kind: 'release'; readonly peerId: string }) => void,
): () => void {
  rtcListeners.add(listener)
  return () => {
    rtcListeners.delete(listener)
  }
}

async function waitForIceGathering(pc: RTCPeerConnection, timeoutMs = 1500): Promise<void> {
  if (pc.iceGatheringState === 'complete') return
  await new Promise<void>((resolve) => {
    let settled = false
    const done = (): void => {
      if (settled) return
      settled = true
      pc.removeEventListener('icegatheringstatechange', onState)
      clearTimeout(timer)
      resolve()
    }
    const onState = (): void => {
      if (pc.iceGatheringState === 'complete') done()
    }
    const timer = setTimeout(done, timeoutMs)
    pc.addEventListener('icegatheringstatechange', onState)
  })
}

export async function createWebRtcPairingSession(label = 'Browser helper'): Promise<LanRtcPairingSession> {
  if (typeof RTCPeerConnection !== 'function') {
    throw new Error('WebRTC RTCPeerConnection is unavailable in this browser')
  }
  const pin = String(100000 + Math.floor(Math.random() * 900000))
  const sessionId = `rtc-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`
  const pc = new RTCPeerConnection({ iceServers: [] })
  const dataChannel = pc.createDataChannel('purecut-lan-compute', { ordered: true })
  const client = createLanWebRtcClientPort({
    peerId: sessionId,
    channel: dataChannel as unknown as RTCDataChannelLike,
    token: pin,
    label,
  })

  const entry: LiveRtcPeerEntry = {
    id: sessionId,
    name: label,
    pc,
    client,
    status: 'connecting',
    cores: 0,
    rttMs: 0,
    meshBlobHits: 0,
    meshBytesSaved: 0,
    bridgePort1: null,
  }
  liveRtcPeers.set(sessionId, entry)
  const cfg = readStoredConfig()
  if (!cfg.enabled) writeStoredConfig({ ...cfg, enabled: true })
  else notifyAll()

  let bc: BroadcastChannel | null = null
  const closeBc = (): void => {
    try {
      bc?.close()
    } catch {
      // Best-effort close.
    }
    bc = null
  }

  pc.addEventListener('connectionstatechange', () => {
    if (pc.connectionState === 'disconnected' || pc.connectionState === 'failed' || pc.connectionState === 'closed') {
      if (entry.status === 'connected') {
        entry.status = 'disconnected'
        for (const listener of rtcListeners) {
          listener({ kind: 'release', peerId: sessionId })
        }
        notifyAll()
      }
    }
  })

  void client.connect().then((caps) => {
    entry.status = 'connected'
    entry.cores = caps.cores
    entry.benchmarkScore = caps.benchmarkScore
    closeBc()
    if (readStoredConfig().enabled) {
      emitRtcAttachment(entry)
    }
    notifyAll()
  }).catch((err) => {
    entry.status = 'error'
    entry.error = err instanceof Error ? err.message : String(err)
    closeBc()
    notifyAll()
  })

  const offer = await pc.createOffer()
  await pc.setLocalDescription(offer)
  await waitForIceGathering(pc)

  const offerPayload = JSON.stringify({
    sessionId,
    pin,
    sdp: pc.localDescription?.sdp ?? offer.sdp ?? '',
    type: 'offer',
  })

  const acceptAnswer = async (answerCode: string): Promise<void> => {
    const parsed = JSON.parse(answerCode) as { readonly sdp?: string; readonly type?: string }
    if (!parsed.sdp) throw new Error('Invalid helper answer payload')
    await pc.setRemoteDescription({ type: 'answer', sdp: parsed.sdp })
  }

  if (typeof BroadcastChannel === 'function') {
    bc = new BroadcastChannel(LAN_SIGNALING_CHANNEL_NAME)
    bc.onmessage = (event: MessageEvent<unknown>) => {
      const msg = event.data as {
        readonly kind?: string
        readonly pin?: string
        readonly sessionId?: string
        readonly answerCode?: string
      } | undefined
      if (!msg || typeof msg.kind !== 'string') return
      if (msg.kind === 'discover' && msg.pin === pin) {
        bc?.postMessage({ kind: 'offer', sessionId, pin, offerCode: offerPayload })
      } else if (msg.kind === 'answer' && msg.sessionId === sessionId && msg.answerCode) {
        void acceptAnswer(msg.answerCode).catch(() => {})
      }
    }
    bc.postMessage({ kind: 'offer', sessionId, pin, offerCode: offerPayload })
  }

  return {
    sessionId,
    pin,
    offerCode: offerPayload,
    acceptAnswer,
    cancel() {
      closeBc()
      removeLanPeer(sessionId)
    },
  }
}
