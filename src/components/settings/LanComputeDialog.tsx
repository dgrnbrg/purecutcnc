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

import { useEffect, useRef, useState, useSyncExternalStore } from 'react'
import { createPortal } from 'react-dom'
import { useI18n } from '../../i18n/i18nContext'
import { useRestoreCanvasFocus } from '../../utils/useRestoreCanvasFocus'
import {
  LAN_SIGNALING_CHANNEL_NAME,
  addLanWsPeer,
  createWebRtcPairingSession,
  getLanComputeSnapshot,
  removeLanPeer,
  setLanComputeEnabled,
  subscribeLanComputeState,
  type LanPeerConnectionStatus,
  type LanRtcPairingSession,
} from '../../app/toolpathGeneration/lanComputePreference'
import {
  attachLanWebRtcWorkerHost,
  type RTCDataChannelLike,
} from '../../engine/lanCluster/webrtcTransport'
import { registerComputeKernel, type ComputeKernel } from '../../engine/computePool/protocol'
import { initMeshSimdWasm } from '../../engine/meshSimdWasm'
import { registerAllSurfaceParallelKernels } from '../../engine/toolpaths/surfaceParallelKernels'
import { registerAllSimulationKernels } from '../../engine/simulation/tiledReplay'

const ECHO_KERNEL: ComputeKernel<unknown, unknown, unknown> = {
  kernelId: 'compute-pool:echo',
  create() {
    return {
      run(jobs) {
        return jobs.map((job) => ({ jobIndex: job.jobIndex, payload: job.payload }))
      },
    }
  },
}
registerComputeKernel(ECHO_KERNEL)
registerAllSurfaceParallelKernels()
registerAllSimulationKernels()

export interface LanComputeDialogProps {
  readonly open: boolean
  readonly onClose: () => void
}

function statusLabelKey(status: LanPeerConnectionStatus):
  | 'lanCompute.statusConnected'
  | 'lanCompute.statusConnecting'
  | 'lanCompute.statusIdle'
  | 'lanCompute.statusDisconnected'
  | 'lanCompute.statusError' {
  switch (status) {
    case 'connected':
      return 'lanCompute.statusConnected'
    case 'connecting':
      return 'lanCompute.statusConnecting'
    case 'idle':
      return 'lanCompute.statusIdle'
    case 'disconnected':
      return 'lanCompute.statusDisconnected'
    case 'error':
      return 'lanCompute.statusError'
  }
}

export function LanComputeDialog({ open, onClose }: LanComputeDialogProps) {
  useRestoreCanvasFocus()
  const { t } = useI18n()
  const snapshot = useSyncExternalStore(
    subscribeLanComputeState,
    getLanComputeSnapshot,
    getLanComputeSnapshot,
  )

  const [wsName, setWsName] = useState('')
  const [wsUrl, setWsUrl] = useState('ws://127.0.0.1:48720')
  const [wsToken, setWsToken] = useState('')
  const [formError, setFormError] = useState<string | null>(null)
  const [pairing, setPairing] = useState<LanRtcPairingSession | null>(null)
  const [answerDraft, setAnswerDraft] = useState('')

  useEffect(() => {
    if (!open) return
    const handleKey = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', handleKey)
    return () => window.removeEventListener('keydown', handleKey)
  }, [open, onClose])

  if (!open) return null

  const handleAddWs = (event: React.FormEvent): void => {
    event.preventDefault()
    const trimmedUrl = wsUrl.trim()
    const trimmedToken = wsToken.trim()
    if (!/^wss?:\/\/\S+$/i.test(trimmedUrl) || trimmedToken.length === 0) {
      setFormError(t('lanCompute.wsErrorInvalid'))
      return
    }
    setFormError(null)
    addLanWsPeer({ name: wsName, url: trimmedUrl, token: trimmedToken })
    setWsName('')
    setWsToken('')
  }

  const handleCreatePairing = async (): Promise<void> => {
    setFormError(null)
    try {
      const session = await createWebRtcPairingSession('Browser helper')
      setPairing(session)
    } catch (err) {
      setFormError(err instanceof Error ? err.message : String(err))
    }
  }

  const handleCompletePairing = async (): Promise<void> => {
    if (!pairing || answerDraft.trim().length === 0) return
    setFormError(null)
    try {
      await pairing.acceptAnswer(answerDraft.trim())
      setAnswerDraft('')
      setPairing(null)
    } catch (err) {
      setFormError(err instanceof Error ? err.message : String(err))
    }
  }

  const content = (
    <div className="dialog-backdrop" onClick={onClose}>
      <div
        className="dialog dialog--lan-compute"
        role="dialog"
        aria-modal="true"
        aria-label={t('lanCompute.dialogAria')}
        data-testid="lan-compute-dialog"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="dialog-header">
          <h2 className="dialog-title">{t('lanCompute.dialogTitle')}</h2>
          <button
            className="dialog-close"
            type="button"
            onClick={onClose}
            aria-label={t('lanCompute.close')}
          >
            ✕
          </button>
        </div>

        <div className="dialog-body dialog-body--lan-compute">
          <label className="lan-compute-toggle-row">
            <span className="lan-compute-toggle-label">
              <input
                type="checkbox"
                checked={snapshot.enabled}
                onChange={(event) => setLanComputeEnabled(event.target.checked)}
                data-testid="lan-compute-enable-toggle"
              />
              {t('lanCompute.enableToggle')}
            </span>
          </label>

          {(!snapshot.enabled || snapshot.peers.length === 0) && (
            <p className="lan-compute-note" data-testid="lan-compute-local-note">
              {t('lanCompute.localOnlyNote')}
            </p>
          )}

          <form className="lan-compute-section" onSubmit={handleAddWs}>
            <h3 className="lan-compute-section__title">{t('lanCompute.wsHeading')}</h3>
            <div className="lan-compute-form-grid">
              <div className="lan-compute-field">
                <label htmlFor="lan-ws-name">{t('lanCompute.wsNameLabel')}</label>
                <input
                  id="lan-ws-name"
                  type="text"
                  value={wsName}
                  onChange={(e) => setWsName(e.target.value)}
                  placeholder={t('lanCompute.wsNamePlaceholder')}
                />
              </div>
              <div className="lan-compute-field">
                <label htmlFor="lan-ws-url">{t('lanCompute.wsUrlLabel')}</label>
                <input
                  id="lan-ws-url"
                  type="text"
                  value={wsUrl}
                  onChange={(e) => setWsUrl(e.target.value)}
                  placeholder={t('lanCompute.wsUrlPlaceholder')}
                />
              </div>
              <div className="lan-compute-field">
                <label htmlFor="lan-ws-token">{t('lanCompute.wsTokenLabel')}</label>
                <input
                  id="lan-ws-token"
                  type="text"
                  value={wsToken}
                  onChange={(e) => setWsToken(e.target.value)}
                  placeholder={t('lanCompute.wsTokenPlaceholder')}
                />
              </div>
            </div>
            <div className="lan-compute-btn-row">
              <button
                type="submit"
                className="lan-compute-btn lan-compute-btn--primary"
                data-testid="lan-add-ws-btn"
              >
                {t('lanCompute.connectWs')}
              </button>
            </div>
          </form>

          <div className="lan-compute-section">
            <h3 className="lan-compute-section__title">{t('lanCompute.rtcHeading')}</h3>
            <div className="lan-compute-btn-row">
              <button
                type="button"
                className="lan-compute-btn"
                onClick={() => { void handleCreatePairing() }}
                data-testid="lan-create-pairing-btn"
              >
                {t('lanCompute.createPairing')}
              </button>
              <button
                type="button"
                className="lan-compute-btn"
                onClick={() => window.open('?worker=1', '_blank', 'noopener')}
              >
                {t('lanCompute.openHelperTab')}
              </button>
              {pairing && (
                <span className="lan-compute-pin-badge" data-testid="lan-pairing-pin">
                  {t('lanCompute.pairingCodeReady', { pin: pairing.pin })}
                </span>
              )}
            </div>

            {pairing && (
              <>
                <div className="lan-compute-field">
                  <label htmlFor="lan-offer-code">{t('lanCompute.offerLabel')}</label>
                  <textarea id="lan-offer-code" readOnly value={pairing.offerCode} />
                </div>
                <div className="lan-compute-field">
                  <label htmlFor="lan-answer-code">{t('lanCompute.answerLabel')}</label>
                  <textarea
                    id="lan-answer-code"
                    value={answerDraft}
                    onChange={(e) => setAnswerDraft(e.target.value)}
                    placeholder={t('lanCompute.answerPlaceholder')}
                  />
                </div>
                <div className="lan-compute-btn-row">
                  <button
                    type="button"
                    className="lan-compute-btn lan-compute-btn--primary"
                    onClick={() => { void handleCompletePairing() }}
                  >
                    {t('lanCompute.completePairing')}
                  </button>
                </div>
              </>
            )}
          </div>

          {formError && <p className="lan-compute-error" role="alert">{formError}</p>}

          {snapshot.peers.length > 0 && (
            <div className="lan-compute-section">
              <h3 className="lan-compute-section__title">{t('lanCompute.peersHeading')}</h3>
              <div className="lan-compute-peers" data-testid="lan-peers-list">
                {snapshot.peers.map((peer) => (
                  <div key={peer.id} className="lan-compute-peer-card" data-testid={`lan-peer-${peer.id}`}>
                    <div className="lan-compute-peer-info">
                      <span className="lan-compute-peer-name">{peer.name}</span>
                      <span className="lan-compute-peer-meta">
                        {t(statusLabelKey(peer.status))} · {t('lanCompute.peerCores', { count: peer.cores })} ·{' '}
                        {t('lanCompute.peerRtt', { ms: peer.rttMs })} ·{' '}
                        {t('lanCompute.peerCacheHits', { count: peer.meshBlobHits })}
                        {peer.error ? ` · ${peer.error}` : ''}
                      </span>
                    </div>
                    <button
                      type="button"
                      className="lan-compute-btn"
                      onClick={() => removeLanPeer(peer.id)}
                    >
                      {peer.transport === 'webrtc' ? t('lanCompute.disconnect') : t('lanCompute.remove')}
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        <div className="dialog-footer">
          <button className="btn-primary" type="button" onClick={onClose}>
            {t('lanCompute.close')}
          </button>
        </div>
      </div>
    </div>
  )

  return createPortal(content, document.body)
}

export function LanComputeHelperView() {
  const { t } = useI18n()
  const [pin, setPin] = useState('')
  const [offerDraft, setOfferDraft] = useState('')
  const [answerCode, setAnswerCode] = useState('')
  const [active, setActive] = useState(false)
  const [status, setStatus] = useState<LanPeerConnectionStatus>('disconnected')
  const [jobsCompleted, setJobsCompleted] = useState(0)
  const [cacheHits, setCacheHits] = useState(0)
  const [error, setError] = useState<string | null>(null)

  const hostRef = useRef<{ dispose(): void } | null>(null)
  const pcRef = useRef<RTCPeerConnection | null>(null)
  const bcRef = useRef<BroadcastChannel | null>(null)

  const cores = typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number'
    ? Math.max(1, navigator.hardwareConcurrency)
    : 2

  const stopHelper = (): void => {
    hostRef.current?.dispose()
    hostRef.current = null
    pcRef.current?.close()
    pcRef.current = null
    bcRef.current?.close()
    bcRef.current = null
    setActive(false)
    setStatus('disconnected')
  }

  useEffect(() => {
    void initMeshSimdWasm()
    return () => {
      stopHelper()
    }
  }, [])

  const acceptOfferPayload = async (
    rawOffer: string,
    sessionPin: string,
    bc: BroadcastChannel | null,
  ): Promise<void> => {
    const parsed = JSON.parse(rawOffer) as {
      readonly sessionId?: string
      readonly pin?: string
      readonly sdp?: string
    }
    if (!parsed.sdp) throw new Error('Invalid coordinator offer payload')
    const token = parsed.pin ?? sessionPin
    if (!token) throw new Error('Missing pairing code')

    pcRef.current?.close()
    hostRef.current?.dispose()

    const pc = new RTCPeerConnection({ iceServers: [] })
    pcRef.current = pc
    setStatus('connecting')

    pc.ondatachannel = (ev) => {
      hostRef.current?.dispose()
      hostRef.current = attachLanWebRtcWorkerHost({
        channel: ev.channel as unknown as RTCDataChannelLike,
        token,
        cores,
        onAuthenticated: () => setStatus('connected'),
        onBatchExecuted: (count, hits) => {
          setJobsCompleted((prev) => prev + count)
          setCacheHits(hits)
        },
        onClosed: () => setStatus('disconnected'),
      })
    }

    await pc.setRemoteDescription({ type: 'offer', sdp: parsed.sdp })
    const answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)
    await new Promise<void>((resolve) => {
      if (pc.iceGatheringState === 'complete') {
        resolve()
        return
      }
      const timer = setTimeout(resolve, 1200)
      pc.onicegatheringstatechange = () => {
        if (pc.iceGatheringState === 'complete') {
          clearTimeout(timer)
          resolve()
        }
      }
    })

    const answerPayload = JSON.stringify({
      sessionId: parsed.sessionId,
      sdp: pc.localDescription?.sdp ?? answer.sdp ?? '',
      type: 'answer',
    })
    setAnswerCode(answerPayload)
    if (bc && parsed.sessionId) {
      bc.postMessage({
        kind: 'answer',
        sessionId: parsed.sessionId,
        answerCode: answerPayload,
      })
    }
  }

  const startHelper = async (): Promise<void> => {
    setError(null)
    const trimmedPin = pin.trim()
    const trimmedOffer = offerDraft.trim()
    if (trimmedPin.length === 0 && trimmedOffer.length === 0) {
      setError(t('lanCompute.helperErrorInvalid'))
      return
    }
    stopHelper()
    setActive(true)
    setStatus('connecting')

    let bc: BroadcastChannel | null = null
    if (typeof BroadcastChannel === 'function') {
      bc = new BroadcastChannel(LAN_SIGNALING_CHANNEL_NAME)
      bcRef.current = bc
      bc.onmessage = (event: MessageEvent<unknown>) => {
        const msg = event.data as {
          readonly kind?: string
          readonly pin?: string
          readonly offerCode?: string
        } | undefined
        if (msg?.kind === 'offer' && msg.offerCode && (!trimmedPin || msg.pin === trimmedPin)) {
          void acceptOfferPayload(msg.offerCode, trimmedPin, bc).catch((err) => {
            setError(err instanceof Error ? err.message : String(err))
            setStatus('error')
          })
        }
      }
      if (trimmedPin) {
        bc.postMessage({ kind: 'discover', pin: trimmedPin })
      }
    }

    if (trimmedOffer) {
      try {
        await acceptOfferPayload(trimmedOffer, trimmedPin, bc)
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err))
        setStatus('error')
      }
    }
  }

  return (
    <main className="lan-helper-screen" data-testid="lan-helper-screen">
      <section className="lan-helper-card">
        <h1 className="dialog-title">{t('lanCompute.helperTitle')}</h1>
        <p className="lan-compute-note">{t('lanCompute.helperSubtitle')}</p>

        <div className="lan-helper-stats">
          <div className="lan-helper-stat">{t('lanCompute.helperCores', { count: cores })}</div>
          <div className="lan-helper-stat" data-testid="lan-helper-status">
            {t('lanCompute.helperStatus', { status: t(statusLabelKey(status)) })}
          </div>
          <div className="lan-helper-stat">{t('lanCompute.helperJobsCompleted', { count: jobsCompleted })}</div>
          <div className="lan-helper-stat">{t('lanCompute.helperCacheHits', { count: cacheHits })}</div>
        </div>

        <div className="lan-compute-field">
          <label htmlFor="lan-helper-pin">{t('lanCompute.pinLabel')}</label>
          <input
            id="lan-helper-pin"
            type="text"
            value={pin}
            onChange={(e) => setPin(e.target.value)}
            placeholder={t('lanCompute.pinPlaceholder')}
            data-testid="lan-helper-pin-input"
          />
        </div>

        <div className="lan-compute-field">
          <label htmlFor="lan-helper-offer">{t('lanCompute.offerLabel')}</label>
          <textarea
            id="lan-helper-offer"
            value={offerDraft}
            onChange={(e) => setOfferDraft(e.target.value)}
            placeholder={t('lanCompute.helperOfferPlaceholder')}
          />
        </div>

        <div className="lan-compute-btn-row">
          {!active ? (
            <button
              type="button"
              className="lan-compute-btn lan-compute-btn--primary"
              onClick={() => { void startHelper() }}
              data-testid="lan-helper-start-btn"
            >
              {t('lanCompute.helperStart')}
            </button>
          ) : (
            <button
              type="button"
              className="lan-compute-btn"
              onClick={stopHelper}
              data-testid="lan-helper-stop-btn"
            >
              {t('lanCompute.helperStop')}
            </button>
          )}
          {active && status === 'connecting' && (
            <span className="lan-compute-note">{t('lanCompute.helperWaiting')}</span>
          )}
        </div>

        {answerCode && (
          <div className="lan-compute-field">
            <label htmlFor="lan-helper-answer">{t('lanCompute.answerLabel')}</label>
            <textarea id="lan-helper-answer" readOnly value={answerCode} />
          </div>
        )}

        {error && <p className="lan-compute-error" role="alert">{error}</p>}
      </section>
    </main>
  )
}
