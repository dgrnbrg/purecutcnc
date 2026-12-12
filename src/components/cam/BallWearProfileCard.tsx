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

import { useEffect, useState } from 'react'
import type {
  BallContactTelemetry,
  ToolFitAdvisory,
  ToolpathResult,
} from '../../engine/toolpaths/types'
import { useI18n } from '../../i18n/i18nContext'
import type { Operation } from '../../types/project'
import { MM_PER_INCH, convertLength, formatLength, type Units } from '../../utils/units'
import { DisclosureSection } from '../common/DisclosureSection'
import { camT } from './camI18n'

const LATITUDE_LABELS = [
  '0–10°',
  '10–20°',
  '20–30°',
  '30–40°',
  '40–50°',
  '50–60°',
  '60–70°',
  '70–80°',
  '80–90°',
] as const

export interface BallWearProfileCardProps {
  operation: Operation
  units: Units
  requestToolpath?: (
    operationId: string,
    purpose: 'booklet',
    signal?: AbortSignal,
  ) => Promise<ToolpathResult | null>
  documentKey?: number
  isGenerating?: boolean
  generationPaused?: boolean
  /** Optional direct telemetry override (used when passed by parent or tests). */
  telemetry?: BallContactTelemetry | null
}

function formatAdvisory(advisory: ToolFitAdvisory, units: Units): string {
  switch (advisory.kind) {
    case 'exceeds_cutting_length': {
      const excess =
        advisory.maxDepthExcessMm !== undefined
          ? `${formatLength(convertLength(advisory.maxDepthExcessMm, 'mm', units), units)} ${units}`
          : ''
      return camT('cam.ballWear.advisory.exceedsCuttingLength', { excess })
    }
    case 'deep_unroughed_plug':
      return camT('cam.ballWear.advisory.deepUnroughedPlug')
    case 'unreached_concave_detail': {
      const tipRadius =
        advisory.recommendedMaxTipRadius !== undefined
          ? `${formatLength(advisory.recommendedMaxTipRadius, units)} ${units}`
          : ''
      const area =
        advisory.unreachedAreaMm2 !== undefined
          ? units === 'inch'
            ? `${(advisory.unreachedAreaMm2 / (MM_PER_INCH * MM_PER_INCH)).toFixed(3)} in²`
            : `${advisory.unreachedAreaMm2.toFixed(1)} mm²`
          : ''
      return camT('cam.ballWear.advisory.unreachedConcaveDetail', { tipRadius, area })
    }
    case 'dead_tip_rubbing': {
      const percent = Math.round(advisory.deadTipPercent ?? 0)
      return camT('cam.ballWear.advisory.deadTipRubbing', { percent })
    }
    case 'undersized_primary_ball':
      return camT('cam.ballWear.advisory.undersizedPrimaryBall')
  }
}

export function BallWearProfileCard({
  operation,
  units,
  requestToolpath,
  documentKey = 0,
  isGenerating = false,
  generationPaused = false,
  telemetry: telemetryProp,
}: BallWearProfileCardProps) {
  useI18n()
  const [fetchedTelemetry, setFetchedTelemetry] = useState<{
    operationId: string
    telemetry: BallContactTelemetry | null
  } | null>(null)

  const supportsContactDiagnostics =
    operation.kind === 'finish_surface' || operation.kind === 'rotary_finish'

  useEffect(() => {
    if (telemetryProp !== undefined) return
    if (!supportsContactDiagnostics || !requestToolpath || isGenerating || generationPaused) {
      return
    }
    const controller = new AbortController()
    let cancelled = false

    void requestToolpath(operation.id, 'booklet', controller.signal)
      .then((result) => {
        if (cancelled) return
        setFetchedTelemetry({
          operationId: operation.id,
          telemetry: result?.ballContactTelemetry ?? null,
        })
      })
      .catch(() => {
        if (cancelled) return
        setFetchedTelemetry({ operationId: operation.id, telemetry: null })
      })

    return () => {
      cancelled = true
      controller.abort()
    }
  }, [
    telemetryProp,
    supportsContactDiagnostics,
    requestToolpath,
    operation,
    documentKey,
    isGenerating,
    generationPaused,
  ])

  const telemetry =
    telemetryProp !== undefined
      ? telemetryProp
      : supportsContactDiagnostics && fetchedTelemetry?.operationId === operation.id
        ? fetchedTelemetry.telemetry
        : null

  if (!telemetry) {
    return null
  }

  const binTotal = telemetry.latitudeBins.reduce((sum, value) => sum + value, 0)
  const maxBin = Math.max(...telemetry.latitudeBins, 0)
  const deadTipPct = Math.round(telemetry.deadTipDistanceRatio * 100)
  const climbPct = Math.round(telemetry.climbDistanceRatio * 100)
  const conventionalPct = Math.round(telemetry.conventionalDistanceRatio * 100)
  const downhillPct = Math.round(telemetry.downhillDistanceRatio * 100)
  const wearIndex = Math.round(telemetry.wearUniformityIndex)
  const highDeadTip = telemetry.deadTipDistanceRatio > 0.25

  const collapsedSummary =
    telemetry.advisories.length > 0
      ? camT('cam.ballWear.collapsedWithAdvisories', {
          index: wearIndex,
          count: telemetry.advisories.length,
        })
      : camT('cam.ballWear.collapsedSummary', { index: wearIndex })

  return (
    <DisclosureSection
      title={camT('cam.ballWear.title')}
      storageKey="cam-op-ball-wear"
      defaultOpen={false}
      className="ball-wear-card"
      collapsedSuffix={collapsedSummary}
    >
      <div className="ball-wear-card__content">
        {telemetry.advisories.length > 0 && (
          <div className="ball-wear-card__advisories">
            {telemetry.advisories.map((advisory, index) => (
              <div
                key={`${advisory.kind}-${index}`}
                role="note"
                className={`ball-wear-card__advisory ball-wear-card__advisory--${advisory.severity}`}
              >
                {formatAdvisory(advisory, units)}
              </div>
            ))}
          </div>
        )}

        <div className="ball-wear-card__summary">
          <div className="ball-wear-card__stat">
            <span className="ball-wear-card__stat-label">{camT('cam.ballWear.uniformity')}</span>
            <span className="ball-wear-card__stat-value">{wearIndex} / 100</span>
          </div>
          <div className="ball-wear-card__stat">
            <span className="ball-wear-card__stat-label">{camT('cam.ballWear.deadTip')}</span>
            <span
              className={`ball-wear-card__stat-value${highDeadTip ? ' ball-wear-card__stat-value--warn' : ''}`}
            >
              {deadTipPct}%
            </span>
          </div>
          {telemetry.taperFlankDistance > 0 && (
            <div className="ball-wear-card__stat">
              <span className="ball-wear-card__stat-label">{camT('cam.ballWear.taperFlank')}</span>
              <span className="ball-wear-card__stat-value">
                {formatLength(telemetry.taperFlankDistance, units)} {units}
              </span>
            </div>
          )}
        </div>

        <div className="ball-wear-card__bins" role="list" aria-label={camT('cam.ballWear.latitudeHeading')}>
          <div className="ball-wear-card__section-label">{camT('cam.ballWear.latitudeHeading')}</div>
          {telemetry.latitudeBins.map((value, index) => {
            const pct = binTotal > 0 ? Math.round((value / binTotal) * 100) : 0
            const barWidth = maxBin > 0 ? Math.max(pct > 0 ? 2 : 0, (value / maxBin) * 100) : 0
            const isDeadTipBin = index === 0 && highDeadTip
            return (
              <div key={LATITUDE_LABELS[index]} className="ball-wear-card__bin-row" role="listitem">
                <span className="ball-wear-card__bin-angle">{LATITUDE_LABELS[index]}</span>
                <span className="ball-wear-card__bin-track" aria-hidden="true">
                  <span
                    className={`ball-wear-card__bin-fill${isDeadTipBin ? ' ball-wear-card__bin-fill--tip' : ''}`}
                    style={{ width: `${barWidth}%` }}
                  />
                </span>
                <span className="ball-wear-card__bin-pct">{pct}%</span>
              </div>
            )
          })}
        </div>

        <div className="ball-wear-card__breakdown">
          <span>{camT('cam.ballWear.climb', { percent: climbPct })}</span>
          <span>{camT('cam.ballWear.conventional', { percent: conventionalPct })}</span>
          <span>{camT('cam.ballWear.downhill', { percent: downhillPct })}</span>
        </div>
      </div>
    </DisclosureSection>
  )
}
