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

import { useI18n } from '../../i18n/i18nContext'
import { useTheme } from '../../theme/themeContext'
import { camT } from '../cam/camI18n'
import {
  inspectionPaletteStops,
  threeHexToCssRgb,
  type ToolpathInspectionMode,
  type ToolpathOverlayColorMode,
} from './toolpathOverlayColors'

export interface ToolpathInspectionHudProps {
  availableModes: readonly ToolpathOverlayColorMode[]
  activeMode: ToolpathOverlayColorMode
  onChangeMode: (mode: ToolpathOverlayColorMode) => void
}

function modeLabel(mode: ToolpathOverlayColorMode): string {
  switch (mode) {
    case 'default':
      return camT('cam.viewportOverlay.mode.default')
    case 'contact_angle':
      return camT('cam.viewportOverlay.mode.contactAngle')
    case 'stepover_ratio':
      return camT('cam.viewportOverlay.mode.stepoverRatio')
    case 'chip_load':
      return camT('cam.viewportOverlay.mode.chipLoad')
    case 'remaining_stock':
      return camT('cam.viewportOverlay.mode.remainingStock')
  }
}

function modeScaleBounds(mode: ToolpathInspectionMode): { min: string; max: string } {
  switch (mode) {
    case 'contact_angle':
      return {
        min: camT('cam.viewportOverlay.scale.angleMin'),
        max: camT('cam.viewportOverlay.scale.angleMax'),
      }
    case 'stepover_ratio':
    case 'chip_load':
    case 'remaining_stock':
      return {
        min: camT('cam.viewportOverlay.scale.ratioMin'),
        max: camT('cam.viewportOverlay.scale.ratioMax'),
      }
  }
}

export function ToolpathInspectionHud({
  availableModes,
  activeMode,
  onChangeMode,
}: ToolpathInspectionHudProps) {
  useI18n()
  const { palette } = useTheme()

  if (availableModes.length <= 1) {
    return null
  }

  const rampGradient =
    activeMode !== 'default'
      ? `linear-gradient(90deg, ${inspectionPaletteStops(activeMode, palette.three).map(threeHexToCssRgb).join(', ')})`
      : null
  const bounds = activeMode !== 'default' ? modeScaleBounds(activeMode) : null

  return (
    <div
      className="toolpath-inspection-hud"
      role="region"
      aria-label={camT('cam.viewportOverlay.ariaLabel')}
      data-inspection-mode={activeMode}
    >
      <div className="toolpath-inspection-hud__pills" role="radiogroup" aria-label={camT('cam.viewportOverlay.ariaLabel')}>
        {availableModes.map((mode) => {
          const active = mode === activeMode
          return (
            <button
              key={mode}
              type="button"
              role="radio"
              aria-checked={active}
              className={`toolpath-inspection-hud__pill${active ? ' toolpath-inspection-hud__pill--active' : ''}`}
              onClick={() => onChangeMode(mode)}
            >
              {modeLabel(mode)}
            </button>
          )
        })}
      </div>

      {activeMode !== 'default' && rampGradient && bounds && (
        <div className="toolpath-inspection-hud__legend">
          <span>{bounds.min}</span>
          <span
            className="toolpath-inspection-hud__ramp"
            style={{ background: rampGradient }}
            aria-hidden="true"
          />
          <span>{bounds.max}</span>
          <span className="toolpath-inspection-hud__rapid">
            <span
              className="toolpath-inspection-hud__swatch"
              style={{ background: threeHexToCssRgb(palette.three.toolpathRapid) }}
              aria-hidden="true"
            />
            {camT('cam.viewportOverlay.rapid')}
          </span>
        </div>
      )}
    </div>
  )
}
