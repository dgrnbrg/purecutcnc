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

import type { FinishFeedMode, Operation, Tool } from '../../types/project'
import { useI18n } from '../../i18n/i18nContext'
import { toolpathWarningText } from '../../i18n/warningText'
import { convertLength, formatLength, parseLengthInput, type Units } from '../../utils/units'
import { Select } from '../Select'
import { camT } from './camI18n'

export type FinishFeedControlTool = Pick<Tool, 'flutes' | 'units' | 'defaultChipLoad'>

function machineMaxFeedInProjectUnits(
  machineMaxFeedMmPerMin: number | undefined,
  units: Units,
): number | undefined {
  if (machineMaxFeedMmPerMin === undefined || !Number.isFinite(machineMaxFeedMmPerMin) || machineMaxFeedMmPerMin <= 0) {
    return undefined
  }
  return convertLength(machineMaxFeedMmPerMin, 'mm', units)
}

function seedTargetChipLoad(
  operation: Pick<Operation, 'feed' | 'rpm'>,
  tool: FinishFeedControlTool | null,
  units: Units,
): number | undefined {
  if (tool?.defaultChipLoad !== undefined && Number.isFinite(tool.defaultChipLoad) && tool.defaultChipLoad > 0) {
    return convertLength(tool.defaultChipLoad, tool.units, units)
  }
  if (
    tool
    && Number.isFinite(tool.flutes)
    && tool.flutes > 0
    && Number.isFinite(operation.rpm)
    && operation.rpm > 0
    && Number.isFinite(operation.feed)
    && operation.feed > 0
  ) {
    return operation.feed / (tool.flutes * operation.rpm)
  }
  return undefined
}

function buildFinishFeedModePatch(
  operation: Pick<Operation, 'feed' | 'rpm' | 'targetChipLoad'>,
  nextMode: FinishFeedMode,
  tool: FinishFeedControlTool | null,
  units: Units,
): Partial<Operation> {
  if (nextMode !== 'chip_load') {
    return { finishFeedMode: nextMode }
  }
  if (operation.targetChipLoad !== undefined) {
    if (
      Number.isFinite(operation.targetChipLoad)
      && operation.targetChipLoad > 0
      && tool
      && tool.flutes > 0
      && operation.rpm > 0
    ) {
      return {
        finishFeedMode: 'chip_load',
        feed: operation.targetChipLoad * tool.flutes * operation.rpm,
      }
    }
    return { finishFeedMode: 'chip_load' }
  }
  const seeded = seedTargetChipLoad(operation, tool, units)
  if (seeded === undefined) {
    return { finishFeedMode: 'chip_load' }
  }
  const fromToolDefault =
    tool?.defaultChipLoad !== undefined && Number.isFinite(tool.defaultChipLoad) && tool.defaultChipLoad > 0
  return {
    finishFeedMode: 'chip_load',
    targetChipLoad: seeded,
    ...(fromToolDefault && tool && tool.flutes > 0 && operation.rpm > 0
      ? { feed: seeded * tool.flutes * operation.rpm }
      : {}),
  }
}

function buildTargetChipLoadPatch(
  nextChipLoad: number,
  operation: Pick<Operation, 'rpm'>,
  tool: Pick<Tool, 'flutes'> | null,
): Partial<Operation> {
  return {
    targetChipLoad: nextChipLoad,
    ...(tool && tool.flutes > 0 && operation.rpm > 0
      ? { feed: nextChipLoad * tool.flutes * operation.rpm }
      : {}),
  }
}

export interface FinishFeedControlsProps {
  operation: Pick<
    Operation,
    'id' | 'feed' | 'rpm' | 'finishFeedMode' | 'targetChipLoad' | 'chipLoadAllowBoost' | 'chipLoadMaxFeed'
  >
  tool: FinishFeedControlTool | null
  units: Units
  machineMaxFeedMmPerMin?: number
  onPatch: (patch: Partial<Operation>) => void
}

function formatChipLoad(value: number, units: Units): string {
  return formatLength(value, units, { maximumFractionDigits: units === 'inch' ? 5 : 4 })
}

export function FinishFeedControls({
  operation,
  tool,
  units,
  machineMaxFeedMmPerMin,
  onPatch,
}: FinishFeedControlsProps) {
  useI18n()

  const mode: FinishFeedMode = operation.finishFeedMode ?? 'fixed'
  const unitLabel = units === 'inch' ? 'in' : 'mm'
  const allowBoost = operation.chipLoadAllowBoost ?? true
  const machineMaxFeedInUnits = machineMaxFeedInProjectUnits(machineMaxFeedMmPerMin, units)
  const chipLoadValue = operation.targetChipLoad
  const displayChipLoad = chipLoadValue !== undefined && Number.isFinite(chipLoadValue) && chipLoadValue > 0
    ? formatChipLoad(chipLoadValue, units)
    : ''
  const displayMaxFeed = operation.chipLoadMaxFeed !== undefined
    && Number.isFinite(operation.chipLoadMaxFeed)
    && operation.chipLoadMaxFeed > 0
    ? formatLength(operation.chipLoadMaxFeed, units)
    : ''

  const hasValidChipLoadInputs = Boolean(
    chipLoadValue !== undefined
    && Number.isFinite(chipLoadValue)
    && chipLoadValue > 0
    && tool
    && Number.isFinite(tool.flutes)
    && tool.flutes > 0
    && Number.isFinite(operation.rpm)
    && operation.rpm > 0,
  )
  const baseFeed = hasValidChipLoadInputs && chipLoadValue !== undefined && tool
    ? chipLoadValue * tool.flutes * operation.rpm
    : 0

  function commitChipLoad(element: HTMLInputElement) {
    if (element.value.trim() === displayChipLoad) {
      element.value = displayChipLoad
      return
    }
    const parsed = parseLengthInput(element.value, units)
    if (parsed === null || !Number.isFinite(parsed) || parsed <= 0) {
      element.value = displayChipLoad
      return
    }
    if (parsed !== chipLoadValue) {
      onPatch(buildTargetChipLoadPatch(parsed, operation, tool))
    } else {
      element.value = displayChipLoad
    }
  }

  function commitMaxFeed(element: HTMLInputElement) {
    const trimmed = element.value.trim()
    if (trimmed === '') {
      if (operation.chipLoadMaxFeed !== undefined) {
        onPatch({ chipLoadMaxFeed: undefined })
      }
      return
    }
    if (trimmed === displayMaxFeed) {
      element.value = displayMaxFeed
      return
    }
    const parsed = parseLengthInput(trimmed, units)
    if (parsed === null || !Number.isFinite(parsed) || parsed <= 0) {
      element.value = displayMaxFeed
      return
    }
    if (parsed !== operation.chipLoadMaxFeed) {
      onPatch({ chipLoadMaxFeed: parsed })
    } else {
      element.value = displayMaxFeed
    }
  }

  return (
    <div className="finish-feed-controls">
      <label
        className="properties-field"
        title={camT('cam.operation.finishFeedModeTooltip')}
      >
        <span>{camT('cam.operation.finishFeedMode')}</span>
        <Select<FinishFeedMode>
          value={mode}
          options={[
            { value: 'fixed', label: camT('cam.operation.finishFeedModeFixed') },
            { value: 'engagement', label: camT('cam.operation.finishFeedModeEngagement') },
            { value: 'chip_load', label: camT('cam.operation.finishFeedModeChipLoad') },
          ]}
          onChange={(nextMode) => onPatch(buildFinishFeedModePatch(operation, nextMode, tool, units))}
        />
      </label>

      {mode === 'chip_load' ? (
        <>
          <label
            className="properties-field"
            title={camT('cam.operation.targetChipLoadTooltip')}
          >
            <span>{camT('cam.operation.targetChipLoad', { units: unitLabel })}</span>
            <input
              key={`${operation.id}-fz-${displayChipLoad}`}
              type="text"
              inputMode="decimal"
              defaultValue={displayChipLoad}
              spellCheck={false}
              onBlur={(event) => commitChipLoad(event.currentTarget)}
              onKeyDown={(event) => {
                if (event.key === 'Enter') {
                  event.currentTarget.blur()
                  return
                }
                if (event.key === 'Escape') {
                  event.currentTarget.value = displayChipLoad
                  event.currentTarget.blur()
                }
              }}
            />
          </label>
          {hasValidChipLoadInputs && tool ? (
            <span className="properties-hint">
              {camT('cam.operation.targetChipLoadBaseFeed', {
                feed: formatLength(baseFeed, units),
                units: unitLabel,
                flutes: tool.flutes,
                rpm: operation.rpm,
              })}
            </span>
          ) : (
            <span className="cam-field-note" role="alert">
              {toolpathWarningText({ code: 'finishChipLoadInvalid' })}
            </span>
          )}

          <label
            className="properties-check"
            title={camT('cam.operation.chipLoadAllowBoostTooltip')}
          >
            <input
              type="checkbox"
              checked={allowBoost}
              onChange={(event) => onPatch({ chipLoadAllowBoost: event.target.checked })}
            />
            <span>{camT('cam.operation.chipLoadAllowBoost')}</span>
          </label>

          {allowBoost || operation.chipLoadMaxFeed !== undefined ? (
            <label
              className="properties-field"
              title={camT('cam.operation.chipLoadMaxFeedTooltip')}
            >
              <span>{camT('cam.operation.chipLoadMaxFeed', { units: unitLabel })}</span>
              <input
                key={`${operation.id}-max-feed-${displayMaxFeed}`}
                type="text"
                inputMode="decimal"
                defaultValue={displayMaxFeed}
                placeholder={
                  machineMaxFeedInUnits !== undefined
                    ? camT('cam.operation.chipLoadMaxFeedMachineDefault', {
                        value: formatLength(machineMaxFeedInUnits, units),
                        units: unitLabel,
                      })
                    : camT('cam.operation.chipLoadMaxFeedPlaceholder')
                }
                spellCheck={false}
                onBlur={(event) => commitMaxFeed(event.currentTarget)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter') {
                    event.currentTarget.blur()
                    return
                  }
                  if (event.key === 'Escape') {
                    event.currentTarget.value = displayMaxFeed
                    event.currentTarget.blur()
                  }
                }}
              />
            </label>
          ) : null}

          {allowBoost && operation.chipLoadMaxFeed === undefined && machineMaxFeedInUnits === undefined ? (
            <span className="cam-field-note" role="status">
              {toolpathWarningText({ code: 'chipLoadBoostNeedsMaxFeed' })}
            </span>
          ) : null}
        </>
      ) : null}
    </div>
  )
}
