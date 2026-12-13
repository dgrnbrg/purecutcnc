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

import type { CutDirection, Operation } from '../../types/project'
import { Select } from '../Select'
import { camT } from './camI18n'
import { OperationParameterReference } from './OperationParameterReference'

interface FinishCutDirectionFieldProps {
  operation: Pick<Operation, 'kind' | 'pocketPattern' | 'cutDirection'>
  onPatch: (patch: Partial<Operation>) => void
}

export function FinishCutDirectionField({ operation, onPatch }: FinishCutDirectionFieldProps) {
  const isFinishSurface = operation.kind === 'finish_surface'
  const fallbackDirection: CutDirection = isFinishSurface && operation.pocketPattern === 'parallel'
    ? 'either'
    : 'conventional'
  const value: CutDirection = isFinishSurface
    ? (operation.cutDirection ?? fallbackDirection)
    : (operation.cutDirection === 'climb' ? 'climb' : 'conventional')

  const options: Array<{ value: CutDirection; label: string }> = isFinishSurface
    ? [
        { value: 'either', label: camT('cam.operation.either') },
        { value: 'conventional', label: camT('cam.operation.conventional') },
        { value: 'climb', label: camT('cam.operation.climb') },
      ]
    : [
        { value: 'conventional', label: camT('cam.operation.conventional') },
        { value: 'climb', label: camT('cam.operation.climb') },
      ]

  return (
    <div className="finish-direction-fields">
      <label className="properties-field">
        <span>{camT('cam.operation.cutDirection')}</span>
        <Select<CutDirection>
          value={value}
          options={options}
          onChange={(next) => onPatch({ cutDirection: next })}
        />
        <OperationParameterReference kind="cutDirection" variant={value} />
      </label>
    </div>
  )
}

interface FinishParallelUphillSplitFieldProps {
  operation: Pick<Operation, 'finishParallelUphillSplit'>
  onPatch: (patch: Partial<Operation>) => void
}

export function FinishParallelUphillSplitField({ operation, onPatch }: FinishParallelUphillSplitFieldProps) {
  return (
    <div className="finish-direction-fields">
      <label
        className="properties-check"
        title={camT('cam.operation.finishParallelUphillSplitTooltip')}
      >
        <input
          type="checkbox"
          checked={operation.finishParallelUphillSplit ?? false}
          onChange={(event) => onPatch({ finishParallelUphillSplit: event.target.checked })}
        />
        <span>{camT('cam.operation.finishParallelUphillSplit')}</span>
      </label>
    </div>
  )
}
