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

import type { FinishParallelAdaptiveStyle, Operation } from '../../types/project'
import { Select } from '../Select'
import { camT } from './camI18n'

interface FinishAdaptiveStyleFieldProps {
  operation: Pick<Operation, 'finishParallelAdaptiveStyle'>
  onPatch: (patch: Partial<Operation>) => void
}

export function FinishAdaptiveStyleField({ operation, onPatch }: FinishAdaptiveStyleFieldProps) {
  const value: FinishParallelAdaptiveStyle = operation.finishParallelAdaptiveStyle ?? 'local_infill'
  return (
    <div className="finish-adaptive-style-field">
      <label
        className="properties-field"
        title={camT('cam.operation.finishParallelAdaptiveStyleTooltip')}
      >
        <span>{camT('cam.operation.finishParallelAdaptiveStyle')}</span>
        <Select<FinishParallelAdaptiveStyle>
          value={value}
          options={[
            { value: 'local_infill', label: camT('cam.operation.finishParallelAdaptiveStyleLocalInfill') },
            { value: 'variable_pitch', label: camT('cam.operation.finishParallelAdaptiveStyleVariablePitch') },
          ]}
          onChange={(next) => onPatch({ finishParallelAdaptiveStyle: next })}
        />
      </label>
    </div>
  )
}
