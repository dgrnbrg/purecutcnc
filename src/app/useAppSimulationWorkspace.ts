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

import { useCallback, useRef, useState } from 'react'
import type { SimulationViewportHandle, SimulationViewportProps } from '../components/simulation/SimulationViewport'
import type { ToolpathResult } from '../engine/toolpaths/types'
import type { Operation, Project } from '../types/project'
import { useSimulationModel } from './useSimulationModel'
import { useVerifyModel } from './verify/useVerifyModel'

export interface UseAppSimulationWorkspaceArgs {
  project: Project
  projectKey: number
  centerTab: 'sketch' | 'preview3d' | 'simulation'
  selectedOperation: Operation | null
  selectedToolpath: ToolpathResult | null
  selectedClampId: string | null
  collidingClampIds: string[]
  zoomWindowActive: boolean
  onZoomWindowComplete: () => void
  requestToolpath: (operationId: string, purpose: 'simulation', signal?: AbortSignal) => Promise<ToolpathResult | null>
}

export interface AppSimulationWorkspace {
  simulationViewportRef: React.RefObject<SimulationViewportHandle | null>
  simulationViewportProps: SimulationViewportProps
  zoomToModel: () => void
}

export function useAppSimulationWorkspace({
  project,
  projectKey,
  centerTab,
  selectedOperation,
  selectedToolpath,
  selectedClampId,
  collidingClampIds,
  zoomWindowActive,
  onZoomWindowComplete,
  requestToolpath,
}: UseAppSimulationWorkspaceArgs): AppSimulationWorkspace {
  const [simulationDetailCells, setSimulationDetailCells] = useState(280)
  const [simulationMode, setSimulationMode] = useState<'selected' | 'visible'>('selected')
  const simulationViewportRef = useRef<SimulationViewportHandle>(null)

  const {
    simulationResult,
    simulationChainWarning,
    simulationOperationCount,
    simulationInputPending,
    simulationPlaybackInput,
    simulationSetup,
    simulationClamps,
    simulationStock,
    simulationBar,
    simulationFlatRoundBar,
  } = useSimulationModel({
    project,
    centerTab,
    simulationMode,
    simulationDetailCells,
    selectedOperation,
    selectedToolpath,
    requestToolpath,
    getGpuReplayContext: () => simulationViewportRef.current?.getGpuReplayContext?.() ?? null,
  })

  // The simulation viewport's Verify mode (issue #1269): runs only on demand.
  const verifyModel = useVerifyModel({
    project,
    selectedOperationId: selectedOperation?.id ?? null,
    detailCells: simulationDetailCells,
    requestToolpath,
  })

  const zoomToModel = useCallback(() => {
    simulationViewportRef.current?.zoomToModel()
  }, [])

  const simulationViewportProps: SimulationViewportProps = {
    operation: selectedOperation,
    simulation: simulationResult,
    isActive: centerTab === 'simulation',
    detailCells: simulationDetailCells,
    onDetailCellsChange: setSimulationDetailCells,
    isComputing: simulationInputPending,
    chainWarning: simulationChainWarning,
    mode: simulationMode,
    onModeChange: setSimulationMode,
    operationCount: simulationOperationCount,
    clamps: simulationClamps,
    bar: simulationBar,
    flatRoundBar: simulationFlatRoundBar,
    setup: simulationSetup,
    selectedClampId,
    collidingClampIds,
    origin: project.origin,
    units: project.meta.units,
    stock: simulationStock,
    stockColor: project.stock.color,
    stockHasProfile: !!project.stock.sourceFeatureId,
    zoomWindowActive: zoomWindowActive && centerTab === 'simulation',
    onZoomWindowComplete,
    playbackInput: simulationPlaybackInput,
    projectKey,
    verify: verifyModel,
  }

  return {
    simulationViewportRef,
    simulationViewportProps,
    zoomToModel,
  }
}
