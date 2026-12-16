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
 * Backward-compatible barrel re-exporting all tiled simulation replay,
 * wrapped kernel, worker pool host, and tiled Verify symbols.
 */

import { registerComputeKernel } from '../computePool/protocol'
import { SIMULATION_TILED_MULTIPLEX_KERNEL } from './simulationPoolHost'
import { REPLAY_STRIP_KERNEL } from './tiledReplayDispatch'
import { MODEL_DEVIATION_CLASSIFY_KERNEL, MODEL_DEVIATION_REGIONS_KERNEL, MODEL_TARGET_STRIP_KERNEL } from './tiledVerify'

export function registerAllSimulationKernels(): void {
  registerComputeKernel(REPLAY_STRIP_KERNEL)
  registerComputeKernel(MODEL_TARGET_STRIP_KERNEL)
  registerComputeKernel(MODEL_DEVIATION_CLASSIFY_KERNEL)
  registerComputeKernel(MODEL_DEVIATION_REGIONS_KERNEL)
  registerComputeKernel(SIMULATION_TILED_MULTIPLEX_KERNEL)
}

export {
  CrossingFinalizer, DEFERRING_CROSSINGS, assertCpuTopZAllocated, computeSimulationStats, moveIsMaterialRemoving,
  type ApplyMoveResult, type PackedReplayMoveStream, type PackedReplayTool, type ReplayWindowBounds,
} from './replayKernel'

export {
  applyMoveToGrid, applyMoveWithWindow, replayMoveStreamOnWindow,
} from './replayDispatch'

export {
  setSweepScheduleObserver, wrappedAcrossReachAngle,
  wrappedNeedsSweep, wrappedSweepSampleFractions, wrappedSweepStep,
  type SweepScheduleDerivation, type SweepScheduleObserver,
} from './wrappedReplayKernel'

export {
  DEFAULT_REPLAY_HALO_CELLS, MODEL_DEVIATION_CLASSIFY_KERNEL_ID, MODEL_DEVIATION_REGIONS_KERNEL_ID,
  MODEL_TARGET_STRIP_KERNEL_ID, SIMULATION_TILED_KERNEL_ID, SIMULATION_TILED_MULTIPLEX_KERNEL,
  TILED_REPLAY_KERNEL_ID, chooseStripSplitAxis, createSimulationWorkerSource, disposeSimulationPools,
  getDefaultSimulationWorkerSource, hasInFlightSimulationPoolBatch, planRecommendedStripCount,
  planStripPartitions, readHaloCellHeight, releaseSimulationPoolContexts, setDefaultSimulationWorkerSource,
  wrapGridIndex, type SimulationLockManager, type SimulationTiledJob, type SimulationTiledResult,
  type SimulationTiledSetup, type SimulationTiledSubKernelId, type SimulationWorkerLike,
  type SimulationWorkerSourceOptions, type StripPartition, type StripSplitAxis,
} from './simulationPoolHost'

export {
  REPLAY_STRIP_KERNEL, binMovesToStrips, tiledReplayItemsIntoGridAsync, tiledReplayItemsIntoGridSync,
  tiledSimulateReplayItemsAsync,
  type ReplayStripJob, type ReplayStripResult, type ReplayStripSetup, type TiledReplayOptions, type TiledReplayOutcome,
} from './tiledReplayDispatch'

export {
  DEV_GOUGE, DEV_INTENDED, DEV_OK, DEV_UNINTENDED,
  MODEL_DEVIATION_CLASSIFY_KERNEL, MODEL_DEVIATION_REGIONS_KERNEL, MODEL_TARGET_STRIP_KERNEL,
  classifyModelDeviationTiledAsync, classifyModelDeviationWindow, extractDeviationStripComponentsAsync,
  extractStripDeviationComponents, rasterModelTargetMeshesTiledAsync, rasterTrianglesWindow,
  type ModelDeviationClassifyJob, type ModelDeviationClassifyResult, type ModelDeviationClassifySetup,
  type ModelDeviationRegionsJob, type ModelDeviationRegionsResult, type ModelDeviationRegionsSetup,
  type ModelTargetMeshBuffer, type ModelTargetStripJob, type ModelTargetStripResult, type ModelTargetStripSetup,
  type StripDeviationComponent,
} from './tiledVerify'
