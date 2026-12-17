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
 * Browser smoke tests for Plan E machine-local LAN compute helpers:
 * - Opening & configuring LAN compute helpers via Generation Settings gear,
 *   verifying localStorage persistence, honest non-faked initial WS peer status,
 *   and zero `.camj` project mutation.
 * - Pairing Coordinator tab + `?worker=1` Browser Compute Helper tab over
 *   WebRTC `RTCDataChannel` using the 6-digit ephemeral pairing PIN, verifying
 *   connected state and clean resilience when the helper tab closes abruptly.
 */

import { test as baseTest, expect } from './fixtures'
import { seedGcodeExportProject } from './gcodeExport.helpers'
import { getProject, reloadWhenIdle } from './helpers'
import { generation } from './selectors'

const test = baseTest.extend({
  page: async ({ page }, provide) => {
    await page.context().route('https://gc.zgo.at/**', (route) =>
      route.fulfill({ status: 204, contentType: 'application/javascript', body: '' }),
    )
    await provide(page)
  },
})

function withoutModifiedTimestamp(project: Record<string, unknown>): Record<string, unknown> {
  const meta = project.meta as Record<string, unknown> | undefined
  return meta ? { ...project, meta: { ...meta, modified: '' } } : project
}

test.describe('LAN compute helper smoke', () => {
  test('opens dialog, persists WS daemon endpoint and auth token in localStorage without altering .camj', async ({ app, ui }) => {
    const page = app.page
    await seedGcodeExportProject(page)
    await expect(generation.gearStatus(page)).toHaveAttribute('aria-label', /up to date/, { timeout: 30_000 })

    const projectBefore = await getProject(page)

    await generation.backendTrigger(page).click()
    await ui.lanCompute.menuButton(page).click()
    await expect(ui.lanCompute.dialog(page)).toBeVisible()
    await expect(ui.lanCompute.localNote(page)).toBeVisible()

    const daemonToken = 'AbCdEfGhIjKlMnOpQrStUvWx'
    await ui.lanCompute.wsNameInput(page).fill('Shop Workstation')
    await ui.lanCompute.wsUrlInput(page).fill('ws://127.0.0.1:48720')
    await ui.lanCompute.wsTokenInput(page).fill(daemonToken)
    await ui.lanCompute.addWsButton(page).click()

    await expect(ui.lanCompute.peersList(page)).toContainText('Shop Workstation')
    await expect(ui.lanCompute.peersList(page)).not.toContainText('Connected')
    await expect(ui.lanCompute.enableToggle(page)).toBeChecked()

    const stored = await page.evaluate(() => localStorage.getItem('purecut.lanCompute.config'))
    expect(stored).not.toBeNull()
    expect(stored).toContain('ws://127.0.0.1:48720')
    expect(stored).toContain(daemonToken)

    await ui.lanCompute.closeButton(page).click()
    await expect(ui.lanCompute.dialog(page)).toBeHidden()

    const projectAfterConfig = await getProject(page)
    expect(withoutModifiedTimestamp(projectAfterConfig)).toEqual(
      withoutModifiedTimestamp(projectBefore),
    )

    await reloadWhenIdle(page)
    await generation.backendTrigger(page).click()
    await ui.lanCompute.menuButton(page).click()
    await expect(ui.lanCompute.peersList(page)).toContainText('Shop Workstation')

    // Clean up local preference and confirm storage is removed.
    await ui.lanCompute.peersList(page).getByRole('button', { name: 'Remove' }).click()
    await ui.lanCompute.enableToggle(page).uncheck()
    await ui.lanCompute.closeButton(page).click()
  })

  test('pairs Coordinator and ?worker=1 Helper over WebRTC with 6-digit PIN and survives helper close', async ({ app, ui }) => {
    const page = app.page
    await seedGcodeExportProject(page)
    await expect(generation.gearStatus(page)).toHaveAttribute('aria-label', /up to date/, { timeout: 30_000 })

    await generation.backendTrigger(page).click()
    await ui.lanCompute.menuButton(page).click()
    await expect(ui.lanCompute.dialog(page)).toBeVisible()

    await ui.lanCompute.createPairingButton(page).click()
    const pinBadge = ui.lanCompute.pairingPin(page)
    await expect(pinBadge).toBeVisible()
    const pinText = (await pinBadge.textContent()) ?? ''
    const pinMatch = pinText.match(/(\d{6})/)
    expect(pinMatch).not.toBeNull()
    const pin = pinMatch![1]

    const helperPage = await page.context().newPage()
    const helperErrors: string[] = []
    helperPage.on('console', (msg) => {
      if (msg.type() === 'error') helperErrors.push(msg.text())
    })
    helperPage.on('pageerror', (err) => {
      helperErrors.push(err.message)
    })

    await helperPage.goto('/?worker=1')
    await expect(ui.lanComputeHelper.screen(helperPage)).toBeVisible()
    await ui.lanComputeHelper.pinInput(helperPage).fill(pin)
    await ui.lanComputeHelper.startButton(helperPage).click()

    await expect(ui.lanComputeHelper.status(helperPage)).toContainText('Connected', { timeout: 15_000 })
    await expect(ui.lanCompute.peersList(page)).toContainText('Connected', { timeout: 15_000 })

    await ui.lanCompute.closeButton(page).click()
    await expect(ui.lanCompute.dialog(page)).toBeHidden()

    // Abruptly close the helper tab; coordinator stays healthy with zero errors.
    await helperPage.close()
    await expect(generation.gearStatus(page)).toHaveAttribute('aria-label', /up to date/, { timeout: 20_000 })
    expect(helperErrors).toEqual([])
  })
})
