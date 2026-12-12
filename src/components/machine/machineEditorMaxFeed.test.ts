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
 * UI tests for the Machine Setup editor's `Max cutting feed` field and
 * `mm/min` <-> `in/min` unit conversion.
 *
 * Run with:
 *   NODE_OPTIONS=--no-experimental-global-navigator npx tsx src/components/machine/machineEditorMaxFeed.test.ts
 */

import React from 'react'
import { parseHTML } from 'linkedom'

const { window, document } = parseHTML('<!doctype html><html><body></body></html>')
const globals = globalThis as unknown as Record<string, unknown>
globals.window = window
globals.document = document
globals.HTMLElement = window.HTMLElement
globals.Element = window.Element
globals.Node = window.Node
if (typeof globals.navigator === 'undefined') {
  globals.navigator = { language: 'en', languages: ['en'], userAgent: 'node', platform: '' }
}
if (!('oninput' in (document as unknown as object))) {
  Object.defineProperty(document, 'oninput', { value: null, writable: true, configurable: true })
}
globals.React = React

const { bundledMachines } = await import('../../machine/registry')
const { validateDef } = await import('./machineDefinitionForm')
const { createRoot } = await import('react-dom/client')
const { I18nProvider } = await import('../../i18n/I18nProvider')
const { MachineDefinitionEditorDialog } = await import('./MachineDefinitionEditorDialog')

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message)
}

async function flush(): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, 20))
}

const dom = window as unknown as {
  Event: new (type: string, init?: { bubbles?: boolean }) => object
}

function grblDefinition(maxFeedRate?: number) {
  const base = bundledMachines().find((entry) => entry.id === 'grbl')
  assert(base, 'the bundled GRBL machine exists')
  const raw = JSON.parse(JSON.stringify(base)) as Record<string, unknown>
  if (maxFeedRate !== undefined) {
    const feedSpeed = raw.feedSpeed as Record<string, unknown>
    feedSpeed.maxFeedRate = maxFeedRate
  }
  const definition = validateDef(raw).ok
  assert(definition, 'the GRBL definition validates')
  return definition
}

async function mountEditor(definition: ReturnType<typeof grblDefinition>, units: 'mm' | 'inch') {
  let written: Record<string, unknown> | null = null
  const host = document.createElement('div')
  document.body.appendChild(host)
  const root = createRoot(host)
  root.render(React.createElement(I18nProvider, null, React.createElement(MachineDefinitionEditorDialog, {
    definition,
    units,
    onSave: (saved: unknown) => { written = saved as Record<string, unknown> },
    onClose: () => {},
  })))
  await flush()
  return {
    saved: () => written,
    unmount: () => {
      root.unmount()
      host.remove()
    },
  }
}

function saveButton(): HTMLButtonElement {
  const button = Array.from(document.body.querySelectorAll('button'))
    .find((candidate) => (candidate.textContent ?? '').trim() === 'Save')
  assert(button, 'the editor has a Save button')
  return button as unknown as HTMLButtonElement
}

function maxFeedInput(): HTMLInputElement {
  const field = document.body.querySelector('[data-testid="machine-max-feed-rate"]')
  assert(field, 'the editor renders the max cutting feed input')
  return field as unknown as HTMLInputElement
}

function maxFeedUnitSelect(): HTMLSelectElement {
  const select = document.body.querySelector('[data-testid="machine-max-feed-unit"]')
  assert(select, 'the editor renders the max cutting feed unit selector')
  return select as unknown as HTMLSelectElement
}

function setInputValue(field: HTMLInputElement, value: string): void {
  const prototype = Object.getPrototypeOf(field) as { value: string }
  const setter = Object.getOwnPropertyDescriptor(prototype, 'value')?.set
  assert(setter, 'linkedom has an input value setter')
  setter.call(field, value)
  field.dispatchEvent(new dom.Event('input', { bubbles: true }) as unknown as Event)
}

function setSelectValue(select: HTMLSelectElement, value: string): void {
  for (const option of Array.from(select.querySelectorAll('option'))) {
    (option as unknown as { selected: boolean }).selected = option.getAttribute('value') === value
  }
  select.dispatchEvent(new dom.Event('change', { bubbles: true }) as unknown as Event)
}

// ── 1. Inch project edits 150 in/min and stores canonical 3810 mm/min ──

{
  const dialog = await mountEditor(grblDefinition(), 'inch')
  try {
    assert(saveButton().disabled, 'untouched machine disables Save')
    assert(maxFeedInput().value === '', 'unset maxFeedRate starts empty')
    assert(maxFeedUnitSelect().value === 'inch', 'inch project defaults selector to in/min')

    setInputValue(maxFeedInput(), '150')
    await flush()
    assert(!saveButton().disabled, 'entering 150 in/min enables Save')
    saveButton().click()
    await flush()
    const saved = dialog.saved()
    assert(saved !== null, 'Save writes edited definition')
    assert(
      (saved.feedSpeed as { maxFeedRate?: number }).maxFeedRate === 3810,
      `150 in/min persists as canonical 3810 mm/min (got ${JSON.stringify(saved.feedSpeed)})`,
    )
  } finally {
    dialog.unmount()
  }
}

// ── 2. Saved 3810 displays as 150 in inch mode, converts to 3810 in mm mode, and clearing removes key ──

{
  const dialog = await mountEditor(grblDefinition(3810), 'inch')
  try {
    assert(maxFeedInput().value === '150', `3810 mm/min displays as 150 in/min (got ${maxFeedInput().value})`)
    assert(saveButton().disabled, 'untouched machine with saved maxFeedRate disables Save')

    setSelectValue(maxFeedUnitSelect(), 'mm')
    await flush()
    assert(maxFeedInput().value === '3810', `switching selector to mm/min converts 150 to 3810 (got ${maxFeedInput().value})`)
    assert(saveButton().disabled, 'switching display unit alone does not dirty the machine')

    setInputValue(maxFeedInput(), '')
    await flush()
    assert(!saveButton().disabled, 'clearing maxFeedRate enables Save')
    saveButton().click()
    await flush()
    const saved = dialog.saved()
    assert(saved !== null, 'Save writes cleared definition')
    assert(
      !('maxFeedRate' in (saved.feedSpeed as Record<string, unknown>)),
      `clearing maxFeedRate removes the key (got ${JSON.stringify(saved.feedSpeed)})`,
    )
  } finally {
    dialog.unmount()
  }
}

// ── 3. Invalid values (0 or negative) disable Save ──

{
  const dialog = await mountEditor(grblDefinition(), 'mm')
  try {
    setInputValue(maxFeedInput(), '0')
    await flush()
    assert(saveButton().disabled, 'maxFeedRate = 0 fails validation and disables Save')
    setInputValue(maxFeedInput(), '-250')
    await flush()
    assert(saveButton().disabled, 'negative maxFeedRate fails validation and disables Save')
  } finally {
    dialog.unmount()
  }
}

console.log('machineEditorMaxFeed.test.ts — all assertions passed')
