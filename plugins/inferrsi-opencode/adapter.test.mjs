import assert from 'node:assert/strict'
import { test } from 'node:test'
import { execFileSync } from 'node:child_process'
import { chmodSync, mkdtempSync, rmdirSync, unlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { InferRSI } from './inferrsi.js'

const context = { directory: process.cwd(), abort: new AbortController().signal }
const { tool, config } = await InferRSI()
const task = name => tool.inferrsi_task.execute({ task: name }, context)
const find = query => tool.inferrsi_find.execute({ query }, context)

test('register without overriding a project command', async () => {
  const cfg = {}
  await config(cfg)
  assert.match(cfg.command.inferrsi.template, /\$ARGUMENTS/)
  cfg.command.inferrsi.template = 'custom'
  await config(cfg)
  assert.equal(cfg.command.inferrsi.template, 'custom')
})

test('installed release smoke', { skip: !process.env.INFERRSI_SMOKE }, async () => {
  const cli = (...args) => JSON.parse(execFileSync(process.env.INFERRSI_BIN || 'inferrsi', args))
  const tasks = JSON.parse(await task())
  assert.deepEqual(tasks.map(t => t.name), cli('knowledge', 'find').tasks.map(t => t.name))
  assert.equal(tasks.length, 7)
  for (const { name } of tasks) assert.equal(await task(name), cli('read', '--task', name).instructions)
  const expected = cli('find', '--no-external', '--json', '--limit', '5', '--', 'KV cache')
  assert.ok(expected.items.length)
  const hits = JSON.parse(await find('KV cache'))
  assert.deepEqual(hits.items.map(i => i.read_args), expected.items.map(i => i.read_args))
  assert.equal(hits.knowledge_generation, expected.knowledge_generation)
})

test('offline CLI boundary', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'inferrsi-cli-'))
  const bin = join(dir, 'fixture')
  const env = { ...process.env }
  t.after(() => { process.env = env })
  process.env.INFERRSI_BIN = bin
  await assert.rejects(task(), /not found/)
  process.env.INFERRSI_KNOWLEDGE_GENERATION = 'alternate'
  process.env.PYTHONPATH = 'alternate'
  writeFileSync(bin, `#!/usr/bin/env node
const args = process.argv.slice(2)
const generation = 'sha256:' + 'a'.repeat(64)
const send = data => console.log(JSON.stringify(data))
if (process.env.INFERRSI_KNOWLEDGE_GENERATION || process.env.PYTHONPATH) process.exit(3)
if (args.join(' ') === '--version') console.log(process.env.FAKE_VERSION || '0.4.18')
else if (args.join(' ') === 'knowledge find') send({knowledge_generation:generation, tasks:[{name:'task-new',ref:'package:new'}]})
else if (args.join(' ') === 'read --task task-new') send({name:'task-new', instructions:'complete procedure'})
else if (args.length !== 7 || args.slice(0,-1).join(' ') !== 'find --no-external --json --limit 5 --') process.exit(4)
else if (args[6] === 'failure') { send({error:'record_busy'}); process.exitCode = 2 }
else if (args[6] === 'bad') console.log('not JSON')
else if (args[6] === 'empty') send({knowledge_generation:generation, no_match:true, items:[]})
else send({knowledge_generation:generation, no_match:false, items:[{
  knowledge_generation:generation, source_location:args[6] === 'redirect' ? 'checkout' : 'installed',
  open_argv:['never-execute'], read_args:['read',args[6],'--revision',generation]}]})
`)
  t.after(() => { unlinkSync(bin); rmdirSync(dir) })
  chmodSync(bin, 0o700)
  process.env.FAKE_VERSION = '0.4.17'
  await assert.rejects(task(), /0\.4\.18/)
  delete process.env.FAKE_VERSION
  assert.equal(await task('task-new'), 'complete procedure')
  await assert.rejects(task('task-other'), /unknown_task/)
  await assert.rejects(find(' '))
  await assert.rejects(find('failure'), /failed \(2\): record_busy/)
  await assert.rejects(find('bad'), /Invalid JSON/)
  await assert.rejects(find('redirect'), /pinned local/)
  assert.equal(JSON.parse(await find('empty')).no_match, true)
  for (const flag of ['--external-source', '--catalog', '--public-sources', '--checkout']) {
    const [hit] = JSON.parse(await find(flag)).items
    assert.equal(hit.read_args[1], flag)
    assert.equal(hit.open_argv, undefined)
  }
})
