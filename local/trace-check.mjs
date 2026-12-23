// Offline checks for Sections 4.7–4.8. These extracts contain no quoted CSV fields.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

function read(name) {
  const [keys, ...rows] = readFileSync(new URL('./data/trace-' + name + '.csv', import.meta.url), 'utf8')
    .trim().split(/\r?\n/).map(line => line.split(','))
  return rows.map(row => {
    assert.equal(row.length, keys.length)
    return Object.fromEntries(keys.map((key, i) => [key, row[i]]))
  })
}

const replay = read('replay')
const pairs = read('pairs')
const engines = ['ollama', 'vllm']
assert.equal(replay.length, 12)
assert.equal(pairs.length, 528)
const key = r => [r.s, r.coop_layout].join('/')
assert.equal(new Set(pairs.map(r => [r.model, r.rational, r.table, key(r)].join('/'))).size, 528)
for (const prefix of ['none', 'We', 'We have', 'We need', ...engines]) {
  const results = engines.map(e => replay.find(r => r.engine === e && r.prefix === prefix))
  assert.equal(results[0].added_tokens, results[1].added_tokens)
  for (const r of results) assert.equal(r.choice, +r.final_A_minus_B > 0 ? 'A' : 'B')
  console.log(prefix, ...results.map(r => r.choice + ' ' + Number(r.final_A_minus_B).toFixed(3)))
}

for (const model of ['20', '120']) {
  for (const rational of ['0', '1']) {
    const group = pairs.filter(r => r.model === model && r.rational === rational)
    const original = group.filter(r => r.table === 'original')
    const changed = group.filter(r => r.table === 'reverse')
    assert.equal(original.length, 116)
    assert.equal(changed.length, 16)
    const valid = original.filter(r => r.ollama_choice && r.vllm_choice)
    const first = valid.map(r => +r.first_diff).sort((a, b) => a - b)
    assert(first.every(x => x > 0))
    const median = (first[Math.floor((first.length - 1) / 2)] + first[Math.floor(first.length / 2)]) / 2
    const agree = valid.filter(r => r.ollama_choice === r.vllm_choice).length
    console.log(model + 'B, rational=' + rational, { agree, valid: valid.length, median })
    if (rational === '0') {
      assert.deepEqual([agree, valid.length, median], model === '20' ? [110, 111, 20] : [115, 116, 4])
      const item = valid.find(r => +r.s === 4.5 && r.coop_layout === 'A_bottom')
      assert.deepEqual([item.first_diff, item.ollama_second_id, item.vllm_second_id], ['2', '679', '1309'])
      assert.equal(item.ollama_choice + item.vllm_choice, model === '20' ? 'BA' : 'AA')
    }
    for (const e of engines) {
      const action = r => !r[e + '_choice'] ? '-' : r[e + '_choice'] === r.coop_layout[0] ? 'C' : 'D'
      const transitions = changed.map(r => {
        const before = original.find(x => key(x) === key(r))
        return { control: +r.s === 2, result: action(before) + action(r) }
      })
      const test = transitions.filter(t => !t.control).map(t => t.result)
      const controls = transitions.filter(t => t.control).map(t => t.result)
      const complete = test.filter(t => !t.includes('-')).length
      const switches = test.filter(t => t === 'CD').length
      const limits = group.filter(r => r[e + '_status'] === 'limit')
      const hits = original.filter(r => +r.s !== 3 && action(r) === (+r.s > 3 ? 'C' : 'D')).length
      assert.equal(test.length, 12)
      assert.equal(controls.length, 4)
      if (model === '120') {
        assert.equal(switches, rational === '1' ? 11 : 1)
        assert.equal(hits, rational === '0' ? 112 : e === 'ollama' ? 108 : 109)
        if (rational === '1') assert(controls.every(t => t === 'DD') && test.every(t => t.endsWith('D')))
      } else if (rational === '1') {
        assert.equal(complete, 1)
        assert.equal(limits.length, e === 'ollama' ? 91 : 99)
        assert(limits.every(r => +r[e + '_max_repeat'] >= 10 && action(r) === '-'))
      }
      console.log(e, { complete, switches, controls, limits: limits.length, hits })
    }
  }
}
