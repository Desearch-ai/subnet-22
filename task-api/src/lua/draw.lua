-- Deals the ready tasks round-robin, in a random order, among the hotkeys that asked recently and have room.
local ready, wants, want, assigned = KEYS[1], KEYS[2], KEYS[3], KEYS[4]
local now, window, keep, prefix, kind = tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[3]), ARGV[4], ARGV[5]
math.randomseed(tonumber(ARGV[6]))
local owner = assigned .. ':to'
local function personal(hk) return prefix .. hk end
local function inflight(hk) if kind == 'crawl' then return 'inflight:' .. hk end return 'inflight:' .. kind .. ':' .. hk end

for _, task_id in ipairs(redis.call('ZRANGEBYSCORE', assigned, '-inf', now - keep)) do
  local hk = redis.call('HGET', owner, task_id)
  redis.call('ZREM', assigned, task_id)
  redis.call('HDEL', owner, task_id)
  if hk then
    local rank = redis.call('ZSCORE', personal(hk), task_id)
    if rank then
      redis.call('ZREM', personal(hk), task_id)
      if redis.call('EXISTS', 'task:' .. task_id) == 1 then redis.call('ZADD', ready, rank, task_id) end
    end
  end
end

redis.call('ZREMRANGEBYSCORE', wants, '-inf', now - window)
local hks = redis.call('ZRANGE', wants, 0, -1)
if #hks == 0 then return 0 end
for i = #hks, 2, -1 do
  local j = math.random(i)
  hks[i], hks[j] = hks[j], hks[i]
end
local room = {}
for _, hk in ipairs(hks) do
  local budget, count = string.match(redis.call('HGET', want, hk) or '0|0', '(%d+)|(%d+)')
  local free = tonumber(budget) - redis.call('SCARD', inflight(hk)) - redis.call('ZCARD', personal(hk))
  room[hk] = math.max(0, math.min(tonumber(count), free))
end

local tasks = redis.call('ZRANGE', ready, 0, -1, 'WITHSCORES')
local given, turn = 0, 0
for t = 1, #tasks, 2 do
  local task_id, rank = tasks[t], tasks[t + 1]
  local placed = false
  for _ = 1, #hks do
    turn = turn % #hks + 1
    local hk = hks[turn]
    if room[hk] > 0 and redis.call('SISMEMBER', 'holders:' .. task_id, hk) == 0 then
      redis.call('ZREM', ready, task_id)
      redis.call('ZADD', personal(hk), rank, task_id)
      redis.call('ZADD', assigned, now, task_id)
      redis.call('HSET', owner, task_id, hk)
      room[hk] = room[hk] - 1
      given = given + 1
      placed = true
      break
    end
  end
  if not placed then
    local any = false
    for _, left in pairs(room) do if left > 0 then any = true break end end
    if not any then break end
  end
end
return given
