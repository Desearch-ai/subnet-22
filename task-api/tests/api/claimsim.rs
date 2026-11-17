//! Claim fairness under attack: `SIM_MODE=flood cargo test --release --test api claimsim -- --ignored --nocapture`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use desearch::hotkey::{auth_headers, Hotkey};
use rand::Rng;
use serde_json::{json, Value};
use task_api::janitor;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::watch;

use crate::harness::{Harness, ADMIN};

fn pick(low: f64, high: f64) -> f64 {
    rand::thread_rng().gen_range(low..high)
}

fn env(name: &str, default: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

struct Tally {
    tasks: AtomicU64,
    claims: AtomicU64,
    limited: AtomicU64,
    empty: AtomicU64,
}

impl Tally {
    fn new() -> Arc<Tally> {
        Arc::new(Tally { tasks: 0.into(), claims: 0.into(), limited: 0.into(), empty: 0.into() })
    }
}

fn signed_request(hotkey: &Hotkey, addr: &str, body: &[u8]) -> Vec<u8> {
    signed_post(hotkey, addr, "/v1/tasks/claim", body)
}

fn signed_post(hotkey: &Hotkey, addr: &str, path: &str, body: &[u8]) -> Vec<u8> {
    let nonce = format!("{:032x}", rand::random::<u128>());
    let mut head = format!("POST {path} HTTP/1.1\r\nhost: {addr}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n", body.len());
    for (name, value) in auth_headers(hotkey, "POST", path, body, desearch::time::now() as i64, &nonce) {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("\r\n");
    let mut bytes = head.into_bytes();
    bytes.extend_from_slice(body);
    bytes
}

async fn read_answer(mut stream: TcpStream) -> Value {
    let mut raw = Vec::new();
    let _ = stream.read_to_end(&mut raw).await;
    let text = String::from_utf8_lossy(&raw);
    text.split("\r\n\r\n").nth(1).and_then(|b| serde_json::from_str(b).ok()).unwrap_or(Value::Null)
}

fn count(tally: &Tally, answer: &Value, live: bool) {
    if !live {
        return;
    }
    tally.claims.fetch_add(1, Ordering::Relaxed);
    let got = answer["tasks"].as_array().map_or(0, Vec::len) as u64;
    tally.tasks.fetch_add(got, Ordering::Relaxed);
    match answer["refusal"]["code"].as_str() {
        Some("RATE_LIMITED") => drop(tally.limited.fetch_add(1, Ordering::Relaxed)),
        Some("QUEUE_EMPTY") => drop(tally.empty.fetch_add(1, Ordering::Relaxed)),
        _ => {}
    }
}

async fn claim_once(hotkey: &Hotkey, addr: &str, want: i64) -> Value {
    let body = json!({"count": want}).to_string().into_bytes();
    let request = signed_request(hotkey, addr, &body);
    let Ok(mut stream) = TcpStream::connect(addr).await else { return Value::Null };
    if stream.write_all(&request).await.is_err() {
        return Value::Null;
    }
    read_answer(stream).await
}

/// A claim sent all but its last byte, kept open until fired.
struct Staged {
    key: usize,
    at: Instant,
    stream: TcpStream,
    last: u8,
}

async fn stage(hotkey: &Hotkey, key: usize, addr: &str, want: i64) -> Option<Staged> {
    let body = json!({"count": want}).to_string().into_bytes();
    let mut stream = TcpStream::connect(addr).await.ok()?;
    stream.set_nodelay(true).ok();
    let request = signed_request(hotkey, addr, &body);
    let (head, last) = request.split_at(request.len() - 1);
    stream.write_all(head).await.ok()?;
    Some(Staged { key, at: Instant::now(), stream, last: last[0] })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore]
async fn claimsim() {
    let mode = std::env::var("SIM_MODE").unwrap_or_else(|_| "same".into());
    let seconds = env("SIM_SECONDS", 150.0);
    let warmup = env("SIM_WARMUP", 70.0);
    let honest_n = env("SIM_HONEST", 40.0) as usize;
    let sybil_n = env("SIM_SYBIL", 40.0) as usize;
    let per_minute = env("SIM_TASKS_PER_MIN", 390.0);
    let h = Harness::with(|s| {
        s.poll_rate = 0.5;
        s.release_spread = 60.0;
        s.task_urls = env("SIM_TASK_URLS", 1.0) as usize;
        s.claim_ttl = 3600.0;
        s.check_share = 0.0;
        s.queue_target = 100_000;
        s.reads_per_minute = 120;
        s.fair_draw = env("SIM_FAIR", 0.0) == 1.0;
        s.log_reads_per_minute = 60;
    })
    .await;
    let addr = h.url.trim_start_matches("http://").to_string();
    let honest: Vec<Hotkey> = (0..honest_n).map(|i| Hotkey::from_uri(&format!("//SimHonest{i}")).unwrap()).collect();
    let sybil: Vec<Hotkey> = (0..sybil_n).map(|i| Hotkey::from_uri(&format!("//SimSybil{i}")).unwrap()).collect();
    let keys: Vec<String> = honest.iter().chain(&sybil).map(Hotkey::ss58).collect();
    h.state
        .db
        .run(move |conn| {
            for key in &keys {
                conn.execute("INSERT OR REPLACE INTO miners (hotkey, pool, budget) VALUES (?, 'crawl', 100)", [key])?;
            }
            Ok(())
        })
        .await
        .unwrap();

    let (stop_tx, stop_rx) = watch::channel(false);
    let janitor_task = tokio::spawn(janitor::run(h.state.clone(), stop_rx));
    let done = Arc::new(AtomicBool::new(false));
    let start = Instant::now();
    let live = move || start.elapsed().as_secs_f64() >= warmup;

    let feeder = {
        let (admin, done, addr) = (Hotkey::from_uri(ADMIN).unwrap(), done.clone(), addr.clone());
        tokio::spawn(async move {
            let mut n = 0usize;
            let task_urls = env("SIM_TASK_URLS", 1.0) as usize;
            let pad = "x".repeat(env("SIM_URL_PAD", 0.0) as usize);
            let per_pass = (per_minute / 12.0).round() as usize * task_urls;
            while !done.load(Ordering::Relaxed) {
                let urls: Vec<Value> = (n..n + per_pass).map(|i| json!({"host": format!("h{i}.example"), "url": format!("https://h{i}.example/p/{pad}")})).collect();
                n += per_pass;
                let body = json!({"urls": urls}).to_string().into_bytes();
                if let Ok(mut stream) = TcpStream::connect(&addr).await {
                    if stream.write_all(&signed_post(&admin, &addr, "/v1/admin/enqueue", &body)).await.is_ok() {
                        let _ = read_answer(stream).await;
                    }
                }
                tokio::time::sleep(Duration::from_secs(5)).await;
            }
        })
    };

    let (honest_tally, sybil_tally) = (Tally::new(), Tally::new());
    let mut workers = Vec::new();
    for key in honest {
        let (addr, tally, done) = (addr.clone(), honest_tally.clone(), done.clone());
        workers.push(tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(pick(0.0, 2000.0) as u64)).await;
            while !done.load(Ordering::Relaxed) {
                let answer = claim_once(&key, &addr, 5).await;
                count(&tally, &answer, live());
                let pause = 2.0 * pick(0.9, 1.1);
                tokio::time::sleep(Duration::from_secs_f64(pause)).await;
            }
        }));
    }

    let sybil = Arc::new(sybil);
    match mode.as_str() {
        "same" | "flood" => {
            let gap = if mode == "flood" { 1.0 / env("SIM_FLOOD_PER_KEY", 16.0) } else { 2.0 };
            for i in 0..sybil.len() {
                let (addr, tally, done, sybil) = (addr.clone(), sybil_tally.clone(), done.clone(), sybil.clone());
                workers.push(tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(pick(0.0, 2000.0) as u64)).await;
                    while !done.load(Ordering::Relaxed) {
                        let (addr2, tally2, sybil2) = (addr.clone(), tally.clone(), sybil.clone());
                        tokio::spawn(async move {
                            let answer = claim_once(&sybil2[i], &addr2, 50).await;
                            count(&tally2, &answer, live());
                        });
                        tokio::time::sleep(Duration::from_secs_f64(gap * pick(0.9, 1.1))).await;
                    }
                }));
            }
        }
        "watch" | "lastbyte" | "oracle" => {
            // Watches the public queue depth and spends each key's 5-per-window allowance only when tasks wait.
            let (addr, tally, done, sybil) = (addr.clone(), sybil_tally.clone(), done.clone(), sybil.clone());
            let watch_gap = if mode == "oracle" { 0.002 } else { 1.0 / env("SIM_WATCH_PER_S", 12.0) };
            let burst = env("SIM_BURST", 8.0) as usize;
            let http = reqwest::Client::new();
            let room = format!("{}/v1/room", h.url);
            let staged_mode = mode != "watch";
            let oracle = mode == "oracle";
            let (redis, ready) = (h.redis.clone(), h.state.crawl.ready.clone());
            workers.push(tokio::spawn(async move {
                let mut used: HashMap<usize, (i64, u32)> = HashMap::new();
                let mut pool: Vec<Staged> = Vec::new();
                let mut next = 0usize;
                while !done.load(Ordering::Relaxed) {
                    if staged_mode {
                        pool.retain(|s| s.at.elapsed() < Duration::from_secs(40));
                        let mut tries = 0;
                        while pool.len() < burst * 2 && tries < sybil.len() {
                            tries += 1;
                            next = (next + 1) % sybil.len();
                            if pool.iter().any(|s| s.key == next) {
                                continue;
                            }
                            if let Some(s) = stage(&sybil[next], next, &addr, 50).await {
                                pool.push(s);
                            }
                        }
                    }
                    let depth = if oracle {
                        redis::cmd("ZCARD").arg(&ready).query_async::<i64>(&mut redis.clone()).await.unwrap_or(0)
                    } else {
                        match http.get(&room).send().await {
                            Ok(r) => r.json::<Value>().await.ok().and_then(|v| v["queue"].as_i64()).unwrap_or(0),
                            Err(_) => 0,
                        }
                    };
                    if depth > 0 {
                        let window = (desearch::time::now() / 10.0).floor() as i64;
                        let mut allowed = |k: usize| {
                            let e = used.entry(k).or_insert((window, 0));
                            if e.0 != window {
                                *e = (window, 0);
                            }
                            if e.1 >= 5 {
                                return false;
                            }
                            e.1 += 1;
                            true
                        };
                        if staged_mode {
                            let mut keep = Vec::new();
                            let mut fired = 0;
                            for mut s in pool.drain(..) {
                                if fired < burst && allowed(s.key) {
                                    fired += 1;
                                    let (tally, last) = (tally.clone(), s.last);
                                    tokio::spawn(async move {
                                        if s.stream.write_all(&[last]).await.is_ok() {
                                            let answer = read_answer(s.stream).await;
                                            count(&tally, &answer, live());
                                        }
                                    });
                                } else {
                                    keep.push(s);
                                }
                            }
                            pool = keep;
                        } else {
                            let mut fired = 0;
                            for _ in 0..sybil.len() {
                                next = (next + 1) % sybil.len();
                                if fired >= burst || !allowed(next) {
                                    continue;
                                }
                                fired += 1;
                                let (addr, tally, sybil, i) = (addr.clone(), tally.clone(), sybil.clone(), next);
                                tokio::spawn(async move {
                                    let answer = claim_once(&sybil[i], &addr, 50).await;
                                    count(&tally, &answer, live());
                                });
                            }
                        }
                    }
                    tokio::time::sleep(Duration::from_secs_f64(watch_gap)).await;
                }
            }));
        }
        "probe" => {
            // Feels each release as a Redis stall in its own unlimited HEAD probes, learns the beat, and lands staged claims just before the next one.
            let (addr, tally, done, sybil) = (addr.clone(), sybil_tally.clone(), done.clone(), sybil.clone());
            let lead = env("SIM_LEAD_MS", 3.0) / 1000.0;
            let burst = env("SIM_BURST", 2.0) as usize;
            let probes = env("SIM_PROBES", 4.0) as usize;
            let spike_ms = env("SIM_SPIKE_MS", 4.0);
            let events = Arc::new(std::sync::Mutex::new(Vec::<f64>::new()));
            let via_claims = std::env::var("SIM_PROBE_VIA").is_ok_and(|v| v == "claim");
            // Probing by claims spends the first half of the keys' allowance; the rest fire.
            let probe_keys: Vec<usize> = if via_claims { (0..sybil.len() / 2).collect() } else { Vec::new() };
            let fire_from = if via_claims { sybil.len() / 2 } else { 0 };
            for p in 0..probes {
                let (url, events, done) = (format!("{}/v1/room", h.url), events.clone(), done.clone());
                let mine: Vec<usize> = probe_keys.iter().copied().filter(|k| k % probes == p).collect();
                let (sybil, addr, tally) = (sybil.clone(), addr.clone(), sybil_tally.clone());
                workers.push(tokio::spawn(async move {
                    let http = reqwest::Client::new();
                    let mut recent: Vec<f64> = Vec::new();
                    let mut turn = 0usize;
                    while !done.load(Ordering::Relaxed) {
                        let sent = Instant::now();
                        if via_claims {
                            if mine.is_empty() {
                                break;
                            }
                            turn = (turn + 1) % mine.len();
                            let answer = claim_once(&sybil[mine[turn]], &addr, 50).await;
                            count(&tally, &answer, live());
                            if answer["refusal"]["code"] == "RATE_LIMITED" {
                                tokio::time::sleep(Duration::from_millis(20)).await;
                                continue;
                            }
                        } else if http.head(&url).send().await.is_err() {
                            continue;
                        }
                        let ms = sent.elapsed().as_secs_f64() * 1000.0;
                        recent.push(ms);
                        if recent.len() > 200 {
                            recent.remove(0);
                        }
                        let mut sorted = recent.clone();
                        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        let median = sorted[sorted.len() / 2];
                        if recent.len() > 50 && ms > median + spike_ms {
                            let start = desearch::time::now() - (ms - median) / 1000.0;
                            let mut ev = events.lock().unwrap();
                            if ev.last().is_none_or(|last| start - last > 0.3) {
                                ev.push(start);
                            }
                        }
                    }
                }));
            }
            let detected = events.clone();
            workers.push(tokio::spawn(async move {
                let mut used: HashMap<usize, (i64, u32)> = HashMap::new();
                let mut pool: Vec<Staged> = Vec::new();
                let mut next = fire_from;
                let mut fired_for = 0.0f64;
                while !done.load(Ordering::Relaxed) {
                    pool.retain(|s| s.at.elapsed() < Duration::from_secs(40));
                    let mut tries = 0;
                    while pool.len() < burst * 3 && tries < sybil.len() {
                        tries += 1;
                        next = fire_from + (next + 1 - fire_from) % (sybil.len() - fire_from);
                        if pool.iter().any(|s| s.key == next) {
                            continue;
                        }
                        if let Some(s) = stage(&sybil[next], next, &addr, 50).await {
                            pool.push(s);
                        }
                    }
                    let (last, period) = {
                        let ev = detected.lock().unwrap();
                        if ev.len() < 6 {
                            (None, 0.0)
                        } else {
                            let mut gaps: Vec<f64> = ev.windows(2).rev().take(12).map(|w| w[1] - w[0]).filter(|g| *g < 1.6).collect();
                            gaps.sort_by(|a, b| a.partial_cmp(b).unwrap());
                            (ev.last().copied(), gaps.get(gaps.len() / 2).copied().unwrap_or(0.0))
                        }
                    };
                    if let (Some(last), true) = (last, period > 0.5) {
                        let now = desearch::time::now();
                        let mut target = last + period;
                        while target - lead < now - 0.05 {
                            target += period;
                        }
                        if target != fired_for && target - lead - now < 0.5 {
                            let wait = (target - lead - now).max(0.0);
                            tokio::time::sleep(Duration::from_secs_f64(wait)).await;
                            fired_for = target;
                            let window = (desearch::time::now() / 10.0).floor() as i64;
                            let mut fired = 0;
                            let mut keep = Vec::new();
                            for mut s in pool.drain(..) {
                                let e = used.entry(s.key).or_insert((window, 0));
                                if e.0 != window {
                                    *e = (window, 0);
                                }
                                if fired < burst && e.1 < 5 {
                                    e.1 += 1;
                                    fired += 1;
                                    let (tally, last_byte) = (tally.clone(), s.last);
                                    tokio::spawn(async move {
                                        if s.stream.write_all(&[last_byte]).await.is_ok() {
                                            let answer = read_answer(s.stream).await;
                                            count(&tally, &answer, live());
                                        }
                                    });
                                } else {
                                    keep.push(s);
                                }
                            }
                            pool = keep;
                            continue;
                        }
                    }
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            }));
            let reporter = events.clone();
            workers.push(tokio::spawn(async move {
                tokio::time::sleep(Duration::from_secs_f64(seconds - 1.0)).await;
                let ev = reporter.lock().unwrap();
                let gaps: Vec<String> = ev.windows(2).rev().take(8).map(|w| format!("{:.3}", w[1] - w[0])).collect();
                println!("probe: {} stalls detected, recent gaps {:?}", ev.len(), gaps);
            }));
        }
        other => panic!("unknown SIM_MODE {other}"),
    }

    tokio::time::sleep(Duration::from_secs_f64(seconds)).await;
    done.store(true, Ordering::Relaxed);
    tokio::time::sleep(Duration::from_secs(3)).await;
    let _ = stop_tx.send(true);
    for w in workers {
        w.abort();
    }
    feeder.abort();
    let _ = tokio::time::timeout(Duration::from_secs(10), janitor_task).await;

    let report = |name: &str, n: usize, t: &Tally| {
        let tasks = t.tasks.load(Ordering::Relaxed);
        println!(
            "{name:7} keys {n:3}  tasks {tasks:6}  per key {:7.1}  claims {:7}  rate-limited {:7}  empty {:6}",
            tasks as f64 / n.max(1) as f64,
            t.claims.load(Ordering::Relaxed),
            t.limited.load(Ordering::Relaxed),
            t.empty.load(Ordering::Relaxed)
        );
        tasks
    };
    println!("SIM mode={mode} seconds={seconds} warmup={warmup}");
    let a = report("honest", honest_n, &honest_tally);
    let b = report("sybil", sybil_n, &sybil_tally);
    let share = b as f64 / (a + b).max(1) as f64;
    let fair = sybil_n as f64 / (honest_n + sybil_n) as f64;
    println!("sybil share {:.1}% (fair by key count {:.1}%), per-key edge x{:.2}", 100.0 * share, 100.0 * fair, (b as f64 / sybil_n as f64) / (a as f64 / honest_n as f64).max(1e-9));
}
