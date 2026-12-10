//! Whether a flood stalls honest miners: `STALL_MODE=claims cargo test --release --test api stall -- --ignored --nocapture`.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use desearch::hotkey::{auth_headers, Hotkey};
use reqwest::Method;
use serde_json::{json, Value};
use task_api::janitor;
use tokio::sync::watch;

use crate::harness::Harness;

fn env(name: &str, default: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Phase {
    Warmup,
    Before,
    Attack,
    After,
}

struct Clock {
    start: Instant,
    warmup: f64,
    before: f64,
    attack: f64,
    after: f64,
}

impl Clock {
    fn phase(&self) -> Phase {
        let t = self.start.elapsed().as_secs_f64();
        if t < self.warmup {
            Phase::Warmup
        } else if t < self.warmup + self.before {
            Phase::Before
        } else if t < self.warmup + self.before + self.attack {
            Phase::Attack
        } else {
            Phase::After
        }
    }

    fn total(&self) -> f64 {
        self.warmup + self.before + self.attack + self.after
    }
}

#[derive(Default)]
struct Samples {
    claims: Vec<(Phase, f64, u64, bool)>,
    pings: Vec<(Phase, f64, bool)>,
    rss_mb: Vec<(Phase, f64)>,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn spread(mut values: Vec<f64>) -> String {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    format!(
        "n={} p50={:.1} p95={:.1} p99={:.1} max={:.1} ms",
        values.len(),
        percentile(&values, 0.5),
        percentile(&values, 0.95),
        percentile(&values, 0.99),
        values.last().copied().unwrap_or(f64::NAN)
    )
}

fn signed(http: &reqwest::Client, base: &str, hotkey: &Hotkey, method: Method, path: &str, body: Vec<u8>, ip: &str) -> reqwest::RequestBuilder {
    let nonce = format!("{:032x}", rand::random::<u128>());
    let mut request = http.request(method.clone(), format!("{base}{path}")).header("content-type", "application/json").header("CF-Connecting-IP", ip);
    for (name, value) in auth_headers(hotkey, method.as_str(), path, &body, desearch::time::now() as i64, &nonce) {
        request = request.header(name, value);
    }
    request.body(body)
}

fn rss_mb() -> f64 {
    let out = std::process::Command::new("ps").args(["-o", "rss=", "-p", &std::process::id().to_string()]).output();
    out.ok().and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<f64>().ok()).unwrap_or(0.0) / 1024.0
}

/// One attacker request of `mode`; returns its status, 0 for a transport error.
async fn attack_once(http: &reqwest::Client, base: &str, mode: &str, key: &Hotkey, ip: &str, replay: &Mutex<Option<(Instant, Vec<(String, String)>)>>, big: &Arc<Vec<u8>>) -> u16 {
    let fake_task = format!("{:032x}", rand::random::<u128>());
    let request = match mode {
        "claims" => signed(http, base, key, Method::POST, "/v1/tasks/claim", br#"{"count":50}"#.to_vec(), ip),
        "replay" => {
            let headers = {
                let mut held = replay.lock().unwrap();
                if held.as_ref().is_none_or(|(at, _)| at.elapsed() > Duration::from_secs(50)) {
                    let nonce = format!("{:032x}", rand::random::<u128>());
                    let h = auth_headers(key, "POST", "/v1/tasks/claim", b"{}", desearch::time::now() as i64, &nonce);
                    *held = Some((Instant::now(), h.iter().map(|(n, v)| (n.to_string(), v.clone())).collect()));
                }
                held.as_ref().unwrap().1.clone()
            };
            let mut r = http.post(format!("{base}/v1/tasks/claim")).header("content-type", "application/json").header("CF-Connecting-IP", ip).body("{}");
            for (n, v) in headers {
                r = r.header(n, v);
            }
            r
        }
        "complete" => signed(http, base, key, Method::POST, &format!("/v1/tasks/{fake_task}/complete"), br#"{"key":"x","rows":1,"ok":1,"errors":0,"bytes":1}"#.to_vec(), ip),
        "abandon" => signed(http, base, key, Method::POST, &format!("/v1/tasks/{fake_task}/abandon"), Vec::new(), ip),
        "badsig" => {
            let mut r = signed(http, base, key, Method::POST, "/v1/tasks/claim", b"{}".to_vec(), ip);
            r = r.header("X-Signature", format!("{:0128x}", 7u8));
            r
        }
        "unknown" => http.post(format!("{base}/v1/nope")).header("CF-Connecting-IP", ip).body("{}"),
        "method" => http.post(format!("{base}/v1/ping")).header("CF-Connecting-IP", ip).body("{}"),
        "head" => http.head(format!("{base}/v1/ping")).header("CF-Connecting-IP", ip),
        "ping" => http.get(format!("{base}/v1/ping")).header("CF-Connecting-IP", ip),
        "health" => http.get(format!("{base}/v1/health")).header("CF-Connecting-IP", ip),
        "shares" => http.get(format!("{base}/v1/shares")).header("CF-Connecting-IP", ip),
        "room" => http.get(format!("{base}/v1/room")).header("CF-Connecting-IP", ip),
        "rounds" => http.get(format!("{base}/v1/rounds")).header("CF-Connecting-IP", ip),
        "events" => http.get(format!("{base}/v1/events")).header("CF-Connecting-IP", ip),
        "bigbody" => http.post(format!("{base}/v1/x/score")).header("CF-Connecting-IP", ip).body(reqwest::Body::from(big.as_ref().clone())),
        "bigclaim" => http.post(format!("{base}/v1/tasks/claim")).header("CF-Connecting-IP", ip).body(reqwest::Body::from(big[..60_000].to_vec())),
        other => panic!("unknown STALL_MODE {other}"),
    };
    match request.timeout(Duration::from_secs(30)).send().await {
        Ok(response) => {
            let status = response.status().as_u16();
            let _ = response.bytes().await;
            status
        }
        Err(_) => 0,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore]
async fn stall() {
    let mode = std::env::var("STALL_MODE").unwrap_or_else(|_| "none".into());
    let honest_n = env("STALL_HONEST", 40.0) as usize;
    let sybil_n = env("STALL_SYBIL", 40.0) as usize;
    let attack_ips = env("STALL_IPS", 6.0) as usize;
    let concurrency = env("STALL_CONC", 64.0) as usize;
    let attack_threads = env("STALL_THREADS", 4.0) as usize;
    let per_minute = env("STALL_TASKS_PER_MIN", 390.0);
    let task_urls = env("STALL_TASK_URLS", 100.0) as usize;
    let h = Harness::with(|s| {
        s.poll_rate = 0.5;
        s.release_spread = 60.0;
        s.task_urls = task_urls;
        s.claim_ttl = 3600.0;
        s.check_share = 0.0;
        s.queue_target = 1_000_000;
        s.reads_per_minute = 120;
        s.log_reads_per_minute = 60;
    })
    .await;
    let base = h.url.clone();
    let honest: Vec<Hotkey> = (0..honest_n).map(|i| Hotkey::from_uri(&format!("//StallHonest{i}")).unwrap()).collect();
    let sybil: Vec<Hotkey> = (0..sybil_n).map(|i| Hotkey::from_uri(&format!("//StallSybil{i}")).unwrap()).collect();
    let keys: Vec<String> = honest.iter().chain(&sybil).map(Hotkey::ss58).collect();
    h.state
        .db
        .run(move |conn| {
            for key in &keys {
                conn.execute("INSERT OR REPLACE INTO miners (hotkey, pool, budget) VALUES (?, 'crawl', 100000)", [key])?;
            }
            Ok(())
        })
        .await
        .unwrap();

    let clock = Arc::new(Clock {
        start: Instant::now(),
        warmup: env("STALL_WARMUP", 75.0),
        before: env("STALL_BEFORE", 30.0),
        attack: env("STALL_ATTACK", 60.0),
        after: env("STALL_AFTER", 30.0),
    });
    let (stop_tx, stop_rx) = watch::channel(false);
    let janitor_task = tokio::spawn(janitor::run(h.state.clone(), stop_rx));
    let done = Arc::new(AtomicBool::new(false));
    let samples = Arc::new(Mutex::new(Samples::default()));
    let mut workers = Vec::new();

    {
        let (admin, done, http, base) = (Hotkey::from_uri(crate::harness::ADMIN).unwrap(), done.clone(), h.http.clone(), base.clone());
        workers.push(tokio::spawn(async move {
            let mut n = 0usize;
            let per_pass = (per_minute / 12.0).round() as usize * task_urls;
            while !done.load(Ordering::Relaxed) {
                let urls: Vec<Value> = (n..n + per_pass).map(|i| json!({"host": format!("h{i}.example"), "url": format!("https://h{i}.example/a/fairly/long/path/{i}?q=1")})).collect();
                n += per_pass;
                let body = json!({"urls": urls}).to_string().into_bytes();
                let _ = signed(&http, &base, &admin, Method::POST, "/v1/admin/enqueue", body, "10.0.0.1").send().await;
                tokio::time::sleep(Duration::from_secs(5)).await;
            }
        }));
    }

    for (i, key) in honest.into_iter().enumerate() {
        let (http, base, done, samples, clock) = (reqwest::Client::new(), base.clone(), done.clone(), samples.clone(), clock.clone());
        workers.push(tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(rand::random::<u64>() % 2000)).await;
            let ip = format!("198.51.100.{i}");
            while !done.load(Ordering::Relaxed) {
                let started = Instant::now();
                let phase = clock.phase();
                let sent = signed(&http, &base, &key, Method::POST, "/v1/tasks/claim", br#"{"count":5}"#.to_vec(), &ip).timeout(Duration::from_secs(10)).send().await;
                let (tasks, ok) = match sent {
                    Ok(r) if r.status().is_success() => (r.json::<Value>().await.ok().and_then(|v| v["tasks"].as_array().map(|t| t.len() as u64)).unwrap_or(0), true),
                    _ => (0, false),
                };
                samples.lock().unwrap().claims.push((phase, started.elapsed().as_secs_f64() * 1000.0, tasks, ok));
                tokio::time::sleep(Duration::from_secs_f64(2.0 - started.elapsed().as_secs_f64().min(2.0) + 0.05)).await;
            }
        }));
    }

    {
        let (http, base, done, samples, clock) = (reqwest::Client::new(), base.clone(), done.clone(), samples.clone(), clock.clone());
        workers.push(tokio::spawn(async move {
            let mut n = 0u32;
            while !done.load(Ordering::Relaxed) {
                n += 1;
                let started = Instant::now();
                let phase = clock.phase();
                let ip = format!("192.0.2.{}", n % 250);
                let ok = matches!(http.get(format!("{base}/v1/ping")).header("CF-Connecting-IP", ip).timeout(Duration::from_secs(10)).send().await, Ok(r) if r.status().is_success());
                samples.lock().unwrap().pings.push((phase, started.elapsed().as_secs_f64() * 1000.0, ok));
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }));
    }

    {
        let (done, samples, clock) = (done.clone(), samples.clone(), clock.clone());
        workers.push(tokio::spawn(async move {
            while !done.load(Ordering::Relaxed) {
                let mb = tokio::task::spawn_blocking(rss_mb).await.unwrap_or(0.0);
                samples.lock().unwrap().rss_mb.push((clock.phase(), mb));
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
        }));
    }

    let statuses = Arc::new(Mutex::new(std::collections::BTreeMap::<u16, u64>::new()));
    let sent = Arc::new(AtomicU64::new(0));
    let attacker = {
        let (base, clock, statuses, sent, mode) = (base.clone(), clock.clone(), statuses.clone(), sent.clone(), mode.clone());
        std::thread::spawn(move || {
            if mode == "none" {
                return;
            }
            let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(attack_threads).enable_all().build().unwrap();
            runtime.block_on(async move {
                while clock.phase() != Phase::Attack {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                let http = reqwest::Client::builder().pool_max_idle_per_host(concurrency).build().unwrap();
                let sybil = Arc::new(sybil);
                let big = Arc::new(vec![b'a'; 16_000_000 - 1]);
                let mut loops = Vec::new();
                for c in 0..concurrency {
                    let (http, base, clock, statuses, sent, mode, sybil, big) =
                        (http.clone(), base.clone(), clock.clone(), statuses.clone(), sent.clone(), mode.clone(), sybil.clone(), big.clone());
                    loops.push(tokio::spawn(async move {
                        let replay = Mutex::new(None);
                        let key = &sybil[c % sybil.len()];
                        let mut n = c;
                        while clock.phase() == Phase::Attack {
                            n += concurrency;
                            let ip = format!("203.0.113.{}", n % attack_ips);
                            let status = attack_once(&http, &base, &mode, key, &ip, &replay, &big).await;
                            sent.fetch_add(1, Ordering::Relaxed);
                            *statuses.lock().unwrap().entry(status).or_default() += 1;
                        }
                    }));
                }
                for l in loops {
                    let _ = l.await;
                }
            });
        })
    };

    while clock.start.elapsed().as_secs_f64() < clock.total() {
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    done.store(true, Ordering::Relaxed);
    let _ = attacker.join();
    for w in workers {
        let _ = tokio::time::timeout(Duration::from_secs(15), w).await;
    }
    stop_tx.send_replace(true);
    let _ = tokio::time::timeout(Duration::from_secs(10), janitor_task).await;

    let s = samples.lock().unwrap();
    println!("\n== STALL_MODE={mode} ips={attack_ips} conc={concurrency} threads={attack_threads} task_urls={task_urls}");
    for phase in [Phase::Before, Phase::Attack, Phase::After] {
        let seconds = match phase {
            Phase::Before => clock.before,
            Phase::Attack => clock.attack,
            _ => clock.after,
        };
        let claims: Vec<_> = s.claims.iter().filter(|c| c.0 == phase).collect();
        let failed = claims.iter().filter(|c| !c.3).count();
        let tasks: u64 = claims.iter().map(|c| c.2).sum();
        let slow = claims.iter().filter(|c| c.1 > 1000.0).count();
        let pings: Vec<_> = s.pings.iter().filter(|p| p.0 == phase).collect();
        let ping_failed = pings.iter().filter(|p| !p.2).count();
        let rss = s.rss_mb.iter().filter(|r| r.0 == phase).map(|r| r.1).fold(0.0, f64::max);
        println!(
            "{phase:?}: honest claims {} | failed {failed} | over 1 s {slow} | tasks/min {:.0}\n        pings {} | failed {ping_failed} | peak RSS {rss:.0} MB",
            spread(claims.iter().map(|c| c.1).collect()),
            tasks as f64 / seconds * 60.0,
            spread(pings.iter().map(|p| p.1).collect()),
        );
    }
    let total = sent.load(Ordering::Relaxed);
    println!("attacker: {total} requests, {:.0}/s, statuses {:?}", total as f64 / clock.attack, statuses.lock().unwrap());
}
