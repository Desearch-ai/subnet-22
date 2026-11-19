//! Redis going away, request bodies over their limit, the addresses limits are counted by, and where the buckets live.

use std::time::Duration;

use futures::stream;
use redis::AsyncCommands;
use serde_json::{json, Value};
use task_api::lifecycle;
use task_api::settings::{PagesStore, RegistryMode};
use task_api::state::State;

use crate::harness::{urls, Harness};

#[tokio::test]
async fn a_claim_while_redis_is_down_finds_no_tasks_and_anything_else_is_asked_to_retry() {
    let h = Harness::start().await;
    h.enqueue(urls(6)).await;
    h.proxy.cut();
    let answer = h.miner.claim().await;
    assert_eq!((answer["tasks"].clone(), answer["refusal"]["code"].clone()), (json!([]), json!("UNAVAILABLE")));
    assert!(answer["refusal"]["inputs"]["retry_after"].as_f64().unwrap() > 0.0);
    let refused = h.miner.post("/v1/tasks/0123456789abcdef/abandon", json!({})).await.unwrap_err();
    assert_eq!(refused.status, 503);
    let (status, _) = h.public("/v1/room").await;
    assert_eq!(status, 503);
    h.proxy.restore();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while h.miner.claim().await["tasks"].as_array().is_none_or(Vec::is_empty) {
        assert!(std::time::Instant::now() < deadline, "claims come back with Redis");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

#[tokio::test]
async fn a_claim_held_across_a_restart_expires_without_a_strike() {
    let h = Harness::start().await;
    h.enqueue(urls(6)).await;
    h.miner.claim().await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    let mut restarted = State::new(h.state.settings.clone(), h.redis.clone(), h.state.storage.clone(), h.state.pages.clone()).await.unwrap();
    restarted.started_at = desearch::time::now();
    tokio::time::sleep(Duration::from_millis(50)).await;
    h.rival.claim().await;
    let reclaimed = lifecycle::reclaim_expired(&restarted, desearch::time::now() + 3600.0).await.unwrap();
    assert_eq!(reclaimed.len(), 2, "both claims go back to the queue");
    let strikes = |hotkey: String| async {
        restarted
            .db
            .run(move |conn| {
                Ok(conn
                    .prepare("SELECT reason FROM strikes WHERE hotkey = ?")?
                    .query_map([hotkey], |row| row.get::<_, String>(0))?
                    .collect::<rusqlite::Result<Vec<_>>>()?)
            })
            .await
            .unwrap()
    };
    assert!(strikes(h.miner.ss58()).await.is_empty(), "the claim held through the restart is forgiven");
    assert_eq!(strikes(h.rival.ss58()).await, ["claim_expired"], "a claim taken after the restart is not");
}

fn junk(request: reqwest::RequestBuilder, address: &str) -> reqwest::RequestBuilder {
    request
        .header("CF-Connecting-IP", address)
        .header("X-Hotkey", "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty")
        .header("X-Timestamp", "1")
        .header("X-Nonce", "0".repeat(32))
        .header("X-Signature", "00".repeat(64))
}

#[tokio::test]
async fn a_body_over_its_limit_is_refused_without_being_read() {
    let h = Harness::start().await;
    h.enqueue(urls(6)).await;
    let claim = format!("{}/v1/tasks/claim", h.url);
    let big = junk(h.http.post(&claim), "1.1.1.1").body(vec![b'x'; 64_001]).send().await.unwrap();
    assert_eq!(big.status(), 413);
    assert!(big.json::<serde_json::Value>().await.unwrap()["detail"].as_str().unwrap().contains("64000"));
    let chunks = stream::iter((0..66).map(|_| Ok::<_, std::io::Error>(vec![b'x'; 1000])));
    let streamed = junk(h.http.post(&claim), "1.1.1.1").body(reqwest::Body::wrap_stream(chunks)).send().await.unwrap();
    assert_eq!(streamed.status(), 413, "with no declared length the body is counted as it arrives");
    let small = junk(h.http.post(&claim), "1.1.1.1").body("{}").send().await.unwrap();
    assert_eq!(small.status(), 401, "a small body reaches the signature check");
    assert!(h.miner.claim().await["tasks"].as_array().is_some_and(|t| !t.is_empty()));
}

#[tokio::test]
async fn a_verdict_and_an_enqueue_may_be_larger_than_a_claim() {
    use task_api::http::body_limit;
    assert_eq!(body_limit("/v1/validation/t1/score"), 16_000_000);
    assert_eq!(body_limit("/v1/admin/enqueue"), 16_000_000);
    assert_eq!(body_limit("/v1/tasks/claim"), 64_000);
    assert_eq!(body_limit("/v1/tasks/t1/complete"), 64_000);

    let h = Harness::start().await;
    let long: Vec<Value> =
        (0..10_000).map(|i| json!({"host": format!("site{i}.example"), "url": format!("https://site{i}.example/{}/{i}", "a".repeat(280))})).collect();
    assert!(json!({"urls": long}).to_string().len() > 3_000_000);
    h.enqueue(long).await;
    assert!(h.revealed().await > 0, "a batch over 2 MB is taken whole");
}

#[tokio::test]
async fn an_address_that_keeps_failing_to_sign_in_is_refused() {
    let h = Harness::with(|s| s.failed_writes_per_minute = 3).await;
    h.enqueue(urls(6)).await;
    let claim = format!("{}/v1/tasks/claim", h.url);
    let mut answers = Vec::new();
    for _ in 0..5 {
        answers.push(junk(h.http.post(&claim), "1.1.1.1").body("{}").send().await.unwrap().status().as_u16());
    }
    assert_eq!(answers, [401, 401, 401, 429, 429]);
    let refused = junk(h.http.post(&claim), "1.1.1.1").body("{}").send().await.unwrap();
    let wait: i64 = refused.headers()["retry-after"].to_str().unwrap().parse().unwrap();
    assert!(wait > 0 && wait <= 60);
    assert_eq!(h.public_from("/v1/health", "1.1.1.1").await.0, 200, "reads are counted apart from writes");
    assert!(h.miner.claim().await["tasks"].as_array().is_some_and(|t| !t.is_empty()), "a miner at another address is not affected");
}

#[tokio::test]
async fn reads_are_counted_per_cloudflare_caller_not_per_forwarded_header() {
    let h = Harness::with(|s| s.reads_per_minute = 2).await;
    let get = |caller: &'static str| {
        let request = h.http.get(format!("{}/v1/shares", h.url)).header("CF-Connecting-IP", caller).header("X-Forwarded-For", "9.9.9.9");
        async move { request.send().await.unwrap().status().as_u16() }
    };
    let first = [get("1.1.1.1").await, get("1.1.1.1").await, get("1.1.1.1").await];
    assert_eq!(first, [200, 200, 429]);
    assert_eq!(get("2.2.2.2").await, 200, "a shared forwarded header does not share the limit");
}

#[tokio::test]
async fn without_cloudflare_in_front_the_connection_address_is_used() {
    let h = Harness::with(|s| s.reads_per_minute = 2).await;
    let statuses: Vec<u16> = futures::future::join_all((0..3).map(|_| h.http.get(format!("{}/v1/shares", h.url)).send()))
        .await
        .into_iter()
        .map(|r| r.unwrap().status().as_u16())
        .collect();
    let mut sorted = statuses.clone();
    sorted.sort();
    assert_eq!(sorted, [200, 200, 429]);
}

#[tokio::test]
async fn an_unregistered_hotkey_is_turned_away_before_its_signature_is_checked() {
    let h = Harness::with(|s| s.registry = RegistryMode::Chain { netuid: 22, network: "finney".into() }).await;
    h.state.registry.load(Vec::new());
    let stranger = desearch::hotkey::Hotkey::from_uri("//not-on-the-subnet").unwrap().ss58();
    let response = h
        .http
        .post(format!("{}/v1/tasks/claim", h.url))
        .header("X-Hotkey", stranger)
        .header("X-Timestamp", (desearch::time::now() as i64).to_string())
        .header("X-Nonce", "0".repeat(32))
        .header("X-Signature", "00".repeat(64))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 403);
    assert!(response.text().await.unwrap().contains("not registered"));
}

#[test]
fn the_pages_bucket_can_live_on_its_own_endpoint_while_uploads_stay_on_r2() {
    let mut settings = crate::harness::settings(std::env::temp_dir(), "https://r2.example");
    settings.pages_bucket = "desearch-pages".into();
    let signed = |bucket: &desearch::r2::Bucket| bucket.presign("GET", "k", 60, None, Duration::from_secs(1_700_000_000));

    let (storage, pages) = State::buckets(&settings).unwrap();
    assert!(signed(&storage).starts_with("https://r2.example/subnet-22/k?"));
    assert!(signed(&pages).starts_with("https://r2.example/desearch-pages/") && signed(&pages).contains("%2Fauto%2F"));

    settings.pages_store =
        Some(PagesStore { endpoint: "https://s3.example".into(), region: "us-east-va".into(), access_key: "s3key".into(), secret_key: "s3secret".into() });
    let (storage, pages) = State::buckets(&settings).unwrap();
    assert!(signed(&storage).starts_with("https://r2.example/subnet-22/k?") && signed(&storage).contains("test%2F20231114%2Fauto%2F"));
    assert!(signed(&pages).starts_with("https://s3.example/desearch-pages/") && signed(&pages).contains("s3key%2F20231114%2Fus-east-va%2F"));
}

#[tokio::test]
async fn head_requests_count_against_the_read_limit() {
    let h = Harness::with(|s| s.reads_per_minute = 3).await;
    let mut statuses = Vec::new();
    for _ in 0..4 {
        statuses.push(h.http.head(format!("{}/v1/room", h.url)).send().await.unwrap().status().as_u16());
    }
    assert_eq!(statuses, [200, 200, 200, 429]);
}

#[tokio::test]
async fn a_claim_over_its_poll_rate_is_refused_before_its_nonce_is_stored() {
    let h = Harness::with(|s| s.poll_rate = 0.1).await;
    h.enqueue(urls(6)).await;
    assert_eq!(h.miner.claim().await["tasks"].as_array().unwrap().len(), 1);
    let refused = h.miner.claim().await;
    assert_eq!(refused["refusal"]["code"], "RATE_LIMITED");
    assert!(refused["refusal"]["inputs"]["retry_after"].as_f64().unwrap() > 0.0);
    let nonces: Vec<String> = h.redis.clone().keys(format!("nonce:{}:*", h.miner.ss58())).await.unwrap();
    assert_eq!(nonces.len(), 1);
}

async fn finish(client: &crate::harness::Client, i: u32, action: &str) -> u16 {
    let path = format!("/v1/tasks/{i:032x}/{action}");
    client.post(&path, json!({"key": "x", "rows": 1, "ok": 1, "errors": 0, "bytes": 1})).await.err().map_or(200, |r| r.status)
}

#[tokio::test]
async fn a_hotkey_that_keeps_finishing_tasks_it_does_not_hold_is_refused() {
    let h = Harness::with(|s| s.failed_finishes_per_minute = 3).await;
    let mut answers = Vec::new();
    for (i, action) in ["complete", "abandon", "complete", "abandon", "complete"].into_iter().enumerate() {
        answers.push(finish(&h.miner, i as u32, action).await);
    }
    assert_eq!(answers, [409, 409, 409, 429, 429]);
    assert_eq!(finish(&h.rival, 9, "abandon").await, 409, "another hotkey keeps its own count");
}

#[tokio::test]
async fn a_hotkey_over_its_finish_rate_waits_for_the_next_minute() {
    let h = Harness::with(|s| s.finishes_per_minute = 2).await;
    let statuses = [finish(&h.miner, 1, "abandon").await, finish(&h.miner, 2, "complete").await, finish(&h.miner, 3, "abandon").await];
    assert_eq!(statuses, [409, 409, 429]);
    assert!(h.rival.claim().await["refusal"]["code"] != "RATE_LIMITED", "claims are counted apart");
}
