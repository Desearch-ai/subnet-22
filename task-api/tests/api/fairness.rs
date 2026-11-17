//! Who gets released tasks: requests counted before Redis, releases that leave payloads unread, and the fair draw.

use desearch::time::now;
use redis::AsyncCommands;
use serde_json::json;
use task_api::http::CLAIM_PATH;

use crate::harness::{urls, Harness};

async fn budgets(h: &Harness, budget: i64) {
    let keys = vec![h.miner.ss58(), h.rival.ss58()];
    h.state
        .db
        .run(move |conn| {
            for key in &keys {
                conn.execute("INSERT OR REPLACE INTO miners (hotkey, pool, budget) VALUES (?, 'crawl', ?)", rusqlite::params![key, budget])?;
            }
            Ok(())
        })
        .await
        .unwrap();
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
    h.enqueue(urls(3)).await;
    let first = h.miner.claim().await;
    let second = h.miner.claim().await;
    assert_eq!(first["tasks"].as_array().unwrap().len(), 1);
    assert_eq!(second["refusal"]["code"], "RATE_LIMITED");
    let nonces: Vec<String> = h.redis.clone().keys(format!("nonce:{}:*", h.miner.ss58())).await.unwrap();
    assert_eq!(nonces.len(), 1);
}

#[tokio::test]
async fn a_release_takes_each_rank_from_the_hash_and_leaves_none_behind() {
    let h = Harness::with(|s| {
        s.release_spread = 0.01;
        s.task_urls = 1;
    })
    .await;
    h.enqueue(urls(4)).await;
    let ranks: i64 = h.redis.clone().hlen(format!("{}:rank", h.state.crawl.held)).await.unwrap();
    assert_eq!(ranks, 4);
    h.state.crawl.release_due(&h.redis, now() + 1.0, 100).await.unwrap();
    let ready: Vec<(String, f64)> = h.redis.clone().zrange_withscores(&h.state.crawl.ready, 0, -1).await.unwrap();
    let left: i64 = h.redis.clone().hlen(format!("{}:rank", h.state.crawl.held)).await.unwrap();
    assert_eq!((ready.len(), left), (4, 0));
    let mut scores: Vec<f64> = ready.iter().map(|(_, s)| *s).collect();
    scores.dedup();
    assert_eq!(scores.len(), 4);
}

#[tokio::test]
async fn the_draw_deals_released_tasks_evenly_to_those_who_asked() {
    let h = Harness::with(|s| {
        s.fair_draw = true;
        s.release_spread = 0.01;
        s.task_urls = 1;
    })
    .await;
    budgets(&h, 100).await;
    let ask = json!({"count": 50});
    for client in [&h.miner, &h.rival] {
        assert_eq!(client.post(CLAIM_PATH, ask.clone()).await.unwrap()["refusal"]["code"], "QUEUE_EMPTY");
    }
    h.enqueue(urls(10)).await;
    h.state.crawl.release_due(&h.redis, now() + 1.0, 100).await.unwrap();
    let mine = h.miner.post(CLAIM_PATH, ask.clone()).await.unwrap()["tasks"].as_array().unwrap().len();
    let theirs = h.rival.post(CLAIM_PATH, ask.clone()).await.unwrap()["tasks"].as_array().unwrap().len();
    assert_eq!((mine, theirs), (5, 5));
    assert_eq!(h.state.crawl.depth(&h.redis).await.unwrap(), 0);
}

#[tokio::test]
async fn dealt_tasks_nobody_comes_for_go_back_to_the_queue() {
    let h = Harness::with(|s| {
        s.fair_draw = true;
        s.release_spread = 0.01;
        s.task_urls = 1;
    })
    .await;
    budgets(&h, 100).await;
    h.miner.post(CLAIM_PATH, json!({"count": 50})).await.unwrap();
    h.enqueue(urls(4)).await;
    h.state.crawl.release_due(&h.redis, now() + 1.0, 100).await.unwrap();
    assert_eq!(h.state.crawl.depth(&h.redis).await.unwrap(), 4);
    h.rival.post(CLAIM_PATH, json!({"count": 50})).await.unwrap();
    h.state.crawl.release_due(&h.redis, now() + 13.0, 100).await.unwrap();
    let theirs = h.rival.post(CLAIM_PATH, json!({"count": 50})).await.unwrap()["tasks"].as_array().unwrap().len();
    assert_eq!(theirs, 0, "the rival's ask from 13 s ago is still in the window, but the tasks are not back yet");
    h.state.crawl.release_due(&h.redis, now() + 16.0, 100).await.unwrap();
    let back: i64 = h.redis.clone().zcard(&h.state.crawl.ready).await.unwrap();
    let dealt_to_rival: i64 = h.redis.clone().zcard(format!("{}:dealt:{}", h.state.crawl.ready, h.rival.ss58())).await.unwrap();
    assert_eq!(back + dealt_to_rival, 4);
}
