//! Plans a bulk feed kept in a local folder with the planner's bulk lane, writing embed inputs beside it, configured like `publisher plan` from PLANNER_* variables.
//! Usage: bulk_plan <root with desearch-pages/ and subnet-22/> <redis url>

use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

use bytes::Bytes;
use desearch::feeds::CHANGES;
use desearch::r2::{self, Bucket, Credentials, JSON};
use desearch::stub;
use publisher::planner::{Planner, Room, Settings};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let root = PathBuf::from(args.next().expect("a root folder"));
    let redis_url = args.next().expect("a redis url");
    let stub = stub::start(root.clone(), "127.0.0.1:0").await?;
    let bucket = |name: &str| {
        let credentials = Credentials { access_key: "local".into(), secret_key: "local".into(), region: "auto".into() };
        Bucket::new(r2::client().unwrap(), &format!("http://{}", stub.addr), name, "", credentials, Arc::new(AtomicU64::new(0))).unwrap()
    };
    let (pages, temp) = (bucket("desearch-pages"), bucket("subnet-22"));
    if !root.join("desearch-pages").join(CHANGES.latest_key()).exists() {
        pages.put(&CHANGES.latest_key(), Bytes::from_static(b"{\"seq\": 0}"), JSON, None).await?;
    }
    let redis = redis::Client::open(redis_url.as_str())?.get_connection_manager().await?;
    let mut planner = Planner::new(Settings::from_env()?, pages, temp, redis, Room::Fixed(1_000_000)).await?;
    let (started, mut idle) = (std::time::Instant::now(), 0);
    // A starting planner holds no budget, so a pass that read nothing waits for it to fill.
    while idle < 10 {
        if planner.pass().await? {
            idle = 0;
        } else {
            idle += 1;
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        }
    }
    planner.flush().await?;
    planner.hand_over().await?;
    println!("{:?} in {:?}", planner.counts, started.elapsed());
    Ok(())
}
