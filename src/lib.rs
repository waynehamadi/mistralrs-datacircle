//! Four [mistral.rs](https://github.com/EricLBuehler/mistral.rs) tools on Datacircle's open API: find the best GTM
//! APIs.
//!
//! We benchmark all the GTM APIs and we put the results on our website, <https://datacircle.dev>. The API needs no key
//! and no account: <https://api.datacircle.dev/v1> (its spec: <https://api.datacircle.dev/v1/openapi.json>).
//!
//! | Tool | Call | What it gives |
//! |---|---|---|
//! | `datacircle_list_apis` | `GET /apis` | every API on the sheet, its slug and its best plan |
//! | `datacircle_best_plans` | `GET /apis/{slug}/best` | an API's plans, best first |
//! | `datacircle_search_plans` | `GET /plans` | plans by API, provider or plan name, by score, name or price |
//! | `datacircle_provider` | `GET /providers/{slug}?plans=best` | the APIs one provider sells, its rank and best plan on each |
//!
//! [`Datacircle::tools`] gives each one's definition and callbacks, for a model's builder or an agent:
//!
//! ```ignore
//! use mistralrs::{IsqBits, ModelBuilder};
//! use mistralrs_datacircle::Datacircle;
//!
//! let model = Datacircle::new()
//!     .tools()
//!     .into_iter()
//!     .fold(ModelBuilder::new("Qwen/Qwen3-4B").with_auto_isq(IsqBits::Four), |builder, tool| {
//!         builder.with_tool_callback_and_tool(tool.name, tool.callback, tool.tool)
//!     })
//!     .build()
//!     .await?;
//! ```
//!
//! The types are mistral.rs 0.9.5's, from its git tag, or with the `mistralrs-0-8` feature (and no default features)
//! 0.8.1's, from crates.io. On 0.8.1, give them to an agent or run the calls with [`Datacircle::call`]: a model's
//! builder with tool callbacks needs 0.9, as 0.8.1's engine then sends each chat request back to itself without end.

#[cfg(all(feature = "mistralrs-0-9", feature = "mistralrs-0-8"))]
compile_error!("mistralrs-datacircle: enable one of the features mistralrs-0-9 and mistralrs-0-8, not both");
#[cfg(not(any(feature = "mistralrs-0-9", feature = "mistralrs-0-8")))]
compile_error!("mistralrs-datacircle: enable one of the features mistralrs-0-9 (the default) and mistralrs-0-8");

#[cfg(feature = "mistralrs-0-8")]
use mcp08 as mcp;
#[cfg(all(feature = "mistralrs-0-9", not(feature = "mistralrs-0-8")))]
use mcp09 as mcp;

mod client;
mod error;
mod logic;
mod runtime;
mod tools;

pub use client::BASE_URL;
pub use error::Error;
pub use logic::{BestPlansArgs, ListApisArgs, ProviderArgs, SearchPlansArgs};
/// mistral.rs's tool types, as its `mistralrs` crate re-exports them.
pub use mcp::{CalledFunction, Function, Tool, ToolCallback, ToolType};
pub use tools::{AsyncToolCallback, DatacircleTool};

use std::{sync::Arc, time::Duration};

use serde_json::Value;

/// The four tools' names, in the order [`Datacircle::tools`] gives them.
pub const NAMES: [&str; 4] = [
    tools::LIST_APIS,
    tools::BEST_PLANS,
    tools::SEARCH_PLANS,
    tools::PROVIDER,
];

/// Datacircle's open API: its tools, and its calls as they run them. Cheap to clone: its clones share one HTTP client.
///
/// Every call runs on a runtime of the crate's own, one thread started at the first call, so that a sync callback can
/// wait on it from any thread.
#[derive(Clone, Debug)]
pub struct Datacircle {
    client: Arc<client::Client>,
}

impl Default for Datacircle {
    fn default() -> Self {
        Self::new()
    }
}

impl Datacircle {
    /// Calls [`BASE_URL`], each call waiting 30 s at most.
    pub fn new() -> Self {
        Self::builder().build()
    }

    /// Sets where the tools call, and how long a call may take.
    pub fn builder() -> DatacircleBuilder {
        DatacircleBuilder::default()
    }

    /// The four tools, each with its definition and its callbacks.
    pub fn tools(&self) -> Vec<DatacircleTool> {
        tools::all(self)
    }

    /// Runs a tool call a model asked for, by its name: the JSON object the model reads back. For an app that runs the
    /// model's tool calls itself, after a request that gave it the tools' definitions.
    pub async fn call(&self, called: &CalledFunction) -> Result<String, Error> {
        let (client, name, arguments) = (Arc::clone(&self.client), called.name.clone(), called.arguments.clone());
        runtime::run(tools::call(client, name, arguments)).await
    }

    /// `datacircle_list_apis`: the APIs on the sheet, those whose name holds the most of `query`'s words first.
    pub async fn list_apis(&self, args: ListApisArgs) -> Result<Value, Error> {
        let client = Arc::clone(&self.client);
        runtime::run(async move { logic::list_apis(&client, args).await }).await
    }

    /// `datacircle_best_plans`: an API's plans, best first.
    pub async fn best_plans(&self, args: BestPlansArgs) -> Result<Value, Error> {
        let client = Arc::clone(&self.client);
        runtime::run(async move { logic::best_plans(&client, args).await }).await
    }

    /// `datacircle_search_plans`: the plans of every API or one, by provider or plan name.
    pub async fn search_plans(&self, args: SearchPlansArgs) -> Result<Value, Error> {
        let client = Arc::clone(&self.client);
        runtime::run(async move { logic::search_plans(&client, args).await }).await
    }

    /// `datacircle_provider`: the APIs one provider sells and its rank on each, its best rank first.
    pub async fn provider(&self, args: ProviderArgs) -> Result<Value, Error> {
        let client = Arc::clone(&self.client);
        runtime::run(async move { logic::provider(&client, args).await }).await
    }
}

/// Builds a [`Datacircle`]: where it calls and how long a call may take.
#[derive(Debug, Default)]
pub struct DatacircleBuilder {
    base_url: Option<String>,
    timeout: Option<Duration>,
    http: Option<reqwest::Client>,
}

impl DatacircleBuilder {
    /// The API's address, [`BASE_URL`] when left out.
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// How long one call may take, 30 s when left out. A 429 is waited for once on top of it, as its Retry-After
    /// says, a minute at most.
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// An HTTP client of the app's own (its proxy, its TLS): its own timeout then holds, [`Self::timeout`] none.
    pub fn http_client(mut self, http: reqwest::Client) -> Self {
        self.http = Some(http);
        self
    }

    /// The [`Datacircle`] these settings make.
    pub fn build(self) -> Datacircle {
        let base = self
            .base_url
            .unwrap_or_else(|| BASE_URL.to_owned())
            .trim_end_matches('/')
            .to_owned();
        let http = self.http.unwrap_or_else(|| {
            reqwest::Client::builder()
                .timeout(self.timeout.unwrap_or(Duration::from_secs(30)))
                .build()
                .unwrap_or_default()
        });
        Datacircle {
            client: Arc::new(client::Client::new(base, http)),
        }
    }
}
