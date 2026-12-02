# Datacircle tools for mistral.rs

Find the best GTM APIs. We benchmark all the GTM APIs and we put the results on our website: https://datacircle.dev

This Rust crate gives [mistral.rs](https://github.com/EricLBuehler/mistral.rs) models and agents four tools on Datacircle's open API, https://api.datacircle.dev/v1. You need no key and no account.

| Tool | What the tool gives | Call |
| --- | --- | --- |
| `datacircle_list_apis` | Every GTM API on Datacircle, with the API's slug, number of plans, number of providers and best plan | `GET /apis` |
| `datacircle_best_plans` | One API's plans, sorted by score out of 100, best first. Each plan comes with a rank and a price per 1,000 calls | `GET /apis/{slug}/best` |
| `datacircle_search_plans` | Plans that match a provider or plan name, on all APIs or on one API. Sort by score, provider or price | `GET /plans` |
| `datacircle_provider` | The APIs a provider sells, the provider's rank on each API and its best plan there | `GET /providers/{slug}?plans=best` |

## Install

With mistral.rs 0.9.5, from its git tag (the release its docs describe):

```toml
[dependencies]
mistralrs = { git = "https://github.com/EricLBuehler/mistral.rs", tag = "v0.9.5" }
mistralrs-datacircle = { git = "https://github.com/waynehamadi/mistralrs-datacircle", tag = "v0.1.1" }
```

Name mistral.rs by its tag `v0.9.5`, as above. With a `rev` or a `branch`, cargo builds a second copy of mistral.rs's tool types, and the tools don't fit it.

With mistral.rs 0.8.1 from crates.io (what `cargo add mistralrs` gives), turn on the `mistralrs-0-8` feature:

```toml
[dependencies]
mistralrs = "0.8.1"
mistralrs-datacircle = { git = "https://github.com/waynehamadi/mistralrs-datacircle", tag = "v0.1.1", default-features = false, features = ["mistralrs-0-8", "rustls"] }
```

With 0.8.1, give the tools to an agent or run the model's tool calls yourself, as shown below. A model's builder with tool callbacks needs mistral.rs 0.9. On 0.8.1, its engine sends each chat request back to itself without end, and its memory grows until the system stops it.

It needs Rust 1.88 or later. mistral.rs 0.9.5 itself needs Rust 1.94.

## A model with the four tools

`Datacircle::tools` gives each tool's definition and callbacks. A model's builder takes them with `with_tool_callback_and_tool` (mistral.rs 0.9). Every chat request can then call them: mistral.rs runs the calls and gives the model the answers.

```rust
use mistralrs::{IsqBits, ModelBuilder, RequestBuilder, TextMessageRole};
use mistralrs_datacircle::Datacircle;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let model = Datacircle::new()
        .tools()
        .into_iter()
        .fold(ModelBuilder::new("Qwen/Qwen3-4B").with_auto_isq(IsqBits::Four), |builder, tool| {
            builder.with_tool_callback_and_tool(tool.name, tool.callback, tool.tool)
        })
        .build()
        .await?;
    let request = RequestBuilder::new()
        .add_message(TextMessageRole::User, "Which 3 providers are best for an email finder API?");
    let response = model.send_chat_request(request).await?;
    println!("{}", response.choices[0].message.content.as_deref().unwrap_or_default());
    Ok(())
}
```

Don't list the four tools in the request yourself: mistral.rs adds them. mistral.rs 0.9.5 refuses a request that has its own tool with the same name as one of them.

## An agent with the four tools

An agent takes each tool's async callback with `with_async_tool`. Your own tools go beside them:

```rust
use mistralrs::{AgentBuilder, IsqBits, ModelBuilder};
use mistralrs_datacircle::Datacircle;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let model = ModelBuilder::new("Qwen/Qwen3-4B").with_auto_isq(IsqBits::Four).build().await?;
    let agent = Datacircle::new()
        .tools()
        .into_iter()
        .fold(AgentBuilder::new(model), |agent, tool| {
            agent.with_async_tool(tool.tool, tool.async_callback)
        })
        // .register_tool(get_weather_tool_with_callback())
        .with_max_iterations(5)
        .build();
    let response = agent.run("Which 3 providers are best for an email finder API?").await?;
    println!("{}", response.final_response.unwrap_or_default());
    Ok(())
}
```

`agent.run_stream(...)` calls the tools the same way. `with_sync_tool(tool.tool, tool.callback)` works too.

## Run the model's tool calls yourself

Give the request the tools' definitions. `Datacircle::call` runs each tool call the model asks for and gives the JSON the model reads back:

```rust
use mistralrs::{Model, RequestBuilder, TextMessageRole, ToolChoice};
use mistralrs_datacircle::Datacircle;

async fn ask(model: &Model) -> anyhow::Result<()> {
    let datacircle = Datacircle::new();
    let mut request = RequestBuilder::new()
        .add_message(TextMessageRole::User, "Which 3 providers are best for an email finder API?")
        .set_tools(datacircle.tools().into_iter().map(|tool| tool.tool).collect())
        .set_tool_choice(ToolChoice::Auto);
    let response = model.send_chat_request(request.clone()).await?;
    let message = &response.choices[0].message;
    let calls = message.tool_calls.clone().unwrap_or_default();
    request = request.add_message_with_tool_call(
        TextMessageRole::Assistant,
        message.content.clone().unwrap_or_default(),
        calls.clone(),
    );
    for call in calls {
        let answer = datacircle.call(&call.function).await?;
        request = request.add_tool_message(answer, call.id);
    }
    let response = model.send_chat_request(request).await?;
    println!("{}", response.choices[0].message.content.as_deref().unwrap_or_default());
    Ok(())
}
```

## Call a tool yourself

```rust
use mistralrs_datacircle::{BestPlansArgs, Datacircle};

#[tokio::main]
async fn main() -> Result<(), mistralrs_datacircle::Error> {
    let plans = Datacircle::new()
        .best_plans(BestPlansArgs { slug: Some("email-finder".into()), limit: Some(3) })
        .await?;
    println!("{plans}");
    Ok(())
}
```

## What a tool gives

Each tool gives back a JSON object. Each plan comes with its rank, provider, plan, score, price per 1,000 (`perThousand`, in dollars) and its page on datacircle.dev. That page lists every field. A tool also takes an API's or a provider's name where it asks for a slug.

When the API gives no data, like for a slug it doesn't know, the callback fails with the API's own words and what to send instead. mistral.rs gives those words to the model, so the model can call again. A network failure is given the same way.

`Datacircle::call` and the tool methods give an `Error`. A callback's `anyhow::Error` downcasts to it. `status()` gives the HTTP status the API answered, and `is_retryable()` tells whether the same call may work later:

| Failure | `status()` | `is_retryable()` |
| --- | --- | --- |
| Arguments no call can take, like an empty slug or no JSON | none | no |
| A slug the API doesn't know | 404 | no |
| Other arguments the API refuses | 400 | no |
| Too many calls, after one wait | 429 | yes |
| A 5xx answer | 5xx | yes |
| No answer in time, or the API can't be reached | none | yes |

## Settings

```rust
use std::time::Duration;
use mistralrs_datacircle::Datacircle;

let datacircle = Datacircle::builder()
    .timeout(Duration::from_secs(10)) // 30 s when left out
    .build();
```

`.http_client(...)` takes a `reqwest::Client` of your own (a proxy, your TLS). The crate's calls use rustls. The `native-tls` feature uses your system's TLS instead.

Every call runs on a runtime of the crate's own: one thread, started at the first call. A sync callback waits on it from any thread, mistral.rs's engine included.

## Network

Each tool call makes one HTTPS GET request to https://api.datacircle.dev/v1, or a few when `datacircle_search_plans` tries a name again another way, and nothing else. The request holds only the tool's own arguments: no key, no config, nothing from your chats. The API takes up to 60 calls a minute from one IP address. The tool waits once, for a minute at most, when the API asks the tool to wait. The crate stores nothing.

## Links

- Datacircle: https://datacircle.dev
- The API: https://datacircle.dev/api
- The API's spec: https://api.datacircle.dev/v1/openapi.json
- What each key means: https://datacircle.dev/fields

MIT license.
