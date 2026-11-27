//! The four tools as mistral.rs takes them: each one's definition, its sync callback for a model's builder and its
//! async callback for an agent.

use std::{collections::HashMap, fmt, future::Future, pin::Pin, sync::Arc};

use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use crate::{
    Datacircle, Error,
    client::Client,
    logic,
    mcp::{CalledFunction, Function, Tool, ToolCallback, ToolType},
    runtime,
};

pub(crate) const LIST_APIS: &str = "datacircle_list_apis";
pub(crate) const BEST_PLANS: &str = "datacircle_best_plans";
pub(crate) const SEARCH_PLANS: &str = "datacircle_search_plans";
pub(crate) const PROVIDER: &str = "datacircle_provider";

const LIST_APIS_ABOUT: &str = "Lists the GTM APIs on Datacircle's sheet (https://datacircle.dev), with each API's slug, how many plans and providers it has and its best plan. Call it for an API's slug you don't know: datacircle_best_plans takes a slug, like email-finder. A provider's plans are in datacircle_search_plans and datacircle_provider.";
const BEST_PLANS_ABOUT: &str = "Gives an API's plans best first by their score out of 100 on Datacircle's benchmark (https://datacircle.dev), each with its rank, provider, plan, $ per 1,000 calls and its page. perThousand is a plan's price of 1,000 items in dollars, pay the plan's whole price in its currency.";
const SEARCH_PLANS_ABOUT: &str = "Searches every plan on Datacircle's sheet (https://datacircle.dev), or one API's, by provider or plan name, sorted by score, provider or price. Gives how many were found and up to limit of them. perThousand is a plan's price of 1,000 items in dollars, pay the plan's whole price in its currency.";
const PROVIDER_ABOUT: &str = "Gives the APIs one provider sells and its rank on each on Datacircle's benchmark (https://datacircle.dev), with its best plan there, its best rank first. total counts the APIs it sells, ranked those where it has a rank (its place among the API's providers, 1 the best).";

/// An agent's async tool callback, as mistral.rs's `AgentBuilder::with_async_tool` takes it (its `AsyncToolCallback`).
pub type AsyncToolCallback =
    dyn Fn(CalledFunction) -> Pin<Box<dyn Future<Output = anyhow::Result<String>> + Send>> + Send + Sync;

/// One of the four tools: its name, its definition and its two callbacks, from [`Datacircle::tools`].
///
/// A model's builder takes it as `.with_tool_callback_and_tool(tool.name, tool.callback, tool.tool)` (mistral.rs 0.9),
/// an agent's as `.with_async_tool(tool.tool, tool.async_callback)`. Each callback calls this tool whatever name it is
/// registered under, and gives the model a JSON object, or its [`Error`]'s words.
#[derive(Clone)]
pub struct DatacircleTool {
    /// Its name, like `datacircle_best_plans`.
    pub name: String,
    /// Its definition: its name, what it does and the JSON schema of its arguments.
    pub tool: Tool,
    /// Its sync callback, for a model's builder: it blocks its thread until the API answers.
    pub callback: Arc<ToolCallback>,
    /// Its async callback, for an agent.
    pub async_callback: Arc<AsyncToolCallback>,
}

impl fmt::Debug for DatacircleTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DatacircleTool")
            .field("name", &self.name)
            .field("tool", &self.tool)
            .finish_non_exhaustive()
    }
}

fn text(about: &str) -> Value {
    json!({ "type": "string", "description": about })
}

fn count(low: i64, high: Option<i64>, about: &str) -> Value {
    let mut field = json!({ "type": "integer", "minimum": low, "description": about });
    if let Some(high) = high {
        field["maximum"] = json!(high);
    }
    field
}

fn parameters(name: &str) -> HashMap<String, Value> {
    let (properties, required) = match name {
        LIST_APIS => (
            json!({
                "query": text("Words of the API's name or slug, like email or linkedin profile: the APIs that hold the most of them come first. The sheet's order when left out"),
                "limit": count(1, Some(200), "How many APIs to give, 1 to 200. 10 when left out: the sheet has about 150"),
            }),
            vec![],
        ),
        BEST_PLANS => (
            json!({
                "slug": text("The API's slug, like email-finder or linkedin-profile, as datacircle_list_apis gives it"),
                "limit": count(1, Some(50), "How many plans to give, 1 to 50. 10 when left out"),
            }),
            vec!["slug"],
        ),
        SEARCH_PLANS => (
            json!({
                "api": text("Only this API's plans: its name or slug, like email-finder. A provider's name goes in query, never here. Every API when left out"),
                "query": text("Words that must all appear in the provider's or plan's name, like bright data"),
                "sort": {
                    "type": "string",
                    "enum": ["score", "provider", "price"],
                    "description": "score (best first, the default), provider (A to Z) or price ($ per 1,000, lowest first)",
                },
                "limit": count(1, Some(50), "How many plans to give, 1 to 50. 10 when left out"),
                "offset": count(0, None, "How many found plans to skip first. 0 when left out"),
            }),
            vec![],
        ),
        _ => (
            json!({
                "slug": text("The provider's slug, like bright-data, or its name, like Bright Data: the name is made a slug"),
                "limit": count(1, Some(200), "How many of its APIs to give, its best rank first, 1 to 200. 10 when left out"),
            }),
            vec!["slug"],
        ),
    };
    let mut schema = HashMap::from([
        ("type".to_owned(), json!("object")),
        ("properties".to_owned(), properties),
    ]);
    if !required.is_empty() {
        schema.insert("required".to_owned(), json!(required));
    }
    schema
}

fn definition(name: &str, about: &str) -> Tool {
    Tool {
        tp: ToolType::Function,
        function: Function {
            name: name.to_owned(),
            description: Some(about.to_owned()),
            parameters: Some(parameters(name)),
            #[cfg(feature = "mistralrs-0-9")]
            strict: None,
        },
    }
}

/// Arguments as a model wrote them, decoded: none at all when it wrote none, `""` or `null`.
fn arguments<A: DeserializeOwned + Default>(name: &str, arguments: &str) -> Result<A, Error> {
    let arguments = arguments.trim();
    if arguments.is_empty() || arguments == "null" {
        return Ok(A::default());
    }
    serde_json::from_str(arguments).map_err(|error| {
        Error::Advice(format!(
            "The arguments are no JSON object of {name}'s parameters: {error}"
        ))
    })
}

/// One call of the tool named `name`, with the arguments a model wrote: the API's answer as the model reads it.
pub(crate) async fn call(client: Arc<Client>, name: String, args: String) -> Result<String, Error> {
    let answer = match name.as_str() {
        LIST_APIS => logic::list_apis(&client, arguments(&name, &args)?).await,
        BEST_PLANS => logic::best_plans(&client, arguments(&name, &args)?).await,
        SEARCH_PLANS => logic::search_plans(&client, arguments(&name, &args)?).await,
        PROVIDER => logic::provider(&client, arguments(&name, &args)?).await,
        _ => {
            return Err(Error::Advice(format!(
                "No Datacircle tool is named {name:?}: its tools are {}",
                crate::NAMES.join(", ")
            )));
        }
    }?;
    serde_json::to_string(&answer).map_err(|error| Error::Decode(error.to_string()))
}

fn one(datacircle: &Datacircle, name: &'static str, about: &str) -> DatacircleTool {
    let client = Arc::clone(&datacircle.client);
    let sync_client = Arc::clone(&client);
    let sync = move |called: &CalledFunction| -> anyhow::Result<String> {
        let (client, args) = (Arc::clone(&sync_client), called.arguments.clone());
        runtime::block(call(client, name.to_owned(), args)).map_err(anyhow::Error::from)
    };
    #[cfg(feature = "mistralrs-0-9")]
    let callback: Arc<ToolCallback> =
        Arc::new(move |called: &CalledFunction, _: &crate::mcp::ToolCallContext| sync(called));
    #[cfg(not(feature = "mistralrs-0-9"))]
    let callback: Arc<ToolCallback> = Arc::new(sync);
    let async_callback: Arc<AsyncToolCallback> = Arc::new(move |called: CalledFunction| {
        let client = Arc::clone(&client);
        Box::pin(async move {
            runtime::run(call(client, name.to_owned(), called.arguments))
                .await
                .map_err(anyhow::Error::from)
        })
    });
    DatacircleTool {
        name: name.to_owned(),
        tool: definition(name, about),
        callback,
        async_callback,
    }
}

pub(crate) fn all(datacircle: &Datacircle) -> Vec<DatacircleTool> {
    vec![
        one(datacircle, LIST_APIS, LIST_APIS_ABOUT),
        one(datacircle, BEST_PLANS, BEST_PLANS_ABOUT),
        one(datacircle, SEARCH_PLANS, SEARCH_PLANS_ABOUT),
        one(datacircle, PROVIDER, PROVIDER_ABOUT),
    ]
}
