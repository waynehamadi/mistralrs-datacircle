//! Each tool called the three ways a mistral.rs app calls it, on a stub of the API on 127.0.0.1: its sync callback as
//! a model's engine calls it (on a thread of its async runtime), its async callback as an agent does, and
//! `Datacircle::call` for an app that runs the model's tool calls itself. Its answers, its failures (404, 429, 502,
//! down, a timeout), what the model reads of each, and every call asking for a packed answer. `DATACIRCLE_LIVE=1`
//! calls the API itself too.

mod common;

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use common::{Answer, Request, closed_address, serve};
use mistralrs_datacircle::{CalledFunction, Datacircle, Error, NAMES, ToolType};

/// The three ways mistral.rs calls a tool.
#[derive(Clone, Copy, Debug)]
enum How {
    /// A model's builder: `with_tool_callback_and_tool`, its sync callback.
    Builder,
    /// An agent: `AgentBuilder::with_async_tool`, its async callback.
    Agent,
    /// An app that runs the model's tool calls itself: `Datacircle::call`.
    App,
}

const HOWS: [How; 3] = [How::Builder, How::Agent, How::App];

/// What a call gave: what the model reads, and the failure, if it failed: its HTTP status and whether to retry.
#[derive(Debug)]
enum Got {
    Output(String),
    Failed {
        words: String,
        status: Option<u16>,
        retryable: bool,
    },
}

impl Got {
    fn text(&self) -> &str {
        match self {
            Got::Output(text) => text,
            Got::Failed { words, .. } => words,
        }
    }
}

fn failed(error: &anyhow::Error) -> Got {
    let ours = error.downcast_ref::<Error>().expect("the crate's Error");
    Got::Failed {
        words: error.to_string(),
        status: ours.status(),
        retryable: ours.is_retryable(),
    }
}

async fn call(datacircle: &Datacircle, how: How, name: &str, args: &str) -> Got {
    let called = CalledFunction {
        name: name.to_owned(),
        arguments: args.to_owned(),
    };
    let tool = || {
        datacircle
            .tools()
            .into_iter()
            .find(|tool| tool.name == name)
            .expect("one of the four")
    };
    let result = match how {
        // As mistral.rs's engine calls it: on a thread of its runtime, which the callback blocks.
        #[cfg(feature = "mistralrs-0-9")]
        How::Builder => (tool().callback)(&called, &Default::default()),
        #[cfg(not(feature = "mistralrs-0-9"))]
        How::Builder => (tool().callback)(&called),
        How::Agent => (tool().async_callback)(called).await,
        How::App => datacircle.call(&called).await.map_err(anyhow::Error::from),
    };
    match result {
        Ok(text) => Got::Output(text),
        Err(error) => failed(&error),
    }
}

async fn stub(paths: Arc<Mutex<Vec<String>>>) -> String {
    serve(move |request: Request| {
        let paths = Arc::clone(&paths);
        async move {
            paths.lock().unwrap().push(request.target.clone());
            let api = request.query("api").unwrap_or_default();
            let query = request.query("query").unwrap_or_default();
            match request.path() {
                "/apis" => Answer::json(
                    200,
                    r#"[{"api":"Employee profile","slug":"linkedin-profile","sheetPage":"s"},{"api":"Employee email","slug":"email-finder","plans":3}]"#,
                ),
                "/apis/email-finder/best" => {
                    Answer::json(200, r#"{"api":"Employee email","plans":[{"provider":"A","rank":1,"terms":"long"}]}"#)
                }
                "/plans" if ["Bright Data", "bright-data", "Email-finder", "employee email"].contains(&api.as_str()) => {
                    Answer::json(400, r#"{"error":"api must be one of: Employee email"}"#)
                }
                "/plans" if query.contains('-') => Answer::json(200, r#"{"total":0,"plans":[]}"#),
                "/plans" => Answer::json(200, r#"{"total":1,"plans":[{"provider":"Bright Data","rank":2}]}"#),
                // As the API answers plans=best: each API's best plan alone, and how many it has there.
                "/providers/bright-data" if request.query("plans").as_deref() == Some("best") => Answer::json(
                    200,
                    r#"{"provider":"Bright Data","slug":"bright-data","apis":[{"api":"Employee profile","slug":"linkedin-profile","rank":null,"planCount":1,"plans":[{"plan":"C"}]},{"api":"Employee email","slug":"email-finder","rank":4,"planCount":2,"plans":[{"plan":"A","rank":4,"score":60}]}]}"#,
                ),
                "/providers/bright-data" if request.query("plans").as_deref() == Some("none") => Answer::json(
                    200,
                    r#"{"provider":"Bright Data","slug":"bright-data","apis":[{"api":"Employee email","rank":4,"planCount":2}]}"#,
                ),
                // An API's entry with no plans key, as plans=none gives it.
                "/providers/bare" => Answer::json(200, r#"{"provider":"Bare","apis":[{"api":"Employee email","rank":2,"planCount":5}]}"#),
                "/providers/bright-data" => Answer::json(
                    200,
                    r#"{"provider":"Bright Data","apis":[{"api":"Employee profile","plans":[{"plan":"C"}]},{"api":"Employee email","rank":4,"plans":[{"plan":"B","rank":9},{"plan":"A","rank":4}]}]}"#,
                ),
                "/providers/down" => Answer::status(502),
                "/providers/html" => Answer::status(200).header("Content-Type", "text/html"),
                _ => Answer::json(404, r#"{"error":"no API has the slug nope"}"#),
            }
        }
    })
    .await
}

#[test]
fn definitions() {
    let tools = Datacircle::new().tools();
    let names: Vec<&str> = tools.iter().map(|tool| tool.name.as_str()).collect();
    assert_eq!(names, NAMES);
    for tool in &tools {
        let function = &tool.tool.function;
        assert_eq!(function.name, tool.name);
        assert!(matches!(tool.tool.tp, ToolType::Function));
        assert!(
            function
                .description
                .as_deref()
                .unwrap_or_default()
                .contains("https://datacircle.dev"),
            "{}",
            tool.name
        );
        let schema = function.parameters.as_ref().expect("a schema");
        assert_eq!(schema["type"], "object", "{}", tool.name);
        assert!(schema["properties"].is_object(), "{}", tool.name);
        // As a request sends it to the model: OpenAI's function tool.
        let sent = serde_json::to_value(&tool.tool).unwrap();
        assert_eq!(sent["type"], "function", "{}", tool.name);
        assert_eq!(sent["function"]["parameters"]["type"], "object", "{}", tool.name);
    }
    let required = |name: &str| {
        let tool = tools.iter().find(|tool| tool.name == name).unwrap();
        tool.tool.function.parameters.as_ref().unwrap().get("required").cloned()
    };
    assert_eq!(required("datacircle_best_plans"), Some(serde_json::json!(["slug"])));
    assert_eq!(required("datacircle_provider"), Some(serde_json::json!(["slug"])));
    assert_eq!(required("datacircle_list_apis"), None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn calls() {
    let paths = Arc::new(Mutex::new(Vec::new()));
    let base = stub(Arc::clone(&paths)).await;
    let datacircle = Datacircle::builder().base_url(&base).build();
    for how in HOWS {
        paths.lock().unwrap().clear();
        let cases: &[(&str, &str, bool, &str)] = &[
            ("datacircle_list_apis", r#"{"query":"email"}"#, false, r#""total":1"#),
            ("datacircle_list_apis", r#"{}"#, false, r#""total":2"#),
            (
                "datacircle_best_plans",
                r#"{"slug":"Email Finder","limit":"2"}"#,
                false,
                r#""provider":"A""#,
            ),
            (
                "datacircle_search_plans",
                r#"{"api":"Bright Data"}"#,
                false,
                "No API is named",
            ),
            (
                "datacircle_search_plans",
                r#"{"api":"Bright Data","query":"growth"}"#,
                true,
                r#"No API is named "Bright Data". datacircle_list_apis gives every API's name and slug."#,
            ),
            (
                "datacircle_search_plans",
                r#"{"api":"bright-data","query":null}"#,
                false,
                r#"these are the plans whose name holds \"bright data\".","plans":[{"provider":"Bright Data""#,
            ),
            (
                "datacircle_search_plans",
                r#"{"query":"bright-data","sort":"price","limit":null}"#,
                false,
                r#""plans":[{"provider":"Bright Data""#,
            ),
            (
                "datacircle_provider",
                r#"{"slug":"Bright Data"}"#,
                false,
                r#""apis":[{"api":"Employee email","best":{"plan":"A""#,
            ),
            (
                "datacircle_provider",
                r#"{"slug":"bright-data","limit":1}"#,
                false,
                r#""ranked":1,"slug":"bright-data","total":2"#,
            ),
            (
                "datacircle_provider",
                r#"{"slug":"Bright Data"}"#,
                false,
                r#""best":{"plan":"A","score":60},"plans":2,"rank":4"#,
            ),
            (
                "datacircle_provider",
                r#"{"slug":"bare"}"#,
                false,
                r#""apis":[{"api":"Employee email","plans":5,"rank":2}]"#,
            ),
            (
                "datacircle_provider",
                r#"{"slug":"bright-data","limit":1}"#,
                false,
                r#"{"about":"Bright Data has plans on 2 APIs on Datacircle and a rank on 1 of them (1 is the best). Its best rank: 4, on Employee email.","apis":["#,
            ),
            (
                "datacircle_best_plans",
                r#"{"slug":"nope"}"#,
                true,
                "no API has the slug nope. datacircle_list_apis gives every API's slug. A provider's plans: datacircle_search_plans",
            ),
            (
                "datacircle_best_plans",
                r#"{"slug":"bright data"}"#,
                true,
                "Bright Data is a provider, not an API: datacircle_provider with slug bright-data gives its rank and best plan on each API. datacircle_list_apis gives every API's slug.",
            ),
            (
                "datacircle_best_plans",
                r#"{"provider":"Bright Data","limit":2}"#,
                true,
                "Give an API's slug, like email-finder: datacircle_list_apis gives every slug. A provider's plans:",
            ),
            (
                "datacircle_list_apis",
                r#"{"query":"Bright Data"}"#,
                false,
                r#""note":"No API's name holds every word of \"Bright Data\". A provider's plans: datacircle_search_plans"#,
            ),
            (
                "datacircle_provider",
                r#"{"slug":"down"}"#,
                true,
                "Datacircle's API answered 502: try again later",
            ),
            (
                "datacircle_provider",
                r#"{"slug":"html"}"#,
                true,
                "Datacircle's API answered no JSON: ",
            ),
            (
                "datacircle_provider",
                r#"{"slug":"nope"}"#,
                true,
                "no API has the slug nope. datacircle_search_plans with words of its name as query gives each plan's provider.",
            ),
            ("datacircle_list_apis", "null", false, r#""total":2"#),
            ("datacircle_list_apis", "", false, r#""total":2"#),
            (
                "datacircle_list_apis",
                r#"{"query":"employee email"}"#,
                false,
                r#"{"apis":[{"api":"Employee email""#,
            ),
            (
                "datacircle_search_plans",
                r#"{"api":"Email-finder","query":"bright data"}"#,
                false,
                r#"{"plans":[{"provider":"Bright Data""#,
            ),
            (
                "datacircle_search_plans",
                r#"{"api":"employee email"}"#,
                false,
                r#"{"plans":[{"provider":"Bright Data""#,
            ),
        ];
        for (name, args, fails, has) in cases {
            let got = call(&datacircle, how, name, args).await;
            assert_eq!(
                matches!(got, Got::Failed { .. }),
                *fails,
                "{how:?} {name}({args}) = {got:?}"
            );
            assert!(
                got.text().contains(has),
                "{how:?} {name}({args}) = {got:?}, want it to hold {has}"
            );
            assert!(
                !got.text().contains("terms") && !got.text().contains("sheetPage"),
                "{how:?} {name} kept a key it drops: {got:?}"
            );
            if let Got::Output(text) = &got {
                assert!(
                    serde_json::from_str::<serde_json::Value>(text).is_ok_and(|value| value.is_object()),
                    "{how:?} {name}({args}): no JSON object: {text}"
                );
            }
        }
        let got = call(
            &datacircle,
            how,
            "datacircle_list_apis",
            r#"{"query":"employee email"}"#,
        )
        .await;
        assert!(
            !got.text().contains("note"),
            "{how:?}: a note on a query an API's name holds every word of: {got:?}"
        );
        let paths = paths.lock().unwrap().clone();
        for path in [
            "/apis/email-finder/best?limit=2",
            "/plans?query=bright+data&sort=price",
            "/plans?api=email-finder&query=bright+data",
            "/plans?api=email-finder",
            "/providers/bright-data?plans=best",
            "/providers/bright-data?plans=none",
        ] {
            assert!(
                paths.iter().any(|seen| seen == path),
                "{how:?}: no call of {path} in {paths:?}"
            );
        }

        // What a host reads of a failure: its HTTP status, and whether to call again.
        let failure = |got: Got| match got {
            Got::Failed { status, retryable, .. } => (status, retryable),
            Got::Output(text) => panic!("{how:?}: no failure: {text}"),
        };
        assert_eq!(
            failure(call(&datacircle, how, "datacircle_best_plans", r#"{"slug":"nope"}"#).await),
            (Some(404), false),
            "{how:?}"
        );
        assert_eq!(
            failure(call(&datacircle, how, "datacircle_best_plans", "{}").await),
            (None, false),
            "{how:?}"
        );
        assert_eq!(
            failure(call(&datacircle, how, "datacircle_provider", r#"{"slug":"down"}"#).await),
            (Some(502), true),
            "{how:?}"
        );
        let bad = call(
            &datacircle,
            how,
            "datacircle_best_plans",
            r#"{"slug":"email-finder","limit":[2]}"#,
        )
        .await;
        assert!(
            matches!(&bad, Got::Failed { words, .. } if words.starts_with("The arguments are no JSON object of datacircle_best_plans's parameters")),
            "{how:?}: {bad:?}"
        );
    }

    // A tool of the app's own, sent to Datacircle::call: no call, and the names it takes.
    let before = paths.lock().unwrap().len();
    let other = call(&datacircle, How::App, "get_weather", "{}").await;
    assert!(
        matches!(&other, Got::Failed { words, .. } if words.contains("No Datacircle tool is named \"get_weather\": its tools are datacircle_list_apis")),
        "{other:?}"
    );
    assert_eq!(paths.lock().unwrap().len(), before);

    // A callback registered under another name calls its own tool.
    let tool = datacircle
        .tools()
        .into_iter()
        .find(|tool| tool.name == "datacircle_list_apis")
        .unwrap();
    let renamed = CalledFunction {
        name: "my_list".to_owned(),
        arguments: "{}".to_owned(),
    };
    let got = (tool.async_callback)(renamed).await.unwrap();
    assert!(got.contains(r#""total":2"#), "{got}");
}

/// A model's engine whose runtime has one thread: the sync callback blocks it, and the call still runs.
#[test]
fn sync_callback_on_a_single_threaded_runtime() {
    // The stub on a runtime of its own, as the API is elsewhere.
    let server = tokio::runtime::Runtime::new().unwrap();
    let base = server.block_on(stub(Arc::new(Mutex::new(Vec::new()))));
    let engine = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let datacircle = Datacircle::builder().base_url(&base).build();
    let got = engine.block_on(async { call(&datacircle, How::Builder, "datacircle_list_apis", "{}").await });
    assert!(got.text().contains(r#""total":2"#), "{got:?}");
    // And with no runtime at all.
    let got = block_without_runtime(call(
        &datacircle,
        How::Builder,
        "datacircle_best_plans",
        r#"{"slug":"email-finder"}"#,
    ));
    assert!(got.text().contains(r#""provider":"A""#), "{got:?}");
}

/// Polls a future on this thread with no runtime: the builder path's callback never awaits, so one poll ends it.
fn block_without_runtime<F: std::future::Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    match future.as_mut().poll(&mut context) {
        std::task::Poll::Ready(output) => output,
        std::task::Poll::Pending => panic!("the sync callback awaited"),
    }
}

/// A 429 is waited for once, as its Retry-After says; a second one is the model's to read.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rate_limit() {
    let seen = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&seen);
    let base = serve(move |request: Request| {
        let n = counter.fetch_add(1, Ordering::SeqCst);
        async move {
            match (request.path(), n) {
                ("/apis", 0) => {
                    Answer::json(429, r#"{"error":"Too many calls: 60 a minute"}"#).header("Retry-After", "1")
                }
                ("/apis", _) => Answer::json(200, r#"[{"api":"Employee email","slug":"email-finder"}]"#),
                _ => Answer::json(429, r#"{"error":"Too many calls: 60 a minute"}"#).header("Retry-After", "1"),
            }
        }
    })
    .await;
    let datacircle = Datacircle::builder().base_url(&base).build();
    for how in HOWS {
        seen.store(0, Ordering::SeqCst);
        let started = Instant::now();
        let got = call(&datacircle, how, "datacircle_list_apis", "{}").await;
        assert!(started.elapsed() >= Duration::from_secs(1), "{how:?}: no wait");
        assert!(
            matches!(&got, Got::Output(text) if text.contains("email-finder")),
            "{how:?}: {got:?}"
        );
        assert_eq!(seen.load(Ordering::SeqCst), 2, "{how:?}");

        seen.store(1, Ordering::SeqCst);
        let got = call(&datacircle, how, "datacircle_best_plans", r#"{"slug":"email-finder"}"#).await;
        assert_eq!(
            seen.load(Ordering::SeqCst),
            3,
            "{how:?}: called again after a second 429"
        );
        match got {
            Got::Failed {
                words,
                status,
                retryable,
            } => {
                assert_eq!(words, "Too many calls: 60 a minute", "{how:?}");
                assert_eq!((status, retryable), (Some(429), true), "{how:?}");
            }
            Got::Output(text) => panic!("{how:?}: {text}"),
        }
    }
}

/// Every call asks for a packed answer and reads it unpacked, each way: some of the API's answers pass 10 MB whole.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gzip() {
    let asked = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&asked);
    let base = serve(move |request: Request| {
        let seen = Arc::clone(&seen);
        async move {
            seen.lock().unwrap().push((request.target.clone(), request.gzip()));
            // 2,000 APIs: about 200 kB whole, a few kB packed.
            let many: Vec<String> = (0..2000)
                .map(|n| format!(r#"{{"api":"API {n}","slug":"api-{n}","plans":3,"sheetPage":"https://datacircle.dev/{n}"}}"#))
                .collect();
            match request.path() {
                "/apis" => Answer::json(200, format!("[{}]", many.join(","))),
                "/apis/email-finder/best" => Answer::json(200, r#"{"api":"Employee email","plans":[{"provider":"A","rank":1}]}"#),
                "/plans" => Answer::json(200, r#"{"total":1,"plans":[{"provider":"Bright Data","rank":2}]}"#),
                _ => Answer::json(
                    200,
                    r#"{"provider":"Bright Data","apis":[{"api":"Employee email","rank":4,"planCount":2,"plans":[{"plan":"A","rank":4}]}]}"#,
                ),
            }
        }
    })
    .await;
    let datacircle = Datacircle::builder().base_url(&base).build();
    for how in HOWS {
        asked.lock().unwrap().clear();
        let cases = [
            ("datacircle_list_apis", "{}", r#""total":2000"#),
            (
                "datacircle_best_plans",
                r#"{"slug":"email-finder"}"#,
                r#""provider":"A""#,
            ),
            (
                "datacircle_search_plans",
                r#"{"query":"bright"}"#,
                r#""provider":"Bright Data""#,
            ),
            ("datacircle_provider", r#"{"slug":"bright-data"}"#, r#""plans":2"#),
        ];
        for (name, args, has) in cases {
            let got = call(&datacircle, how, name, args).await;
            assert!(
                matches!(&got, Got::Output(text) if text.contains(has)),
                "{how:?} {name}({args}) = {got:?}, want it to hold {has}"
            );
        }
        let asked = asked.lock().unwrap().clone();
        assert_eq!(asked.len(), 4, "{how:?}: {asked:?}");
        assert!(
            asked.iter().all(|(_, gzip)| *gzip),
            "{how:?}: a call asked no gzip: {asked:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn down_and_timeout() {
    let down = Datacircle::builder().base_url(closed_address().await).build();
    for how in HOWS {
        match call(&down, how, "datacircle_list_apis", "{}").await {
            Got::Failed { words, retryable, .. } => {
                assert!(
                    words.starts_with("Datacircle's API could not be reached: "),
                    "{how:?}: {words}"
                );
                assert!(retryable, "{how:?}");
            }
            got => panic!("{how:?}: {got:?}"),
        }
    }
    let slow = serve(|_| async { Answer::json(200, "[]").after(Duration::from_secs(3)) }).await;
    let slow = Datacircle::builder()
        .base_url(slow)
        .timeout(Duration::from_millis(300))
        .build();
    for how in HOWS {
        let started = Instant::now();
        match call(&slow, how, "datacircle_list_apis", "{}").await {
            Got::Failed { words, .. } => {
                assert_eq!(
                    words, "Datacircle's API did not answer in time: try again later",
                    "{how:?}"
                );
            }
            got => panic!("{how:?}: {got:?}"),
        }
        assert!(started.elapsed() < Duration::from_secs(2), "{how:?}");
    }
}

/// Each tool once on the API itself, each way: `DATACIRCLE_LIVE=1 cargo test --test tools live -- --nocapture`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live() {
    if std::env::var("DATACIRCLE_LIVE").is_err() {
        eprintln!("DATACIRCLE_LIVE is unset: no call of the API itself");
        return;
    }
    let datacircle = Datacircle::new();
    for how in HOWS {
        let cases: &[(&str, &str, bool, &str)] = &[
            (
                "datacircle_list_apis",
                r#"{"query":"email finder","limit":3}"#,
                false,
                r#""slug":"email-finder""#,
            ),
            (
                "datacircle_best_plans",
                r#"{"slug":"email-finder","limit":3}"#,
                false,
                r#""rank":1"#,
            ),
            (
                "datacircle_search_plans",
                r#"{"query":"bright data","sort":"price","limit":3}"#,
                false,
                r#""provider":"Bright Data""#,
            ),
            (
                "datacircle_provider",
                r#"{"slug":"Bright Data","limit":3}"#,
                false,
                r#"{"about":"Bright Data has plans on"#,
            ),
            // plans=best: its best plan on each API, and how many it has there.
            (
                "datacircle_provider",
                r#"{"slug":"bright-data","limit":1}"#,
                false,
                r#""best":{"page":"https://datacircle.dev/"#,
            ),
            (
                "datacircle_best_plans",
                r#"{"slug":"bright-data"}"#,
                true,
                "Bright Data is a provider, not an API: datacircle_provider with slug bright-data",
            ),
            ("datacircle_best_plans", r#"{"slug":"nope-nope"}"#, true, "no API has"),
        ];
        for (name, args, fails, has) in cases {
            let got = call(&datacircle, how, name, args).await;
            println!("{how:?} {name}({args}) = {:.300}", got.text());
            assert_eq!(
                matches!(got, Got::Failed { .. }),
                *fails,
                "{how:?} {name}({args}) = {got:?}"
            );
            assert!(
                got.text().contains(has),
                "{how:?} {name}({args}) = {got:?}, want it to hold {has}"
            );
        }
    }
}
