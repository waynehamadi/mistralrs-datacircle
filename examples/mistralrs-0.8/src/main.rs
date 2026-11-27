//! The four tools on a mistral.rs 0.8.1 model (crates.io's) run on this computer, each way 0.8.1 runs them: an agent
//! (`with_async_tool`), and an app that runs the model's tool calls itself (`Datacircle::call`). It prints each call the
//! model made, what the tool gave and the model's answer.
//!
//! A model's builder (`with_tool_callback_and_tool`) needs mistral.rs 0.9: 0.8.1's engine, once it holds tool
//! callbacks, sends each chat request back to itself without end, its memory growing until the system kills it.
//!
//! ```sh
//! cargo run --release -- Qwen/Qwen3-1.7B all   # or agent, app
//! ```

use anyhow::Result;
use mistralrs::{AgentBuilder, IsqBits, Model, ModelBuilder, RequestBuilder, TextMessageRole, ToolChoice};
use mistralrs_datacircle::Datacircle;

/// A question for each tool.
const QUESTIONS: [&str; 4] = [
    "What is the slug of Datacircle's API for LinkedIn profiles?",
    "Which 3 providers are best for the email-finder API, and what do 1,000 emails cost with each?",
    "What is Bright Data's cheapest plan on Datacircle? Search the plans by price.",
    "On how many APIs does Bright Data have a rank on Datacircle, and what is its best rank?",
];

const SYSTEM: &str = "Answer with Datacircle's tools, in 3 short lines at most.";

fn short(text: &str) -> String {
    text.chars().take(240).collect::<String>().replace('\n', " ")
}

async fn load(model_id: &str) -> Result<Model> {
    ModelBuilder::new(model_id).with_auto_isq(IsqBits::Four).build().await
}

/// An agent holds the tools, as async tools. The app's route then runs on its model.
async fn agent(model: Model, then_app: bool) -> Result<()> {
    let agent = Datacircle::new()
        .tools()
        .into_iter()
        .fold(AgentBuilder::new(model), |agent, tool| agent.with_async_tool(tool.tool, tool.async_callback))
        .with_system_prompt(format!("{SYSTEM} /no_think"))
        .with_max_iterations(4)
        .build();
    for question in QUESTIONS {
        println!("\n== agent: {question}");
        let response = agent.run(question).await?;
        for step in &response.steps {
            for result in &step.tool_results {
                let call = step.tool_calls.iter().find(|call| call.id == result.tool_call_id);
                let arguments = call.map(|call| call.function.arguments.as_str()).unwrap_or_default();
                match &result.result {
                    Ok(text) => println!("called {}({arguments}) -> {}", result.tool_name, short(text)),
                    Err(error) => println!("called {}({arguments}) -> failed: {error}", result.tool_name),
                }
            }
        }
        println!("answer: {}", response.final_response.as_deref().unwrap_or_default());
    }
    if then_app {
        app(agent.model()).await?;
    }
    Ok(())
}

/// The app sends the tools' definitions with its request and runs the calls the model asks for itself.
async fn app(model: &Model) -> Result<()> {
    let datacircle = Datacircle::new();
    let definitions: Vec<_> = datacircle.tools().into_iter().map(|tool| tool.tool).collect();
    for question in QUESTIONS {
        println!("\n== app: {question}");
        let mut request = RequestBuilder::new()
            .add_message(TextMessageRole::System, SYSTEM)
            .add_message(TextMessageRole::User, question)
            .set_tools(definitions.clone())
            .set_tool_choice(ToolChoice::Auto)
            .enable_thinking(false);
        for _ in 0..4 {
            let response = model.send_chat_request(request.clone()).await?;
            let message = &response.choices[0].message;
            let calls = message.tool_calls.clone().unwrap_or_default();
            if calls.is_empty() {
                println!("answer: {}", message.content.as_deref().unwrap_or_default());
                break;
            }
            request = request.add_message_with_tool_call(
                TextMessageRole::Assistant,
                message.content.clone().unwrap_or_default(),
                calls.clone(),
            );
            for call in calls {
                let answer = match datacircle.call(&call.function).await {
                    Ok(text) => text,
                    Err(error) => format!("{{\"error\": {:?}}}", error.to_string()),
                };
                println!("called {}({}) -> {}", call.function.name, call.function.arguments, short(&answer));
                request = request.add_tool_message(answer, call.id);
            }
        }
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model_id = args.next().unwrap_or_else(|| "Qwen/Qwen3-1.7B".to_owned());
    let route = args.next().unwrap_or_else(|| "all".to_owned());
    match route.as_str() {
        "agent" | "all" => agent(load(&model_id).await?, route == "all").await?,
        "app" => app(&load(&model_id).await?).await?,
        _ => {}
    }
    Ok(())
}
