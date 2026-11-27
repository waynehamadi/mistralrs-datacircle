//! The runtime every call of the tools runs on: one thread of its own, started at the first call. A sync callback
//! then waits on a call from any thread, an engine's async one included, and the HTTP client's connections live on one
//! runtime as long as the process does.

use std::{future::Future, sync::OnceLock};

use tokio::runtime::{Builder, Runtime};

use crate::Error;

fn runtime() -> Result<&'static Runtime, Error> {
    static RUNTIME: OnceLock<Result<Runtime, String>> = OnceLock::new();
    RUNTIME
        .get_or_init(|| {
            Builder::new_multi_thread()
                .worker_threads(1)
                .thread_name("datacircle")
                .enable_all()
                .build()
                .map_err(|error| error.to_string())
        })
        .as_ref()
        .map_err(|error| Error::Network(format!("no runtime to call it on: {error}")))
}

/// Runs `call` on the tools' runtime and awaits it, from any executor.
pub(crate) async fn run<T, F>(call: F) -> Result<T, Error>
where
    T: Send + 'static,
    F: Future<Output = Result<T, Error>> + Send + 'static,
{
    runtime()?
        .spawn(call)
        .await
        .unwrap_or_else(|error| Err(Error::Network(format!("the call stopped: {error}"))))
}

/// Runs `call` on the tools' runtime and blocks the thread until it ends.
pub(crate) fn block<T, F>(call: F) -> Result<T, Error>
where
    T: Send + 'static,
    F: Future<Output = Result<T, Error>> + Send + 'static,
{
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    runtime()?.spawn(async move {
        let _ = sender.send(call.await);
    });
    receiver
        .recv()
        .unwrap_or_else(|_| Err(Error::Network("the call stopped".to_owned())))
}
