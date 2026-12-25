//! What argo decided on the way, and warnings: on standard output as they happen, and kept for the result.

use std::sync::Mutex;
use std::time::Instant;

use serde_json::{Value as Json, json};

struct Log {
    start: Instant,
    events: Vec<Json>,
}

/// One calculation per process keeps its events; without one (unit tests) nothing is kept.
static LOG: Mutex<Option<Log>> = Mutex::new(None);

/// Keeps the events from here on.
pub fn start() {
    *LOG.lock().unwrap() = Some(Log { start: Instant::now(), events: Vec::new() });
}

/// Keeps an event without printing it. `more` is an object with further fields.
pub fn record(event: &str, message: &str, more: Json) {
    if let Some(log) = LOG.lock().unwrap().as_mut() {
        let mut line = json!({ "time_s": log.start.elapsed().as_secs_f64(), "event": event, "message": message });
        if let Json::Object(more) = more {
            line.as_object_mut().expect("an object").extend(more);
        }
        log.events.push(line);
    }
}

/// Something argo decided while it was running.
pub fn decision(message: &str) {
    println!("{message}");
    record("decision", message.trim(), json!({}));
}

pub fn warning(message: &str) {
    println!("warning: {message}");
    record("warning", message, json!({}));
}

/// What the user could do better next time.
pub fn recommendation(message: &str) {
    println!("note: {message}");
    record("recommendation", message, json!({}));
}

/// The events kept so far.
pub fn all() -> Vec<Json> {
    LOG.lock().unwrap().as_ref().map_or(Vec::new(), |log| log.events.clone())
}
