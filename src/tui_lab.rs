//! The TUI side of the lab, in every build: the real screen with the `lab`
//! feature, a stub without it, so `app.rs` needs no `cfg` of its own.

use crate::session::ChangeKind;

/// What a lab screen asks the app to do after a key.
#[cfg_attr(not(feature = "lab"), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LabOutcome {
    Stay,
    Close,
    /// Show this node in the Graph panel.
    FocusNode(String),
}

/// A lab action for the session timeline.
#[derive(Debug, Clone)]
pub struct LabRecord {
    pub label: String,
    pub summary: String,
    pub change: ChangeKind,
    pub labels: Vec<String>,
    pub edge_types: Vec<String>,
    pub rows: usize,
    pub ms: f64,
}

#[cfg(feature = "lab")]
pub use crate::lab::tui::{HELP_LINES, LabScreen};

#[cfg(not(feature = "lab"))]
pub use stub::{HELP_LINES, LabScreen};

#[cfg(not(feature = "lab"))]
mod stub {
    use super::{LabOutcome, LabRecord};
    use crossterm::event::KeyEvent;
    use nopaldb::Graph;
    use ratatui::{Frame, layout::Rect};

    pub const HELP_LINES: &[&str] = &[];
    const UNAVAILABLE: &str = "this build has no lab; rebuild with `--features lab`";

    #[derive(Default)]
    pub struct LabScreen;

    impl LabScreen {
        pub fn new() -> Self {
            LabScreen
        }
        pub fn is_open(&self) -> bool {
            false
        }
        pub fn open(&mut self, _graph: Graph, _db_path: &str) -> Result<(), String> {
            Err(UNAVAILABLE.into())
        }
        pub fn command(&mut self, _line: &str) -> String {
            UNAVAILABLE.into()
        }
        pub fn handle_key(&mut self, _key: KeyEvent) -> LabOutcome {
            LabOutcome::Close
        }
        pub fn poll(&mut self) -> Vec<LabRecord> {
            Vec::new()
        }
        pub fn draw(&self, _f: &mut Frame, _area: Rect) {}
    }
}
