//! Kohn-Sham: the edges that take the place of those of `hf` where the energy has a functional of the density.
//!
//! There are none yet: every calculation with a functional has no plan and says so.

use crate::planner::Edge;

/// Every edge of Kohn-Sham alone.
pub fn edges() -> Vec<Box<dyn Edge>> {
    Vec::new()
}
