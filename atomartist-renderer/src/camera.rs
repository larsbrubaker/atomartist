//! Keep AtomArtist's public camera API and its animation integration tests.
pub use agg_view3d::camera::*;

#[cfg(test)]
#[path = "camera_tests.rs"]
mod camera_tests_extracted;
