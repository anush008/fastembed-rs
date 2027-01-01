const DEFAULT_BATCH_SIZE: usize = 32;
const DEFAULT_MAX_LENGTH: usize = 512;

mod bgem3_weights;
mod bm42;
mod init;
mod minicoil;
pub use init::*;

mod r#impl;
