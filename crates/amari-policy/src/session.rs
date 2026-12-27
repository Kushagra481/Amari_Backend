//! Recorded sessions: the inputs of every update as MessagePack, one length-prefixed record each.
//!
//! The bridge writes them during a MonoGS run. Replaying one reproduces the decisions without a GPU.

use std::io::{self, Read, Write};

use crate::{Decision, MemoryManager, PolicyConfig};
use amari_core::{Gaussian, GaussianId, ViewId, ViewInformation};
use serde::{Deserialize, Serialize};

/// Increase when the layout of a record changes.
pub const FORMAT: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Record {
    Header {
        format: u32,
        config: PolicyConfig,
    },
    Update {
        version: u64,
        ids: Vec<GaussianId>,
        positions: Vec<[f32; 3]>,
        opacities: Vec<f32>,
        window: Vec<ViewId>,
        views: Vec<ViewInformation>,
        parameters: Vec<Gaussian>,
        committed: u64,
        decision: Box<Decision>,
    },
}

fn invalid(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error.to_string())
}

pub fn write_record(out: &mut impl Write, record: &Record) -> io::Result<()> {
    let bytes = rmp_serde::to_vec(record).map_err(invalid)?;
    out.write_all(&(bytes.len() as u64).to_le_bytes())?;
    out.write_all(&bytes)
}

pub fn read_record(input: &mut impl Read) -> io::Result<Option<Record>> {
    let mut length = [0; 8];
    if input.read(&mut length[..1])? == 0 {
        return Ok(None);
    }
    input.read_exact(&mut length[1..])?;
    let length = u64::from_le_bytes(length);
    let mut bytes = Vec::new();
    // `take` instead of a pre-sized buffer: a corrupt length must not allocate gigabytes.
    if input.take(length).read_to_end(&mut bytes)? as u64 != length {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    rmp_serde::from_slice(&bytes).map(Some).map_err(invalid)
}

/// Feeds a session to a fresh manager. Returns the number of updates and how many decisions differ from
/// the recorded ones; with an unchanged configuration that must be none.
pub fn replay(input: &mut impl Read, config: Option<PolicyConfig>) -> io::Result<(usize, usize)> {
    let Some(Record::Header { format, config: recorded }) = read_record(input)? else {
        return Err(invalid("the session has no header"));
    };
    if format != FORMAT {
        return Err(invalid(format!("session format {format}, expected {FORMAT}")));
    }
    let mut manager = MemoryManager::new(config.unwrap_or(recorded)).map_err(invalid)?;
    let (mut updates, mut different) = (0, 0);
    while let Some(record) = read_record(input)? {
        let Record::Update { version, ids, positions, opacities, window, views, parameters, committed, decision } =
            record
        else {
            return Err(invalid("a session has one header"));
        };
        manager.begin(version, &ids, &positions, &opacities, &window).map_err(invalid)?;
        for view in &views {
            manager.observe(view).map_err(invalid)?;
        }
        manager.plan().map_err(invalid)?;
        updates += 1;
        different += usize::from(*manager.decide(parameters).map_err(invalid)? != *decision);
        manager.commit(committed).map_err(invalid)?;
    }
    Ok((updates, different))
}
