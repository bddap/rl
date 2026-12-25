use std::collections::BTreeMap;

use crate::reader::Reader;

use crate::sim::{
    Attempt, ExtractionPoint, JumpWindows, Lane, Outcome, Player, PlayerId, PlayerStatus, Route,
};
use crate::wire::{pos_bytes, pos_from_bytes};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreSnapshot {
    /// The tick this snapshot is OF. A snapshot is a FULL state, so it versions the roster
    /// too — no separate roster epoch. (Clients adopt snapshots in arrival order:
    /// [`crate::client::ClientSim::apply_core_snapshot`].)
    pub tick: u64,
    pub players: BTreeMap<PlayerId, Player>,
    /// The run's objective point — per-run state since rl#305 (the host draws the
    /// spawn layout), so the host ships it like every other host-owned fact and a
    /// client never trusts its own placeholder derivation.
    pub extraction: ExtractionPoint,
    pub outcome: Outcome,
    /// The participant set the server owns (sorted, deduped) — the server ships the roster;
    /// clients adopt it, never negotiate it. Not in
    /// [`Sim::state_hash`](crate::sim::Sim::state_hash) (config-level, not evolving state),
    /// so the round-trip test asserts it separately.
    pub roster: Vec<PlayerId>,
    /// Per player, the first [`TickMsg::issue_tick`](crate::client::TickMsg::issue_tick) NOT
    /// yet consumed into this state — the input watermark a remote client prunes + replays its
    /// own prediction window against
    /// ([`ClientSim::reconcile_local_prediction`](crate::client::ClientSim::reconcile_local_prediction)).
    /// The host steps at its own pace and consumes a remote's inputs as they arrive
    /// ([`crate::server`]), so consumption trails issuance by the transit lag — this map is
    /// what keeps the client's replay exact. SERVER-owned coordination metadata, not sim state:
    /// [`Sim::core_snapshot`](crate::sim::Sim::core_snapshot) leaves it empty, the server
    /// stamps it, and the client's `ClientSim` stashes + re-stamps it, so it is outside
    /// `state_hash` (like `roster`).
    pub input_next: BTreeMap<PlayerId, u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapshotDecodeError {
    Truncated,
    BadTag,
    TrailingBytes,
}

impl std::fmt::Display for SnapshotDecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let msg = match self {
            Self::Truncated => "snapshot buffer ended mid-field",
            Self::BadTag => "snapshot held an unknown enum tag",
            Self::TrailingBytes => "trailing bytes after a complete snapshot",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for SnapshotDecodeError {}

impl CoreSnapshot {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.tick.to_le_bytes());

        out.extend_from_slice(&(self.players.len() as u32).to_le_bytes());
        for (id, player) in &self.players {
            out.push(id.0);
            out.extend_from_slice(&pos_bytes(player.pos()));
            out.extend_from_slice(&player.yaw().to_le_bytes());
            out.push(player.status().tag());
            out.extend_from_slice(&player.alt().to_le_bytes());
            let vel = player.vel();
            out.extend_from_slice(&vel.x.to_le_bytes());
            out.extend_from_slice(&vel.y.to_le_bytes());
            out.extend_from_slice(&vel.z.to_le_bytes());
            out.push(player.sliding() as u8);
            out.push(player.jump().coyote);
            out.push(player.jump().buffer);
        }

        out.extend_from_slice(&pos_bytes(self.extraction.pos()));
        out.extend_from_slice(&self.extraction.gate_yaw.to_le_bytes());
        out.push(
            (self.extraction.hatchling_saved as u8) << 2
                | (self.extraction.route as u8) << 1
                | self.extraction.inbound as u8,
        );
        out.push(self.extraction.lane as u8);
        for attempt in [self.extraction.rattle, self.extraction.drop_line] {
            match attempt {
                None => out.push(0),
                Some(a) => {
                    out.push(if a.hit { 2 } else { 1 });
                    out.extend_from_slice(&a.tick.to_le_bytes());
                }
            }
        }

        out.extend_from_slice(
            &self
                .extraction
                .line_arrival
                .unwrap_or_default()
                .to_le_bytes(),
        );
        out.push(self.outcome.tag());

        out.extend_from_slice(&(self.roster.len() as u32).to_le_bytes());
        for id in &self.roster {
            out.push(id.0);
        }

        out.extend_from_slice(&(self.input_next.len() as u32).to_le_bytes());
        for (id, next) in &self.input_next {
            out.push(id.0);
            out.extend_from_slice(&next.to_le_bytes());
        }

        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SnapshotDecodeError> {
        let mut r = Reader::new(bytes);

        let tick = u64::from_le_bytes(r.take()?);

        let n_players = u32::from_le_bytes(r.take::<4>()?) as usize;
        let mut players = BTreeMap::new();
        for _ in 0..n_players {
            let id = PlayerId(r.byte()?);
            let pos = pos_from_bytes(r.take()?);
            let yaw = i32::from_le_bytes(r.take()?);
            let status = PlayerStatus::from_tag(r.byte()?).ok_or(SnapshotDecodeError::BadTag)?;
            let alt = i64::from_le_bytes(r.take()?);
            let vel = crate::sim::Vel {
                x: i64::from_le_bytes(r.take()?),
                y: i64::from_le_bytes(r.take()?),
                z: i64::from_le_bytes(r.take()?),
            };
            let sliding = match r.byte()? {
                0 => false,
                1 => true,
                _ => return Err(SnapshotDecodeError::BadTag),
            };
            let jump = JumpWindows {
                coyote: r.byte()?,
                buffer: r.byte()?,
            };
            players.insert(
                id,
                Player::from_parts(pos, yaw, status, alt, vel, sliding, jump),
            );
        }

        let pos = pos_from_bytes(r.take()?);
        let gate_yaw = u16::from_le_bytes(r.take()?);
        let flags = r.byte()?;
        let hatchling_saved = flags & 4 != 0;
        let (route, inbound) = match flags {
            0 | 4 => (Route::FarBank, false),
            1 | 5 => (Route::FarBank, true),
            2 => (Route::Switchback, false),
            3 => (Route::Switchback, true),
            _ => return Err(SnapshotDecodeError::BadTag),
        };

        let lane = match r.byte()? {
            0 => Lane::Absent,
            1 => Lane::Blocked,
            2 => Lane::Clear,
            _ => return Err(SnapshotDecodeError::BadTag),
        };
        let mut attempt = || {
            let tag = r.byte()?;
            if tag == 0 {
                return Ok(None);
            }
            let at = u64::from_le_bytes(r.take()?);
            if tag > 2 || at == 0 || at > tick {
                return Err(SnapshotDecodeError::BadTag);
            }
            Ok(Some(Attempt {
                tick: at,
                hit: tag == 2,
            }))
        };
        let rattle = attempt()?;
        let drop_line = attempt()?;
        if lane == Lane::Absent && rattle.is_some_and(|a| a.hit) {
            return Err(SnapshotDecodeError::BadTag);
        }
        let line_arrival = match u64::from_le_bytes(r.take()?) {
            0 => None,
            t if t <= tick.saturating_add(route.forecast()) => Some(t),
            _ => return Err(SnapshotDecodeError::BadTag),
        };
        let outcome = Outcome::from_tag(r.byte()?).ok_or(SnapshotDecodeError::BadTag)?;

        if (outcome != Outcome::Ongoing && inbound)
            || (outcome == Outcome::PlaneStrike && lane == Lane::Absent)
        {
            return Err(SnapshotDecodeError::BadTag);
        }

        let n_roster = u32::from_le_bytes(r.take::<4>()?) as usize;
        let mut roster = Vec::new();
        for _ in 0..n_roster {
            roster.push(PlayerId(r.byte()?));
        }

        let n_watermarks = u32::from_le_bytes(r.take::<4>()?) as usize;
        let mut input_next = BTreeMap::new();
        for _ in 0..n_watermarks {
            let id = PlayerId(r.byte()?);
            input_next.insert(id, u64::from_le_bytes(r.take()?));
        }

        if !r.is_empty() {
            return Err(SnapshotDecodeError::TrailingBytes);
        }
        Ok(Self {
            tick,
            players,
            extraction: ExtractionPoint {
                route,
                pos,
                gate_yaw,
                inbound,
                lane,
                rattle,
                drop_line,
                line_arrival,
                hatchling_saved,
            },
            outcome,
            roster,
            input_next,
        })
    }
}

impl From<crate::reader::Truncated> for SnapshotDecodeError {
    fn from(_: crate::reader::Truncated) -> Self {
        Self::Truncated
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::{Input, Sim};

    fn sample() -> CoreSnapshot {
        let mut sim = Sim::new(9, &[PlayerId(0), PlayerId(1)]);
        let inputs = BTreeMap::from([
            (PlayerId(0), Input::default()),
            (PlayerId(1), Input::default()),
        ]);
        sim.step(&inputs, &BTreeMap::new());
        let mut snap = sim.core_snapshot();
        // A mid-air walker with carried momentum (rl#355), so the roundtrip carries
        // nonzero altitude/velocity — not just the all-zero spawn state.
        let p = snap.players[&PlayerId(1)];
        snap.players.insert(
            PlayerId(1),
            Player::from_parts(
                p.pos(),
                p.yaw(),
                p.status(),
                4321,
                crate::sim::Vel { x: 9, y: -8, z: 7 },
                true,
                JumpWindows {
                    coyote: 3,
                    buffer: 2,
                },
            ),
        );
        // Server-stamped watermarks (`Sim::core_snapshot` leaves them empty) — nonempty here so
        // the roundtrip exercises the map encoding.
        snap.input_next = BTreeMap::from([(PlayerId(0), 7), (PlayerId(1), 0)]);
        snap
    }

    #[test]
    fn a_strike_requires_sally_and_ends_the_approach() {
        let mut snap = sample();
        snap.outcome = Outcome::PlaneStrike;
        assert_eq!(
            CoreSnapshot::from_bytes(&snap.to_bytes()),
            Err(SnapshotDecodeError::BadTag)
        );
        snap.extraction.lane = Lane::Blocked;
        snap.extraction.inbound = true;
        assert_eq!(
            CoreSnapshot::from_bytes(&snap.to_bytes()),
            Err(SnapshotDecodeError::BadTag)
        );
    }

    #[test]
    fn bytes_roundtrip_is_exact() {
        let snap = sample();
        assert_eq!(CoreSnapshot::from_bytes(&snap.to_bytes()).unwrap(), snap);
    }

    #[test]
    fn a_saved_hatchling_belongs_to_far_bank_even_during_another_pass() {
        let mut snap = sample();
        snap.extraction.hatchling_saved = true;
        snap.extraction.inbound = true;
        assert_eq!(CoreSnapshot::from_bytes(&snap.to_bytes()).unwrap(), snap);
        snap.extraction.route = Route::Switchback;
        assert_eq!(
            CoreSnapshot::from_bytes(&snap.to_bytes()),
            Err(SnapshotDecodeError::BadTag)
        );
    }

    #[test]
    fn line_cannot_arrive_beyond_the_forecast() {
        let mut snap = sample();
        for (route, limit) in [(Route::FarBank, 45), (Route::Switchback, 21)] {
            snap.extraction.route = route;
            snap.extraction.line_arrival = Some(snap.tick + limit);
            assert_eq!(CoreSnapshot::from_bytes(&snap.to_bytes()).unwrap(), snap);
            snap.extraction.line_arrival = Some(snap.tick + limit + 1);
            assert_eq!(
                CoreSnapshot::from_bytes(&snap.to_bytes()),
                Err(SnapshotDecodeError::BadTag)
            );
        }
    }

    #[test]
    fn truncated_buffer_is_rejected() {
        let bytes = sample().to_bytes();
        assert_eq!(
            CoreSnapshot::from_bytes(&bytes[..bytes.len() - 1]),
            Err(SnapshotDecodeError::Truncated)
        );
        assert_eq!(
            CoreSnapshot::from_bytes(&[]),
            Err(SnapshotDecodeError::Truncated)
        );
    }

    #[test]
    fn snapshot_ends_at_last_input_watermark() {
        let mut snap = sample();
        let watermark = 0x0102_0304_0506_0708u64;
        snap.input_next.insert(PlayerId(1), watermark);
        let mut bytes = snap.to_bytes();
        assert!(bytes.ends_with(&watermark.to_le_bytes()));
        bytes.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            CoreSnapshot::from_bytes(&bytes),
            Err(SnapshotDecodeError::TrailingBytes)
        );
    }

    #[test]
    fn trailing_bytes_are_rejected() {
        let mut bytes = sample().to_bytes();
        bytes.push(0);
        assert_eq!(
            CoreSnapshot::from_bytes(&bytes),
            Err(SnapshotDecodeError::TrailingBytes)
        );
    }

    #[test]
    fn unknown_status_tag_is_rejected() {
        let status_off = 8 + 4 + 1 + 8 + 8 + 4;
        let mut bytes = sample().to_bytes();
        bytes[status_off] = 99;
        assert_eq!(
            CoreSnapshot::from_bytes(&bytes),
            Err(SnapshotDecodeError::BadTag)
        );
    }
}
