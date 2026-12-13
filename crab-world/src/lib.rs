use bevy::prelude::*;

pub mod asset_pack;
pub mod assets;
pub mod chord;
pub mod controls;
pub mod eval;
pub mod fnv;
pub mod headless;
pub mod physics;
pub mod policy;
pub mod sally;
pub mod terrain;
pub mod train;
pub mod vehicle;

#[cfg(feature = "render")]
pub mod app_boot;
#[cfg(feature = "render")]
pub mod debug_overlay;
#[cfg(feature = "render")]
pub mod frame_telemetry;
#[cfg(feature = "render")]
pub mod ground;
/// The d-pad instrument (rl#359): code entry sounds notes; wired by
/// [`chord::install_chords`].
#[cfg(feature = "render")]
pub mod instrument;
#[cfg(feature = "render")]
/// The moon — THE light source (rl#374). Its plugin rides [`sky::NightSkyPlugin`].
#[cfg(feature = "render")]
pub mod moon;

#[cfg(feature = "render")]
pub mod scatter;
#[cfg(feature = "render")]
pub mod screenshot;
/// Procedural night-sky skybox; the `net` crate's app builders add its
/// [`sky::NightSkyPlugin`].
#[cfg(feature = "render")]
pub mod sky;
#[cfg(feature = "render")]
pub mod wav;

/// The render-surface knobs, flattened by every binary that opens a view on the world.
#[cfg(feature = "render")]
#[derive(clap::Args, Debug, Clone, Copy, Default)]
pub struct RenderArgs {
    /// Moon compass direction, degrees around +Y (rl#374). Setting this (or
    /// elevation) freezes sky motion so the pose holds; add --moon-timescale
    /// to move anyway.
    #[arg(long, env = "RL_MOON_AZIMUTH_DEG", allow_hyphen_values = true,
          value_parser = parse_finite_f32)]
    pub moon_azimuth_deg: Option<f32>,
    /// Moon height above the horizon, degrees (90 = zenith). Freezes sky
    /// motion like --moon-azimuth-deg.
    #[arg(long, env = "RL_MOON_ELEVATION_DEG", allow_hyphen_values = true,
          value_parser = parse_finite_f32)]
    pub moon_elevation_deg: Option<f32>,
    /// Moonlight + disc hue, degrees on the HSL wheel.
    #[arg(long, env = "RL_MOON_HUE_DEG", allow_hyphen_values = true,
          value_parser = parse_finite_f32)]
    pub moon_hue_deg: Option<f32>,
    /// Moon phase, wrapping [0, 1): 0 = new, 0.5 = full. Drives luminosity.
    /// Live even with motion on — the sweep advances it from here.
    #[arg(long, env = "RL_MOON_PHASE", allow_hyphen_values = true,
          value_parser = parse_finite_f32)]
    pub moon_phase: Option<f32>,
    /// Sky-motion timescale, sim seconds per real second (rl#374); default 24
    /// (a day-length moon traversal per real hour). 0 freezes the sky. Finite
    /// only: this knob feeds the motion clock's ACCUMULATOR, where one NaN/inf
    /// frame is permanent, not a one-frame glitch — so it dies at parse.
    #[arg(long, env = "RL_MOON_TIMESCALE", allow_hyphen_values = true,
          value_parser = parse_finite_f32)]
    pub moon_timescale: Option<f32>,
}

/// A finite f32 CLI value — NaN/inf die at parse, t=0 (the rl#275 standard),
/// instead of poisoning whatever consumes them. THE one implementation
pub fn parse_finite_f32(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|e| format!("{e}"))?;
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!("{v} is not finite"))
    }
}

#[cfg(feature = "render")]
impl RenderArgs {
    /// The boot [`moon::Moon`]: defaults overlaid with whatever knobs were
    /// passed. An explicit pose (azimuth or elevation) implies a frozen sky —
    /// motion would overwrite the posed angles on the first frame, so unless
    /// the timescale is ALSO explicit, posing zeroes it (self-correcting: you
    /// asked for that pose, you keep it).
    pub fn moon(self) -> moon::Moon {
        let moon = moon::Moon::default();
        let posed = self.moon_azimuth_deg.is_some() || self.moon_elevation_deg.is_some();
        moon::Moon {
            azimuth_deg: self.moon_azimuth_deg.unwrap_or(moon.azimuth_deg),
            elevation_deg: self.moon_elevation_deg.unwrap_or(moon.elevation_deg),
            hue_deg: self.moon_hue_deg.unwrap_or(moon.hue_deg),
            phase: self.moon_phase.unwrap_or(moon.phase),
            timescale: self
                .moon_timescale
                .unwrap_or(if posed { 0.0 } else { moon.timescale }),
        }
    }
}

#[cfg(all(test, feature = "render"))]
mod render_args_tests {
    use super::*;

    /// An explicit moon pose freezes the sky unless the timescale is also
    /// explicit — motion would otherwise overwrite the posed flag on the
    /// first frame, a silent no-op of what the user typed.
    #[test]
    fn posing_the_moon_freezes_motion() {
        assert_eq!(
            RenderArgs::default().moon().timescale,
            moon::DEFAULT_TIMESCALE
        );
        let posed = RenderArgs {
            moon_elevation_deg: Some(40.0),
            ..Default::default()
        }
        .moon();
        assert_eq!((posed.timescale, posed.elevation_deg), (0.0, 40.0));
        let posed_moving = RenderArgs {
            moon_azimuth_deg: Some(100.0),
            moon_timescale: Some(moon::DEFAULT_TIMESCALE),
            ..Default::default()
        }
        .moon();
        assert_eq!(posed_moving.timescale, moon::DEFAULT_TIMESCALE);
    }
}
