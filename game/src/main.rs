mod cmd;

use anyhow::Result;
use clap::Parser;

/// Giant Crab Rescue: an extraction game, host-authoritative over iroh.
#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    otel: otel::OtelArgs,

    #[command(subcommand)]
    command: Option<cmd::Command>,
}

fn main() -> Result<()> {
    // Parse BEFORE arming telemetry: the args decide whether to export at all, and a
    // `--help` or a bad flag should exit without spinning an exporter up first.
    let cli = Cli::parse();
    let _otel = otel::init("game", cli.otel);
    cmd::dispatch(cli.command.unwrap_or_else(cmd::default_command))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// clap validates a command (duplicate longs, a bad `global`, an action/value-parser
    /// mismatch) only when that command is BUILT — and subcommands build lazily, so a
    /// misconfiguration would otherwise surface as a panic for whoever first ran that one
    /// subcommand. This builds the whole tree, including every flattened Args struct.
    #[test]
    fn cli_is_well_formed() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }

    #[test]
    fn screenshot_commands_reject_chord_options() {
        for command in ["fp-screenshot", "net-screenshot"] {
            for option in [
                "--chord-hold-at=1",
                "--chord-release-at=5",
                "--chord-taps=2:U",
                "--chord-holds=7:9",
                "--chord-map-file=map",
            ] {
                let result = Cli::try_parse_from(["game", command, option]);
                assert_eq!(
                    result.err().map(|e| e.kind()),
                    Some(clap::error::ErrorKind::UnknownArgument),
                    "{command} {option}"
                );
            }
        }
    }
}
