use std::path::Path;

use anyhow::{Context, Result, ensure};
use crab_world::{assets::bevy_asset_path, policy::Driver, sally::Skeleton};
use sha2::{Digest, Sha256};

const RIG: &str = "b01cb55e5da669ad10ba17c9286206c13e3e81e44ec73c6e87123204a658e052";
const ACTOR: &str = "779ca05ee2d98c2f30b4429a837ed1fb17d712dee8ac433d9934e916ca1a772f";

fn pinned(path: &Path, expected: &str) -> Result<Vec<u8>> {
    let file = path
        .canonicalize()
        .with_context(|| path.display().to_string())?;
    let public = bevy_asset_path();
    if public.try_exists()? {
        ensure!(
            !file.starts_with(public.canonicalize()?),
            "{} must be outside public assets",
            path.display()
        );
    }
    let bytes = std::fs::read(&file)?;
    let actual = data_encoding::HEXLOWER.encode(&Sha256::digest(&bytes));
    ensure!(
        actual == expected,
        "{} SHA-256 {actual}, expected {expected}",
        path.display()
    );
    Ok(bytes)
}

fn check_order<'a>(
    bones: impl Iterator<Item = &'a str>,
    joints: impl Iterator<Item = Option<&'a str>>,
) -> Result<()> {
    ensure!(
        bones.map(Some).eq(joints),
        "physics and skin bone order differ"
    );
    Ok(())
}

pub(super) fn load(directory: &Path) -> Result<net::render::SallyAssets> {
    let bytes = pinned(&directory.join("sally.glb"), RIG)?;
    let skeleton = Skeleton::from_glb(&bytes).map_err(anyhow::Error::msg)?;
    ensure!(skeleton.bones.len() == 61, "expected 61 bones");
    let glb = gltf::Gltf::from_slice(&bytes)?;
    let skin = glb
        .nodes()
        .filter(|node| node.mesh().is_some())
        .find_map(|node| node.skin())
        .context("missing skinned mesh")?;
    check_order(
        skeleton.bones.iter().map(|bone| bone.name.as_str()),
        skin.joints().map(|joint| joint.name()),
    )?;
    let actor = serde_json::from_slice(&pinned(&directory.join("policy.json"), ACTOR)?)?;
    let driver = Driver::new(&skeleton, actor).map_err(anyhow::Error::msg)?;
    Ok(net::render::SallyAssets {
        skeleton,
        driver,
        glb: bytes,
    })
}

pub fn check(directory: &Path) -> Result<()> {
    let skeleton = load(directory)?.skeleton;
    println!(
        "Sally hill policy loaded, {} physics bones match skin joint order",
        skeleton.bones.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skin_must_match_physics_in_order_and_length() {
        let bones = || ["root", "left", "right"].into_iter();
        assert!(check_order(bones(), bones().map(Some)).is_ok());
        assert!(check_order(bones(), ["root", "right", "left"].into_iter().map(Some)).is_err());
        assert!(check_order(bones(), bones().take(2).map(Some)).is_err());
    }
}
