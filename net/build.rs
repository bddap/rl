use std::{env, fs, path::Path};

fn main() {
    println!("cargo:rerun-if-changed=required-assets.txt");
    let mut constants = String::new();
    for path in include_str!("required-assets.txt").lines() {
        if path.starts_with("ambience/") {
            constants.push_str("#[cfg(feature = \"render\")]\n");
        }
        let name = Path::new(path)
            .file_stem()
            .unwrap()
            .to_str()
            .unwrap()
            .replace('-', "_")
            .to_ascii_uppercase();
        constants.push_str(&format!("pub const {name}: &str = {path:?};\n"));
    }
    fs::write(
        Path::new(&env::var_os("OUT_DIR").unwrap()).join("assets.rs"),
        constants,
    )
    .unwrap();
}
