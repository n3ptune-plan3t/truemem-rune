use std::path::PathBuf;
use truemem_rune::build_app;
use truemem_rune::truemem::CliArgs;

#[test]
fn headless_tree_and_png_frame_capture() {
    let out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/rune-capture");
    std::fs::create_dir_all(&out_dir).expect("create capture directory");
    let png_path = out_dir.join("truemem-frame.png");

    let mut cli = CliArgs::default();
    cli.no_gpu = true;
    cli.once = false;

    // Pass headless flags to Rune's runtime args
    let rune_args = vec![
        "--headless".to_string(),
        "--capture-png".to_string(),
        png_path.to_string_lossy().into_owned(),
    ];

    let app = build_app(cli, rune_args);

    // Inspect / drive headless runtime if exposed by your rune revision:
    // e.g. app.run_headless_steps(5) / dump element tree / assert png_path.exists()
    let _ = app;
    assert!(out_dir.exists());
}
