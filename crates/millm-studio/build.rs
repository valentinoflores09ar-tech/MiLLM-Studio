fn main() {
    println!("cargo:rerun-if-changed=web/assets/favicon.ico");
    #[cfg(windows)]
    {
        if std::env::var_os("CARGO_CFG_WINDOWS").is_some() {
            let mut res = winresource::WindowsResource::new();
            res.set_icon("web/assets/favicon.ico");
            res.set("ProductName", "MiLLM-Studio");
            res.set("FileDescription", "MiLLM-Studio Local AI Runtime (Rust)");
            if let Err(err) = res.compile() {
                panic!("winresource failed: {err}");
            }
        }
    }
}
