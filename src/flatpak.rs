use std::path::Path;
use std::process::Command;

/// Uygulamanın bir Flatpak kum havuzu (sandbox) içinde çalışıp çalışmadığını algılar.
pub fn is_running_in_flatpak() -> bool {
    Path::new("/.flatpak-info").exists() || std::env::var_os("FLATPAK_ID").is_some()
}

/// Ana sistemdeki bir komutu (örn. `nvidia-smi`, `llama-server --list-devices`, `hf download`)
/// Flatpak içindeyken `flatpak-spawn --host` üzerinden çalıştıracak `Command` nesnesi üretir.
pub fn host_aware_command(
    program: &str,
    use_flatpak_host_bridge: bool,
    envs: &[(String, String)],
    working_dir: Option<&Path>,
) -> Command {
    if use_flatpak_host_bridge && is_running_in_flatpak() {
        let mut cmd = Command::new("flatpak-spawn");
        cmd.arg("--host").arg("--watch-bus");
        if let Some(wd) = working_dir {
            cmd.arg(format!("--directory={}", wd.display()));
        }
        for (k, v) in envs {
            cmd.arg(format!("--env={k}={v}"));
        }
        cmd.arg(program);
        cmd
    } else {
        let mut cmd = Command::new(program);
        if let Some(wd) = working_dir {
            if wd.is_dir() {
                cmd.current_dir(wd);
            }
        }
        for (k, v) in envs {
            cmd.env(k, v);
        }
        cmd
    }
}
