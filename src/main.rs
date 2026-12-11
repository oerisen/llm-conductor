mod config;
mod discovery;
mod flatpak;
mod gpu;
mod hf;
mod i18n;
mod runner;
mod ui;

use adw::prelude::*;

const APP_ID: &str = "io.github.oerisen.LlmConductor";

fn main() -> gtk::glib::ExitCode {
    let app = adw::Application::builder()
        .application_id(APP_ID)
        .build();

    app.connect_activate(|app| {
        ui::build_ui(app);
    });

    app.run()
}
