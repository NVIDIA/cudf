// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    quent_build_info::emit_source();
    let model = std::env::var_os("CUDF_STREAMING_QUENT_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../python/cudf_polars/quent/model.yaml"));
    println!("cargo:rerun-if-env-changed=CUDF_STREAMING_QUENT_MODEL");
    println!("cargo:rerun-if-changed={}", model.display());
    let schema = quent_yaml::parse_from_file(&model)?.schema;
    quent_instrumentation_build::generate(
        &schema,
        &quent_instrumentation_build::Options {
            events: quent_instrumentation_build::EventOptions {
                serde: true,
                combined_event: true,
                record_derives: &["Clone"],
                ..Default::default()
            },
            collector_sink: true,
            analyzer_package: Some("cudf-polars-quent-analyzer".to_owned()),
            ..Default::default()
        },
    )?;
    let options = quent_schema_codegen_cpp::Options {
        crate_name: env!("CARGO_PKG_NAME").to_owned(),
        instrumentation_path: "crate".to_owned(),
        exporters: quent_schema_codegen_cpp::Exporters {
            ndjson: true,
            collector: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let sources = quent_schema_codegen_cpp::emit(&schema, &options)?;
    let bridges = quent_schema_codegen_cpp::write_bridge_files(&sources, &options)?;
    let mut build = cxx_build::bridges(bridges);
    let include_dir = quent_schema_codegen_cpp::stage_cxx_headers(&options)?;
    build.include(&include_dir).std("c++20").compile("cudf_streaming_quent");
    println!("cargo:include={}", include_dir.display());
    Ok(())
}
