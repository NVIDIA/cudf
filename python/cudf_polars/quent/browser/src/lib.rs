// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Browser-hosted API facade for cudf-polars Quent traces.

#[cfg(feature = "generate")]
pub mod generate;

use cudf_polars_quent_analyzer::CudfPolarsUiAnalyzer;
use cudf_polars_quent_store::{CudfPolarsEvent, EngineEvent, SCHEMA_DIGEST};
use quent_events::Event;
use quent_query_engine_browser::{BrowserError, BrowserService, BundleIdentity};
use uuid::Uuid;

/// Browser-bundle model name shared by the producer and this analyzer.
pub const MODEL_NAME: &str = "cudf-polars";

const IDENTITY: BundleIdentity<'static> = BundleIdentity::new(MODEL_NAME, SCHEMA_DIGEST);

pub(crate) fn engine_id(event: &Event<CudfPolarsEvent>) -> Option<Uuid> {
    matches!(
        event.data,
        CudfPolarsEvent::Engine(EngineEvent::Init { .. })
    )
    .then_some(event.id)
}

fn load_browser_service(
    bytes: &[u8],
) -> Result<BrowserService<CudfPolarsUiAnalyzer>, BrowserError> {
    quent_query_engine_browser::load_browser_service(bytes, &IDENTITY, engine_id)
}

quent_query_engine_browser::export_wasm_browser_server!(CudfPolarsUiAnalyzer, load_browser_service);

#[cfg(test)]
mod tests {
    use quent_browser_bundle::{Capabilities, FORMAT_VERSION, Metadata, POSTCARD_CODEC};
    use uuid::Uuid;

    use super::*;

    fn bundle(model_name: &str, schema_digest: &str) -> Vec<u8> {
        quent_browser_bundle::encode(
            &Metadata {
                format_version: FORMAT_VERSION,
                model_name: model_name.into(),
                schema_digest: schema_digest.into(),
                model_provenance: None,
                analyzer_revision: "test".into(),
                quent_revision: "test".into(),
                codec: POSTCARD_CODEC.into(),
                engine_id: Uuid::nil(),
                context_ids: vec![],
                capabilities: Capabilities::default(),
            },
            // Not a valid event list: identity mismatches must be reported first.
            b"\xff\xff\xff",
        )
        .unwrap()
    }

    #[test]
    fn rejects_schema_digest_mismatch_before_decoding_events() {
        let error = load_browser_service(&bundle(MODEL_NAME, "sha256:other"))
            .err()
            .unwrap();
        assert_eq!(error.code(), "incompatible-bundle");
        assert!(error.to_string().contains("schema mismatch"), "{error}");
    }

    #[test]
    fn rejects_model_mismatch_before_decoding_events() {
        let error = load_browser_service(&bundle("other-model", SCHEMA_DIGEST))
            .err()
            .unwrap();
        assert_eq!(error.code(), "incompatible-bundle");
        assert!(error.to_string().contains("model mismatch"), "{error}");
    }
}
