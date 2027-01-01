// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use quent_analyzer::AnalyzerError;
use quent_dynamic_attributes::{DynamicAttribute, DynamicAttributes, DynamicValue};
use quent_events::{EntityRef, Event, EventModel};
use quent_query_engine_analyzer::{
    QueryEngineModel, QueryEntity,
    ui::{QuentViewer, UiAnalyzer},
};
use quent_query_engine_ui::{OperatorFilter, QueryFilter};
use quent_ui::{
    entities::request::{EntityListRequest, EntityScope, SortDir},
    timeline::{
        request::{BulkTimelineRequest, TimelineRequest},
        response::{BulkTimelinesResponseEntry, ResourceTimeline as UiResourceTimeline},
    },
};
use uuid::Uuid;

use crate::{
    CudfPolarsUiAnalyzer, Viewer,
    generated::{
        ActorEvent, ColumnSchema, CudfPolars, CudfPolarsEvent, DataFrameSchema, EngineEvent,
        EvaluateEvent, Implementation, JoinFilterPushdownDetails, MemoryEventDropsEvent,
        OperatorEvent, OperatorSchemas, OperatorStatistics, PlanEvent, ProcessorEvent, QueryEvent,
        QueryGroupEvent, ReservableMemory, ReservableMemoryBounds, ReservableMemoryEvent,
        ReservableMemoryUsage, ReservationOccupancyEvent, RuntimePrefilterStatistics, SpillEvent,
        ThreadPoolEvent, WorkerEvent,
    },
    reservation::OCCUPANCY_ENTITY_TYPE,
    resource::{EVALUATE_ENTITY_TYPE, PROCESSOR_RESOURCE_TYPE, reservable_memory_resource_type},
    spill::SPILL_ENTITY_TYPE,
};

fn entity_list_request(
    query_id: Uuid,
    scope: Option<EntityScope>,
    operator_ids: Vec<Uuid>,
    min_usage_s: Option<f64>,
) -> EntityListRequest<QueryFilter, OperatorFilter> {
    EntityListRequest {
        entry: quent_ui::entities::request::EntityListEntry {
            window: quent_ui::entities::request::TimeWindow {
                start: 0.0,
                end: 20e-9,
            },
            filter: quent_ui::entities::request::EntityListFilter {
                scope,
                entity_type_name: Some(EVALUATE_ENTITY_TYPE.to_owned()),
                min_usage_s,
            },
            sort: quent_ui::entities::request::Sort {
                key: quent_ui::entities::request::EntitySortKey::UsageDuration,
                dir: SortDir::Desc,
            },
            page: None,
            application: OperatorFilter { operator_ids },
        },
        app_params: QueryFilter { query_id },
    }
}

fn extract_engine_with_dropped_counts(
    engine_id: Uuid,
    dropped_counts: &[u64],
) -> quent_query_engine_ui::Engine {
    let mut events = Vec::new();
    for &dropped_reservation_event_count in dropped_counts {
        let worker_id = Uuid::now_v7();
        events.extend([
            Event::new(
                worker_id,
                1,
                CudfPolarsEvent::Worker(WorkerEvent::Init {
                    seq: 0,
                    instance_name: "rank".to_owned(),
                    engine: EntityRef::new(engine_id, ()),
                }),
            ),
            Event::new(
                worker_id,
                2,
                CudfPolarsEvent::Worker(WorkerEvent::Exit {
                    seq: 1,
                    dropped_reservation_event_count,
                    dropped_spill_event_count: 0,
                }),
            ),
        ]);
    }
    <CudfPolarsUiAnalyzer as UiAnalyzer>::extract_engine(engine_id, events.into_iter()).unwrap()
}

#[test]
fn builds_query_bundle_from_generated_events() {
    let engine_id = Uuid::now_v7();
    let foreign_engine_id = Uuid::now_v7();
    let worker_id = Uuid::now_v7();
    let foreign_worker_id = Uuid::now_v7();
    let idle_worker_id = Uuid::now_v7();
    let unplanned_worker_id = Uuid::now_v7();
    let query_group_id = Uuid::now_v7();
    let query_id = Uuid::now_v7();
    let plan_id = Uuid::now_v7();
    let idle_plan_id = Uuid::now_v7();
    let operator_id = Uuid::now_v7();
    let actor_id = Uuid::now_v7();
    let occupancy_id = Uuid::now_v7();
    let unattributed_occupancy_id = Uuid::now_v7();
    let out_of_query_occupancy_id = Uuid::now_v7();
    let incomplete_actor_occupancy_id = Uuid::now_v7();
    let reservable_memory_id = Uuid::now_v7();
    let out_of_query_reservable_memory_id = Uuid::now_v7();
    let incomplete_actor_id = Uuid::now_v7();
    let thread_pool_id = Uuid::now_v7();
    let processor_id = Uuid::now_v7();
    let evaluate_id = Uuid::now_v7();
    let incomplete_evaluate_id = Uuid::now_v7();
    let events = vec![
        Event::new(
            engine_id,
            1,
            CudfPolarsEvent::Engine(EngineEvent::Init {
                seq: 0,
                instance_name: "cudf-polars".to_owned(),
                implementation: Implementation {
                    name: "cudf-polars".to_owned(),
                    version: "test".to_owned(),
                    backend: "spmd".to_owned(),
                    custom_attributes: DynamicAttributes::new(),
                },
            }),
        ),
        Event::new(
            foreign_engine_id,
            1,
            CudfPolarsEvent::Engine(EngineEvent::Init {
                seq: 0,
                instance_name: "foreign-cudf-polars".to_owned(),
                implementation: Implementation {
                    name: "cudf-polars".to_owned(),
                    version: "test".to_owned(),
                    backend: "spmd".to_owned(),
                    custom_attributes: DynamicAttributes::new(),
                },
            }),
        ),
        Event::new(
            foreign_worker_id,
            2,
            CudfPolarsEvent::Worker(WorkerEvent::Init {
                seq: 0,
                instance_name: "foreign-rank-0".to_owned(),
                engine: EntityRef::new(foreign_engine_id, ()),
            }),
        ),
        Event::new(
            worker_id,
            2,
            CudfPolarsEvent::Worker(WorkerEvent::Init {
                seq: 0,
                instance_name: "rank-0".to_owned(),
                engine: EntityRef::new(engine_id, ()),
            }),
        ),
        Event::new(
            idle_worker_id,
            2,
            CudfPolarsEvent::Worker(WorkerEvent::Init {
                seq: 0,
                instance_name: "rank-1".to_owned(),
                engine: EntityRef::new(engine_id, ()),
            }),
        ),
        Event::new(
            unplanned_worker_id,
            2,
            CudfPolarsEvent::Worker(WorkerEvent::Init {
                seq: 0,
                instance_name: "rank-2".to_owned(),
                engine: EntityRef::new(engine_id, ()),
            }),
        ),
        Event::new(
            query_group_id,
            3,
            CudfPolarsEvent::QueryGroup(QueryGroupEvent::Declared {
                instance_name: Some("group".to_owned()),
                engine: EntityRef::new(engine_id, ()),
            }),
        ),
        Event::new(
            query_id,
            4,
            CudfPolarsEvent::Query(QueryEvent::Initialized {
                seq: 0,
                instance_name: "iteration-1".to_owned(),
                query_group: EntityRef::new(query_group_id, ()),
            }),
        ),
        Event::new(
            query_id,
            5,
            CudfPolarsEvent::Query(QueryEvent::Planning { seq: 1 }),
        ),
        Event::new(
            query_id,
            6,
            CudfPolarsEvent::Query(QueryEvent::Executing { seq: 2 }),
        ),
        Event::new(
            plan_id,
            7,
            CudfPolarsEvent::Plan(PlanEvent::Declared {
                instance_name: "logical".to_owned(),
                query: EntityRef::new(query_id, ()),
                parent_plan: None,
                worker: Some(EntityRef::new(worker_id, ())),
                edges: vec![],
            }),
        ),
        Event::new(
            idle_plan_id,
            7,
            CudfPolarsEvent::Plan(PlanEvent::Declared {
                instance_name: "idle-physical".to_owned(),
                query: EntityRef::new(query_id, ()),
                parent_plan: Some(EntityRef::new(plan_id, ())),
                worker: Some(EntityRef::new(idle_worker_id, ())),
                edges: vec![],
            }),
        ),
        Event::new(
            operator_id,
            8,
            CudfPolarsEvent::Operator(OperatorEvent::Declared {
                plan: EntityRef::new(plan_id, ()),
                parent_operators: vec![],
                instance_name: "scan".to_owned(),
                type_name: "Scan".to_owned(),
                node_id: "0".to_owned(),
                schemas: OperatorSchemas {
                    input_schemas: vec![],
                    output_schema: DataFrameSchema {
                        columns: vec![ColumnSchema {
                            name: "a".to_owned(),
                            dtype: "INT64".to_owned(),
                        }],
                    },
                },
            }),
        ),
        Event::new(
            operator_id,
            8,
            CudfPolarsEvent::Operator(OperatorEvent::JoinFilterPushdownDetails {
                values: JoinFilterPushdownDetails {
                    threshold: 0.5,
                    reason: "applied".to_owned(),
                    mode: Some("simple".to_owned()),
                    target_side: Some("right".to_owned()),
                    target_key: Some("a".to_owned()),
                    domain_key: Some("a".to_owned()),
                    estimated_target_rows: Some(100),
                    estimated_domain_rows: Some(10),
                    estimated_target_cost: Some(100),
                    estimated_domain_cost: Some(10),
                    target_node_type: Some("DataFrameScan".to_owned()),
                    domain_node_type: Some("DataFrameScan".to_owned()),
                    constraint_key: None,
                    estimated_constraint_rows: None,
                    estimated_constraint_cost: None,
                },
            }),
        ),
        Event::new(
            thread_pool_id,
            8,
            CudfPolarsEvent::ThreadPool(ThreadPoolEvent::Declared {
                instance_name: "host threads".to_owned(),
                worker: EntityRef::new(worker_id, ()),
            }),
        ),
        Event::new(
            processor_id,
            8,
            CudfPolarsEvent::Processor(ProcessorEvent::Declared {
                instance_name: "thread-0".to_owned(),
                thread_pool: EntityRef::new(thread_pool_id, ()),
            }),
        ),
        Event::new(
            reservable_memory_id,
            8,
            CudfPolarsEvent::ReservableMemory(ReservableMemoryEvent::Declared {
                instance_name: "device reserved-but-unconsumed bytes".to_owned(),
                worker: EntityRef::new(worker_id, ()),
                memory_type: "device".to_owned(),
                limits: ReservableMemoryBounds { bytes: 1_024 },
                configured_limit: 1_024,
            }),
        ),
        Event::new(
            out_of_query_reservable_memory_id,
            8,
            CudfPolarsEvent::ReservableMemory(ReservableMemoryEvent::Declared {
                instance_name: "out-of-query device reserved-but-unconsumed bytes".to_owned(),
                worker: EntityRef::new(unplanned_worker_id, ()),
                memory_type: "device".to_owned(),
                limits: ReservableMemoryBounds { bytes: 1_024 },
                configured_limit: 1_024,
            }),
        ),
        Event::new(
            actor_id,
            9,
            CudfPolarsEvent::Actor(ActorEvent::Started {
                seq: 0,
                operator: EntityRef::new(operator_id, ()),
                worker: EntityRef::new(worker_id, ()),
            }),
        ),
        Event::new(
            actor_id,
            10,
            CudfPolarsEvent::Actor(ActorEvent::Running { seq: 1 }),
        ),
        Event::new(
            occupancy_id,
            10,
            CudfPolarsEvent::ReservationOccupancy(ReservationOccupancyEvent::Created {
                seq: 0,
                worker: EntityRef::new(worker_id, ()),
                actor: Some(EntityRef::new(actor_id, ())),
                site: Some("test.reserve".to_owned()),
            }),
        ),
        Event::new(
            occupancy_id,
            11,
            CudfPolarsEvent::ReservationOccupancy(ReservationOccupancyEvent::Held {
                seq: 1,
                memory: EntityRef::<ReservableMemory, _>::new(
                    reservable_memory_id,
                    ReservableMemoryUsage { bytes: 8 },
                ),
            }),
        ),
        Event::new(
            occupancy_id,
            15,
            CudfPolarsEvent::ReservationOccupancy(ReservationOccupancyEvent::Held {
                seq: 2,
                memory: EntityRef::<ReservableMemory, _>::new(
                    reservable_memory_id,
                    ReservableMemoryUsage { bytes: 4 },
                ),
            }),
        ),
        Event::new(
            occupancy_id,
            17,
            CudfPolarsEvent::ReservationOccupancy(ReservationOccupancyEvent::Released { seq: 3 }),
        ),
        Event::new(
            unattributed_occupancy_id,
            11,
            CudfPolarsEvent::ReservationOccupancy(ReservationOccupancyEvent::Created {
                seq: 0,
                worker: EntityRef::new(worker_id, ()),
                actor: None,
                site: None,
            }),
        ),
        Event::new(
            unattributed_occupancy_id,
            12,
            CudfPolarsEvent::ReservationOccupancy(ReservationOccupancyEvent::Held {
                seq: 1,
                memory: EntityRef::<ReservableMemory, _>::new(
                    reservable_memory_id,
                    ReservableMemoryUsage { bytes: 2 },
                ),
            }),
        ),
        Event::new(
            unattributed_occupancy_id,
            14,
            CudfPolarsEvent::ReservationOccupancy(ReservationOccupancyEvent::Released { seq: 2 }),
        ),
        Event::new(
            out_of_query_occupancy_id,
            11,
            CudfPolarsEvent::ReservationOccupancy(ReservationOccupancyEvent::Created {
                seq: 0,
                worker: EntityRef::new(unplanned_worker_id, ()),
                actor: None,
                site: None,
            }),
        ),
        Event::new(
            out_of_query_occupancy_id,
            12,
            CudfPolarsEvent::ReservationOccupancy(ReservationOccupancyEvent::Held {
                seq: 1,
                memory: EntityRef::<ReservableMemory, _>::new(
                    out_of_query_reservable_memory_id,
                    ReservableMemoryUsage { bytes: 2 },
                ),
            }),
        ),
        Event::new(
            out_of_query_occupancy_id,
            14,
            CudfPolarsEvent::ReservationOccupancy(ReservationOccupancyEvent::Released { seq: 2 }),
        ),
        Event::new(
            evaluate_id,
            11,
            CudfPolarsEvent::Evaluate(EvaluateEvent::Queued {
                seq: 0,
                instance_name: "Scan-evaluate".to_owned(),
                actor: EntityRef::new(actor_id, ()),
                task: None,
            }),
        ),
        Event::new(
            evaluate_id,
            12,
            CudfPolarsEvent::Evaluate(EvaluateEvent::Running {
                seq: 1,
                io: false,
                input_bytes: 10,
                input: crate::generated::EvaluateInput {
                    dataframes: vec![],
                    sequence_number: None,
                    content_sizes: None,
                    spillable: None,
                },
                processor: EntityRef::new(processor_id, crate::generated::ProcessorUsage {}),
                channel: None,
            }),
        ),
        Event::new(
            evaluate_id,
            18,
            CudfPolarsEvent::Evaluate(EvaluateEvent::Completed {
                seq: 2,
                output_bytes: 20,
                output_dataframe: crate::generated::DataFrameStatistics { shape: vec![1, 1] },
            }),
        ),
        Event::new(
            operator_id,
            19,
            CudfPolarsEvent::Operator(OperatorEvent::RuntimePrefilterStatistics {
                actor: EntityRef::new(actor_id, ()),
                values: RuntimePrefilterStatistics {
                    placement: "standalone".to_owned(),
                    method: "bloom".to_owned(),
                    reason: "bloom_fits".to_owned(),
                    target_side: None,
                    domain_side: None,
                    domain: None,
                    target_on: vec!["target_key".to_owned()],
                    domain_on: vec!["domain_key".to_owned()],
                    target_bytes: 1024,
                    domain_rows: Some(10),
                    estimated_cardinality: Some(5),
                    bloom_bytes: Some(32),
                    exact_bytes: Some(80),
                    input_rows: Some(100),
                    output_rows: Some(20),
                },
            }),
        ),
        Event::new(
            actor_id,
            20,
            CudfPolarsEvent::Actor(ActorEvent::Completed {
                seq: 2,
                values: OperatorStatistics {
                    input_bytes: 10,
                    output_bytes: 20,
                    output_rows: Some(1),
                    chunk_count: 1,
                    duplicated: false,
                    decision: None,
                },
            }),
        ),
        Event::new(
            operator_id,
            20,
            CudfPolarsEvent::Operator(OperatorEvent::Statistics {
                values: OperatorStatistics {
                    input_bytes: 10,
                    output_bytes: 20,
                    output_rows: Some(1),
                    chunk_count: 1,
                    duplicated: false,
                    decision: None,
                },
            }),
        ),
        Event::new(
            incomplete_actor_id,
            9,
            CudfPolarsEvent::Actor(ActorEvent::Started {
                seq: 0,
                operator: EntityRef::new(operator_id, ()),
                worker: EntityRef::new(worker_id, ()),
            }),
        ),
        Event::new(
            incomplete_actor_occupancy_id,
            10,
            CudfPolarsEvent::ReservationOccupancy(ReservationOccupancyEvent::Created {
                seq: 0,
                worker: EntityRef::new(worker_id, ()),
                actor: Some(EntityRef::new(incomplete_actor_id, ())),
                site: Some("test.incomplete-actor".to_owned()),
            }),
        ),
        Event::new(
            incomplete_actor_occupancy_id,
            12,
            CudfPolarsEvent::ReservationOccupancy(ReservationOccupancyEvent::Held {
                seq: 1,
                memory: EntityRef::<ReservableMemory, _>::new(
                    reservable_memory_id,
                    ReservableMemoryUsage { bytes: 1 },
                ),
            }),
        ),
        Event::new(
            incomplete_actor_occupancy_id,
            14,
            CudfPolarsEvent::ReservationOccupancy(ReservationOccupancyEvent::Released { seq: 2 }),
        ),
        Event::new(
            incomplete_evaluate_id,
            20,
            CudfPolarsEvent::Evaluate(EvaluateEvent::Queued {
                seq: 0,
                instance_name: "incomplete-evaluate".to_owned(),
                actor: EntityRef::new(incomplete_actor_id, ()),
                task: None,
            }),
        ),
        Event::new(
            query_id,
            21,
            CudfPolarsEvent::Query(QueryEvent::Completed { seq: 3 }),
        ),
        Event::new(
            worker_id,
            22,
            CudfPolarsEvent::Worker(WorkerEvent::Exit {
                seq: 1,
                dropped_reservation_event_count: 3,
                dropped_spill_event_count: 1,
            }),
        ),
        Event::new(
            idle_worker_id,
            22,
            CudfPolarsEvent::Worker(WorkerEvent::Exit {
                seq: 1,
                dropped_reservation_event_count: 5,
                dropped_spill_event_count: 0,
            }),
        ),
        Event::new(
            unplanned_worker_id,
            22,
            CudfPolarsEvent::Worker(WorkerEvent::Exit {
                seq: 1,
                dropped_reservation_event_count: 7,
                dropped_spill_event_count: 2,
            }),
        ),
        Event::new(
            engine_id,
            23,
            CudfPolarsEvent::Engine(EngineEvent::Exit { seq: 1 }),
        ),
    ];

    let engine = extract_engine_with_dropped_counts(engine_id, &[3, 5]);
    assert!(engine.custom_attributes.iter().any(|attribute| {
        attribute.key == "dropped_reservation_event_count"
            && attribute.value == Some(DynamicValue::U64(8))
    }));
    let analyzer = CudfPolarsUiAnalyzer::try_new(engine_id, events.into_iter()).unwrap();
    let bundle = analyzer.query_bundle(query_id).unwrap();

    assert!(
        bundle
            .entities
            .engine
            .custom_attributes
            .iter()
            .any(|attribute| {
                attribute.key == "dropped_reservation_event_count"
                    && attribute.value == Some(DynamicValue::U64(15))
            })
    );
    assert!(
        bundle
            .entities
            .engine
            .custom_attributes
            .iter()
            .any(|attribute| {
                attribute.key == "dropped_spill_event_count"
                    && attribute.value == Some(DynamicValue::U64(3))
            })
    );
    assert_eq!(
        bundle.entities.query.instance_name.as_deref(),
        Some("iteration-1")
    );
    assert!(
        bundle
            .entities
            .query
            .custom_attributes
            .iter()
            .any(|attribute| {
                attribute.key == "query_group"
                    && attribute.value == Some(DynamicValue::String("group".to_owned()))
            })
    );
    assert_eq!(bundle.entities.plans.len(), 2);
    assert!(bundle.entities.workers.contains_key(&idle_worker_id));
    assert!(!bundle.entities.workers.contains_key(&unplanned_worker_id));
    assert!(!bundle.entities.workers.contains_key(&foreign_worker_id));
    let quent_ui::ResourceTree::ResourceGroup(resource_root) = &bundle.resource_tree else {
        panic!("expected the resource tree root to be the engine")
    };
    assert!(resource_root.children.iter().any(|child| {
        matches!(
            child,
            quent_ui::ResourceTree::ResourceGroup(node)
                if node.id == quent_query_engine_ui::EntityRef::Worker(idle_worker_id)
        )
    }));
    assert!(
        bundle.entities.operators[&operator_id]
            .active_span
            .is_some()
    );
    let operator_attributes = &bundle.entities.operators[&operator_id].custom_attributes;
    assert!(
        operator_attributes
            .iter()
            .any(|attribute| attribute.key == "output_schema" && attribute.value.is_some())
    );
    assert!(operator_attributes.iter().any(|attribute| {
        attribute.key == "join_filter_pushdown_details" && attribute.value.is_some()
    }));
    assert!(operator_attributes.iter().any(|attribute| {
        attribute.key == "runtime_prefilter_statistics" && attribute.value.is_some()
    }));
    let statistics = bundle.entities.operators[&operator_id]
        .statistics
        .as_ref()
        .expect("operator statistics should be present");
    assert_eq!(
        statistics
            .custom_statistics
            .iter()
            .find(|statistic| statistic.value.key == "input_bytes")
            .unwrap()
            .quantity
            .as_deref(),
        Some("bytes")
    );
    assert_eq!(
        statistics
            .custom_statistics
            .iter()
            .find(|statistic| statistic.value.key == "output_bytes")
            .unwrap()
            .quantity
            .as_deref(),
        Some("bytes")
    );
    assert!(
        statistics
            .custom_statistics
            .iter()
            .find(|statistic| statistic.value.key == "chunk_count")
            .unwrap()
            .quantity
            .is_none()
    );
    let reservation_peak = statistics
        .custom_statistics
        .iter()
        .find(|statistic| statistic.value.key == "peak_reserved_but_unconsumed_bytes.device")
        .unwrap();
    assert_eq!(reservation_peak.value.value, Some(DynamicValue::U64(9)));
    assert_eq!(reservation_peak.quantity.as_deref(), Some("bytes"));
    let reservation_byte_seconds = statistics
        .custom_statistics
        .iter()
        .find(|statistic| statistic.value.key == "reserved_but_unconsumed_byte_seconds.device")
        .unwrap();
    assert_eq!(
        reservation_byte_seconds.value.value,
        Some(DynamicValue::F64(42.0 / 1_000_000_000.0))
    );
    assert_eq!(
        reservation_byte_seconds.quantity.as_deref(),
        Some("byte-seconds")
    );
    assert!(bundle.quantity_specs.contains_key("byte-seconds"));
    assert!(bundle.entities.resources.contains_key(&processor_id));
    assert!(
        bundle
            .entities
            .resource_groups
            .contains_key(&thread_pool_id)
    );
    assert!(
        bundle
            .entities
            .resource_types
            .contains_key(PROCESSOR_RESOURCE_TYPE)
    );
    assert!(
        bundle
            .entities
            .resource_types
            .contains_key(&reservable_memory_resource_type("device"))
    );
    assert!(bundle.entities.fsm_types.contains_key(EVALUATE_ENTITY_TYPE));
    assert!(
        bundle
            .entities
            .fsm_types
            .contains_key(OCCUPANCY_ENTITY_TYPE)
    );

    let response = analyzer
        .bulk_resource_timeline(BulkTimelineRequest {
            entries: [
                (
                    "processor:evaluate".to_owned(),
                    TimelineRequest::Resource(
                        quent_ui::timeline::request::ResourceTimelineRequest {
                            resource_id: processor_id,
                            long_entities_threshold_s: Some(1e-9),
                            entity_filter: quent_ui::timeline::request::EntityFilter {
                                entity_type_name: Some(EVALUATE_ENTITY_TYPE.to_owned()),
                            },
                            application: OperatorFilter {
                                operator_ids: vec![],
                            },
                            config: quent_ui::timeline::request::TimelineConfig {
                                num_bins: 4,
                                start: 0.0,
                                end: 20e-9,
                            },
                        },
                    ),
                ),
                (
                    "reservable-memory:occupancy".to_owned(),
                    TimelineRequest::Resource(
                        quent_ui::timeline::request::ResourceTimelineRequest {
                            resource_id: reservable_memory_id,
                            long_entities_threshold_s: Some(1e-9),
                            entity_filter: quent_ui::timeline::request::EntityFilter {
                                entity_type_name: Some(OCCUPANCY_ENTITY_TYPE.to_owned()),
                            },
                            application: OperatorFilter {
                                operator_ids: vec![],
                            },
                            config: quent_ui::timeline::request::TimelineConfig {
                                num_bins: 4,
                                start: 0.0,
                                end: 20e-9,
                            },
                        },
                    ),
                ),
                (
                    "out-of-query-reservable-memory:occupancy".to_owned(),
                    TimelineRequest::Resource(
                        quent_ui::timeline::request::ResourceTimelineRequest {
                            resource_id: out_of_query_reservable_memory_id,
                            long_entities_threshold_s: Some(1e-9),
                            entity_filter: quent_ui::timeline::request::EntityFilter {
                                entity_type_name: Some(OCCUPANCY_ENTITY_TYPE.to_owned()),
                            },
                            application: OperatorFilter {
                                operator_ids: vec![],
                            },
                            config: quent_ui::timeline::request::TimelineConfig {
                                num_bins: 4,
                                start: 0.0,
                                end: 20e-9,
                            },
                        },
                    ),
                ),
            ]
            .into_iter()
            .collect(),
            app_params: QueryFilter { query_id },
        })
        .unwrap();
    let BulkTimelinesResponseEntry::Ok { data, .. } = &response.entries["processor:evaluate"]
    else {
        panic!("evaluate timeline entry failed")
    };
    let UiResourceTimeline::BinnedByState(timeline) = data else {
        panic!("expected a state-keyed evaluate timeline")
    };
    assert_eq!(
        timeline.capacities_states_values["unit"]["running"].len(),
        4
    );
    assert!(
        timeline.capacities_states_values["unit"]["running"]
            .iter()
            .any(|&value| value > 0.0)
    );
    assert_eq!(timeline.long_fsms.len(), 1);
    assert_eq!(timeline.long_fsms[0].id, evaluate_id);
    assert_eq!(timeline.long_fsms[0].instance_name, "Scan-evaluate");
    let BulkTimelinesResponseEntry::Ok { data, .. } =
        &response.entries["reservable-memory:occupancy"]
    else {
        panic!("occupancy timeline entry failed")
    };
    let UiResourceTimeline::BinnedByState(timeline) = data else {
        panic!("expected a state-keyed occupancy timeline")
    };
    assert!(
        timeline.capacities_states_values["bytes"]["held"]
            .iter()
            .any(|&value| value > 0.0)
    );
    assert_eq!(timeline.long_fsms.len(), 3);
    assert!(timeline.long_fsms.iter().any(|fsm| fsm.id == occupancy_id));
    assert!(
        timeline
            .long_fsms
            .iter()
            .any(|fsm| fsm.id == incomplete_actor_occupancy_id)
    );
    assert!(
        timeline
            .long_fsms
            .iter()
            .any(|fsm| fsm.id == unattributed_occupancy_id)
    );
    let BulkTimelinesResponseEntry::Ok { data, .. } =
        &response.entries["out-of-query-reservable-memory:occupancy"]
    else {
        panic!("out-of-query occupancy timeline entry failed")
    };
    let UiResourceTimeline::BinnedByState(timeline) = data else {
        panic!("expected a state-keyed occupancy timeline")
    };
    assert!(timeline.long_fsms.is_empty());
    assert!(timeline.capacities_states_values.is_empty());
    let filtered_timeline = analyzer
        .bulk_resource_timeline(BulkTimelineRequest {
            entries: [(
                "filtered".to_owned(),
                TimelineRequest::Resource(quent_ui::timeline::request::ResourceTimelineRequest {
                    resource_id: reservable_memory_id,
                    long_entities_threshold_s: Some(1e-9),
                    entity_filter: quent_ui::timeline::request::EntityFilter {
                        entity_type_name: Some(OCCUPANCY_ENTITY_TYPE.to_owned()),
                    },
                    application: OperatorFilter {
                        operator_ids: vec![operator_id],
                    },
                    config: quent_ui::timeline::request::TimelineConfig {
                        num_bins: 4,
                        start: 0.0,
                        end: 20e-9,
                    },
                }),
            )]
            .into_iter()
            .collect(),
            app_params: QueryFilter { query_id },
        })
        .unwrap();
    let BulkTimelinesResponseEntry::Ok { data, .. } = &filtered_timeline.entries["filtered"] else {
        panic!("filtered occupancy timeline entry failed")
    };
    let UiResourceTimeline::BinnedByState(timeline) = data else {
        panic!("expected a state-keyed occupancy timeline")
    };
    assert_eq!(timeline.long_fsms.len(), 2);
    assert!(timeline.long_fsms.iter().any(|fsm| fsm.id == occupancy_id));
    assert!(
        timeline
            .long_fsms
            .iter()
            .any(|fsm| fsm.id == incomplete_actor_occupancy_id)
    );

    let entities = analyzer
        .list_entities(entity_list_request(
            query_id,
            Some(EntityScope::Resource {
                resource_id: processor_id,
            }),
            vec![],
            Some(1e-9),
        ))
        .unwrap();
    assert_eq!(entities.total, 1);
    assert_eq!(entities.items[0].entity.fsm.id, evaluate_id);
    assert_eq!(entities.items[0].entity.operator_id, Some(operator_id));

    let mut occupancy_request = entity_list_request(
        query_id,
        Some(EntityScope::Resource {
            resource_id: reservable_memory_id,
        }),
        vec![],
        None,
    );
    occupancy_request.entry.filter.entity_type_name = Some(OCCUPANCY_ENTITY_TYPE.to_owned());
    let occupancies = analyzer.list_entities(occupancy_request).unwrap();
    assert_eq!(occupancies.total, 3);
    assert!(occupancies.items.iter().any(|item| {
        item.entity.fsm.id == occupancy_id && item.entity.operator_id == Some(operator_id)
    }));
    assert!(occupancies.items.iter().any(|item| {
        item.entity.fsm.id == unattributed_occupancy_id && item.entity.operator_id.is_none()
    }));
    assert!(occupancies.items.iter().any(|item| {
        item.entity.fsm.id == incomplete_actor_occupancy_id
            && item.entity.operator_id == Some(operator_id)
    }));

    // "All" (no entity type) must also list occupancies, not just Evaluates.
    let mut all_request = entity_list_request(
        query_id,
        Some(EntityScope::Resource {
            resource_id: reservable_memory_id,
        }),
        vec![],
        None,
    );
    all_request.entry.filter.entity_type_name = None;
    let all_on_reservable = analyzer.list_entities(all_request).unwrap();
    assert_eq!(all_on_reservable.total, 3);

    let mut all_unscoped_request = entity_list_request(query_id, None, vec![], None);
    all_unscoped_request.entry.filter.entity_type_name = None;
    let all_unscoped = analyzer.list_entities(all_unscoped_request).unwrap();
    let all_ids: Vec<_> = all_unscoped
        .items
        .iter()
        .map(|item| item.entity.fsm.id)
        .collect();
    assert!(all_ids.contains(&evaluate_id));
    assert!(all_ids.contains(&occupancy_id));
    assert!(all_ids.contains(&unattributed_occupancy_id));
    assert!(all_ids.contains(&incomplete_actor_occupancy_id));

    let entities = analyzer
        .list_entities(entity_list_request(
            query_id,
            None,
            vec![Uuid::now_v7()],
            None,
        ))
        .unwrap();
    assert_eq!(entities.total, 0);
    assert!(entities.items.is_empty());

    let error = analyzer
        .list_entities(entity_list_request(
            query_id,
            Some(EntityScope::Resource {
                resource_id: Uuid::now_v7(),
            }),
            vec![],
            None,
        ))
        .expect_err("unknown resource should be rejected");
    assert!(matches!(error, AnalyzerError::InvalidArgument(_)));

    let error = analyzer
        .list_entities(entity_list_request(
            query_id,
            Some(EntityScope::ResourceGroup {
                resource_group_id: Uuid::now_v7(),
                resource_type_name: PROCESSOR_RESOURCE_TYPE.to_owned(),
            }),
            vec![],
            None,
        ))
        .expect_err("unknown resource group should be rejected");
    assert!(matches!(error, AnalyzerError::InvalidArgument(_)));
}

#[test]
fn omits_zero_dropped_reservation_event_count() {
    let engine_id = Uuid::now_v7();
    let engine = extract_engine_with_dropped_counts(engine_id, &[0]);
    assert!(
        engine
            .custom_attributes
            .iter()
            .all(|attribute| attribute.key != "dropped_reservation_event_count")
    );
}

#[test]
fn imports_generated_filesystem_layout() {
    let root = tempfile::tempdir().unwrap();
    let context_id = Uuid::now_v7();
    let context = root.path().join(context_id.to_string());
    let engine_dir = context.join("Engine");
    std::fs::create_dir_all(&engine_dir).unwrap();
    quent_events::build_info::ArtifactInfo::new(CudfPolars::model_info())
        .write_sidecar(&context)
        .unwrap();

    let event = Event::new(
        Uuid::now_v7(),
        1,
        EngineEvent::Init {
            seq: 0,
            instance_name: "cudf-polars".to_owned(),
            implementation: Implementation {
                name: "cudf-polars".to_owned(),
                version: "test".to_owned(),
                backend: "spmd".to_owned(),
                custom_attributes: DynamicAttributes::new(),
            },
        },
    );
    std::fs::write(
        engine_dir.join("events.ndjson"),
        format!("{}\n", serde_json::to_string(&event).unwrap()),
    )
    .unwrap();

    let events = Viewer::import_events(&context).unwrap().collect::<Vec<_>>();
    assert_eq!(events.len(), 1);
    assert!(matches!(
        events[0].data,
        CudfPolarsEvent::Engine(EngineEvent::Init { .. })
    ));
}

#[test]
fn context_inventory_discovers_engine_and_worker_scope() {
    let root = tempfile::tempdir().unwrap();
    let engine_id = Uuid::now_v7();
    let worker_id = Uuid::now_v7();
    let context_id = Uuid::now_v7();
    let context = root.path().join(context_id.to_string());
    std::fs::create_dir_all(&context).unwrap();
    quent_events::build_info::ArtifactInfo::new(CudfPolars::model_info())
        .write_sidecar(&context)
        .unwrap();
    let engine_dir = context.join("Engine");
    let worker_dir = context.join("Worker");
    std::fs::create_dir_all(&engine_dir).unwrap();
    std::fs::create_dir_all(&worker_dir).unwrap();
    let engine = Event::new(
        engine_id,
        1,
        EngineEvent::Init {
            seq: 0,
            instance_name: "cudf-polars".to_owned(),
            implementation: Implementation {
                name: "cudf-polars".to_owned(),
                version: "test".to_owned(),
                backend: "spmd".to_owned(),
                custom_attributes: DynamicAttributes::new(),
            },
        },
    );
    let worker = Event::new(
        worker_id,
        2,
        WorkerEvent::Init {
            seq: 0,
            instance_name: "rank-0".to_owned(),
            engine: EntityRef::new(engine_id, ()),
        },
    );
    std::fs::write(
        engine_dir.join("events.ndjson"),
        format!("{}\n", serde_json::to_string(&engine).unwrap()),
    )
    .unwrap();
    std::fs::write(
        worker_dir.join("events.ndjson"),
        format!("{}\n", serde_json::to_string(&worker).unwrap()),
    )
    .unwrap();

    let inventory = Viewer::context_inventory(&context).unwrap();
    assert_eq!(inventory.analysis_target_ids, [engine_id].into());
}

struct SpillFixture {
    analyzer: CudfPolarsUiAnalyzer,
    query_id: Uuid,
    channel_id: Uuid,
    unspill_channel_id: Uuid,
    left_operator_id: Uuid,
    right_operator_id: Uuid,
    spill_ids: [Uuid; 4],
    unattributed_spill_id: Uuid,
    unspill_id: Uuid,
}

impl SpillFixture {
    fn query_spill_ids(&self) -> [Uuid; 4] {
        let [left_to_right, other_to_left, left_to_left, _] = self.spill_ids;
        [
            left_to_right,
            other_to_left,
            left_to_left,
            self.unattributed_spill_id,
        ]
    }
}

fn spill_fixture() -> SpillFixture {
    let engine_id = Uuid::now_v7();
    let worker_id = Uuid::now_v7();
    let other_worker_id = Uuid::now_v7();
    let query_group_id = Uuid::now_v7();
    let query_ids = [Uuid::now_v7(), Uuid::now_v7()];
    let plan_ids = [Uuid::now_v7(), Uuid::now_v7()];
    let left_operator_id = Uuid::now_v7();
    let right_operator_id = Uuid::now_v7();
    let other_operator_id = Uuid::now_v7();
    let left_actor_id = Uuid::now_v7();
    let right_actor_id = Uuid::now_v7();
    let other_actor_id = Uuid::now_v7();
    let device_id = Uuid::now_v7();
    let host_id = Uuid::now_v7();
    let channel_id = Uuid::now_v7();
    let unspill_channel_id = Uuid::now_v7();
    let spill_ids = [(); 4].map(|_| Uuid::now_v7());
    let unattributed_spill_id = Uuid::now_v7();
    let unspill_id = Uuid::now_v7();
    let mut events = vec![
        Event::new(
            engine_id,
            1,
            CudfPolarsEvent::Engine(EngineEvent::Init {
                seq: 0,
                instance_name: "cudf-polars".to_owned(),
                implementation: Implementation {
                    name: "cudf-polars".to_owned(),
                    version: "test".to_owned(),
                    backend: "spmd".to_owned(),
                    custom_attributes: DynamicAttributes::new(),
                },
            }),
        ),
        Event::new(
            query_group_id,
            3,
            CudfPolarsEvent::QueryGroup(QueryGroupEvent::Declared {
                instance_name: Some("group".to_owned()),
                engine: EntityRef::new(engine_id, ()),
            }),
        ),
    ];
    for (rank, worker) in [worker_id, other_worker_id].into_iter().enumerate() {
        events.push(Event::new(
            worker,
            2,
            CudfPolarsEvent::Worker(WorkerEvent::Init {
                seq: 0,
                instance_name: format!("rank-{rank}"),
                engine: EntityRef::new(engine_id, ()),
            }),
        ));
    }
    for (memory_id, memory_type) in [(device_id, "device"), (host_id, "host")] {
        events.push(Event::new(
            memory_id,
            3,
            CudfPolarsEvent::ReservableMemory(ReservableMemoryEvent::Declared {
                instance_name: format!("{memory_type} reserved-but-unconsumed bytes"),
                worker: EntityRef::new(worker_id, ()),
                memory_type: memory_type.to_owned(),
                limits: ReservableMemoryBounds { bytes: 1_024 },
                configured_limit: 1_024,
            }),
        ));
    }
    for (id, source, target, direction, kind) in [
        (channel_id, device_id, host_id, "device -> host", "spill"),
        (
            unspill_channel_id,
            host_id,
            device_id,
            "host -> device",
            "unspill",
        ),
    ] {
        events.push(Event::new(
            id,
            3,
            CudfPolarsEvent::DataChannel(crate::generated::DataChannelEvent::Declared {
                instance_name: format!("rank-0 {direction} {kind}"),
                channel_type: kind.to_owned(),
                worker: EntityRef::new(worker_id, ()),
                source: EntityRef::new(source, ()),
                target: EntityRef::new(target, ()),
            }),
        ));
    }
    for (index, (&query_id, &plan_id)) in query_ids.iter().zip(&plan_ids).enumerate() {
        events.extend([
            Event::new(
                query_id,
                4,
                CudfPolarsEvent::Query(QueryEvent::Initialized {
                    seq: 0,
                    instance_name: format!("iteration-{index}"),
                    query_group: EntityRef::new(query_group_id, ()),
                }),
            ),
            Event::new(
                query_id,
                5,
                CudfPolarsEvent::Query(QueryEvent::Planning { seq: 1 }),
            ),
            Event::new(
                query_id,
                6,
                CudfPolarsEvent::Query(QueryEvent::Executing { seq: 2 }),
            ),
            Event::new(
                plan_id,
                7,
                CudfPolarsEvent::Plan(PlanEvent::Declared {
                    instance_name: format!("logical-{index}"),
                    query: EntityRef::new(query_id, ()),
                    parent_plan: None,
                    worker: Some(EntityRef::new(worker_id, ())),
                    edges: vec![],
                }),
            ),
            Event::new(
                query_id,
                30,
                CudfPolarsEvent::Query(QueryEvent::Completed { seq: 3 }),
            ),
        ]);
    }
    for (operator_id, actor_id, plan_id, name) in [
        (left_operator_id, left_actor_id, plan_ids[0], "left"),
        (right_operator_id, right_actor_id, plan_ids[0], "right"),
        (other_operator_id, other_actor_id, plan_ids[1], "other"),
    ] {
        events.extend([
            Event::new(
                operator_id,
                8,
                CudfPolarsEvent::Operator(OperatorEvent::Declared {
                    plan: EntityRef::new(plan_id, ()),
                    parent_operators: vec![],
                    instance_name: name.to_owned(),
                    type_name: "Scan".to_owned(),
                    node_id: name.to_owned(),
                    schemas: OperatorSchemas {
                        input_schemas: vec![],
                        output_schema: DataFrameSchema { columns: vec![] },
                    },
                }),
            ),
            Event::new(
                actor_id,
                9,
                CudfPolarsEvent::Actor(ActorEvent::Started {
                    seq: 0,
                    operator: EntityRef::new(operator_id, ()),
                    worker: EntityRef::new(worker_id, ()),
                }),
            ),
            Event::new(
                actor_id,
                10,
                CudfPolarsEvent::Actor(ActorEvent::Running { seq: 1 }),
            ),
        ]);
    }
    // Recorded query, trigger and owner actors, and bytes, for each spill.
    let spills = [
        (None, Some(left_actor_id), Some(right_actor_id), 100),
        (
            Some(query_ids[1]),
            Some(other_actor_id),
            Some(left_actor_id),
            50,
        ),
        (
            Some(query_ids[0]),
            Some(left_actor_id),
            Some(left_actor_id),
            10,
        ),
        (
            Some(query_ids[1]),
            Some(other_actor_id),
            Some(other_actor_id),
            7,
        ),
    ];
    let transfers = spill_ids
        .into_iter()
        .zip(spills)
        .map(|(id, data)| {
            let reason = if id == spill_ids[0] {
                "unknown"
            } else {
                "device_reservation"
            };
            (id, channel_id, reason, data)
        })
        .chain([
            (
                unattributed_spill_id,
                channel_id,
                "periodic",
                (Some(query_ids[0]), None, None, 3),
            ),
            (
                Uuid::now_v7(),
                channel_id,
                "periodic",
                (Some(query_ids[1]), None, None, 5),
            ),
            (
                Uuid::now_v7(),
                channel_id,
                "periodic",
                (Some(query_ids[1]), None, Some(other_actor_id), 7),
            ),
            (
                Uuid::now_v7(),
                channel_id,
                "headroom_request",
                (Some(query_ids[1]), None, None, 11),
            ),
            (
                unspill_id,
                unspill_channel_id,
                "unknown",
                (Some(query_ids[0]), Some(left_actor_id), None, 20),
            ),
            (
                Uuid::now_v7(),
                channel_id,
                "periodic",
                (None, None, None, 13),
            ),
        ]);
    for (index, (spill_id, channel, reason, (query, trigger, owner, bytes))) in
        transfers.enumerate()
    {
        let start = 11 + 2 * index as u64;
        events.extend([
            Event::new(
                spill_id,
                start,
                CudfPolarsEvent::Spill(SpillEvent::Transferring {
                    seq: 0,
                    worker: EntityRef::new(worker_id, ()),
                    query: query.map(|id| EntityRef::new(id, ())),
                    reason: reason.to_owned(),
                    trigger: trigger.map(|id| EntityRef::new(id, ())),
                    owner: owner.map(|id| EntityRef::new(id, ())),
                    trigger_site: trigger.map(|_| "test.reserve".to_owned()),
                    owner_site: owner.map(|_| "channel.send".to_owned()),
                    channel: EntityRef::new(channel, crate::generated::DataChannelUsage { bytes }),
                }),
            ),
            Event::new(
                spill_id,
                start + 2,
                CudfPolarsEvent::Spill(SpillEvent::Completed { seq: 1 }),
            ),
        ]);
    }
    for (worker, reservation, spill) in [(worker_id, 2, 1), (other_worker_id, 3, 3)] {
        events.extend([
            Event::new(
                Uuid::now_v7(),
                29,
                CudfPolarsEvent::MemoryEventDrops(MemoryEventDropsEvent::Recorded {
                    query: EntityRef::new(query_ids[0], ()),
                    worker: EntityRef::new(worker, ()),
                    dropped_reservation_event_count: reservation,
                    dropped_spill_event_count: spill,
                }),
            ),
            Event::new(
                worker,
                31,
                CudfPolarsEvent::Worker(WorkerEvent::Exit {
                    seq: 1,
                    dropped_reservation_event_count: reservation,
                    dropped_spill_event_count: spill,
                }),
            ),
        ]);
    }
    events.push(Event::new(
        engine_id,
        32,
        CudfPolarsEvent::Engine(EngineEvent::Exit { seq: 1 }),
    ));
    SpillFixture {
        analyzer: CudfPolarsUiAnalyzer::try_new(engine_id, events.into_iter()).unwrap(),
        query_id: query_ids[0],
        channel_id,
        unspill_channel_id,
        left_operator_id,
        right_operator_id,
        spill_ids,
        unattributed_spill_id,
        unspill_id,
    }
}

#[test]
fn reports_memory_event_statistics_in_query_metadata() {
    let fixture = spill_fixture();
    let mut queries: Vec<_> = fixture
        .analyzer
        .query_engine_model()
        .queries()
        .map(|query| query.to_ui().unwrap())
        .collect();
    queries.sort_by(|left, right| left.instance_name.cmp(&right.instance_name));
    assert_eq!(queries.len(), 2);
    for (query, bytes) in queries.iter().zip([3, 12]) {
        assert!(query.custom_attributes.contains(&DynamicAttribute::u64(
            "bytes_spilled_by_periodic_checks",
            bytes,
        )));
    }
    for (key, total) in [
        ("dropped_reservation_event_count", 5),
        ("dropped_spill_event_count", 4),
    ] {
        assert!(
            queries[0]
                .custom_attributes
                .contains(&DynamicAttribute::u64(key, total))
        );
        assert!(
            !queries[1]
                .custom_attributes
                .iter()
                .any(|attr| attr.key == key)
        );
    }
    let bundle = fixture.analyzer.query_bundle(fixture.query_id).unwrap();
    assert_eq!(
        bundle.entities.query.custom_attributes,
        queries[0].custom_attributes
    );
}

#[test]
fn attributes_spills_to_query_operators() {
    let fixture = spill_fixture();
    let bundle = fixture.analyzer.query_bundle(fixture.query_id).unwrap();
    assert!(bundle.entities.fsm_types.contains_key(SPILL_ENTITY_TYPE));
    assert!(
        bundle
            .entities
            .engine
            .custom_attributes
            .iter()
            .any(|attribute| {
                attribute.key == "dropped_spill_event_count"
                    && attribute.value == Some(DynamicValue::U64(4))
            })
    );
    for (operator_id, spilled, unspilled, induced) in [
        (fixture.left_operator_id, 60, 20, 110),
        (fixture.right_operator_id, 100, 0, 0),
    ] {
        let stats = &bundle.entities.operators[&operator_id]
            .statistics
            .as_ref()
            .unwrap()
            .custom_statistics;
        for (name, bytes) in [
            ("Bytes spilled", spilled),
            ("Bytes unspilled", unspilled),
            ("Induced bytes spilled", induced),
        ] {
            let stat = stats.iter().find(|stat| stat.value.key == name).unwrap();
            assert_eq!(stat.value.value, Some(DynamicValue::U64(bytes)), "{name}");
            assert_eq!(stat.quantity.as_deref(), Some("bytes"));
        }
    }

    let mut request = entity_list_request(
        fixture.query_id,
        Some(EntityScope::Resource {
            resource_id: fixture.channel_id,
        }),
        vec![],
        None,
    );
    request.entry.window.end = 40e-9;
    request.entry.filter.entity_type_name = Some(SPILL_ENTITY_TYPE.to_owned());
    let listed = fixture.analyzer.list_entities(request).unwrap();
    let unattributed = listed
        .items
        .iter()
        .find(|item| item.entity.fsm.id == fixture.unattributed_spill_id)
        .unwrap();
    assert_eq!(unattributed.entity.operator_id, None);
    assert_eq!(
        unattributed.entity.fsm.instance_name,
        format!("periodic spill {}", fixture.unattributed_spill_id)
    );
    assert!(
        unattributed.entity.fsm.transitions[0]
            .derived_attributes
            .is_empty()
    );
    let mut listed_ids: Vec<_> = listed.items.iter().map(|item| item.entity.fsm.id).collect();
    listed_ids.sort();
    let mut expected_ids = fixture.query_spill_ids();
    expected_ids.sort();
    assert_eq!(listed_ids, expected_ids);

    let mut request = entity_list_request(
        fixture.query_id,
        None,
        vec![fixture.right_operator_id],
        None,
    );
    request.entry.window.end = 40e-9;
    request.entry.filter.entity_type_name = Some(SPILL_ENTITY_TYPE.to_owned());
    let listed = fixture.analyzer.list_entities(request).unwrap();
    assert_eq!(listed.items.len(), 1);
    let spill = &listed.items[0].entity.fsm;
    assert_eq!(spill.id, fixture.spill_ids[0]);
    assert_eq!(spill.instance_name, format!("unknown spill {}", spill.id));
    let transferring = &spill.transitions[0];
    assert!(
        transferring
            .attributes
            .contains(&DynamicAttribute::string("reason", "unknown"))
    );
    assert_eq!(
        transferring.derived_attributes,
        [
            DynamicAttribute::string("owner_operator_name", "right"),
            DynamicAttribute::string("trigger_operator_name", "left"),
        ]
    );
}

#[test]
fn data_channel_timeline_includes_query_spills_and_unspills() {
    let fixture = spill_fixture();
    let request = |resource_id, entity_type_name: Option<&str>, operator_ids| {
        TimelineRequest::Resource(quent_ui::timeline::request::ResourceTimelineRequest {
            resource_id,
            long_entities_threshold_s: Some(1e-9),
            entity_filter: quent_ui::timeline::request::EntityFilter {
                entity_type_name: entity_type_name.map(str::to_owned),
            },
            application: OperatorFilter { operator_ids },
            config: quent_ui::timeline::request::TimelineConfig {
                num_bins: 4,
                start: 0.0,
                end: 40e-9,
            },
        })
    };
    let response = fixture
        .analyzer
        .bulk_resource_timeline(BulkTimelineRequest {
            entries: [
                (
                    "spill".to_owned(),
                    request(fixture.channel_id, Some(SPILL_ENTITY_TYPE), vec![]),
                ),
                ("all".to_owned(), request(fixture.channel_id, None, vec![])),
                (
                    "filtered".to_owned(),
                    request(
                        fixture.channel_id,
                        Some(SPILL_ENTITY_TYPE),
                        vec![fixture.right_operator_id],
                    ),
                ),
                (
                    "unspill".to_owned(),
                    request(fixture.unspill_channel_id, Some(SPILL_ENTITY_TYPE), vec![]),
                ),
                (
                    "evaluate".to_owned(),
                    request(fixture.channel_id, Some(EVALUATE_ENTITY_TYPE), vec![]),
                ),
            ]
            .into_iter()
            .collect(),
            app_params: QueryFilter {
                query_id: fixture.query_id,
            },
        })
        .unwrap();
    let BulkTimelinesResponseEntry::Ok { data, .. } = &response.entries["spill"] else {
        panic!("spill timeline entry failed")
    };
    let UiResourceTimeline::BinnedByState(timeline) = data else {
        panic!("expected a state-keyed spill timeline")
    };
    assert!(
        timeline.capacities_states_values["bytes"]["transferring"]
            .iter()
            .any(|&value| value > 0.0)
    );
    let mut long_ids: Vec<_> = timeline.long_fsms.iter().map(|fsm| fsm.id).collect();
    long_ids.sort();
    let mut expected_ids = fixture.query_spill_ids();
    expected_ids.sort();
    assert_eq!(long_ids, expected_ids);
    let BulkTimelinesResponseEntry::Ok {
        data: UiResourceTimeline::Binned(all),
        ..
    } = &response.entries["all"]
    else {
        panic!("expected an unkeyed data channel timeline")
    };
    let mut all_ids: Vec<_> = all.long_fsms.iter().map(|fsm| fsm.id).collect();
    all_ids.sort();
    assert_eq!(all_ids, expected_ids);
    assert_eq!(
        all.capacities_values["bytes"],
        timeline.capacities_states_values["bytes"]["transferring"]
    );
    let BulkTimelinesResponseEntry::Ok {
        data: UiResourceTimeline::BinnedByState(filtered),
        ..
    } = &response.entries["filtered"]
    else {
        panic!("expected a state-keyed filtered spill timeline")
    };
    let [spill] = filtered.long_fsms.as_slice() else {
        panic!("expected one spill for the requested operator")
    };
    assert_eq!(spill.id, fixture.spill_ids[0]);
    let BulkTimelinesResponseEntry::Ok { data, .. } = &response.entries["unspill"] else {
        panic!("unspill timeline entry failed")
    };
    let UiResourceTimeline::BinnedByState(timeline) = data else {
        panic!("expected a state-keyed unspill timeline")
    };
    let [unspill] = timeline.long_fsms.as_slice() else {
        panic!("expected one unspill")
    };
    assert_eq!(unspill.id, fixture.unspill_id);
    assert_eq!(unspill.instance_name, format!("unspill {}", unspill.id));
    assert!(
        unspill.transitions[0]
            .attributes
            .contains(&DynamicAttribute::string("reason", "unspill"))
    );
    assert_eq!(
        unspill.transitions[0].derived_attributes,
        [DynamicAttribute::string("trigger_operator_name", "left")]
    );
    let BulkTimelinesResponseEntry::Ok { data, .. } = &response.entries["evaluate"] else {
        panic!("evaluate timeline entry failed")
    };
    let UiResourceTimeline::BinnedByState(timeline) = data else {
        panic!("expected a state-keyed evaluate timeline")
    };
    assert!(timeline.long_fsms.is_empty());
}
