// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeSet, HashMap, HashSet};

use quent_analyzer::{AnalyzerResult, Entity, Span};
use quent_dynamic_attributes::DynamicAttribute;
use quent_events::EventModel;
use quent_query_engine_analyzer::{
    EngineEntity, OperatorEntity, PlanEntity, PortEntity, QueryEngineModel, QueryEntity,
    WorkerEntity,
};
use quent_query_engine_ui::{
    EntityRef as UiEntityRef, OperatorStatistic, OperatorStatistics, QueryBundle, QueryEntities,
};
use quent_ui::{
    FsmTypeSelection, Resource, ResourceGroup, ResourceGroupNode, ResourceGroupTypeDecl,
    ResourceTree, ResourceTypePresentation,
    quantity::{PrefixSystem, QuantitySpec},
};
use uuid::Uuid;

use super::{CudfPolarsUiAnalyzer, add_dropped_reservation_event_count};
use crate::generated::CudfPolars;
use crate::reservation::OCCUPANCY_ENTITY_TYPE;
use crate::reservation_metrics::aggregate_operator_occupancy;
use crate::resource::{
    DATA_CHANNEL_RESOURCE_TYPE, DEVICE_MEMORY_RESOURCE_TYPE, EVALUATE_ENTITY_TYPE,
    PROCESSOR_RESOURCE_TYPE,
};

impl CudfPolarsUiAnalyzer {
    pub(super) fn build_query_bundle(&self, query_id: Uuid) -> AnalyzerResult<QueryBundle> {
        let view = self.model.query_view(query_id)?;
        let query = view.query(query_id)?;
        let query_span = query.span()?;
        let epoch = view.query_epoch(query_id)?;
        let worker_ids: HashSet<_> = view.workers().map(|worker| worker.id()).collect();
        let query_resource_group_ids: HashSet<_> = self
            .resource_groups
            .values()
            .filter(|group| worker_ids.contains(&group.parent_group_id))
            .map(|group| group.id)
            .collect();
        let resources: HashMap<_, _> = self
            .resources
            .values()
            .filter(|resource| {
                worker_ids.contains(&resource.parent_group_id)
                    || query_resource_group_ids.contains(&resource.parent_group_id)
            })
            .map(|resource| {
                (
                    resource.id,
                    Resource {
                        id: resource.id,
                        instance_name: resource.instance_name.clone(),
                        type_name: resource.type_name.to_owned(),
                        parent_group_id: resource.parent_group_id,
                    },
                )
            })
            .collect();

        let presentation =
            |schema_path: &str, quantity: &str, fsm: Option<&str>| ResourceTypePresentation {
                schema_path: schema_path.to_owned(),
                capacity_quantities: [(quantity.to_owned(), quantity.to_owned())].into(),
                display_order: std::iter::once(FsmTypeSelection::All)
                    .chain(fsm.map(|name| FsmTypeSelection::Type(name.to_owned())))
                    .collect(),
            };
        let mut resource_types: HashMap<_, _> = [
            (
                PROCESSOR_RESOURCE_TYPE.to_owned(),
                presentation("Processor", "unit", Some(EVALUATE_ENTITY_TYPE)),
            ),
            (
                DEVICE_MEMORY_RESOURCE_TYPE.to_owned(),
                presentation("DeviceMemory", "bytes", None),
            ),
            (
                DATA_CHANNEL_RESOURCE_TYPE.to_owned(),
                presentation("DataChannel", "bytes", Some(EVALUATE_ENTITY_TYPE)),
            ),
        ]
        .into_iter()
        .collect();
        let reservable_resource_types: Vec<_> = self
            .resources
            .values()
            .filter(|resource| resources.contains_key(&resource.id))
            .filter_map(|resource| resource.memory_type.as_ref().map(|_| &resource.type_name))
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        for type_name in &reservable_resource_types {
            resource_types.insert(
                type_name.clone(),
                presentation("ReservableMemory", "bytes", Some(OCCUPANCY_ENTITY_TYPE)),
            );
        }
        let group_type = |name: &str, contains_resource_types: Vec<String>| ResourceGroupTypeDecl {
            name: name.to_owned(),
            display_order: vec![
                FsmTypeSelection::All,
                FsmTypeSelection::Type(EVALUATE_ENTITY_TYPE.to_owned()),
            ],
            contains_resource_types,
        };
        let grouped_resource_types = [
            vec![
                PROCESSOR_RESOURCE_TYPE.to_owned(),
                DEVICE_MEMORY_RESOURCE_TYPE.to_owned(),
                DATA_CHANNEL_RESOURCE_TYPE.to_owned(),
            ],
            reservable_resource_types.clone(),
        ]
        .concat();
        let resource_group_types = [
            (
                "engine".to_owned(),
                group_type("engine", grouped_resource_types.clone()),
            ),
            (
                "worker".to_owned(),
                group_type("worker", grouped_resource_types),
            ),
            (
                "thread_pool".to_owned(),
                group_type("thread_pool", vec![PROCESSOR_RESOURCE_TYPE.to_owned()]),
            ),
        ]
        .into_iter()
        .collect();
        let resource_groups = self
            .resource_groups
            .values()
            .filter(|group| query_resource_group_ids.contains(&group.id))
            .map(|group| {
                (
                    group.id,
                    ResourceGroup {
                        id: group.id,
                        type_name: group.type_name.to_owned(),
                        instance_name: group.instance_name.clone(),
                        parent_group_id: Some(group.parent_group_id),
                    },
                )
            })
            .collect();
        let resource_tree = ResourceTree::ResourceGroup(ResourceGroupNode {
            id: UiEntityRef::Engine(view.engine()?.id()),
            children: worker_ids
                .iter()
                .map(|&worker_id| {
                    let mut children: Vec<_> = self
                        .resources
                        .values()
                        .filter(|resource| resource.parent_group_id == worker_id)
                        .map(|resource| ResourceTree::Resource(UiEntityRef::Resource(resource.id)))
                        .collect();
                    children.extend(
                        self.resource_groups
                            .values()
                            .filter(|group| group.parent_group_id == worker_id)
                            .map(|group| {
                                ResourceTree::ResourceGroup(ResourceGroupNode {
                                    id: UiEntityRef::ResourceGroup(group.id),
                                    children: self
                                        .resources
                                        .values()
                                        .filter(|resource| resource.parent_group_id == group.id)
                                        .map(|resource| {
                                            ResourceTree::Resource(UiEntityRef::Resource(
                                                resource.id,
                                            ))
                                        })
                                        .collect(),
                                })
                            }),
                    );
                    ResourceTree::ResourceGroup(ResourceGroupNode {
                        id: UiEntityRef::Worker(worker_id),
                        children,
                    })
                })
                .collect(),
        });
        let query_operator_ids: HashSet<_> =
            view.operators().map(|operator| operator.id()).collect();
        let has_evaluates = self.evaluates.iter().any(|evaluate| {
            self.evaluate_operator_id(evaluate)
                .is_some_and(|operator_id| query_operator_ids.contains(&operator_id))
        });
        let has_occupancies = self.occupancies.iter().any(|occupancy| {
            occupancy.actor_id.is_none_or(|actor_id| {
                self.actor_operator_ids
                    .get(&actor_id)
                    .is_some_and(|operator_id| query_operator_ids.contains(operator_id))
            }) && occupancy
                .lifecycle()
                .is_ok_and(|lifecycle| lifecycle.intersects(&query_span))
        });
        let recorded_fsm_paths = [
            has_evaluates.then_some(EVALUATE_ENTITY_TYPE),
            has_occupancies.then_some(OCCUPANCY_ENTITY_TYPE),
        ]
        .into_iter()
        .flatten()
        .map(str::to_owned)
        .collect();
        let mut reservation_metrics = aggregate_operator_occupancy(
            &self.occupancies,
            &self.actor_operator_ids,
            &query_operator_ids,
            &self.resources,
        )
        .into_iter()
        .collect::<Vec<_>>();
        reservation_metrics.sort_by(|(left, _), (right, _)| left.cmp(right));
        let mut operators: HashMap<_, _> = view
            .operators()
            .map(|operator| (operator.id(), operator.to_ui(epoch)))
            .collect();
        for ((operator_id, memory_type), metrics) in reservation_metrics {
            let operator = operators
                .get_mut(&operator_id)
                .expect("reservation metric operator came from this query");
            let statistics = operator
                .statistics
                .get_or_insert_with(|| OperatorStatistics {
                    custom_statistics: vec![],
                });
            statistics.custom_statistics.extend([
                OperatorStatistic {
                    value: DynamicAttribute::u64(
                        format!("peak_reserved_but_unconsumed_bytes.{memory_type}"),
                        metrics.peak_bytes,
                    ),
                    quantity: Some("bytes".to_owned()),
                },
                OperatorStatistic {
                    value: DynamicAttribute::f64(
                        format!("reserved_but_unconsumed_byte_seconds.{memory_type}"),
                        metrics.byte_seconds,
                    ),
                    quantity: Some("byte-seconds".to_owned()),
                },
            ]);
        }

        let mut engine = view.engine()?.to_ui()?;
        add_dropped_reservation_event_count(
            &mut engine.custom_attributes,
            self.model
                .workers()
                .map(|worker| worker.dropped_reservation_event_count()),
        );
        let entities = QueryEntities {
            engine,
            query: query.to_ui()?,
            workers: view
                .workers()
                .map(|worker| (worker.id(), worker.to_ui(epoch)))
                .collect(),
            plans: view.plans().map(|plan| (plan.id(), plan.to_ui())).collect(),
            operators,
            ports: view
                .ports()
                .map(|port| (port.id(), port.to_ui(epoch)))
                .collect(),
            resource_types,
            resources,
            resource_groups,
            resource_group_types,
            recorded_fsm_paths,
        };
        let unique_operator_names = view
            .operators()
            .filter_map(|operator| operator.operator_type_name().map(str::to_owned))
            .collect();
        let plan_tree = view.plan_tree(query_id)?.to_ui();
        Ok(QueryBundle {
            query_id,
            entities,
            plan_tree,
            resource_tree,
            unique_operator_names,
            quantity_specs: [
                ("bytes".to_owned(), QuantitySpec::bytes()),
                (
                    "byte-seconds".to_owned(),
                    QuantitySpec {
                        symbol: "B·s".to_owned(),
                        singular: "byte-second".to_owned(),
                        plural: "byte-seconds".to_owned(),
                        occupancy_prefix: PrefixSystem::Iec,
                        rate_prefix: PrefixSystem::Iec,
                    },
                ),
                ("unit".to_owned(), QuantitySpec::unit()),
            ]
            .into(),
            start_time_unix_ns: epoch,
            duration_s: quent_time::to_secs(query_span.duration()),
            schema: CudfPolars::schema(),
        })
    }
}
