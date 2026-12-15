// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};

use quent_analyzer::{
    AnalyzerError, AnalyzerResult, Entity,
    timeline::binned::resource::{ResourceTimelineBuilder, ResourceTimelineByKeyBuilder},
};
use quent_query_engine_analyzer::QueryEngineModel;
use quent_query_engine_ui::{OperatorFilter, QueryFilter};
use quent_time::{TimeNanoSec, to_nanosecs};
use quent_ui::timeline::{
    request::{BulkTimelineRequest, SingleTimelineRequest, TimelineRequest},
    response::{
        BulkTimelinesResponse, BulkTimelinesResponseEntry, ResourceTimeline as UiResourceTimeline,
        ResourceTimelineBinned, ResourceTimelineBinnedByState, SingleTimelineResponse,
    },
};
use uuid::Uuid;

use super::CudfPolarsUiAnalyzer;
use crate::{
    evaluate::EvaluateUsage,
    reservation::OCCUPANCY_ENTITY_TYPE,
    resource::{
        DATA_CHANNEL_RESOURCE_TYPE, DEVICE_MEMORY_RESOURCE_TYPE, EVALUATE_ENTITY_TYPE,
        PROCESSOR_RESOURCE_TYPE, is_reservable_memory_resource_type, resource_type,
    },
    spill::SPILL_ENTITY_TYPE,
};

impl CudfPolarsUiAnalyzer {
    fn build_timeline(
        &self,
        query_id: Uuid,
        request: TimelineRequest<OperatorFilter>,
    ) -> AnalyzerResult<(quent_time::bin::BinnedSpanSec, UiResourceTimeline)> {
        let epoch = self.model.query_epoch(query_id)?;
        let config = request.config().try_into_binned_span(epoch)?;
        let query_view = self.model.query_view(query_id)?;
        let query_operator_ids: HashSet<_> = query_view
            .operators()
            .map(|operator| operator.id())
            .collect();
        let engine_id = query_view.engine()?.id();
        let query_worker_ids: HashSet<_> = query_view.workers().map(|worker| worker.id()).collect();

        let (
            selected_resource_ids,
            entity_type_name,
            requested_operator_ids,
            resource_type_name,
            long_entities_threshold,
        ): (
            HashSet<Uuid>,
            Option<String>,
            HashSet<Uuid>,
            String,
            Option<TimeNanoSec>,
        ) = match request {
            TimelineRequest::Resource(request) => {
                let resource_type_name = self
                    .resources
                    .get(&request.resource_id)
                    .ok_or_else(|| {
                        AnalyzerError::InvalidArgument(format!(
                            "unknown resource {:?}",
                            request.resource_id
                        ))
                    })?
                    .type_name
                    .to_owned();
                (
                    [request.resource_id].into_iter().collect(),
                    request.entity_filter.entity_type_name,
                    request.application.operator_ids.into_iter().collect(),
                    resource_type_name,
                    request.long_entities_threshold_s.map(to_nanosecs),
                )
            }
            TimelineRequest::ResourceGroup(request) => {
                if !self.is_known_resource_group(request.resource_group_id, engine_id) {
                    return Err(AnalyzerError::InvalidArgument(format!(
                        "unknown resource group {:?}",
                        request.resource_group_id
                    )));
                }
                let resource_ids: HashSet<Uuid> = self
                    .resources
                    .values()
                    .filter(|resource| {
                        resource.type_name == request.resource_type_name
                            && self.resource_in_group(
                                resource,
                                request.resource_group_id,
                                engine_id,
                            )
                    })
                    .map(|resource| resource.id)
                    .collect();
                (
                    resource_ids,
                    request.entity_filter.entity_type_name,
                    request.app_params.operator_ids.into_iter().collect(),
                    request.resource_type_name,
                    request.long_entities_threshold_s.map(to_nanosecs),
                )
            }
        };

        if !matches!(
            resource_type_name.as_str(),
            PROCESSOR_RESOURCE_TYPE | DEVICE_MEMORY_RESOURCE_TYPE | DATA_CHANNEL_RESOURCE_TYPE
        ) && !is_reservable_memory_resource_type(&resource_type_name)
        {
            return Err(AnalyzerError::InvalidArgument(format!(
                "unknown resource type {resource_type_name:?}"
            )));
        }
        let expected_entity_types: &[&str] =
            if is_reservable_memory_resource_type(&resource_type_name) {
                &[OCCUPANCY_ENTITY_TYPE]
            } else if resource_type_name == DATA_CHANNEL_RESOURCE_TYPE {
                &[EVALUATE_ENTITY_TYPE, SPILL_ENTITY_TYPE]
            } else {
                &[EVALUATE_ENTITY_TYPE]
            };
        if let Some(name) = entity_type_name
            .as_deref()
            .filter(|name| !expected_entity_types.contains(name))
        {
            return Err(AnalyzerError::InvalidArgument(format!(
                "unknown timeline entity type {name:?}; expected one of {expected_entity_types:?}"
            )));
        }
        let includes = |entity_type| {
            entity_type_name
                .as_deref()
                .is_none_or(|name| name == entity_type)
        };
        let include_evaluates = includes(EVALUATE_ENTITY_TYPE);
        let include_spills =
            resource_type_name == DATA_CHANNEL_RESOURCE_TYPE && includes(SPILL_ENTITY_TYPE);

        let evaluates = self.evaluates.iter().filter(|evaluate| {
            include_evaluates
                && self
                    .evaluate_operator_id(evaluate)
                    .is_some_and(|operator_id| {
                        query_operator_ids.contains(&operator_id)
                            && (requested_operator_ids.is_empty()
                                || requested_operator_ids.contains(&operator_id))
                    })
        });
        let spills = self.spills.iter().filter(|spill| {
            include_spills
                && selected_resource_ids.contains(&spill.channel_id)
                && spill
                    .selected_operators(
                        &self.actor_operator_ids,
                        query_id,
                        &query_worker_ids,
                        &query_operator_ids,
                        &requested_operator_ids,
                    )
                    .is_some()
        });
        let resource_type = resource_type(&resource_type_name);
        let occupancies = self.occupancies.iter().filter(|occupancy| {
            occupancy.actor_id.map_or_else(
                || {
                    requested_operator_ids.is_empty()
                        && occupancy.segments.iter().any(|segment| {
                            self.resources
                                .get(&segment.resource_id)
                                .is_some_and(|resource| {
                                    query_worker_ids.iter().any(|&worker_id| {
                                        self.resource_in_group(resource, worker_id, engine_id)
                                    })
                                })
                        })
                },
                |actor_id| {
                    self.actor_operator_ids
                        .get(&actor_id)
                        .is_some_and(|operator_id| {
                            query_operator_ids.contains(operator_id)
                                && (requested_operator_ids.is_empty()
                                    || requested_operator_ids.contains(operator_id))
                        })
                },
            )
        });
        let data = if entity_type_name.is_some() {
            let mut builder = ResourceTimelineByKeyBuilder::try_new(
                &resource_type,
                config,
                long_entities_threshold,
            )?;
            for evaluate in evaluates {
                if resource_type_name == PROCESSOR_RESOURCE_TYPE
                    && selected_resource_ids.contains(&evaluate.processor_id)
                {
                    builder.try_push(
                        "running",
                        &EvaluateUsage {
                            evaluate,
                            resource_id: evaluate.processor_id,
                            capacity: &evaluate.processor_unit,
                        },
                    )?;
                }
                if resource_type_name == DATA_CHANNEL_RESOURCE_TYPE
                    && let (Some((channel_id, _)), Some(channel_bytes)) =
                        (evaluate.channel, evaluate.channel_bytes.as_ref())
                    && selected_resource_ids.contains(&channel_id)
                {
                    builder.try_push(
                        "running",
                        &EvaluateUsage {
                            evaluate,
                            resource_id: channel_id,
                            capacity: channel_bytes,
                        },
                    )?;
                }
            }
            for spill in spills {
                builder.try_push("transferring", &spill)?;
            }
            if is_reservable_memory_resource_type(&resource_type_name) {
                for occupancy in occupancies {
                    for segment in &occupancy.segments {
                        if selected_resource_ids.contains(&segment.resource_id) {
                            builder.try_push("held", &segment)?;
                        }
                    }
                }
            }
            let result = builder.build();
            let long_fsms = result
                .long_entities
                .iter()
                .filter_map(|id| self.evaluate(*id))
                .map(|evaluate| evaluate.to_ui_fsm(epoch))
                .chain(
                    result
                        .long_entities
                        .iter()
                        .filter_map(|id| self.occupancy(*id))
                        .map(|occupancy| occupancy.to_ui_fsm(epoch)),
                )
                .chain(
                    result
                        .long_entities
                        .iter()
                        .filter_map(|id| self.spill(*id))
                        .map(|spill| spill.to_ui_fsm(epoch)),
                )
                .collect();
            let mut capacities_states_values = HashMap::new();
            for ((state_name, capacity_name), values) in result.data {
                capacities_states_values
                    .entry(capacity_name.to_owned())
                    .or_insert_with(HashMap::new)
                    .insert(state_name.to_owned(), values);
            }
            UiResourceTimeline::BinnedByState(ResourceTimelineBinnedByState {
                config: result.config.try_to_secs_relative(epoch)?,
                capacities_states_values,
                long_fsms,
            })
        } else {
            let mut builder =
                ResourceTimelineBuilder::try_new(&resource_type, config, long_entities_threshold)?;
            for evaluate in evaluates {
                if resource_type_name == PROCESSOR_RESOURCE_TYPE
                    && selected_resource_ids.contains(&evaluate.processor_id)
                {
                    builder.try_push(&EvaluateUsage {
                        evaluate,
                        resource_id: evaluate.processor_id,
                        capacity: &evaluate.processor_unit,
                    })?;
                }
                if resource_type_name == DATA_CHANNEL_RESOURCE_TYPE
                    && let (Some((channel_id, _)), Some(channel_bytes)) =
                        (evaluate.channel, evaluate.channel_bytes.as_ref())
                    && selected_resource_ids.contains(&channel_id)
                {
                    builder.try_push(&EvaluateUsage {
                        evaluate,
                        resource_id: channel_id,
                        capacity: channel_bytes,
                    })?;
                }
            }
            for spill in spills {
                builder.try_push(&spill)?;
            }
            if is_reservable_memory_resource_type(&resource_type_name) {
                for occupancy in occupancies {
                    for segment in &occupancy.segments {
                        if selected_resource_ids.contains(&segment.resource_id) {
                            builder.try_push(&segment)?;
                        }
                    }
                }
            }
            let result = builder.build();
            let long_fsms = result
                .long_entities
                .iter()
                .filter_map(|id| self.evaluate(*id))
                .map(|evaluate| evaluate.to_ui_fsm(epoch))
                .chain(
                    result
                        .long_entities
                        .iter()
                        .filter_map(|id| self.occupancy(*id))
                        .map(|occupancy| occupancy.to_ui_fsm(epoch)),
                )
                .chain(
                    result
                        .long_entities
                        .iter()
                        .filter_map(|id| self.spill(*id))
                        .map(|spill| spill.to_ui_fsm(epoch)),
                )
                .collect();
            UiResourceTimeline::Binned(ResourceTimelineBinned {
                config: result.config.try_to_secs_relative(epoch)?,
                capacities_values: result
                    .data
                    .into_iter()
                    .map(|(name, values)| (name.to_owned(), values))
                    .collect(),
                long_fsms,
            })
        };
        Ok((config.try_to_secs_relative(epoch)?, data))
    }

    pub(super) fn build_single_resource_timeline(
        &self,
        request: SingleTimelineRequest<QueryFilter, OperatorFilter>,
    ) -> AnalyzerResult<SingleTimelineResponse> {
        let (config, data) = self.build_timeline(request.app_params.query_id, request.entry)?;
        Ok(SingleTimelineResponse { config, data })
    }

    pub(super) fn build_bulk_resource_timeline(
        &self,
        request: BulkTimelineRequest<QueryFilter, OperatorFilter>,
    ) -> AnalyzerResult<BulkTimelinesResponse> {
        let entries = request
            .entries
            .into_iter()
            .map(|(entry_id, entry)| {
                let response = match self.build_timeline(request.app_params.query_id, entry) {
                    Ok((config, data)) => BulkTimelinesResponseEntry::Ok {
                        message: String::new(),
                        config,
                        data,
                    },
                    Err(error) => BulkTimelinesResponseEntry::Error {
                        message: error.to_string(),
                    },
                };
                (entry_id, response)
            })
            .collect();
        Ok(BulkTimelinesResponse { entries })
    }
}
