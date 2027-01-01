// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};

use quent_analyzer::{AnalyzerError, AnalyzerResult, Entity};
use quent_query_engine_analyzer::QueryEngineModel;
use quent_query_engine_ui::{
    EntityListItem, EntityListResponse, OperatorFilter, QueryEngineFsm, QueryFilter,
};
use quent_time::{span::SpanUnixNanoSec, to_nanosecs};
use quent_ui::entities::request::{EntityListRequest, EntityScope, SortDir};

use super::CudfPolarsUiAnalyzer;
use crate::{
    reservation::OCCUPANCY_ENTITY_TYPE, resource::EVALUATE_ENTITY_TYPE, spill::SPILL_ENTITY_TYPE,
};

impl CudfPolarsUiAnalyzer {
    pub(super) fn build_entity_list(
        &self,
        request: EntityListRequest<QueryFilter, OperatorFilter>,
    ) -> AnalyzerResult<EntityListResponse> {
        let query_id = request.app_params.query_id;
        let epoch = self.model.query_epoch(query_id)?;
        let query_view = self.model.query_view(query_id)?;
        let query_operator_ids: HashSet<_> = query_view
            .operators()
            .map(|operator| operator.id())
            .collect();
        let entry = request.entry;
        let requested_operator_ids: HashSet<_> =
            entry.application.operator_ids.into_iter().collect();
        let window = entry.window.try_into_span(epoch)?;
        if entry
            .filter
            .entity_type_name
            .as_deref()
            .is_some_and(|name| {
                !matches!(
                    name,
                    EVALUATE_ENTITY_TYPE | OCCUPANCY_ENTITY_TYPE | SPILL_ENTITY_TYPE
                )
            })
        {
            return Ok(EntityListResponse {
                items: vec![],
                total: 0,
            });
        }
        let engine_id = query_view.engine()?.id();
        let scope = match entry.filter.scope.as_ref() {
            Some(EntityScope::Resource { resource_id }) => {
                if !self.resources.contains_key(resource_id) {
                    return Err(AnalyzerError::InvalidArgument(format!(
                        "unknown resource {resource_id:?}"
                    )));
                }
                Some([*resource_id].into_iter().collect::<HashSet<_>>())
            }
            Some(EntityScope::ResourceGroup {
                resource_group_id,
                resource_type_name,
            }) => {
                if !self.is_known_resource_group(*resource_group_id, engine_id) {
                    return Err(AnalyzerError::InvalidArgument(format!(
                        "unknown resource group {resource_group_id:?}"
                    )));
                }
                Some(
                    self.resources
                        .values()
                        .filter(|resource| {
                            resource.type_name.as_str() == resource_type_name
                                && self.resource_in_group(resource, *resource_group_id, engine_id)
                        })
                        .map(|resource| resource.id)
                        .collect(),
                )
            }
            None => None,
        };
        let min_usage = entry.filter.min_usage_s.map(to_nanosecs);
        let uses_scope = |resource_id| {
            scope
                .as_ref()
                .is_none_or(|resource_ids| resource_ids.contains(&resource_id))
        };
        // No entity type means "All": list every entity kind that can use a resource.
        let requested_type = entry.filter.entity_type_name.as_deref();
        let include_occupancies = matches!(requested_type, None | Some(OCCUPANCY_ENTITY_TYPE));
        let include_evaluates = matches!(requested_type, None | Some(EVALUATE_ENTITY_TYPE));
        let include_spills = matches!(requested_type, None | Some(SPILL_ENTITY_TYPE));
        let mut ranked: Vec<_> = Vec::new();
        if include_occupancies {
            ranked.extend(
                self.occupancies
                    .iter()
                    .filter_map(|occupancy| {
                        let operator_id = match occupancy.actor_id {
                            Some(actor_id) => Some(*self.actor_operator_ids.get(&actor_id)?),
                            None => None,
                        };
                        if operator_id.is_some_and(|operator_id| {
                            !query_operator_ids.contains(&operator_id)
                                || (!requested_operator_ids.is_empty()
                                    && !requested_operator_ids.contains(&operator_id))
                        }) || (operator_id.is_none() && !requested_operator_ids.is_empty())
                            || !occupancy.lifecycle().ok()?.intersects(&window)
                        {
                            return None;
                        }
                        let matching_segments = occupancy.segments.iter().filter(|segment| {
                            uses_scope(segment.resource_id) && segment.bytes.value.unwrap_or(0) > 0
                        });
                        let duration_by_memory_type = matching_segments
                            .filter_map(|segment| {
                                Some((
                                    self.resources
                                        .get(&segment.resource_id)?
                                        .memory_type
                                        .as_ref()?,
                                    segment.span.intersection(&window)?.duration(),
                                ))
                            })
                            .fold(
                                HashMap::<_, u64>::new(),
                                |mut durations, (memory_type, duration)| {
                                    *durations.entry(memory_type).or_default() += duration;
                                    durations
                                },
                            );
                        let metric = duration_by_memory_type.into_values().max().unwrap_or(0);
                        if scope.is_some() && metric == 0 {
                            return None;
                        }
                        if min_usage.is_some_and(|minimum| metric < minimum) {
                            return None;
                        }
                        Some((
                            occupancy.to_ui_fsm(epoch),
                            operator_id,
                            metric,
                            occupancy.id,
                        ))
                    })
                    .collect::<Vec<_>>(),
            );
        }
        if include_evaluates {
            ranked.extend(
                self.evaluates
                    .iter()
                    .filter_map(|evaluate| {
                        let operator_id = self.evaluate_operator_id(evaluate)?;
                        if !query_operator_ids.contains(&operator_id)
                            || (!requested_operator_ids.is_empty()
                                && !requested_operator_ids.contains(&operator_id))
                        {
                            return None;
                        }
                        let lifecycle =
                            SpanUnixNanoSec::try_new(evaluate.queued_at, evaluate.span.end())
                                .ok()?;
                        if !lifecycle.intersects(&window) {
                            return None;
                        }
                        let metric = [
                            Some(evaluate.processor_id),
                            evaluate.channel.map(|(id, _)| id),
                        ]
                        .into_iter()
                        .flatten()
                        .filter(|&resource_id| uses_scope(resource_id))
                        .filter_map(|_| evaluate.span.intersection(&window))
                        .map(|span| span.duration())
                        .max();
                        let metric = match (&scope, metric) {
                            (Some(_), None) => return None,
                            (_, metric) => metric.unwrap_or(0),
                        };
                        if min_usage.is_some_and(|minimum| metric < minimum) {
                            return None;
                        }
                        Some((
                            evaluate.to_ui_fsm(epoch),
                            Some(operator_id),
                            metric,
                            evaluate.id,
                        ))
                    })
                    .collect::<Vec<_>>(),
            );
        }
        if include_spills {
            let query_worker_ids = query_view.workers().map(|worker| worker.id()).collect();
            ranked.extend(self.spills.iter().filter_map(|spill| {
                if !uses_scope(spill.channel_id) {
                    return None;
                }
                let operators = spill.selected_operators(
                    &self.actor_operator_ids,
                    query_id,
                    &query_worker_ids,
                    &query_operator_ids,
                    &requested_operator_ids,
                )?;
                let metric = spill.span.intersection(&window)?.duration();
                if min_usage.is_some_and(|minimum| metric < minimum) {
                    return None;
                }
                let operator_id = [operators.trigger, operators.owner]
                    .into_iter()
                    .flatten()
                    .find(|operator_id| query_operator_ids.contains(operator_id));
                let fsm = spill.to_ui_fsm(epoch, |id| self.operator_name_for_actor(id));
                Some((fsm, operator_id, metric, spill.id))
            }));
        }
        ranked.sort_by(
            |(_, _, left_metric, left_id), (_, _, right_metric, right_id)| {
                let order = left_metric.cmp(right_metric);
                let order = match entry.sort.dir {
                    SortDir::Asc => order,
                    SortDir::Desc => order.reverse(),
                };
                order.then_with(|| left_id.cmp(right_id))
            },
        );
        let total = ranked.len() as u32;
        let mut ranked = ranked.into_iter();
        let items: Vec<_> = if let Some(page) = entry.page {
            ranked
                .by_ref()
                .skip(page.page.saturating_mul(page.max) as usize)
                .take(page.max as usize)
                .collect()
        } else {
            ranked.collect()
        };
        Ok(EntityListResponse {
            items: items
                .into_iter()
                .map(|(fsm, operator_id, usage_duration, _)| EntityListItem {
                    entity: QueryEngineFsm { fsm, operator_id },
                    usage_duration_s: quent_time::to_secs(usage_duration),
                })
                .collect(),
            total,
        })
    }
}
