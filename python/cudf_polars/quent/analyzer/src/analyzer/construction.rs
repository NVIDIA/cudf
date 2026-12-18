// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};

use quent_analyzer::{AnalyzerError, AnalyzerResult};
use quent_events::Event;
use quent_query_engine_analyzer::{OperatorEntityMut, QueryEngineModelMut};
use uuid::Uuid;

use super::{CudfPolarsUiAnalyzer, DroppedEventCounts, add_dropped_event_counts};
use crate::{
    actor::{ActorBuilder, ActorSpan},
    evaluate::{EvaluateBuilder, EvaluateSpan},
    generated::{
        ActorEvent, CudfPolarsEvent, DataChannelEvent, DeviceMemoryEvent, EngineEvent,
        EvaluateEvent, MemoryEventDropsEvent, OperatorEvent, PlanEvent, PortEvent, ProcessorEvent,
        QueryEvent, QueryGroupEvent, ReservableMemoryEvent, ReservationOccupancyEvent, SpillEvent,
        StorageEvent, ThreadPoolEvent, WorkerEvent,
    },
    model::CudfPolarsModelBuilder,
    reservation::build_occupancies,
    resource::{
        DATA_CHANNEL_RESOURCE_TYPE, DEVICE_MEMORY_RESOURCE_TYPE, DeclaredResource,
        DeclaredResourceGroup, PROCESSOR_RESOURCE_TYPE, reservable_memory_resource_type,
    },
    spill::{SpillBuilder, SpillSpan},
};

impl CudfPolarsUiAnalyzer {
    pub(super) fn from_events(
        engine_id: Uuid,
        events: impl Iterator<Item = Event<CudfPolarsEvent>>,
    ) -> AnalyzerResult<Self> {
        let events = events_for_engine(engine_id, events);
        let mut builder = CudfPolarsModelBuilder::try_new(engine_id)?;
        let mut actor_builders = HashMap::<Uuid, ActorBuilder>::new();
        let mut actor_operator_ids = HashMap::new();
        let mut evaluate_builders = HashMap::<Uuid, EvaluateBuilder>::new();
        let mut spill_builders = HashMap::<Uuid, SpillBuilder>::new();
        let mut unspill_channels = HashSet::new();
        let mut resources = HashMap::new();
        let mut resource_groups = HashMap::new();
        let mut occupancy_events = Vec::new();
        let mut trace_end = 0;
        for event in events {
            let Event {
                id,
                timestamp,
                data,
            } = event;
            trace_end = trace_end.max(timestamp);
            let event = match data {
                CudfPolarsEvent::ReservationOccupancy(data) => {
                    occupancy_events.push(Event::new(id, timestamp, data));
                    continue;
                }
                data => Event::new(id, timestamp, data),
            };
            match &event.data {
                CudfPolarsEvent::Actor(actor_event) => {
                    if let ActorEvent::Started { operator, .. } = actor_event {
                        actor_operator_ids.insert(event.id, operator.target);
                    }
                    actor_builders
                        .entry(event.id)
                        .or_default()
                        .push(event.timestamp, actor_event);
                }
                CudfPolarsEvent::Evaluate(evaluate_event) => {
                    evaluate_builders
                        .entry(event.id)
                        .or_default()
                        .push(event.timestamp, evaluate_event);
                }
                CudfPolarsEvent::Spill(spill_event) => {
                    spill_builders
                        .entry(event.id)
                        .or_default()
                        .push(event.timestamp, spill_event);
                }
                CudfPolarsEvent::ThreadPool(ThreadPoolEvent::Declared {
                    instance_name,
                    worker,
                }) => {
                    resource_groups.insert(
                        event.id,
                        DeclaredResourceGroup {
                            id: event.id,
                            instance_name: instance_name.clone(),
                            type_name: "thread_pool",
                            parent_group_id: worker.target,
                        },
                    );
                }
                CudfPolarsEvent::Processor(ProcessorEvent::Declared {
                    instance_name,
                    thread_pool,
                }) => {
                    resources.insert(
                        event.id,
                        DeclaredResource {
                            id: event.id,
                            instance_name: instance_name.clone(),
                            type_name: PROCESSOR_RESOURCE_TYPE.to_owned(),
                            parent_group_id: thread_pool.target,
                            memory_type: None,
                        },
                    );
                }
                CudfPolarsEvent::DataChannel(DataChannelEvent::Declared {
                    instance_name,
                    channel_type,
                    worker,
                    ..
                }) => {
                    if channel_type == "unspill" {
                        unspill_channels.insert(event.id);
                    }
                    resources.insert(
                        event.id,
                        DeclaredResource {
                            id: event.id,
                            instance_name: instance_name.clone(),
                            type_name: DATA_CHANNEL_RESOURCE_TYPE.to_owned(),
                            parent_group_id: worker.target,
                            memory_type: None,
                        },
                    );
                }
                CudfPolarsEvent::DeviceMemory(DeviceMemoryEvent::Declared {
                    instance_name,
                    worker,
                    ..
                }) => {
                    resources.insert(
                        event.id,
                        DeclaredResource {
                            id: event.id,
                            instance_name: instance_name.clone(),
                            type_name: DEVICE_MEMORY_RESOURCE_TYPE.to_owned(),
                            parent_group_id: worker.target,
                            memory_type: None,
                        },
                    );
                }
                CudfPolarsEvent::ReservableMemory(ReservableMemoryEvent::Declared {
                    instance_name,
                    worker,
                    memory_type,
                    ..
                }) => {
                    resources.insert(
                        event.id,
                        DeclaredResource {
                            id: event.id,
                            instance_name: instance_name.clone(),
                            type_name: reservable_memory_resource_type(memory_type),
                            parent_group_id: worker.target,
                            memory_type: Some(memory_type.clone()),
                        },
                    );
                }
                _ => {}
            }
            builder.try_push(event)?;
        }
        let actors: Vec<ActorSpan> = actor_builders
            .into_iter()
            .filter_map(|(id, builder)| match builder.try_build(id) {
                Ok(actor) => Some(Ok(actor)),
                Err(AnalyzerError::IncompleteEntity(_)) => None,
                Err(error) => Some(Err(error)),
            })
            .collect::<AnalyzerResult<Vec<_>>>()?;
        let evaluates: Vec<EvaluateSpan> = evaluate_builders
            .into_iter()
            .filter_map(|(id, builder)| match builder.try_build(id) {
                Ok(evaluate) => Some(Ok(evaluate)),
                Err(AnalyzerError::IncompleteEntity(_)) => None,
                Err(error) => Some(Err(error)),
            })
            .collect::<AnalyzerResult<Vec<_>>>()?;
        let mut spills: Vec<SpillSpan> = spill_builders
            .into_iter()
            .filter_map(
                |(id, builder)| match builder.try_build(id, &unspill_channels) {
                    Ok(spill) => Some(Ok(spill)),
                    Err(AnalyzerError::IncompleteEntity(_)) => None,
                    Err(error) => Some(Err(error)),
                },
            )
            .collect::<AnalyzerResult<Vec<_>>>()?;
        spills.sort_by_key(|spill| (spill.span.start(), spill.id));
        let spill_indices = spills
            .iter()
            .enumerate()
            .map(|(index, spill)| (spill.id, index))
            .collect();
        let mut model = builder.try_build()?;
        for spill in &spills {
            if let Some(query_id) = spill.periodic_spill_query_id() {
                model.add_periodic_spill_bytes(query_id, spill.byte_count());
            }
        }
        for actor in &actors {
            if let Ok(operator) = model.operator_mut(actor.operator_id) {
                operator.extend_active_span(actor.span);
            }
        }
        let actors = actors.into_iter().map(|actor| (actor.id, actor)).collect();
        let evaluate_indices = evaluates
            .iter()
            .enumerate()
            .map(|(index, evaluate)| (evaluate.id, index))
            .collect();
        let occupancies = build_occupancies(occupancy_events, trace_end)?;
        let occupancy_indices = occupancies
            .iter()
            .enumerate()
            .map(|(index, occupancy)| (occupancy.id, index))
            .collect();
        Ok(Self {
            model,
            actors,
            actor_operator_ids,
            evaluates,
            evaluate_indices,
            occupancies,
            occupancy_indices,
            spills,
            spill_indices,
            resources,
            resource_groups,
        })
    }

    pub(super) fn extract_engine_from_events(
        engine_id: Uuid,
        events: impl Iterator<Item = Event<CudfPolarsEvent>>,
    ) -> AnalyzerResult<quent_query_engine_ui::Engine> {
        let mut engine = quent_query_engine_ui::Engine::new(engine_id);
        let mut worker_ids = HashSet::new();
        let mut dropped_counts = HashMap::new();
        for event in events {
            match event.data {
                CudfPolarsEvent::Engine(EngineEvent::Init {
                    instance_name,
                    implementation,
                    ..
                }) if event.id == engine_id => {
                    engine = quent_query_engine_ui::Engine {
                        id: engine_id,
                        start_time_unix_ns: Some(event.timestamp),
                        duration_s: None,
                        instance_name: Some(instance_name),
                        custom_attributes: Vec::new(),
                        implementation: Some(
                            quent_query_engine_ui::EngineImplementationAttributes {
                                name: Some(implementation.name),
                                version: Some(implementation.version),
                                custom_attributes: implementation.custom_attributes.0,
                            },
                        ),
                    };
                }
                CudfPolarsEvent::Worker(WorkerEvent::Init {
                    engine: worker_engine,
                    ..
                }) if worker_engine.target == engine_id => {
                    worker_ids.insert(event.id);
                }
                CudfPolarsEvent::Worker(WorkerEvent::Exit {
                    dropped_reservation_event_count,
                    dropped_spill_event_count,
                    ..
                }) => {
                    dropped_counts.insert(
                        event.id,
                        DroppedEventCounts {
                            reservation: dropped_reservation_event_count,
                            spill: dropped_spill_event_count,
                        },
                    );
                }
                _ => {}
            }
        }
        add_dropped_event_counts(
            &mut engine.custom_attributes,
            worker_ids
                .into_iter()
                .filter_map(|worker_id| dropped_counts.get(&worker_id).copied()),
        );
        Ok(engine)
    }
}

fn events_for_engine(
    engine_id: Uuid,
    events: impl Iterator<Item = Event<CudfPolarsEvent>>,
) -> Vec<Event<CudfPolarsEvent>> {
    let events = events.collect::<Vec<_>>();
    let child_to_parent = events
        .iter()
        .filter_map(|event| {
            let parent_id = match &event.data {
                CudfPolarsEvent::Worker(WorkerEvent::Init { engine, .. })
                | CudfPolarsEvent::QueryGroup(QueryGroupEvent::Declared { engine, .. }) => {
                    Some(engine.target)
                }
                CudfPolarsEvent::Query(QueryEvent::Initialized { query_group, .. }) => {
                    Some(query_group.target)
                }
                CudfPolarsEvent::Plan(PlanEvent::Declared { query, .. })
                | CudfPolarsEvent::MemoryEventDrops(MemoryEventDropsEvent::Recorded {
                    query,
                    ..
                }) => Some(query.target),
                CudfPolarsEvent::Operator(OperatorEvent::Declared { plan, .. }) => {
                    Some(plan.target)
                }
                CudfPolarsEvent::Port(PortEvent::Declared { operator, .. })
                | CudfPolarsEvent::Actor(ActorEvent::Started { operator, .. }) => {
                    Some(operator.target)
                }
                CudfPolarsEvent::ThreadPool(ThreadPoolEvent::Declared { worker, .. })
                | CudfPolarsEvent::DeviceMemory(DeviceMemoryEvent::Declared { worker, .. })
                | CudfPolarsEvent::ReservableMemory(ReservableMemoryEvent::Declared {
                    worker,
                    ..
                })
                | CudfPolarsEvent::Storage(StorageEvent::Declared { worker, .. })
                | CudfPolarsEvent::DataChannel(DataChannelEvent::Declared { worker, .. }) => {
                    Some(worker.target)
                }
                CudfPolarsEvent::Processor(ProcessorEvent::Declared { thread_pool, .. }) => {
                    Some(thread_pool.target)
                }
                CudfPolarsEvent::Evaluate(EvaluateEvent::Queued { actor, .. }) => {
                    Some(actor.target)
                }
                CudfPolarsEvent::ReservationOccupancy(ReservationOccupancyEvent::Created {
                    worker,
                    ..
                })
                | CudfPolarsEvent::Spill(SpillEvent::Transferring { worker, .. }) => {
                    Some(worker.target)
                }
                _ => None,
            };
            parent_id.map(|parent_id| (event.id, parent_id))
        })
        .collect::<HashMap<_, _>>();

    let mut belongs_to_engine = HashMap::from([(engine_id, true)]);
    for event in &events {
        if belongs_to_engine.contains_key(&event.id) {
            continue;
        }
        let mut path = Vec::new();
        let mut visited = HashSet::new();
        let mut entity_id = event.id;
        let belongs = loop {
            if let Some(&belongs) = belongs_to_engine.get(&entity_id) {
                break belongs;
            }
            if !visited.insert(entity_id) {
                break false;
            }
            path.push(entity_id);
            let Some(&parent_id) = child_to_parent.get(&entity_id) else {
                break false;
            };
            entity_id = parent_id;
        };
        belongs_to_engine.extend(path.into_iter().map(|id| (id, belongs)));
    }

    events
        .into_iter()
        .filter(|event| belongs_to_engine.get(&event.id) == Some(&true))
        .collect()
}
