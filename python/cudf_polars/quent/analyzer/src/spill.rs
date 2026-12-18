// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};

use quent_analyzer::{
    AnalyzerError, AnalyzerResult,
    resource::{CapacityValue, Usage},
};
use quent_dynamic_attributes::DynamicAttribute;
use quent_time::{TimeUnixNanoSec, span::SpanUnixNanoSec, to_secs_relative};
use quent_ui::{FiniteStateMachine, FsmTransition, FsmUsage};
use uuid::Uuid;

use crate::generated::SpillEvent;

pub(crate) const SPILL_ENTITY_TYPE: &str = "Spill";

#[derive(Default)]
pub(crate) struct SpillBuilder {
    worker_id: Option<Uuid>,
    query_id: Option<Uuid>,
    reason: Option<String>,
    trigger_id: Option<Uuid>,
    owner_id: Option<Uuid>,
    trigger_site: Option<String>,
    owner_site: Option<String>,
    channel: Option<(Uuid, u64)>,
    started_at: Option<TimeUnixNanoSec>,
    completed_at: Option<TimeUnixNanoSec>,
}

impl SpillBuilder {
    pub(crate) fn push(&mut self, timestamp: TimeUnixNanoSec, event: &SpillEvent) {
        match event {
            SpillEvent::Transferring {
                worker,
                query,
                reason,
                trigger,
                owner,
                trigger_site,
                owner_site,
                channel,
                ..
            } => {
                self.worker_id = Some(worker.target);
                self.query_id = query.as_ref().map(|query| query.target);
                self.reason = Some(reason.clone());
                self.trigger_id = trigger.as_ref().map(|actor| actor.target);
                self.owner_id = owner.as_ref().map(|actor| actor.target);
                self.trigger_site = trigger_site.clone();
                self.owner_site = owner_site.clone();
                self.channel = Some((channel.target, channel.data.bytes));
                self.started_at = Some(timestamp);
            }
            SpillEvent::Completed { .. } => self.completed_at = Some(timestamp),
        }
    }

    pub(crate) fn try_build(
        self,
        id: Uuid,
        unspill_channels: &HashSet<Uuid>,
    ) -> AnalyzerResult<SpillSpan> {
        let incomplete =
            |field| AnalyzerError::IncompleteEntity(format!("spill {id} is missing {field}"));
        let worker_id = self.worker_id.ok_or_else(|| incomplete("worker"))?;
        let reason = self.reason.ok_or_else(|| incomplete("reason"))?;
        let (channel_id, bytes) = self.channel.ok_or_else(|| incomplete("channel"))?;
        let start = self
            .started_at
            .ok_or_else(|| incomplete("transferring event"))?;
        let end = self
            .completed_at
            .ok_or_else(|| incomplete("completed event"))?;
        Ok(SpillSpan {
            id,
            worker_id,
            query_id: self.query_id,
            unspill: unspill_channels.contains(&channel_id),
            reason,
            trigger_id: self.trigger_id,
            owner_id: self.owner_id,
            trigger_site: self.trigger_site,
            owner_site: self.owner_site,
            channel_id,
            bytes: CapacityValue::new("bytes", bytes),
            span: SpanUnixNanoSec::try_new(start, end)?,
        })
    }
}

/// One committed spill or unspill. Its span is host-observed and a stream-ordered copy
/// may still be in flight at its end, so `bytes` over the span is a
/// host-observed rate rather than a transfer bandwidth.
pub(crate) struct SpillSpan {
    pub(crate) id: Uuid,
    pub(crate) worker_id: Uuid,
    query_id: Option<Uuid>,
    unspill: bool,
    reason: String,
    pub(crate) trigger_id: Option<Uuid>,
    pub(crate) owner_id: Option<Uuid>,
    trigger_site: Option<String>,
    owner_site: Option<String>,
    pub(crate) channel_id: Uuid,
    pub(crate) bytes: CapacityValue,
    pub(crate) span: SpanUnixNanoSec,
}

impl<'a> Usage<'a> for &'a SpillSpan {
    fn entity_id(&self) -> Uuid {
        self.id
    }

    fn resource_id(&self) -> Uuid {
        self.channel_id
    }

    fn capacities(&self) -> impl Iterator<Item = &'a CapacityValue> {
        std::iter::once(&self.bytes)
    }

    fn span(&self) -> SpanUnixNanoSec {
        self.span
    }
}

impl SpillSpan {
    fn kind(&self) -> &'static str {
        if self.unspill { "unspill" } else { "spill" }
    }

    pub(crate) fn byte_count(&self) -> u64 {
        self.bytes.value.unwrap_or(0)
    }

    pub(crate) fn periodic_spill_query_id(&self) -> Option<Uuid> {
        self.query_id
            .filter(|_| !self.unspill && self.reason == "periodic")
    }

    /// Return the operators of this spill's trigger and owner Actors.
    pub(crate) fn operator_ids(&self, actor_operator_ids: &HashMap<Uuid, Uuid>) -> SpillOperators {
        let operator = |actor_id: Option<Uuid>| {
            actor_id.and_then(|actor_id| actor_operator_ids.get(&actor_id).copied())
        };
        SpillOperators {
            trigger: operator(self.trigger_id),
            owner: operator(self.owner_id),
        }
    }

    pub(crate) fn selected_operators(
        &self,
        actor_operator_ids: &HashMap<Uuid, Uuid>,
        query_id: Uuid,
        query_worker_ids: &HashSet<Uuid>,
        query_operator_ids: &HashSet<Uuid>,
        requested_operator_ids: &HashSet<Uuid>,
    ) -> Option<SpillOperators> {
        let operators = self.operator_ids(actor_operator_ids);
        let selected = if self.trigger_id.is_none() && self.owner_id.is_none() {
            requested_operator_ids.is_empty()
                && self.query_id == Some(query_id)
                && query_worker_ids.contains(&self.worker_id)
        } else {
            operators.any_in(query_operator_ids)
                && (requested_operator_ids.is_empty() || operators.any_in(requested_operator_ids))
        };
        selected.then_some(operators)
    }

    pub(crate) fn to_ui_fsm<'a>(
        &self,
        epoch: TimeUnixNanoSec,
        operator_name_for_actor: impl Fn(Uuid) -> Option<&'a str>,
    ) -> FiniteStateMachine {
        let kind = self.kind();
        let show_kind_only = self.unspill && self.reason == "unknown";
        let reason = if show_kind_only {
            kind
        } else {
            self.reason.as_str()
        };
        let mut attributes = vec![
            DynamicAttribute::string("worker_id", self.worker_id.to_string()),
            DynamicAttribute::string("reason", reason),
        ];
        let optional = [
            ("trigger_actor_id", self.trigger_id.map(|id| id.to_string())),
            ("trigger_site", self.trigger_site.clone()),
            ("owner_actor_id", self.owner_id.map(|id| id.to_string())),
            ("owner_site", self.owner_site.clone()),
        ];
        attributes.extend(
            optional
                .into_iter()
                .filter_map(|(key, value)| value.map(|value| DynamicAttribute::string(key, value))),
        );
        let derived_attributes = [
            ("owner_operator_name", self.owner_id),
            ("trigger_operator_name", self.trigger_id),
        ]
        .into_iter()
        .filter_map(|(key, id)| {
            let name = operator_name_for_actor(id?)?;
            Some(DynamicAttribute::string(key, name))
        })
        .collect();
        FiniteStateMachine {
            id: self.id,
            type_name: SPILL_ENTITY_TYPE.to_owned(),
            instance_name: if show_kind_only {
                format!("{kind} {}", self.id)
            } else {
                format!("{reason} {kind} {}", self.id)
            },
            transitions: vec![
                FsmTransition {
                    name: "transferring".to_owned(),
                    usages: vec![FsmUsage {
                        resource: self.channel_id,
                        capacities: vec![("bytes".to_owned(), self.bytes.value)],
                    }],
                    timestamp: to_secs_relative(self.span.start(), epoch),
                    attributes,
                    derived_attributes,
                },
                FsmTransition {
                    name: "completed".to_owned(),
                    usages: vec![],
                    timestamp: to_secs_relative(self.span.end(), epoch),
                    attributes: vec![],
                    derived_attributes: vec![],
                },
            ],
        }
    }
}

/// Operators of a spill's trigger and owner Actors, when known.
pub(crate) struct SpillOperators {
    pub(crate) trigger: Option<Uuid>,
    pub(crate) owner: Option<Uuid>,
}

impl SpillOperators {
    /// Whether either Actor ran one of `operator_ids`.
    pub(crate) fn any_in(&self, operator_ids: &HashSet<Uuid>) -> bool {
        [self.trigger, self.owner]
            .into_iter()
            .flatten()
            .any(|operator_id| operator_ids.contains(&operator_id))
    }
}

/// Transferred bytes per operator. Spilling can count toward both the owner's
/// spilled bytes and the requester's induced spill bytes.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct OperatorSpillBytes {
    pub(crate) spilled: u64,
    pub(crate) unspilled: u64,
    pub(crate) induced_spill: u64,
}

/// Sum recorded transfers for the operators in this query.
pub(crate) fn aggregate_operator_spills(
    spills: &[SpillSpan],
    actor_operator_ids: &HashMap<Uuid, Uuid>,
    query_operator_ids: &HashSet<Uuid>,
) -> HashMap<Uuid, OperatorSpillBytes> {
    let mut totals = HashMap::<_, OperatorSpillBytes>::new();
    for spill in spills {
        let operators = spill.operator_ids(actor_operator_ids);
        let bytes = spill.byte_count();
        if let Some(operator_id) = operators
            .trigger
            .filter(|operator_id| query_operator_ids.contains(operator_id))
        {
            let total = totals.entry(operator_id).or_default();
            let count = if spill.unspill {
                &mut total.unspilled
            } else {
                &mut total.induced_spill
            };
            *count = count.saturating_add(bytes);
        }
        if !spill.unspill
            && let Some(operator_id) = operators
                .owner
                .filter(|operator_id| query_operator_ids.contains(operator_id))
        {
            let total = totals.entry(operator_id).or_default();
            total.spilled = total.spilled.saturating_add(bytes);
        }
    }
    totals
}
