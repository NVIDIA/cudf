// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sampled memory resource occupancy readings.
//!
//! One `MemoryResourceOccupancy` metric stream covers one query and memory
//! resource on one worker. Each `sampled` event is a reading that holds until
//! the next sample or `stopped`. Summed over the resource, consecutive readings
//! form a step function.

use quent_analyzer::{
    AnalyzerError, AnalyzerResult,
    resource::{CapacityValue, Usage},
};
use quent_time::{TimeUnixNanoSec, span::SpanUnixNanoSec};
use uuid::Uuid;

use crate::generated::MemoryResourceOccupancyEvent;

struct Reading {
    timestamp: TimeUnixNanoSec,
    bytes: u64,
}

#[derive(Default)]
pub(crate) struct MemorySampleBuilder {
    query_id: Option<Uuid>,
    memory_id: Option<Uuid>,
    readings: Vec<Reading>,
    stopped_at: Option<TimeUnixNanoSec>,
}

impl MemorySampleBuilder {
    pub(crate) fn push(
        &mut self,
        timestamp: TimeUnixNanoSec,
        event: &MemoryResourceOccupancyEvent,
    ) {
        match event {
            MemoryResourceOccupancyEvent::Started { query, memory } => {
                self.query_id = Some(query.target);
                self.memory_id = Some(memory.target);
            }
            MemoryResourceOccupancyEvent::Sampled { value } => {
                self.readings.push(Reading {
                    timestamp,
                    bytes: *value,
                });
            }
            MemoryResourceOccupancyEvent::Stopped => self.stopped_at = Some(timestamp),
        }
    }

    /// Build one span per reading whose end is known.
    ///
    /// A reading ends at the next reading, or when the metric stream stops. If
    /// the stream never stopped (e.g. the process died), its last reading has no
    /// known end and is dropped; the earlier readings are kept.
    pub(crate) fn try_build(mut self, id: Uuid) -> AnalyzerResult<Vec<MemorySampleSpan>> {
        let incomplete = |field| {
            AnalyzerError::IncompleteEntity(format!("memory metric {id} is missing {field}"))
        };
        let query_id = self.query_id.ok_or_else(|| incomplete("query"))?;
        let memory_id = self.memory_id.ok_or_else(|| incomplete("memory"))?;
        self.readings.sort_by_key(|reading| reading.timestamp);
        let ends = self
            .readings
            .iter()
            .skip(1)
            .map(|reading| Some(reading.timestamp))
            .chain(std::iter::once(self.stopped_at));
        self.readings
            .iter()
            .zip(ends)
            .filter_map(|(reading, end)| end.map(|end| (reading, end)))
            .map(|(reading, end)| {
                Ok(MemorySampleSpan {
                    id,
                    query_id,
                    memory_id,
                    span: SpanUnixNanoSec::try_new(reading.timestamp, end)?,
                    bytes: CapacityValue::new("bytes", reading.bytes),
                })
            })
            .collect()
    }
}

pub(crate) struct MemorySampleSpan {
    pub(crate) id: Uuid,
    pub(crate) query_id: Uuid,
    pub(crate) memory_id: Uuid,
    pub(crate) span: SpanUnixNanoSec,
    pub(crate) bytes: CapacityValue,
}

pub(crate) struct MemorySampleUsage<'a>(pub(crate) &'a MemorySampleSpan);

impl<'a> Usage<'a> for MemorySampleUsage<'a> {
    fn entity_id(&self) -> Uuid {
        self.0.id
    }

    fn resource_id(&self) -> Uuid {
        self.0.memory_id
    }

    fn capacities(&self) -> impl Iterator<Item = &'a CapacityValue> {
        std::iter::once(&self.0.bytes)
    }

    fn span(&self) -> SpanUnixNanoSec {
        self.0.span
    }
}

#[cfg(test)]
mod tests {
    use quent_events::EntityRef;

    use super::*;

    fn started(query: Uuid, memory: Uuid) -> MemoryResourceOccupancyEvent {
        MemoryResourceOccupancyEvent::Started {
            query: EntityRef::new(query, ()),
            memory: EntityRef::new(memory, ()),
        }
    }

    fn sampled(value: u64) -> MemoryResourceOccupancyEvent {
        MemoryResourceOccupancyEvent::Sampled { value }
    }

    #[test]
    fn rejects_metric_without_readings() {
        let id = Uuid::now_v7();
        let mut builder = MemorySampleBuilder::default();
        builder.push(1, &MemoryResourceOccupancyEvent::Stopped);

        let error = builder
            .try_build(id)
            .err()
            .expect("metric should be incomplete");
        assert!(
            matches!(error, AnalyzerError::IncompleteEntity(message) if message.contains(&id.to_string()))
        );
    }

    #[test]
    fn each_reading_ends_at_the_next_transition() {
        let (query, memory) = (Uuid::now_v7(), Uuid::now_v7());
        let mut builder = MemorySampleBuilder::default();
        builder.push(5, &started(query, memory));
        builder.push(10, &sampled(1));
        builder.push(20, &sampled(2));
        builder.push(35, &sampled(3));
        builder.push(40, &MemoryResourceOccupancyEvent::Stopped);

        let spans = builder.try_build(Uuid::now_v7()).unwrap();
        let bounds: Vec<_> = spans
            .iter()
            .map(|sample| (sample.span.start(), sample.span.end()))
            .collect();
        assert_eq!(bounds, [(10, 20), (20, 35), (35, 40)]);
        assert!(spans.iter().all(|sample| sample.query_id == query));
        assert!(spans.iter().all(|sample| sample.memory_id == memory));
    }

    #[test]
    fn drops_only_the_unterminated_last_reading() {
        let (query, memory) = (Uuid::now_v7(), Uuid::now_v7());
        let mut builder = MemorySampleBuilder::default();
        builder.push(5, &started(query, memory));
        builder.push(10, &sampled(1));
        builder.push(20, &sampled(2));

        let spans = builder.try_build(Uuid::now_v7()).unwrap();
        assert_eq!(spans.len(), 1);
        assert_eq!(
            (spans[0].span.start(), spans[0].span.end()),
            (10, 20),
            "the reading that has a successor is kept"
        );
    }
}
