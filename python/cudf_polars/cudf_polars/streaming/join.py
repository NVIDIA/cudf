# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parallel Join Logic."""

from __future__ import annotations

import operator
from functools import reduce
from typing import TYPE_CHECKING

from cudf_polars.dsl.expr import Col
from cudf_polars.dsl.ir import AsofJoin, ConditionalJoin, Join, Projection, Slice
from cudf_polars.dsl.traversal import traversal
from cudf_polars.streaming.base import PartitionInfo
from cudf_polars.streaming.dispatch import lower_ir_node
from cudf_polars.streaming.fallback import Fallback
from cudf_polars.streaming.filter_hint import (
    ExternalDomain,
    JoinInputDomain,
    JoinWithPrefilter,
    Prefilter,
    PushdownFilterHint,
)
from cudf_polars.streaming.repartition import Repartition
from cudf_polars.streaming.utils import (
    _fallback_inform,
    _lower_ir_fallback,
)

if TYPE_CHECKING:
    from collections.abc import MutableMapping

    from cudf_polars.dsl.ir import IR
    from cudf_polars.streaming.filter_hint import JoinSide
    from cudf_polars.streaming.parallel import LowerIRTransformer


def _has_non_pointwise_keys(ir: Join) -> bool:
    keys = [ne.value for keys in (ir.left_on, ir.right_on) for ne in keys]
    return not all(expr.is_pointwise for expr in traversal(keys))


def _has_direct_asof_on(ir: AsofJoin) -> bool:
    return all(
        isinstance(on.value, Col) and on.name == on.value.name
        for on in (ir.left_on, ir.right_on)
    )


def is_direct_join_prefilter(ir: IR) -> bool:
    """Return whether a hint belongs to its immediately enclosing join."""
    return isinstance(ir, PushdownFilterHint) and ir.placement == "join_input"


def lower_join_with_prefilters(
    ir: Join,
    rec: LowerIRTransformer,
) -> tuple[Join, MutableMapping[IR, PartitionInfo]]:
    """Lower a join and normalize its adjacent filter hints."""
    targets = tuple(
        child.children[0] if is_direct_join_prefilter(child) else child
        for child in ir.children
    )
    lowered_targets, target_partition_info = zip(
        *(rec(target) for target in targets),
        strict=True,
    )
    partition_info: MutableMapping[IR, PartitionInfo] = reduce(
        operator.or_, target_partition_info
    )

    if all(isinstance(target, Repartition) for target in lowered_targets):
        # This join will execute partition-wise, so its optional prefilters
        # are unnecessary. Moreover, the piecewise join special case
        # execution at runtime never has a chance to shut down prefilter
        # channels that would be produced, which would leave an actor graph
        # in a deadlocked state. Since they are unnecessary, drop them
        # before lowering their domains and before the actor graph derives
        # fanout from the lowered DAG.
        return (
            Join(
                ir.schema,
                ir.left_on,
                ir.right_on,
                ir.options,
                ir.predicate,
                *lowered_targets,
            ),
            partition_info,
        )

    prefilters: list[Prefilter] = []
    external_domains: list[IR] = []
    claimed_sides: set[JoinSide] = set()
    for target_index, child in enumerate(ir.children):
        if not is_direct_join_prefilter(child):
            continue
        assert isinstance(child, PushdownFilterHint)

        _target, domain = child.children
        domain, domain_partition_info = rec(domain)
        partition_info.update(domain_partition_info)

        # A key-only Projection retains an explicit edge to its source. If that
        # source is a join input and contains every requested key, the join can
        # project those keys itself rather than execute a separate domain input.
        left, right = lowered_targets
        direct_domain = domain
        while True:
            if direct_domain == left and direct_domain == right:
                domain_side: JoinSide | None = "right" if target_index == 0 else "left"
                break
            if direct_domain == left:
                domain_side = "left"
                break
            if direct_domain == right:
                domain_side = "right"
                break
            if isinstance(direct_domain, Projection) and all(
                key.name in direct_domain.children[0].schema for key in child.domain_on
            ):
                (direct_domain,) = direct_domain.children
                continue
            domain_side = None
            break

        target_side: JoinSide = "left" if target_index == 0 else "right"
        if domain_side in claimed_sides:
            domain_side = None
        elif domain_side is not None:
            claimed_sides.add(domain_side)

        if domain_side is not None:
            prefilters.append(
                Prefilter(
                    target_side,
                    child.target_on,
                    JoinInputDomain(domain_side),
                    child.domain_on,
                    child.nulls_equal,
                )
            )
        else:
            external_domains.append(domain)
            prefilters.append(
                Prefilter(
                    target_side,
                    child.target_on,
                    ExternalDomain(),
                    child.domain_on,
                    child.nulls_equal,
                )
            )

    return (
        JoinWithPrefilter(
            ir.schema,
            ir.left_on,
            ir.right_on,
            ir.options,
            prefilters,
            *lowered_targets,
            *external_domains,
        ),
        partition_info,
    )


@lower_ir_node.register(PushdownFilterHint)
def _(
    ir: PushdownFilterHint, rec: LowerIRTransformer
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:
    """Preserve optional filters for dynamic execution."""
    target, domain = ir.children
    target, partition_info = rec(target)
    domain, domain_partition_info = rec(domain)
    partition_info.update(domain_partition_info)
    lowered = ir.reconstruct((target, domain))
    partition_info[lowered] = partition_info[target]
    return lowered, partition_info


@lower_ir_node.register(ConditionalJoin)
def _(
    ir: ConditionalJoin, rec: LowerIRTransformer
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:
    if ir.options[2]:  # pragma: no cover
        return _lower_ir_fallback(
            ir,
            rec,
            msg="Slice not supported in ConditionalJoin for multiple partitions.",
        )

    config_options = rec.state["config_options"]

    # Lower children
    left, right = ir.children
    left, pi_left = rec(left)
    right, pi_right = rec(right)

    # Fallback to single partition on the smaller table whenever either
    # side has more than one partition.
    left_count = pi_left[left].count
    right_count = pi_right[right].count
    output_count = max(left_count, right_count)
    warning_message = _fallback_inform(
        "ConditionalJoin not supported for multiple partitions.", config_options
    )
    if left_count < right_count:
        left = Fallback(left.schema, None, warning_message, left)
        pi_left[left] = PartitionInfo(count=1)
    else:
        right = Fallback(right.schema, None, warning_message, right)
        pi_right[right] = PartitionInfo(count=1)

    # Reconstruct and return
    new_node = ir.reconstruct([left, right])
    partition_info = reduce(operator.or_, (pi_left, pi_right))
    partition_info[new_node] = PartitionInfo(count=output_count)
    return new_node, partition_info


@lower_ir_node.register(Join)
def _(
    ir: Join, rec: LowerIRTransformer
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:
    # Pull slice operations out of the Join before lowering
    if (zlice := ir.options[2]) is not None:
        offset, length = zlice
        if length is None:  # pragma: no cover
            return _lower_ir_fallback(
                ir,
                rec,
                msg="This slice not supported for multiple partitions.",
            )
        new_join = Join(
            ir.schema,
            ir.left_on,
            ir.right_on,
            (*ir.options[:2], None, *ir.options[3:]),
            ir.predicate,
            *ir.children,
        )
        return rec(Slice(ir.schema, offset, length, new_join))

    has_non_pointwise_keys = _has_non_pointwise_keys(ir)
    if (
        ir.options[0] != "Cross"
        and ir.options[5] == "none"
        and ir.predicate is None
        and not has_non_pointwise_keys
        and any(is_direct_join_prefilter(child) for child in ir.children)
    ):
        preserve_prefilters = True
    else:
        preserve_prefilters = False

    if preserve_prefilters:
        ir, partition_info = lower_join_with_prefilters(ir, rec)
        children = ir.children
    else:
        # Hints not owned by an adaptive join use the generic identity lowering.
        children, _partition_info = zip(
            *(rec(child) for child in ir.children),
            strict=True,
        )
        partition_info = reduce(operator.or_, _partition_info)

    left, right = children[:2]
    output_count = max(partition_info[left].count, partition_info[right].count)
    if ir.options[0] == "Cross":  # pragma: no cover
        return _lower_ir_fallback(
            ir, rec, msg="Cross join not support for multiple partitions."
        )

    maintain_order = ir.options[5]
    if maintain_order != "none":
        return _lower_ir_fallback(
            ir,
            rec,
            msg=f"Join({maintain_order=}) not supported for multiple partitions.",
        )

    if has_non_pointwise_keys:
        return _lower_ir_fallback(
            ir,
            rec,
            msg="Multi-partition Join not supported for non-pointwise key expressions.",
        )
    new_node = ir.reconstruct(children)
    partition_info[new_node] = PartitionInfo(count=output_count)
    return new_node, partition_info


@lower_ir_node.register(AsofJoin)
def _(
    ir: AsofJoin, rec: LowerIRTransformer
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:
    if (zlice := ir.options[0]) is not None:
        # TODO: Push this slice into the left input when doing so preserves
        # global row selection and key evaluation/validation.
        offset, length = zlice
        new_join = AsofJoin(
            ir.schema,
            ir.left_on,
            ir.right_on,
            ir.left_by,
            ir.right_by,
            (None, *ir.options[1:]),
            *ir.children,
        )
        return rec(Slice(ir.schema, offset, length, new_join))

    if not _has_direct_asof_on(ir):
        return _lower_ir_fallback(
            ir, rec, msg="As-of join on expressions uses single-partition fallback."
        )

    children, child_partition_info = zip(
        *(rec(child) for child in ir.children), strict=True
    )
    partition_info = reduce(operator.or_, child_partition_info)
    left = children[0]
    new_node = ir.reconstruct(children)
    partition_info[new_node] = PartitionInfo(
        count=partition_info[left].count,
    )
    return new_node, partition_info
