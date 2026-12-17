# SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

import cupy as cp
import numpy as np
import pandas as pd

import cudf
from cudf.api.types import is_bool
from cudf.core._compat import PANDAS_GE_31
from cudf.core.abc import Serializable
from cudf.core.column.column import deserialize_columns
from cudf.core.groupby.groupby import (
    DataFrameGroupBy,
    GroupBy,
    SeriesGroupBy,
    _Grouping,
)
from cudf.options import get_option
from cudf.utils._warnings import _warn_pandas_31_deprecation

if TYPE_CHECKING:
    import pylibcudf as plc

    from cudf._typing import DataFrameOrSeries
    from cudf.core.index import Index


class _Resampler(GroupBy):
    grouping: "_ResampleGrouping"

    def __init__(self, obj, by, axis=None, kind=None):
        if not isinstance(by, _ResampleGrouping):
            by = _ResampleGrouping(obj, by)
        super().__init__(obj, by=by)

    def _restore_freq(self, result: DataFrameOrSeries) -> DataFrameOrSeries:
        if self.grouping._freq is not None and isinstance(
            result.index, cudf.DatetimeIndex
        ):
            if result is self.obj:
                result = result.copy(deep=False)
            result.index = cudf.DatetimeIndex._from_column(
                result.index._column,
                name=result.index.name,
                freq=self.grouping._freq,
            )
        return result

    def agg(self, func=None, *args, engine=None, engine_kwargs=None, **kwargs):
        if (
            PANDAS_GE_31
            and isinstance(self.obj, cudf.Series)
            and isinstance(func, list)
            and not func
            and not args
            and not kwargs
        ):
            result = self._restore_freq(
                cudf.DataFrame(index=self.grouping.bin_labels)
            )
        else:
            result = super().agg(
                func,
                *args,
                engine=engine,
                engine_kwargs=engine_kwargs,
                **kwargs,
            )
        if (
            PANDAS_GE_31
            and isinstance(self.obj, cudf.Series)
            and isinstance(func, (list, dict))
            and not func
            and result._num_columns == 0
        ):
            result.columns = pd.Index([])
        return result

    def asfreq(self):
        return self._restore_freq(
            self.obj._align_to_index(
                self.grouping.bin_labels,
                how="right",
                sort=False,
                allow_non_unique=True,
            )
        )

    def size(self):
        # GroupBy.size bypasses _Resampler.agg and so doesn't pick up the
        # bin-label freq. Re-align to the full set of bins (filling empty
        # buckets with 0, since size is non-null in pandas) and re-attach
        # the freq.
        result = super().size()
        if len(self.grouping.bin_labels) != len(result):
            index = cudf.Index(
                self.grouping.bin_labels, name=self.grouping.names[0]
            )
            result = (
                result._align_to_index(
                    index, how="right", sort=False, allow_non_unique=True
                )
                .fillna(0)
                .astype(result.dtype)
            )
        return self._restore_freq(result.sort_index())

    def _scan_fill(
        self, method: plc.replace.ReplacePolicy, limit: int | None
    ) -> DataFrameOrSeries:
        # TODO: can this be more efficient?

        # first, compute the outer join between `self.obj` and the `bin_labels`
        # to get the sampling "gaps":
        upsampled = self.obj._align_to_index(
            self.grouping.bin_labels,
            how="outer",
            sort=True,
            allow_non_unique=True,
        )

        filled = upsampled._fillna(method=method, limit=limit)

        # filter the result to only include the values corresponding
        # to the bin labels:
        return self._restore_freq(
            filled._align_to_index(
                self.grouping.bin_labels,
                how="right",
                sort=False,
                allow_non_unique=True,
            )
        )

    def serialize(self):
        header, frames = super().serialize()
        grouping_head, grouping_frames = self.grouping.serialize()
        header["grouping"] = grouping_head
        header["resampler_type"] = type(self).__name__
        header["grouping_frames_count"] = len(grouping_frames)
        frames.extend(grouping_frames)
        return header, frames

    @classmethod
    def deserialize(cls, header, frames):
        obj_type = Serializable._name_type_map[header["obj_type_name"]]
        obj = obj_type.deserialize(
            header["obj"], frames[: header["num_obj_frames"]]
        )
        grouping = _ResampleGrouping.deserialize(
            header["grouping"], frames[header["num_obj_frames"] :]
        )
        resampler_cls = Serializable._name_type_map[header["resampler_type"]]
        out = resampler_cls.__new__(resampler_cls)
        out.grouping = grouping
        super().__init__(out, obj, by=grouping)
        return out


def _resampler_selection_key(key):
    if isinstance(key, tuple):
        _warn_pandas_31_deprecation(
            "Passing a tuple to __getitem__ is deprecated and "
            "will raise a KeyError in a future version. Use a list instead."
        )
        return list(key)
    if isinstance(key, (cudf.Index, cudf.Series)):
        key = key.to_pandas()
    elif isinstance(key, cp.ndarray):
        key = key.get()
    if isinstance(key, (pd.Index, pd.Series, np.ndarray)):
        return list(key)
    return key


class DataFrameResampler(_Resampler, DataFrameGroupBy):
    def _validate_selection(self, key):
        columns = self.obj._data.to_pandas_index
        if len(columns.intersection(key)) != len(set(key)):
            missing = list(set(key).difference(columns))
            raise KeyError(f"Columns not found: {str(missing)[1:-1]}")

    def __getitem__(self, key):
        normalize = PANDAS_GE_31 and get_option("mode.pandas_compatible")
        if normalize:
            key = _resampler_selection_key(key)
        if normalize and isinstance(key, list):
            self._validate_selection(key)
            grouping = self.grouping
            if key and all(map(is_bool, key)) and not all(key):
                selected, grouping = grouping._select_rows(self.obj, key)
            else:
                selected = self.obj[key]
            child = DataFrameGroupBy(
                selected,
                grouping,
                sort=self._sort,
                dropna=self._dropna,
                as_index=self._as_index,
                group_keys=self._group_keys,
            )
            child._selection = tuple(key)
        else:
            child = super().__getitem__(key)
        # The child owns a copy of the bins. Every selected column,
        # including an explicitly selected `on` column, is a value.
        child.grouping._named_columns.clear()
        return child


class SeriesResampler(_Resampler, SeriesGroupBy):
    pass


class _ResampleGrouping(_Grouping):
    bin_labels: Index
    _last_bin_counts: tuple[int, int] | None = None

    def _select_rows(self, obj, mask):
        # pandas applies the mask in time order, then reduces the compacted
        # values at the original bin offsets. size() still sees every bin.
        times = (
            obj._data[self._named_columns[0]]
            if self._named_columns
            else obj.index.get_level_values(self.names[0])._column
        )
        bins = self._key_columns[0]
        if not times.is_monotonic_increasing:
            order = times.argsort()
            obj = obj.take(order)
            bins = bins.take(order)
        selected = obj[mask]
        starts = bins.searchsorted(self.bin_labels._column)
        stops = bins.searchsorted(self.bin_labels._column, side="right")
        last_start = int(starts.element_indexing(-1))
        result = self.copy(deep=False)
        result._key_columns = [bins.slice(0, len(selected))]
        result._masked_sizes = cudf.Series._from_column(
            (stops - starts).astype(np.dtype(np.int64)),
            index=result.bin_labels,
        )
        result._last_bin_counts = (
            len(selected) - last_start,
            len(bins) - last_start,
        )
        return selected, result

    def _validate_masked_first_last(self, dtype, op, *, skipna):
        # Only pandas' Arrow and string kernels accept compacted values.
        if not isinstance(dtype, (pd.ArrowDtype, pd.StringDtype)):
            raise AssertionError("len(index) != len(labels)")
        # Without null skipping pandas takes the original bin endpoints.
        if (
            not skipna
            and self._last_bin_counts is not None
            and (op == "last" or self._last_bin_counts[0] <= 0)
        ):
            raise IndexError("Bin endpoint beyond the selected rows")

    def _validate_masked_reductions(self, columns, aggregations):
        if self._last_bin_counts is None:
            return
        # pandas uses reduceat only for these operations on null-free
        # NumPy numeric blocks. Other kernels check the original labels.
        for col, aggs in zip(columns, aggregations, strict=True):
            for _, kind in aggs:
                if col.dtype.kind in "mM" and (
                    kind in {"PRODUCT", "VAR"}
                    or (kind == "SUM" and col.dtype.kind == "M")
                ):
                    op = "prod" if kind == "PRODUCT" else kind.lower()
                    if col.dtype.kind == "M":
                        raise TypeError(
                            f"datetime64 type does not support operation '{op}'"
                        )
                    raise TypeError(
                        f"timedelta64 type does not support {op} operations"
                    )
                if kind in {"VAR", "STD"}:
                    raise ValueError("len(index) != len(labels)")
                if kind not in {"SUM", "PRODUCT", "MEAN", "MIN", "MAX"}:
                    continue
                if (
                    isinstance(col.dtype, np.dtype)
                    and col.dtype.kind in "iufb"
                    and not col.has_nulls(include_nan=True)
                ):
                    if self._last_bin_counts[0] <= 0:
                        raise IndexError("Bin starts beyond the selected rows")
                elif kind in {"MIN", "MAX"}:
                    raise AssertionError("len(index) != len(labels)")
                else:
                    raise ValueError("len(index) != len(labels)")

    _reduction_identities = {
        "SUM": 0,
        "STRING_SUM": "",
        "SIZE": 0,
        "COUNT": 0,
        "NUNIQUE": 0,
        "PRODUCT": 1,
        "ANY": False,
        "ALL": True,
    }

    @property
    def _selection_keys(self):
        return self

    def _fill_reduction_identity(self, col, kind, keep):
        value = self._reduction_identities[kind]
        if kind == "SUM" and col.dtype.kind == "m":
            value = pd.Timedelta(0)
        return col.where(keep, value, inplace=True)

    def _complete_reduction(self, result, func, *, min_count=0):
        # Both whole-frame and selected reductions include unobserved
        # time bins. Scans retain the source row index.
        index = cudf.DatetimeIndex._from_column(
            self.bin_labels._column, name=self.names[0], freq=self._freq
        )
        if isinstance(func, str):
            fill = self._reduction_identities[func.upper()]
            if func == "string_sum" and min_count > 0:
                fill = None
            result = result.reindex(index, fill_value=fill)
        elif len(result) == len(index):
            result = result.sort_index()
        else:
            observed = (
                index._column.isin(result.index._column)
                if any(kind in self._reduction_identities for kind in func)
                else None
            )
            result = result._align_to_index(
                index, how="right", sort=False, allow_non_unique=True
            )
            # An observed sum of opposite infinities can be missing.
            # Only newly inserted bins receive the aggregation identity.
            for (name, col), kind in zip(
                result._column_labels_and_values, func, strict=True
            ):
                if kind in self._reduction_identities:
                    result._data[name] = self._fill_reduction_identity(
                        col, kind, observed
                    )
        result.index = index
        if self._last_bin_counts is not None and not isinstance(func, str):
            # pandas uses the original bin size for the mean denominator.
            kept, size = self._last_bin_counts
            for (name, col), kind in zip(
                result._column_labels_and_values, func, strict=True
            ):
                if kind == "MEAN":
                    col[-1:] = col.slice(-1, len(col)) * kept / size
                elif kind == "COUNT":
                    if len(self._obj) != 1:
                        raise ValueError("Mask and grouping lengths differ")
                    # A single retained row broadcasts over the original bins.
                    if col.any():
                        result._data[name] = (
                            self._masked_sizes._column.copy().astype(col.dtype)
                        )
        return result

    def __init__(self, obj, by=None, level=None):
        self._freq = getattr(by, "freq", None)
        super().__init__(obj, by, level)

    def copy(self, deep=True):
        out = super().copy(deep=deep)
        result = _ResampleGrouping.__new__(_ResampleGrouping)
        result.names = out.names
        result._named_columns = out._named_columns
        result._key_columns = out._key_columns
        result.bin_labels = self.bin_labels.copy(deep=deep)
        result._freq = self._freq
        result._last_bin_counts = self._last_bin_counts
        if self._masked_sizes is not None:
            result._masked_sizes = self._masked_sizes.copy(deep=deep)
        return result

    @property
    def keys(self):
        index = super().keys
        if self._freq is not None and isinstance(index, cudf.DatetimeIndex):
            return cudf.DatetimeIndex._from_column(
                index._column, name=index.name, freq=self._freq
            )
        return index

    def serialize(self):
        header, frames = super().serialize()
        labels_head, labels_frames = self.bin_labels.serialize()
        header["__bin_labels"] = labels_head
        header["__bin_labels_count"] = len(labels_frames)
        header["_freq"] = self._freq
        header["_last_bin_counts"] = self._last_bin_counts
        frames.extend(labels_frames)
        if self._masked_sizes is not None:
            header["_masked_sizes"], sizes_frames = (
                self._masked_sizes.serialize()
            )
            header["_sizes_frames"] = len(sizes_frames)
            frames.extend(sizes_frames)
        return header, frames

    @classmethod
    def deserialize(cls, header, frames):
        names = header["names"]
        out = _ResampleGrouping.__new__(_ResampleGrouping)
        if "_masked_sizes" in header:
            n = header["_sizes_frames"]
            out._masked_sizes = cudf.Series.deserialize(
                header["_masked_sizes"], frames[-n:]
            )
            frames = frames[:-n]
        key_columns = deserialize_columns(
            header["columns"], frames[: -header["__bin_labels_count"]]
        )
        out.names = names
        out._named_columns = list(header["_named_columns"])
        out._key_columns = key_columns
        out.bin_labels = cudf.Index.deserialize(
            header["__bin_labels"], frames[-header["__bin_labels_count"] :]
        )
        out._freq = header["_freq"]
        out._last_bin_counts = header.get("_last_bin_counts")
        return out

    def _handle_frequency_grouper(self, by):
        from pandas.tseries.offsets import Day
        # if `by` is a time frequency grouper, we bin the key column
        # using bin intervals specified by `by.freq`, then use *that*
        # as the groupby key

        freq = by.freq
        label = by.label
        closed = by.closed

        if isinstance(freq, (cudf.DateOffset, pd.DateOffset)):
            raise NotImplementedError(
                "Resampling by DateOffset objects is not yet supported."
            )
        if not isinstance(freq, str):
            raise TypeError(
                f"Unsupported type for freq: {type(freq).__name__}"
            )
        # convert freq to a pd.DateOffset:
        offset = pd.tseries.frequencies.to_offset(freq)

        if offset.freqstr == "M" or offset.freqstr.startswith("W-"):
            label = "right" if label is None else label
            closed = "right" if closed is None else closed
        else:
            label = "left" if label is None else label
            closed = "left" if closed is None else closed

        # determine the key column
        if by.key is None and by.level is None:
            # then assume that the key is the index of `self._obj`:
            self._handle_index(self._obj.index)
        elif by.key is not None:
            self._handle_label(by.key)
        elif by.level is not None:
            self._handle_level(by.level)

        if not len(self._key_columns) == 1:
            raise ValueError("Must resample on exactly one column")

        key_column = self._key_columns[0]

        if not key_column.dtype.kind == "M":
            raise TypeError(
                f"Can only resample on a DatetimeIndex or datetime column, "
                f"got column of type {key_column.dtype}"
            )

        # get the start and end values that will be used to generate
        # the bin labels
        min_date = key_column.min()
        max_date = key_column.max()
        start, end = _get_timestamp_range_edges(
            pd.Timestamp(min_date),
            pd.Timestamp(max_date),
            offset,
            closed=closed,
        )

        # Track the natural end before adding the safety margin.
        # When closed='right' and max_date falls exactly on a bin right
        # boundary, _get_timestamp_range_edges returns end == max_date
        # (the "already the end of the road" case in _adjust_dates_anchored).
        # In that case pandas includes one trailing empty bin, so we must too.
        natural_end = end

        # in some cases, an extra time stamp is required in order to
        # bin all the values. It's OK if we generate more labels than
        # we need, as we remove any unused labels below
        end += offset

        # generate the labels for binning the key column:
        bin_labels = cudf.date_range(
            start=start,
            end=end,
            freq=freq,
        )

        # Pandas resample preserves the input column's resolution, so the
        # resulting timestamp column should match `key_column.dtype` rather
        # than be derived from the offset. libcudf requires the bin labels
        # and key column to share a dtype, so we compute a `result_type`
        # and cast them both to that type.
        result_type = key_column.dtype
        cast_key_column = key_column.astype(result_type)
        cast_bin_labels = bin_labels.astype(result_type)

        # bin the key column:
        bin_numbers = cast_key_column.label_bins(
            left_edge=cast_bin_labels[:-1]._column,
            left_inclusive=closed == "left",
            right_edge=cast_bin_labels[1:]._column,
            right_inclusive=closed == "right",
        )

        if label == "right":
            cast_bin_labels = cast_bin_labels[1:]
        else:
            cast_bin_labels = cast_bin_labels[:-1]

        # if we have more labels than bins, remove the extra labels.
        # When closed='right' and max_date was exactly on a bin right boundary
        # (natural_end == max_date), include one trailing empty bin to match
        # pandas behavior. This only applies to Day offsets; sub-day Tick
        # offsets (e.g. Second) do not exhibit this behaviour.

        nbins = bin_numbers.max() + 1
        if (
            not PANDAS_GE_31
            and isinstance(offset, Day)
            and closed == "right"
            and natural_end == pd.Timestamp(max_date)
        ):
            nbins = min(nbins + 1, len(cast_bin_labels))
        if len(cast_bin_labels) > nbins:
            cast_bin_labels = cast_bin_labels[:nbins]

        cast_bin_labels.name = self.names[0]
        if isinstance(cast_bin_labels, cudf.DatetimeIndex):
            cast_bin_labels = cudf.DatetimeIndex._from_data(
                data=cast_bin_labels._data,
                name=cast_bin_labels.name,
                freq=freq,
            )
        self.bin_labels = cast_bin_labels

        # replace self._key_columns with the binned key column:
        self._key_columns = [
            cast_bin_labels._gather(
                bin_numbers, check_bounds=False
            )._column.astype(result_type)
        ]


# NOTE: this function is vendored from Pandas
def _get_timestamp_range_edges(
    first, last, freq, closed="left", origin="start_day", offset=None
):
    """
    Adjust the `first` Timestamp to the preceding Timestamp that resides on
    the provided offset. Adjust the `last` Timestamp to the following
    Timestamp that resides on the provided offset. Input Timestamps that
    already reside on the offset will be adjusted depending on the type of
    offset and the `closed` parameter.

    Parameters
    ----------
    first : pd.Timestamp
        The beginning Timestamp of the range to be adjusted.
    last : pd.Timestamp
        The ending Timestamp of the range to be adjusted.
    freq : pd.DateOffset
        The dateoffset to which the Timestamps will be adjusted.
    closed : {'right', 'left'}, default None
        Which side of bin interval is closed.
    origin : {'epoch', 'start', 'start_day'} or Timestamp, default 'start_day'
        The timestamp on which to adjust the grouping. The timezone of origin
        must match the timezone of the index.  If a timestamp is not used,
        these values are also supported:

        - 'epoch': `origin` is 1970-01-01
        - 'start': `origin` is the first value of the timeseries
        - 'start_day': `origin` is the first day at midnight of the timeseries
    offset : pd.Timedelta, default is None
        An offset timedelta added to the origin.

    Returns
    -------
    A tuple of length 2, containing the adjusted pd.Timestamp objects.
    """
    from pandas.tseries.offsets import Day, Tick

    if isinstance(freq, (Tick, Day)):
        index_tz = first.tz
        if isinstance(origin, pd.Timestamp) and (origin.tz is None) != (
            index_tz is None
        ):
            raise ValueError(
                "The origin must have the same timezone as the index."
            )
        elif origin == "epoch":
            # set the epoch based on the timezone to have similar bins results
            # when resampling on the same kind of indexes on different
            # timezones
            origin = pd.Timestamp("1970-01-01", tz=index_tz)

        if isinstance(freq, Day):
            # _adjust_dates_anchored assumes 'D' means 24H, but first/last
            # might contain a DST transition (23H, 24H, or 25H).
            # So "pretend" the dates are naive when adjusting the endpoints
            first = first.tz_localize(None)
            last = last.tz_localize(None)
            if isinstance(origin, pd.Timestamp):
                origin = origin.tz_localize(None)

        first, last = _adjust_dates_anchored(
            first, last, freq, closed=closed, origin=origin, offset=offset
        )
        if isinstance(freq, Day):
            first = first.tz_localize(index_tz)
            last = last.tz_localize(index_tz)
    else:
        if first is not pd.NaT:
            first = first.normalize()
        if last is not pd.NaT:
            last = last.normalize()

        if closed == "left":
            first = pd.Timestamp(freq.rollback(first))
        else:
            first = pd.Timestamp(first - freq)

        last = pd.Timestamp(last + freq)

    return first, last


# NOTE: this function is vendored from Pandas
def _adjust_dates_anchored(
    first, last, freq, closed="right", origin="start_day", offset=None
):
    # First and last offsets should be calculated from the start day to fix an
    # error cause by resampling across multiple days when a one day period is
    # not a multiple of the frequency. See GH 8683
    # To handle frequencies that are not multiple or divisible by a day we let
    # the possibility to define a fixed origin timestamp. See GH 31809
    if first is pd.NaT and last is pd.NaT:
        return first, last
    origin_nanos = 0  # origin == "epoch"
    if origin == "start_day":
        origin_nanos = first.normalize().value
    elif origin == "start":
        origin_nanos = first.value
    elif isinstance(origin, pd.Timestamp):
        origin_nanos = origin.value
    origin_nanos += offset.value if offset else 0

    # GH 10117 & GH 19375. If first and last contain timezone information,
    # Perform the calculation in UTC in order to avoid localizing on an
    # Ambiguous or Nonexistent time.
    first_tzinfo = first.tzinfo
    last_tzinfo = last.tzinfo
    if first_tzinfo is not None:
        first = first.tz_convert("UTC")
    if last_tzinfo is not None:
        last = last.tz_convert("UTC")

    foffset = (first.value - origin_nanos) % freq.nanos
    loffset = (last.value - origin_nanos) % freq.nanos

    if closed == "right":
        if foffset > 0:
            # roll back
            fresult = first.value - foffset
        else:
            fresult = first.value - freq.nanos

        if loffset > 0:
            # roll forward
            lresult = last.value + (freq.nanos - loffset)
        else:
            # already the end of the road
            lresult = last.value
    else:  # closed == 'left'
        if foffset > 0:
            fresult = first.value - foffset
        else:
            # start of the road
            fresult = first.value

        if loffset > 0:
            # roll forward
            lresult = last.value + (freq.nanos - loffset)
        else:
            lresult = last.value + freq.nanos
    fresult = pd.Timestamp(fresult)
    lresult = pd.Timestamp(lresult)
    if first_tzinfo is not None:
        fresult = fresult.tz_localize("UTC").tz_convert(first_tzinfo)
    if last_tzinfo is not None:
        lresult = lresult.tz_localize("UTC").tz_convert(last_tzinfo)
    return fresult, lresult
