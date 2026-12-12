# libcudf C++ example: Smith-Waterman read alignment with JIT UDFs

This C++ example demonstrates the use of libcudf's JIT/LTO user-defined functions (UDFs) to align
short DNA reads to a reference genome using the Smith-Waterman algorithm.

## What the example computes

The input is a set of short DNA reads and a reference genome. Each read is a string of up to 128
bases, and every base is one of A, C, G or T. The reference genome is stored as a few long strings
called contigs. Aligning a read means finding the place in the reference that it matches best,
while tolerating a few mismatched bases and short gaps.

The Smith-Waterman algorithm measures how well a read $a$ matches a stretch $b$ of the reference. It
fills a table of scores, where $H_{i,j}$ is the score of the best alignment that ends at base $i$ of
the read and base $j$ of the reference:

$$H_{i,j} = \max\left(0,\ H_{i-1,j-1} + s(a_i, b_j),\ E_{i,j},\ F_{i,j}\right)$$

$$E_{i,j} = \max\left(E_{i,j-1} - \beta,\ H_{i,j-1} - \alpha\right), \qquad F_{i,j} = \max\left(F_{i-1,j} - \beta,\ H_{i-1,j} - \alpha\right)$$

Here $s(a_i, b_j)$ is +2 when the two bases match and -4 when they differ. A gap costs
$\alpha = 4$ for its first base and $\beta = 2$ for each additional base. $E_{i,j}$ and $F_{i,j}$
are the scores of the best alignments that end with a gap in the read and in the reference,
respectively. The alignment score is the largest value in the table. The 0 in the first formula
lets an alignment start anywhere, which is what makes the alignment local.

For example, `GATTACA` and `GATCACA` differ only in their fourth base. Their best alignment pairs
all seven bases, so it scores $6 \cdot 2 - 4 = 8$. Its CIGAR string, which describes the alignment,
is `7M`: seven aligned bases.

Scoring every read against the entire reference would take too long, so the example works in four
steps:

1. **Window.** Each contig is cut into overlapping windows of 256 bases that start every 128 bases.
   Every read fits entirely inside at least one window.
2. **Seed.** Each read is paired with every window that shares at least one exact 12-base substring
   (a k-mer) with it. These pairs are the candidates.
3. **Filter.** Only the candidates whose alignment score is at least 60 are kept.
4. **Align.** For each kept pair, the example writes the CIGAR string, such as `45M2I53M`, and the
   position on the contig where the alignment starts.

## Implementations

Steps 1, 2 and 4 are the same for both implementations and run only once. Step 1 cuts the windows
with `slice_strings`. Step 2 converts every k-mer of the reads and of the windows into an INT32 code
using an indexed transform UDF, then pairs the reads with the windows with an inner join on those
codes. Step 4 writes the CIGAR strings with another indexed transform UDF.

Step 3 is implemented in two ways:

| Implementation | Details | Kernels per call |
|---|---|---:|
| Materialized | `gather`, a scoring transform UDF, `binary_operation` and `apply_retention_mask` | 12 |
| Fused JIT | `filter_join_indices_jit` with a single join predicate UDF that scores each pair | 4 |

The UDFs are compiled ahead of time and linked at runtime with the scoring code, which is compiled
at runtime with the gap penalties as constants. The example checks on the GPU that both
implementations keep the same pairs.

## Compile and execute

```bash
# Configure project
cmake -S . -B build/
# Build
cmake --build build/ --parallel $PARALLEL_LEVEL
# Usage: smith_waterman [--reads <reads>] [--reference <reference>] [--iterations <N>]
#                       [--impl <AB|all>] [--match <N>] [--mismatch <N>] [--gap-open <N>]
#                       [--gap-extend <N>] [--min-score <N>] [--early-exit <Y/N>]
#                       [--check-error <Y/N>] [--output <output>]
# Execute all implementations on the sample
build/smith_waterman --reads reads.parquet --reference reference.parquet --iterations 5
# Generate a larger input and run only the fused JIT implementation
build/reads_generator 1000000 100 reads_1m.parquet reference_1m.parquet
build/smith_waterman --reads reads_1m.parquet --reference reference_1m.parquet --impl B
```

If your machine does not come with a pre-built libcudf binary, expect the
first build to take some time, as it would build libcudf on the host machine.
It may be sped up by configuring the proper `PARALLEL_LEVEL` number.
