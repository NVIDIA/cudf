# libcudf C++ example: molecular-dynamics neighbor list with JIT UDFs

This C++ example demonstrates the use of libcudf's JIT/LTO user-defined functions (UDFs) to build
the neighbor list of a molecular-dynamics (MD) system and sum the Lennard-Jones (LJ) energy of its
pairs.

## Computation

Given $N$ particles at positions $\mathbf{r}_i = (x_i, y_i, z_i)$ in a periodic cubic box of edge
$L$, the example finds every pair closer than a cutoff $r_c$ (the neighbor list) and sums their
Lennard-Jones energy:

$$E = \sum_{\substack{i < j \\ r_{ij} < r_c}} 4\varepsilon \left[ \left(\frac{\sigma}{r_{ij}}\right)^{12} - \left(\frac{\sigma}{r_{ij}}\right)^{6} \right]$$

The box is periodic: a particle leaving through one face re-enters through the opposite one. So
every particle must lie inside the box, $0 \le x_i, y_i, z_i < L$ (see `--check-error`), and
$r_{ij}$ is the distance to the closest periodic copy of $j$, the *minimum image*. Per axis,
$d = \Delta x - L \cdot \mathrm{rint}(\Delta x / L)$: with $L = 10$, $x_i = 1$ and $x_j = 9$, the
distance is 2, not 8.

Checking all $N^2 / 2$ pairs is too slow, so the example uses a cell list:

1. **Bin** the particles into cells whose edge is at least $r_c$, and sort them by cell so each
   cell's particles are contiguous in memory. A partner closer than $r_c$ is then in the
   particle's own cell or one of the 26 cells around it.
2. **Pair** each particle with the particles of its own cell and 13 of the 26 (the *half shell*,
   so each pair of cells is visited once). This gives about 180 candidate pairs per particle
   instead of $N$.
3. **Filter and sum**: keep each candidate once ($i < j$ within a cell) if $r_{ij}^2 < r_c^2$, and
   add its energy to $E$.

The example uses reduced LJ units ($\varepsilon = \sigma = 1$), a density of 0.8 and $r_c = 2.5$.

## Implementations

Steps 1 and 2 are the same for all implementations and run only once. Step 1 computes the cell of
each particle with a transform UDF, then sorts the particles by cell. Step 2 lists the cells of each
particle's half shell with an indexed transform UDF, then pairs each particle with the particles of
those cells with an inner join on the cell.

Step 3 is implemented in four ways:

| Implementation | Details | Kernels per call |
|---|---|---:|
| Chained primitives | `gather`, `binary_operation`, `unary_operation`, `apply_retention_mask` and `reduce`, one kernel per arithmetic step | 96 |
| JIT AST | `filter_join_indices_jit` with an AST join predicate that keeps each pair, then `gather`, `compute_column_jit` with an AST energy expression and `reduce` | 19 |
| Fused JIT | `filter_join_indices_jit` with a single join predicate UDF, compiled at runtime, that keeps each pair and adds its energy to partial sums | 7 |
| Handwritten kernel | A single handwritten CUDA kernel, the performance ceiling | 1 |

Kernel counts leave out the one-element copies of scalar operands. The results of all
implementations are checked against each other on the device.

## Compile and execute

```bash
# Configure project
cmake -S . -B build/
# Build
cmake --build build/ --parallel $PARALLEL_LEVEL
# Usage: neighbor_list [--input <input>] [--iterations <N>] [--impl <ABCD|all>]
#                      [--full-shell <Y/N>] [--check-error <Y/N>]
# Execute all implementations on the sample
build/neighbor_list --input particles.parquet --iterations 5
# Generate a larger input and run only the fused JIT implementation
build/particles_generator 1048576 particles_1m.parquet
build/neighbor_list --input particles_1m.parquet --impl C
```

If your machine does not come with a pre-built libcudf binary, expect the
first build to take some time, as it would build libcudf on the host machine.
It may be sped up by configuring the proper `PARALLEL_LEVEL` number.
