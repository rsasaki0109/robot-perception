//! Minimum-cost linear assignment.
//!
//! This is a real combinatorial solver (shortest augmenting paths with dual
//! prices, as in the Hungarian / Jonker–Volgenant algorithms), not a greedy
//! nearest-neighbour pass.
//!
//! "Unmatched" is part of the problem: every row may also take a place of its
//! own at the unmatched cost. Forbidden pairs are encoded as non-finite costs
//! and are never looked at, so only pairs that can be matched cost time: a
//! search ends near the row it started from, however many others there are.

use core::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::error::NumericError;

/// Result of a linear assignment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Assignment {
    /// Pairs `(row, column)` that were matched.
    pub pairs: Vec<(usize, usize)>,
    /// Row indices left unmatched.
    pub unmatched_rows: Vec<usize>,
    /// Column indices left unmatched.
    pub unmatched_columns: Vec<usize>,
}

/// Solves a rectangular linear assignment problem with explicit unmatched
/// costs.
///
/// * `costs` is a `rows x num_columns` matrix. Lower is better. Any
///   non-finite entry (`NaN` or `+/-infinity`) marks a forbidden pair.
/// * `num_columns` is passed explicitly so that a problem with zero rows can
///   still report its columns as unmatched.
/// * `unmatched_row_cost` is the cost of leaving a row unmatched.
/// * `unmatched_column_cost` is the cost of leaving a column unmatched.
///
/// Both unmatched costs must be finite. A match `(i, j)` with cost `c` is
/// chosen over leaving both unmatched when `c < unmatched_row_cost +
/// unmatched_column_cost` (taking the rest of the assignment as fixed).
///
/// Returns [`NumericError`] only for non-finite unmatched costs or inconsistent
/// dimensions.
pub fn linear_assignment(
    costs: &[Vec<f64>],
    num_columns: usize,
    unmatched_row_cost: f64,
    unmatched_column_cost: f64,
) -> Result<Assignment, NumericError> {
    if !unmatched_row_cost.is_finite() || !unmatched_column_cost.is_finite() {
        return Err(NumericError::NonFiniteResult {
            context: "unmatched assignment cost",
        });
    }

    let n_rows = costs.len();
    let n_cols = num_columns;
    if costs.iter().any(|row| row.len() != n_cols) {
        return Err(NumericError::AssignmentFailed);
    }
    if n_rows == 0 || n_cols == 0 {
        return Ok(Assignment {
            pairs: Vec::new(),
            unmatched_rows: (0..n_rows).collect(),
            unmatched_columns: (0..n_cols).collect(),
        });
    }

    // Every column left over costs the same, so a pair only has to beat that.
    // A pair that costs more than leaving both unmatched is never used.
    let edges: Vec<Vec<(usize, f64)>> = costs
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .filter(|(_, c)| c.is_finite())
                .map(|(j, &c)| (j, c - unmatched_column_cost))
                .filter(|&(_, c)| c < unmatched_row_cost)
                .collect()
        })
        .collect();

    // Prices of rows and columns: `cost - row_price - column_price` is never
    // negative, and zero for matched pairs. Free columns have price zero.
    let mut row_price = vec![0.0; n_rows];
    let mut column_price = vec![0.0; n_cols];
    let mut column_of: Vec<Option<usize>> = vec![None; n_rows];
    let mut row_of: Vec<Option<usize>> = vec![None; n_cols];
    // Of the search of one row.
    let mut distance = vec![f64::INFINITY; n_cols];
    let mut reached_from = vec![0_usize; n_cols];
    let mut touched: Vec<usize> = Vec::new();
    let mut settled: Vec<(usize, usize, f64)> = Vec::new();
    let mut heap: BinaryHeap<Candidate> = BinaryHeap::new();

    // If it costs the same, what the rows before have stays theirs; without
    // a margin the rounding would decide.
    let margin = 1e-9 * (unmatched_row_cost.abs() + unmatched_column_cost.abs() + 1.0);

    for start in 0..n_rows {
        // The cheapest way so far to end with a row left unmatched.
        let mut unmatched = (f64::INFINITY, start); // (distance, its row)
        let (mut row, mut base) = (start, 0.0);
        let (total, free_column) = loop {
            let offset = base - row_price[row];
            if offset + unmatched_row_cost < unmatched.0 - margin {
                unmatched = (offset + unmatched_row_cost, row);
            }
            for &(j, cost) in &edges[row] {
                let through = offset + cost - column_price[j];
                if through < distance[j] && through < unmatched.0 - margin {
                    if distance[j] == f64::INFINITY {
                        touched.push(j);
                    }
                    distance[j] = through;
                    reached_from[j] = row;
                    heap.push(Candidate {
                        distance: through,
                        column: j,
                    });
                }
            }
            // Outdated entries: the column was reached on a shorter way since.
            let next = loop {
                match heap.pop() {
                    Some(c) if c.distance > distance[c.column] => {}
                    other => break other,
                }
            };
            match next {
                Some(c) if c.distance < unmatched.0 - margin => match row_of[c.column] {
                    None => break (c.distance, Some(c.column)),
                    Some(owner) => {
                        settled.push((c.column, owner, c.distance));
                        // Not to be reached again, also not by rounding.
                        distance[c.column] = f64::NEG_INFINITY;
                        (row, base) = (owner, c.distance);
                    }
                },
                _ => break (unmatched.0, None),
            }
        };
        row_price[start] += total;
        for (column, owner, at) in settled.drain(..) {
            column_price[column] -= total - at;
            row_price[owner] += total - at;
        }
        // Hand the columns on, back to the row it started from.
        let mut free = match free_column {
            Some(column) => Some((column, reached_from[column])),
            None => column_of[unmatched.1].take().map(|column| {
                row_of[column] = None;
                (column, reached_from[column])
            }),
        };
        while let Some((column, row)) = free {
            let given_up = column_of[row].replace(column);
            row_of[column] = Some(row);
            free = given_up.map(|column| (column, reached_from[column]));
        }
        for j in touched.drain(..) {
            distance[j] = f64::INFINITY;
        }
        heap.clear();
    }

    Ok(Assignment {
        pairs: (0..n_rows)
            .filter_map(|i| column_of[i].map(|j| (i, j)))
            .collect(),
        unmatched_rows: (0..n_rows).filter(|&i| column_of[i].is_none()).collect(),
        unmatched_columns: (0..n_cols).filter(|&j| row_of[j].is_none()).collect(),
    })
}

/// A column and the length of a way to it; the shortest comes first.
struct Candidate {
    distance: f64,
    column: usize,
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .distance
            .total_cmp(&self.distance)
            .then(other.column.cmp(&self.column))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Candidate {}

#[cfg(test)]
mod tests {
    use super::*;

    /// The plain `O(n^3)` algorithm on a padded matrix, to compare with.
    fn solve_dense(
        costs: &[Vec<f64>],
        sentinel: f64,
        unmatched_row_cost: f64,
        unmatched_column_cost: f64,
    ) -> Result<Assignment, NumericError> {
        let n_rows = costs.len();
        let n_cols = costs.first().map_or(0, Vec::len);
        let n = n_rows + n_cols;
        // 1-indexed (n+1) x (n+1) cost matrix; index 0 is unused padding.
        let mut a = vec![vec![sentinel; n + 1]; n + 1];
        for i in 0..n_rows {
            for j in 0..n_cols {
                let c = costs[i][j];
                a[i + 1][j + 1] = if c.is_finite() { c } else { sentinel };
            }
        }
        for i in 0..n_rows {
            a[i + 1][n_cols + 1 + i] = unmatched_row_cost;
        }
        for j in 0..n_cols {
            a[n_rows + 1 + j][j + 1] = unmatched_column_cost;
        }
        // Dummy rows (unmatched columns) and dummy columns (unmatched rows) may
        // pair with each other at zero cost: when real row `i` is matched to real
        // column `j`, row `i`'s dummy column and column `j`'s dummy row are freed
        // and must absorb each other.
        for i in 0..n_cols {
            for j in 0..n_rows {
                a[n_rows + 1 + i][n_cols + 1 + j] = 0.0;
            }
        }

        let assignment = hungarian_square(&a, n)?;

        let mut pairs = Vec::new();
        let mut row_matched = vec![false; n_rows];
        let mut col_matched = vec![false; n_cols];
        // `assignment[j]` is the 1-indexed row assigned to 1-indexed column j.
        for j in 1..=n_cols {
            let row = assignment[j];
            if row >= 1 && row <= n_rows {
                pairs.push((row - 1, j - 1));
                row_matched[row - 1] = true;
                col_matched[j - 1] = true;
            }
        }

        Ok(Assignment {
            pairs,
            unmatched_rows: (0..n_rows).filter(|&i| !row_matched[i]).collect(),
            unmatched_columns: (0..n_cols).filter(|&j| !col_matched[j]).collect(),
        })
    }

    /// Hungarian algorithm on a complete square matrix.
    ///
    /// `a` must be `(n+1) x (n+1)` with 1-indexed rows/columns; `a[0][*]` and
    /// `a[*][0]` are ignored. Returns `assignment[col] = row` (1-indexed) for each
    /// column `1..=n`. All entries must be finite.
    fn hungarian_square(a: &[Vec<f64>], n: usize) -> Result<Vec<usize>, NumericError> {
        if n == 0 {
            return Ok(vec![0; 1]);
        }
        let inf = f64::INFINITY;
        let mut u = vec![0.0_f64; n + 1];
        let mut v = vec![0.0_f64; n + 1];
        let mut p = vec![0_usize; n + 1];
        let mut way = vec![0_usize; n + 1];

        for i in 1..=n {
            p[0] = i;
            let mut j0 = 0_usize;
            let mut minv = vec![inf; n + 1];
            let mut used = vec![false; n + 1];
            loop {
                used[j0] = true;
                let i0 = p[j0];
                let mut delta = inf;
                let mut j1 = 0_usize;
                for j in 1..=n {
                    if used[j] {
                        continue;
                    }
                    let cur = a[i0][j] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
                if !delta.is_finite() {
                    return Err(NumericError::AssignmentFailed);
                }
                for j in 0..=n {
                    if used[j] {
                        u[p[j]] += delta;
                        v[j] -= delta;
                    } else {
                        minv[j] -= delta;
                    }
                }
                j0 = j1;
                if p[j0] == 0 {
                    break;
                }
            }
            loop {
                let j1 = way[j0];
                p[j0] = p[j1];
                j0 = j1;
                if j0 == 0 {
                    break;
                }
            }
        }

        Ok(p)
    }

    fn total_cost(costs: &[Vec<f64>], assignment: &Assignment) -> f64 {
        assignment.pairs.iter().map(|&(i, j)| costs[i][j]).sum()
    }

    /// Brute-force minimum over all injective row->col assignments, including
    /// leaving rows/columns unmatched.
    fn brute_force(costs: &[Vec<f64>], unmatched_row_cost: f64, unmatched_column_cost: f64) -> f64 {
        let n_rows = costs.len();
        let n_cols = costs.first().map_or(0, Vec::len);
        let mut best = f64::INFINITY;
        // Assign each row to either "unmatched" (n_cols) or a column, with
        // columns used at most once.
        let mut used_cols = vec![false; n_cols];
        #[allow(clippy::too_many_arguments)]
        fn recurse(
            row: usize,
            n_rows: usize,
            n_cols: usize,
            costs: &[Vec<f64>],
            used_cols: &mut Vec<bool>,
            current: f64,
            best: &mut f64,
            unmatched_row_cost: f64,
            unmatched_column_cost: f64,
        ) {
            if current >= *best {
                return;
            }
            if row == n_rows {
                // Remaining unused columns are all unmatched.
                let unmatched_cols = used_cols.iter().filter(|&&u| !u).count();
                let total = current + unmatched_cols as f64 * unmatched_column_cost;
                *best = best.min(total);
                return;
            }
            // Leave row unmatched.
            recurse(
                row + 1,
                n_rows,
                n_cols,
                costs,
                used_cols,
                current + unmatched_row_cost,
                best,
                unmatched_row_cost,
                unmatched_column_cost,
            );
            for j in 0..n_cols {
                if !used_cols[j] && costs[row][j].is_finite() {
                    used_cols[j] = true;
                    recurse(
                        row + 1,
                        n_rows,
                        n_cols,
                        costs,
                        used_cols,
                        current + costs[row][j],
                        best,
                        unmatched_row_cost,
                        unmatched_column_cost,
                    );
                    used_cols[j] = false;
                }
            }
        }
        recurse(
            0,
            n_rows,
            n_cols,
            costs,
            &mut used_cols,
            0.0,
            &mut best,
            unmatched_row_cost,
            unmatched_column_cost,
        );
        best
    }

    #[test]
    fn optimal_on_small_problem() {
        let costs = vec![
            vec![4.0, 1.0, 3.0],
            vec![2.0, 0.0, 5.0],
            vec![3.0, 2.0, 2.0],
        ];
        let result = linear_assignment(&costs, 3, 10.0, 10.0).unwrap();
        // The optimal matching is (0,1), (1,0), (2,2) with cost 1+2+2 = 5.
        assert_eq!(total_cost(&costs, &result), 5.0);
    }

    #[test]
    fn matches_brute_force_random_square() {
        // Deterministic pseudo-random small problems.
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f64) / ((1u64 << 31) as f64)
        };
        for n in 1..=4 {
            for _ in 0..20 {
                let costs: Vec<Vec<f64>> = (0..n)
                    .map(|_| (0..n).map(|_| next() * 10.0).collect())
                    .collect();
                let result = linear_assignment(&costs, n, 3.0, 3.0).unwrap();
                let brute = brute_force(&costs, 3.0, 3.0);
                let got = total_cost(&costs, &result)
                    + result.unmatched_rows.len() as f64 * 3.0
                    + result.unmatched_columns.len() as f64 * 3.0;
                assert!((got - brute).abs() < 1e-9, "n={n} got={got} brute={brute}");
            }
        }
    }

    #[test]
    fn rectangular_taller_and_wider() {
        let costs = vec![vec![1.0, 2.0, 3.0], vec![3.0, 1.0, 2.0]];
        let result = linear_assignment(&costs, 3, 100.0, 100.0).unwrap();
        assert_eq!(result.pairs.len(), 2);
        assert!(result.unmatched_columns.len() == 1);

        let costs = vec![vec![1.0, 2.0], vec![3.0, 1.0], vec![2.0, 4.0]];
        let result = linear_assignment(&costs, 2, 100.0, 100.0).unwrap();
        assert_eq!(result.pairs.len(), 2);
        assert_eq!(result.unmatched_rows.len(), 1);
    }

    #[test]
    fn empty_problem() {
        let result = linear_assignment(&[], 0, 1.0, 1.0).unwrap();
        assert!(result.pairs.is_empty());
        assert!(result.unmatched_rows.is_empty());

        let result = linear_assignment(&[vec![], vec![]], 0, 1.0, 1.0).unwrap();
        assert!(result.pairs.is_empty());
        assert_eq!(result.unmatched_rows, vec![0, 1]);
    }

    #[test]
    fn all_forbidden_leaves_everything_unmatched() {
        let costs = vec![
            vec![f64::INFINITY, f64::NAN],
            vec![f64::NEG_INFINITY, f64::INFINITY],
        ];
        let result = linear_assignment(&costs, 2, 5.0, 5.0).unwrap();
        assert!(result.pairs.is_empty());
        assert_eq!(result.unmatched_rows, vec![0, 1]);
        assert_eq!(result.unmatched_columns, vec![0, 1]);
    }

    #[test]
    fn forbidden_pair_does_not_block_valid_pair() {
        let costs = vec![vec![f64::INFINITY, 1.0], vec![1.0, f64::INFINITY]];
        let result = linear_assignment(&costs, 2, 100.0, 100.0).unwrap();
        assert_eq!(result.pairs.len(), 2);
        assert!(result.pairs.contains(&(0, 1)));
        assert!(result.pairs.contains(&(1, 0)));
    }

    #[test]
    fn unmatched_cost_keeps_expensive_pair_unmatched() {
        // Pair cost 8.0 exceeds unmatched alternative 2.0 + 2.0.
        let costs = vec![vec![8.0]];
        let result = linear_assignment(&costs, 1, 2.0, 2.0).unwrap();
        assert!(result.pairs.is_empty());
        assert_eq!(result.unmatched_rows, vec![0]);
        assert_eq!(result.unmatched_columns, vec![0]);

        // Pair cost 3.0 is cheaper than leaving both unmatched (4.0).
        let costs = vec![vec![3.0]];
        let result = linear_assignment(&costs, 1, 2.0, 2.0).unwrap();
        assert_eq!(result.pairs, vec![(0, 0)]);
    }

    #[test]
    fn non_finite_unmatched_cost_is_rejected() {
        let costs = vec![vec![1.0]];
        assert!(linear_assignment(&costs, 1, f64::NAN, 1.0).is_err());
    }

    #[test]
    fn tie_break_is_deterministic() {
        let costs = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
        let first = linear_assignment(&costs, 2, 10.0, 10.0).unwrap();
        let second = linear_assignment(&costs, 2, 10.0, 10.0).unwrap();
        assert_eq!(first, second);
    }

    #[test]
    fn of_equal_costs_the_first_row_keeps_its_column() {
        // 15.99 and the unmatched 16.0 do not add up exactly.
        let costs = vec![vec![15.99]; 5];
        let result = linear_assignment(&costs, 1, 16.0, 0.0).unwrap();
        assert_eq!(result.pairs, vec![(0, 0)]);
        // A place that is as cheap as none is not taken.
        let result = linear_assignment(&[vec![16.0]], 1, 16.0, 0.0).unwrap();
        assert!(result.pairs.is_empty());
    }

    #[test]
    fn same_as_the_dense_algorithm() {
        let mut state: u64 = 7;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f64) / ((1u64 << 31) as f64)
        };
        for round in 0..400 {
            let (rows, columns) = (1 + (next() * 30.0) as usize, 1 + (next() * 30.0) as usize);
            let allowed = [0.05, 0.2, 0.6, 1.0][round % 4];
            let (row_cost, column_cost) = (next() * 12.0, next() * 4.0 * (round % 3) as f64);
            // Also negative costs; no two sums are equal, so there is one answer.
            let costs: Vec<Vec<f64>> = (0..rows)
                .map(|_| {
                    (0..columns)
                        .map(|_| {
                            if next() < allowed {
                                next() * 15.0 - 2.0
                            } else {
                                f64::INFINITY
                            }
                        })
                        .collect()
                })
                .collect();
            let sparse = linear_assignment(&costs, columns, row_cost, column_cost).unwrap();
            let dense = solve_dense(&costs, 1e9, row_cost, column_cost).unwrap();
            let mut pairs = dense.pairs.clone();
            pairs.sort_unstable();
            assert_eq!(sparse.pairs, pairs, "round {round}");
            assert_eq!(sparse.unmatched_rows, dense.unmatched_rows);
            assert_eq!(sparse.unmatched_columns, dense.unmatched_columns);
        }
    }
}
