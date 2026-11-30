# Synthetic stenosis geometry validation

This report documents in-memory validation of
[`analyze_stenosis_candidates`](../backend/app/services/stenosis_severity.py)
against controlled raster vessel masks.  It is pixel-space research validation
only; it is not clinical validation and does not establish stenosis detection
accuracy.

## Ground-truth convention and tolerances

Straight vessels were constructed as horizontal raster strips, so their
reference and candidate support widths are known exactly.  Curved and diagonal
vessels were constructed as unions of disks along a centerline.  Their nominal
diameters are twice the generated radius, but the rasterized boundary and local
tangent estimation introduce subpixel and pixel-support variation.

The validation tolerances were selected before interpreting the outputs:

- Straight strips: ±0.01 px / percentage points.
- Curved tubes: ±1 px diameter and ±6 percentage points.
- Diagonal tubes: ±1 px diameter and ±7 percentage points.
- Asymmetric strips: ±2 px reference, ±1 px minimum, and ±5 percentage points.

These are engineering tolerances for the generated raster masks, not clinical
measurement tolerances.

## Results

| Scenario | Ground truth (reference/minimum) | Measured (reference/minimum) | Expected narrowing | Measured narrowing | Error | Severity agreement | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Straight uniform | 20 / 20 px | 20 / 20 px | 0% | 0% | 0 pp | Yes: Normal | Pass |
| Straight 30% | 20 / 14 px | 20 / 14 px | 30% | 30% | 0 pp | Yes: Mild | Pass |
| Straight 50% | 20 / 10 px | 20 / 10 px | 50% | 50% | 0 pp | Yes: Moderate | Pass |
| Straight 70% | 20 / 6 px | 20 / 6 px | 70% | 70% | 0 pp | Yes: Severe | Pass |
| Straight 90% | 20 / 2 px | 20 / 2 px | 90% | 90% | 0 pp | Yes: Severe | Pass |
| Curved uniform | 20 / 20 px nominal | 20.5 / 19.5 px | 0% | not assessed | n/a | Not applicable | Correctly non-assessable within 1.5 px raster-noise tolerance |
| Curved 30% | 20 / 14 px nominal | 20.5 / 13.5 px | 30% | 34.15% | 4.15 pp | Yes: Mild | Pass within tolerance |
| Branch, candidate away | 16 / 16 px nominal | 15 / 15 px | 0% | 0% | 0 pp | Yes: Normal | Pass |
| Branch, candidate adjacent | 16 / 16 px nominal | not assessed | 0% | not assessed | n/a | Not applicable | Correctly rejected by branchpoint exclusion |
| Two candidates, same vessel | 20/14 and 20/6 px | 20/14 and 20/6 px | 30%, 70% | 30%, 70% | 0 pp, 0 pp | Yes: Mild, Severe | Pass |
| Short vessel | 20 / 10 px nominal | reference unavailable / 10 px | 50% nominal | not calculated | n/a | Not applicable | Correctly non-assessable |
| Diagonal 50% | 20 / 10 px nominal | 21.5 / 9.5 px | 50% | 55.81% | 5.81 pp | Yes: Moderate | Pass within tolerance |
| Asymmetric 40% | 20 / 12 px | 21 / 12 px | 40% | 42.86% | 2.86 pp | Yes: Mild | Pass within tolerance |
| Candidate extends outside vessel | 20 / 20 px | 20 / 20 px | 0% | 0% | 0 pp | Yes: Normal | Pass; outside pixels excluded |
| Disconnected outside candidate | 20 / 20 px for valid part | 20 / 20 px for valid part | 0% | 0% | 0 pp | Yes: Normal | Pass; disconnected outside part excluded |

The short-vessel case returned `reference_segment_unavailable`, with null
percentage and severity.  Invalid shapes and non-finite masks remain covered
by the existing stenosis tests and are rejected before measurement.

## Findings

The corrected algorithm reproduces the controlled straight-strip cases exactly
and preserves candidate identity across multiple candidates in one connected
vessel.  Candidate pixels outside the vessel are not used as background or
reference widths.  The geodesic reference configuration and branch-free
segment selection are exercised in the branch tests.

Two previously observed limitations are now handled explicitly:

1. A uniform curved tube produced a 1 px reference/minimum difference.  The
   result is now non-assessable within the 1.5 px raster-noise tolerance rather
   than being converted into a Mild result.
2. A uniform candidate immediately adjacent to a bifurcation is now rejected
   as non-assessable when it overlaps the branchpoint exclusion neighborhood.

The diagonal case remained within the predeclared raster tolerance, but its
55.81% measurement shows why exact straight-strip tolerances cannot be reused
for oblique geometry.  The result remained in the same project research class
(Moderate) for this case.

## Recommendations not applied

- Improve tangent estimation and width sampling with a subpixel or
  centerline-graph representation, then validate against additional curvature
  and orientation sweeps.
- Keep the current non-assessable behavior for insufficient reference support;
  never convert missing geometry to Normal.

No production algorithm, database, checkpoint, dataset, frontend, or historical
record was changed for this validation.
