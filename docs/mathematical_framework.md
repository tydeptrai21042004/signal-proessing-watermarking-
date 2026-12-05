# Mathematical framework

Let a_i > 0 be the frozen public-reference scale of carrier i in the embedding image. For normalized Fourier magnitude z_i, choose the nearest nonnegative parity-compatible center k_i Delta, and let t_i = Delta/2 - |z_i-k_i Delta|. Given a continuous budget B, weights w_i=2a_i² and cap M=Delta/2, solve

    maximize sum_i log(m_i)
    subject to sum_i w_i(m_i-t_i)^2 <= B,
               max(t_i, epsilon) <= m_i <= M.

When the feasible set is nonempty, strict concavity of the logarithmic objective yields a unique margin vector. The KKT update is the clipped positive root of m_i(m_i-t_i)=eta/w_i. For negative t_i the rationalized root avoids cancellation. Monotone dual bisection keeps the feasible-side solution. The compiled solver has linear memory use and O(LK) work for L carriers and K dual iterations. Infeasible continuous budgets are explicitly detected; the embedder tries a bounded set of reserves and accepts only the hard RGB budget.

Projection to each guarded parity interval gives minimum analysis-domain displacement for the specified margin. Independent Fourier coordinates and disjoint reference banks yield the weighted continuous Parseval cost for frozen scales. Integer synthesis solves per-pixel nearest attainable RGB-sum allocation with minimum local squared distortion, not the global discrete spectral problem.

## Joint carrier–reference safe cone

For each band, with fixed normalized intervals [l_i,u_i], physical carrier magnitudes m_i and reference magnitudes r_j, minimize

    E(x,y,a) = 2 sum_i (x_i-m_i)^2 + 2 sum_j (y_j-r_j)^2
    subject to a*l_i <= x_i <= a*u_i,
               sum_j y_j = n*U*a, y_j >= 0, a >= 1e-10.

The positive lower bound matches the decoder's numerical reference floor; degenerate input reference bands are rejected. For fixed a, x_i = clip(m_i, a*l_i, a*u_i) and y_j = max(0,r_j+tau), with tau set by the sum constraint. The reduced cost is convex; its derivative divided by 4 is n*U*tau plus the active carrier-boundary contributions. A safeguarded Newton method with a bisection bracket solves it. The initial bracket follows from the fixed-reference feasible cost and Cauchy–Schwarz on the reference displacement. Phase is preserved and the Parseval cost counts both carrier and reference modifications.

For a nondegenerate chart, fixed-reference and radial-reference candidates are feasible in the cone whenever their scale respects the same positive floor. The cone therefore has no larger continuous energy than these restricted projections. This is a conditional minimum-energy theorem for prescribed safe intervals, not a joint global optimum over quantizer cells, integer images, or attacks. It is independently checked against a constrained numerical optimizer.

After integer realization, recompute the actual normalized coordinates and measure original-host RGB squared error. The default method accepts a marked image only if every clean bit is correct and the hard budget holds. Bounded reserve retries are part of the algorithm. Failure is explicit; no alternate watermark or dummy result is returned. The active calibration enables bounded residual correction and the direct-cone integer-budget repair. See revision_evidence.md for its conditional guarantees and measured limitations.

For target margins m_i and total residual e_i = observed_i - projected_i (including synthesis and attack), a decoding error implies crossing one of the target cell boundaries. Thus BER is bounded by the observed fraction of boundary-crossing perturbations. The upstream margin allocator minimizes target integrated vulnerability mean(log(M/m_i)) at fixed assignment, scales and budget. The conic projection then minimizes energy conditional on those prescribed margins. It is not an exact BER model for nonlinear attacks. The realized clean margin relative to the intended cell is independently recorded.

## Novelty scope
Gain-normalized quantization and projection watermarking are established (e.g. rational dither modulation, https://usiena-air.unisi.it/handle/11365/2801; set-theoretic QIM, https://hajim.rochester.edu/ece/sites/gsharma/papers/AltunSharmaQIMSetThryICASSP06.pdf). The contribution to investigate is the jointly optimized reference/carrier safe cone, its scalar reduction, and audited integer realization in an ordered-processing benchmark. Literature-wide priority and improved BER are not established by the energy inequality.
