#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Temperature of radiative equilibrium for each cell: the root in log T of
       4 pi sum_b alpha_abs[b] B_b(T) - E_absorbed
   where B_b(T) is the integral of the Planck function across the bin b.
   Each cell stops at its own convergence. */
typedef struct {
    const double *alpha_abs;   /* (n_cells * n_bins) absorption coefficient */
    const double *nu_edges;    /* (n_bins + 1) */
    const double *E_absorbed;  /* (n_cells) absorption rate 4 pi sum_b alpha_abs J_nu dnu */
    const double *log_T_low;   /* (n_cells) bracket */
    const double *log_T_high;  /* (n_cells) */
    int64_t n_cells, n_bins;
    double h_planck, kB;
    double planck_total_coefficient; /* a c / (4 pi): the frequency integral of the Planck
                                        function is this value times T^4 */
    double planck_series_switch;     /* h nu / kT at which the Planck integral changes from
                                        the lower series to the upper series */
    double planck_normalization;     /* 15 / pi^4 */
    double T_min, T_max;
    int64_t max_iter;
    double x_tolerance, residual_tolerance, boundary_tolerance;
    double *log_T;             /* (n_cells) the root, or the bracket end of a clamped cell */
    int8_t *flags;             /* (n_cells * 8), as in AtomicElectronDensityArgs */
    double *diagnostics;       /* (n_cells * 5) */
} StateTemperatureArgs;

/* n_iterations receives the largest number of iterations of a cell. */
int state_temperature(const StateTemperatureArgs *arguments, int64_t *n_iterations, void *stream);

#ifdef __cplusplus
}
#endif
