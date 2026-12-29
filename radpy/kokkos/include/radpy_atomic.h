#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Boltzmann partition functions and level populations with the
   Hummer-Mihalas occupation probabilities.  The levels of each ion are
   consecutive (ion_level_start). */
typedef struct {
    const double  *level_energy;        /* (n_levels) excitation energy, eV */
    const double  *level_weight;        /* (n_levels) statistical weight */
    const double  *level_ion_potential; /* (n_levels) ionization potential of the ion of the level, erg */
    const double  *level_core_charge;   /* (n_levels) charge that the bound electron sees */
    const int64_t *ion_level_start;     /* (n_ions + 1) first level of each ion */
    const int64_t *level_ion;           /* (n_levels) ion of each level */
    const double  *T_gas;               /* (n_cells) */
    const double  *number_density;      /* (n_cells) atoms and ions */
    const double  *n_e;                 /* (n_cells) */
    const double  *holtsmark_beta;      /* (n_holtsmark) */
    const double  *holtsmark_Q;         /* (n_holtsmark) cumulative Holtsmark distribution */
    int64_t n_holtsmark;
    int64_t n_cells, n_ions, n_levels;
    double ev2erg, kB, e_charge, Ry, a_bohr, holtsmark_field_coefficient;
    int32_t want_levels;
    double *partition_function;         /* (n_cells * n_ions) */
    double *level_population;           /* (n_cells * n_levels) when want_levels */
} AtomicPartitionArgs;

int atomic_partition(const AtomicPartitionArgs *arguments, void *stream);

/* Root of the charge conservation residual in log n_e for each cell, with
   the Saha ionization fractions at the given partition functions.  Each cell
   stops at its own convergence. */
typedef struct {
    const double  *T_gas;              /* (n_cells) */
    const double  *n_element;          /* (n_cells * n_elements) number density of each element */
    const double  *partition_function; /* (n_cells * n_ions) */
    const int64_t *ion_of_stage;       /* (n_elements * n_stages) ion index, -1 where absent */
    const double  *stage_potential;    /* (n_elements * n_stages) erg, +inf where absent */
    const int8_t  *stage_allowed;      /* (n_elements * n_stages) stages that can hold atoms */
    const double  *log_n_e_low;        /* (n_cells) bracket */
    const double  *log_n_e_high;       /* (n_cells) */
    int64_t n_cells, n_elements, n_stages, n_ions;
    double h_planck, m_e, kB;
    int64_t max_iter;
    double x_tolerance, residual_tolerance, boundary_tolerance;
    double  *log_n_e;                  /* (n_cells) the root, or the bracket end of a clamped cell */
    int8_t  *flags;                    /* (n_cells * 8), with these columns:
                                          - 0: bracketed
                                          - 1: converged
                                          - 2: root at low
                                          - 3: root at high
                                          - 4: clamp low
                                          - 5: clamp high
                                          - 6: residual not finite at the start
                                          - 7: residual not finite in an iteration */
    double  *diagnostics;              /* (n_cells * 5), with these columns:
                                          - 0: residual at low
                                          - 1: residual at high
                                          - 2: last bracket low
                                          - 3: last bracket high
                                          - 4: residual at the root */
} AtomicElectronDensityArgs;

/* n_iterations receives the largest number of iterations of a cell. */
int atomic_electron_density(const AtomicElectronDensityArgs *arguments, int64_t *n_iterations,
                            void *stream);

#ifdef __cplusplus
}
#endif
