#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Rate equations of the level populations in non-local thermodynamic
   equilibrium (NLTE).

   The unknowns are the states of the network: the levels of each ion stage,
   and one state for a stage that has no levels (a bare nucleus).  The states
   of a stage are consecutive and its ground state is first.  The stages of an
   element are consecutive.

   The rates of one cell are one array of n_entries values.  A stage with n
   states has a block of (n + 1)^2 values in this array, in the sequence
   [to, from].  The indices 0 .. n - 1 are the states of the stage, and the
   index n is the ground state of the next stage.  The row n holds the
   ionization rates into that ground state, and the column n holds the
   recombination rates out of it.  All rates between two stages have the
   ground state of the upper stage at one end, so each rate of the network has
   one entry.  A rate is the number of transitions in one second for each atom
   in the `from` state [s^-1]. */

/* Lines of the network, in the sequence of their excitation entry.  Each
   line adds its excitation rate times the occupation probability of the
   upper state to entry_excitation, and its deexcitation rate times the
   occupation probability of the lower state to entry_deexcitation. */
typedef struct {
    const int32_t *lower_state;        /* (n_lines) state of the lower level */
    const int32_t *upper_state;        /* (n_lines) state of the upper level */
    const int64_t *entry_excitation;   /* (n_lines) entry [upper state, lower state] */
    const int64_t *entry_deexcitation; /* (n_lines) entry [lower state, upper state] */
    int64_t n_lines;
    const double *occupation;          /* (n_cells * n_states) occupation probability */
    int64_t n_cells, n_states;
    double *rate;                      /* (n_cells * n_entries) the kernel adds to this array */
    int64_t n_entries;
    double *source;                    /* (n_cells * n_states) constant flow into each state
                                          [cm^-3 s^-1] from a linear expansion of a rate, or
                                          NULL for no linear expansion */
} NlteLineArgs;

/* Radiative rates of the lines with the Sobolev escape probability
   (Castor 1970):
       escape = (1 - exp(-tau)) / tau
       tau = tau_coefficient * t_expansion * max(n_lower - weight_ratio * n_upper, 0)
       excitation rate   = escape * (B_ul / weight_ratio) * J
       deexcitation rate = escape * (A + B_ul * J)
   The escape probability is 1 for t_expansion <= 0.  J is the mean intensity
   that arrives at the line: the value J_line[cell_J_row[c], line_J_column[l]],
   or zero for a column of -1.

   With lines.source, the kernel expands the escape probability to first
   order in the populations about `population`.  One solve of the rate
   equations is then one Newton step for the escape probabilities.  The
   expansion applies to a line with n_lower - weight_ratio * n_upper > 0 and
   with a net emission
       S = (A + B_ul J) w_lower n_upper - (B_ul / weight_ratio) J w_upper n_lower > 0
   where w is the occupation probability.  With
       d = (d escape / d tau) * S * tau_coefficient * t_expansion
   the line adds -d to its excitation entry and -d * weight_ratio to its
   deexcitation entry, and it moves the constant flow
   -d * (n_lower - weight_ratio * n_upper) from the upper state to the lower
   state. */
typedef struct {
    NlteLineArgs lines;
    const double  *line_A;               /* (n_lines) Einstein A coefficient */
    const double  *line_B_ul;            /* (n_lines) Einstein B coefficient of stimulated emission */
    const double  *line_weight_ratio;    /* (n_lines) g_lower / g_upper */
    const double  *line_tau_coefficient; /* (n_lines) cross section integral * c / nu */
    const double  *population;           /* (n_cells * n_states) populations for the escape
                                            probability [cm^-3] */
    const double  *J_line;               /* (n_J_rows * n_J_columns) mean intensity */
    const int32_t *line_J_column;        /* (n_lines) column of J_line, or -1 */
    const int64_t *cell_J_row;           /* (n_cells) row of J_line of each cell */
    int64_t n_J_columns;
    double t_expansion;
} NlteRadiativeLineArgs;

/* Rates of the collisions with thermal electrons for the lines.  line_kind
   gives the source of the effective collision strength of a line:
     - line_kind >= 0: that row of collision_strength (linear in log T, with
       the node and the weight of each cell)
     - line_kind -1 for a neutral atom and -2 for an ion: the formula of van
       Regemorter (1962)
     - line_kind -3: the formula of Axelrod (1980),
       axelrod_coefficient * g_lower * g_upper
   With subtract_all_pairs, the kernel subtracts the Axelrod value from each
   collision strength, because nlte_all_pairs_rates adds that value for each
   pair of levels.
       deexcitation rate = collision_rate_coefficient * strength * n_e / (g_upper * sqrt(T))
       excitation rate   = deexcitation rate * (g_upper / g_lower) * exp(-dE / kT) */
typedef struct {
    NlteLineArgs lines;
    const double  *line_energy;         /* (n_lines) transition energy, erg */
    const double  *line_lower_weight;   /* (n_lines) */
    const double  *line_upper_weight;   /* (n_lines) */
    const double  *line_regemorter_coefficient; /* (n_lines) (8 pi / sqrt 3) f_lu g_lower Ry / dE */
    const int32_t *line_kind;           /* (n_lines) */
    const double  *collision_strength;  /* (n_collision_rows * n_collision_T) */
    int64_t n_collision_T;
    const int32_t *cell_collision_node; /* (n_cells) upper node of log T of the cell */
    const double  *cell_collision_weight; /* (n_cells) weight of that node */
    const double  *kT;                  /* (n_cells) erg */
    const double  *sqrt_T;              /* (n_cells) */
    const double  *n_e;                 /* (n_cells) */
    const double  *gaunt_log_y;         /* (n_gaunt) log y of the van Regemorter P(y) table */
    const double  *gaunt_log_P_neutral; /* (n_gaunt) log P for neutral atoms */
    const double  *gaunt_log_P_ion;     /* (n_gaunt) log P for ions */
    int64_t n_gaunt;
    double gaunt_y_low, gaunt_y_high, sqrt3_over_2pi, euler_gamma;
    double gaunt_P_high_neutral, gaunt_P_high_ion;
    double collision_strength_floor, collision_rate_coefficient, axelrod_coefficient;
    int32_t subtract_all_pairs;
} NlteCollisionalLineArgs;

/* Collisions with thermal electrons between all pairs of levels of each
   stage, with the collision strength of Axelrod (1980).  With
   K = collision_rate_coefficient * axelrod_coefficient * n_e / sqrt(T), the
   state i gets
       K * g_i * w_i * exp(-(E_i - E_j) / kT)   from each state j below it
       K * g_i * w_i                            from each state j above it
   for each atom in the state j.  w is the occupation probability.  The states
   of a stage are in the sequence of their energy. */
typedef struct {
    const double  *occupation;              /* (n_cells * n_states) */
    int64_t n_cells, n_states;
    double *rate;                           /* (n_cells * n_entries) the kernel adds to this array */
    int64_t n_entries;
    const int64_t *state_block_start;       /* (n_states) first entry of the block of the stage
                                               of each state */
    const int32_t *state_stage_first_state; /* (n_states) first state of the stage of each state,
                                               or -1 for a stage without this term */
    const int32_t *state_stage_n_states;    /* (n_states) number of states of that stage */
    const double  *state_weight;            /* (n_states) statistical weight */
    const double  *state_energy;            /* (n_states) excitation energy, erg */
    const double  *kT;                      /* (n_cells) erg */
    const double  *rate_coefficient;        /* (n_cells) K */
} NlteAllPairsArgs;

/* Steady state of the rate equations for each (cell, element), with one LU
   factorization in 64-bit floats for each (cell, stage).

   An atom in an excited state of a stage leaves that stage only through the
   ground state of the stage or through the ground state of the next stage.
   The loss of a state is the sum of its column.  For the excited states of a
   stage, P[to, from] = rate / loss[from] is the probability of each
   transition, and the LU factorization of I - P gives:
     - the probability that an atom in each excited state arrives at the next
       ground state (ionization) before it arrives at its own ground state;
     - the effective ionization rate for each atom in the ground state: the
       direct rate plus the excitations times that probability;
     - the effective recombination rate for each atom in the next ground
       state: the direct rate plus the captures into excited states times the
       probability that the atom arrives at its own ground state first.
   The two effective rates are sums of positive terms.  The net flow between
   two adjacent stages is zero, so the ground states of an element follow
       n_ground(k + 1) / n_ground(k) = ionization_rate(k) / recombination_rate(k)
   One more solve with the factors gives the excited states.  The result does
   not depend on a start value.

   A stage is reduced to its ground state when the factorization finds a zero
   pivot, or when the two probabilities of an excited state do not sum to 1
   to closed_tolerance (the stage has states that cannot arrive at a ground
   state).  The solve of a (cell, element) fails when a reduced stage, or a
   stage on the far side of a reduced stage from the stage with the largest
   population, holds more than lost_fraction of the element.

   With `source` (constant flows that sum to zero in each stage), the
   populations x are the solution of rate * x + source = 0.  The populations
   are the sum of a particular solution, which is zero in the stage with the
   largest population, and a multiple of the solution without the source.  The
   multiple gives the number density of the element.

   The caller allocates all arrays.  `population` and
   `population_particular` must be zero at the call. */
typedef struct {
    const double  *rate;                /* (n_cells * n_entries) */
    const double  *source;              /* (n_cells * n_states), or NULL */
    const double  *n_element;           /* (n_cells * n_elements) number density of each
                                           element of the network */
    int64_t n_cells, n_entries, n_stages, n_elements, n_states;
    int64_t n_factor_entries;           /* factor entries of one cell */
    int64_t n_states_stage_max;         /* largest number of states of a stage */
    const int64_t *stage_block_start;   /* (n_stages) first entry of the block of each stage */
    const int64_t *stage_factor_start;  /* (n_stages) first of the (n - 1)^2 factor entries of
                                           each stage */
    const int32_t *stage_n_states;      /* (n_stages) */
    const int32_t *stage_first_state;   /* (n_stages) the ground state of each stage */
    const int32_t *stage_element_first_stage; /* (n_stages) first stage of the element of each
                                                 stage */
    const int32_t *stage_element_n_stages;    /* (n_stages) number of stages of that element */
    const int32_t *element_first_stage; /* (n_elements) */
    const int32_t *element_n_stages;    /* (n_elements) */
    const int32_t *element_first_state; /* (n_elements) */
    const int32_t *element_n_states;    /* (n_elements) */
    double closed_tolerance, lost_fraction;
    /* work arrays */
    double  *inverse_loss;              /* (n_cells * n_states) 1 / loss of the excited states */
    double  *factors;                   /* (n_cells * n_factor_entries) LU factors of I - P */
    int32_t *pivots;                    /* (n_cells * n_states) row exchanges */
    double  *ionization_rate;           /* (n_cells * n_stages) effective rate for each atom in
                                           the ground state */
    double  *recombination_rate;        /* (n_cells * n_stages) effective rate for each atom in
                                           the next ground state */
    int32_t *stage_is_reduced;          /* (n_cells * n_stages) */
    double  *stage_population;          /* (n_cells * n_stages) population of each stage before
                                           the normalization */
    double  *source_to_next_stage;      /* (n_cells * n_stages) part of the source that arrives
                                           at the next ground state first */
    double  *stage_population_particular; /* (n_cells * n_stages) stage sums of the particular
                                             solution */
    /* results */
    double  *population;                /* (n_cells * n_states) [cm^-3] */
    double  *population_particular;     /* (n_cells * n_states) work array */
    uint8_t *failed;                    /* (n_cells * n_elements) 1 for a solve that failed */
} NlteStageSolveArgs;

/* Degradation spectrum of the fast electrons in each cell using the solution
   of the Spencer-Fano equation in the integral form of Kozma and Fransson
   (1992, eq. 7).

   The degradation spectrum y(E) is the flux of the fast electrons for each
   unit of energy [cm^-2 s^-1 eV^-1], for a source of one electron in each
   cm^3 and each second.  In a steady state, the number of electrons that go
   from an energy above E to an energy below E is equal to the number of
   electrons that start above E.  The electrons start in the source, or as
   the secondary electron of an ionization.  They go below E through three
   processes:
     - Coulomb collisions with the thermal electrons, a continuous loss:
       y(E) * loss_function(E).
     - Ionization.  A primary electron of the energy E' loses the ionization
       potential and the energy of the secondary electron.  The secondary
       electron is the one with less energy, so its energy is a maximum of
       (E' - potential) / 2.  secondary_cdf gives the probability that it is
       less than share * (E' - potential) / 2.
     - Excitation of a line.  An electron with an energy in the window from
       E to E + E_line loses E_line and goes below E.  The lines are in bins
       of their energy, and each bin is one line with the energy bin_energy
       and the cross section bin_sigma (the sum of n_lower * sigma of its
       lines).

   On the ascending grid `energy`, the equation for the point k has y of the
   point k and of the points above k only.  The kernel thus goes down from
   the top of the grid:
       y_k = (source_above_k + net_ionization - excitation_above)
             / (loss_function_k + excitation_here + ionization_here)
   A negative value becomes zero.  The terms are:
     - net_ionization: the sum of y_m * trapezoid_weight_m * n_ion
       * ionization_sigma(E_m) * (P_secondary - P_primary) for the points
       m > k and the ions.  P_secondary is the probability that the secondary
       electron starts above E_k, and P_primary is the probability that the
       primary electron goes below E_k.
     - ionization_here: the term of the point k in the same integral.  A
       primary electron at E_k always goes below E_k, so the term is
       n_ion * ionization_sigma(E_k) * segment_width_k / 2.
     - excitation_above and excitation_here: the integral of y * bin_sigma
       across the window of each bin.  bin_cumulative[k] is the integral of
       y * bin_sigma from E_k to the top of the grid (trapezoid rule).  The
       integral at an energy in a segment s is
       bin_cumulative[s + 1] * (1 - weight) + bin_cumulative[s] * weight.
       The top of the window is at (window_top_segment, window_top_weight).
       For a bin with bin_energy > E_k, the window starts at bin_energy, at
       (window_bottom_segment, window_bottom_weight).  For the other bins,
       the window starts at E_k, and its part in the segment k is
       first_segment_weight * y_k * bin_sigma_k
       + first_segment_weight_above * y_(k + 1) * bin_sigma_(k + 1).
       The term with y_k is excitation_here.

   The ionization term (n_ion excluded) is the same for all cells.  The
   kernel computes it for n_points_per_launch grid points at one time into
   ionization_kernel, and then each cell goes through these points.

   The caller allocates all arrays.  degradation_spectrum and bin_cumulative
   must be zero at the call. */
typedef struct {
    const double *energy;               /* (n_energy) grid of the electron energy [eV],
                                           ascending */
    const double *segment_width;        /* (n_energy - 1) energy[k + 1] - energy[k] */
    const double *trapezoid_weight;     /* (n_energy) weights of the trapezoid rule on the grid */
    const double *source_above;         /* (n_energy) number of source electrons above each
                                           point */
    const double *loss_function;        /* (n_cells * n_energy) [eV cm^-1] */
    int64_t n_cells, n_energy;
    int64_t n_ions, n_share;
    const double *ionization_potential; /* (n_ions) [eV] */
    const double *energy_available;     /* (n_ions * n_energy) energy - potential, with a small
                                           positive lower limit */
    const double *ionization_sigma;     /* (n_ions * n_energy) [cm^2] */
    const double *secondary_cdf;        /* (n_ions * n_energy * n_share) */
    const double *share_plus_one;       /* (n_share) 1 + share, with share[0] = 0 */
    const double *log10_share;          /* (n_share - 1) log10(share) from share[1] */
    const double *n_ion;                /* (n_cells * n_ions) number density of each ion
                                           [cm^-3] */
    int64_t n_bins;
    const double *bin_energy;           /* (n_bins) energy of the lines of each bin [eV] */
    const double *bin_sigma;            /* (n_cells * n_bins * n_energy) [cm^-1] */
    const int64_t *window_top_segment;     /* (n_bins * (n_energy - 1)) */
    const double  *window_top_weight;      /* (n_bins * (n_energy - 1)) */
    const int64_t *window_bottom_segment;  /* (n_bins * (n_energy - 1)) */
    const double  *window_bottom_weight;   /* (n_bins * (n_energy - 1)) */
    const double  *first_segment_weight;       /* (n_bins * (n_energy - 1)) */
    const double  *first_segment_weight_above; /* (n_bins * (n_energy - 1)) */
    int64_t n_points_per_launch;
    double *ionization_kernel;          /* (n_points_per_launch * n_ions * n_energy) work
                                           array */
    double *degradation_spectrum;       /* (n_cells * n_energy) result */
    double *bin_cumulative;             /* (n_cells * n_bins * n_energy) result */
} NlteSpencerFanoArgs;

int nlte_radiative_line_rates(const NlteRadiativeLineArgs *arguments, void *stream);
int nlte_collisional_line_rates(const NlteCollisionalLineArgs *arguments, void *stream);
int nlte_all_pairs_rates(const NlteAllPairsArgs *arguments, void *stream);
int nlte_stage_solve(const NlteStageSolveArgs *arguments, void *stream);
int nlte_spencer_fano(const NlteSpencerFanoArgs *arguments, void *stream);

#ifdef __cplusplus
}
#endif
