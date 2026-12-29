#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Sobolev bound-bound opacity in the expansion opacity form of Eastman and
   Pinto (1993).  The Sobolev optical depth of a line is
       tau = (n_lower - n_upper g_lower / g_upper) * cross_section * c * t / nu
   with the number densities of the two levels from level_population, so the
   opacity is correct for LTE populations and for NLTE populations.  A line
   with an inverted population has tau = 0.
   The lines are in the sequence of their rest frequency, so
   bin_line_start[b] .. bin_line_start[b + 1] are the lines of the frequency
   bin b, and each (cell, bin) pair is one sum.  With epsilon_mode 2, a first
   pass fills deexcitation_probability for each (cell, upper level) from the
   lines of each upper level.  The function writes alpha_abs and alpha_scat
   (n_cells * n_bins). */
typedef struct {
    /* lines, in the sequence of their rest frequency */
    const double  *line_nu;             /* (n_lines) rest frequency */
    const double  *line_cross_section;  /* (n_lines) frequency integral of the cross section */
    const int16_t *line_element;        /* (n_lines) position of the element in n_element */
    const int16_t *line_stage;          /* (n_lines) ion stage */
    const int32_t *line_lower_level;    /* (n_lines) lower level in level_population */
    const double  *line_lower_weight;   /* (n_lines) statistical weight of the lower level */
    const int64_t *bin_line_start;      /* (n_bins + 1) */
    int64_t n_lines;
    /* lines in groups of their upper level, for epsilon_mode 2 */
    const int32_t *line_upper;          /* (n_lines) upper level of each line, counted over the
                                           upper levels that have lines */
    const int64_t *upper_line_start;    /* (n_upper + 1) */
    const int32_t *upper_lines;         /* (n_lines) line indices in groups of their upper level */
    int64_t n_upper;
    const double  *line_A;              /* (n_lines) Einstein A coefficient */
    const double  *upper_weight;        /* (n_upper) statistical weight of each upper level */
    const int32_t *upper_level;         /* (n_upper) each upper level in level_population */
    const int32_t *line_collision_row;  /* (n_lines) row of collision_strength, -1 for the
                                           van Regemorter formula */
    const double  *collision_strength;  /* (n_collision_rows * n_collision_T) */
    const double  *collision_log10_T;   /* (n_collision_T) */
    int64_t n_collision_T;
    const double  *gaunt_log_y;         /* (n_gaunt) log y of the van Regemorter P(y) table */
    const double  *gaunt_log_P_neutral; /* (n_gaunt) log P for neutral atoms */
    const double  *gaunt_log_P_ion;     /* (n_gaunt) log P for ions */
    int64_t n_gaunt;
    double gaunt_y_low, gaunt_y_high, bethe_coefficient, collision_strength_floor;
    double sqrt3_over_2pi, euler_gamma, gaunt_P_high_neutral, gaunt_P_high_ion;
    double collision_rate_coefficient;  /* C_ul = coefficient * Omega * n_e / (g_u sqrt(T)) */
    double oscillator_per_cross_section; /* m_e c / (pi e^2) */
    double Ry;
    /* cell state */
    const double *n_element;            /* (n_cells * n_elements) */
    const double *ion_fraction;         /* (n_cells * n_elements * n_stages) */
    const double *level_population;     /* (n_cells * n_levels) */
    const double *T_gas;                /* (n_cells) */
    const double *n_e;                  /* (n_cells) */
    const double *dnu;                  /* (n_bins) */
    int64_t n_cells, n_elements, n_stages, n_levels, n_bins;
    double h_planck, kB, c_light, t_expansion;
    int32_t epsilon_mode;               /* source of epsilon:
                                           - 0: all absorption
                                           - 1: constant epsilon
                                           - 2: epsilon from the collision rates */
    double epsilon_constant;
    double *deexcitation_probability;   /* (n_cells * n_upper) for epsilon_mode 2, else NULL */
    double *alpha_abs;                  /* (n_cells * n_bins) */
    double *alpha_scat;                 /* (n_cells * n_bins) */
} OpacitySobolevArgs;

int opacity_sobolev(const OpacitySobolevArgs *arguments, void *stream);

#ifdef __cplusplus
}
#endif
