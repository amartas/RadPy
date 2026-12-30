#pragma once
#include <stdint.h>
#include "radpy_packets.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Mesh classes that the kernel can track packets on (geometry). */
enum {
    /* - geometry_values_0: inner radius of each cell
       - geometry_values_1: outer radius of each cell
       - geometry_values_2: shell borders
       - geometry_size_0: number of cells */
    IMC_GEOMETRY_SPHERICAL_1D = 0,
    /* - geometry_values_0: shell borders
       - geometry_values_1: -cos(polar angle) of the cone borders
       - geometry_size_0: number of shells
       - geometry_size_1: number of cones */
    IMC_GEOMETRY_SPHERICAL_2D = 1,
    /* - geometry_values_0: shell borders
       - geometry_values_1: -cos(polar angle) of the cone borders
       - geometry_values_2: (cosine, sine) of the azimuth of each half-plane border
       - geometry_size_0: number of shells
       - geometry_size_1: number of cones
       - geometry_size_2: number of azimuth cells */
    IMC_GEOMETRY_SPHERICAL_3D = 2,
    /* The faces of all cells are in one list, in the sequence of the cells.  The two
       arrays of integers are 64-bit floats, which hold these integers exactly.
       - geometry_values_0: (n_faces, 4) plane of each face.  The first three numbers are
         a normal that points out of the cell, and the last number is the dot product of
         the normal with a point of the plane
       - geometry_values_1: (n_cells + 1) first face of each cell
       - geometry_values_2: (n_faces) cell behind each face, or -1 - (number of the border
         face) for a wall of the box
       - geometry_size_0: number of cells
       - geometry_size_1: number of faces */
    IMC_GEOMETRY_VORONOI_3D = 3
};

/* Index and weight sums for the random selection of one item of a segment, with a
   probability in proportion to the weight of the item.  The kernel computes the weight
   of an item from the cell state when it needs the weight.  The items of each segment
   are in blocks of 32 or fewer, and the blocks of each segment are in super-blocks of 32
   or fewer.  A block or a super-block has items of one segment only.  block_weight and
   super_weight are the sums of the item weights for each cell.

   Scattering selection: the segments are the frequency bins, and the items are the lines.
   Emission selection: the segments are the upper levels, and the items are the branches
   (the lines in groups of their upper level). */
typedef struct {
    const int64_t *segment_start; /* (n_segments + 1) first super-block of each segment */
    const int64_t *super_start;   /* (n_super + 1) first block of each super-block */
    const int64_t *block_start;   /* (n_blocks + 1) first item of each block */
    float *super_weight;          /* (n_cells * n_super) */
    float *block_weight;          /* (n_cells * n_blocks) */
    int64_t n_super, n_blocks;
} ImcLineSelection;

/* Kinds of a line selection (the kind argument of imc_line_selection_weights). */
enum {
    IMC_LINE_SCATTERING = 0, /* weight (1 - exp(-tau)) * nu * (1 - epsilon) of a line that
                                is not a resonance, and zero for a resonance */
    IMC_LINE_EMISSION = 1    /* weight A * nu * escape probability of a branch */
};

/* The tables that the kernel reads and the tallies that it adds to. */
typedef struct {
    double *J_nu_tally;        /* (n_cells * n_bins) sum of E * path * Doppler^2, may be NULL */
    double *E_absorbed_tally;  /* (n_cells) energy that the gas absorbed, may be NULL */
    double *E_gamma_tally;     /* (n_cells) energy that gamma-ray packets deposited, may be NULL */
    double *E_border_tally;    /* (TRANSPORT_N_FACES) energy that each border face absorbed */
    double *J_blue_tally;      /* (n_resonances) sum of E * Doppler^2 / |d nu_cmf / ds| of the
                                  packets that arrive at each resonance, may be NULL */
    const double *alpha_abs;          /* (n_cells * n_bins) absorption coefficient */
    const double *alpha_scat;         /* (n_cells * n_bins) scattering coefficient */
    const double *emission_cumulative; /* (n_cells * n_bins) cumulative sum of emissivity * dnu */
    const double *emission_total;     /* (n_cells) last column of emission_cumulative */
    const double *fleck_factor;       /* (n_cells) */
    const double *gamma_compton;      /* (n_cells) Compton coefficient in the Thomson limit */
    const double *gamma_photoelectric; /* (n_cells) photoelectric coefficient at 1 MeV */
    const double *nu_edges;           /* (n_bins + 1) */
    const double *geometry_values_0;  /* geometry arrays, see the geometry values */
    const double *geometry_values_1;
    const double *geometry_values_2;
    const double *kn_cos_table;       /* (n_kn_x * n_kn_u) inverse distribution of the
                                         Klein-Nishina scattering cosine */
    const double *kn_log_x;           /* (n_kn_x) ln(E / m_e c^2) of the table rows */
    /* Line resonances (line_resonance = 1).  The resonances of a cell are its lines with a
       Sobolev optical depth of the limit or more, in the sequence of their rest frequency.
       alpha_abs and alpha_scat then do not include these lines */
    const int64_t *resonance_row_start; /* (n_cells + 1) first resonance of each cell */
    const double  *resonance_nu;        /* (n_resonances) rest frequency */
    const float   *resonance_chi;       /* (n_resonances) optical depth * nu / (c t) */
    const float   *resonance_epsilon;   /* (n_resonances) fraction of an interaction that
                                           is absorption */
    const int32_t *resonance_line;      /* (n_resonances) index of the line */
    /* Downbranching (line_downbranching = 1).  The lines are in the sequence of their rest
       frequency */
    const double  *line_nu;             /* (n_lines) rest frequency */
    const float   *line_nu_f32;         /* (n_lines) rest frequency in 32 bits */
    const float   *line_kappa;          /* (n_lines) frequency integral of the cross
                                           section, divided by the rest frequency */
    const int32_t *line_lower_level;    /* (n_lines) lower level in level_density */
    const int32_t *line_upper_level;    /* (n_lines) upper level in level_density */
    const float   *line_weight_ratio;   /* (n_lines) statistical weight of the lower level
                                           divided by that of the upper level */
    const int32_t *line_upper;          /* (n_lines) upper level, counted over the upper
                                           levels that have lines */
    /* The branches: the lines in groups of their upper level */
    const int32_t *branch_line;         /* (n_lines) index of the line of each branch */
    const int32_t *branch_lower_level;  /* (n_lines) */
    const int32_t *branch_upper_level;  /* (n_lines) */
    const float   *branch_weight_ratio; /* (n_lines) */
    const float   *branch_kappa;        /* (n_lines) */
    const float   *branch_A_nu;         /* (n_lines) Einstein A coefficient * nu */
    /* Cell state for the Sobolev optical depth of a line */
    const float   *level_density;       /* (n_cells * n_levels) number density of each level */
    const float   *line_scatter_fraction; /* (n_cells * n_upper) 1 - epsilon of the lines of
                                             each upper level */
    /* Interface to a region of the mesh that a diffusion method moves
       (diffusion_interface = 1).  A pair is one cell and one comoving frequency bin.  The
       opacity of the region is the opacity of the mesh with all lines: with line
       resonances, alpha_abs and alpha_scat do not include the resonances */
    const int8_t  *diffusion_region;    /* (n_cells * n_bins) 1 for a pair of the region */
    const double  *alpha_abs_region;    /* (n_cells * n_bins) absorption coefficient */
    const double  *alpha_scat_region;   /* (n_cells * n_bins) scattering coefficient */
    ImcLineSelection scatter_selection;  /* the line that scatters a packet in a bin */
    ImcLineSelection emission_selection; /* the branch that emits a packet from an upper
                                            level */
    int64_t n_cells, n_bins, n_kn_x, n_kn_u;
    int64_t geometry_size_0, geometry_size_1, geometry_size_2;
    int64_t n_levels, n_upper;
    int32_t border_condition[TRANSPORT_N_FACES]; /* condition of each face that has no
                                                    neighbor cell (TRANSPORT_BORDER_*) */
    int32_t geometry;
    int32_t homologous;               /* 1: the frame transforms use the homologous velocity.
                                         0: they use zero velocity */
    int32_t r_0_is_zero;
    int32_t has_gamma;                /* 1 when a packet can be a gamma-ray packet */
    int32_t line_resonance;           /* 1: the kernel uses the resonance tables */
    int32_t line_downbranching;       /* 1: a packet that scatters on a line can leave in a
                                         different line of the same upper level */
    int32_t diffusion_interface;      /* 1: the kernel uses the interface to the diffusion
                                         region.  The packets then need the field
                                         diffusion_pending */
    double c_light;
    double t_expansion;               /* time since the start of the homologous expansion */
    double r_0;                       /* radius about which the flow expands */
    double nu_to_MeV;                 /* photon energy in MeV for a frequency of 1 Hz */
    double m_e_MeV;                   /* electron rest energy in MeV */
    double t_eps;                     /* a packet with less time than this is at the step end */
    double diffusion_tau_gate;        /* a pair of the region takes a packet from the kernel
                                         when its optical depth, (alpha_abs + alpha_scat) *
                                         cell width, is this value or more */
    double extrapolation_distance;    /* extrapolation distance of the diffusion boundary
                                         condition, in mean free paths */
} ImcTables;

/* The packets of one transport device. */
typedef struct {
    const ImcTables *tables;
    const TransportPackets *packets;
    const TransportScratch *scratch;
    int64_t n_packets;
    int64_t random_seed;
    void *stream;
} ImcPool;

typedef struct {
    int64_t n_substeps;
    int64_t n_active;  /* packets that still had time when the loop stopped */
    int32_t has_gamma;
} ImcPoolResult;

/* One substep of the first n_packets packets.  supplied_random (NULL, or a device
   pointer to n_streams * n_packets doubles with the index k * n_packets + i for the
   stream k of the packet i) replaces the Philox random numbers.  n_streams is 9, or 11
   with line_downbranching.  With diffusion_interface, three streams for the interface are
   before these streams, and n_streams is 12 or 14. */
int imc_substep(const ImcTables *tables, const TransportPackets *packets, int64_t n_packets,
                int64_t random_seed, int64_t substep_index,
                const double *supplied_random, void *stream);

/* Stable partition of the first n_active packets into the live packets and
   then the others.  A live packet is in the mesh, has time in the step, and has no
   diffusion_pending mark.  Returns the number of live packets. */
int64_t imc_compact(const TransportPackets *packets, const TransportScratch *scratch,
                    int64_t n_active, double t_eps, void *stream);

/* Moves the packets of each pool through the time step dt that starts at
   t_start.  Each pool has its own host thread and its own stream, so the
   devices work at the same time.  The function writes the observer time of
   each packet that escaped.  With stop_count more than zero, the loop of a pool
   stops when that number of packets or fewer are live at a compaction.  Returns 0
   and fills one result for each pool. */
int imc_propagate(int64_t n_pools, const ImcPool *pools, ImcPoolResult *results,
                  double dt, double t_start, int64_t max_substeps,
                  int64_t compact_every, int64_t stop_count);

/* Inputs and outputs of the functions that make the line tables of a transport step.
   The Sobolev optical depth of a line is
       tau = (n_lower - n_upper * g_lower / g_upper) * line_kappa * c * t
   in 32 bits, which is the arithmetic of the kernel.  The number densities of the two
   levels come from level_density.  A line is a resonance when its optical depth is
   resonance_tau_min or more. */
typedef struct {
    const double  *line_nu;             /* (n_lines) rest frequency, in increasing sequence */
    const float   *line_nu_f32;         /* (n_lines) */
    const float   *line_kappa;          /* (n_lines) */
    const int32_t *line_lower_level;    /* (n_lines) */
    const int32_t *line_upper_level;    /* (n_lines) */
    const float   *line_weight_ratio;   /* (n_lines) */
    const int32_t *line_upper;          /* (n_lines) */
    const int64_t *bin_line_start;      /* (n_bins + 1) first line of each frequency bin */
    const int32_t *branch_lower_level;  /* (n_lines) */
    const int32_t *branch_upper_level;  /* (n_lines) */
    const float   *branch_weight_ratio; /* (n_lines) */
    const float   *branch_kappa;        /* (n_lines) */
    const float   *branch_A_nu;         /* (n_lines) */
    const float   *level_density;       /* (n_cells * n_levels) */
    const float   *line_scatter_fraction; /* (n_cells * n_upper) */
    const double  *line_epsilon;        /* (n_cells * n_upper) */
    const double  *nu_edges;            /* (n_bins + 1) */
    const double  *alpha_abs;           /* (n_cells * n_bins) absorption coefficient with
                                           all lines */
    const double  *alpha_scat;          /* (n_cells * n_bins) scattering coefficient with
                                           all lines */
    const double  *alpha_abs_line;      /* (n_cells * n_bins) part of alpha_abs from the lines */
    const double  *alpha_scat_line;     /* (n_cells * n_bins) part of alpha_scat from the
                                           lines */
    int64_t n_cells, n_bins, n_lines, n_levels, n_upper;
    double c_light, t_expansion;
    double resonance_tau_min;           /* infinity for no resonances */
    double  *alpha_abs_transport;       /* (n_cells * n_bins) output: absorption coefficient
                                           without the resonances */
    double  *alpha_scat_transport;      /* (n_cells * n_bins) output: scattering coefficient
                                           without the resonances */
    int64_t *resonance_count;           /* (n_cells * n_bins) output: number of resonances */
} ImcLineArgs;

/* The resonance table that imc_line_resonances fills. */
typedef struct {
    const int64_t *bin_resonance_start; /* (n_cells * n_bins) first resonance of each
                                           (cell, bin) pair: the sum of resonance_count of
                                           the pairs before it */
    double  *nu;                        /* (n_resonances) */
    float   *chi;                       /* (n_resonances) */
    float   *epsilon;                   /* (n_resonances) */
    int32_t *line;                      /* (n_resonances) */
} ImcLineResonances;

/* Opacity for the transport and the number of resonances of each (cell, bin) pair.  The
   lines that are not resonances stay in the opacity of their bin in the expansion opacity
   form of Eastman and Pinto (1993):
       alpha_transport = (alpha - alpha_line) + sum of (1 - exp(-tau)) nu / (c t dnu)
   with the sum across the lines of the bin that are not resonances. */
int imc_line_transport_opacity(const ImcLineArgs *arguments, void *stream);

/* Fills the resonance table.  The resonances of a cell are in the sequence of their
   rest frequency. */
int imc_line_resonances(const ImcLineArgs *arguments, const ImcLineResonances *resonances,
                        void *stream);

/* Fills block_weight and super_weight of a line selection of the kind
   IMC_LINE_SCATTERING or IMC_LINE_EMISSION. */
int imc_line_selection_weights(const ImcLineArgs *arguments,
                               const ImcLineSelection *selection, int32_t kind,
                               void *stream);

#ifdef __cplusplus
}
#endif
