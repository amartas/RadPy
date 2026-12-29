#pragma once
#include <stdint.h>
#include "radpy_packets.h"

/* Discrete Diffusion Monte Carlo.  A packet in the diffusion region has a
   cell, a frequency in the comoving frame, and an energy in the comoving
   frame.  The packet fields nu and E hold the comoving values between the
   entry transform and the exit transforms. */

#ifdef __cplusplus
extern "C" {
#endif

/* Mesh classes that the kernel has transforms for (geometry). */
enum {
    /* - geometry_values_0: inner radius of each cell
       - geometry_values_1: outer radius of each cell
       - n_faces: 2 (face 0 is the inner sphere, face 1 is the outer sphere) */
    DDMC_GEOMETRY_SPHERICAL_1D = 0
};

/* How a packet left the diffusion pass (exit_kind). */
enum {
    DDMC_EXIT_NONE = 0,     /* the packet is in the pass, or it is at the end of its time */
    DDMC_EXIT_FACE = 1,     /* a leak across a face into a pair that is not in the region */
    DDMC_EXIT_DOPPLER = 2,  /* a Doppler shift into a pair that is not in the region */
    DDMC_EXIT_SCATTER = 3,  /* an effective scattering into a pair that is not in the
                               region */
    DDMC_EXIT_STRAY = 4,    /* the kernel found the packet in a pair that is not in the
                               region */
    DDMC_EXIT_ESCAPE = 5,   /* a leak across an open border of the mesh */
    DDMC_EXIT_ABSORBED = 6  /* a leak across a border that absorbs */
};
#define DDMC_N_EXIT_KINDS 7

/* Number of random number streams of one packet in one substep, and in the exit
   transforms. */
#define DDMC_N_SUBSTEP_STREAMS 7
#define DDMC_N_EXIT_STREAMS 7

/* The tables that the kernel reads and the tallies that it adds to.  A rate is an
   opacity [cm^-1].  The row of the (cell, bin) pair in `rates` has n_faces + 4 values:
       leak across each face, Doppler shift, effective scattering, absorption,
       absorption that heats the gas
   A packet in the lump of its cell uses the values of the lump, which are the same in
   each pair of the lump. */
typedef struct {
    double *J_nu_tally;        /* (n_cells * n_bins) sum of E * path of the packets that are
                                  not in a lump */
    double *J_lump_tally;      /* (n_cells) sum of E * path of the packets in the lump of each
                                  cell.  The caller divides it between the bins of the lump */
    double *E_absorbed_tally;  /* (n_cells) energy that the gas absorbed */
    double *E_path_absorbed_tally; /* (n_cells) sum of E * path * absorption, may be NULL */
    double *E_border_tally;    /* (TRANSPORT_N_FACES) energy that each border face absorbed */
    const float   *rates;      /* (n_cells * n_bins * (n_faces + 4)) */
    const int8_t  *in_region;  /* (n_cells * n_bins) 1 for a pair of the diffusion region */
    const int8_t  *in_lump;    /* (n_cells * n_bins) 1 for a pair in the lump of its cell */
    const int32_t *neighbor;   /* (n_cells * n_faces) cell behind each face, -1 for none */
    const int32_t *border_condition; /* (n_cells * n_faces) TRANSPORT_BORDER_* of a face that
                                        has no neighbor cell */
    /* Cumulative distributions across the bins of a row.  The last value of a row is
       the total of the row */
    const double *lump_leak_cumulative;    /* (n_cells * n_faces * n_bins) bin of a lump
                                              packet that leaks across a face */
    const double *lump_doppler_cumulative; /* (n_cells * n_bins) bin whose lower edge a lump
                                              packet crosses in a Doppler shift */
    const double *lump_scatter_cumulative; /* (n_cells * n_bins) bin of a lump packet after
                                              an effective scattering: the bins that are not
                                              in the lump */
    const double *emission_cumulative;     /* (n_cells * n_bins) cumulative sum of
                                              emissivity * dnu */
    const double *nu_edges;                /* (n_bins + 1) */
    const float  *expansion_rate;          /* (n_cells) (1 / 3) div v, the rate at which
                                              the comoving energy of the radiation in a
                                              cell decreases */
    const double *geometry_values_0;       /* geometry arrays, see the geometry values */
    const double *geometry_values_1;
    int64_t n_cells, n_bins;
    int32_t n_faces;
    int32_t geometry;
    int32_t homologous;       /* 1: the frame transforms use the homologous velocity.
                                 0: they use zero velocity */
    int32_t r_0_is_zero;
    int32_t census_moves;     /* 1: the census moves each packet with the flow through the
                                 time step */
    double c_light;
    double t_expansion;       /* time since the start of the homologous expansion, at the
                                 start of the time step */
    double r_0;               /* radius about which the flow expands */
    double t_eps;             /* a packet with less time than this is at the step end */
} DdmcTables;

/* Work arrays of a pass with one row for each packet.  They are not packet fields. */
typedef struct {
    int8_t *exit_kind; /* (N) DDMC_EXIT_* */
    int8_t *exit_face; /* (N) face number of the cell that the packet left through, for
                          DDMC_EXIT_FACE and DDMC_EXIT_ESCAPE */
} DdmcExits;

/* The packets of one transport device. */
typedef struct {
    const DdmcTables *tables;
    const TransportPackets *packets;
    const DdmcExits *exits;
    const TransportScratch *scratch;
    int64_t n_packets;
    int64_t random_seed;
    void *stream;
} DdmcPool;

typedef struct {
    int64_t n_substeps;
    int64_t n_active;         /* packets that still had time when the loop stopped */
    int32_t stopped_at_limit; /* 1: the loop stopped at max_substeps */
    int32_t drained;          /* 1: the loop stopped at drain_stop_count */
} DdmcPoolResult;

/* Entry of the first n_packets packets into the diffusion region: the frequency and the
   energy go to the comoving frame with the flow velocity at the packet position.  The
   function sets resonance_line to -1. */
int ddmc_entry(const DdmcTables *tables, const TransportPackets *packets, int64_t n_packets,
               void *stream);

/* One substep of the first n_packets packets.  supplied_random (NULL, or a device pointer
   to 7 * n_packets doubles with the index k * n_packets + i for the stream k of the
   packet i) replaces the Philox random numbers.  The streams are:
       0: time to the next event
       1: kind of the event
       2: bin of a lump packet after an effective scattering
       3: bin of a different packet after an effective scattering
       4: bin edge of a lump packet in a Doppler shift
       5: frequency in the new bin
       6: bin of a lump packet that leaks across a face */
int ddmc_substep(const DdmcTables *tables, const TransportPackets *packets,
                 const DdmcExits *exits, int64_t n_packets, int64_t random_seed,
                 int64_t substep_index, const double *supplied_random, void *stream);

/* The transforms of the first n_packets packets at the end of a pass.  Each packet gets a
   position, a direction, and the frequency and the energy in the lab frame:
   - DDMC_EXIT_FACE: a position on the face in the destination cell, and a direction from
     the cosine law about the face normal in the comoving frame.
   - DDMC_EXIT_DOPPLER, DDMC_EXIT_SCATTER, and DDMC_EXIT_STRAY: a random position in the
     cell and an isotropic direction in the comoving frame.
   - DDMC_EXIT_ESCAPE: a position on the border and a direction out of the mesh.  The
     packet gets the cell -2 and its observer time.
   - DDMC_EXIT_NONE (the census): a random position in the cell and an isotropic
     direction in the comoving frame.  With census_moves, the position then moves with
     the flow through dt.
   Each exit other than the census also gets a frequency in the bin of the packet and a
   new optical depth to the next interaction.  supplied_random (NULL, or 7 * n_packets
   doubles) has these streams:
       0, 1, 2: position (the radius and the two angles of a spherical mesh)
       3, 4:    direction (the cosine and the azimuth about the normal)
       5:       frequency in the bin
       6:       optical depth */
int ddmc_exit(const DdmcTables *tables, const TransportPackets *packets, const DdmcExits *exits,
              int64_t n_packets, double dt, double t_start, int64_t random_seed,
              const double *supplied_random, void *stream);

/* Stable partition of the first n_active packets into the live packets and then the
   others, with the work arrays.  A live packet is in the mesh, has time in the step, and
   has no exit kind.  Returns the number of live packets. */
int64_t ddmc_compact(const TransportPackets *packets, const DdmcExits *exits,
                     const TransportScratch *scratch, int64_t n_active, double t_eps,
                     void *stream);

/* One diffusion pass of the packets of each pool through the time step dt that
   starts at t_start.  Each pool has its own host thread and its own stream.
   The substep loop of a pool stops when no packet is live, at max_substeps, or
   when drain_stop_count packets or fewer are live at a compaction.  The
   packets that are then live go to the census.  Returns 0 and fills one result
   for each pool. */
int ddmc_propagate(int64_t n_pools, const DdmcPool *pools, DdmcPoolResult *results, double dt,
                   double t_start, int64_t max_substeps, int64_t compact_every,
                   int64_t drain_stop_count);

/* The coefficient of the diffusion boundary condition (diffusion_boundary.hpp) for n
   sets of values in host memory. */
int diffusion_densmore_coefficient(int64_t n_values, const double *width,
                                   const double *alpha_abs, const double *alpha_scat,
                                   const double *fleck_factor, double extrapolation_distance,
                                   double *coefficient);

#ifdef __cplusplus
}
#endif
