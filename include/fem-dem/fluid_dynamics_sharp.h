// SPDX-FileCopyrightText: Copyright (c) 2020-2026 The Lethe Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later

#ifndef lethe_gls_sharp_h
#define lethe_gls_sharp_h

#include <core/ib_particle.h>
#include <core/shape.h>
#include <core/vector.h>

#include <solvers/fluid_dynamics_matrix_based.h>
#include <solvers/postprocessors.h>

#include <dem/data_containers.h>
#include <fem-dem/cfd_dem_simulation_parameters.h>
#include <fem-dem/ib_particles_dem.h>
#include <fem-dem/sharp_ib_periodic_boundaries.h>
#include <fem-dem/sharp_ib_sign_hysteresis.h>
#include <fem-dem/sharp_ib_stencil_search.h>

#include <deal.II/base/numbers.h>
#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/types.h>
#include <deal.II/grid/cell_id.h>

#include <deal.II/particles/particle_handler.h>

#include <boost/signals2/connection.hpp>

#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
// SHARP-TEMPORARY-DEBUG-TOP
#include <array>
// SHARP-TEMPORARY-DEBUG-BOTTOM
#include <vector>

using namespace dealii;

/**
 * A solver class for the Navier-Stokes equation using GLS stabilization and
 * Sharp-Edge immersed boundaries
 *
 * @tparam dim An integer that denotes the dimension of the space in which
 * the flow is solved
 *
 * @ingroup solvers
 */

template <int dim>
class FluidDynamicsSharp : public FluidDynamicsMatrixBased<dim>
{
public:
  FluidDynamicsSharp(CFDDEMSimulationParameters<dim> &nsparam);

  ~FluidDynamicsSharp();

  void
  solve() override;

  /**
   * @brief Call for the assembly of the matrix.
   */
  void
  assemble_system_matrix() override
  {
    assemble_matrix_and_rhs();
  }

  /**
   * @brief Call for the assembly of the right-hand side.
   */
  void
  assemble_system_rhs() override
  {
    assemble_rhs();
    sharp_edge();
    pin_pressure_pockets();
  }

protected:
  /**
   * @brief Override to extend the sparsity pattern for periodic IB coupling.
   *
   * Condensed sparsity retains constrained diagonals but omits slave-to-master
   * off-diagonals. Add those entries for the constraint rows written by
   * sharp_edge(), without retaining all constrained element couplings.
   */
  void
  setup_dofs_fd() override;

private:
  struct ParticlePeriodicFrame;
  struct CutCellInfo;
  struct OverconstrainedFluidCellInfo;
  struct InsideCellInfo;
  struct PeriodicFrameDofCacheKey;

  /**
   * @brief Assemble the local matrix for a given cell.
   *
   * This function is used by the WorkStream class to assemble
   * the system matrix. It is a thread safe function.
   *
   * @param cell The cell for which the local matrix is assembled.
   *
   * @param scratch_data The scratch data which is used to store
   * the calculated finite element information at the gauss point.
   * See the documentation for NavierStokesScratchData for more
   * information
   *
   * @param copy_data The copy data which is used to store
   * the results of the assembly over a cell
   * This function is modified compared to the GLS function to take into account
   * the cells that are cut or inside a particle
   */
  void
  assemble_local_system_matrix(
    const typename DoFHandler<dim>::active_cell_iterator &cell,
    NavierStokesScratchData<dim>                         &scratch_data,
    StabilizedMethodsTensorCopyData<dim>                 &copy_data) override;

  /**
   * @brief Assemble the local rhs for a given cell.
   *
   * @param cell The cell for which the local matrix is assembled.
   *
   * @param scratch_data The scratch data which is used to store
   * the calculated finite element information at the gauss point.
   * See the documentation for NavierStokesScratchData for more
   * information
   *
   * @param copy_data The copy data which is used to store
   * the results of the assembly over a cell
   */
  void
  assemble_local_system_rhs(
    const typename DoFHandler<dim>::active_cell_iterator &cell,
    NavierStokesScratchData<dim>                         &scratch_data,
    StabilizedMethodsTensorCopyData<dim>                 &copy_data) override;

  /**
   * @brief sets up the vector of assembler functions.
   *
   * This function is modified compared to the GLS function to take into account
   * the cells that are cut or inside a particle. Refer to 2 different assembler
   * depending on what type of equations is assembled inside the particles.
   */
  void
  setup_assemblers() override;


  /**
   * @brief Copy local cell information to global matrix.
   *
   * This function is modified compared to the GLS function to take into account
   * the cells that are cut or inside a particle
   */

  void
  copy_local_matrix_to_global_matrix(
    const StabilizedMethodsTensorCopyData<dim> &copy_data) override;

  /**
   * @brief Copy local cell rhs information to global rhs.
   *
   * This function is modified compared to the GLS function to take into account
   * the cells that are cut or inside a particle
   */

  void
  copy_local_rhs_to_global_rhs(
    const StabilizedMethodsTensorCopyData<dim> &copy_data) override;

  /**
   * @brief Call for the assembly of the matrix and the right hand side.
   *
   * @deprecated This function is to be deprecated when the non-linear solvers
   * have been refactored to call for rhs and matrix assembly seperately.
   */

  /*
   Modified version of assemble_matrix_and_rhs to include the presence of
   extra steps. For more detail see the same function in the
   fluid_dynamics_matrix_based.h solver.
   */

  virtual void
  assemble_matrix_and_rhs()
  {
    // SHARP-TEMPORARY-DEBUG-TOP
    debug_report_update_maxima();
    // SHARP-TEMPORARY-DEBUG-BOTTOM
    if (some_particles_are_coupled)
      {
        if (this->get_current_newton_iteration() != 0)
          {
            force_on_ib();
          }
        integrate_particles();
        // SHARP-TEMPORARY-DEBUG-TOP
        debug_trace_particles();
        // SHARP-TEMPORARY-DEBUG-BOTTOM
        update_precalculations_for_ib();
      }
    // Do the cut cell mapping only if it is the first Newton iteration or
    // if the explicit position integration is false.
    if (this->get_current_newton_iteration() == 0 ||
        this->simulation_parameters.particlesParameters
            ->explicit_position_integration_calculation == false)
      {
        if (all_spheres)
          optimized_generate_cut_cells_map();
        else
          generate_cut_cells_map();
      }
    this->FluidDynamicsMatrixBased<dim>::assemble_system_matrix();

    sharp_edge();
    detect_pressure_pockets();
    pin_pressure_pockets();
    // SHARP-TEMPORARY-DEBUG-TOP
    debug_check_system_matrix();
    // SHARP-TEMPORARY-DEBUG-BOTTOM
  }


  /**
   * @brief Call for the assembly of the right hand side.
   *
   * @deprecated This function is to be deprecated when the non-linear solvers
   * have been refactored to call for rhs and matrix assembly seperately.
   *
   * Modified version of assemble_matrix_and_rhs to include the presence of
   * extra steps. For more detail see the same function in the
   * fluid_dynamics_matrix_based.h solver.
   */
  virtual void
  assemble_rhs()
  {
    this->FluidDynamicsMatrixBased<dim>::assemble_system_rhs();
  }

  /**
   * @brief Build the vertex-to-cell map used by Sharp-IB cell searches.
   */
  void
  vertices_cell_mapping();

  /**
   * @brief Instantiate Sharp-IB particles from the parameter file.
   */
  void
  define_particles();

  /**
   * @brief Evaluate hydrodynamic forces and torques on immersed-boundary
   * particles.
   */
  void
  force_on_ib();


  /**
   * @brief Impose Sharp-IB constraints on the assembled fluid system.
   *
   * The details of this approach are presented in: L. Barbeau, S.
   * Étienne, C. Béguin & B. Blais, «Development of a high-order continuous
   * Galerkin sharp-interface immersed boundary method and its application to
   * incompressible flow problems,» Computers & Fluids, 2020, in press, ref.
   * CAF-D-20-00773
   */
  void
  sharp_edge();

  /**
   * @brief Write per-particle force and motion history for Sharp-IB output.
   */
  void
  write_force_ib();

  /**
   * @brief Advance particle translation and rotation using the current force
   * and torque state.
   */
  void
  integrate_particles();

  /**
   * @brief Apply the prescribed motion of a particle whose dynamics is not
   * integrated, at the end of the current time step.
   *
   * The motion is given by the functions of the particle subsection or, if the
   * particles are loaded from a file, by the constant velocity and angular
   * velocity of the particle.
   *
   * @param[in,out] particle Particle whose position, orientation, velocity and
   * angular velocity are updated.
   *
   * @param[in] time Time at the end of the current time step.
   *
   * @param[in] dt Current time step.
   */
  void
  apply_prescribed_particle_motion(IBParticle<dim> &particle,
                                   const double     time,
                                   const double     dt) const;

  /**
   * @brief Store the solution of the particles dynamics parameters for integration.
   *
   * Defines the table to store the history of each of the particles.
   */
  void
  finish_time_step_particles();

  /**
   * @brief Mirror DEM-style particle output and post-processing for
   * Sharp-IB particles.
   */
  void
  handle_dem_particle_output_and_postprocessing();

  /**
   * @brief Build a temporary DEM particle handler from the current Sharp-IB
   * particles.
   *
   * @param particle_handler Particle handler that stores the locally owned and
   * ghosted Sharp-IB particles.
   * @param particle_container Map from particle ids to particle iterators in
   * the temporary particle handler.
   * @param local_particle_ids Set of locally owned particle ids on the current
   * MPI rank.
   */
  void
  build_ib_particle_handler(
    Particles::ParticleHandler<dim, dim> &particle_handler,
    typename DEM::dem_data_structures<dim>::particle_index_iterator_map
                                     &particle_container,
    std::unordered_set<unsigned int> &local_particle_ids) const;

  /**
   * @brief Build the DEM-style particle-particle contact containers of the
   * Sharp-IB particles, used for the force-chain output.
   *
   * @param particle_container Map from particle ids to particle iterators in
   * the temporary particle handler.
   * @param local_particle_ids Set of locally owned particle ids on the current
   * MPI rank.
   * @param local_adjacent_particles Particle-particle contacts where both
   * particles are locally owned.
   * @param ghost_adjacent_particles Particle-particle contacts involving a
   * ghost particle.
   */
  void
  build_contact_containers(
    const typename DEM::dem_data_structures<dim>::particle_index_iterator_map
                                           &particle_container,
    const std::unordered_set<unsigned int> &local_particle_ids,
    typename DEM::dem_data_structures<dim>::adjacent_particle_pairs
      &local_adjacent_particles,
    typename DEM::dem_data_structures<dim>::adjacent_particle_pairs
      &ghost_adjacent_particles) const;

  /**
   * @brief Fill DEM particle properties from a Sharp-IB particle state.
   *
   * @param particle Sharp-IB particle whose properties are exported.
   * @param properties DEM property vector to populate.
   */
  void
  fill_particle_properties(const IBParticle<dim> &particle,
                           std::vector<double>   &properties) const;

  /**
   * @brief Evaluate the L2 error on the Sharp-IB computational domain.
   *
   * This function differs from the standard GLS counterpart because cells cut
   * by immersed boundaries are excluded from the error evaluation. See the
   * "computational domain" definition in: L. Barbeau, S. Étienne, C. Béguin &
   * B. Blais, «Development of a high-order continuous Galerkin sharp-interface
   * immersed boundary method and its application to incompressible flow
   * problems,» Computers & Fluids, 2020, in press, ref. CAF-D-20-0077
   *
   * @return Pair of L2 errors for velocity and pressure.
   */
  std::pair<double, double>
  calculate_L2_error_particles();


  /**
   * @brief Post-process Sharp-IB results using the Sharp-specific error and
   * output paths.
   * @param firstIter Whether this is the initial postprocessing call.
   */
  virtual void
  postprocess_fd(bool firstIter) override;


  /**
   * @brief Adds levelset to output files.
   *
   * @return Vector of OutputStructs that will be used to write the output results as VTU files.
   */
  virtual std::vector<OutputStruct<dim, GlobalVectorType>>
  gather_output_hook() override;

  /**
   * @brief Adapt the mesh around each immersed-boundary particle.
   *
   * The refinement zone is defined by a ring in 2D and a shell in 3D. The
   * outside and inside radius of this ring\shell are defined relative to the
   * particle radius by the immersed-boundary parameters
   * "refine mesh inside radius factor" and
   * "refine mesh outside radius factor". When enabled, distance-based
   * coarsening is also applied outside the corresponding coarsening threshold.
   *
   * @param initial_refinement Whether this is the initial
   * refinement cycle.
   */
  void
  mesh_adapt_ib(const bool initial_refinement);


  /**
   * @brief Check whether every Sharp-IB particle is spherical.
   *
   * The optimized path is currently disabled: this sets all_spheres to false
   * so every particle uses the generic cut-cell classification.
   */
  void
  check_whether_all_particles_are_sphere();

  /**
   * @brief Build cut-cell, inside-cell, and overconstrained-cell maps for the
   * current particle state.
   */
  void
  generate_cut_cells_map();

  /**
   * @brief Build the optimized cut-cell maps used when all particles are
   * spheres.
   */
  void
  optimized_generate_cut_cells_map();

  /**
   * @brief Determine whether a cell is a candidate inside-cell or cut-cell for
   * a particle.
   *
   * @param cell Cell under consideration.
   * @param p_id Particle index.
   * @return Pair of flags `(cell_is_inside, cell_is_cut)`.
   */
  std::pair<bool, bool>
  generate_cut_cell_candidates(
    const typename DoFHandler<dim>::cell_iterator &cell,
    const unsigned int                             p_id);

  /**
   * @brief Check whether a cell is cut by an immersed-boundary particle.
   *
   * @param cell Cell under consideration.
   * @param local_dof_indices Local DoF indices for @p cell.
   * @param support_points Support-point map for the flow DoFs.
   * @return Tuple `(cell_is_cut, particle_id, local_dof_indices)`.
   */
  std::tuple<bool, unsigned int, std::vector<types::global_dof_index>>
  cell_cut(const typename DoFHandler<dim>::active_cell_iterator &cell,
           std::vector<types::global_dof_index>          &local_dof_indices,
           std::map<types::global_dof_index, Point<dim>> &support_points);

  /**
   * @brief Decide whether a support point is inside a particle.
   *
   * Every inside/outside decision that selects the Sharp-IB equations (cut
   * cell classification, interior pressure rows and their reference pressure,
   * cut faces in the force calculation) goes through this function, so that
   * they all agree. Points far from the surface are classified by the sign of
   * the level set; points within the hysteresis band keep their previous
   * classification. See SharpIBSignHysteresis for the reasons.
   *
   * @param particle_id Index of the particle.
   * @param point Support point, in the unshifted mesh frame.
   * @param levelset Signed distance from the point to the (possibly
   * periodically shifted) particle surface; negative inside.
   * @return True if the point is treated as inside the particle.
   */
  bool
  support_point_is_inside(const unsigned int particle_id,
                          const Point<dim>  &point,
                          const double       levelset);

  // SHARP-TEMPORARY-DEBUG-TOP
  // Cluster verification of the sign hysteresis. Remove before merging.

  /**
   * @brief Record the sign and the applied classification of a support point
   * near a particle surface, and count how often each changes per time step.
   *
   * @param particle_id Index of the particle.
   * @param point Support point.
   * @param levelset Level set at the point.
   * @param inside Classification returned by the sign hysteresis.
   */
  void
  debug_record_classification(const unsigned int particle_id,
                              const Point<dim>  &point,
                              const double       levelset,
                              const bool         inside);

  /**
   * @brief Print, once per Newton iteration, how many points are held against
   * their sign and how many changed sign or classification repeatedly during
   * the current time step (deduplicated over ranks).
   */
  void
  debug_report_classification();

  /**
   * @brief Count stencil searches whose query lies far from its DoF or whose
   * periodic stencil cell is not visible on this rank, and print the details
   * of the first few such events.
   *
   * @param caller Name of the calling routine.
   * @param particle_id Particle whose stencil is being built.
   * @param dof Global DoF index.
   * @param dof_point Support point of the DoF.
   * @param query_point Point used to find the stencil cell.
   * @param seed Cut cell the search started from.
   */
  void
  debug_check_stencil_query(
    const char                                           *caller,
    const unsigned int                                    particle_id,
    const types::global_dof_index                         dof,
    const Point<dim>                                     &dof_point,
    const Point<dim>                                     &query_point,
    const typename DoFHandler<dim>::active_cell_iterator &seed);

  /**
   * @brief Print a one-line summary of unusual stencil searches since the
   * previous call (collective; silent when nothing unusual happened).
   */
  void
  debug_report_stencil_queries();

  /// Counts since the last report: searches, far queries, periodic fallbacks.
  std::array<unsigned int, 3> debug_stencil_counts_local{};
  unsigned int                debug_stencil_events_printed   = 0;
  bool                        debug_last_stencil_unavailable = false;
  Point<dim>                  debug_last_stencil_wrapped;

  /**
   * @brief Print every particle's position, velocity and angular velocity
   * after integration when SHARP_DEBUG_PARTICLE_TRACE is set.
   */
  void
  debug_trace_particles();

  /**
   * @brief When SHARP_DEBUG_MATRIX_CHECK is set, check the assembled system
   * before the linear solve and print one summary line: the number of rows
   * with a non-finite entry or right-hand side, with no (zero) diagonal, and
   * with a diagonal tiny compared to the largest entry of the row. ILU(0)
   * divides by the diagonals, so such rows can make GMRES break down. The rows
   * with the smallest diagonal ratio are printed with the position and
   * component of their DoF, the cut state of their cell and the two closest
   * particles.
   */
  void
  debug_check_system_matrix();

  /// Per-point record kept for points within two bands of a surface.
  struct DebugClassificationRecord
  {
    bool         seen           = false;
    bool         sign_inside    = false;
    bool         class_inside   = false;
    unsigned int sign_switches  = 0;
    unsigned int class_switches = 0;
    unsigned int step           = 0;
    unsigned int newton         = 0;
    double       levelset       = 0.;
  };
  std::map<std::pair<unsigned int, std::array<double, 3>>,
           DebugClassificationRecord>
    debug_classification;

  /**
   * @brief When SHARP_DEBUG_STENCIL_CHANGES is set, record how a DoF of a cut
   * cell was treated in the current sharp-edge assembly.
   *
   * @param key DoF index (pressure dummy-DoF records use a separate key).
   * @param particle_id Particle whose immersed boundary constrains the DoF.
   * @param stencil_cell Cell holding the extrapolation stencil.
   * @param flags Bit set of the reasons for the treatment (see the .cc).
   * @param point Support point of the DoF.
   */
  void
  debug_record_stencil_state(
    const types::global_dof_index                         key,
    const unsigned int                                    particle_id,
    const typename DoFHandler<dim>::active_cell_iterator &stencil_cell,
    const unsigned int                                    flags,
    const Point<dim>                                     &point);

  /**
   * @brief When SHARP_DEBUG_STENCIL_CHANGES is set, print the DoF treatments
   * and the cut/inside cell classifications that changed since the previous
   * assembly of the same time step (per rank, silent if nothing changed).
   */
  void
  debug_report_stencil_changes();

  /**
   * @brief Whether a point is the probe point given by SHARP_DEBUG_DOF_POINT
   * ("x,y,z"); the sharp-edge assembly prints every visit of that DoF.
   *
   * @param point Support point to test.
   * @return True if the point matches the probe within 1e-9.
   */
  bool
  debug_is_probe_point(const Point<dim> &point) const;

  /// Treatment of one DoF in one sharp-edge assembly.
  struct DebugStencilState
  {
    unsigned int particle_id = 0;
    std::string  stencil_cell;
    unsigned int flags = 0;
    Point<dim>   point;
  };
  /// Snapshots of the previous Newton iteration, per assembly call within an
  /// iteration (the full and the right-hand-side-only assemblies differ).
  std::map<unsigned int, std::map<types::global_dof_index, DebugStencilState>>
    debug_stencil_previous;
  std::map<types::global_dof_index, DebugStencilState> debug_stencil_current;
  /// Cell id -> (1 + primary cutting particle) or (1000001 + inside particle).
  std::map<unsigned int, std::map<std::string, unsigned int>>
               debug_cut_previous;
  unsigned int debug_stencil_step   = numbers::invalid_unsigned_int;
  unsigned int debug_stencil_newton = numbers::invalid_unsigned_int;
  unsigned int debug_stencil_call   = 0;
  // SHARP-TEMPORARY-DEBUG-BOTTOM

  /**
   * @brief Check whether a cell is cut by a particle whose geometry does not
   * provide a signed level-set test.
   *
   * @param cell Cell under consideration.
   * @param support_points Support-point map for the flow DoFs.
   * @param p Particle index used in the check.
   * @return `true` if the cell is cut by particle @p p.
   */
  bool
  cell_cut_by_p_absolute_distance(
    const typename DoFHandler<dim>::active_cell_iterator &cell,
    std::map<types::global_dof_index, Point<dim>>        &support_points,
    unsigned int                                          p);

  /**
   * @brief Check whether a cell lies fully inside an immersed-boundary
   * particle.
   *
   * @param cell Cell under consideration.
   * @param local_dof_indices Local DoF indices for @p cell.
   * @param support_points Support-point map for the flow DoFs.
   * @return Tuple `(cell_is_inside, particle_id, local_dof_indices)`.
   */
  std::tuple<bool, unsigned int, std::vector<types::global_dof_index>>
  cell_inside(const typename DoFHandler<dim>::active_cell_iterator &cell,
              std::vector<types::global_dof_index>          &local_dof_indices,
              std::map<types::global_dof_index, Point<dim>> &support_points);



  /**
   * @brief Write a Sharp-IB checkpoint that supports simulation restart.
   *
   * This function stores all previous particle states in one file. Each
   * row corresponds to one particle state. The file is structured as follows:
   *
   *
   * P0 state at time t
   *
   * P0 state at time t-dt
   *
   * P0 state at time t-2dt
   *
   * P1 state at time t
   *
   * P1 state at time t-dt
   *
   * P1 state at time t-2dt
   *
   * etc
   */
  virtual void
  write_checkpoint() override;

  /**
   * @brief Read a Sharp-IB checkpoint and initialize a restart.
   *
   * See write_checkpoint() for the file structure.
   */
  virtual void
  read_checkpoint() override;

  /**
   * @brief Write the Sharp-IB state that carries over from one time step to
   * the next, without rounding, to <prefix>.ib_state: the time-dependent state
   * of every particle, the DEM contact histories and contact candidates, and,
   * for each MPI rank, the sign-hysteresis memory and the particle chosen for
   * each overconstrained cell. With it, a restart on the same number of MPI
   * processes continues exactly as an uninterrupted run. Collective: every
   * rank must call it.
   *
   * @param[in] filename Name of the file to write.
   */
  void
  write_exact_restart_state(const std::string &filename);

  /**
   * @brief Restore the state written by write_exact_restart_state(), if the
   * file exists. The particle state, the sign-hysteresis memory and the
   * overconstrained-cell choices are restored immediately; the DEM state is
   * returned, to be restored with IBParticlesDEM::unpack_restart_state() once
   * the DEM is initialized. Collective: every rank must call it.
   *
   * @param[in] filename Name of the file to read.
   * @param[out] dem_state Packed DEM state.
   *
   * @return True if the file exists and was read; false for a checkpoint
   * written without it, which is then restored from the rounded text tables
   * only.
   */
  bool
  read_exact_restart_state(const std::string &filename, std::string &dem_state);

  // SHARP-TEMPORARY-DEBUG-TOP
  /**
   * @brief Find the pressure pockets of the assembled system (enabled with
   * SHARP_POCKET_CHECK=1 or SHARP_POCKET_PIN=1).
   *
   * A pocket is fluid sealed by immersed boundaries (and walls), as resolved
   * by the mesh: every velocity around it is prescribed, so its pressure is
   * only defined up to a constant, apart from the weak PSPG coupling to the
   * neighbouring pressures, and the system is nearly singular. Pressure
   * unknowns are grouped through the momentum equations of free velocity
   * DoFs (DoFs of assembled cells without an immersed-boundary equation):
   * the pressures of the cells around such a node are strongly coupled. The
   * largest group is the main flow; any other group without an outlet,
   * pressure or traction boundary is a pocket. Each pocket is reported on one
   * line; with SHARP_POCKET_PIN, one of its pressure unknowns is recorded to
   * be pinned by pin_pressure_pockets(). Collective.
   */
  void
  detect_pressure_pockets();

  /**
   * @brief Pin the pressure unknowns recorded by detect_pressure_pockets()
   * for the current time step: the row becomes its diagonal only and the
   * right-hand side zero, so the Newton correction keeps the pocket's
   * pressure level. Collective.
   */
  void
  pin_pressure_pockets();

  /**
   * @brief Report the largest entries of the last Newton update (enabled with
   * SHARP_DEBUG_UPDATE_MAX=1): for the velocity and the pressure, the five
   * largest |du| with their support point, component, cell classification
   * and nearest particles. Collective.
   */
  void
  debug_report_update_maxima();

  /// Locally owned pressure unknowns to pin, one per pocket.
  std::vector<types::global_dof_index> pressure_pocket_pins;
  /// Time step for which pressure_pocket_pins is valid.
  unsigned int pressure_pocket_step = numbers::invalid_unsigned_int;
  // SHARP-TEMPORARY-DEBUG-BOTTOM


  /**
   * @brief Read a particle file and populate the initial Sharp-IB particle
   * state.
   *
   * The file must contain the following information for each particle (the
   * header must be defined accordingly):
   * type shape_argument_0 shape_argument_1 shape_argument_2 p_x p_y p_z v_x v_y
   * v_z omega_x omega_y omega_z orientation_x orientation_y orientation_z
   * density inertia pressure_x pressure_y pressure_z youngs_modulus
   * restitution_coefficient friction_coefficient poisson_ratio
   * rolling_friction_coefficient
   */
  void
  load_particles_from_file();

  /**
   * @brief Regroup and organize the refinement process around the IB particle.
   *
   * @param initial_refinement Whether this call performs the initial
   * refinement before time stepping starts.
   */
  void
  refinement_control(const bool initial_refinement);


  /**
   * @brief Check whether a point lies inside a given active cell.
   *
   * @param cell Active cell under consideration.
   * @param point Point to test.
   * @return `true` if @p point lies inside @p cell.
   */
  bool
  point_inside_cell(const typename DoFHandler<dim>::active_cell_iterator &cell,
                    Point<dim> point);

  /**
   * @brief Override the nonlinear residual to include particle-coupling
   * residuals.
   *
   * @return The larger of the fluid residual and the particle residual scaled
   * to the fluid nonlinear tolerance.
   */
  double
  get_current_residual() override
  {
    double scaling = this->simulation_parameters.physics_solving_strategy
                       .at(PhysicsID::fluid_dynamics)
                       .tolerance /
                     this->simulation_parameters.particlesParameters
                       ->particle_nonlinear_tolerance;
    return std::max(this->system_rhs.l2_norm(), particle_residual * scaling);
  }

  /**
   * @brief Sharp may keep the outer nonlinear iteration active because of the
   * particle-coupling residual even when the assembled fluid residual is
   * already below tolerance.
   *
   * In that situation, the inner fluid linear solve is unnecessary and may be
   * skipped while the outer coupled iteration continues.
   *
   * @return `true` because Sharp allows skipping the inner fluid linear solve
   * once the assembled fluid residual is already below the nonlinear
   * tolerance.
   */
  bool
  allow_skip_linear_solve_when_residual_is_below_tolerance() const override
  {
    return true;
  }

  /**
   * @brief Update cached geometric data for every immersed particle.
   */
  void
  update_precalculations_for_ib();

  /**
   * @brief Validate and cache the periodic configuration used by Sharp-IB.
   *
   * Validate matching DEM/CFD boundaries, supported particle shapes and output
   * options after particles are defined. Run before setup_dofs_fd() so matrix
   * setup can include periodic Sharp-specific entries.
   */
  void
  initialize_sharp_ib_periodic_configuration();

  /**
   * @brief Update periodic domain bounds and offset for the active mesh.
   *
   * This phase depends on the current triangulation and must be called after
   * the mesh exists in its current refinement state.
   */
  void
  update_sharp_ib_periodic_geometry();

  /**
   * @brief Wrap a periodic stencil query and search locally available cells.
   * @param seed Cell cut by the particle, used for the nearby search.
   * @param point Unwrapped stencil query.
   * @param shift Translation applied to the query and interpolation points.
   * @return Containing cell, or end() for an unwrapped wall fallback. Missing
   * wrapped cells throw because substituting a wall stencil would be incorrect.
   */
  typename DoFHandler<dim>::active_cell_iterator
  find_periodic_stencil_cell(
    const typename DoFHandler<dim>::active_cell_iterator &seed,
    const Point<dim>                                     &point,
    Tensor<1, dim>                                       &shift);

  // Independent of ib_done: cached geometry must never suppress row assembly.
  SharpIBStencilSearch<dim> periodic_stencil_search;

  /// Inside/outside classification of support points with a hysteresis band
  /// around each particle surface. Reinitialized whenever the DoFs change.
  SharpIBSignHysteresis<dim> sign_hysteresis;

  /**
   * Half-width of the sign hysteresis band, as a fraction of the minimal cell
   * size h. A support point within this distance of a particle surface keeps
   * its previous inside/outside classification; see SharpIBSignHysteresis for
   * why this is needed for the coupled Newton iteration to converge.
   *
   * Why 1e-2: the band must be wider than the distance a particle moves in
   * response to the force jump caused by one node changing side. That
   * distance was measured at about 6e-6 h (0.03 nm for h = 5 um and
   * dt = 4e-7 s), so 1e-2 h leaves a margin of more than three orders of
   * magnitude. At the same time, treating a node up to 1e-2 h on the wrong
   * side of the surface is a perturbation far smaller than the error of the
   * Sharp-IB stencils.
   *
   * OPEN QUESTION: should this be a user parameter instead of a constant?
   * - For: the distance above grows roughly like dt^2 * (force jump) /
   *   (particle mass), so simulations with much larger time steps, lighter
   *   particles or steeper pressure gradients could need a wider band. A
   *   parameter would also allow switching the hysteresis off (band = 0) to
   *   diagnose a case.
   * - Against: this is a numerical safeguard, not a modelling choice. A value
   *   that is too small silently brings back the convergence failure, and a
   *   value comparable to h degrades the geometric accuracy. No case seen so
   *   far needs anything other than the default.
   * Not yet decided. If it becomes a parameter, declare it in
   * Parameters::IBParticles, document it in
   * doc/source/parameters/sharp-immersed-boundary/, and add a MAJOR release
   * note.
   */
  static constexpr double sign_hysteresis_band_fraction = 1e-2;

  /**
   * @brief Find the cell used to build the IB stencil of a DoF, keeping the
   * cell chosen at the previous Newton iteration of the same time step while
   * the query point is still inside it or within
   * stencil_cell_hysteresis_band of it.
   *
   * The query point is dof + (dof - closest surface point) / 16, which lies on
   * a cell face whenever the DoF is on a mesh plane through the particle
   * centre. This happens systematically for a particle touching a wall when
   * its radius is a multiple of h. The point then falls into one cell or its
   * neighbour depending on sub-micron particle motion between Newton
   * iterations, the two cells give different stencils, and Newton cycles
   * between the two systems (gap_300 step 63: 228 stencils of one particle
   * swapping cells at every iteration). Keeping the previous cell removes the
   * switch; using a neighbouring cell for a point within 1e-2 h of its face is
   * a negligible extrapolation.
   *
   * @param dof_index Global index of the DoF whose stencil is built.
   * @param particle_id Particle defining the stencil.
   * @param periodic_frame_index Periodic image frame of the particle.
   * @param seed Cell cut by the particle, used for the nearby search.
   * @param point Unwrapped stencil query point.
   * @param shift Translation applied to the query and interpolation points.
   * @return Containing cell, or end() when no cell contains the point (wall
   * fallback; the caller substitutes the cut cell).
   */
  typename DoFHandler<dim>::active_cell_iterator
  find_stencil_cell_with_hysteresis(
    const types::global_dof_index                         dof_index,
    const unsigned int                                    particle_id,
    const int                                             periodic_frame_index,
    const typename DoFHandler<dim>::active_cell_iterator &seed,
    const Point<dim>                                     &point,
    Tensor<1, dim>                                       &shift);

  /**
   * Tolerance, in reference-cell coordinates (a fraction of h for the
   * Cartesian meshes used with Sharp-IB), within which a stencil query point
   * may lie outside the previously used stencil cell and still keep it. Same
   * value and reasoning as sign_hysteresis_band_fraction.
   */
  static constexpr double stencil_cell_hysteresis_band = 1e-2;


  /**
   * @brief Add matrix entry, expanding column constraints for periodic DoFs.
   *
   * Expand constrained columns into their master columns while retaining the
   * requested row. The caller must provide a matrix sparsity pattern containing
   * the resulting entries; this helper does not allocate new couplings.
   *
   * sharp_edge() also writes constraint equations on slave rows, so expanding
   * rows here would change which equation is imposed. Nonperiodic calls retain
   * the existing insertion and exception-handling behavior.
   *
   * @param row_dof Global DoF index for matrix row
   * @param col_dof Global DoF index for matrix column
   * @param value Value to add to matrix entry
   */
  void
  add_matrix_entry_with_periodic_expansion(
    const types::global_dof_index row_dof,
    const types::global_dof_index col_dof,
    const double                  value);

  /**
   * @brief Get periodic images of a particle for refinement/coupling.
   *
   * Given a particle position and radius, returns a list of periodic image
   * positions that may affect cells across the periodic boundary.
   *
   * @param particle_position Center position of particle
   * @param particle_radius Radius of particle (or support radius for effect)
   * @return Vector of periodic image positions (empty if no images needed)
   */
  std::vector<Point<dim>>
  get_periodic_particle_images(const Point<dim> &particle_position,
                               const double      particle_radius) const;

  /**
   * @brief Get the periodic shifts needed to evaluate all relevant particle
   * frames for a given support region.
   *
   * The returned list always begins with the zero shift corresponding to the
   * physical (primary) particle position. Callers must not prepend or skip
   * this zero shift: iterating the full returned list covers both the primary
   * frame and any periodic images that overlap the support region.
   *
   * When periodic boundaries are disabled or the support region does not cross
   * the periodic boundary, the list contains only the zero shift.
   *
   * @param particle_position Particle centroid in the primary domain.
   * @param support_radius Radius used to detect whether a periodic image can
   * influence the current operation.
   * @return List of periodic shifts, starting with the zero shift for the
   * primary frame.
   */
  std::vector<Tensor<1, dim>>
  get_periodic_particle_shifts(const Point<dim> &particle_position,
                               const double      support_radius) const;

  /**
   * @brief Convert a periodic particle shift into a discrete cache-frame
   * index.
   *
   * Cache identities use the signed integer number of periods translated.
   * This also distinguishes images of composite constituents located more
   * than one period from the particle reference point.
   *
   * @param periodic_shift Translation relative to the primary position.
   * @return Signed image index; zero denotes the primary frame.
   */
  int
  get_periodic_frame_index(const Tensor<1, dim> &periodic_shift) const;

  /**
   * @brief Apply a periodic shift to a particle position for temporary
   * geometric evaluations.
   *
   * This function mutates the particle's position. Every call must be paired
   * with a matching restore of @p primary_particle_position before the
   * particle is used for any purpose other than the immediate evaluation.
   * Failing to restore leaves the particle in a shifted frame for all
   * subsequent operations in the current time step.
   *
   * @param particle_id Particle index.
   * @param primary_particle_position Particle centroid in the primary domain.
   * @param periodic_shift Shift relative to @p primary_particle_position.
   * Pass a zero-initialized tensor to restore the particle to its primary
   * frame position.
   */
  void
  set_particle_position_from_periodic_shift(
    const unsigned int    particle_id,
    const Point<dim>     &primary_particle_position,
    const Tensor<1, dim> &periodic_shift);

  /**
   * @brief Recover the stored periodic frame for a particle that cuts a cell.
   *
   * @param cut_cell_info Cut-cell metadata for the cell under consideration.
   * @param particle_id Particle index.
   * @return Periodic shift used when that particle was classified as cutting
   * the cell.
   */
  Tensor<1, dim>
  get_periodic_shift_for_particle_frame(const CutCellInfo &cut_cell_info,
                                        const unsigned int particle_id) const;

  /**
   * @brief Defines a struct with methods that allow the generation of a visualisation of the IB_particles.
   *
   * This is equivalent to the corresponding class in the DEM solver.
   */
  struct Visualization_IB : public dealii::DataOutInterface<0, dim>
  {
  public:
    /**
     * Carries out building the patches of properties of particles for
     * visualization
     *
     * @param particles The vector fo IB_particles
     */
    void
    build_patches(std::vector<IBParticle<dim>> particles);


    ~Visualization_IB();

  private:
    /**
     * Implementation of the corresponding function of the base class.
     */
    virtual const std::vector<DataOutBase::Patch<0, dim>> &
    get_patches() const override;

    /**
     * Implementation of the corresponding function of the base class.
     */
    virtual std::vector<std::string>
    get_dataset_names() const override;

    virtual std::vector<
      std::tuple<unsigned int,
                 unsigned int,
                 std::string,
                 DataComponentInterpretation::DataComponentInterpretation>>
    get_nonscalar_data_ranges() const override;



    /**
     * Output information that is filled by build_patches() and
     * written by the write function of the base class.
     */
    std::vector<DataOutBase::Patch<0, dim>> patches;

    /**
     * A list of field names for all data components stored in patches.
     */
    std::vector<std::string> dataset_names;

    /**
     * Store which of the data fields are vectors.
     */

    std::vector<
      std::tuple<unsigned int,
                 unsigned int,
                 std::string,
                 DataComponentInterpretation::DataComponentInterpretation>>
      vector_datasets;


    /**
     * Particle properties that are written in output files
     */
    std::vector<std::pair<std::string, int>> properties_to_write;
  };



  /**
   * Members
   */

private:
  /** @brief A physical particle and the translation used for this cell. */
  struct ParticlePeriodicFrame
  {
    unsigned int   particle_id = 0;
    Tensor<1, dim> periodic_shift;
  };

  /** @brief Cut-cell state with one frame per contributing physical particle. */
  struct CutCellInfo
  {
    bool                               is_cut              = false;
    unsigned int                       primary_particle_id = 0;
    std::vector<ParticlePeriodicFrame> cutting_particle_frames;
  };

  /** @brief Closest particle/frame used to constrain an overconstrained cell. */
  struct OverconstrainedFluidCellInfo
  {
    bool           is_overconstrained  = false;
    unsigned int   particle_id         = 0;
    double         distance_to_surface = 0.0;
    Tensor<1, dim> periodic_shift;
  };

  /** @brief Physical particle containing a cell; interior assembly needs no image frame. */
  struct InsideCellInfo
  {
    bool         is_inside   = false;
    unsigned int particle_id = 0;
  };

  /** @brief Stencil key; primary-frame entries use particle key zero for compatibility. */
  struct PeriodicFrameDofCacheKey
  {
    types::global_dof_index dof_index   = 0;
    unsigned int            particle_id = numbers::invalid_unsigned_int;
    int                     periodic_frame_index = 0;

    /**
     * @brief Strict lexicographic ordering of cache identities.
     * @param other Key to compare.
     * @return Whether this key precedes the other key.
     */
    bool
    operator<(const PeriodicFrameDofCacheKey &other) const;
  };

  // Parameters
  CFDDEMSimulationParameters<dim> cfd_dem_parameters;

  bool all_spheres;

  // Bool that check if some particle are coupled.
  bool some_particles_are_coupled;

  std::map<unsigned int,
           std::set<typename DoFHandler<dim>::active_cell_iterator>>
    vertices_to_cell;

  // For each active cell, store whether it is cut by any immersed particle,
  // which particle owns the primary cut-cell treatment, and which periodic
  // particle frames generated the cut classification.
  std::map<typename DoFHandler<dim>::active_cell_iterator, CutCellInfo>
    cut_cells_map;

  // For each active cell, store whether the fluid cell is overconstrained, the
  // particle responsible for that state, the distance to the nearest particle
  // surface, and the periodic frame in which that classification was made.
  std::map<typename DoFHandler<dim>::active_cell_iterator,
           OverconstrainedFluidCellInfo>
    overconstrained_fluid_cell_map;

  /**
   * Particle chosen for each overconstrained fluid cell at its previous
   * classification. The closest particle to the cell barycenter is a hard
   * tie-break: for a cell (nearly) equidistant from two particles, motions of
   * 1e-4 h between Newton iterations flip the choice, which flips which
   * particle's immersed-boundary equation the shared DoFs receive and locks
   * the Newton solver in a limit cycle. The previous choice is kept unless
   * another particle is closer by more than the sign-hysteresis band.
   */
  std::map<CellId, unsigned int> overconstrained_previous_particle;

  /// Format version of the <prefix>.ib_state checkpoint file.
  static constexpr unsigned int exact_restart_state_version = 1;

  /*
   * These vectors and map are used to keep track of the DOFs that are
   * overconstrained
   */
  GlobalVectorType             local_dof_overconstrained;
  GlobalVectorType             dof_overconstrained;
  std::map<unsigned int, bool> dof_with_more_then_one_particle;

  // Store the containing particle for each inside cell. Interior assembly
  // does not require the periodic image used during classification.
  std::map<typename DoFHandler<dim>::active_cell_iterator, InsideCellInfo>
    cells_inside_map;
  /*
   * Cache of stencil cells and the coordinate shifts used to locate them.
   * Translated images use (DoF, particle, periodic frame) keys. The primary
   * frame retains the shared per-DoF cache with zero particle/frame keys.
   *
   * The periodic frame is part of the key because the same DoF can be reached
   * from different wrapped images of the same particle near the periodic
   * interface, and those frames can require different stencil cells.
   */
  std::map<
    PeriodicFrameDofCacheKey,
    std::pair<typename DoFHandler<dim>::active_cell_iterator, Tensor<1, dim>>>
    ib_done;

  /*
   * Stencil cell and periodic shift used for each (DoF, particle, periodic
   * frame) at the previous Newton iteration of the current time step; see
   * find_stencil_cell_with_hysteresis(). Unlike ib_done, which is cleared at
   * every assembly, this persists across Newton iterations. It is cleared at
   * a new time step and whenever the DoFs are redistributed.
   */
  std::map<
    PeriodicFrameDofCacheKey,
    std::pair<typename DoFHandler<dim>::active_cell_iterator, Tensor<1, dim>>>
    stencil_cell_hysteresis;

  /// Time step for which stencil_cell_hysteresis holds entries.
  unsigned int stencil_cell_hysteresis_step = numbers::invalid_unsigned_int;

  /**
   * Damping of the particle velocity update when the secant reports an
   * uphill step (enabled with SHARP_VELOCITY_UPHILL_DAMPING=1).
   *
   * The velocity update v <- v - r / J uses the secant estimate of
   * J = dr/dv. When the secant is uphill (J >= 0: the last correction
   * increased the residual along its own direction), the previous step was
   * too large for the actual response of the fluid. This happens to a light
   * particle within a fraction of a cell of another surface, where the
   * fluid force reacts more strongly to the velocity than the added mass of
   * an isolated sphere predicts. Falling back to the isolated-sphere step
   * then repeats the overshoot every other iteration, and the Newton
   * iterations cycle or diverge. The signature of this overshoot is an
   * uphill secant right after a regular (downhill) iteration; each such
   * secant halves the scale of the fallback step of that particle for the
   * rest of the time step. Consecutive uphill secants mean that something
   * other than the velocity step changes the residual, so they do not
   * shrink the step further. A particle in solid contact is not damped: its
   * residual jumps with the contact impulse, which a smaller step cannot
   * fix and which needs the full step to rebound. The fixed point (r = 0)
   * is unchanged.
   */
  struct VelocityUphillDamping
  {
    /// Time step for which scale is valid.
    unsigned int step = numbers::invalid_unsigned_int;
    /// Scale of the fallback (added-mass) step, in [min_scale, 1].
    double scale = 1.;
    /// Whether the secant of the previous iteration was uphill.
    bool previous_uphill = false;
  };
  std::vector<VelocityUphillDamping> velocity_uphill_damping;

  // SHARP-TEMPORARY-DEBUG-TOP
  /// How the last velocity update of each particle was made, for the
  /// particle trace: raw secant / added-mass estimate (0 if none), the
  /// kind of step (0 added mass, 1 accepted secant, 2 uphill secant
  /// replaced by added mass, 3 secant out of bounds replaced by added mass)
  /// and the step scale local_alpha.
  struct VelocityUpdateTrace
  {
    double       secant_over_added_mass = 0.;
    unsigned int kind                   = 0;
    double       scale                  = 1.;
  };
  std::vector<VelocityUpdateTrace> velocity_update_trace;
  // SHARP-TEMPORARY-DEBUG-BOTTOM

  /// Smallest scale of the fallback velocity step.
  static constexpr double velocity_uphill_damping_min_scale = 1. / 64.;

  // Special assembler of the cells inside an IB particle
  std::vector<std::shared_ptr<NavierStokesAssemblerBase<dim>>>
    assemblers_inside_ib;

  PVDHandler ib_particles_pvdhandler;
  // DEM-style post-processing handlers rebuilt from Sharp-IB particles.
  PVDHandler ib_particles_pvdhandler_force_chains;

  std::vector<IBParticle<dim>> particles;
  double                       particle_residual;

  std::vector<TableHandler> table_p;
  TableHandler              table_all_p;

  // Object used to sub-time step the particle dynamics to allow contact between
  // particles.
  IBParticlesDEM<dim> ib_dem;

  // Function that describes all solids signed distance functions together
  std::shared_ptr<Shape<dim>> combined_shapes;

  // Postprocessors to output the signed distance function of the immersed
  // solids
  std::shared_ptr<LevelsetPostprocessor<dim>> levelset_postprocessor;
  std::shared_ptr<LevelsetGradientPostprocessor<dim>>
    levelset_gradient_postprocessor;

  // Combined periodic boundary handler for sharp IB coupling
  SharpIBPeriodicBoundaries<dim> sharp_ib_periodic_boundaries;

  // Translation applied to the current motion iterate. History remains in the
  // last accepted frame until finish_time_step_particles() accepts this shift.
  std::vector<Tensor<1, dim>> particle_position_wrap;

  /**
   * @brief Return whether @p point lies in the mesh. The search starts from
   * the cell found for the same particle at the previous call, then its face
   * neighbours and their face neighbours, which covers the cells sharing a
   * vertex with it on a hexahedral mesh. Only if the point is in none of them
   * does it fall back to LetheGridTools::find_cell_around_point_with_tree,
   * which loops over every coarse cell: with a fine coarse mesh, calling it for
   * every particle at every Newton iteration cost seconds.
   *
   * Only the process owning the cell found decides, and the result is
   * reduced over all processes, so this is a collective call that returns
   * the same value everywhere. Artificial cells away from the owned ones can
   * be coarse with straight faces, which misplace points near a curved
   * boundary.
   *
   * @param[in] particle_index Index of the particle, whose last cell is kept.
   * @param[in] point Point to locate, already wrapped into the periodic
   * domain.
   *
   * @return True if a cell of the mesh contains @p point.
   */
  bool
  particle_point_is_in_domain(const unsigned int particle_index,
                              const Point<dim>  &point);

  // Cell that contained each particle at the last domain check, the starting
  // point of the next search. Cleared whenever the mesh changes.
  std::vector<std::optional<typename DoFHandler<dim>::active_cell_iterator>>
    particle_domain_cells;

  // Clears particle_domain_cells when the triangulation changes.
  boost::signals2::scoped_connection particle_domain_cells_reset;

  /**
   * @brief Conservative radius enclosing the shape about its reference point.
   * @param particle Particle whose geometry is enclosed.
   * @return Enclosing radius, including offsets of composite constituents.
   */
  double
  particle_support_radius(const IBParticle<dim> &particle) const;


  // Cache for domain bounds in periodic direction (used for wrapping)
  double periodic_domain_lower = 0.;
  double periodic_domain_upper = 0.;

  // Bounding box of the whole domain, used to recognise periodic stencil
  // points pushed out through a wall.
  Point<dim> domain_bounding_box_lower;
  Point<dim> domain_bounding_box_upper;
};


#endif
