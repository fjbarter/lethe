// SPDX-FileCopyrightText: Copyright (c) 2022-2026 The Lethe Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later

#include <core/lethe_grid_tools.h>
#include <core/parameters_lagrangian.h>
#include <core/tensors_and_points_dimension_manipulation.h>

#include <fem-dem/ib_particles_dem.h>

#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>

#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>

#include <boost/archive/binary_iarchive.hpp>
#include <boost/archive/binary_oarchive.hpp>
#include <boost/archive/text_iarchive.hpp>
#include <boost/archive/text_oarchive.hpp>
#include <boost/serialization/map.hpp>
#include <boost/serialization/set.hpp>
#include <boost/serialization/utility.hpp>
#include <boost/serialization/vector.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <utility>

namespace
{
  /**
   * @brief Gap factor of the lubrication force, \f$1/h - 1/h_{max}\f$ above
   * h_min, faded linearly to zero between h_min and contact.
   *
   * The lubrication force of a pair (or of a particle and a wall) is
   * \f$\frac{3}{2}\pi\mu d_{eff}^2 \, g(h) \, (\mathbf{v}\cdot\mathbf{e})
   * \mathbf{e}\f$ with this factor \f$g(h)\f$.
   *
   * Why the fade. The force used to be limited by clamping the gap at h_min,
   * and was zero as soon as the surfaces overlapped. It therefore jumped from
   * its largest value, \f$1/h_{min} - 1/h_{max}\f$, to zero at contact. The
   * DEM integrates the CFD time step with a fixed number of RK4 sub-steps, and
   * each RK stage sees either a positive gap (full clamped force) or an
   * overlap (no lubrication, and a contact force that is still almost zero).
   * The impulse of the step is thus a step function of the fluid force: it
   * jumps by one RK stage of the clamped force (dt_dem/6 or dt_dem/3 times
   * it) wherever the first touch moves across a stage boundary. The Sharp
   * solver iterates the particle velocity with a secant method on a residual
   * that contains this impulse, so near such a jump the residual has no root
   * and the non-linear iterations cycle until they give up. In a sheared
   * suspension where two spheres of radius 40 and 50 um touched at about
   * 0.8 m/s, the jump was a particle residual of 1.2e-2, against a tolerance
   * of 1e-3, and whether a run met it depended on the floating-point rounding
   * of the build. A force that is continuous at contact makes the impulse
   * continuous in the fluid force.
   *
   * Options considered:
   * - Linear fade to zero over (0, h_min) (this function). Continuous at
   *   h_min and at contact, never larger than the former clamped force, and
   *   only the gaps below h_min change.
   * - Keep the clamped force while the surfaces overlap. Continuous too, but
   *   it adds a viscous damping during the whole solid contact, whose duration
   *   is set by the contact stiffness. It lowers the restitution of every
   *   collision by an amount that depends on numerical parameters.
   * - A profile that keeps the impulse of the clamped force, e.g.
   *   \f$(4h/h_{min} - 3h^2/h_{min}^2)\f$ times the clamped force. It exceeds
   *   the former limit by 4/3 and is steeper at contact.
   * - More sub-steps, or locating the touch exactly. The jump shrinks only in
   *   proportion to dt_dem (ten times more sub-steps for a jump at about the
   *   tolerance) and the force is still discontinuous.
   *
   * Effect on the physics. Below h_min the force is already a regularization:
   * the 1/h force is singular, its impulse diverges logarithmically, and
   * h_min is a numerical parameter (a fraction of the cell size), read as a
   * surface roughness. Along a normal approach at speed \f$v\f$, dt = dh/v, so
   * the impulse of the force between h_max and contact is
   * \f$\frac{3}{2}\pi\mu d_{eff}^2 \int_0^{h_{max}} g(h)\,dh\f$, independent
   * of the speed, with the integral of \f$g\f$ equal to:
   * - clamped: \f$\ln(h_{max}/h_{min})\f$;
   * - faded: \f$\ln(h_{max}/h_{min}) - \frac{1}{2}(1 - h_{min}/h_{max})\f$.
   * With the default ratio h_max/h_min = 20, the faded impulse is 16% smaller,
   * the impulse of the clamped force with an h_min 1.61 times larger (0.16
   * instead of 0.1 times the cell length). The force above h_min and the
   * contact force are unchanged. Head-on collisions of spheres of radius 40
   * and 50 um (restitution coefficient 0.5) confirm this equivalence: from
   * 0.4 to 3 m/s, the effective restitutions with the fade are 0.235 to
   * 0.466, against 0.189 to 0.459 with the clamped force, and within 0.003 of
   * the clamped force with h_min 1.61 times larger. Approaches that the
   * lubrication stops before the gap reaches h_min are unchanged.
   *
   * @param[in] gap Gap between the surfaces, positive.
   * @param[in] h_min Gap below which the force fades linearly to zero.
   * @param[in] h_max Gap beyond which there is no lubrication force.
   *
   * @return The factor \f$g(h)\f$.
   */
  double
  lubrication_gap_factor(const double gap,
                         const double h_min,
                         const double h_max)
  {
    if (gap >= h_min)
      return 1. / gap - 1. / h_max;
    return (1. / h_min - 1. / h_max) * gap / h_min;
  }

  /**
   * @brief Duration of contact to integrate the tangential displacement over
   * in the sub-step in which a contact starts.
   *
   * The surfaces only slip against each other after they touch, so the
   * tangential displacement of a new contact is the relative tangential
   * velocity times the time since the touch, not times the whole sub-step.
   * That time is the overlap divided by the approach speed at the last force
   * evaluation, capped by the sub-step.
   *
   * @param[in] contact_info Contact whose last force evaluation stored the
   * time since the touch.
   * @param[in] dt_dem DEM sub-step.
   *
   * @return The duration, in [0, dt_dem].
   */
  template <typename ContactInfoType>
  double
  contact_onset_duration(const ContactInfoType &contact_info,
                         const double           dt_dem)
  {
    // SHARP-TEMPORARY-EXPERIMENT-TOP
    static const bool enabled = [] {
      const char *env = std::getenv("SHARP_DEM_CONTACT_ONSET");
      return env != nullptr && std::string(env) == "1";
    }();
    if (!enabled)
      return dt_dem;
    // SHARP-TEMPORARY-EXPERIMENT-BOTTOM
    return std::clamp(contact_info.time_since_touch, 0., dt_dem);
  }

  /**
   * @brief Store the time since the surfaces of a contact touched, i.e. their
   * overlap divided by their approach speed, infinite if they are not
   * approaching.
   *
   * @param[in] geometric_overlap Overlap of the surfaces.
   * @param[in,out] contact_info Contact, whose normal_relative_velocity holds
   * the approach speed of the last force evaluation.
   */
  template <typename ContactInfoType>
  void
  set_time_since_touch(const double geometric_overlap,
                       ContactInfoType &contact_info)
  {
    contact_info.time_since_touch =
      contact_info.normal_relative_velocity > 0. ?
        geometric_overlap / contact_info.normal_relative_velocity :
        std::numeric_limits<double>::infinity();
  }
} // namespace

template <int dim>
void
IBParticlesDEM<dim>::initialize(
  const std::shared_ptr<Parameters::IBParticles<dim>> &p_nsparam,
  const std::shared_ptr<Parameters::Lagrangian::FloatingWalls<dim>>
    &fw_parameters,
  const std::shared_ptr<Parameters::Lagrangian::BCDEM>
                                     &boundary_conditions_parameters_input,
  const MPI_Comm                     &mpi_communicator_input,
  const std::vector<IBParticle<dim>> &particles)
{
  parameters                     = p_nsparam;
  floating_walls_parameters      = fw_parameters;
  boundary_conditions_parameters = boundary_conditions_parameters_input;
  mpi_communicator               = mpi_communicator_input;
  dem_particles                  = particles;
  boundary_cells.resize(dem_particles.size());
}

template <int dim>
void
IBParticlesDEM<dim>::set_periodic_offset(const Tensor<1, dim> &offset)
{
  periodic_offset = offset;
}

template <int dim>
Tensor<1, dim>
IBParticlesDEM<dim>::periodic_shift(const IBParticle<dim> &particle,
                                    const IBParticle<dim> &reference) const
{
  Tensor<1, dim> shift;
  if (periodic_offset.norm_square() == 0.)
    return shift;
  // Center of the bounding box of a particle. When it is the origin of the
  // shape frame, as for a sphere, the center is the position of the particle
  // and the rotation is skipped.
  const auto bounding_box_center = [](const IBParticle<dim> &p) {
    Point<3> center = point_nd_to_3d(p.position);
    if (p.shape->bounding_box_center.norm_square() != 0.)
      center += p.shape->get_rotation_matrix() *
                point_nd_to_3d(p.shape->bounding_box_center);
    return center;
  };
  const Point<3> center           = bounding_box_center(particle);
  const Point<3> reference_center = bounding_box_center(reference);
  for (int d = 0; d < dim; ++d)
    if (periodic_offset[d] > 0.)
      shift[d] =
        -std::floor((center[d] - reference_center[d]) / periodic_offset[d] +
                    0.5) *
        periodic_offset[d];
  return shift;
}

template <int dim>
std::unique_ptr<IBParticle<dim>>
IBParticlesDEM<dim>::periodic_image(const IBParticle<dim> &particle,
                                    const IBParticle<dim> &reference) const
{
  const Tensor<1, dim> shift = periodic_shift(particle, reference);
  if (shift.norm_square() == 0.)
    return nullptr;

  auto image = std::make_unique<IBParticle<dim>>(particle);
  // Shapes are shared by IBParticle copies. Clone before changing geometry so
  // neither the CFD particle nor another contact sees this temporary frame.
  image->shape = particle.shape->static_copy();
  image->set_position(particle.position + shift);
  return image;
}

template <int dim>
bool
IBParticlesDEM<dim>::is_boundary_excluded(
  const types::boundary_id boundary_id) const
{
  if (!boundary_conditions_parameters)
    return false;

  if (boundary_conditions_parameters->outlet_boundaries.contains(boundary_id))
    return true;

  // A boundary is periodic if it is a principal periodic boundary (a key of
  // periodic_boundaries) or a neighbor periodic boundary (the neighbor id of
  // one of its entries).
  const auto &periodic_boundaries =
    boundary_conditions_parameters->periodic_boundaries;
  if (periodic_boundaries.contains(boundary_id) ||
      std::ranges::any_of(periodic_boundaries, [boundary_id](const auto &p) {
        return p.second.neighbor_id == boundary_id;
      }))
    return true;

  return false;
}

template <int dim>
void
IBParticlesDEM<dim>::get_wall_motion(const types::boundary_id boundary_id,
                                     const Point<dim>        &point_on_boundary,
                                     Tensor<1, 3>            &wall_velocity,
                                     Tensor<1, 3> &wall_angular_velocity,
                                     Point<dim> &wall_rotation_axis_point) const
{
  wall_velocity         = Tensor<1, 3>();
  wall_angular_velocity = Tensor<1, 3>();

  // Always return a defined point on the wall rotation axis.
  //
  // Two cases are possible:
  // 1. A rotational DEM boundary condition is prescribed on this boundary.
  //    In that case, the fallback value is overwritten below with the
  //    user-specified point on the rotation axis and is then used together
  //    with the angular velocity to reconstruct the wall velocity at the
  //    contact or boundary point.
  // 2. No rotational boundary condition is prescribed.
  //    In that case, wall_angular_velocity remains zero, so the choice of
  //    wall_rotation_axis_point is irrelevant because the rotational
  //    contribution omega x (x - x_axis) vanishes identically. We still
  //    initialize it here because get_wall_motion() always returns a complete
  //    wall-motion state.
  wall_rotation_axis_point = point_on_boundary;

  if (!boundary_conditions_parameters)
    return;

  const auto &translational_velocity_map =
    boundary_conditions_parameters->boundary_translational_velocity;
  const auto translational_it = translational_velocity_map.find(boundary_id);
  if (translational_it != translational_velocity_map.end())
    wall_velocity = translational_it->second;

  const auto &rotational_speed_map =
    boundary_conditions_parameters->boundary_rotational_speed;
  const auto &rotational_vector_map =
    boundary_conditions_parameters->boundary_rotational_vector;
  const auto rotational_speed_it  = rotational_speed_map.find(boundary_id);
  const auto rotational_vector_it = rotational_vector_map.find(boundary_id);
  if (rotational_speed_it != rotational_speed_map.end() &&
      rotational_vector_it != rotational_vector_map.end())
    {
      wall_angular_velocity =
        rotational_speed_it->second * rotational_vector_it->second;
    }

  const auto &rotation_axis_map =
    boundary_conditions_parameters->point_on_rotation_axis;
  const auto rotation_axis_it = rotation_axis_map.find(boundary_id);
  if (rotation_axis_it != rotation_axis_map.end())
    {
      wall_rotation_axis_point[0] = rotation_axis_it->second[0];
      wall_rotation_axis_point[1] = rotation_axis_it->second[1];
      if constexpr (dim == 3)
        wall_rotation_axis_point[2] = rotation_axis_it->second[2];
    }
}

template <int dim>
void
IBParticlesDEM<dim>::write_contact_history(std::ostream &output) const
{
  boost::archive::text_oarchive archive(output);
  archive << pp_contact_map;
}

template <int dim>
void
IBParticlesDEM<dim>::read_contact_history(std::istream &input)
{
  boost::archive::text_iarchive archive(input);
  archive >> pp_contact_map;
  accepted_pp_contact_map     = pp_contact_map;
  contact_history_initialized = false;
}

namespace
{
  /**
   * @brief Write a contact history map with every field of each contact.
   *
   * @tparam Key Key of the inner map (particle index or boundary id).
   * @tparam ContactInfo IBParticlesDEM<dim>::ContactInfo.
   *
   * @param[in,out] archive Output archive.
   * @param[in] contact_map Contact histories, by particle.
   */
  template <typename Key, typename ContactInfo>
  void
  save_full_contact_map(
    boost::archive::binary_oarchive                          &archive,
    const std::map<unsigned int, std::map<Key, ContactInfo>> &contact_map)
  {
    const std::size_t n_particles = contact_map.size();
    archive << n_particles;
    for (const auto &[particle_id, contacts] : contact_map)
      {
        const std::size_t n_contacts = contacts.size();
        archive << particle_id << n_contacts;
        for (const auto &[key, contact] : contacts)
          {
            ContactInfo contact_copy = contact;
            archive << key;
            contact_copy.serialize_full_state(archive);
          }
      }
  }

  /**
   * @brief Read a contact history map written by save_full_contact_map().
   *
   * @tparam Key Key of the inner map (particle index or boundary id).
   * @tparam ContactInfo IBParticlesDEM<dim>::ContactInfo.
   *
   * @param[in,out] archive Input archive.
   * @param[out] contact_map Contact histories, by particle.
   */
  template <typename Key, typename ContactInfo>
  void
  load_full_contact_map(
    boost::archive::binary_iarchive                    &archive,
    std::map<unsigned int, std::map<Key, ContactInfo>> &contact_map)
  {
    contact_map.clear();
    std::size_t n_particles = 0;
    archive >> n_particles;
    for (std::size_t i = 0; i < n_particles; ++i)
      {
        unsigned int particle_id = 0;
        std::size_t  n_contacts  = 0;
        archive >> particle_id >> n_contacts;
        auto &contacts = contact_map[particle_id];
        for (std::size_t j = 0; j < n_contacts; ++j)
          {
            Key key{};
            archive >> key;
            contacts[key].serialize_full_state(archive);
          }
      }
  }
} // namespace

template <int dim>
std::string
IBParticlesDEM<dim>::pack_restart_state() const
{
  std::ostringstream stream;
  {
    boost::archive::binary_oarchive archive(stream);
    save_full_contact_map(archive, pp_contact_map);
    save_full_contact_map(archive, pw_contact_map);
    archive << particles_contact_candidates;
  }
  return stream.str();
}

template <int dim>
void
IBParticlesDEM<dim>::unpack_restart_state(const std::string &state)
{
  std::istringstream              stream(state);
  boost::archive::binary_iarchive archive(stream);
  load_full_contact_map(archive, pp_contact_map);
  load_full_contact_map(archive, pw_contact_map);
  archive >> particles_contact_candidates;
  // The next time step snapshots the restored history, as it does after a
  // time step of an uninterrupted run.
  accepted_pp_contact_map     = pp_contact_map;
  contact_history_initialized = false;
}

template <int dim>
void
IBParticlesDEM<dim>::update_particles(
  const std::vector<IBParticle<dim>> &particles,
  double                              time,
  const bool                          recompute_contacts)
{
  if (recompute_contacts && periodic_offset.norm_square() != 0.)
    {
      if (!contact_history_initialized || time != contact_history_time)
        {
          accepted_pp_contact_map     = pp_contact_map;
          contact_history_time        = time;
          contact_history_initialized = true;
        }
      else
        pp_contact_map = accepted_pp_contact_map;
    }
  dem_particles = particles;
  cfd_time      = time;
}

template <int dim>
void
IBParticlesDEM<dim>::update_contact_candidates()
{
  // The candidates of the last search are discarded so that pairs of particles
  // which moved apart are not kept forever.
  particles_contact_candidates.assign(dem_particles.size(),
                                      std::set<unsigned int>());

  double radius_factor = parameters->contact_search_radius_factor;

  for (auto &particle_one : dem_particles)
    {
      const Point<dim> particle_one_location = particle_one.position;
      for (auto &primary_particle_two : dem_particles)
        {
          if (particle_one.particle_id < primary_particle_two.particle_id)
            {
              // One pair history cannot represent simultaneous image contacts.
              // Only interacting particles need this restriction; prescribed
              // obstacles alone do not integrate contact dynamics.
              if (particle_one.integrate_motion ||
                  primary_particle_two.integrate_motion)
                for (int d = 0; d < dim; ++d)
                  if (periodic_offset[d] > 0.)
                    {
                      double combined_half_width = 0.;
                      for (int j = 0; j < dim; ++j)
                        combined_half_width +=
                          std::abs(
                            particle_one.shape->get_rotation_matrix()[d][j]) *
                            particle_one.shape->bounding_box_half_length[j] +
                          std::abs(primary_particle_two.shape
                                     ->get_rotation_matrix()[d][j]) *
                            primary_particle_two.shape
                              ->bounding_box_half_length[j];
                      AssertThrow(
                        combined_half_width < 0.5 * periodic_offset[d],
                        ExcMessage(
                          "Periodic Sharp contact requires the sum of the projected bounding-box half widths to be less than half the period."));
                    }
              // The distance is measured to the closest periodic image of
              // particle two. Its geometry is not copied: the image is the
              // primary geometry translated by the periodic shift.
              const auto          &particle_two = primary_particle_two;
              const Tensor<1, dim> shift =
                periodic_shift(particle_two, particle_one);
              const Point<dim> particle_two_location =
                particle_two.position + shift;
              double distance =
                (particle_one_location - particle_two_location).norm();
              if (typeid(*particle_one.shape) == typeid(Sphere<dim>) &&
                  typeid(*particle_two.shape) == typeid(Sphere<dim>))
                {
                  distance =
                    (particle_one_location - particle_two_location).norm();
                }
              else if (typeid(*particle_one.shape) == typeid(Sphere<dim>) &&
                       typeid(*particle_two.shape) != typeid(Sphere<dim>))
                {
                  distance = particle_two.shape->value(
                    Point<dim>(particle_one_location - shift));
                }
              else if (typeid(*particle_one.shape) != typeid(Sphere<dim>) &&
                       typeid(*particle_two.shape) == typeid(Sphere<dim>))
                {
                  distance = particle_one.shape->value(particle_two_location);
                }
              else
                {
                  distance = ((particle_one.shape->get_rotation_matrix() *
                                 point_nd_to_3d(
                                   particle_one.shape->bounding_box_center) +
                               point_nd_to_3d(particle_one.position)) -
                              (particle_two.shape->get_rotation_matrix() *
                                 point_nd_to_3d(
                                   particle_two.shape->bounding_box_center) +
                               point_nd_to_3d(particle_two_location)))
                               .norm();
                }

              if (distance <
                  (particle_one.shape->bounding_box_half_length.norm() +
                   particle_two.shape->bounding_box_half_length.norm()) *
                    radius_factor)
                {
                  (particles_contact_candidates[particle_one.particle_id])
                    .insert(particle_two.particle_id);
                }
            }
        }
    }
  if (periodic_offset.norm_square() != 0.)
    for (auto &[particle_id, contacts] : pp_contact_map)
      std::erase_if(contacts, [&](const auto &entry) {
        return !particles_contact_candidates[particle_id].contains(entry.first);
      });
}

template <int dim>
void
IBParticlesDEM<dim>::calculate_pp_contact_force(
  const double               dt_dem,
  std::vector<Tensor<1, 3>> &contact_force,
  std::vector<Tensor<1, 3>> &contact_torque)
{
  using dealii::numbers::PI;

  for (auto &particle_one : dem_particles)
    {
      std::set<unsigned int>::iterator particle_contact_candidates_id;
      for (particle_contact_candidates_id =
             particles_contact_candidates[particle_one.particle_id].begin();
           particle_contact_candidates_id !=
           particles_contact_candidates[particle_one.particle_id].end();
           ++particle_contact_candidates_id)
        {
          const unsigned int particle_contact_id =
            *particle_contact_candidates_id;

          // Most candidates are not in contact. For two spheres, the distance
          // between their surfaces is computed as in Sphere::distance_to_shape
          // without copying the periodic image of particle two. If it is not
          // negative, the pair is not in contact and only its contact history
          // is erased, as in the general case below. The contact point is not
          // stored since the sphere contact routine does not use it.
          const auto &primary_particle_two = dem_particles[particle_contact_id];
          if (particle_one.particle_id < primary_particle_two.particle_id &&
              typeid(*particle_one.shape) == typeid(Sphere<dim>) &&
              typeid(*primary_particle_two.shape) == typeid(Sphere<dim>))
            {
              const Point<dim> particle_two_image_position =
                primary_particle_two.position +
                periodic_shift(primary_particle_two, particle_one);
              const double distance =
                (particle_two_image_position -
                 particle_one.shape->get_position())
                  .norm() -
                particle_one.shape->effective_radius -
                primary_particle_two.shape->effective_radius;
              if (distance >= 0.)
                {
                  pp_contact_map[particle_one.particle_id].erase(
                    primary_particle_two.particle_id);
                  continue;
                }
            }

          auto  image = periodic_image(primary_particle_two, particle_one);
          auto &particle_two =
            image ? *image : dem_particles[particle_contact_id];
          if (particle_one.particle_id < particle_two.particle_id)
            {
              // Preserve upstream's copied records for nonperiodic runs.
              // Periodic contacts retain history under physical particle IDs.
              auto &stored_contact = pp_contact_map[particle_one.particle_id]
                                                   [particle_two.particle_id];
              auto  contact_copy = stored_contact;
              auto &contact_info = periodic_offset.norm_square() != 0. ?
                                     stored_contact :
                                     contact_copy;

              // Calculation of normal overlap
              std::vector<Point<dim>> contact_points_candidate;

              const bool periodic = periodic_offset.norm_square() != 0.;
              auto      &contact_points =
                periodic ?
                       previous_particle_particle_contact_point[particle_one
                                                             .particle_id] :
                       previous_wall_contact_point[particle_one.particle_id];
              const auto iterator =
                contact_points.find(particle_two.particle_id);
              if (iterator != contact_points.end())
                {
                  contact_points_candidate.push_back(
                    periodic ? particle_one.position + iterator->second :
                               iterator->second);
                }
              else
                {
                  contact_points_candidate.push_back(
                    particle_one.position +
                    (particle_two.position - particle_one.position) *
                      (particle_one.radius /
                       (particle_one.radius + particle_two.radius)));
                }
              // The normal vector goes from particle one to particle two. The
              // routine of the sphere is used whenever one of the particles is
              // a sphere. When only particle two is a sphere, the normal it
              // returns goes from particle two to particle one, so it is
              // flipped.
              const bool only_particle_two_is_a_sphere =
                typeid(*particle_one.shape) != typeid(Sphere<dim>) &&
                typeid(*particle_two.shape) == typeid(Sphere<dim>);
              const auto contact_state =
                only_particle_two_is_a_sphere ?
                  particle_two.shape->distance_to_shape(
                    *particle_one.shape, contact_points_candidate) :
                  particle_one.shape->distance_to_shape(
                    *particle_two.shape, contact_points_candidate);

              // The overlap is the opposite of the distance between the shapes.
              const double normal_overlap = -std::get<double>(contact_state);
              const Point<dim> contact_point =
                std::get<Point<dim>>(contact_state);
              const Tensor<1, dim> normal =
                only_particle_two_is_a_sphere ?
                  -std::get<Tensor<1, dim>>(contact_state) :
                  std::get<Tensor<1, dim>>(contact_state);
              contact_points[particle_two.particle_id] =
                periodic ? Point<dim>(contact_point - particle_one.position) :
                           contact_point;
              Point<3>     contact_point_3d = point_nd_to_3d(contact_point);
              Tensor<1, 3> contact_normal   = tensor_nd_to_3d(normal);


              if (normal_overlap > 0)
                // This means that the adjacent particles are in contact
                {
                  double contact_radius_particle_one;
                  double contact_radius_particle_two;
                  if (parameters->approximate_radius_for_contact)
                    {
                      contact_radius_particle_one = particle_one.radius;
                      contact_radius_particle_two = particle_two.radius;
                    }
                  else
                    {
                      contact_radius_particle_one =
                        particle_one.shape->local_curvature_radius(
                          contact_point);
                      contact_radius_particle_two =
                        particle_two.shape->local_curvature_radius(
                          contact_point);
                    }
                  Tensor<1, 3> normal_force;
                  Tensor<1, 3> tangential_force;
                  Tensor<1, 3> particle_one_tangential_torque;
                  Tensor<1, 3> particle_two_tangential_torque;
                  Tensor<1, 3> rolling_resistance_torque;
                  Tensor<1, 3> particle_one_velocity_3d =
                    tensor_nd_to_3d(particle_one.velocity);
                  Tensor<1, 3> particle_two_velocity_3d =
                    tensor_nd_to_3d(particle_two.velocity);

                  ObjectProperties particle_one_properties;
                  particle_one_properties.object_friction_coefficient =
                    particle_one.friction_coefficient;
                  particle_one_properties.object_mass = particle_one.mass;
                  particle_one_properties.object_poisson_ratio =
                    particle_one.poisson_ratio;
                  particle_one_properties.object_radius =
                    contact_radius_particle_one;
                  particle_one_properties.object_restitution_coefficient =
                    particle_one.restitution_coefficient;
                  particle_one_properties.object_rolling_friction_coefficient =
                    particle_one.rolling_friction_coefficient;
                  particle_one_properties.object_youngs_modulus =
                    particle_one.youngs_modulus;
                  ObjectProperties particle_two_properties;
                  particle_two_properties.object_friction_coefficient =
                    particle_two.friction_coefficient;
                  particle_two_properties.object_mass = particle_two.mass;
                  particle_two_properties.object_poisson_ratio =
                    particle_two.poisson_ratio;
                  particle_two_properties.object_radius =
                    contact_radius_particle_two;
                  particle_two_properties.object_restitution_coefficient =
                    particle_two.restitution_coefficient;
                  particle_two_properties.object_rolling_friction_coefficient =
                    particle_two.rolling_friction_coefficient;
                  particle_two_properties.object_youngs_modulus =
                    particle_two.youngs_modulus;

                  calculate_force_model(normal_overlap,
                                        contact_info,
                                        contact_point_3d,
                                        contact_normal,
                                        normal_force,
                                        tangential_force,
                                        rolling_resistance_torque,
                                        particle_one.position,
                                        particle_one_velocity_3d,
                                        particle_one.omega,
                                        particle_one_properties,
                                        particle_two.position,
                                        particle_two_velocity_3d,
                                        particle_two.omega,
                                        particle_two_properties,
                                        dt_dem);
                  set_time_since_touch(normal_overlap, contact_info);

                  contact_force[particle_one.particle_id] -=
                    (normal_force + tangential_force);
                  contact_force[particle_two.particle_id] +=
                    (normal_force + tangential_force);

                  contact_torque[particle_one.particle_id] =
                    contact_torque[particle_one.particle_id] -
                    particle_one_tangential_torque + rolling_resistance_torque +
                    cross_product_3d((contact_point_3d -
                                      point_nd_to_3d(particle_one.position)),
                                     -(normal_force + tangential_force));
                  contact_torque[particle_two.particle_id] =
                    contact_torque[particle_two.particle_id] -
                    particle_two_tangential_torque - rolling_resistance_torque +
                    cross_product_3d((contact_point_3d -
                                      point_nd_to_3d(particle_two.position)),
                                     (normal_force + tangential_force));
                }

              else
                {
                  // if the adjacent pair is not in contact anymore
                  for (int d = 0; d < dim; ++d)
                    {
                      contact_info.tangential_displacement[d]          = 0.;
                      contact_info.rolling_resistance_spring_torque[d] = 0.;
                    }
                  pp_contact_map[particle_one.particle_id].erase(
                    particle_two.particle_id);
                }
            }
        }
    }
}

template <int dim>
void
IBParticlesDEM<dim>::calculate_pp_lubrication_force(
  const double /*dt_dem*/,
  const double               h_max,
  const double               h_min,
  const double               mu,
  std::vector<Tensor<1, 3>> &lubrication_force,
  std::vector<Tensor<1, 3>> & /*lubrication_torque*/)
{
  using dealii::numbers::PI;

  // loop over all particles to find pair of close particles
  for (auto &particle_one : dem_particles)
    {
      for (auto particle_contact_candidates_id =
             particles_contact_candidates[particle_one.particle_id].begin();
           particle_contact_candidates_id !=
           particles_contact_candidates[particle_one.particle_id].end();
           ++particle_contact_candidates_id)
        {
          const auto &particle_contact_id = *particle_contact_candidates_id;
          auto       &particle_two        = dem_particles[particle_contact_id];
          if (particle_one.particle_id < particle_two.particle_id)
            {
              const Point<dim> particle_one_location = particle_one.position;
              Point<dim>       particle_two_location = particle_two.position;
              for (int d = 0; d < dim; ++d)
                if (periodic_offset[d] > 0.)
                  particle_two_location[d] -=
                    std::floor(
                      (particle_two_location[d] - particle_one_location[d]) /
                        periodic_offset[d] +
                      0.5) *
                    periodic_offset[d];

              // Calculation of normal overlap
              const double gap =
                particle_one_location.distance(particle_two_location) -
                (particle_one.radius + particle_two.radius);
              if (gap > 0 and gap < h_max)
                // This means that the adjacent particles are very close but
                // not in contact
                {
                  // Unit vector from particle two to particle one. Its norm
                  // is not zero since the gap is positive. The radial
                  // velocity is positive when the particles approach each
                  // other.
                  const Tensor<1, 3> radial_vector = tensor_nd_to_3d(
                    particle_one_location - particle_two_location);
                  const Tensor<1, 3> unit_radial_vector =
                    radial_vector / radial_vector.norm();
                  const double radial_velocity =
                    scalar_product(unit_radial_vector,
                                   particle_two.velocity -
                                     particle_one.velocity);

                  // Evaluate the force. The 1/h_max term makes the force
                  // vanish at the end of the lubrication range. Below h_min,
                  // the force fades linearly to zero at contact so that it
                  // is continuous there; see lubrication_gap_factor.
                  const double diameter_one = 2. * particle_one.radius;
                  const double diameter_two = 2. * particle_two.radius;
                  const double effective_diameter =
                    diameter_one * diameter_two / (diameter_one + diameter_two);
                  const Tensor<1, 3> f_lub =
                    1.5 * PI * mu * effective_diameter * effective_diameter *
                    lubrication_gap_factor(gap, h_min, h_max) *
                    radial_velocity * unit_radial_vector;

                  // A particle can be close to several others: the force of
                  // each pair is added to the force of both particles.
                  lubrication_force[particle_one.particle_id] += f_lub;
                  lubrication_force[particle_two.particle_id] -= f_lub;
                }
            }
        }
    }
}

template <int dim>
void
IBParticlesDEM<dim>::update_particles_boundary_contact(
  std::vector<IBParticle<dim>> &particles,
  const DoFHandler<dim>        &dof_handler,
  const Quadrature<dim - 1>    &face_quadrature_formula,
  const Mapping<dim>           &mapping)
{
  const FESystem<dim, dim> fe = dof_handler.get_fe();
  for (unsigned int p_i = 0; p_i < particles.size(); ++p_i)
    {
      // For each boundary id, the boundary point closest to the particle,
      // stored with the level set of the particle at this point.
      std::map<types::boundary_id, std::pair<double, BoundaryCellsInfo>>
        closest_boundary_points;

      // Find the new cells that are at a boundary and in proximity of the
      // particle.
      auto cells_at_boundary = LetheGridTools::find_boundary_cells_in_sphere(
        dof_handler,
        particles[p_i].position,
        particles[p_i].radius * parameters->contact_search_radius_factor);

      // Loop over the cells at the boundary.
      for (unsigned int i = 0; i < cells_at_boundary.size(); ++i)
        {
          // Each boundary cell is processed by the process that owns it, so
          // that the closest point does not depend on the partition of the
          // mesh.
          if (!cells_at_boundary[i]->is_locally_owned())
            continue;

          unsigned int      n_face_q_points = face_quadrature_formula.size();
          FEFaceValues<dim> fe_face_values(mapping,
                                           fe,
                                           face_quadrature_formula,
                                           update_values |
                                             update_quadrature_points |
                                             update_normal_vectors);
          // Loop over the faces of the cell at the boundary.
          for (int face_id = 0;
               face_id < static_cast<int>(GeometryInfo<dim>::faces_per_cell);
               ++face_id)
            {
              // Find the face at the boundary
              if (cells_at_boundary[i]->face(face_id)->at_boundary())
                {
                  fe_face_values.reinit(cells_at_boundary[i], face_id);
                  // Loop over the quadrature point of the face at the boundary
                  // to store information about the location and normals of the
                  // boundary.
                  for (unsigned int f_q_point = 0; f_q_point < n_face_q_points;
                       ++f_q_point)
                    {
                      Tensor<1, dim> normal_vector =
                        -fe_face_values.normal_vector(f_q_point);
                      BoundaryCellsInfo boundary_information;
                      boundary_information.normal_vector = normal_vector;
                      boundary_information.point_on_boundary =
                        fe_face_values.quadrature_point(f_q_point);
                      boundary_information.boundary_index =
                        cells_at_boundary[i]->face(face_id)->boundary_id();
                      if (is_boundary_excluded(
                            boundary_information.boundary_index))
                        continue;

                      const double level_set = particles[p_i].get_levelset(
                        boundary_information.point_on_boundary);

                      // Keep the point if it is the first one found on this
                      // boundary or if it is closer than the best one so far.
                      const auto [iterator, inserted] =
                        closest_boundary_points.try_emplace(
                          boundary_information.boundary_index,
                          level_set,
                          boundary_information);
                      if (!inserted && level_set < iterator->second.first)
                        iterator->second = {level_set, boundary_information};
                    }
                }
            }
        }

      // Regroup the closest points found by all the processes and keep, for
      // each boundary id, the closest one. If two processes find points at the
      // same distance, the point of the process of lowest rank is kept.
      const auto all_closest_boundary_points =
        Utilities::MPI::all_gather(this->mpi_communicator,
                                   closest_boundary_points);
      closest_boundary_points.clear();
      for (const auto &process_closest_points : all_closest_boundary_points)
        {
          for (const auto &[boundary_id, candidate] : process_closest_points)
            {
              const auto [iterator, inserted] =
                closest_boundary_points.try_emplace(boundary_id, candidate);
              if (!inserted && candidate.first < iterator->second.first)
                iterator->second = candidate;
            }
        }

      boundary_cells[p_i].clear();
      for (const auto &[boundary_id, candidate] : closest_boundary_points)
        boundary_cells[p_i][boundary_id] = candidate.second;
    }
}
template <int dim>
void
IBParticlesDEM<dim>::calculate_pw_contact_force(
  const double               dt_dem,
  std::vector<Tensor<1, 3>> &contact_force,
  std::vector<Tensor<1, 3>> &contact_torque)
{
  ObjectProperties wall_properties;
  wall_properties.object_friction_coefficient =
    parameters->wall_friction_coefficient;
  wall_properties.object_poisson_ratio = parameters->wall_poisson_ratio;
  wall_properties.object_restitution_coefficient =
    parameters->wall_restitution_coefficient;
  wall_properties.object_rolling_friction_coefficient =
    parameters->wall_rolling_friction_coefficient;
  wall_properties.object_youngs_modulus = parameters->wall_youngs_modulus;

  using dealii::numbers::PI;

  // Loop over the particles
  for (auto &particle : dem_particles)
    {
      if (particle.integrate_motion)
        {
          // Defines map with default values.
          std::map<types::boundary_id, DefaultDBL_MAX>    best_dist;
          std::map<types::boundary_id, BoundaryCellsInfo> best_cells;
          // Loop over the point and normal identified as
          // potential contact candidate.
          for (auto boundary_cell_iter =
                 boundary_cells[particle.particle_id].begin();
               boundary_cell_iter != boundary_cells[particle.particle_id].end();
               boundary_cell_iter++)
            {
              // Find the best candidate (the closest point) for each
              // different wall.
              double dist = particle.get_levelset(
                boundary_cell_iter->second.point_on_boundary);

              // Check if the distance is smaller than the best distance.
              // If it is the first time this boundary is encountered, the
              // distance is compared to the default value of the map, which
              // is DBL_MAX
              if (dist <
                  best_dist[boundary_cell_iter->second.boundary_index].value)
                {
                  best_dist[boundary_cell_iter->second.boundary_index].value =
                    dist;
                  best_cells[boundary_cell_iter->second.boundary_index] =
                    boundary_cell_iter->second;
                }
            }

          // Add all the floating walls as contact candidates. Their indices
          // start from 1M (defined in the definition of:
          // lowest_floating_wall_indices). This prevents a floating wall
          // from sharing the same indices as a normal boundary of the
          // domain in the contact candidates list.
          if (floating_walls_parameters)
            {
              for (unsigned int i = 0;
                   i < floating_walls_parameters->points_on_walls.size();
                   ++i)
                {
                  if (floating_walls_parameters->time_start[i] < cfd_time &&
                      floating_walls_parameters->time_end[i] > cfd_time)
                    {
                      BoundaryCellsInfo floating_wall_cell_info;
                      floating_wall_cell_info.point_on_boundary =
                        floating_walls_parameters->points_on_walls[i];
                      floating_wall_cell_info.normal_vector =
                        floating_walls_parameters
                          ->floating_walls_normal_vectors[i];
                      floating_wall_cell_info.boundary_index =
                        lowest_floating_wall_indices + i + 1;
                      best_cells[floating_wall_cell_info.boundary_index] =
                        floating_wall_cell_info;
                    }
                }
            }

          // Do the particle wall contact calculation with the best
          // candidate.
          for (auto best_index_of_face = best_cells.begin();
               best_index_of_face != best_cells.end();
               ++best_index_of_face)
            {
              auto &boundary_cell = best_index_of_face->second;

              auto        boundary_cell_information = boundary_cell;
              ContactInfo contact_info;

              // Check if there is already information on the contact
              // between this particle and this boundary contact point. If
              // not initialize the contact history with 0 values.
              try
                {
                  contact_info = pw_contact_map[particle.particle_id]
                                               [boundary_cell.boundary_index];
                }
              catch (...)
                {
                  for (int d = 0; d < dim; ++d)
                    {
                      contact_info.tangential_displacement[d]      = 0;
                      contact_info.tangential_relative_velocity[d] = 0;
                    }

                  contact_info.normal_overlap           = 0;
                  contact_info.normal_relative_velocity = 0;

                  pw_contact_map[particle.particle_id]
                                [boundary_cell.boundary_index] = contact_info;
                }

              Tensor<1, 3> normal =
                tensor_nd_to_3d(boundary_cell_information.normal_vector);
              auto point_on_boundary =
                boundary_cell_information.point_on_boundary;

              Point<3> particle_position_3d = point_nd_to_3d(particle.position);
              Tensor<1, 3> particle_velocity_3d =
                tensor_nd_to_3d(particle.velocity);

              // Finding the projected vector on the normal vector of the
              // boundary. Here we have used the private function
              // find_projection. Using this projected vector, the
              // particle-wall distance is calculated

              // Create a Rotation matrix from normal to z axis to
              // initialize the plane for contact with the right
              // orientation;
              Tensor<1, 3> rotation_axis;
              double       angle = 0;
              if constexpr (dim == 2)
                {
                  rotation_axis[2] = 1;
                  angle            = std::atan2(-normal[0], normal[1]);
                }
              else
                {
                  angle =
                    std::acos(scalar_product(Tensor<1, 3>({0, 0, 1}), normal) /
                              normal.norm());
                  if (abs(scalar_product(Tensor<1, 3>({0, 0, 1}), normal)) !=
                      normal.norm())
                    {
                      rotation_axis =
                        cross_product_3d(Tensor<1, 3>({0, 0, 1}), normal);
                      rotation_axis = rotation_axis / rotation_axis.norm();
                    }
                  else
                    {
                      rotation_axis = Tensor<1, 3>({0, 1, 0});
                    }
                }
              Tensor<2, 3> rotation_matrix =
                Physics::Transformations::Rotations::rotation_matrix_3d(
                  rotation_axis, angle);
              Tensor<1, 3> orientation =
                particle.shape->rotation_matrix_to_xyz_angles(rotation_matrix);

              std::shared_ptr<Shape<dim>> contact_plane =
                std::make_shared<Plane<dim>>(point_on_boundary, orientation);
              contact_plane->set_position(point_on_boundary);
              contact_plane->set_orientation(orientation);


              std::vector<Point<dim>> contact_point_candidate;
              auto                    iterator =
                previous_wall_contact_point[particle.particle_id].find(
                  boundary_cell.boundary_index);
              if (iterator !=
                  previous_wall_contact_point[particle.particle_id].end())
                {
                  contact_point_candidate.push_back(iterator->second);
                }
              else
                {
                  contact_point_candidate.push_back(point_on_boundary);
                }
              // Use the last contact point as an initial guess if the level
              // set is smaller than the wall initial guess. Find the normal
              // overlap
              auto contact_state =
                particle.shape->distance_to_shape(*contact_plane,
                                                  contact_point_candidate);
              double   normal_overlap = -std::get<double>(contact_state);
              Point<3> contact_point =
                point_nd_to_3d(std::get<Point<dim>>(contact_state));
              // The shape distance routine returns the wall-to-particle
              // normal. Flip it so the normal points from the particle toward
              // the wall, consistent with the contact model.
              Tensor<1, 3> contact_normal = -normal;


              // Keep the last contact point as an initial guess for the
              // next contact point.
              previous_wall_contact_point[particle.particle_id]
                                         [boundary_cell.boundary_index] =
                                           std::get<Point<dim>>(contact_state);

              if (normal_overlap > 0)
                {
                  // Evaluates the curvature radius at the
                  // contact point.
                  double contact_radius_particle_one;

                  if (parameters->approximate_radius_for_contact)
                    {
                      contact_radius_particle_one = particle.radius;
                    }
                  else
                    {
                      contact_radius_particle_one =
                        particle.shape->local_curvature_radius(
                          std::get<Point<dim>>(contact_state));
                    }
                  // Do the calculation to evaluate the particle wall
                  // contact force.
                  contact_info.normal_overlap = normal_overlap;

                  Tensor<1, 3> normal_force;
                  Tensor<1, 3> tangential_force;
                  Tensor<1, 3> tangential_torque;
                  Tensor<1, 3> rolling_resistance_torque;
                  Tensor<1, 3> wall_velocity;
                  Tensor<1, 3> wall_angular_velocity;
                  Point<dim>   wall_rotation_axis_point;

                  get_wall_motion(boundary_cell.boundary_index,
                                  point_on_boundary,
                                  wall_velocity,
                                  wall_angular_velocity,
                                  wall_rotation_axis_point);

                  pw_contact_map[particle.particle_id]
                                [boundary_cell.boundary_index]
                                  .normal_overlap = normal_overlap;
                  pw_contact_map[particle.particle_id]
                                [boundary_cell.boundary_index]
                                  .normal_vector = normal;

                  ObjectProperties particle_properties;
                  particle_properties.object_friction_coefficient =
                    particle.friction_coefficient;
                  particle_properties.object_mass = particle.mass;
                  particle_properties.object_poisson_ratio =
                    particle.poisson_ratio;
                  particle_properties.object_radius =
                    contact_radius_particle_one;
                  particle_properties.object_restitution_coefficient =
                    particle.restitution_coefficient;
                  particle_properties.object_rolling_friction_coefficient =
                    particle.rolling_friction_coefficient;
                  particle_properties.object_youngs_modulus =
                    particle.youngs_modulus;

                  // Wall mass is 100 times higher than
                  // the particles that contact it.
                  wall_properties.object_mass = particle.mass * 100;
                  // Wall curvature radius is 100 times higher than
                  // the particle that contacts it.
                  wall_properties.object_radius = particle.radius * 100;

                  calculate_force_model(normal_overlap,
                                        contact_info,
                                        contact_point,
                                        contact_normal,
                                        normal_force,
                                        tangential_force,
                                        rolling_resistance_torque,
                                        particle.position,
                                        particle_velocity_3d,
                                        particle.omega,
                                        particle_properties,
                                        wall_rotation_axis_point,
                                        wall_velocity,
                                        wall_angular_velocity,
                                        wall_properties,
                                        dt_dem);

                  // Updating the force of particles in the particle handler
                  contact_force[particle.particle_id] -=
                    (normal_force + tangential_force);
                  // Updating the torque acting on particles
                  contact_torque[particle.particle_id] +=
                    tangential_torque + rolling_resistance_torque +
                    cross_product_3d((contact_point - particle_position_3d),
                                     -(normal_force + tangential_force));
                }
              else
                {
                  // Set to 0 the tangential displacement if the particle is not
                  // in contact with the wall anymore.
                  for (int d = 0; d < dim; ++d)
                    {
                      contact_info.tangential_displacement[d]          = 0.;
                      contact_info.rolling_resistance_spring_torque[d] = 0.;
                    }
                }
            }
        }
    }
}
template <int dim>
void
IBParticlesDEM<dim>::calculate_pw_lubrication_force(
  const double /*dt_dem*/,
  const double               h_max,
  const double               h_min,
  const double               mu,
  std::vector<Tensor<1, 3>> &lubrication_force,
  std::vector<Tensor<1, 3>> & /*lubrication_torque*/)
{
  using dealii::numbers::PI;

  // Loop over the particles
  for (auto &particle : dem_particles)
    {
      if (particle.integrate_motion)
        {
          // Defines map with default values.
          std::map<types::boundary_id, DefaultDBL_MAX>    best_dist;
          std::map<types::boundary_id, BoundaryCellsInfo> best_cells;
          // For each particle loop over the point and normal identified as
          // potential contact candidate.
          for (auto boundary_cell_iter =
                 boundary_cells[particle.particle_id].begin();
               boundary_cell_iter != boundary_cells[particle.particle_id].end();
               boundary_cell_iter++)
            {
              // Find the best candidate (the closest point) for each
              // different wall.

              double dist = particle.get_levelset(
                boundary_cell_iter->second.point_on_boundary);

              // Check if the distance is smaller than the best distance.
              // If it is the first time this boundary is encountered, the
              // distance is compared to the default value of the map, which
              // is DBL_MAX
              if (dist <
                  best_dist[boundary_cell_iter->second.boundary_index].value)
                {
                  best_dist[boundary_cell_iter->second.boundary_index].value =
                    dist;
                  best_cells[boundary_cell_iter->second.boundary_index] =
                    boundary_cell_iter->second;
                }
            }

          // Add all the floating walls as contact candidates. Their indices
          // start from 1M (defined in the definition of:
          // lowest_floating_wall_indices). This prevents a floating wall
          // from sharing the same indices as a normal boundary of the
          // domain in the contact candidates list.
          if (floating_walls_parameters)
            {
              for (unsigned int i = 0;
                   i < floating_walls_parameters->points_on_walls.size();
                   ++i)
                {
                  if (floating_walls_parameters->time_start[i] < cfd_time &&
                      floating_walls_parameters->time_end[i] > cfd_time)
                    {
                      BoundaryCellsInfo floating_wall_cell_info;
                      floating_wall_cell_info.point_on_boundary =
                        floating_walls_parameters->points_on_walls[i];
                      floating_wall_cell_info.normal_vector =
                        floating_walls_parameters
                          ->floating_walls_normal_vectors[i];
                      floating_wall_cell_info.boundary_index =
                        lowest_floating_wall_indices + i + 1;
                      best_cells[floating_wall_cell_info.boundary_index] =
                        floating_wall_cell_info;
                    }
                }
            }

          // Do the particle wall contact calculation with the best
          // candidate.
          for (auto best_index_of_face = best_cells.begin();
               best_index_of_face != best_cells.end();
               ++best_index_of_face)
            {
              auto &boundary_cell = best_index_of_face->second;

              auto         boundary_cell_information = boundary_cell;
              Tensor<1, 3> normal =
                tensor_nd_to_3d(boundary_cell_information.normal_vector);
              auto point_on_boundary =
                boundary_cell_information.point_on_boundary;
              Tensor<1, 3> wall_velocity;
              Tensor<1, 3> wall_angular_velocity;
              Point<dim>   wall_rotation_axis_point;

              get_wall_motion(boundary_cell.boundary_index,
                              point_on_boundary,
                              wall_velocity,
                              wall_angular_velocity,
                              wall_rotation_axis_point);
              Tensor<1, 3> wall_velocity_at_point =
                wall_velocity +
                cross_product_3d(wall_angular_velocity,
                                 point_nd_to_3d(point_on_boundary) -
                                   point_nd_to_3d(wall_rotation_axis_point));

              // Calculation of gap
              Point<3> particle_position_3d = point_nd_to_3d(particle.position);
              Point<3> point_on_boundary_3d = point_nd_to_3d(point_on_boundary);

              Tensor<1, 3> point_to_particle_vector =
                particle_position_3d - point_on_boundary_3d;

              // Finding the projected vector on the normal vector of the
              // boundary. Here we have used the private function
              // find_projection. Using this projected vector, the
              // particle-wall distance is calculated.
              Tensor<1, 3> projected_vector =
                ((point_to_particle_vector * normal) / (normal.norm_square())) *
                normal;

              const double gap = (projected_vector.norm()) - particle.radius;

              if (gap > 0 and gap < h_max)
                // This means that the particles is very close to the wall
                // but not in contact
                {
                  // Unit vector from the wall to the particle. Its norm is
                  // not zero since the gap is positive. The radial velocity
                  // is positive when the particle approaches the wall.
                  const Tensor<1, 3> unit_radial_vector =
                    projected_vector / projected_vector.norm();
                  const double radial_velocity =
                    scalar_product(unit_radial_vector,
                                   wall_velocity_at_point - particle.velocity);

                  // Evaluate the force. The wall is a particle of infinite
                  // diameter, so the effective diameter is the diameter of
                  // the particle and the force is 6 pi mu R^2 U / h. The
                  // 1/h_max term makes the force vanish at the end of the
                  // lubrication range. Below h_min, the force fades linearly
                  // to zero at contact, as for a pair of particles, so that
                  // it is continuous there; see lubrication_gap_factor.
                  const double       effective_diameter = 2. * particle.radius;
                  const Tensor<1, 3> f_lub =
                    1.5 * PI * mu * effective_diameter * effective_diameter *
                    lubrication_gap_factor(gap, h_min, h_max) *
                    radial_velocity * unit_radial_vector;

                  // A particle can be close to several walls: the force of
                  // each wall is added.
                  lubrication_force[particle.particle_id] += f_lub;
                }
            }
        }
    }
}


template <int dim>
void
IBParticlesDEM<dim>::calculate_force_model(
  const double           normal_overlap,
  ContactInfo           &contact_info,
  Point<3>              &contact_point,
  Tensor<1, 3>          &contact_normal,
  Tensor<1, 3>          &normal_force,
  Tensor<1, 3>          &tangential_force,
  Tensor<1, 3>          &rolling_resistance_torque,
  Point<dim>            &particle_one_position,
  Tensor<1, 3>          &particle_one_velocity,
  Tensor<1, 3>          &particle_one_omega,
  const ObjectProperties particle_one_properties,
  Point<dim>            &particle_two_position,
  Tensor<1, 3>          &particle_two_velocity,
  Tensor<1, 3>          &particle_two_omega,
  const ObjectProperties particle_two_properties,
  const double           dt)
{
  double effective_youngs_modulus;
  double effective_shear_modulus;
  double effective_coefficient_of_restitution;
  double effective_coefficient_of_friction;
  double effective_coefficient_of_rolling_friction;
  double model_parameter_beta;

  // Define local variables which will be used within the contact calculation
  //  Namely: normal and tangential contact forces, tangential and rolling
  //  torques, normal unit vector of the contact and contact relative velocity
  //  in the normal direction
  Tensor<1, 3> normal_unit_vector;
  double       normal_relative_velocity_value;
  Tensor<1, 3> tangential_relative_velocity;

  // DEM::PropertiesIndex::type is the first (0) property of particles in the
  // DEM solver. For the IB particles, the first property is ID. For force and
  // torque calculations, we need pairwise properties (such as effective
  // Young's modulus, effective coefficient of restitution, etc.) We rewrite
  // these pairwise properties by using the ID of IB particles (using
  // DEM::PropertiesIndex::type) and use them in force calculations.

  effective_youngs_modulus =
    (particle_one_properties.object_youngs_modulus *
     particle_two_properties.object_youngs_modulus) /
    ((particle_two_properties.object_youngs_modulus *
      (1.0 - particle_one_properties.object_poisson_ratio *
               particle_one_properties.object_poisson_ratio)) +
     (particle_one_properties.object_youngs_modulus *
      (1.0 - particle_two_properties.object_poisson_ratio *
               particle_two_properties.object_poisson_ratio)) +
     DBL_MIN);

  effective_shear_modulus =
    (particle_one_properties.object_youngs_modulus *
     particle_two_properties.object_youngs_modulus) /
    (2.0 * ((particle_two_properties.object_youngs_modulus *
             (2.0 - particle_one_properties.object_poisson_ratio) *
             (1.0 + particle_one_properties.object_poisson_ratio)) +
            (particle_one_properties.object_youngs_modulus *
             (2.0 - particle_two_properties.object_poisson_ratio) *
             (1.0 + particle_two_properties.object_poisson_ratio))) +
     DBL_MIN);

  effective_coefficient_of_restitution =
    harmonic_mean(particle_one_properties.object_restitution_coefficient,
                  particle_two_properties.object_restitution_coefficient);
  effective_coefficient_of_friction =
    harmonic_mean(particle_one_properties.object_friction_coefficient,
                  particle_two_properties.object_friction_coefficient);
  effective_coefficient_of_rolling_friction =
    harmonic_mean(particle_one_properties.object_rolling_friction_coefficient,
                  particle_two_properties.object_rolling_friction_coefficient);

  const double restitution_coefficient_particle_log =
    std::log(effective_coefficient_of_restitution);

  model_parameter_beta = restitution_coefficient_particle_log /
                         sqrt(restitution_coefficient_particle_log *
                                restitution_coefficient_particle_log +
                              9.8696);

  // Since the normal overlap is already calculated we update
  // this element of the container here. The rest of information
  // are updated using the following function

  ////////////// Contact info ////////////////

  // Calculation of the normal unit contact vector
  normal_unit_vector = contact_normal;
  if (periodic_offset.norm_square() != 0.)
    {
      contact_info.normal_vector  = contact_normal;
      contact_info.normal_overlap = normal_overlap;
      contact_info.contact_point  = contact_point;
    }

  // Defining relative contact velocity
  Tensor<1, 3> contact_relative_velocity;

  // Assigning velocities and angular velocities of particles
  Tensor<1, 3> velocity_of_particle_one_at_contact_point =
    particle_one_velocity +
    cross_product_3d(particle_one_omega,
                     (contact_point - point_nd_to_3d(particle_one_position)));

  Tensor<1, 3> velocity_of_particle_two_at_contact_point =
    particle_two_velocity +
    cross_product_3d(particle_two_omega,
                     (contact_point - point_nd_to_3d(particle_two_position)));
  contact_relative_velocity = (velocity_of_particle_one_at_contact_point -
                               velocity_of_particle_two_at_contact_point);

  // Calculation of normal relative velocity. Note that in the
  // following line the product acts as inner product since both
  // sides are vectors, while in the second line the product is
  // scalar and vector product
  normal_relative_velocity_value =
    contact_relative_velocity * normal_unit_vector;

  // Calculation of tangential relative velocity
  // v_rt = v_ij - (v_ij⋅n_ij)*n_ij
  tangential_relative_velocity =
    contact_relative_velocity -
    (normal_relative_velocity_value * normal_unit_vector);

  // Calculation of new tangential_displacement, since this value is
  // history-dependent it needs the value at previous time step
  // This variable is the main reason that we have iterations over
  // two different vectors : tangential_displacement of the particles
  // which were already in contact needs to be
  // modified using its history, while the tangential_displacements of
  // new particles are equal to zero
  // delta_t_new = delta_t_old + v_rt*dt
  contact_info.tangential_relative_velocity.push_back(
    tangential_relative_velocity);
  contact_info.tangential_displacement += tangential_relative_velocity * dt;
  // Approach speed of the surfaces, used by the callers to estimate when they
  // touched (see contact_onset_duration).
  contact_info.normal_relative_velocity = normal_relative_velocity_value;
  if (periodic_offset.norm_square() != 0.)
    contact_info.tangential_displacement -=
      (contact_info.tangential_displacement * normal_unit_vector) *
      normal_unit_vector;

  ///////////// Hertz contact force model ////////////////
  // Calculation of effective radius and mass
  double effective_mass =
    (particle_one_properties.object_mass *
     particle_two_properties.object_mass) /
    (particle_one_properties.object_mass + particle_two_properties.object_mass);
  double effective_radius = (particle_one_properties.object_radius *
                             particle_two_properties.object_radius) /
                            ((particle_one_properties.object_radius +
                              particle_two_properties.object_radius));

  const double radius_times_overlap_sqrt =
    sqrt(effective_radius * normal_overlap);
  const double model_parameter_sn =
    2 * effective_youngs_modulus * radius_times_overlap_sqrt;

  // Calculation of normal and tangential spring and dashpot constants
  // using particle properties
  double normal_spring_constant = 0.66665 * model_parameter_sn;
  double normal_damping_constant =
    -1.8257 * model_parameter_beta * sqrt(model_parameter_sn * effective_mass);
  double tangential_spring_constant =
    8.0 * effective_shear_modulus * radius_times_overlap_sqrt + DBL_MIN;

  // Calculation of normal force using spring and dashpot normal forces
  normal_force =
    ((normal_spring_constant * normal_overlap) * normal_unit_vector) +
    ((normal_damping_constant * normal_relative_velocity_value) *
     normal_unit_vector);

  // Calculation of tangential force using spring and dashpot tangential
  // forces. Since we need dashpot tangential force in the gross sliding
  // again, we define it as a separate variable
  tangential_force =
    tangential_spring_constant * contact_info.tangential_displacement;

  double coulomb_threshold =
    effective_coefficient_of_friction * normal_force.norm();

  if (periodic_offset.norm_square() != 0.)
    {
      contact_info.tangential_displacement_limit =
        coulomb_threshold / tangential_spring_constant;
      contact_info.limit_tangential_history();
    }

  // Check for gross sliding
  if (tangential_force.norm() > coulomb_threshold)
    {
      // Gross sliding occurs and the tangential displacement and tangential
      // force are limited to Coulomb's criterion
      tangential_force =
        coulomb_threshold *
        (tangential_force / (tangential_force.norm() + DBL_MIN));
    }

  // For calculation of rolling resistance torque, we need to obtain
  // omega_ij using rotational velocities of particles one and two
  Tensor<1, 3> omega_ij           = particle_one_omega - particle_two_omega;
  Tensor<1, 3> omega_ij_direction = omega_ij / (omega_ij.norm() + DBL_MIN);

  // Calculation of the linear rolling resistance torque
  rolling_resistance_torque =
    (-effective_coefficient_of_rolling_friction * effective_radius *
     normal_force.norm() * omega_ij_direction);
}

template <int dim>
void
IBParticlesDEM<dim>::integrate_particles_motion(const double dt,
                                                const double h_max,
                                                const double h_min,
                                                const double rho,
                                                const double mu)
{
  // Initialize local containers and physical variables
  using dealii::numbers::PI;
  double dt_dem = dt / parameters->coupling_frequency;

  std::vector<Tensor<1, 3>> contact_force(dem_particles.size());
  std::vector<Tensor<1, 3>> contact_wall_force(dem_particles.size());
  std::vector<Tensor<1, 3>> contact_torque(dem_particles.size());
  std::vector<Tensor<1, 3>> contact_wall_torque(dem_particles.size());
  std::vector<Tensor<1, 3>> current_fluid_force(dem_particles.size());
  std::vector<Tensor<1, 3>> current_fluid_torque(dem_particles.size());
  std::vector<Tensor<1, 3>> lubrication_force(dem_particles.size());
  std::vector<Tensor<1, 3>> lubrication_torque(dem_particles.size());
  std::vector<Tensor<1, 3>> lubrication_wall_force(dem_particles.size());
  std::vector<Tensor<1, 3>> lubrication_wall_torque(dem_particles.size());

  std::vector<Tensor<1, 3>> velocity(dem_particles.size());
  std::vector<Point<dim>>   position(dem_particles.size());

  // Local time for the dem step.
  double t = 0;
  // The gravitational acceleration at the position of each particle.
  std::vector<Tensor<1, 3>> g(dem_particles.size());
  this->parameters->f_gravity->set_time(cfd_time + dt);
  // The gravitational force on the particle.
  Tensor<1, 3> gravity;
  // Reset the previous particle contact point list
  previous_wall_contact_point.clear();
  previous_particle_particle_contact_point.clear();

  // Initialize the particles
  for (unsigned int p_i = 0; p_i < dem_particles.size(); ++p_i)
    {
      dem_particles[p_i].position = dem_particles[p_i].previous_positions[0];
      dem_particles[p_i].velocity = dem_particles[p_i].previous_velocity[0];
      dem_particles[p_i].omega    = dem_particles[p_i].previous_omega[0];
      dem_particles[p_i].orientation =
        dem_particles[p_i].previous_orientation[0];
      dem_particles[p_i].impulsion               = 0;
      dem_particles[p_i].omega_impulsion         = 0;
      dem_particles[p_i].contact_impulsion       = 0;
      dem_particles[p_i].omega_contact_impulsion = 0;
      dem_particles[p_i].solid_contact           = false;
      // Initialized the gravity at the particle position.
      g[p_i][0] =
        this->parameters->f_gravity->value(dem_particles[p_i].position, 0);
      g[p_i][1] =
        this->parameters->f_gravity->value(dem_particles[p_i].position, 1);
      if (dim == 3)
        g[p_i][2] =
          this->parameters->f_gravity->value(dem_particles[p_i].position, 2);
      dem_particles[p_i].set_position(dem_particles[p_i].position);
      dem_particles[p_i].set_orientation(dem_particles[p_i].orientation);
    }

  // Integrate with the sub_time_step
  while (t + 0.5 * dt_dem < dt)
    {
      // Initialize vector to contain the RK 4 step
      std::vector<Tensor<1, 3>> last_velocity;
      std::vector<Point<dim>>   last_position;
      std::vector<Tensor<1, 3>> last_omega;
      std::vector<Tensor<2, 3>> last_orientation_matrix;
      auto                      last_pp_contact_info = pp_contact_map;
      auto                      last_pw_contact_info = pw_contact_map;

      last_velocity           = std::vector<Tensor<1, 3>>(dem_particles.size());
      last_position           = std::vector<Point<dim>>(dem_particles.size());
      last_omega              = std::vector<Tensor<1, 3>>(dem_particles.size());
      last_orientation_matrix = std::vector<Tensor<2, 3>>(dem_particles.size());

      std::vector<std::vector<Tensor<1, 3>>> k_velocity =
        std::vector<std::vector<Tensor<1, 3>>>(dem_particles.size(),
                                               std::vector<Tensor<1, 3>>(4));
      std::vector<std::vector<Tensor<1, dim>>> k_position =
        std::vector<std::vector<Tensor<1, dim>>>(
          dem_particles.size(), std::vector<Tensor<1, dim>>(4));
      std::vector<std::vector<Tensor<1, 3>>> k_omega =
        std::vector<std::vector<Tensor<1, 3>>>(dem_particles.size(),
                                               std::vector<Tensor<1, 3>>(4));
      std::vector<std::vector<Tensor<1, 3>>> k_orientation =
        std::vector<std::vector<Tensor<1, 3>>>(dem_particles.size(),
                                               std::vector<Tensor<1, 3>>(4));
      std::vector<std::vector<Tensor<1, 3>>> k_impulsion =
        std::vector<std::vector<Tensor<1, 3>>>(dem_particles.size(),
                                               std::vector<Tensor<1, 3>>(4));
      std::vector<std::vector<Tensor<1, 3>>> k_omega_impulsion =
        std::vector<std::vector<Tensor<1, 3>>>(dem_particles.size(),
                                               std::vector<Tensor<1, 3>>(4));
      std::vector<std::vector<Tensor<1, 3>>> k_contact_impulsion =
        std::vector<std::vector<Tensor<1, 3>>>(dem_particles.size(),
                                               std::vector<Tensor<1, 3>>(4));
      std::vector<std::vector<Tensor<1, 3>>> k_omega_contact_impulsion =
        std::vector<std::vector<Tensor<1, 3>>>(dem_particles.size(),
                                               std::vector<Tensor<1, 3>>(4));

      // Solve each of the 4 step of the RK4 method
      for (unsigned int step = 0; step < 4; ++step)
        {
          std::ranges::fill(current_fluid_force, 0);
          std::ranges::fill(current_fluid_torque, 0);
          std::ranges::fill(contact_torque, 0);
          std::ranges::fill(contact_force, 0);
          std::ranges::fill(contact_wall_force, 0);
          std::ranges::fill(contact_wall_torque, 0);
          std::ranges::fill(lubrication_force, 0);
          std::ranges::fill(lubrication_torque, 0);
          std::ranges::fill(lubrication_wall_force, 0);
          std::ranges::fill(lubrication_wall_torque, 0);

          // Time step used by the contact models to increment the tangential
          // displacement at this stage.
          const double contact_dt = (step == 3) ? dt_dem : 0.5 * dt_dem;

          // Time, from the start of the sub-step, of the next stage of the RK4
          // scheme: the second and third stages are evaluated at the middle of
          // the sub-step and the fourth one at its end.
          const double next_stage_dt = (step < 2) ? 0.5 * dt_dem : dt_dem;

          // The contact candidates are not searched again here. They are
          // searched at the start of the CFD time step, within a radius much
          // larger than the distance a particle travels in one time step, and
          // the periodic image of each pair is selected again at every force
          // evaluation, so a seam crossing within the sub-steps is handled.

          // Calculate particle-particle and particle-wall contact force
          calculate_pp_contact_force(contact_dt, contact_force, contact_torque);
          calculate_pw_contact_force(contact_dt,
                                     contact_wall_force,
                                     contact_wall_torque);

          if (parameters->enable_lubrication_force)
            {
              calculate_pp_lubrication_force(contact_dt,
                                             h_max,
                                             h_min,
                                             mu,
                                             lubrication_force,
                                             lubrication_torque);
              calculate_pw_lubrication_force(contact_dt,
                                             h_max,
                                             h_min,
                                             mu,
                                             lubrication_wall_force,
                                             lubrication_wall_torque);
            }

          for (unsigned int p_i = 0; p_i < dem_particles.size(); ++p_i)
            {
              if (dem_particles[p_i].integrate_motion)
                {
                  if (step == 0)
                    {
                      last_velocity[p_i] = dem_particles[p_i].velocity;
                      last_position[p_i] = dem_particles[p_i].position;
                      last_omega[p_i]    = dem_particles[p_i].omega;
                      last_orientation_matrix[p_i] =
                        dem_particles[p_i].rotation_matrix;
                    }

                  gravity = g[p_i] * (dem_particles[p_i].mass -
                                      dem_particles[p_i].volume * rho);

                  // We consider only the force at t+dt so the scheme is
                  // consistent to a BDFn scheme on the fluid side. If there is
                  // no contact.
                  current_fluid_force[p_i]  = dem_particles[p_i].fluid_forces;
                  current_fluid_torque[p_i] = dem_particles[p_i].fluid_torque;

                  // Store each rk step of the variable we integrate in its
                  // respective vector.
                  k_velocity[p_i][step] =
                    (current_fluid_force[p_i] + contact_force[p_i] +
                     contact_wall_force[p_i] + gravity +
                     lubrication_force[p_i] + lubrication_wall_force[p_i]) /
                    dem_particles[p_i].mass;

                  for (int d = 0; d < dim; ++d)
                    {
                      k_position[p_i][step][d] = dem_particles[p_i].velocity[d];
                    }
                  k_impulsion[p_i][step] =
                    current_fluid_force[p_i] + gravity +
                    contact_wall_force[p_i] + contact_force[p_i] +
                    lubrication_force[p_i] + lubrication_wall_force[p_i];

                  k_contact_impulsion[p_i][step] =
                    contact_wall_force[p_i] + contact_force[p_i] +
                    lubrication_force[p_i] + lubrication_wall_force[p_i];

                  // The contact models only add a force when the particles
                  // overlap, so any contribution flags a solid contact.
                  if (contact_force[p_i].norm_square() > 0. ||
                      contact_wall_force[p_i].norm_square() > 0. ||
                      contact_torque[p_i].norm_square() > 0. ||
                      contact_wall_torque[p_i].norm_square() > 0.)
                    dem_particles[p_i].solid_contact = true;

                  dem_particles[p_i].velocity =
                    last_velocity[p_i] + k_velocity[p_i][step] * next_stage_dt;

                  for (int d = 0; d < dim; ++d)
                    {
                      dem_particles[p_i].position[d] =
                        last_position[p_i][d] +
                        k_position[p_i][step][d] * next_stage_dt;
                    }
                  dem_particles[p_i].set_position(dem_particles[p_i].position);

                  // Calculate torque in particle frame of reference.
                  Tensor<1, 3> total_torque =
                    dem_particles[p_i].rotation_matrix *
                    (current_fluid_torque[p_i] + contact_torque[p_i] +
                     contact_wall_torque[p_i]);

                  // Calculate angular acceleration in particle frame
                  Tensor<1, 3> angular_velocity_in_particle_frame =
                    dem_particles[p_i].rotation_matrix *
                    dem_particles[p_i].omega;
                  Tensor<1, 3> angular_acceleration_in_particle_frame;
                  angular_acceleration_in_particle_frame[0] =
                    (total_torque[0] -
                     (dem_particles[p_i].inertia[2][2] -
                      dem_particles[p_i].inertia[1][1]) *
                       angular_velocity_in_particle_frame[2] *
                       angular_velocity_in_particle_frame[1]) /
                    dem_particles[p_i].inertia[0][0];
                  angular_acceleration_in_particle_frame[1] =
                    (total_torque[1] -
                     (dem_particles[p_i].inertia[0][0] -
                      dem_particles[p_i].inertia[2][2]) *
                       angular_velocity_in_particle_frame[2] *
                       angular_velocity_in_particle_frame[0]) /
                    dem_particles[p_i].inertia[1][1];
                  angular_acceleration_in_particle_frame[2] =
                    (total_torque[2] -
                     (dem_particles[p_i].inertia[1][1] -
                      dem_particles[p_i].inertia[0][0]) *
                       angular_velocity_in_particle_frame[0] *
                       angular_velocity_in_particle_frame[1]) /
                    dem_particles[p_i].inertia[2][2];
                  // Rotate angular acceleration in world frame
                  k_omega[p_i][step] =
                    invert(dem_particles[p_i].rotation_matrix) *
                    angular_acceleration_in_particle_frame;

                  // Store the rk4 step of the angular contact impulsion
                  k_omega_impulsion[p_i][step] = current_fluid_torque[p_i] +
                                                 contact_torque[p_i] +
                                                 contact_wall_torque[p_i];

                  k_omega_contact_impulsion[p_i][step] =
                    contact_torque[p_i] + contact_wall_torque[p_i];
                  // The derivative of the orientation at this stage is the
                  // angular velocity of this stage. It must be stored before
                  // the angular velocity is advanced to the next stage.
                  k_orientation[p_i][step] = dem_particles[p_i].omega;

                  // Integrate the relevant state Variable for the next RK step.
                  dem_particles[p_i].omega =
                    last_omega[p_i] + k_omega[p_i][step] * next_stage_dt;
                  Tensor<2, 3> new_rotation_matrix;
                  if (k_orientation[p_i][step].norm() > 0)
                    {
                      new_rotation_matrix =
                        Physics::Transformations::Rotations::rotation_matrix_3d(
                          k_orientation[p_i][step] /
                            k_orientation[p_i][step].norm(),
                          k_orientation[p_i][step].norm() * next_stage_dt) *
                        last_orientation_matrix[p_i];
                      dem_particles[p_i].orientation =
                        dem_particles[p_i].shape->rotation_matrix_to_xyz_angles(
                          new_rotation_matrix);
                    }
                  // set the orientation which also update the orientation and
                  // rotation matrix of the shape.
                  dem_particles[p_i].set_orientation(
                    dem_particles[p_i].orientation);
                }
              else
                {
                  if (parameters->load_particles_from_file == false)
                    {
                      dem_particles[p_i].f_position->set_time(cfd_time + t +
                                                              next_stage_dt);
                      dem_particles[p_i].f_velocity->set_time(cfd_time + t +
                                                              next_stage_dt);
                      dem_particles[p_i].f_omega->set_time(cfd_time + t +
                                                           next_stage_dt);
                      dem_particles[p_i].f_orientation->set_time(cfd_time + t +
                                                                 next_stage_dt);

                      dem_particles[p_i].position[0] =
                        dem_particles[p_i].f_position->value(
                          dem_particles[p_i].position, 0);
                      dem_particles[p_i].position[1] =
                        dem_particles[p_i].f_position->value(
                          dem_particles[p_i].position, 1);
                      dem_particles[p_i].velocity[0] =
                        dem_particles[p_i].f_velocity->value(
                          dem_particles[p_i].position, 0);
                      dem_particles[p_i].velocity[1] =
                        dem_particles[p_i].f_velocity->value(
                          dem_particles[p_i].position, 1);
                      dem_particles[p_i].omega[0] =
                        dem_particles[p_i].f_omega->value(
                          dem_particles[p_i].position, 0);
                      dem_particles[p_i].omega[1] =
                        dem_particles[p_i].f_omega->value(
                          dem_particles[p_i].position, 1);
                      dem_particles[p_i].omega[2] =
                        dem_particles[p_i].f_omega->value(
                          dem_particles[p_i].position, 2);
                      dem_particles[p_i].orientation[0] =
                        dem_particles[p_i].f_orientation->value(
                          dem_particles[p_i].position, 0);
                      dem_particles[p_i].orientation[1] =
                        dem_particles[p_i].f_orientation->value(
                          dem_particles[p_i].position, 1);
                      dem_particles[p_i].orientation[2] =
                        dem_particles[p_i].f_orientation->value(
                          dem_particles[p_i].position, 2);
                      if (dim == 3)
                        {
                          dem_particles[p_i].position[2] =
                            dem_particles[p_i].f_position->value(
                              dem_particles[p_i].position, 2);
                          dem_particles[p_i].velocity[2] =
                            dem_particles[p_i].f_velocity->value(
                              dem_particles[p_i].position, 2);
                        }
                    }
                  else
                    {
                      // The velocity and angular velocity of a particle loaded
                      // from a file are constant. Its state at the next stage
                      // is computed from its state at the start of the CFD
                      // time step.
                      const double elapsed_time = t + next_stage_dt;
                      for (int d = 0; d < dim; ++d)
                        {
                          dem_particles[p_i].position[d] =
                            dem_particles[p_i].previous_positions[0][d] +
                            dem_particles[p_i].velocity[d] * elapsed_time;
                        }
                      dem_particles[p_i].orientation =
                        dem_particles[p_i].previous_orientation[0] +
                        dem_particles[p_i].omega * elapsed_time;
                    }
                  dem_particles[p_i].set_position(dem_particles[p_i].position);
                  dem_particles[p_i].set_orientation(
                    dem_particles[p_i].orientation);
                }
            }
          // reset the contact overlap for the next RK step.
          for (auto it = pw_contact_map.begin(); it != pw_contact_map.end();
               it++)
            {
              unsigned int particle_id = it->first;
              for (auto it2 = it->second.begin(); it2 != it->second.end();
                   it2++)
                {
                  unsigned int wall_id      = it2->first;
                  auto         contact_info = it2->second;
                  // Check if all 4 of the RK steps are in the contact info. If
                  // it is not the case, this means this is a new contact, or
                  // the contact ended. In this case, we simply take the last RK
                  // step registered as the derivative for the integration.
                  if (last_pw_contact_info.find(particle_id) !=
                      last_pw_contact_info.end())
                    {
                      auto previous_contact_info_iterator =
                        last_pw_contact_info.find(particle_id)
                          ->second.find(wall_id);
                      if (previous_contact_info_iterator !=
                          last_pw_contact_info.find(particle_id)->second.end())
                        {
                          contact_info.tangential_displacement =
                            previous_contact_info_iterator->second
                              .tangential_displacement;
                        }
                      else
                        {
                          contact_info.tangential_displacement = 0;
                        }
                    }
                  else
                    {
                      // one of the map is empty and we try to acces it.
                      contact_info.tangential_displacement = 0;
                    }
                }
            }

          if (periodic_offset.norm_square() != 0.)
            for (auto it = pp_contact_map.begin(); it != pp_contact_map.end();
                 it++)
              {
                unsigned int particle_one_id = it->first;
                for (auto it2 = it->second.begin(); it2 != it->second.end();
                     it2++)
                  {
                    unsigned int particle_two_id = it2->first;
                    auto        &contact_info    = it2->second;
                    // Check if all 4 of the RK steps are in the contact info.
                    // If it is not the case, this means this is a new contact,
                    // or the contact ended. In this case, we simply take the
                    // last RK step registered as the derivative for the
                    // integration.
                    if (last_pp_contact_info.find(particle_one_id) !=
                        last_pp_contact_info.end())
                      {
                        auto previous_contact_info_iterator =
                          last_pp_contact_info.find(particle_one_id)
                            ->second.find(particle_two_id);
                        if (previous_contact_info_iterator !=
                            last_pp_contact_info.find(particle_one_id)
                              ->second.end())
                          {
                            contact_info.tangential_displacement =
                              previous_contact_info_iterator->second
                                .tangential_displacement;
                          }
                        else
                          {
                            contact_info.tangential_displacement = 0;
                          }
                      }
                    else
                      {
                        contact_info.tangential_displacement = 0;
                      }
                  }
              }
        }

      for (unsigned int p_i = 0; p_i < dem_particles.size(); ++p_i)
        {
          if (dem_particles[p_i].integrate_motion)
            {
              // Define the integral by combining each of the RK step.
              dem_particles[p_i].velocity =
                last_velocity[p_i] +
                dt_dem *
                  (k_velocity[p_i][0] + 2 * k_velocity[p_i][1] +
                   2 * k_velocity[p_i][2] + k_velocity[p_i][3]) /
                  6;

              for (int d = 0; d < dim; ++d)
                {
                  dem_particles[p_i].position[d] =
                    last_position[p_i][d] +
                    dt_dem *
                      (k_position[p_i][0][d] + 2 * k_position[p_i][1][d] +
                       2 * k_position[p_i][2][d] + k_position[p_i][3][d]) /
                      6;
                }

              dem_particles[p_i].omega =
                last_omega[p_i] + dt_dem *
                                    (k_omega[p_i][0] + 2 * k_omega[p_i][1] +
                                     2 * k_omega[p_i][2] + k_omega[p_i][3]) /
                                    6;
              Tensor<1, 3> angle_update_vector =
                (k_orientation[p_i][0] + 2 * k_orientation[p_i][1] +
                 2 * k_orientation[p_i][2] + k_orientation[p_i][3]) /
                6;
              // Update orientation matrix explicitly
              Tensor<2, 3> new_rotation_matrix;
              if (angle_update_vector.norm() > 0)
                {
                  new_rotation_matrix =
                    Physics::Transformations::Rotations::rotation_matrix_3d(
                      angle_update_vector / angle_update_vector.norm(),
                      angle_update_vector.norm() * dt_dem) *
                    last_orientation_matrix[p_i];
                  dem_particles[p_i].orientation =
                    dem_particles[p_i].shape->rotation_matrix_to_xyz_angles(
                      new_rotation_matrix);
                }

              // Integration of the impulsion applied to the particle.
              // This is what will be transferred to the CFD to integrate the
              // particle.
              dem_particles[p_i].impulsion +=
                dt_dem *
                (k_impulsion[p_i][0] + 2 * k_impulsion[p_i][1] +
                 2 * k_impulsion[p_i][2] + k_impulsion[p_i][3]) /
                6;

              dem_particles[p_i].contact_impulsion +=
                dt_dem *
                (k_contact_impulsion[p_i][0] + 2 * k_contact_impulsion[p_i][1] +
                 2 * k_contact_impulsion[p_i][2] +
                 k_contact_impulsion[p_i][3]) /
                6;

              dem_particles[p_i].omega_impulsion +=
                dt_dem *
                (k_omega_impulsion[p_i][0] + 2 * k_omega_impulsion[p_i][1] +
                 2 * k_omega_impulsion[p_i][2] + k_omega_impulsion[p_i][3]) /
                6;

              dem_particles[p_i].omega_contact_impulsion +=
                dt_dem *
                (k_omega_contact_impulsion[p_i][0] +
                 2 * k_omega_contact_impulsion[p_i][1] +
                 2 * k_omega_contact_impulsion[p_i][2] +
                 k_omega_contact_impulsion[p_i][3]) /
                6;

              // update particle position and orientation
              dem_particles[p_i].set_position(dem_particles[p_i].position);
              dem_particles[p_i].set_orientation(
                dem_particles[p_i].orientation);
            }
        }

      // RK4 for the particle wall tangential displacement
      for (auto it = pw_contact_map.begin(); it != pw_contact_map.end(); it++)
        {
          unsigned int particle_id = it->first;
          for (auto it2 = it->second.begin(); it2 != it->second.end(); it2++)
            {
              unsigned int wall_id      = it2->first;
              auto         contact_info = it2->second;
              // Check if all 4 of the RK steps are in the contact info. If it
              // is not the case, this means this is a new contact, or the
              // contact ended. In this case, we simply take the last RK step
              // registered as the derivative for the integration.
              Tensor<1, 3> previous_tangential_displacement;
              if (last_pw_contact_info.find(particle_id) !=
                  last_pw_contact_info.end())
                {
                  auto previous_contact_info_iterator =
                    last_pw_contact_info.find(particle_id)
                      ->second.find(wall_id);
                  if (previous_contact_info_iterator !=
                      last_pw_contact_info.find(particle_id)->second.end())
                    {
                      previous_tangential_displacement =
                        previous_contact_info_iterator->second
                          .tangential_displacement;
                    }
                }
              else
                {
                  previous_tangential_displacement = 0;
                }
              if (contact_info.tangential_relative_velocity.size() == 4)
                {
                  contact_info.tangential_displacement =
                    previous_tangential_displacement +
                    dt_dem / 6.0 *
                      (contact_info.tangential_relative_velocity[0] +
                       2 * contact_info.tangential_relative_velocity[1] +
                       2 * contact_info.tangential_relative_velocity[2] +
                       contact_info.tangential_relative_velocity[3]);
                }
              else if (contact_info.tangential_relative_velocity.size() > 0)
                {
                  // The contact started during this sub-step; see the
                  // particle-particle case below.
                  contact_info.tangential_displacement =
                    previous_tangential_displacement +
                    contact_onset_duration(contact_info, dt_dem) *
                      contact_info.tangential_relative_velocity.back();
                }
              else
                {
                  contact_info.tangential_displacement = 0;
                }

              // clear the vector for the next set of 4 Rk steps
              contact_info.tangential_relative_velocity.clear();
            }
        }
      // Same for particle-particle tangential displacement
      if (periodic_offset.norm_square() != 0.)
        for (auto it = pp_contact_map.begin(); it != pp_contact_map.end(); it++)
          {
            unsigned int particle_one_id = it->first;
            for (auto it2 = it->second.begin(); it2 != it->second.end(); it2++)
              {
                unsigned int particle_two_id = it2->first;
                auto        &contact_info    = it2->second;
                // Check if all 4 of the RK steps are in the contact info. If it
                // is not the case, this means this is a new contact, or the
                // contact ended. In this case, we simply take the last RK step
                // registered as the derivative for the integration.
                Tensor<1, 3> previous_tangential_displacement;
                if (last_pp_contact_info.find(particle_one_id) !=
                    last_pp_contact_info.end())
                  {
                    auto previous_contact_info_iterator =
                      last_pp_contact_info.find(particle_one_id)
                        ->second.find(particle_two_id);
                    if (previous_contact_info_iterator !=
                        last_pp_contact_info.find(particle_one_id)
                          ->second.end())
                      {
                        previous_tangential_displacement =
                          previous_contact_info_iterator->second
                            .tangential_displacement;
                      }
                  }
                else
                  {
                    previous_tangential_displacement = 0;
                  }
                if (contact_info.tangential_relative_velocity.size() == 4)
                  {
                    contact_info.tangential_displacement =
                      previous_tangential_displacement +
                      dt_dem / 6.0 *
                        (contact_info.tangential_relative_velocity[0] +
                         2 * contact_info.tangential_relative_velocity[1] +
                         2 * contact_info.tangential_relative_velocity[2] +
                         contact_info.tangential_relative_velocity[3]);
                  }
                else if (contact_info.tangential_relative_velocity.size() > 0)
                  {
                    // The contact started during this sub-step: the
                    // surfaces slipped against each other only since they
                    // touched. Integrating over the whole sub-step would give
                    // an arbitrarily small first overlap a full sub-step of
                    // tangential displacement, so the friction of the whole
                    // contact would jump when its onset moves by a sub-step.
                    contact_info.tangential_displacement =
                      previous_tangential_displacement +
                      contact_onset_duration(contact_info, dt_dem) *
                        contact_info.tangential_relative_velocity.back();
                  }
                else
                  {
                    contact_info.tangential_displacement = 0;
                  }
                if (periodic_offset.norm_square() != 0.)
                  contact_info.limit_tangential_history();
                // clear the vector for the next set of 4 Rk steps
                contact_info.tangential_relative_velocity.clear();
              }
          }
      t += dt_dem;
    }
}

template <int dim>
void
IBParticlesDEM<dim>::ContactInfo::limit_tangential_history()
{
  tangential_displacement -=
    (tangential_displacement * normal_vector) * normal_vector;
  const double length = tangential_displacement.norm();
  if (length > tangential_displacement_limit)
    tangential_displacement *= tangential_displacement_limit / length;
}

template class IBParticlesDEM<2>;
template class IBParticlesDEM<3>;
