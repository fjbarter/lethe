// SPDX-FileCopyrightText: Copyright (c) 2026 The Lethe Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later

/**
 * @brief Check that the memory of SharpIBSignHysteresis survives a restart.
 *
 * A classifier is driven through a few evaluation passes, its usable memory is
 * written to a binary archive (as in a Sharp-IB checkpoint) and read into a
 * second classifier. Both are then driven through the same passes; the
 * restored one must classify every point exactly as the uninterrupted one,
 * including points held on the "wrong" side of the surface by the band.
 */

#include <fem-dem/sharp_ib_sign_hysteresis.h>

#include <deal.II/base/point.h>

#include <boost/archive/binary_iarchive.hpp>
#include <boost/archive/binary_oarchive.hpp>
#include <boost/serialization/vector.hpp>

#include <../tests/tests.h>

#include <sstream>
#include <string>
#include <vector>

using namespace dealii;

namespace
{
  /**
   * @brief Classify the test points at one evaluation pass.
   *
   * @tparam dim Spatial dimension.
   *
   * @param hysteresis Classifier.
   * @param points Support points.
   * @param levelsets_in_bands Level set of each point, in units of the band.
   *
   * @return One character per point: 'i' inside, 'o' outside.
   */
  template <int dim>
  std::string
  classify_pass(SharpIBSignHysteresis<dim>    &hysteresis,
                const std::vector<Point<dim>> &points,
                const std::vector<double>     &levelsets_in_bands)
  {
    hysteresis.start_new_pass();
    std::string result;
    for (unsigned int i = 0; i < points.size(); ++i)
      result +=
        hysteresis.is_inside(i % 2,
                             points[i],
                             levelsets_in_bands[i] * hysteresis.get_band()) ?
          'i' :
          'o';
    return result;
  }

  /**
   * @brief Run the restart scenario in one dimension.
   *
   * @tparam dim Spatial dimension.
   */
  template <int dim>
  void
  test()
  {
    deallog << "dim = " << dim << std::endl;

    const double            band = 1e-3;
    std::vector<Point<dim>> points(4);
    for (unsigned int i = 0; i < points.size(); ++i)
      for (unsigned int d = 0; d < dim; ++d)
        points[i][d] = 0.1 * (i + 1) + 0.01 * d;

    // Passes before the checkpoint: points 0 and 1 start outside and move
    // into the band (held outside), point 2 starts inside, point 3 is only
    // evaluated far from the surface.
    const std::vector<std::vector<double>> before = {{0.5, 1.5, -0.5, 5.},
                                                     {-0.5, 0.5, 0.5, 5.}};
    // Passes after the checkpoint: the points stay within the band, where the
    // classification depends on the memory, then leave it.
    const std::vector<std::vector<double>> after = {{-0.8, -0.3, 0.8, 0.5},
                                                    {-0.2, -0.9, 0.2, -0.5},
                                                    {-1.5, 1.5, 1.5, -1.5}};

    SharpIBSignHysteresis<dim> uninterrupted;
    uninterrupted.reinit(band);
    for (const auto &levelsets : before)
      deallog << "Before checkpoint: "
              << classify_pass(uninterrupted, points, levelsets) << std::endl;

    // Checkpoint: write the usable memory through a binary archive.
    std::stringstream stream;
    {
      boost::archive::binary_oarchive archive(stream);
      const auto entries = uninterrupted.get_usable_memory();
      archive << entries;
      deallog << "Entries written: " << entries.size() << std::endl;
    }

    // Restart: a new classifier with the same band and the restored memory.
    SharpIBSignHysteresis<dim> restarted;
    restarted.reinit(band);
    {
      boost::archive::binary_iarchive archive(stream);
      std::vector<typename SharpIBSignHysteresis<dim>::SavedEntry> entries;
      archive >> entries;
      restarted.set_memory(entries);
    }

    // A classifier restarted without the memory, for comparison.
    SharpIBSignHysteresis<dim> without_memory;
    without_memory.reinit(band);

    for (const auto &levelsets : after)
      {
        const std::string expected =
          classify_pass(uninterrupted, points, levelsets);
        const std::string restored =
          classify_pass(restarted, points, levelsets);
        const std::string lost =
          classify_pass(without_memory, points, levelsets);
        deallog << "After checkpoint: uninterrupted " << expected
                << ", restored " << restored << " ("
                << (restored == expected ? "identical" : "DIFFERENT")
                << "), without memory " << lost << std::endl;
      }
  }
} // namespace

int
main()
{
  initlog();
  test<2>();
  test<3>();
}
