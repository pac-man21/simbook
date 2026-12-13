// When did the 26 December 2004 tsunami reach each coast of the Indian Ocean?
//
// A tsunami is a "long wave": its wavelength is much larger than the ocean is
// deep, and then its speed depends only on the depth h,
//
//     c = sqrt(g * h).
//
// So a map of ocean depth is a map of wave speed, and the arrival time of the
// first wave is the solution of the Eikonal equation with that speed. This
// program reads a depth grid, runs fast marching from the earthquake, and
// compares the result with the times recorded by tide gauges. It does so for
// three descriptions of the earthquake, from crude to realistic.
//
// Usage: tsunami BATHYMETRY.asc OBSERVED.csv OUTPUT_DIR [COARSEN] [ORDER]
//   COARSEN = k keeps every k-th grid point in each direction (default 1).
//   ORDER is the accuracy of the fast marching scheme, 1 or 2 (default 2).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numbers>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "simbook/eikonal/fast_marching.hpp"

using namespace simbook;

namespace {

const double earth_radius = 6.371e6;  // metres
const double gravity = 9.81;          // m/s^2
const double deg = std::numbers::pi / 180;
const double inf = std::numeric_limits<double>::infinity();

// Where the earthquake started (NOAA NCEI event record).
const double epicentre_lon = 95.982, epicentre_lat = 3.295;

// The fault did not break at a point. The rupture ran north from the
// epicentre for 1200 to 1300 km, past the Nicobar and Andaman Islands. This
// is the five-segment source of Grilli et al. (2007), with the numbers as
// tabulated in Ioualalen et al., J. Geophys. Res. 112, C07024 (2007), Table 1.
// Each segment is a rectangle of sea floor that moved: the position of its
// centre, the compass direction of its long side (strike, clockwise from
// north), its length and width, and the time at which it had finished moving.
struct FaultSegment {
  double lon, lat, strike_deg, length_km, width_km, finished_s;
};
const FaultSegment fault[] = {
    {94.57, 3.83, 323, 220, 130, 60},   {93.90, 5.22, 348, 150, 130, 272},
    {93.21, 7.41, 338, 390, 120, 588},  {92.60, 9.70, 356, 150, 95, 913},
    {92.87, 11.70, 10, 350, 95, 1273},
};
// Each segment takes this long to move (the "rise time" in the same table),
// so it starts to move at finished_s - rise_s. The first wave leaves then.
const double rise_s = 60;
// The fault plane is tilted 12 degrees from horizontal, so seen from above
// its width is a little less than its true width.
const double dip_deg = 12;

struct Station {
  std::string name;
  double lon, lat, observed_minutes;
  bool uncertain;  // the database marks the arrival as hard to pick
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: tsunami BATHYMETRY.asc OBSERVED.csv OUTPUT_DIR [COARSEN] [ORDER]\n";
    return 2;
  }
  const std::filesystem::path out_dir = argv[3];
  const int coarsen = argc > 4 ? std::stoi(argv[4]) : 1;
  const int order = argc > 5 ? std::stoi(argv[5]) : 2;
  std::filesystem::create_directories(out_dir);

  // ---- read the depth grid ---------------------------------------------------
  //
  // ESRI ASCII grid: six "key value" header lines, then the elevations in
  // metres row by row starting from the NORTH. We store rows from the south,
  // so that row j is at latitude lat0 + j * cell.
  std::ifstream grid_file(argv[1]);
  if (!grid_file) {
    std::cerr << "cannot open " << argv[1] << " (run demos/tsunami/fetch_data.py first)\n";
    return 1;
  }
  int file_nx = 0, file_ny = 0;
  double lon0 = 0, lat0 = 0, cell_deg = 0, nodata = 0;
  std::string key;
  grid_file >> key >> file_nx >> key >> file_ny >> key >> lon0 >> key >> lat0 >> key >> cell_deg >>
      key >> nodata;

  const int nx = (file_nx - 1) / coarsen + 1;
  const int ny = (file_ny - 1) / coarsen + 1;
  std::vector<double> elevation(static_cast<std::size_t>(nx) * ny);
  for (int row = 0; row < file_ny; ++row) {
    const int from_south = file_ny - 1 - row;
    for (int col = 0; col < file_nx; ++col) {
      double z;
      grid_file >> z;
      if (from_south % coarsen == 0 && col % coarsen == 0)
        elevation[(from_south / coarsen) * nx + col / coarsen] = z;
    }
  }
  if (!grid_file) {
    std::cerr << "the depth grid ended early or is not in ESRI ASCII format\n";
    return 1;
  }
  cell_deg *= coarsen;
  std::printf("grid: %d x %d cells of %.2f arc-minutes, scheme of order %d\n", nx, ny, 60 * cell_deg, order);

  // ---- depth to speed ----------------------------------------------------------
  //
  // Land (elevation >= 0) gets speed 0, which fast_marching treats as a wall.
  std::vector<double> speed(elevation.size());
  for (std::size_t k = 0; k < speed.size(); ++k)
    speed[k] = elevation[k] < 0 ? std::sqrt(gravity * -elevation[k]) : 0.0;

  // Cell sizes in metres. North-south is the same everywhere; east-west
  // shrinks with the cosine of the latitude.
  const double dy = earth_radius * cell_deg * deg;
  std::vector<double> dx(ny);
  for (int j = 0; j < ny; ++j) dx[j] = dy * std::cos((lat0 + j * cell_deg) * deg);

  // Nearest usable cell to a (lon, lat) point, looking at most `reach` cells
  // away; -1 if there is none. "Usable" starts out meaning ocean. After the
  // solve it is narrowed to cells the wave actually reached, which leaves out
  // lakes and river cells that the grid does not connect to the sea.
  std::vector<char> usable(speed.size());
  for (std::size_t k = 0; k < speed.size(); ++k) usable[k] = speed[k] > 0;
  auto nearest_water = [&](double lon, double lat, int reach) {
    const int ci = static_cast<int>(std::lround((lon - lon0) / cell_deg));
    const int cj = static_cast<int>(std::lround((lat - lat0) / cell_deg));
    int best = -1;
    double best_d2 = inf;
    for (int j = std::max(0, cj - reach); j <= std::min(ny - 1, cj + reach); ++j) {
      for (int i = std::max(0, ci - reach); i <= std::min(nx - 1, ci + reach); ++i) {
        if (!usable[j * nx + i]) continue;
        const double ex = (i - ci) * dx[j], ey = (j - cj) * dy;
        if (ex * ex + ey * ey < best_d2) {
          best_d2 = ex * ex + ey * ey;
          best = j * nx + i;
        }
      }
    }
    return best;
  };

  // ---- the three sources ----------------------------------------------------------
  //
  //   point:   the epicentre alone.
  //   instant: every ocean cell over the five fault segments, all at t = 0, as
  //            if the whole fault had moved at once.
  //   timed:   the same cells, each segment starting at its own time. The
  //            break took about twenty minutes to reach the northern end.
  std::vector<EikonalSource> point_source, instant_source, timed_source;
  {
    const int k = nearest_water(epicentre_lon, epicentre_lat, 5);
    point_source.push_back({k % nx, k / nx, 0.0});
  }
  for (const FaultSegment& seg : fault) {
    // A cell is over the segment if, measured from the segment's centre, it
    // is within half the length along the strike direction and within half
    // the (projected) width across it.
    const double along_east = std::sin(seg.strike_deg * deg), along_north = std::cos(seg.strike_deg * deg);
    const double half_length = 0.5e3 * seg.length_km;
    const double half_width = 0.5e3 * seg.width_km * std::cos(dip_deg * deg);
    for (int j = 0; j < ny; ++j) {
      const double north = (lat0 + j * cell_deg - seg.lat) * deg * earth_radius;
      if (std::abs(north) > half_length + half_width) continue;
      for (int i = 0; i < nx; ++i) {
        const double east = (lon0 + i * cell_deg - seg.lon) * deg * earth_radius * std::cos(seg.lat * deg);
        const double along = east * along_east + north * along_north;
        const double across = east * along_north - north * along_east;
        if (std::abs(along) > half_length || std::abs(across) > half_width || speed[j * nx + i] <= 0) continue;
        instant_source.push_back({i, j, 0.0});
        timed_source.push_back({i, j, seg.finished_s - rise_s});
      }
    }
  }

  // ---- solve -----------------------------------------------------------------------

  const std::span<const double> widths(dx);
  const auto T_point = fast_marching(nx, ny, speed, widths, dy, point_source, order);
  const auto T_instant = fast_marching(nx, ny, speed, widths, dy, instant_source, order);
  const auto T_timed = fast_marching(nx, ny, speed, widths, dy, timed_source, order);

  for (std::size_t k = 0; k < usable.size(); ++k) usable[k] = T_timed[k] < inf;

  // ---- compare with the tide gauges ---------------------------------------------------
  //
  // CSV columns: lat, lon, travel_minutes, amplitude_m, uncertain, country,
  // name. The name comes last because it can contain commas.
  std::ifstream obs_file(argv[2]);
  if (!obs_file) {
    std::cerr << "cannot open " << argv[2] << "\n";
    return 1;
  }
  std::vector<Station> stations;
  std::string line;
  std::getline(obs_file, line);  // header
  while (std::getline(obs_file, line)) {
    std::istringstream fields(line);
    Station st;
    std::string lat, lon, minutes, amplitude, uncertain, country;
    std::getline(fields, lat, ',');
    std::getline(fields, lon, ',');
    std::getline(fields, minutes, ',');
    std::getline(fields, amplitude, ',');
    std::getline(fields, uncertain, ',');
    std::getline(fields, country, ',');
    std::getline(fields, st.name);
    std::erase(st.name, '"');
    std::erase(st.name, '\r');
    st.lat = std::stod(lat);
    st.lon = std::stod(lon);
    st.observed_minutes = std::stod(minutes);
    st.uncertain = uncertain == "1";
    stations.push_back(st);
  }

  std::ofstream table(out_dir / "stations.csv");
  table << "lat,lon,observed_minutes,point_minutes,instant_minutes,timed_minutes,uncertain,name\n";
  std::printf("\n%-34s %9s %9s %9s %9s\n", "tide gauge", "observed", "point", "instant", "timed");
  // Tide gauges sit in harbours and river mouths, and at this resolution the
  // cell under one is often land. Use the nearest cell the wave reached,
  // within about 20 km.
  const int reach = std::max(1, static_cast<int>(std::ceil(20e3 / dy)));
  // Predicted minus observed, in minutes, for each source. Gauges whose
  // arrival the database marks as uncertain are listed but kept out of these.
  std::vector<double> errors[3];
  for (const Station& st : stations) {
    const int k = nearest_water(st.lon, st.lat, reach);
    if (k < 0) {
      std::printf("%-34.34s %9.0f   (no ocean cell within 20 km, skipped)\n", st.name.c_str(),
                  st.observed_minutes);
      continue;
    }
    const double predicted[3] = {T_point[k] / 60, T_instant[k] / 60, T_timed[k] / 60};
    std::printf("%-34.34s %9.0f %9.0f %9.0f %9.0f%s\n", st.name.c_str(), st.observed_minutes,
                predicted[0], predicted[1], predicted[2], st.uncertain ? "   (uncertain, left out)" : "");
    table << st.lat << ',' << st.lon << ',' << st.observed_minutes << ',' << predicted[0] << ','
          << predicted[1] << ',' << predicted[2] << ',' << st.uncertain << ",\"" << st.name << "\"\n";
    if (st.uncertain) continue;
    for (int source = 0; source < 3; ++source) errors[source].push_back(predicted[source] - st.observed_minutes);
  }
  std::printf("\npredicted minus observed over %zu gauges, in minutes:\n", errors[0].size());
  const char* source_names[3] = {"point", "fault, instant", "fault, timed"};
  for (int source = 0; source < 3; ++source) {
    std::vector<double>& e = errors[source];
    double sum = 0, sum_sq = 0;
    for (double& v : e) {
      sum += v;
      sum_sq += v * v;
      v = std::abs(v);
    }
    std::sort(e.begin(), e.end());
    std::printf("  %-15s mean %+6.1f   rms %5.1f   median |error| %5.1f\n", source_names[source],
                sum / e.size(), std::sqrt(sum_sq / e.size()), e[e.size() / 2]);
  }

  // ---- write the grids for plot.py -------------------------------------------------------
  //
  // Raw little-endian float32, row by row from the south, plus a one-line
  // text file describing the grid.
  auto write_grid = [&](const char* name, const std::vector<double>& values, double scale) {
    std::vector<float> buffer(values.size());
    for (std::size_t k = 0; k < values.size(); ++k) buffer[k] = static_cast<float>(values[k] * scale);
    std::ofstream f(out_dir / name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(buffer.data()),
            static_cast<std::streamsize>(buffer.size() * sizeof(float)));
  };
  write_grid("arrival_hours.bin", T_timed, 1.0 / 3600);
  write_grid("elevation_m.bin", elevation, 1.0);
  std::ofstream(out_dir / "grid.txt") << nx << ' ' << ny << ' ' << lon0 << ' ' << lat0 << ' '
                                      << cell_deg << '\n';
  // The corners of each fault segment, for drawing its outline.
  std::ofstream outline(out_dir / "fault.csv");
  outline << "segment,lon,lat\n";
  for (int k = 0; k < static_cast<int>(std::size(fault)); ++k) {
    const FaultSegment& seg = fault[k];
    const double along_east = std::sin(seg.strike_deg * deg), along_north = std::cos(seg.strike_deg * deg);
    const double half_length = 0.5e3 * seg.length_km;
    const double half_width = 0.5e3 * seg.width_km * std::cos(dip_deg * deg);
    const double corners[4][2] = {{1, 1}, {1, -1}, {-1, -1}, {-1, 1}};  // {along, across} signs
    for (const auto& c : corners) {
      const double east = c[0] * half_length * along_east + c[1] * half_width * along_north;
      const double north = c[0] * half_length * along_north - c[1] * half_width * along_east;
      outline << k << ',' << seg.lon + east / (earth_radius * std::cos(seg.lat * deg) * deg) << ','
              << seg.lat + north / (earth_radius * deg) << '\n';
    }
  }

  std::cout << "\nwrote " << out_dir.string() << "/{stations.csv, *.bin, grid.txt, fault.csv}\n";
  return 0;
}
